"""Own sparse entry leases outside capture and reconcile fenced device deltas.

Only gather, scatter and materialize run inside graphs. A serialized host caller
prepares leases before replay and commits the tiny delta after each replay.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch

from pllm import _core
from pllm.execution.cuda_stream import upload
from pllm.execution.ptts.page_events import PageEvents, Slots, record_event, stream_scope
from pllm.kernels.sparse_entry import sparse_entry_gather, sparse_entry_materialize


@dataclass
class _HostStep:
    upload: torch.Tensor
    ids: torch.Tensor
    replaced: torch.Tensor
    busy: bool = False
    fence: torch.cuda.Event | None = None


class SparseStepBuffers:
    """Stable device operands and fenced host staging for overlapping replays."""

    def __init__(self, device: torch.device, lanes: int, max_writes: int, depth: int) -> None:
        self.upload = torch.full((lanes * (2 + max_writes),), -1, device=device, dtype=torch.long)
        self.sources = self.upload[:lanes]
        self.destinations = self.upload[lanes : 2 * lanes]
        self.new_eids = self.upload[2 * lanes :].view(lanes, max_writes)
        self.written_ids = torch.full_like(self.new_eids, -1)
        self.out_replaced = torch.full_like(self.new_eids, -1)
        self.host = [
            _HostStep(
                torch.empty_like(self.upload, device="cpu", pin_memory=device.type == "cuda"),
                torch.empty((lanes, max_writes), dtype=torch.long, pin_memory=device.type == "cuda"),
                torch.empty((lanes, max_writes), dtype=torch.long, pin_memory=device.type == "cuda"),
            )
            for _ in range(0 if device.type == "meta" else depth)
        ]


@dataclass
class SparseWritePlan:
    """Private entry leases and fixed device buffers for one execution and commit."""

    src_slots: tuple[int, ...]
    dst_slots: tuple[int, ...]
    buffers: SparseStepBuffers
    allocated: Slots
    host: _HostStep
    stream: torch.cuda.Stream | None
    event: torch.cuda.Event | None = None

    @property
    def slots(self) -> tuple[int, ...]:
        return self.src_slots + self.dst_slots


@dataclass
class _Retirement:
    slots: tuple[int, ...]
    event: torch.cuda.Event | None


def _active_lanes(sources: tuple[int, ...], destinations: tuple[int, ...], *, sequential: bool) -> int:
    active = [(s, d) for s, d in zip(sources, destinations, strict=True) if d >= 0]
    chains: list[tuple[int, int]] = active
    if sequential:
        chains = []
        for dst, chain in groupby(active, key=lambda pair: pair[1]):
            chains.append(next(chain))
            assert all(src == dst for src, _ in chain)
    dsts = {dst for _, dst in chains}
    assert len(dsts) == len(chains)
    assert all(src not in dsts or src == dst for src, dst in chains)
    return len(active)


class SparseEntryPool:
    """Two-level entry storage with Rust holds and FIFO completion accounting.

    Calls are serialized by one host owner. Distinct lanes cannot write the same
    slot or overwrite another lane's source. IDs must be in range or negative.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        dim: int,
        slot_capacity: int,
        entry_capacity: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        if not shape or not -len(shape) <= dim < len(shape) or any(size <= 0 for size in shape):
            raise ValueError("sparse shape and axis must describe nonempty entries")
        if slot_capacity < 1 or entry_capacity < 1:
            raise ValueError("slot and entry capacities must be positive")
        self.dim = dim % len(shape)
        self.shape = shape
        self.num_entries = shape[self.dim]
        self.entry_capacity = entry_capacity
        entry_shape = (*shape[: self.dim], *shape[self.dim + 1 :])
        self.entries = torch.empty((entry_capacity, *entry_shape), dtype=dtype, device=device)
        self.entry_map = torch.full((slot_capacity, self.num_entries), -1, dtype=torch.int64, device=device)
        # Shape-only execution traces device operations without leasing host entries.
        if device.type == "meta":
            slot_capacity = entry_capacity = 0
        self._host_map = np.full((slot_capacity, self.num_entries), -1, dtype=np.int64)
        self._entry_ledger = _core.SlotLedger([entry_capacity])
        self._events = PageEvents()
        self._pending: deque[SparseWritePlan | _Retirement] = deque()
        self._plan: SparseWritePlan | None = None
        self._recorded_streams: set[int] = set()
        self._zero_eid: int | None = None
        self._zero_holds = 0
        self._ready: torch.cuda.Event | None = None
        if self.entries.is_cuda:
            self._record(torch.cuda.current_stream(device))

    @property
    def free_entries(self) -> int:
        return self._entry_ledger.free_count(0)

    @property
    def live_entries(self) -> int:
        return self.entry_capacity - self.free_entries

    def _stream(self, stream: torch.cuda.Stream | None) -> torch.cuda.Stream | None:
        if not self.entries.is_cuda:
            return None
        stream = stream if stream is not None else torch.cuda.current_stream(self.entries.device)
        with stream_scope(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("entry ownership operations must run outside CUDA Graph capture")
        if self._ready is not None:
            stream.wait_event(self._ready)
        if stream.cuda_stream not in self._recorded_streams:
            self.entry_map.record_stream(stream)
            self.entries.record_stream(stream)
            self._recorded_streams.add(stream.cuda_stream)
        return stream

    def order(self, stream: torch.cuda.Stream | None = None) -> None:
        """Order a consumer after the last host-issued producer without waiting."""
        self._stream(stream)

    def _record(self, stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
        self._ready = record_event(stream)
        return self._ready

    def _allocate(self, count: int, stream: torch.cuda.Stream | None) -> Slots:
        while self.free_entries < count and self._pending:
            self._flush_one()
        if self.free_entries < count:
            raise RuntimeError(f"sparse entry capacity exhausted: need {count}, free {self.free_entries}")
        slots, _, waits, retained = self._entry_ledger.allocate(0, count, self._events.completed())
        self._events.order(waits, stream)
        self._events.retain(retained)
        return slots

    def _rollback_allocation(self, allocated: Slots, stream: torch.cuda.Stream | None) -> None:
        # Failed staging may already have queued copies, including when event allocation failed.
        if stream is not None:
            stream.synchronize()
        self._release(allocated, None)

    def _hold(self, eids: Slots) -> None:
        valid = eids[eids >= 0].reshape(-1, 1)
        self._entry_ledger.hold(valid)
        if self._zero_eid is not None:
            self._zero_holds += int(np.count_nonzero(valid == self._zero_eid))

    def _release(self, eids: Slots, event: torch.cuda.Event | None) -> None:
        valid = eids[eids >= 0].reshape(-1, 1)
        if self._zero_eid is not None:
            self._zero_holds -= int(np.count_nonzero(valid == self._zero_eid))
            if self._zero_holds == 0:
                self._zero_eid = None
        retained = self._entry_ledger.release(valid, self._events.add(event), self._events.completed())
        self._events.retain(retained)

    def _slots(self, slots: Sequence[int] | Slots) -> tuple[int, ...]:
        result = tuple(int(slot) for slot in slots)
        if any(slot >= len(self._host_map) for slot in result):
            raise ValueError("slot exceeds pool capacity")
        return result

    def init_zero_slots(self, slots: Sequence[int] | Slots, stream: torch.cuda.Stream | None = None) -> None:
        """Admit all selected slots using one shared, immutable zero payload."""
        selected = tuple(dict.fromkeys(slot for slot in self._slots(slots) if slot >= 0))
        if not selected:
            return
        stream = self._stream(stream)
        targets = set(selected)
        if self._plan is not None and targets.intersection(self._plan.slots):
            raise RuntimeError("cannot replace slots referenced by an uncommitted plan")
        while self._pending_slots(targets):
            self._flush_one()
        indices = list(selected)
        old = self._host_map[indices]
        created = self._zero_eid is None
        if created:
            self._zero_eid = int(self._allocate(1, stream)[0])
            self._zero_holds = 1
        eid = self._zero_eid
        assert eid is not None
        held: Slots | None = None
        with stream_scope(stream):
            try:
                holds = np.full(old.size - int(created), eid, dtype=np.int64)
                self._hold(holds)
                held = holds
                if created:
                    self.entries[eid].zero_()
                for slot in selected:
                    self.entry_map[slot].fill_(eid)
                event = self._record(stream)
            except Exception:
                try:
                    for slot, previous in zip(selected, old, strict=True):
                        self.entry_map[slot].copy_(torch.as_tensor(previous, device=self.entries.device))
                finally:
                    if stream is not None:
                        stream.synchronize()
                    if held is not None:
                        self._release(held, None)
                    if created:
                        self._release(np.asarray([eid], dtype=np.int64), None)
                raise
        self._release(old, event)
        self._host_map[indices] = eid

    def init_dense_slot(self, slot: int, dense_tensor: torch.Tensor, stream: torch.cuda.Stream | None = None) -> None:
        """Stage a complete replacement before changing any live map or payload."""
        self._slots((slot,))
        assert slot >= 0 and tuple(dense_tensor.shape) == self.shape and dense_tensor.dtype == self.entries.dtype
        assert not dense_tensor.is_meta
        if self._plan is not None and slot in self._plan.slots:
            raise RuntimeError("cannot replace slots referenced by an uncommitted plan")
        stream = self._stream(stream)
        device = self.entries.device
        with stream_scope(stream):
            payload = dense_tensor.to(device).movedim(self.dim, 0).contiguous()
            self.collect_completed(wait=True)
            allocated = self._allocate(self.num_entries, stream)
            try:
                ids = torch.tensor(allocated, device=device)
                self.entries.index_copy_(0, ids, payload)
                self.entry_map[slot].copy_(ids)
                event = self._record(stream)
            except Exception:
                try:
                    self.entry_map[slot] = torch.as_tensor(self._host_map[slot], device=device)
                finally:
                    self._rollback_allocation(allocated, stream)
                raise
        self._release(self._host_map[slot], event)
        self._host_map[slot] = allocated

    def step_buffers(self, lanes: int, max_writes: int) -> SparseStepBuffers:
        """Reserve fixed device addresses and four in-flight host transfers before capture."""
        return SparseStepBuffers(self.entries.device, lanes, max_writes, depth=4)

    def _take_host_stage(self, buffers: SparseStepBuffers) -> _HostStep:
        while True:
            for host in buffers.host:
                if not host.busy and (host.fence is None or host.fence.query()):
                    return host
            if not self._pending:
                host = buffers.host[0]
                assert not host.busy and host.fence is not None
                host.fence.synchronize()
                return host
            self._flush_one()

    def prepare_step_into(
        self,
        buffers: SparseStepBuffers,
        src_slots: Sequence[int] | Slots,
        dst_slots: Sequence[int] | Slots,
        stream: torch.cuda.Stream | None = None,
        *,
        sequential: bool = False,
    ) -> SparseWritePlan:
        """Stage leases at fixed addresses; sequential tokens may extend their own destination."""
        sources, destinations = self._slots(src_slots), self._slots(dst_slots)
        lanes, max_writes = buffers.new_eids.shape
        assert len(sources) == len(destinations) <= lanes
        active = _active_lanes(sources, destinations, sequential=sequential)
        if self._plan is not None:
            raise RuntimeError("commit or abort the prepared step before preparing another")
        stream = self._stream(stream)
        self.collect_completed()
        host = self._take_host_stage(buffers)
        sources += (-1,) * (lanes - len(sources))
        destinations += (-1,) * (lanes - len(destinations))
        upload = host.upload.numpy()
        upload[:lanes] = sources
        upload[lanes : lanes * 2] = destinations
        host_eids = upload[lanes * 2 :].reshape(lanes, max_writes)
        host_eids.fill(-1)
        allocated = self._allocate(active * max_writes, stream)
        try:
            host_eids[np.asarray(destinations, dtype=np.int64) >= 0] = allocated.reshape(active, max_writes)
            with stream_scope(stream):
                buffers.upload.copy_(host.upload, non_blocking=True)
                buffers.written_ids.fill_(-1)
                buffers.out_replaced.fill_(-1)
                plan = SparseWritePlan(sources, destinations, buffers, allocated, host, stream)
                self._record(stream)
                self._plan = plan
                host.busy = True
            return plan
        except Exception:
            self._rollback_allocation(allocated, stream)
            raise

    def commit_step(
        self,
        plan: SparseWritePlan,
        ids: torch.Tensor,
        out_replaced: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Snapshot tiny deltas asynchronously; never read CUDA values on this path."""
        if plan is not self._plan:
            raise ValueError("plan is foreign or already consumed")
        assert ids.shape == plan.buffers.new_eids.shape == out_replaced.shape
        assert all(value.device == self.entries.device and value.dtype == torch.int64 for value in (ids, out_replaced))
        stream = self._stream(stream if stream is not None else plan.stream)
        with stream_scope(stream):
            plan.host.ids.copy_(ids, non_blocking=True)
            plan.host.replaced.copy_(out_replaced, non_blocking=True)
            if stream is not None:
                for value in (ids, out_replaced, plan.buffers.upload):
                    value.record_stream(stream)
            event = self._record(stream)
        plan.event = event
        self._pending.append(plan)
        self._plan = None
        if event is None:
            self.collect_completed()

    def _apply(self, delta: SparseWritePlan | _Retirement) -> None:
        if isinstance(delta, _Retirement):
            for slot in delta.slots:
                self._release(self._host_map[slot], delta.event)
                self._host_map[slot].fill(-1)
            return
        plan = delta
        plan.host.busy = False
        ids = plan.host.ids.numpy()
        eids = plan.host.upload.numpy()[2 * len(ids) :].reshape(ids.shape)
        released: list[Slots] = []
        for lane, (src, dst) in enumerate(zip(plan.src_slots, plan.dst_slots, strict=True)):
            if dst < 0:
                continue
            mapping = self._host_map[dst]
            if src >= 0 and src != dst:
                self._hold(self._host_map[src])
                released.append(mapping.copy())
                mapping[:] = self._host_map[src]
            valid = (ids[lane] >= 0) & (ids[lane] < self.num_entries)
            released.extend((eids[lane, ~valid], plan.host.replaced[lane].numpy()))
            # Apply duplicate IDs in exactly the order used by scatter.
            for index, eid in zip(ids[lane, valid], eids[lane, valid], strict=True):
                mapping[index] = eid
        if released:
            self._release(np.concatenate(released), delta.event)

    def collect_completed(self, *, wait: bool = False) -> None:
        """Reconcile finished FIFO deltas, optionally draining them for explicit shutdown or inspection."""
        while self._pending:
            if wait:
                self._flush_one()
                continue
            delta = self._pending[0]
            if isinstance(delta, SparseWritePlan) and delta.event is not None and not delta.event.query():
                break
            self._apply(self._pending.popleft())

    def _flush_one(self) -> None:
        delta = self._pending.popleft()
        if delta.event is not None:
            delta.event.synchronize()
        self._apply(delta)

    def abort_step(self, plan: SparseWritePlan, stream: torch.cuda.Stream | None = None) -> None:
        """Restore pre-step maps and release private leases after cancellation."""
        if plan is not self._plan:
            raise ValueError("plan is foreign or already consumed")
        stream = self._stream(stream if stream is not None else plan.stream)
        self.collect_completed(wait=True)
        # Scatter writes only private payloads, so the pre-step map also restores in-place versions.
        with stream_scope(stream):
            for dst in set(plan.dst_slots):
                if dst >= 0:
                    self.entry_map[dst].copy_(torch.tensor(self._host_map[dst], device=self.entries.device))
        event = self._record(stream)
        plan.host.busy = False
        plan.host.fence = event
        self._release(plan.allocated, event)
        self._plan = None

    def _pending_slots(self, selected: set[int]) -> bool:
        return any(selected.intersection(item.slots) for item in self._pending)

    def retire_slots(
        self, slots: Sequence[int] | Slots, stream: torch.cuda.Stream | None = None, *, wait: bool = False
    ) -> None:
        """Retire behind page-reader fences; reconcile host holds after earlier scatter deltas."""
        selected = {slot for slot in self._slots(slots) if slot >= 0}
        if not selected:
            return
        if self._plan is not None and selected.intersection(self._plan.slots):
            raise RuntimeError("cannot release slots referenced by an uncommitted plan")
        stream = self._stream(stream)
        with stream_scope(stream):
            for slot in selected:
                self.entry_map[slot].fill_(-1)
        event = self._record(stream)
        retirement = _Retirement(tuple(selected), event)
        self.collect_completed()
        if self._pending_slots(selected):
            self._pending.append(retirement)
        else:
            self._apply(retirement)
        while wait and self._pending_slots(selected):
            self._flush_one()

    def copy_slots(
        self, rows: Sequence[int] | Slots, slots: Sequence[int] | Slots, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Share source entry payloads, retaining them before releasing any overlapping destination."""
        pairs = [(s, d) for s, d in zip(self._slots(rows), self._slots(slots), strict=True) if d >= 0 and s != d]
        if not pairs:
            return
        if self._plan is not None:
            raise ValueError("commit or abort the prepared step before copying slots")
        assert all(source >= 0 for source, _ in pairs)
        assert len({destination for _, destination in pairs}) == len(pairs)
        stream = self._stream(stream)
        self.collect_completed()
        touched = {slot for pair in pairs for slot in pair}
        # Drain the FIFO through the last overlapping write or retirement so _host_map[sources] is current.
        # Later steps touching unrelated slots can stay queued.
        while self._pending_slots(touched):
            self._flush_one()
        sources, destinations = np.asarray(pairs, dtype=np.int64).T
        inherited = self._host_map[sources]
        with stream_scope(stream):
            rows_dev, slots_dev = upload(pairs, self.entries.device).unbind(1)
            self.entry_map.index_copy_(0, slots_dev, self.entry_map.index_select(0, rows_dev))
        event = self._record(stream)
        self._hold(inherited)
        self._release(self._host_map[destinations], event)
        self._host_map[destinations] = inherited

    def gather(self, slots: torch.Tensor, ids: torch.Tensor, *, check_bounds: bool = False) -> torch.Tensor:
        return sparse_entry_gather(self.entries, self.entry_map, slots, ids, check_bounds)

    def materialize(self, slots: torch.Tensor) -> torch.Tensor:
        return sparse_entry_materialize(self.entries, self.entry_map, slots).movedim(1, self.dim + 1).contiguous()
