"""Own sparse entry leases outside capture and reconcile fenced device deltas.

Only gather, scatter and materialize run inside graphs. A serialized host caller
prepares leases before replay and commits the tiny delta after each replay.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch

from pllm import _core
from pllm.execution.ptts.page_events import PageEvents, Slots
from pllm.kernels.sparse_entry import sparse_entry_gather, sparse_entry_materialize, sparse_entry_scatter


@dataclass(eq=False)
class _HostStep:
    upload: torch.Tensor
    ids: torch.Tensor
    replaced: torch.Tensor
    busy: bool = False
    fence: torch.cuda.Event | None = None


class SparseStepBuffers:
    """Stable device operands and fenced host staging for overlapping replays."""

    def __init__(self, device: torch.device, lanes: int, max_writes: int, depth: int) -> None:
        self.sources = torch.full((lanes,), -1, device=device, dtype=torch.long)
        self.destinations = torch.full_like(self.sources, -1)
        self.new_eids = torch.full((lanes, max_writes), -1, device=device, dtype=torch.long)
        self.written_ids = torch.full_like(self.new_eids, -1)
        self.out_replaced = torch.full_like(self.new_eids, -1)
        self.host = [
            _HostStep(
                torch.empty(lanes * (2 + max_writes), dtype=torch.long, pin_memory=device.type == "cuda"),
                torch.empty((lanes, max_writes), dtype=torch.long, pin_memory=device.type == "cuda"),
                torch.empty((lanes, max_writes), dtype=torch.long, pin_memory=device.type == "cuda"),
            )
            for _ in range(depth)
        ]


@dataclass(eq=False)
class SparseWritePlan:
    """Private entry leases and fixed device buffers for one execution and commit."""

    src_slots: tuple[int, ...]
    dst_slots: tuple[int, ...]
    sources: torch.Tensor
    destinations: torch.Tensor
    new_eids: torch.Tensor
    out_replaced: torch.Tensor
    allocated: Slots
    host: _HostStep
    stream: torch.cuda.Stream | None


@dataclass
class _Delta:
    plan: SparseWritePlan
    ids: torch.Tensor
    replaced: torch.Tensor
    event: torch.cuda.Event | None


@dataclass
class _Retirement:
    slots: tuple[int, ...]
    event: torch.cuda.Event | None


HostSlots = Sequence[int] | Slots | torch.Tensor


def _stream_scope(stream: torch.cuda.Stream | None) -> AbstractContextManager[None]:
    return nullcontext() if stream is None else torch.cuda.stream(stream)


def _host_slots(slots: HostSlots) -> tuple[int, ...]:
    if isinstance(slots, torch.Tensor):
        if slots.device.type != "cpu" or slots.ndim != 1:
            raise ValueError("host bookkeeping requires one-dimensional CPU slots")
        return tuple(int(slot) for slot in slots.unbind())
    return tuple(int(slot) for slot in slots)


def _active_lanes(sources: tuple[int, ...], destinations: tuple[int, ...], *, sequential: bool) -> int:
    active = [(s, d) for s, d in zip(sources, destinations, strict=True) if d >= 0]
    chains: list[tuple[int, int]] = active
    if sequential:
        chains = []
        for dst, chain in groupby(active, key=lambda pair: pair[1]):
            chains.append(next(chain))
            if any(src != dst for src, _ in chain):
                raise ValueError("sequential writes must continue from the preceding destination")
    dsts = {dst for _, dst in chains}
    if len(dsts) != len(chains):
        raise ValueError("step needs distinct destinations")
    if any(src in dsts and src != dst for src, dst in chains):
        raise ValueError("a destination cannot alias another lane's source")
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
        self._host_map = np.full((slot_capacity, self.num_entries), -1, dtype=np.int64)
        self._entry_ledger = _core.SlotLedger([entry_capacity])
        self._events = PageEvents()
        self._pending: deque[_Delta | _Retirement] = deque()
        self._plans: set[SparseWritePlan] = set()
        self._zero_eid: int | None = None
        self._zero_holds = 0
        self._ready: torch.cuda.Event | None = None
        if self.entries.is_cuda:
            self._ready = self._record(torch.cuda.current_stream(device))

    @property
    def free_entries(self) -> int:
        return self._entry_ledger.free_count(0)

    @property
    def live_entries(self) -> int:
        return self.entry_capacity - self.free_entries

    @property
    def live_slots(self) -> tuple[int, ...]:
        """Host-known live maps, after waiting for outstanding writes."""
        self._flush()
        return tuple(int(slot) for slot in np.flatnonzero(np.any(self._host_map >= 0, axis=1)))

    def _stream(self, stream: torch.cuda.Stream | None) -> torch.cuda.Stream | None:
        if not self.entries.is_cuda:
            return None
        stream = stream if stream is not None else torch.cuda.current_stream(self.entries.device)
        with _stream_scope(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("entry ownership operations must run outside CUDA Graph capture")
        if self._ready is not None:
            stream.wait_event(self._ready)
        self.entry_map.record_stream(stream)
        self.entries.record_stream(stream)
        return stream

    def order(self, stream: torch.cuda.Stream | None = None) -> None:
        """Order a consumer after the last host-issued producer without waiting."""
        self._stream(stream)

    @staticmethod
    def _record(stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
        if stream is None:
            return None
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def _allocate(self, count: int, stream: torch.cuda.Stream | None) -> Slots:
        while self.free_entries < count and self._pending:
            self._flush_one()
        try:
            slots, _, waits, retained = self._entry_ledger.allocate(0, count, self._events.completed())
        except _core.PageCapacity as error:
            raise RuntimeError(f"sparse entry capacity exhausted: need {count}, free {self.free_entries}") from error
        try:
            self._events.order(waits, stream)
        except Exception:
            # Allocation consumed the old fences. Finish their readers before returning these leases.
            for key in waits.tolist():
                event = self._events.get(key)
                assert event is not None
                event.synchronize()
            self._release(slots, None)
            raise
        self._events.retain(retained)
        return slots

    def _rollback_allocation(self, allocated: Slots, stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
        """Recycle unpublished entries after staging or restoring their previous contents."""
        try:
            fence = self._record(stream)
        except Exception:
            # A failed event allocation still leaves any queued copies using these entries.
            if stream is not None:
                stream.synchronize()
            fence = None
        self._ready = fence
        self._release(allocated, fence)
        return fence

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

    def _slots(self, slots: HostSlots) -> tuple[int, ...]:
        result = _host_slots(slots)
        if any(slot >= len(self._host_map) for slot in result):
            raise ValueError("slot exceeds pool capacity")
        return result

    def init_zero_slots(self, slots: HostSlots, stream: torch.cuda.Stream | None = None) -> None:
        """Admit all selected slots using one shared, immutable zero payload."""
        selected = tuple(dict.fromkeys(slot for slot in self._slots(slots) if slot >= 0))
        if not selected:
            return
        stream = self._stream(stream)
        self.release_slots(selected, stream)
        if self._zero_eid is None:
            allocated = self._allocate(1, stream)
            self._zero_eid = int(allocated[0])
            self._zero_holds = 1
            holds = len(selected) * self.num_entries - 1
            with _stream_scope(stream):
                self.entries[self._zero_eid].zero_()
        else:
            holds = len(selected) * self.num_entries
        eid = self._zero_eid
        self._hold(np.full((holds, 1), eid, dtype=np.int64))
        with _stream_scope(stream):
            for slot in selected:
                self.entry_map[slot].fill_(eid)
                self._host_map[slot].fill(eid)
        self._ready = self._record(stream)

    def init_dense_slot(self, slot: int, dense_tensor: torch.Tensor, stream: torch.cuda.Stream | None = None) -> None:
        """Stage a complete replacement before changing any live map or payload."""
        self._slots((slot,))
        if slot < 0 or tuple(dense_tensor.shape) != self.shape or dense_tensor.dtype != self.entries.dtype:
            raise ValueError("dense initialization requires a valid slot and matching shape/dtype")
        if dense_tensor.is_meta:
            raise ValueError("dense initialization requires tensor data on CPU or CUDA")
        if any(slot in (*p.src_slots, *p.dst_slots) for p in self._plans):
            raise RuntimeError("cannot replace slots referenced by an uncommitted plan")
        stream = self._stream(stream)
        device = self.entries.device
        with _stream_scope(stream):
            payload = dense_tensor.to(device).movedim(self.dim, 0).contiguous()
            self._flush()
            old = self._host_map[slot].copy()
            need = max(self.num_entries - self.free_entries, 0)
            reusable = np.empty(0, dtype=np.int64)
            if need:
                other = np.concatenate((self._host_map[:slot].ravel(), self._host_map[slot + 1 :].ravel()))
                reusable = np.setdiff1d(old[old >= 0], other)[:need]
                if len(reusable) != need:
                    raise RuntimeError(f"sparse entry capacity exhausted: need {self.num_entries} private entries")
            reuse_ids = torch.tensor(reusable, device=device)
            saved = self.entries.index_select(0, reuse_ids)
            saved_map = self.entry_map[slot].clone()
            allocated = self._allocate(self.num_entries - need, stream)
            try:
                mapping = np.concatenate((reusable, allocated))
                ids = torch.tensor(mapping, device=device)
                self.entries.index_copy_(0, ids, payload)
                self.entry_map[slot].copy_(ids)
                event = self._record(stream)
            except Exception:
                try:
                    if need:
                        self.entries.index_put_((reuse_ids,), saved)
                    self.entry_map[slot] = saved_map
                finally:
                    self._rollback_allocation(allocated, stream)
                raise
        self._hold(reusable)
        self._release(old, event)
        if self._zero_eid in reusable:
            self._zero_eid = None
            self._zero_holds = 0
        self._host_map[slot] = mapping
        self._ready = event

    def step_buffers(self, lanes: int, max_writes: int) -> SparseStepBuffers:
        """Reserve fixed device addresses and four in-flight host transfers before capture."""
        return SparseStepBuffers(self.entries.device, lanes, max_writes, depth=4)

    def prepare_step(
        self, src_slots: HostSlots, dst_slots: HostSlots, max_writes: int, stream: torch.cuda.Stream | None = None
    ) -> SparseWritePlan:
        """Prepare a standalone step. Recurring executors reuse step_buffers instead."""
        if max_writes < 0:
            raise ValueError("max_writes must be nonnegative")
        with _stream_scope(stream):
            buffers = SparseStepBuffers(self.entries.device, len(src_slots), max_writes, depth=1)
        return self.prepare_step_into(buffers, src_slots, dst_slots, stream)

    def _take_host_stage(self, buffers: SparseStepBuffers) -> _HostStep:
        host = next((h for h in buffers.host if not h.busy and (h.fence is None or h.fence.query())), None)
        while host is None and self._pending:
            self._flush_one()
            host = next((h for h in buffers.host if not h.busy and (h.fence is None or h.fence.query())), None)
        if host is None:
            host = buffers.host[0]
            assert not host.busy and host.fence is not None
            host.fence.synchronize()
        return host

    def prepare_step_into(
        self,
        buffers: SparseStepBuffers,
        src_slots: HostSlots,
        dst_slots: HostSlots,
        stream: torch.cuda.Stream | None = None,
        *,
        sequential: bool = False,
    ) -> SparseWritePlan:
        """Stage leases at fixed addresses; sequential tokens may extend their own destination."""
        sources, destinations = self._slots(src_slots), self._slots(dst_slots)
        lanes, max_writes = buffers.new_eids.shape
        if len(sources) != len(destinations) or len(sources) > lanes:
            raise ValueError("step needs equal lane counts within its reserved capacity")
        active = _active_lanes(sources, destinations, sequential=sequential)
        if self._plans:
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
            with _stream_scope(stream):
                buffers.sources.copy_(host.upload[:lanes], non_blocking=True)
                buffers.destinations.copy_(host.upload[lanes : lanes * 2], non_blocking=True)
                buffers.new_eids.copy_(host.upload[lanes * 2 :].view(lanes, max_writes), non_blocking=True)
                buffers.written_ids.fill_(-1)
                buffers.out_replaced.fill_(-1)
                plan = SparseWritePlan(
                    sources,
                    destinations,
                    buffers.sources,
                    buffers.destinations,
                    buffers.new_eids,
                    buffers.out_replaced,
                    allocated,
                    host,
                    stream,
                )
                self._ready = self._record(stream)
                self._plans.add(plan)
                host.busy = True
            return plan
        except Exception:
            host.fence = self._rollback_allocation(allocated, stream)
            raise

    def commit_step(
        self,
        plan: SparseWritePlan,
        ids: torch.Tensor,
        out_replaced: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Snapshot tiny deltas asynchronously; never read CUDA values on this path."""
        if plan not in self._plans:
            raise ValueError("plan is foreign or already consumed")
        if ids.shape != plan.new_eids.shape or out_replaced.shape != ids.shape:
            raise ValueError("delta shapes must match the write plan")
        if any(value.device != self.entries.device or value.dtype != torch.int64 for value in (ids, out_replaced)):
            raise ValueError("deltas must be int64 tensors on the pool device")
        stream = self._stream(stream if stream is not None else plan.stream)
        with _stream_scope(stream):
            ids_host, replaced_host = plan.host.ids, plan.host.replaced
            ids_host.copy_(ids, non_blocking=self.entries.is_cuda)
            replaced_host.copy_(out_replaced, non_blocking=self.entries.is_cuda)
            if stream is not None:
                for value in (ids, out_replaced, plan.sources, plan.destinations, plan.new_eids):
                    value.record_stream(stream)
            event = self._record(stream)
        self._pending.append(_Delta(plan, ids_host, replaced_host, event))
        self._ready = event
        self._plans.remove(plan)
        if event is None:
            self.collect_completed()

    def _apply(self, delta: _Delta | _Retirement) -> None:
        if isinstance(delta, _Retirement):
            for slot in delta.slots:
                self._release(self._host_map[slot], delta.event)
                self._host_map[slot].fill(-1)
            return
        plan = delta.plan
        plan.host.busy = False
        k_max = plan.new_eids.shape[1]
        offset = 0
        released: list[int] = []
        for lane, (src, dst) in enumerate(zip(plan.src_slots, plan.dst_slots, strict=True)):
            if dst < 0:
                continue
            if src >= 0 and src != dst:
                inherited = self._host_map[src].copy()
                self._hold(inherited)
                released.extend(int(eid) for eid in self._host_map[dst] if eid >= 0)
                self._host_map[dst] = inherited
            for k in range(k_max):
                eid = int(plan.allocated[offset + k])
                index = int(delta.ids[lane, k])
                if index < 0 or index >= self.num_entries:
                    released.append(eid)
                else:
                    self._host_map[dst, index] = eid
                replaced = int(delta.replaced[lane, k])
                if replaced >= 0:
                    released.append(replaced)
            offset += k_max
        self._release(np.asarray(released, dtype=np.int64), delta.event)

    def collect_completed(self, *, wait: bool = False) -> None:
        """Reconcile finished FIFO deltas, optionally draining them for explicit shutdown or inspection."""
        if wait:
            self._flush()
            return
        while self._pending:
            delta = self._pending[0]
            if isinstance(delta, _Delta) and delta.event is not None and not delta.event.query():
                break
            self._apply(self._pending.popleft())

    def apply_completed(self) -> None:
        self.collect_completed()

    def _flush_one(self) -> None:
        delta = self._pending.popleft()
        if delta.event is not None:
            delta.event.synchronize()
        self._apply(delta)

    def _flush(self) -> None:
        while self._pending:
            self._flush_one()

    def abort_step(self, plan: SparseWritePlan, stream: torch.cuda.Stream | None = None) -> None:
        """Restore pre-step maps and release private leases after cancellation."""
        if plan not in self._plans:
            raise ValueError("plan is foreign or already consumed")
        stream = self._stream(stream if stream is not None else plan.stream)
        self._flush()
        # Scatter writes only private payloads, so the pre-step map also restores in-place versions.
        with _stream_scope(stream):
            for dst in set(plan.dst_slots):
                if dst >= 0:
                    self.entry_map[dst].copy_(torch.tensor(self._host_map[dst], device=self.entries.device))
        event = self._record(stream)
        plan.host.busy = False
        plan.host.fence = event
        self._release(plan.allocated, event)
        self._ready = event
        self._plans.remove(plan)

    def _pending_slots(self, selected: set[int]) -> bool:
        for item in self._pending:
            if isinstance(item, _Retirement):
                if selected.intersection(item.slots):
                    return True
            elif selected.intersection(item.plan.src_slots) or selected.intersection(item.plan.dst_slots):
                return True
        return False

    def release_slots(self, slots: HostSlots, stream: torch.cuda.Stream | None = None) -> None:
        """Retire selected maps and settle deltas that reference their slots."""
        selected = {slot for slot in self._slots(slots) if slot >= 0}
        self.retire_slots(tuple(selected), stream)
        while self._pending_slots(selected):
            self._flush_one()

    def retire_slots(self, slots: HostSlots, stream: torch.cuda.Stream | None = None) -> None:
        """Retire behind page-reader fences; reconcile host holds after earlier scatter deltas."""
        selected = tuple(dict.fromkeys(s for s in self._slots(slots) if s >= 0))
        if not selected:
            return
        if any(set(selected).intersection((*p.src_slots, *p.dst_slots)) for p in self._plans):
            raise RuntimeError("cannot release slots referenced by an uncommitted plan")
        stream = self._stream(stream)
        with _stream_scope(stream):
            for slot in selected:
                self.entry_map[slot].fill_(-1)
        event = self._record(stream)
        retirement = _Retirement(selected, event)
        self.collect_completed()
        if self._pending_slots(set(selected)):
            self._pending.append(retirement)
        else:
            self._apply(retirement)
        self._ready = event

    def copy_slots(self, rows: HostSlots, slots: HostSlots, stream: torch.cuda.Stream | None = None) -> None:
        """Share source entry payloads, retaining them before releasing any overlapping destination."""
        pairs = [(s, d) for s, d in zip(self._slots(rows), self._slots(slots), strict=True) if d >= 0 and s != d]
        if not pairs:
            return
        if self._plans or any(s < 0 for s, _ in pairs) or len({d for _, d in pairs}) != len(pairs):
            raise ValueError("slot copies require live sources, distinct destinations and no outstanding plan")
        stream = self._stream(stream)
        self._flush()
        inherited = [self._host_map[s].copy() for s, _ in pairs]
        with _stream_scope(stream):
            sources, destinations = torch.tensor(pairs, device=self.entries.device).unbind(1)
            self.entry_map.index_copy_(0, destinations, self.entry_map.index_select(0, sources))
        event = self._record(stream)
        for mapping in inherited:
            self._hold(mapping)
        for (_, dst), mapping in zip(pairs, inherited, strict=True):
            self._release(self._host_map[dst], event)
            self._host_map[dst] = mapping
        self._ready = event

    def gather(self, slots: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return sparse_entry_gather(self.entries, self.entry_map, slots, ids)

    def scatter(self, plan: SparseWritePlan, ids: torch.Tensor, values: torch.Tensor) -> None:
        """Execute only device work; values have shape [lanes, k, *entry_shape]."""
        sparse_entry_scatter(
            self.entries,
            self.entry_map,
            plan.sources,
            plan.destinations,
            ids,
            values,
            plan.new_eids,
            plan.out_replaced,
        )

    def materialize(self, slots: torch.Tensor) -> torch.Tensor:
        return sparse_entry_materialize(self.entries, self.entry_map, slots).movedim(1, self.dim + 1).contiguous()
