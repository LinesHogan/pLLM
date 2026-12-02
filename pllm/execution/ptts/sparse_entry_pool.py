"""Own sparse entry leases outside capture and reconcile fenced device deltas.

Only gather, scatter and materialize run inside graphs. A serialized host caller
prepares leases before replay and commits the tiny delta after each replay.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import numpy as np
import torch

from pllm import _core
from pllm.execution.ptts.page_events import PageEvents, Slots
from pllm.kernels.sparse_entry import sparse_entry_gather, sparse_entry_materialize, sparse_entry_scatter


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
    stream: torch.cuda.Stream | None


@dataclass
class _Delta:
    plan: SparseWritePlan
    ids: torch.Tensor
    replaced: torch.Tensor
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
        self._pending: deque[_Delta] = deque()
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
        self._events.order(waits, stream)
        self._events.retain(retained)
        return slots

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

    def _reclaimable_for_slot(self, slot: int) -> int:
        """Unique entries held solely by `slot` that releasing it would return to the free pool."""
        owned = {int(eid) for eid in self._host_map[slot] if eid >= 0}
        if not owned:
            return 0
        other = {
            int(eid) for idx in range(len(self._host_map)) if idx != slot for eid in self._host_map[idx] if eid >= 0
        }
        return len(owned - other)

    def init_dense_slot(self, slot: int, dense_tensor: torch.Tensor, stream: torch.cuda.Stream | None = None) -> None:
        """Admit one dense value with contiguous payloads along the sparse axis."""
        self._slots((slot,))
        if slot < 0 or tuple(dense_tensor.shape) != self.shape or dense_tensor.dtype != self.entries.dtype:
            raise ValueError("dense initialization requires a valid slot and matching shape/dtype")
        if any(slot in (*p.src_slots, *p.dst_slots) for p in self._plans):
            raise RuntimeError("cannot release slots referenced by an uncommitted plan")
        stream = self._stream(stream)
        self.collect_completed()
        # Reconcile all pending deltas before estimating reclaimable capacity so entries
        # newly shared by in-flight splits are accounted for prior to releasing `slot`.
        while self._pending:
            self._flush_one()
        if self.free_entries + self._reclaimable_for_slot(slot) < self.num_entries:
            raise RuntimeError(
                f"sparse entry capacity exhausted: need {self.num_entries}, "
                f"free {self.free_entries + self._reclaimable_for_slot(slot)}"
            )
        self.release_slots((slot,), stream)
        allocated = self._allocate(self.num_entries, stream)
        with _stream_scope(stream):
            indices = torch.tensor(allocated, dtype=torch.int64, device=self.entries.device)
            self.entries.index_copy_(0, indices, dense_tensor.to(self.entries.device).movedim(self.dim, 0).contiguous())
            self.entry_map[slot].copy_(indices)
        self._host_map[slot] = allocated
        self._ready = self._record(stream)

    def prepare_step(
        self,
        src_slots: HostSlots,
        dst_slots: HostSlots,
        max_writes: int,
        stream: torch.cuda.Stream | None = None,
    ) -> SparseWritePlan:
        """Lease fixed per-lane capacity; only pressure waits for pending deltas."""
        sources, destinations = self._slots(src_slots), self._slots(dst_slots)
        active = [slot for slot in destinations if slot >= 0]
        if len(sources) != len(destinations) or max_writes < 0 or len(set(active)) != len(active):
            raise ValueError("step needs equal lane counts, distinct destinations and nonnegative max_writes")
        if any(
            dst >= 0 and dst == src for i, dst in enumerate(destinations) for j, src in enumerate(sources) if i != j
        ):
            raise ValueError("a destination cannot alias another lane's source")
        if self._plans:
            raise RuntimeError("commit or abort the prepared step before preparing another")
        stream = self._stream(stream)
        self.collect_completed()
        allocated = self._allocate(len(active) * max_writes, stream)
        host_eids = np.full((len(sources), max_writes), -1, dtype=np.int64)
        offset = 0
        for lane, dst in enumerate(destinations):
            if dst >= 0:
                host_eids[lane] = allocated[offset : offset + max_writes]
                offset += max_writes
        with _stream_scope(stream):
            new_eids = torch.tensor(host_eids, device=self.entries.device)
            plan = SparseWritePlan(
                sources,
                destinations,
                torch.tensor(sources, dtype=torch.int64, device=self.entries.device),
                torch.tensor(destinations, dtype=torch.int64, device=self.entries.device),
                new_eids,
                torch.full_like(new_eids, -1),
                allocated,
                stream,
            )
        self._plans.add(plan)
        self._ready = self._record(stream)
        return plan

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
            ids_host = torch.empty(ids.shape, dtype=torch.int64, pin_memory=self.entries.is_cuda)
            replaced_host = torch.empty_like(ids_host, pin_memory=self.entries.is_cuda)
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

    def _apply(self, delta: _Delta) -> None:
        plan = delta.plan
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

    def collect_completed(self) -> None:
        """Apply completed FIFO deltas without waiting on the device."""
        while self._pending:
            delta = self._pending[0]
            if delta.event is not None and not delta.event.query():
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
        """Release private leases; callers must not abort an executed in-place write."""
        if plan not in self._plans:
            raise ValueError("plan is foreign or already consumed")
        stream = self._stream(stream if stream is not None else plan.stream)
        self._flush()
        # Restore split maps if scatter ran before cancellation. Sources remain live.
        with _stream_scope(stream):
            for src, dst in zip(plan.src_slots, plan.dst_slots, strict=True):
                if dst >= 0 and src != dst:
                    self.entry_map[dst].copy_(torch.tensor(self._host_map[dst], device=self.entries.device))
        event = self._record(stream)
        self._release(plan.allocated, event)
        self._ready = event
        self._plans.remove(plan)

    def release_slots(self, slots: HostSlots, stream: torch.cuda.Stream | None = None) -> None:
        """Flush deltas touching released slots, then retire their map holds."""
        selected = set(slot for slot in self._slots(slots) if slot >= 0)
        if any(selected.intersection((*p.src_slots, *p.dst_slots)) for p in self._plans):
            raise RuntimeError("cannot release slots referenced by an uncommitted plan")
        stream = self._stream(stream)
        while any(selected.intersection((*d.plan.src_slots, *d.plan.dst_slots)) for d in self._pending):
            self._flush_one()
        released: list[int] = []
        with _stream_scope(stream):
            for slot in selected:
                released.extend(int(eid) for eid in self._host_map[slot] if eid >= 0)
                self._host_map[slot].fill(-1)
                self.entry_map[slot].fill_(-1)
        event = self._record(stream)
        self._release(np.asarray(released, dtype=np.int64), event)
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
