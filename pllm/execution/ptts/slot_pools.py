"""Slot-addressed field storage shared by versioned PTTS state and transient hidden rows.

SlotPools keeps the field tensors and CUDA event objects; Rust owns holds, generations and reuse fences.
PageBundleArena and vLLM hidden-row capture share the same numeric pool implementation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import prod

import numpy as np
import numpy.typing as npt
import torch

from pllm import _core
from pllm.contracts.tensor_layout import TensorFieldSpec, TensorLayoutSpec
from pllm.execution.admission import WindowBackpressure
from pllm.execution.ptts.page_bundle_planning import page_stride_bytes, sparse_entry_capacity
from pllm.execution.ptts.page_events import PageEvents as PageEvents
from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool
from pllm.execution.sparse_field import SparseFieldPool, sparse_allocations, sparse_tensor, sparse_version
from pllm.kernels.page_copy import copy_pages


@dataclass(frozen=True, slots=True)
class PageSlot:
    slot_id: int
    generation: int


Slots = npt.NDArray[np.int64]


class TailBounds:
    """A physical tail pool's device watermarks and host-side invalidations by other writers."""

    def __init__(self, pool: torch.Tensor, untrusted_through: Slots | None = None) -> None:
        self.values = torch.full((len(pool), 2), -2, dtype=torch.long, device=pool.device)
        self._untrusted_through = (
            np.full(len(pool), -1, dtype=np.int64) if untrusted_through is None else untrusted_through
        )
        self.raw_alias = False

    def invalidate_device(self, slots: Sequence[int]) -> None:
        """Order watermark resets on the stream performing the page writes."""
        for slot in slots:
            if slot >= 0:
                self.values[slot, 0] = -2

    def generations(self, slots: Slots, generations: Slots) -> Slots:
        """A negative generation tells append to clear the whole remaining suffix."""
        if self.raw_alias:
            return np.full_like(generations, -1)
        return np.where(generations <= self._untrusted_through[slots], -1, generations)


def _dense_slab(field: TensorFieldSpec, capacity: int, device: torch.device, *, pinned: bool = False) -> torch.Tensor:
    size = field.dtype.itemsize
    stride = page_stride_bytes(field) // size
    alignment = max(field.alignment_bytes // size, 1)
    data = torch.zeros(capacity * stride + alignment - 1, dtype=field.dtype.torch, device=device, pin_memory=pinned)
    offset = (-data.data_ptr() // size) % alignment
    return (
        data[offset : offset + capacity * stride]
        .view(capacity, stride)[:, : prod(field.shape)]
        .view(capacity, *field.shape)
    )


class SlotPools:
    """Stable field storage shared by versioned state and transient hidden rows.

    Allocate each producer batch from free slots; allocation owns the first hold
    and orders the writer after prior releases. Readers add holds before the
    producer releases, wait for producer completion, and release with their own
    completion events. Hold/release take [rows, fields] slot matrices; tensor/views
    check allocation generations. Callers serialize ownership changes and keep
    storage alive until GPU work completes.
    """

    def __init__(
        self,
        layout: TensorLayoutSpec,
        capacities: tuple[int, ...],
        device: torch.device,
        *,
        host: bool = False,
        map_host: Callable[[torch.Tensor], torch.Tensor] | None = None,
        writer_fields: tuple[int, ...] = (),
    ) -> None:
        self.capacities = capacities
        self.layout = layout
        self.writer_fields = writer_fields
        self._host_tensors: list[torch.Tensor] = []
        tensors: list[torch.Tensor] = []
        for field, capacity in zip(layout.fields, capacities, strict=True):
            if field.sparse_dim is not None and device.type in ("cuda", "cpu") and not host:
                tensors.append(torch.empty((0, *field.shape), device=device, dtype=field.dtype.torch))
                continue
            mapped = host and device.type == "cuda"
            try:
                pool = _dense_slab(field, capacity, torch.device("cpu") if mapped else device, pinned=mapped)
                if mapped:
                    assert map_host is not None
                    self._host_tensors.append(pool)
                    pool = map_host(pool)
            except RuntimeError as error:
                if not mapped:
                    raise
                raise ValueError(
                    "host state does not fit pinned memory or UVA is unavailable; "
                    'reduce the table or use placement="device"'
                ) from error
            tensors.append(pool)
        self.leased_tensors = tuple(tensors)
        self.tail_bounds: dict[int, TailBounds] = {}
        self._raw_fields: set[int] = set()
        self._borrow_cutoffs: dict[int, Slots] = {}
        self.sparse: dict[int, SparseFieldPool] = {}
        self.sparse_entries: dict[int, SparseEntryPool] = {}
        self._sparse_pages: dict[tuple[int, int], torch.Tensor] = {}
        for index, (field, capacity) in enumerate(zip(layout.fields, capacities, strict=True)):
            if field.sparse_dim is not None and device.type == "cuda" and not host:
                count = field.shape[field.sparse_dim]
                self.sparse_entries[index] = SparseEntryPool(
                    field.shape,
                    field.sparse_dim,
                    capacity,
                    sparse_entry_capacity(capacity, count),
                    dtype=field.dtype.torch,
                    device=device,
                )
            # Eager CPU dispatch retains private entry-granular tensor handles.
            if field.sparse_dim is not None and device.type == "cpu" and not host:
                pool = SparseFieldPool(
                    torch.zeros(field.shape, dtype=field.dtype.torch),
                    field.sparse_dim,
                    # Reserve seed, all C page slots, and live recurrence/swap working versions.
                    capacity=max((capacity + 4) * field.shape[field.sparse_dim], 1),
                )
                self.sparse[index] = pool
                self._sparse_pages[index, -1] = sparse_tensor(pool.initial_version())
        self.ledger = _core.SlotLedger(list(capacities))
        self._indirect_fields = (*self.sparse_entries, *self.sparse)
        for field_id in self._indirect_fields:
            self.ledger.track_releases(field_id)
        self._events = PageEvents()

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Unrestricted physical storage. Slot-aware kernels use leased_tensors and maintain the watermarks."""
        self._expose_storage()
        for field in (*self.sparse_entries, *self.sparse):
            self.dense_pool(field)
        return self.leased_tensors

    @property
    def host_tensors(self) -> Sequence[torch.Tensor]:
        """Unrestricted CPU aliases of UVA-mapped storage."""
        if self._host_tensors:
            self._expose_storage()
        return self._host_tensors

    def _expose_storage(self) -> None:
        if len(self._raw_fields) < len(self.leased_tensors):
            self._raw_fields.update(range(len(self.leased_tensors)))
            for bounds in self.tail_bounds.values():
                bounds.raw_alias = True

    def track_tail(self, field: int) -> TailBounds:
        """Bind all decode readers of this field to the same physical-page watermarks."""
        if field not in self.tail_bounds:
            pool = self.dense_pool(field)
            self.tail_bounds[field] = TailBounds(pool, self._cutoffs(field))
            self.tail_bounds[field].raw_alias = field in self._raw_fields
        return self.tail_bounds[field]

    def raw_pool(self, field: int) -> torch.Tensor:
        """Unrestricted pool aliases can outlive a write, so their tail suffix must be checked on every decode."""
        self._raw_fields.add(field)
        if field in self.tail_bounds:
            self.tail_bounds[field].raw_alias = True
        return self.dense_pool(field).detach()

    def _cutoffs(self, field: int) -> Slots:
        if field not in self._borrow_cutoffs:
            self._borrow_cutoffs[field] = np.full(self.capacities[field], -1, dtype=np.int64)
        return self._borrow_cutoffs[field]

    def invalidate_tail(self, field: int, slots: int | Slots, generations: int | Slots) -> None:
        """Record writable aliases even when the field has no decode reader yet."""
        # An alias can dirty its allocation after append. Its successor may still see that stale bound.
        self._cutoffs(field)[slots] = generations + 1

    def free_count(self, field: int) -> int:
        """Slots available for allocation, possibly still awaiting GPU completion."""
        return self.ledger.free_count(field)

    def allocate(self, field: int, count: int, stream: torch.cuda.Stream | None) -> tuple[Slots, Slots]:
        """Lease free pages and enqueue the Rust ledger's prior-reader dependencies."""
        try:
            slots, generations, waits, retained = self.ledger.allocate(field, count, self._events.completed())
        except _core.PageCapacity as error:
            raise WindowBackpressure(str(error)) from error
        self._events.order(waits, stream)
        self._events.retain(retained)
        return slots, generations

    def tensor(self, field: int, page: PageSlot, *, writable: bool = True) -> torch.Tensor:
        """Borrow one live allocation; the caller retains its hold while using the view."""
        self.ledger.check_page(field, page.slot_id, page.generation)
        if writable:
            self.invalidate_tail(field, page.slot_id, page.generation)
        return self.sparse_view(field, page.slot_id, writable=writable)

    def copy_from(self, field: int, source: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor) -> None:
        """Copy selected source rows into leased slots; negative destinations disable padded entries."""
        if field in self.sparse_entries:
            entries = self.sparse_entries[field]
            source_rows, destinations = rows.cpu(), slots.cpu()
            if source is self.leased_tensors[field]:
                entries.copy_slots(source_rows, destinations)
            else:
                for row, target in zip(source_rows.unbind(), destinations.unbind(), strict=True):
                    if target >= 0:
                        entries.init_dense_slot(int(target), source[int(row)])
            return
        if field in self.sparse:
            # Drop the previous destination handle before allocating its replacement.
            selected = [
                self.sparse_view(field, int(row)) if source is self.leased_tensors[field] else source[int(row)]
                for row in (int(row) for row in rows.unbind())
            ]
            for value, slot in zip(selected, (int(slot) for slot in slots.unbind()), strict=True):
                if slot < 0:
                    continue
                self._sparse_pages.pop((field, slot), None)
                version = sparse_version(value)
                pool = self.sparse[field]
                if version is not None and version.pool is pool:
                    self._sparse_pages[field, slot] = sparse_tensor(pool.fork(version))
                else:
                    seed = sparse_version(self._sparse_pages[field, -1])
                    assert seed is not None
                    self._sparse_pages[field, slot] = sparse_tensor(pool.write_dense(seed, value))
            return
        destination = self.dense_pool(field)
        bounds = self.tail_bounds.get(field)
        copy_pages(source, destination, rows, slots, None if bounds is None else bounds.values)

    def views(
        self, slots: Slots, generations: Slots, *, host: bool = False, writable: bool = True, initialize: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """One tensor view per field of a version, after checking none of its pages was reclaimed.

        An older version keeps no pages for its writer fields (AdamW's step and moments); their views are meta
        placeholders with the field's shape, which fail on any read.
        """
        live = self.ledger.live(slots, generations)
        assert all(alive or field in self.writer_fields for field, alive in enumerate(live))
        if writable:
            for field, alive in enumerate(live):
                if alive:
                    self.invalidate_tail(field, int(slots[field]), int(generations[field]))
        tensors = self._host_tensors if host and self._host_tensors else self.leased_tensors
        return tuple(
            self.sparse_view(field, slot, writable=writable and not initialize)
            if alive and (field in self.sparse or field in self.sparse_entries)
            else tensor[slot]
            if alive
            else torch.empty(tensor.shape[1:], dtype=tensor.dtype, device="meta")
            for field, (tensor, slot, alive) in enumerate(zip(tensors, slots.tolist(), live, strict=True))
        )

    def sparse_view(self, field: int, slot: int, *, writable: bool = True) -> torch.Tensor:
        """Borrow a private page handle after the caller has authorized its slot."""
        if field in self.sparse_entries:
            if not writable:
                entries = self.sparse_entries[field]
                entries.order()
                slots = torch.tensor([slot], dtype=torch.long, device=entries.entries.device)
                return entries.materialize(slots)[0]
            # A borrowed tensor must preserve writes through the view.
            return self.dense_pool(field)[slot]
        if field not in self.sparse:
            return self.leased_tensors[field][slot]
        key = field, slot
        if key not in self._sparse_pages:
            seed = sparse_version(self._sparse_pages[field, -1])
            assert seed is not None
            self._sparse_pages[key] = sparse_tensor(self.sparse[field].fork(seed))
        return self._sparse_pages[key]

    def zero_slots(self, field: int, slots: torch.Tensor) -> None:
        if field in self.sparse_entries:
            self.sparse_entries[field].init_zero_slots(slots.cpu())
            return
        if field in self.sparse:
            for slot in (int(slot) for slot in slots.unbind()):
                self._sparse_pages.pop((field, slot), None)
            return
        self.dense_pool(field).index_fill_(0, slots, 0)

    def dense_pool(self, field: int) -> torch.Tensor:
        """Materialize a field before handing its stable storage to dense kernels."""
        if field not in self.sparse_entries and field not in self.sparse:
            return self.leased_tensors[field]
        dense = _dense_slab(self.layout.fields[field], self.capacities[field], self.leased_tensors[field].device)
        if field in self.sparse_entries:
            pool = self.sparse_entries[field]
            live = pool.live_slots
            pool.order()
            if live:
                slots = torch.tensor(live, dtype=torch.int64, device=pool.entries.device)
                dense.index_copy_(0, slots, pool.materialize(slots))
                pool.release_slots(live)
            del self.sparse_entries[field]
        if field in self.sparse:
            for (index, slot), value in tuple(self._sparse_pages.items()):
                if index == field:
                    if slot >= 0:
                        dense[slot].copy_(value)
                    del self._sparse_pages[index, slot]
            del self.sparse[field]
        self.leased_tensors = (*self.leased_tensors[:field], dense, *self.leased_tensors[field + 1 :])
        return dense

    def cpu_sparse_allocations(self, field: int) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        """Distinct immutable maps and dense values currently owned by the field's page handles."""
        maps: set[tuple[int, int]] = set()
        values: set[tuple[int, int]] = set()
        for (index, _), page in self._sparse_pages.items():
            if index == field:
                mapping, cached = sparse_allocations(page)
                maps.add(mapping)
                if cached is not None:
                    values.add(cached)
        return maps, values

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Retain dense and indirect storage on every declared consumer stream."""
        for tensor in self.leased_tensors:
            tensor.record_stream(stream)
        for bounds in self.tail_bounds.values():
            bounds.values.record_stream(stream)
        for pool in self.sparse_entries.values():
            pool.entry_map.record_stream(stream)
            pool.entries.record_stream(stream)

    def hold(self, slots: Slots) -> None:
        """Add a batch of holders, including repeated shared pages."""
        self.ledger.hold(slots)

    def release(self, slots: Slots, completion: torch.cuda.Event | None = None) -> None:
        """Drop holders, retaining completion objects until Rust permits physical reuse."""
        completed = self._events.completed()
        retained = self.ledger.release(slots, self._events.add(completion), completed)
        self._events.retain(retained)
        if self._indirect_fields:
            self.reclaim(self._events)

    def reclaim(self, events: PageEvents) -> None:
        """Drop only the final physical hold, ordering map writes after every page reader."""
        retired: dict[int, list[int]] = {}
        for field, slot, waits in self.ledger.take_releases():
            if field in self.sparse_entries:
                stream = torch.cuda.current_stream(self.sparse_entries[field].entries.device)
                events.order(np.asarray(waits, dtype=np.int64), stream)
                retired.setdefault(field, []).append(slot)
            else:
                self._sparse_pages.pop((field, slot), None)
        for field, slots in retired.items():
            self.sparse_entries[field].retire_slots(slots)
