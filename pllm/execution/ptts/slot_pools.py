"""Slot-addressed field storage shared by versioned PTTS state and transient hidden rows.

SlotPools keeps the field tensors and CUDA event objects; Rust owns holds, generations and reuse fences.
PageBundleArena and vLLM hidden-row capture share the same numeric pool implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod

import numpy as np
import numpy.typing as npt
import torch

from pllm import _core
from pllm.contracts.tensor_layout import TensorLayoutSpec
from pllm.execution.admission import WindowBackpressure
from pllm.execution.ptts.page_bundle_planning import page_stride_bytes, sparse_entry_capacity
from pllm.execution.ptts.page_events import PageEvents as PageEvents
from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool
from pllm.execution.sparse_field import SparseFieldPool, sparse_tensor, sparse_version
from pllm.kernels.page_copy import copy_pages


@dataclass(frozen=True, slots=True)
class PageSlot:
    slot_id: int
    generation: int


Slots = npt.NDArray[np.int64]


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
        self.layout = layout
        self.writer_fields = writer_fields
        self.host_tensors: list[torch.Tensor] = []
        tensors: list[torch.Tensor] = []
        for field, capacity in zip(layout.fields, capacities, strict=True):
            size = field.dtype.itemsize
            stride = page_stride_bytes(field) // size
            alignment = max(field.alignment_bytes // size, 1)
            count = capacity * stride + alignment - 1
            mapped = host and device.type == "cuda"
            try:
                pool = torch.zeros(
                    count, dtype=field.dtype.torch, device="cpu" if mapped else device, pin_memory=mapped
                )
                offset = (-pool.data_ptr() // size) % alignment
                pool = (
                    pool[offset : offset + capacity * stride]
                    .view(capacity, stride)[:, : prod(field.shape)]
                    .view(capacity, *field.shape)
                )
                if mapped:
                    assert map_host is not None
                    self.host_tensors.append(pool)
                    pool = map_host(pool)
            except RuntimeError as error:
                if not mapped:
                    raise
                raise ValueError(
                    "host state does not fit pinned memory or UVA is unavailable; "
                    'reduce the table or use placement="device"'
                ) from error
            tensors.append(pool)
        self.tensors = tuple(tensors)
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
        self._events = PageEvents()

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

    def tensor(self, field: int, page: PageSlot) -> torch.Tensor:
        """Borrow one live allocation; the caller retains its hold while using the view."""
        self.ledger.check_page(field, page.slot_id, page.generation)
        return self.sparse_view(field, page.slot_id)

    def copy_from(self, field: int, source: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor) -> None:
        """Copy selected source rows into leased slots; negative destinations disable padded entries."""
        if field in self.sparse:
            # Drop the previous destination handle before allocating its replacement.
            selected = [
                self.sparse_view(field, int(row)) if source is self.tensors[field] else source[int(row)]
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
        copy_pages(source, destination, rows, slots)

    def views(self, slots: Slots, generations: Slots, *, host: bool = False) -> tuple[torch.Tensor, ...]:
        """One tensor view per field of a version, after checking none of its pages was reclaimed.

        An older version keeps no pages for its writer fields (AdamW's step and moments); their views are meta
        placeholders with the field's shape, which fail on any read.
        """
        live = self.ledger.live(slots, generations)
        assert all(alive or field in self.writer_fields for field, alive in enumerate(live))
        tensors = self.host_tensors if host and self.host_tensors else self.tensors
        return tuple(
            self.sparse_view(field, slot)
            if alive and (field in self.sparse or field in self.sparse_entries)
            else tensor[slot]
            if alive
            else torch.empty(tensor.shape[1:], dtype=tensor.dtype, device="meta")
            for field, (tensor, slot, alive) in enumerate(zip(tensors, slots.tolist(), live, strict=True))
        )

    def sparse_view(self, field: int, slot: int) -> torch.Tensor:
        """Borrow a private page handle after the caller has authorized its slot."""
        if field in self.sparse_entries:
            # A borrowed tensor must preserve writes through the view.
            return self.dense_pool(field)[slot]
        if field not in self.sparse:
            return self.tensors[field][slot]
        key = field, slot
        if key not in self._sparse_pages:
            seed = sparse_version(self._sparse_pages[field, -1])
            assert seed is not None
            self._sparse_pages[key] = sparse_tensor(self.sparse[field].fork(seed))
        return self._sparse_pages[key]

    def zero_slots(self, field: int, slots: torch.Tensor) -> None:
        if field in self.sparse:
            for slot in (int(slot) for slot in slots.unbind()):
                self._sparse_pages.pop((field, slot), None)
            return
        self.dense_pool(field).index_fill_(0, slots, 0)

    def dense_pool(self, field: int) -> torch.Tensor:
        """Materialize a field before handing its stable storage to dense kernels."""
        if field in self.sparse_entries:
            pool = self.sparse_entries[field]
            live = pool.live_slots
            pool.order()
            if live:
                slots = torch.tensor(live, dtype=torch.int64, device=pool.entries.device)
                self.tensors[field].index_copy_(0, slots, pool.materialize(slots))
                pool.release_slots(live)
            del self.sparse_entries[field]
        if field in self.sparse:
            for (index, slot), value in tuple(self._sparse_pages.items()):
                if index == field:
                    if slot >= 0:
                        self.tensors[field][slot].copy_(value)
                    del self._sparse_pages[index, slot]
            del self.sparse[field]
        return self.tensors[field]

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Retain dense and indirect storage on every declared consumer stream."""
        for tensor in self.tensors:
            tensor.record_stream(stream)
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
