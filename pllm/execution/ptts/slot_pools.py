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
from pllm.contracts.tensor_layout import TensorLayoutSpec
from pllm.execution.admission import WindowBackpressure
from pllm.execution.ptts.page_bundle_planning import page_stride_bytes
from pllm.kernels.page_copy import copy_pages


@dataclass(frozen=True, slots=True)
class PageSlot:
    slot_id: int
    generation: int


Slots = npt.NDArray[np.int64]


class TailBounds:
    """A physical tail pool's device watermarks and host-side invalidations by other writers."""

    def __init__(self, pool: torch.Tensor, *, leased: bool = False) -> None:
        self.values = torch.full((len(pool), 2), -2, dtype=torch.long, device=pool.device)
        # Views borrowed before tracking was installed may still be writable.
        self._untrusted_through = np.full(len(pool), -2 if leased else -1, dtype=np.int64)
        self.raw_alias = False

    def invalidate(self, slots: int | Slots) -> None:
        self._untrusted_through[slots] = -2

    def generations(self, slots: Slots, generations: Slots) -> Slots:
        """A negative generation tells append to clear the whole remaining suffix."""
        if self.raw_alias:
            return np.full_like(generations, -1)
        until = self._untrusted_through[slots]
        # A borrowed page remains writable for its allocation. The following generation
        # could still see its old bound if the current append is skipped or aborted.
        until = np.where(until == -2, generations + 1, until)
        self._untrusted_through[slots] = until
        return np.where(generations <= until, -1, generations)


class PageEvents:
    """Keep CUDA objects alive for the numeric event IDs retained by a Rust ledger."""

    def __init__(self) -> None:
        self._events: dict[int, torch.cuda.Event] = {}

    def add(self, event: torch.cuda.Event | None) -> int:
        """Register a completion without querying or waiting on it."""
        if event is None:
            return 0
        key = id(event)
        self._events[key] = event
        return key

    def get(self, key: int) -> torch.cuda.Event | None:
        """Resolve a retained event for an explicit page snapshot."""
        return self._events[key] if key else None

    def completed(self) -> Slots:
        """Poll fences; queries never wait for device work."""
        return np.fromiter((key for key, event in self._events.items() if event.query()), dtype=np.int64)

    def order(self, keys: Slots, stream: torch.cuda.Stream | None) -> None:
        """Enqueue the ledger's reuse and producer dependencies on the consuming stream."""
        for key in keys.tolist():
            assert stream is not None
            stream.wait_event(self._events[key])

    def retain(self, keys: Slots) -> None:
        """Discard event objects only after the ledger stops referring to them."""
        retained = set(keys.tolist())
        for key in tuple(self._events):
            if key not in retained:
                del self._events[key]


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
        self._host_tensors: list[torch.Tensor] = []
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
        self.ledger = _core.SlotLedger(list(capacities))
        self._events = PageEvents()

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Unrestricted physical storage. Slot-aware kernels use leased_tensors and maintain the watermarks."""
        self._expose_storage()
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
            pool = self.leased_tensors[field]
            self.tail_bounds[field] = TailBounds(pool, leased=self.free_count(field) < len(pool))
            self.tail_bounds[field].raw_alias = field in self._raw_fields
        return self.tail_bounds[field]

    def raw_pool(self, field: int) -> torch.Tensor:
        """Unrestricted pool aliases can outlive a write, so their tail suffix must be checked on every decode."""
        self._raw_fields.add(field)
        if field in self.tail_bounds:
            self.tail_bounds[field].raw_alias = True
        return self.leased_tensors[field].detach()

    def invalidate_tail(self, field: int, slots: int | Slots) -> None:
        """A writer borrowing these pages may overwrite any row of their tails."""
        if field in self.tail_bounds:
            self.tail_bounds[field].invalidate(slots)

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
            self.invalidate_tail(field, page.slot_id)
        return self.leased_tensors[field][page.slot_id]

    def copy_from(self, field: int, source: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor) -> None:
        """Copy selected source rows into leased slots; negative destinations disable padded entries."""
        bounds = self.tail_bounds.get(field)
        copy_pages(source, self.leased_tensors[field], rows, slots, None if bounds is None else bounds.values)

    def views(
        self, slots: Slots, generations: Slots, *, host: bool = False, writable: bool = True
    ) -> tuple[torch.Tensor, ...]:
        """One tensor view per field of a version, after checking none of its pages was reclaimed.

        An older version keeps no pages for its writer fields (AdamW's step and moments); their views are meta
        placeholders with the field's shape, which fail on any read.
        """
        live = self.ledger.live(slots, generations)
        assert all(alive or field in self.writer_fields for field, alive in enumerate(live))
        if writable:
            for field, bounds in self.tail_bounds.items():
                bounds.invalidate(int(slots[field]))
        tensors = self._host_tensors if host and self._host_tensors else self.leased_tensors
        return tuple(
            tensor[slot] if alive else torch.empty(tensor.shape[1:], dtype=tensor.dtype, device="meta")
            for tensor, slot, alive in zip(tensors, slots.tolist(), live, strict=True)
        )

    def hold(self, slots: Slots) -> None:
        """Add a batch of holders, including repeated shared pages."""
        self.ledger.hold(slots)

    def release(self, slots: Slots, completion: torch.cuda.Event | None = None) -> None:
        """Drop holders, retaining completion objects until Rust permits physical reuse."""
        completed = self._events.completed()
        retained = self.ledger.release(slots, self._events.add(completion), completed)
        self._events.retain(retained)
