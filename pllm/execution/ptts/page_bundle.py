"""Enqueue tensor work and CUDA completions around Rust's PTTS ownership ledger.

A PageBundleArena is owned by the single thread that runs the model step and has no lock; see StateExecution.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field, replace
from functools import partial
from itertools import chain
from math import isfinite, prod
from multiprocessing.connection import Connection
from typing import Literal, overload

import numpy as np
import numpy.typing as npt
import torch

from pllm import _core
from pllm.contracts.codec import boundary_digest, encode_boundary
from pllm.contracts.compilation import PlanBundle
from pllm.contracts.semantic_graph import StateEffectKind
from pllm.contracts.state_ref import LayoutId, LineageId, StateRef, VersionId
from pllm.contracts.tensor_layout import LayoutFieldId
from pllm.contracts.write_contract import CopyAll, CopyOnly, CopyPolicy, DeferCopies
from pllm.execution.admission import WindowBackpressure
from pllm.execution.ptts.page_borrow import PageFieldTransfer
from pllm.execution.ptts.page_events import PageEvents, record_event, stream_scope
from pllm.execution.ptts.slot_pools import PageSlot, SlotPools, Slots, TailBounds
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.shared_tensor import CudaIpcStorage, RemoteCompletion


@dataclass(frozen=True, slots=True, eq=False)
class PageBundle:
    """One state version: the page slot and allocation generation holding each field."""

    ref: StateRef
    resource: str
    slots: Slots  # [fields]
    generations: Slots  # [fields]
    readiness: torch.cuda.Event | None

    @property
    def pages(self) -> tuple[PageSlot, ...]:
        return tuple(PageSlot(int(slot), int(generation)) for slot, generation in zip(self.slots, self.generations))


@dataclass(slots=True)
class DeferredCopies:
    """An overwrite may consume its incoming page directly; untouched destinations still inherit at publication."""

    resource_ids: Mapping[str, int]
    fields: dict[tuple[str, int], dict[int, int]]

    def slots(self, resource: str, field: int, slot: int, writing: bool) -> tuple[int, int]:
        pages = self.fields.get((resource, field))
        if pages is None or slot not in pages:
            return slot, -1
        source = pages[slot]
        if writing:
            pages[slot] = slot
        return source, slot if writing else -1

    def materialize(
        self, fill: Callable[[list[_core.PageCopy]], None], selected: tuple[str, int, Slots] | None = None
    ) -> None:
        copies: list[_core.PageCopy] = []
        pending: list[tuple[dict[int, int], Slots]] = []
        for (resource, field), pages in self.fields.items():
            if selected is None:
                destinations = pages.keys()
            elif (resource, field) == selected[:2]:
                destinations = pages.keys() & selected[2].tolist()
            else:
                continue
            pairs = [(pages[dst], dst) for dst in destinations if pages[dst] != dst]
            if pairs:
                sources, targets = np.asarray(pairs, dtype=np.int64).T
                copies.append((self.resource_ids[resource], field, sources, targets))
                pending.append((pages, targets))
        if copies:
            fill(copies)
            for pages, destinations in pending:
                pages.update((slot, slot) for slot in destinations.tolist())


@dataclass(slots=True)
class ReuseGuard:
    """Committed sources for a rollback-guarded append, independent of copy policy."""

    sources: dict[tuple[str, int, int], int]
    abort_callbacks: list[Callable[[], None]] = dataclass_field(default_factory=list[Callable[[], None]])

    def source_slot(self, resource: str, field: int, destination: int) -> int:
        return self.sources.get((resource, field, destination), -1)

    def check_raw_slots(self, resource: str, field: int, slots: Slots) -> None:
        if any(self.source_slot(resource, field, slot) == slot for slot in slots.tolist()):
            raise ValueError("reused in-place slots require rollback-guarded append or copy-on-write")


@dataclass(frozen=True, slots=True, eq=False)
class PageWrite:
    issuer: _core.PageLedger
    operation_id: int
    before_refs: StateRefs
    after_refs: StateRefs
    stream: torch.cuda.Stream | None
    deferred: DeferredCopies | None = None
    reuse: ReuseGuard | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PagePublication:
    operation_id: int
    before_refs: StateRefs
    after_refs: StateRefs
    completion: torch.cuda.Event | None


@dataclass(frozen=True, slots=True, eq=False)
class PagePin:
    issuer: _core.PageLedger
    pin_id: int
    refs: StateRefs
    stream: torch.cuda.Stream | None


@dataclass(frozen=True, slots=True, eq=False)
class PageRelease:
    release_id: int
    pin: PagePin
    completion: torch.cuda.Event | None
    remote_reads: tuple[RemoteCompletion, ...] = ()


@dataclass(frozen=True, slots=True)
class _Pages:
    """An inspection snapshot; all ownership changes belong to the native ledger."""

    resource: str
    refs: StateRefs
    slots: Slots
    generations: Slots
    readiness: tuple[torch.cuda.Event | None, ...]
    written: npt.NDArray[np.bool_] | None

    def position(self, ref: StateRef) -> int | None:
        position = int(self.refs.positions(StateRefs.of((ref,)))[0])
        return position if position >= 0 else None

    def bundle(self, index: int) -> PageBundle:
        return PageBundle(
            self.refs[index],
            self.resource,
            self.slots[index],
            self.generations[index],
            self.readiness[index] if self.readiness else None,
        )


def _ref_columns(refs: StateRefs) -> tuple[Slots, Slots, Slots, Slots | None]:
    return refs.layouts, refs.lineages, refs.versions, refs.rows


def _refs(columns: Slots) -> StateRefs:
    return StateRefs(columns[0], columns[1], columns[2], columns[3])


def _stream_id(stream: torch.cuda.Stream | None) -> int:
    return -1 if stream is None else stream.cuda_stream


class LazyRoots(Sequence[tuple[torch.Tensor, ...]]):
    """Batch slot access with tensor views and individual bundles materialized only on demand."""

    def __init__(
        self, arena: PageBundleArena, access: tuple[PagePin | PageWrite, ...], owners: Slots, refs: StateRefs
    ) -> None:
        self._arena, self._access, self._owners, self._refs = arena, access, owners, refs
        self._pin_revision = arena.pin_revision
        self._views: dict[int, tuple[torch.Tensor, ...]] = {}
        self._matrix: tuple[str, Slots] | None = None

    def __len__(self) -> int:
        return len(self._refs)

    def select(self, indices: Slots) -> LazyRoots:
        """Borrow a resource-specific subset under the same issued page access."""
        return LazyRoots(self._arena, self._access, self._owners[indices], self._refs.take(indices))

    def _refresh(self) -> None:
        if self._pin_revision != self._arena.pin_revision:
            self._matrix = None
            self._views.clear()
            self._pin_revision = self._arena.pin_revision

    def slot_matrix(self) -> tuple[str, Slots]:
        """One matrix for all fields, in selection order."""
        self._refresh()
        if self._matrix is None:
            self._matrix = self._arena.slots(self._access, self._owners, self._refs)
        return self._matrix

    def _owner_rows(self, index: int) -> slice | Slots:
        return slice(None) if len(self._access) == 1 else np.flatnonzero(self._owners == index)

    def writable_matrix(self) -> npt.NDArray[np.bool_]:
        """Return the write ownership of each selected row in layout field order."""
        resource, slots = self.slot_matrix()
        owned = np.zeros(slots.shape, dtype=np.bool_)
        for index, token in enumerate(self._access):
            if isinstance(token, PageWrite):
                rows = self._owner_rows(index)
                refs = self._refs.take(rows)
                if len(refs):
                    owned[rows] = self._arena.written_fields(token, resource, refs)
        return owned

    def field_slots(self, field: int, *, inspect: bool = False) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Borrow initialized write slots. Arena inspections may also resolve read pins."""
        return self._field_slots(field, mode="inspect" if inspect else "write")

    def read_field_slots(self, field: int) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Borrow initialized values, including fields inherited from the committed version."""
        return self._field_slots(field, mode="read")

    def unclaimed_field_slots(self, field: int) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Resolve slots after the overlay has checked the selection's ownership matrix."""
        resource, slots = self.slot_matrix()
        assert 0 <= field < slots.shape[1]
        return self._arena.pools[resource].dense_pool(field).detach(), tuple(slots[:, field].tolist())

    def mixed_field_slots(
        self, field: int, writable_rows: npt.NDArray[np.bool_], *, materialize: bool = True
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        return self._field_slots(field, mode="write", writable_rows=writable_rows, materialize=materialize)

    def _field_slots(
        self,
        field: int,
        *,
        mode: Literal["read", "write", "inspect"],
        writable_rows: npt.NDArray[np.bool_] | None = None,
        materialize: bool = True,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        resource, slots = self.slot_matrix()
        assert 0 <= field < slots.shape[1]
        column = slots[:, field]
        writes: list[tuple[PageWrite, Slots, Slots, Slots | None]] = []
        for index, token in enumerate(self._access):
            selected_rows = self._owner_rows(index)
            selected = column[selected_rows]
            if not len(selected):
                continue
            owned = selected_rows if writable_rows is None else np.flatnonzero(writable_rows & (self._owners == index))
            if isinstance(token, PagePin):
                if mode == "write" and len(column[owned]):
                    raise ValueError("raw writable access requires ownership of the requested field")
                continue
            generations = None
            if mode != "read" and len(column[owned]):
                generations = self._arena.writable_field_generations(token, resource, self._refs.take(owned), field)
                if token.reuse is not None:
                    token.reuse.check_raw_slots(resource, field, column[owned])
            writes.append((token, selected, column[owned], generations))
        for token, selected, owned_slots, generations in writes:
            if materialize and token.deferred is not None:
                self._arena.materialize(token, (resource, field, selected))
            if generations is not None:
                self._arena.pools[resource].invalidate_tail(field, owned_slots, generations)
        return self._arena.pools[resource].dense_pool(field).detach(), tuple(column.tolist())

    def tail_bounds(self) -> Mapping[int, TailBounds]:
        """Resolve shared write tracking for a resource-selected mathematical batch."""
        resource, _ = self.slot_matrix()
        return self._arena.pools[resource].tail_bounds

    @overload
    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[torch.Tensor, ...], ...]: ...

    def __getitem__(self, index: int | slice) -> tuple[torch.Tensor, ...] | tuple[tuple[torch.Tensor, ...], ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        self._refresh()
        if index not in self._views:
            self._views[index] = self._arena.borrow_roots(
                (self._access[int(self._owners[index])],), self._refs.take((index,))
            )[0]
        return self._views[index]


@dataclass(frozen=True, slots=True)
class FieldNumericHealth:
    """One live published field; undefined or overflowing norms/maxima are None."""

    resource: str
    ref: StateRef
    field: LayoutFieldId
    norm: float | None
    max_abs: float | None
    nonfinite_count: int

    @classmethod
    def read(cls, resource: str, ref: StateRef, field: LayoutFieldId, value: torch.Tensor) -> FieldNumericHealth:
        """Read the L2 norm, absolute maximum and nonfinite count, including nonfinite values.

        FP64 reductions use bounded chunks; NaN/Inf norms and maxima become None.
        Empty fields have zero norm/maximum. Chunking may change FP64 rounding.
        """
        value = value.detach().flatten()
        stats = torch.zeros(3, dtype=torch.float64, device=value.device)
        for offset in range(0, value.numel(), 1 << 20):
            chunk = value[offset : offset + (1 << 20)].double()
            stats[0] += chunk.square().sum()
            stats[1] = torch.maximum(stats[1], chunk.abs().amax())
            stats[2] += (~chunk.isfinite()).sum()
        stats[0] = stats[0].sqrt()
        stats = stats.cpu()
        norm, maximum, count = (float(stat.item()) for stat in stats)
        return cls(
            resource, ref, field, norm if isfinite(norm) else None, maximum if isfinite(maximum) else None, int(count)
        )


@dataclass(frozen=True, slots=True)
class PageBundleUsage:
    """Derived owner snapshot, not a reservation or another page/version ledger."""

    reserved_bytes: int
    logical_live_bytes: int
    allocated_payload_bytes: int
    reserved_padding_bytes: int
    reserved_sparse_payload_bytes: int
    reserved_sparse_map_bytes: int
    allocated_sparse_map_bytes: int
    free_field_pages: int
    live_field_pages: int
    private_field_pages: int
    retiring_field_pages: int
    private_versions: int
    retiring_versions: int
    pinned_versions: int
    pending_receipts: int
    admission_capacity_failures: int


class PageBundleArena:
    """CPU/CUDA share admission, COW and atomic multi-root publication.

    Tensor fields are physical pages: unchanged fields share slots, writable
    fields receive private slots. Only this arena chooses logical versions.
    """

    def __init__(
        self,
        plan: PlanBundle,
        *,
        device: torch.device | None = None,
        owned_resources: tuple[str, ...] | None = None,
        map_host: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.plan = plan
        self.plan_digest = boundary_digest(plan)
        device = device or torch.device(plan.states.plans[0].device_kind.value)
        self.device = torch.device("cuda", torch.cuda.current_device()) if device == torch.device("cuda") else device
        self.pools: dict[str, SlotPools] = {}
        layouts = {item.resource: item.layout for item in plan.tensor_layout_request.layouts}
        self._owned_resources = tuple(layouts) if owned_resources is None else owned_resources
        self._plans = {
            selected.resource: selected for selected in plan.states.plans if selected.resource in self._owned_resources
        }
        states = {str(state.resource): state for state in plan.semantic_graph.states}
        for resource, selected in self._plans.items():
            self.pools[resource] = SlotPools(
                layouts[resource],
                selected.page_capacities,
                self.device,
                host=bool(selected.host_bytes),
                map_host=map_host,
                writer_fields=states[resource].writer_fields,
                step_entries={field: count for name, field, count in plan.sparse_step_entries if name == resource},
            )
        self._retry_reclaim: dict[SlotPools, torch.cuda.Stream | None] = {}
        self._indirect_pools = tuple(pools for pools in self.pools.values() if pools.sparse_entries)
        self.resource_names = tuple(self._plans)
        self._resource_ids = {resource: index for index, resource in enumerate(self.resource_names)}
        mutable = {
            effect.resource
            for task in plan.semantic_graph.tasks
            for effect in task.effects
            if effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH)
        }
        specs = np.array(
            [
                (selected.layout_id, selected.max_admitted_lineages, resource in mutable)
                for resource, selected in self._plans.items()
            ],
            dtype=np.int64,
        ).reshape(-1, 3)
        pinned = [
            [field not in pools.writer_fields for field in range(len(pools.capacities))]
            for pools in self.pools.values()
        ]
        destructive = [
            [field in self._plans[resource].in_place_fields for field in range(len(pools.capacities))]
            for resource, pools in self.pools.items()
        ]
        self._ledger = _core.PageLedger([pool.ledger for pool in self.pools.values()], specs, pinned, destructive)
        self._write_hooks: dict[int, list[tuple[Callable[[], None], Callable[[], None]]]] = {}
        self._initializers: dict[int, dict[tuple[str, int, int], torch.Tensor]] = {}
        self.pin_revision = 0
        self._events = PageEvents()
        self._remote_reads: dict[int, list[RemoteCompletion]] = {}
        # Remote readers retain their native pin until every ACK arrives.
        self.pending_releases: dict[PageRelease, None] = {}
        self._storage_streams: dict[int, torch.cuda.Stream] = {}
        self._poisoned = False
        self._initialization = (
            self._record(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        )

    @property
    def owned_resources(self) -> tuple[str, ...]:
        """Internal materialization partition; the original plan remains complete."""
        return self._owned_resources

    def destructive_in_place_fields(self, resource: str) -> tuple[LayoutFieldId, ...]:
        """Fields planned for single-page destructive in-place overwrite on `resource`."""
        plan = self._plans.get(resource)
        return () if plan is None else tuple(LayoutFieldId(field) for field in plan.in_place_fields)

    def is_poisoned(self, lineage: LineageId) -> bool:
        """Whether `lineage` was poisoned by an aborted destructive in-place overwrite."""
        self._require_live()
        return self._ledger.is_poisoned(int(lineage))

    def poisoned_lineages(self) -> tuple[LineageId, ...]:
        """All live lineages currently poisoned by an aborted destructive in-place overwrite."""
        self._require_live()
        return tuple(LineageId(lineage) for lineage in self._ledger.poisoned_lineages())

    @property
    def active_states(self) -> int:
        self.collect_completed()
        return self._ledger.active_states

    @property
    def free_pages(self) -> int:
        self.collect_completed()
        return sum(min(map(pools.free_count, range(len(pools.capacities)))) for pools in self.pools.values())

    @property
    def pending_pin_releases(self) -> int:
        return len(self.pending_releases)

    @property
    def allocation_ranges(self) -> tuple[tuple[str, int, int], ...]:
        """Allocation metadata, including spare COW pages and alignment padding."""
        return tuple(
            (str(tensor.device), tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes())
            for pools in self.pools.values()
            for tensor in (
                *pools.dense_slabs.values(),
                *(tensor for pool in pools.sparse_entries.values() for tensor in (pool.entries, pool.entry_map)),
            )
        )

    def usage(self) -> PageBundleUsage:
        """Read original owners without waiting, collecting or retaining tensors.

        Field-page categories are disjoint: latest roots, then private targets,
        then old/retired roots. Shared fields count once physically, once per
        version logically. These are ownership states, not GPU activity states.
        """
        live = tuple(group.bundle(i) for group in self._inspect("live") for i in range(len(group.refs)))
        held: dict[StateRef, PageBundle] = {}
        for group in self._inspect("held"):
            held.update((ref, group.bundle(i)) for i, ref in enumerate(group.refs))
        latest = {root.ref for root in live}
        retiring = tuple(root for ref, root in held.items() if ref not in latest)
        private = tuple(group.bundle(i) for group in self._inspect("private") for i in range(len(group.refs)))

        def pages(roots: tuple[PageBundle, ...]) -> set[tuple[str, LayoutFieldId, int]]:
            return {
                (root.resource, LayoutFieldId(field), page.slot_id)
                for root in roots
                for field, page in enumerate(root.pages)
            }

        live_pages = pages(live)
        private_pages = pages(private) - live_pages
        retiring_pages = pages(retiring) - live_pages - private_pages
        sizes = {
            (resource, field.field_id): prod(field.shape) * field.dtype.itemsize
            for resource, pool in self.pools.items()
            for field in pool.layout.fields
        }
        reserved = sum(selected.reserved_bytes for selected in self._plans.values())
        allocated_maps = sparse_payload = sparse_maps = live_payload = padding = 0
        occupied = live_pages | private_pages | retiring_pages
        for resource, pools in self.pools.items():
            if self._plans[resource].host_bytes:
                continue
            for field in range(len(pools.layout.fields)):
                if field in pools.sparse_entries:
                    entries = pools.sparse_entries[field]
                    sparse_payload += entries.entries.nbytes
                    allocated_maps += (pools.capacities[field] - pools.free_count(field)) * entries.entry_map[0].nbytes
                    sparse_maps += entries.entry_map.nbytes
                    live_payload += entries.live_entries * entries.entries[0].nbytes
                else:
                    slab = pools.dense_pool(field)
                    padding += slab.untyped_storage().nbytes() - slab.nbytes
                    live_payload += sum(sizes[r, f] for r, f, _ in occupied if (r, f) == (resource, field))
        return PageBundleUsage(
            reserved,
            sum(
                sizes[root.resource, field.field_id]
                for root in (*live, *retiring, *private)
                for field in self.pools[root.resource].layout.fields
            ),
            live_payload,
            padding,
            sparse_payload,
            sparse_maps,
            allocated_maps,
            sum(pool.free_count(field) for pool in self.pools.values() for field in range(len(pool.capacities))),
            len(live_pages),
            len(private_pages),
            len(retiring_pages),
            len(private),
            len(retiring),
            len(held),
            len(self.pending_releases),
            self._ledger.admission_failures,
        )

    def _pages(self, groups: list[_core.PageSnapshot]) -> tuple[_Pages, ...]:
        return tuple(
            _Pages(
                self.resource_names[resource],
                _refs(refs),
                slots,
                generations,
                tuple(self._events.get(key) for key in readiness.tolist()),
                written,
            )
            for resource, refs, slots, generations, readiness, written in groups
        )

    def _inspect(self, category: str) -> tuple[_Pages, ...]:
        return self._pages(self._ledger.inspect(category))

    def latest(self, lineage: LineageId) -> StateRef:
        self._require_live()
        layout, lineage_id, version = self._ledger.latest(lineage)
        return StateRef(LayoutId(layout), LineageId(lineage_id), VersionId(version))

    def resolve_lineages(self, resource: str, lineages: Sequence[LineageId]) -> StateRefs:
        """Resolve directory membership once; selections reuse these rows until membership changes."""
        return _refs(self._ledger.resolve_lineages(self._resource_ids[resource], np.asarray(lineages, dtype=np.int64)))

    def latest_batch(self, resource: str, columns: Slots) -> StateRefs:
        """Read latest versions using the native projection's layout, lineage and arena-row columns."""
        self._require_live()
        versions = self._ledger.latest_batch(self._resource_ids[resource], columns)
        return StateRefs(columns[0], columns[1], versions, columns[2])

    def root(self, ref: StateRef) -> PageBundle:
        self._require_live()
        if self.is_poisoned(ref.lineage_id):
            raise RuntimeError(
                "state lineage was poisoned by an aborted in-place overwrite; retire or reset it before reading"
            )
        for group in (*self._inspect("live"), *self._inspect("held")):
            index = group.position(ref)
            if index is not None:
                return group.bundle(index)
        raise KeyError(ref)

    def prepare_admission(self, resources: tuple[str, ...], stream: torch.cuda.Stream | None = None) -> PageWrite:
        self._require_stream(stream)
        self.collect_completed()
        try:
            prepared = self._ledger.prepare_admission(
                np.fromiter((self._resource_ids[resource] for resource in resources), dtype=np.int64),
                self._events.completed(),
                _stream_id(stream),
            )
        except _core.PageCapacity as error:
            raise WindowBackpressure(str(error)) from error
        return self._prepare(prepared, StateRefs.of(()), stream)

    def fork(self, refs: StateRefs) -> StateRefs:
        """Publish new lineages sharing the current dense pages and their readiness events."""
        self._require_live()
        # Reclaim completed remote-read pins before checking CoW headroom, matching prepare_admission.
        self.collect_completed()
        for resource in {self.resource_names[self._ledger.resource(int(lineage))] for lineage in refs.lineages}:
            if any(field.sparse_dim is not None for field in self.pools[resource].layout.fields):
                raise ValueError("fork requires dense state fields")
            if self.destructive_in_place_fields(resource):
                raise ValueError("cannot fork destructive in-place fields")
        try:
            return _refs(self._ledger.fork(_ref_columns(refs)))
        except _core.PageCapacity as error:
            raise WindowBackpressure(str(error)) from error

    def prepare_transition(
        self,
        sources: StateRefs,
        stream: torch.cuda.Stream | None = None,
        *,
        fields: tuple[tuple[LayoutFieldId, ...], ...] | None = None,
        copy_fields: CopyPolicy = CopyAll(),
        in_place_fields: tuple[LayoutFieldId, ...] = (),
        destructive_in_place_fields: tuple[LayoutFieldId, ...] = (),
        owner_pin: PagePin | None = None,
    ) -> PageWrite:
        """Unwritten fields share the source. Deferred writers claim each destination before overwriting it."""
        self._require_stream(stream)
        field_columns = None
        if fields is not None:
            offsets = np.cumsum([0, *(len(value) for value in fields)], dtype=np.int64)
            field_columns = offsets, np.fromiter(chain.from_iterable(fields), dtype=np.int64)
        if owner_pin is not None:
            self._issued(owner_pin)
            if owner_pin.stream != stream or owner_pin.pin_id in self._remote_reads:
                owner_pin = None  # A reader on another stream still needs its own copy.

        def prepare() -> _core.PagePrepared:
            return self._ledger.prepare_transition(
                _ref_columns(sources),
                field_columns,
                np.asarray(copy_fields.fields, dtype=np.int64) if isinstance(copy_fields, CopyOnly) else None,
                self._events.completed(),
                np.asarray(in_place_fields, dtype=np.int64),
                None if owner_pin is None else owner_pin.pin_id,
                _stream_id(stream),
                np.asarray(destructive_in_place_fields, dtype=np.int64) if destructive_in_place_fields else None,
            )

        try:
            prepared = prepare()
        except _core.PageCapacity:
            self.collect_completed()
            try:
                prepared = prepare()
            except _core.PageCapacity as error:
                raise RuntimeError(str(error)) from error
        if owner_pin is not None and (in_place_fields or destructive_in_place_fields):
            # Cached borrows must recheck the ledger when a reader surrenders its slot.
            self.pin_revision += 1
        return self._prepare(prepared, sources, stream, copy_fields=copy_fields, track_reuse=bool(in_place_fields))

    def _prepare(
        self,
        prepared: _core.PagePrepared,
        sources: StateRefs,
        stream: torch.cuda.Stream | None,
        copy_fields: CopyPolicy = CopyAll(),
        track_reuse: bool = False,
    ) -> PageWrite:
        operation, columns, copies, waits, retained = prepared
        token = PageWrite(self._ledger, operation, sources, _refs(columns), stream)
        try:
            self._events.order(waits, stream)
            self._events.retain(retained)
            if track_reuse:
                sources_by_slot = {
                    (self.resource_names[r], field, dst): src
                    for r, field, dst, src in self._ledger.reuse_sources(operation)
                }
                if sources_by_slot:
                    token = replace(token, reuse=ReuseGuard(sources_by_slot))
            if isinstance(copy_fields, DeferCopies):
                fields = {
                    (self.resource_names[r], field): dict(zip(dst.tolist(), src.tolist(), strict=True))
                    for r, field, src, dst in copies
                }
                return replace(token, deferred=DeferredCopies(self._resource_ids, fields))
            with stream_scope(stream), torch.no_grad():
                self._fill_write_versions(token, copies)
        except Exception:
            self.abort(token)
            raise
        return token

    def _fill_write_versions(self, write: PageWrite, copies: list[_core.PageCopy]) -> None:
        # Copying a raw-written suffix also copies the obligation to preserve it on abort.
        # Look up allocation generations only when a copied source has a recorded borrow.
        live: dict[str, _Pages] = {}
        targets: dict[str, _Pages] = {}
        for resource_id, field, sources, destinations in copies:
            resource = self.resource_names[resource_id]
            pools = self.pools[resource]
            if not len(sources) or not pools.may_have_borrowed_tail(field, sources):
                continue
            if not live:
                live = {p.resource: p for p in self._inspect("live")}
                targets = {p.resource: p for p in self._access_pages(write)}
            before, after = live[resource], targets[resource]
            dirty = before.slots[:, field][
                pools.untrusted_tail_rows(field, before.slots[:, field], before.generations[:, field])
            ]
            copied = destinations[(sources != destinations) & np.isin(sources, dirty)]
            rows = np.isin(after.slots[:, field], copied)
            pools.invalidate_tail(field, after.slots[rows, field], after.generations[rows, field])
        self.fill_versions(copies)

    def fill_versions(self, copies: list[_core.PageCopy]) -> None:
        """Copy the planned state fields into their destination version slots."""
        for resource, field, source, destination in copies:
            pools = self.pools[self.resource_names[resource]]
            if not len(source):
                pools.zero_slots(field, pools.slot_indices(field, destination))
            else:
                changed = source != destination
                if changed.any():
                    pairs = pools.slot_indices(field, np.stack((source[changed], destination[changed])))
                    pools.copy_from(field, None, pairs[0], pairs[1])

    def _write_pages(self, token: PageWrite, resource: str, refs: StateRefs | None) -> tuple[_Pages, slice | Slots]:
        pages = next(pages for pages in self._access_pages(token) if pages.resource == resource)
        if refs is None:
            return pages, slice(None)
        rows = pages.refs.positions(refs)
        if np.any(rows < 0):
            raise ValueError("raw writable access requires ownership of the requested field")
        return pages, rows

    def write_generations(self, token: PageWrite, resource: str, refs: StateRefs | None = None) -> Slots:
        pages, rows = self._write_pages(token, resource, refs)
        return pages.generations[rows]

    def written_fields(self, token: PageWrite, resource: str, refs: StateRefs) -> npt.NDArray[np.bool_]:
        pages, rows = self._write_pages(token, resource, refs)
        assert pages.written is not None
        return pages.written[rows]

    def writable_field_generations(self, token: PageWrite, resource: str, refs: StateRefs, field: int) -> Slots:
        pages, rows = self._write_pages(token, resource, refs)
        assert pages.written is not None
        if not pages.written[rows, field].all():
            raise ValueError("raw writable access requires ownership of the requested field")
        return pages.generations[rows, field]

    def track_tail(self, resource: str, field: int) -> TailBounds:
        """Attach a watermark to stable field storage and order its initialization before arena writes."""
        pools = self.pools[resource]
        if field in pools.tail_bounds:
            return pools.tail_bounds[field]
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self._order(self._initialization, stream)
        bounds = pools.track_tail(field)
        for consumer in self._storage_streams.values():
            bounds.values.record_stream(consumer)
        self._initialization = self._record(stream)
        return bounds

    def write_field(self, token: PageWrite, root_index: int, field: LayoutFieldId) -> torch.Tensor:
        ((root, writable),) = self._held_roots((token,), token.after_refs.take((root_index,)))
        if writable is None or field not in writable:
            raise ValueError("raw writable access requires ownership of the requested field")
        if token.reuse is not None:
            token.reuse.check_raw_slots(root.resource, field, root.slots[field : field + 1])
        if token.deferred is not None:
            self.materialize(token)
        return self.pools[root.resource].tensor(field, root.pages[field])

    def writable_roots(
        self, token: PageWrite, *, initialize: bool = False, refs: StateRefs | None = None
    ) -> tuple[tuple[torch.Tensor, ...], ...]:
        """Borrow writable fields, completing GPU work before handing storage to a CPU initializer."""
        refs = token.after_refs if refs is None else refs
        held = self._held_roots((token,) * len(refs), refs)
        for root, writable in held:
            self._check_raw_root(token, root, writable)
        self.materialize(token)
        roots = tuple(
            self.pools[root.resource].views(root.slots, root.generations, host=initialize, initialize=initialize)
            for root, _ in held
        )
        if (
            initialize
            and token.stream is not None
            and any(field.device.type == "cpu" for root in roots for field in root)
        ):
            # Admission zeroing and prior GPU readers must finish before CPU writes to mapped pages.
            token.stream.synchronize()
        if initialize:
            staged = self._initializers.setdefault(token.operation_id, {})
            roots = tuple(
                tuple(
                    staged.setdefault((root.resource, field, int(root.slots[field])), value)
                    if field in self.pools[root.resource].sparse_entries
                    else value
                    for field, value in enumerate(values)
                )
                for (root, _), values in zip(held, roots, strict=True)
            )
        return roots

    def materialize(self, token: PageWrite, selected: tuple[str, int, Slots] | None = None) -> None:
        """Raw private readers and publication require a value even for unvisited targets."""
        self._issued(token)
        if token.deferred is not None:
            with stream_scope(token.stream), torch.no_grad():
                token.deferred.materialize(partial(self._fill_write_versions, token), selected)

    def register_write_hooks(self, token: PageWrite, *, commit: Callable[[], None], abort: Callable[[], None]) -> None:
        self._issued(token)
        self._write_hooks.setdefault(token.operation_id, []).append((commit, abort))

    def publish(self, token: PageWrite) -> PagePublication:
        if hooks := self._write_hooks.get(token.operation_id):
            self._issued(token)
            with stream_scope(token.stream):
                for commit, _ in hooks:
                    commit()
        self.materialize(token)
        with stream_scope(token.stream):
            for (resource, field, slot), value in self._initializers.get(token.operation_id, {}).items():
                entries = self.pools[resource].sparse_entries[field]
                entries.init_dense_slot(slot, value)
        self._initializers.pop(token.operation_id, None)
        completion = self._finish_write(token, abort=False)
        return PagePublication(token.operation_id, token.before_refs, token.after_refs, completion)

    def abort(self, token: PageWrite) -> None:
        """End logical ownership now; future physical reuse waits for the queued writes."""
        self._issued(token)
        self._initializers.pop(token.operation_id, None)
        try:
            if hooks := self._write_hooks.get(token.operation_id):
                with stream_scope(token.stream):
                    for _, abort in reversed(hooks):
                        abort()
            if token.reuse is not None:
                with stream_scope(token.stream), torch.no_grad():
                    for callback in reversed(token.reuse.abort_callbacks):
                        callback()
        finally:
            self._finish_write(token, abort=True)

    def _finish_write(self, token: PageWrite, *, abort: bool) -> torch.cuda.Event | None:
        completion = self._record(token.stream)
        completed = self._events.completed()
        retained = self._ledger.publish(token.operation_id, self._events.add(completion), completed, abort)
        self._release_events(retained, token.stream)
        if token.reuse is not None:
            token.reuse.abort_callbacks.clear()
        self._write_hooks.pop(token.operation_id, None)
        return completion

    def pin_exact(self, refs: StateRefs, stream: torch.cuda.Stream | None = None) -> PagePin:
        self._require_stream(stream)
        pin_id, waits = self._ledger.pin_exact(_ref_columns(refs), _stream_id(stream))
        self._events.order(waits, stream)
        return PagePin(self._ledger, pin_id, refs, stream)

    def move_pin(self, pin: PagePin, stream: torch.cuda.Stream) -> PagePin:
        """Transfer an exact hold to a stream ordered after the prior reader, retaining remote readers."""
        self._require_stream(stream)
        self._issued(pin)
        if pin.stream is not None and pin.stream != stream:
            stream.wait_stream(pin.stream)
        moved = replace(pin, stream=stream)
        self._ledger.move_pin(pin.pin_id, _stream_id(pin.stream), _stream_id(stream))
        self.pin_revision += 1
        return moved

    def borrow_field(self, pin: PagePin, ref: StateRef, field: LayoutFieldId) -> torch.Tensor:
        """Read-only page view; use on pin.stream and discard before releasing pin.

        Native consumers must not mutate this alias. Private writes use write_field;
        owned exports use snapshot. The original pin owns completion and reclamation.
        """
        ((root, _),) = self._held_roots((pin,), StateRefs.of((ref,)))
        with stream_scope(pin.stream):
            return self.pools[root.resource].tensor(field, root.pages[field], writable=False).detach()

    def _access_pages(self, access: PagePin | PageWrite, refs: StateRefs | None = None) -> tuple[_Pages, ...]:
        self._require_live()
        return self._pages(
            self._ledger.access_pages(
                self._access_id(access), _stream_id(access.stream), None if refs is None else _ref_columns(refs)
            )
        )

    def _held_roots(
        self, access: tuple[PagePin | PageWrite, ...], refs: StateRefs
    ) -> tuple[tuple[PageBundle, frozenset[int] | None], ...]:
        result: list[tuple[PageBundle, frozenset[int] | None]] = []
        groups: dict[PagePin | PageWrite, tuple[_Pages, ...]] = {}
        tokens = dict.fromkeys(access)
        for token in tokens:
            selected = None
            if isinstance(token, PagePin):
                requested = (
                    refs if len(tokens) == 1 else refs.take([i for i, owner in enumerate(access) if owner is token])
                )
                if requested != token.refs:
                    selected = requested
            groups[token] = self._access_pages(token, selected)
        for token, ref in zip(access, refs, strict=True):
            for group in groups[token]:
                index = group.position(ref)
                if index is not None:
                    writable = (
                        None if group.written is None else frozenset(np.flatnonzero(group.written[index]).tolist())
                    )
                    result.append((group.bundle(index), writable))
                    break
            else:
                raise KeyError(ref)
        return tuple(result)

    def ref_resource(self, refs: StateRefs) -> str:
        """Look up a homogeneous selection's resource by its arena-wide lineage identity."""
        return self.resource_names[self._ledger.resource(int(refs.lineages[0]))]

    def access_resource(self, access: PagePin | PageWrite) -> str:
        """Read the homogeneous resource of an issued access without inspecting state records."""
        self._require_live()
        return self.resource_names[self._ledger.access_resource(self._access_id(access), _stream_id(access.stream))]

    def pinned_pages(self, pin: PagePin, refs: StateRefs) -> tuple[Slots, Slots]:
        if refs == pin.refs:
            (pages,) = self._access_pages(pin)
            positions = pages.refs.positions(refs)
            return pages.slots[positions], pages.generations[positions]
        # A filtered pin snapshot returns one exact row per requested ref.
        rows = self._access_pages(pin, refs)
        assert len(rows) == len(refs)
        return np.concatenate([row.slots for row in rows]), np.concatenate([row.generations for row in rows])

    def slot_matrix(self, access: PagePin | PageWrite, refs: StateRefs) -> tuple[str, Slots]:
        """Resolve a homogeneous array selection under its issued pin or private write."""
        return self.slots((access,), np.empty(0, dtype=np.int64), refs)

    def slots(self, access: tuple[PagePin | PageWrite, ...], owners: Slots, refs: StateRefs) -> tuple[str, Slots]:
        """Resolve numeric owner positions and exact slots in one native call."""
        self._require_live()
        resource, slots = self._ledger.slots(
            np.array(
                [[self._access_id(token) for token in access], [_stream_id(token.stream) for token in access]],
                dtype=np.int64,
            ),
            owners,
            _ref_columns(refs),
        )
        return self.resource_names[resource], slots

    def lazy_roots(self, access: tuple[PagePin | PageWrite, ...], owners: Slots, refs: StateRefs) -> LazyRoots:
        """Defer individual tensor views; batch slots stay in their exact pin/write matrix."""
        return LazyRoots(self, access, owners, refs)

    @staticmethod
    def _check_raw_root(token: PageWrite, root: PageBundle, writable: frozenset[int] | None) -> None:
        if token.reuse is not None:
            for field in range(len(root.slots)):
                token.reuse.check_raw_slots(root.resource, field, root.slots[field : field + 1])
        if writable is None or len(writable) != len(root.slots):
            raise ValueError("raw writable roots require ownership of every field")

    def borrow_roots(
        self, access: tuple[PagePin | PageWrite, ...], refs: StateRefs
    ) -> tuple[tuple[torch.Tensor, ...], ...]:
        """Every field of every ref, read under its pin (read-only views) or write (writable)."""
        self._require_live()
        for token in access:
            if isinstance(token, PageWrite) and token.deferred is not None:
                self.materialize(token)
        held = self._held_roots(access, refs)
        views: list[tuple[torch.Tensor, ...]] = []
        for token, (root, writable) in zip(access, held, strict=True):
            if isinstance(token, PageWrite):
                self._check_raw_root(token, root, writable)
            with stream_scope(token.stream):
                pools = self.pools[root.resource]
                fields = pools.views(root.slots, root.generations, writable=writable is not None)
                views.append(fields if writable is not None else tuple(view.detach() for view in fields))
        return tuple(views)

    def field_pool(self, resource: str, field: LayoutFieldId) -> torch.Tensor:
        """Bind stable graph storage; each invocation still supplies pin-authorized read slots."""
        return self.pools[resource].raw_pool(field)

    def field_slots(
        self, access: tuple[PagePin | PageWrite, ...], refs: StateRefs, field: LayoutFieldId
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """The field pool and each selected exact-version slot."""
        return self.lazy_roots(access, np.arange(len(access), dtype=np.int64), refs).field_slots(field, inspect=True)

    def send_field(
        self, pin: PagePin, ref: StateRef, field: LayoutFieldId, connection: Connection, peer_pid: int
    ) -> PageFieldTransfer:
        """Export over a dedicated channel; the original pin owns remote completion."""
        ((root, _),) = self._held_roots((pin,), StateRefs.of((ref,)))
        pools = self.pools[root.resource]
        if pools.layout.fields[field].sparse_dim is not None:
            raise ValueError("cannot export a sparse field over CUDA IPC")
        if field in pools.writer_fields:
            raise ValueError("cannot export a field the pin does not hold")
        value = pools.tensor(field, root.pages[field], writable=False)
        assert pin.stream is not None
        descriptor = PageFieldTransfer(
            self.plan_digest,
            pin.pin_id,
            root.ref,
            root.resource,
            field,
            root.pages[field],
            int(value.storage_offset()),
            CudaIpcStorage.export(value, pin.stream) if value.numel() else None,
        )
        payload = encode_boundary(descriptor).encode()
        self._remote_reads.setdefault(pin.pin_id, []).append(RemoteCompletion(connection, payload))
        # Retain completion before sending: even a partial send may expose the mapping.
        connection.send_bytes(payload)
        return descriptor

    def snapshot(self, pin: PagePin, ref: StateRef) -> tuple[torch.Tensor, ...]:
        """Clone a pinned version in its declared placement, ready on the caller's stream."""
        ((root, _),) = self._held_roots((pin,), StateRefs.of((ref,)))
        pools = self.pools[root.resource]
        with stream_scope(pin.stream):
            views = pools.views(root.slots, root.generations, host=True, writable=False)
            if pin.stream is not None and any(value.device.type == "cpu" for value in views):
                pin.stream.synchronize()
            copies = tuple(value.detach().clone() for value in views)
        if self.device.type == "cuda":
            assert pin.stream is not None
            consumer = torch.cuda.current_stream(self.device)
            if consumer != pin.stream:
                consumer.wait_stream(pin.stream)
                for value in copies:
                    if value.is_cuda:
                        value.record_stream(consumer)
        return copies

    def numeric_health(self) -> tuple[FieldNumericHealth, ...]:
        """Inspect current published roots via their exact snapshots; no work runs on the publish/step path."""
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        result: list[FieldNumericHealth] = []
        for group in self._inspect("live"):
            for ref in group.refs:
                pin = self.pin_exact(StateRefs.of((ref,)), stream)
                try:
                    result.extend(
                        FieldNumericHealth.read(group.resource, ref, LayoutFieldId(field), value)
                        for field, value in enumerate(self.snapshot(pin, ref))
                    )
                finally:
                    self.wait_release(self.release_pin(pin))
        return tuple(result)

    def release_pin(self, pin: PagePin) -> PageRelease:
        self._issued(pin)
        remote = tuple(self._remote_reads.get(pin.pin_id, ()))
        completion = self._record(pin.stream)
        completed = self._events.completed()
        release_id, retained = self._ledger.release_pin(
            pin.pin_id,
            self._events.add(completion),
            bool(remote),
            _stream_id(pin.stream),
            completed,
        )
        receipt = PageRelease(release_id, pin, completion, remote)
        self._remote_reads.pop(pin.pin_id, None)
        if remote:
            self.pending_releases[receipt] = None
        self._release_events(retained, pin.stream)
        return receipt

    def wait_release(self, receipt: PageRelease) -> None:
        self._require_live()
        if receipt.completion is not None:
            receipt.completion.synchronize()
        for read in receipt.remote_reads:
            read.synchronize()
        self.collect_completed()

    def release_complete(self, receipt: PageRelease) -> bool:
        self._require_live()
        self.collect_completed()
        return receipt not in self.pending_releases

    def retire(self, refs: StateRefs, *, successors: StateRefs | None = None) -> None:
        self._require_live()
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        replacements = None if successors is None else _ref_columns(successors)
        self._release_events(self._ledger.retire(_ref_columns(refs), replacements), stream)
        self.collect_completed()

    def collect_completed(self, *, wait: bool = False) -> None:
        """Release pins whose remote readers have finished; local releases already happened behind their fence."""
        self._require_live()
        for receipt in tuple(self.pending_releases):
            if wait:
                for read in receipt.remote_reads:
                    read.synchronize()
            elif not all(read.query() for read in receipt.remote_reads):
                continue
            retained = self._ledger.complete_release(receipt.release_id, self._events.completed())
            del self.pending_releases[receipt]
            self._release_events(retained, receipt.pin.stream)
        for pools, stream in tuple(self._retry_reclaim.items()):
            pools.reclaim(self._events, stream)
            del self._retry_reclaim[pools]
        for pools in self._indirect_pools:
            for entries in pools.sparse_entries.values():
                entries.collect_completed(wait=wait)

    def _release_events(self, retained: Slots, stream: torch.cuda.Stream | None) -> None:
        self.pin_revision += 1
        self._events.retain(retained)
        for i, pools in enumerate(self._indirect_pools):
            try:
                pools.reclaim(self._events, stream)
            except Exception:
                self._retry_reclaim.update(dict.fromkeys(self._indirect_pools[i:], stream))
                raise
            self._retry_reclaim.pop(pools, None)

    def _access_id(self, token: PagePin | PageWrite) -> int:
        if token.issuer is not self._ledger:
            raise ValueError("page token belongs to another arena")
        return token.pin_id if isinstance(token, PagePin) else -token.operation_id

    def _issued(self, token: PagePin | PageWrite) -> None:
        self._require_live()
        if not self._ledger.valid_access(self._access_id(token), _stream_id(token.stream)):
            raise RuntimeError("page access is no longer valid on this stream")

    def _require_live(self) -> None:
        if self._poisoned:
            raise RuntimeError(
                "this engine's state storage stopped after an earlier error; create a new engine with pllm.make_llm"
            )

    def _require_stream(self, stream: torch.cuda.Stream | None) -> None:
        self._require_live()
        if stream is None and self.device.type == "cuda":
            raise ValueError("A CUDA PageBundleArena needs a stream; pass torch.cuda.current_stream()")
        self._order(self._initialization, stream)
        if stream is not None and stream.cuda_stream not in self._storage_streams:
            # The arena may be destroyed after asynchronous cancellation. CUDA's
            # allocator must retain its backing on every declared reader/writer lane.
            for pools in self.pools.values():
                pools.record_stream(stream)
            self._storage_streams[stream.cuda_stream] = stream

    def _record(self, stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
        try:
            return record_event(stream)
        except Exception:
            self._poisoned = True
            self.pin_revision += 1
            raise

    @staticmethod
    def _order(event: torch.cuda.Event | None, stream: torch.cuda.Stream | None) -> None:
        if event is not None and stream is not None:
            stream.wait_event(event)
