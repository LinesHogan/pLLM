"""Cold physical capacity facts for the shared CPU/CUDA PageBundle arena."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from math import prod
from pathlib import Path

from pllm.contracts.compilation import PlanBundle
from pllm.contracts.request_identity import RequestKeyField
from pllm.contracts.semantic_graph import (
    SchedulerTimeline,
    SemanticGraph,
    StateEffectKind,
    StateResource,
    StateScope,
)
from pllm.contracts.state_feed import FEED_SLOTS
from pllm.contracts.state_representation import (
    StateDeviceKind,
    StateProviderPlan,
    StateRepresentationDecision,
)
from pllm.contracts.tensor_layout import (
    TensorFieldSpec,
    TensorLayoutBinding,
    TensorLayoutDecision,
    TensorLayoutRequest,
    TensorLayoutSpec,
)
from pllm.execution.scheduler import compile_schedule, intern_tensor_layouts


def compile_page_bundle_plan(
    declaration: tuple[SemanticGraph, TensorLayoutRequest],
    timeline: SchedulerTimeline,
    provider: "PageBundleProviderFacts",
    max_admitted_lineages: int,
    state_page_budget_bytes: int,
    *,
    sparse_step_entries: tuple[tuple[str, int, int], ...] = (),
    in_place_overwrite_fields: Mapping[str, tuple[int, ...]] = {},
) -> PlanBundle:
    """Reserve state pages and compile against both budgets. A lagged schedule with no model
    reads can retain extra boundary versions whose count is known only after placement.
    """
    graph, layouts = declaration
    layout_decision = intern_tensor_layouts(layouts)
    reserve = partial(
        _reserve_states,
        graph,
        layouts,
        layout_decision,
        provider,
        max_admitted_lineages,
        sparse_step_entries,
    )
    states = reserve(0, in_place_overwrite_fields)
    schedule = None
    if timeline.visibility is not None and timeline.visibility.lag > 0 and not graph.model_reads:
        unbudgeted = compile_schedule(graph, replace(timeline, execution_peak_budget_bytes=None), state=states)
        history = max((task.read_distance for task in unbudgeted.tasks), default=0)
        if history:
            states = reserve(history, {})
        elif (state_page_budget_bytes == 0 or states.reserved_bytes <= state_page_budget_bytes) and (
            timeline.execution_peak_budget_bytes is None
            or unbudgeted.peak_memory_bytes <= timeline.execution_peak_budget_bytes
        ):
            schedule = unbudgeted
    if schedule is None:
        schedule = compile_schedule(graph, timeline, state=states, state_page_budget_bytes=state_page_budget_bytes)
    # Post-sample overlap and side-stream tasks repin/retain whole-step pins across steps,
    # defeating single-page destructive sole ownership; fall back to transactional CoW if scheduled.
    if in_place_overwrite_fields and any(
        task.read_origin == "latest" or task.read_distance > 0 or task.lane == "side" for task in schedule.tasks
    ):
        states = reserve(max((task.read_distance for task in schedule.tasks), default=0), {})
        schedule = compile_schedule(graph, timeline, state=states, state_page_budget_bytes=state_page_budget_bytes)
    return PlanBundle(graph, timeline, schedule, states, layouts, layout_decision, sparse_step_entries)


def _reserve_states(
    graph: SemanticGraph,
    layouts: TensorLayoutRequest,
    layout_decision: TensorLayoutDecision,
    provider: "PageBundleProviderFacts",
    max_admitted_lineages: int,
    sparse_step_entries: tuple[tuple[str, int, int], ...],
    history: int,
    in_place_overwrite_fields: Mapping[str, tuple[int, ...]] = {},
) -> StateRepresentationDecision:
    """Reserve one plan per state and check that host tables fit available memory."""
    plans = tuple(
        provider.materialize_plan(
            resource=entry.resource,
            layout=entry.layout,
            binding=binding,
            max_admitted_lineages=max_admitted_lineages,
            graph=graph,
            history=history,
            step_entries={field: count for name, field, count in sparse_step_entries if name == entry.resource},
            in_place_candidates=in_place_overwrite_fields.get(entry.resource, ()),
        )
        for entry, binding in zip(layouts.layouts, layout_decision.bindings, strict=True)
    )
    host_bytes = sum(plan.host_bytes for plan in plans)
    if host_bytes:
        available = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        if host_bytes > available:
            raise ValueError(
                'host tables do not fit available host memory; reduce the tables or declare placement="device"'
            )
    return StateRepresentationDecision(plans, sum(plan.reserved_bytes for plan in plans))


def page_stride_bytes(field: TensorFieldSpec) -> int:
    size = prod(field.shape) * field.dtype.itemsize
    return (size + field.alignment_bytes - 1) // field.alignment_bytes * field.alignment_bytes


def dense_slab_geometry(field: TensorFieldSpec, capacity: int) -> tuple[int, int, int]:
    """Page stride, alignment and total backing length, in dtype elements."""
    size = field.dtype.itemsize
    stride = page_stride_bytes(field) // size
    alignment = max(field.alignment_bytes // size, 1)
    return stride, alignment, capacity * stride + alignment - 1


# Standalone pools without a specialized workload reserve a 512-write prefill.
DEFAULT_STEP_ENTRIES = 512


def sparse_entry_capacity(slot_capacity: int, count: int, step_entries: int = DEFAULT_STEP_ENTRIES) -> int:
    """Reserve all live maps' payloads, the shared zero and one packed step's new entries."""
    return slot_capacity * count + 1 + step_entries


def sparse_step_copy_bytes(shape: tuple[int, ...], itemsize: int, dim: int, max_writes: int) -> int:
    """Copy one slot map and up to max_writes whole payload entries."""
    dim %= len(shape)
    return shape[dim] * 8 + max_writes * prod(shape[:dim] + shape[dim + 1 :]) * itemsize


def sparse_entry_bytes(field: TensorFieldSpec, slot_capacity: int, step_entries: int = DEFAULT_STEP_ENTRIES) -> int:
    """Device bytes reserved by `SparseEntryPool` (entry payloads plus int64 entry map)."""
    if field.sparse_dim is None:
        return 0
    count = field.shape[field.sparse_dim]
    entry_elements = prod(size for axis, size in enumerate(field.shape) if axis != field.sparse_dim)
    payload_bytes = sparse_entry_capacity(slot_capacity, count, step_entries) * entry_elements * field.dtype.itemsize
    map_bytes = slot_capacity * count * 8
    return payload_bytes + map_bytes


def field_reservation(field: TensorFieldSpec, pages: int, host: bool, step_entries: int) -> int:
    if field.sparse_dim is not None and not host:
        return sparse_entry_bytes(field, pages, step_entries)
    return dense_slab_geometry(field, pages)[2] * field.dtype.itemsize


def version_capacity(lineages: int, history: int, *, written: bool) -> int:
    """Pages per field that the admitted lineages of one state can hold at the same time.

    Each admitted lineage holds:
    - 1, the version its step reads, pinned until the step commits;
    - `history`, the older versions the post-sample overlap keeps for lagged readers. Its newest pin is
      the latest published version, which therefore needs no root of its own. A retired lineage still
      pinned there shares its seat with the lineage admitted next, which has no history yet;
    - 1 if a task writes the state, the private version a transition fills before it publishes.

    Released pages are reused behind GPU completion fences, so in-flight GPU reads reserve nothing.
    """
    return (1 + history + written) * lineages


def written_while_requests_run(graph: SemanticGraph, resource: StateResource) -> bool:
    """Whether a task may write `resource` while requests pin an earlier instance version.

    Both step-driven updates and mid-flight control-plane updates (`import_state`, `train_batch`) can publish
    a new version while in-flight requests hold an older instance state across decode steps.
    """
    return any(
        effect.resource == resource and effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH)
        for task in graph.tasks
        for effect in task.effects
    )


@dataclass(frozen=True, slots=True)
class PageBundleProviderFacts:
    """Where state pages live. Test harnesses that hold extra pins set aside `minimum_pages` per state."""

    device_kind: StateDeviceKind = StateDeviceKind.CPU
    minimum_pages: int = 0

    def materialize_plan(
        self,
        *,
        resource: str,
        layout: TensorLayoutSpec,
        binding: TensorLayoutBinding,
        max_admitted_lineages: int,
        graph: SemanticGraph,
        history: int,
        step_entries: Mapping[int, int] = {},
        in_place_candidates: tuple[int, ...] = (),
    ) -> StateProviderPlan:
        """Reserve every version one state can hold at once, so a transition never waits for a page.

        Older versions are held only by pins, which keep the fields readers read; fields only the state's writer
        reads (AdamW's step and moments) need the latest version and the private one per lineage.
        """
        state = next(state for state in graph.states if state.resource == resource)
        instance = state.scope is StateScope.INSTANCE
        lineages = 1 if instance else max_admitted_lineages
        borrowed = any(state.resource in group.borrowed_resources for group in graph.input_groups)
        if borrowed:
            capacity = FEED_SLOTS
        elif instance and state.immutable:
            capacity = 1
        elif instance:
            # One lineage, plus the version each admitted request pins when an Adapter or ActivationPatch reads it
            # (requests keep their admission version) and a task writes the state while they run. Admitting one
            # request per written step pins distinct versions; after 1 + history more writes all of them are older
            # than the lineage's own versions. A state written only from host batches changes once per generate
            # call: its requests pin the version before or after that write, both within the lineage's own.
            pinned = state.resource in graph.admission_reads and written_while_requests_run(graph, state.resource)
            pins = max_admitted_lineages if pinned else 0
            capacity = version_capacity(1, history, written=True) + pins
        else:
            capacity = version_capacity(max_admitted_lineages, history, written=not state.immutable)
        writer_capacity = version_capacity(lineages, 0, written=True)
        # Single-page destructive overwrite applies only to dense, device-placed, request-local
        # states with zero retained history, no extra test-harness pins, and no admission pins.
        eligible_in_place = (
            tuple(
                sorted(
                    {
                        field_id
                        for field_id in in_place_candidates
                        if 0 <= field_id < len(layout.fields)
                        and layout.fields[field_id].sparse_dim is None
                        and field_id not in state.writer_fields
                    }
                )
            )
            if (
                in_place_candidates
                and self.minimum_pages == 0
                and history == 0
                and not borrowed
                and not instance
                and not state.immutable
                and state.placement != "host"
                and state.resource not in graph.admission_reads
                and RequestKeyField.REQUEST_ID in state.key_fields
                and RequestKeyField.ROUTE not in state.key_fields
            )
            else ()
        )
        in_place_set = frozenset(eligible_in_place)
        capacities = tuple(
            max(
                self.minimum_pages,
                lineages if field in in_place_set else (writer_capacity if field in state.writer_fields else capacity),
            )
            for field in range(len(layout.fields))
        )
        reserved_bytes = sum(
            field_reservation(
                field,
                pages,
                state.placement == "host",
                step_entries.get(field.field_id, DEFAULT_STEP_ENTRIES),
            )
            for pages, field in zip(capacities, layout.fields, strict=True)
        )
        return StateProviderPlan(
            resource=resource,
            device_kind=self.device_kind,
            layout_id=binding.layout_id,
            max_admitted_lineages=lineages,
            page_capacities=capacities,
            reserved_bytes=0 if state.placement == "host" else reserved_bytes,
            host_bytes=reserved_bytes if state.placement == "host" else 0,
            in_place_fields=eligible_in_place,
            capabilities=tuple(
                sorted(
                    (
                        f"device/{self.device_kind.value}@1",
                        "optimizer/adamw@1",
                        "state/exact_versions@1",
                        "transition/full_root@1",
                        *(("state/fenced_reclaim@1",) if self.device_kind is StateDeviceKind.CUDA else ()),
                    )
                )
            ),
        )
