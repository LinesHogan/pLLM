"""Analyze whole-program state access and synthesize physical storage policy.

Layout synthesis is deterministic and consumes immutable logical facts only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING

from torch.fx import GraphModule, Node
from torch.utils._pytree import tree_leaves

from pllm.contracts.semantic_graph import (
    SemanticInputSource,
    SemanticTask,
    StateEffectKind,
    StateResource,
    StateSelectionInputSource,
    TaskSymbol,
)
from pllm.contracts.tensor_layout import (
    LayoutFieldId,
    StateTensorLayout,
    TensorFieldSpec,
    TensorLayoutRequest,
    TensorLayoutSpec,
)
from pllm.contracts.write_contract import (
    IN_PLACE,
    CopyAll,
    CopyOnly,
    CopyPolicy,
    DeferCopies,
    IndexedSparseWrite,
    WriteContract,
    authored_write_contract,
)
from pllm.execution.indexed_sparse_access import indexed_sparse_access
from pllm.execution.logical_state import FieldAccessSummary, FieldStorageDecision, LogicalFieldSpec, LogicalStateSchema
from pllm.execution.model_sites import StateInput
from pllm.execution.residual_state import StepMemory
from pllm.execution.tensor_task import field_writer_contract
from pllm.execution.torch_private import tensor_node_metadata

if TYPE_CHECKING:
    from pllm.execution.attention_methods import AttentionFact
    from pllm.execution.model_sites import SiteInput
    from pllm.execution.residual_state_binding import StepMemoryAnalysis
    from pllm.execution.tensor_declaration import TensorDeclaration
    from pllm.execution.tensor_task import TensorTask

AUTO_SPARSE_MIN_BYTES = 64 * 1024
AUTO_SPARSE_MIN_ENTRIES = 8
AUTO_SPARSE_MAX_WRITE_RATIO = 0.25


def has_dense_read(graph: GraphModule, placeholder: Node, dim: int, *, identity_return: bool = False) -> bool:
    """Accept only complete entry reads and functional writes on the incoming state."""
    if placeholder.graph is not graph.graph:
        raise ValueError("placeholder does not belong to the functional graph")
    sample = tensor_node_metadata(placeholder)
    for user in placeholder.users:
        # The functional transition returns every carry. Passing the incoming
        # field straight through its own output does not materialize its rows.
        if user.op == "output" and identity_return and sum(v is placeholder for v in tree_leaves(user.args)) == 1:
            continue
        if sample is None or indexed_sparse_access(user, placeholder, sample.ndim, dim) is None:
            return True
    return False


def _blocked(
    field: LogicalFieldSpec, summary: FieldAccessSummary, sparse: list[IndexedSparseWrite]
) -> tuple[IndexedSparseWrite | None, str]:
    if not sparse:
        return None, "No indexed writer was proven."
    first = sparse[0]
    if not field.shape or not -len(field.shape) <= first.dim < len(field.shape):
        return first, "Indexed writer axis is outside the field shape."
    dim = first.dim % len(field.shape)
    first = replace(first, dim=dim)
    if len(sparse) != len(summary.write_modes) or any(mode.dim % len(field.shape) != dim for mode in sparse):
        return first, "Conflicting writers do not all write complete entries along the same axis."
    if summary.dense_read:
        return first, "A dense reader requires full-tensor materialization."
    if any(mode.max_writes is None for mode in sparse):
        return first, "Dynamic max_writes prevents a bounded sparse write ratio."
    limit = max(mode.max_writes for mode in sparse if mode.max_writes is not None)
    first = replace(first, max_writes=limit)
    entries = field.shape[dim]
    if entries < AUTO_SPARSE_MIN_ENTRIES:
        return first, f"Small entry count: fewer than {AUTO_SPARSE_MIN_ENTRIES} entries."
    if prod(field.shape) * field.dtype.itemsize < AUTO_SPARSE_MIN_BYTES:
        return first, "Small tensor: storage is below 64 KiB."
    if limit / entries > AUTO_SPARSE_MAX_WRITE_RATIO:
        return first, "High write ratio: more than one quarter of entries may change."
    if summary.packed_optimizer:
        return first, "Packed optimizer storage requires dense fields."
    if dim in summary.tp_sharded_axes:
        return first, "The sparse entry axis is tensor-parallel sharded."
    return first, ""


def synthesize_physical_layouts(
    logical_states: Mapping[str, LogicalStateSchema],
    access_summaries: Mapping[tuple[str, int], FieldAccessSummary],
    *,
    verified_sparse_fields: frozenset[tuple[str, int]] = frozenset(),
) -> tuple[TensorLayoutRequest, dict[tuple[str, int], FieldStorageDecision]]:
    decisions: dict[tuple[str, int], FieldStorageDecision] = {}
    layouts: list[StateTensorLayout] = []
    for resource, schema in sorted(logical_states.items()):
        fields: list[TensorFieldSpec] = []
        for field in schema.fields:
            summary = access_summaries.get(
                (resource, field.field_id),
                FieldAccessSummary(resource, field.field_id, field.name, (), (), False, field.shard or (), False),
            )
            sparse = [mode for mode in summary.write_modes if isinstance(mode, IndexedSparseWrite)]
            mode, reason = _blocked(field, summary, sparse)
            explicit = field.storage_hint if isinstance(field.storage_hint, int) else None
            resolved: int | None = None
            if explicit is not None:
                if explicit in summary.tp_sharded_axes:
                    raise ValueError(
                        f"{resource}.{field.name}: sparse_dim={explicit} cannot use a tensor-parallel sharded axis; "
                        "choose a replicated axis or tensor_parallel_size=1"
                    )
                if summary.packed_optimizer:
                    raise ValueError(
                        f"{resource}.{field.name}: sparse_dim={explicit} is incompatible with packed optimizer state; "
                        "omit sparse_dim or remove the optimizer"
                    )
                resolved = explicit
                origin = "explicit"
            elif field.storage_hint == "dense":
                origin, reason = "dense_forced", "Dense storage was explicitly requested."
            elif mode is not None and not reason:
                resolved, origin, reason = (
                    mode.dim,
                    "inferred",
                    "All writers use bounded indexed updates with sparse reads.",
                )
            elif mode is not None:
                origin = "blocked_fallback"
            else:
                origin = "dense_default"
            if resolved is not None:
                if summary.dense_read:
                    reason = "A dense reader requires full-tensor materialization."
                elif (resource, field.field_id) not in verified_sparse_fields or mode is None or resolved != mode.dim:
                    reason = "Execution requires a verified indexed sparse step plan for every writer."
                else:
                    reason = ""
                if reason:
                    resolved, origin = None, "blocked_fallback"
                else:
                    reason = "A verified sparse step plan reads and updates complete entries."
            decisions[resource, field.field_id] = FieldStorageDecision(
                resource, field.field_id, field.name, explicit, resolved, origin, reason, mode
            )
            fields.append(TensorFieldSpec(field.field_id, field.shape, field.dtype, field.alignment_bytes, resolved))
        layouts.append(StateTensorLayout(resource, TensorLayoutSpec(f"{resource}@1", tuple(fields))))
    return TensorLayoutRequest(tuple(layouts)), decisions


_TaskContracts = dict[TaskSymbol, tuple[WriteContract | None, CopyPolicy]]


def analyze_field_accesses(
    binding: TensorDeclaration, analyses: tuple[StepMemoryAnalysis, ...]
) -> tuple[dict[tuple[str, int], FieldAccessSummary], _TaskContracts]:
    """Combine residual, overlay and authored task contracts before storage selection."""
    task_contracts: _TaskContracts = {}
    packed = {state.resource for state in binding.graph.states if state.writer_fields}
    summaries: dict[tuple[str, int], FieldAccessSummary] = {
        (resource, field.field_id): FieldAccessSummary(
            resource, field.field_id, field.name, (), (), False, field.shard or (), resource in packed
        )
        for resource, schema in binding.logical_states.items()
        for field in schema.fields
    }

    def add(writer: str, contract: WriteContract) -> None:
        for key, mode in contract.fields:
            if not isinstance(key, int) or (contract.resource, key) not in summaries:
                continue
            previous = summaries[contract.resource, key]
            summaries[contract.resource, key] = replace(
                previous, writers=(*previous.writers, writer), write_modes=(*previous.write_modes, mode)
            )

    def add_conservative_writes(task: SemanticTask) -> None:
        for effect in task.effects:
            schema = binding.logical_states.get(effect.resource)
            if schema is not None and effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH):
                fields = tuple((field.field_id, IN_PLACE) for field in schema.fields)
                add(task.symbol, WriteContract(fields, effect.resource))

    def dense(resource: str, field_id: int) -> None:
        key = resource, field_id
        if key in summaries:
            summaries[key] = replace(summaries[key], dense_read=True)

    def mark_port(source: SemanticInputSource, field: int | None = None) -> None:
        if isinstance(source, StateSelectionInputSource) and source.resource in binding.logical_states:
            if field is not None:
                dense(source.resource, field)
            else:
                for item in binding.logical_states[source.resource].fields:
                    dense(source.resource, item.field_id)

    declarations = {task.symbol: task for task in binding.graph.tasks}
    analyzed_names = {analysis.rewrite.name for analysis in analyses}
    covered: set[str] = {f"{name}.memory" for name in analyzed_names}
    for analysis in analyses:
        memory = analysis.rewrite.memory
        assert isinstance(memory, StepMemory)
        carry_fields = dict(memory.fields)
        for writer, contract in analysis.write_contracts:
            add(writer, contract.remap(lambda name: carry_fields[str(name)].view.field))
        for resource, field_id in analysis.dense_reads:
            dense(resource, field_id)
    for symbol, operation in binding.operations.items():
        if str(symbol).removesuffix(".memory") in analyzed_names:
            continue
        contract = operation.write_contract
        if binding.overlay_math is not None and binding.overlay_math.task == symbol:
            contract = binding.overlay_math.write_contract
        if contract is not None:
            add(str(symbol), contract)
            covered.add(str(symbol))
        # Native and overlay callables borrow complete roots; opaque reads cannot prove entry access.
        for port in declarations[symbol].inputs:
            mark_port(port.source)
    for symbol, task in binding.tensor_tasks.items():
        resource = task.writer.resource if task.writer is not None else task.resource
        declaration = declarations[symbol]
        contract, policy = resolve_task_write_policy(binding, task, declaration, resource)
        task_contracts[symbol] = contract, policy
        covered.add(str(symbol))
        if contract is None:
            add_conservative_writes(declaration)
        else:
            add(str(symbol), contract)
        for port in task.ports.values():
            mark_port(port.source, port.field)
    for task in binding.graph.tasks:
        if str(task.symbol) not in covered:
            add_conservative_writes(task)

    # Other model consumers read full fields unless their functional residual analysis proved otherwise.
    def _mark_dense_readers(
        inputs: Iterable[tuple[str, SiteInput | AttentionFact]], carries: tuple[StateInput, ...] = ()
    ) -> None:
        for _, source in inputs:
            if isinstance(source, StateInput) and source not in carries:
                dense(str(source.resource), source.view.field)

    for rewrite in binding.sites.rewrites:
        _mark_dense_readers(rewrite.read_inputs)
        carries = (
            rewrite.memory.carries if rewrite.name in analyzed_names and isinstance(rewrite.memory, StepMemory) else ()
        )
        _mark_dense_readers(rewrite.inputs, carries)
        for result in rewrite.results:
            if result.producer is not None:
                _mark_dense_readers(result.producer.inputs)
    for overlay in binding.effects.overlay_bindings:
        for view in overlay.fields:
            dense(overlay.resource, view.field)
        if overlay.route is not None:
            dense(overlay.route.resource, overlay.route.field.field)
    for patch in binding.effects.activation_bindings:
        for view in patch.fields:
            dense(str(patch.resource), view.field)
        if patch.route_resource is not None and patch.route_field is not None:
            dense(str(patch.route_resource), patch.route_field.field)
    for method in binding.attention.methods.values():
        _mark_dense_readers(method.inputs)
    for program in (binding.custom_forward_programs or {}).values():
        _mark_dense_readers(program.parameters)
    return summaries, task_contracts


def verified_sparse_fields(
    analyses: tuple[StepMemoryAnalysis, ...], summaries: Mapping[tuple[str, int], FieldAccessSummary]
) -> frozenset[tuple[str, int]]:
    """A physical entry pool can serve one scheduled writer per forward."""
    schedules: Counter[tuple[str, int]] = Counter()
    for analysis in analyses:
        memory = analysis.rewrite.memory
        assert isinstance(memory, StepMemory)
        schedules.update((str(source.resource), source.view.field) for source in memory.carries)
    covered: set[tuple[str, int]] = set()
    for analysis in analyses:
        writers = {name for name, _ in analysis.write_contracts}
        for field in analysis.verified_sparse_fields:
            if schedules[field] == 1 and writers.issuperset(summaries[field].writers):
                covered.add(field)
    return frozenset(covered)


def resolve_task_write_policy(
    binding: TensorDeclaration, task: TensorTask, declaration: SemanticTask, resource: StateResource
) -> tuple[WriteContract | None, CopyPolicy]:
    """Resolve authored promises and partial views once, without constructing an executor."""
    writer = task.writer
    base = field_writer_contract(writer, binding.logical_states[writer.resource].shapes) if writer is not None else None
    fields: dict[str, str | int] = {
        name: int(view.field) for (owner, name), view in binding.field_views.items() if owner == resource
    }
    fields.update(
        (name, int(port.field))
        for name, port in task.ports.items()
        if port.field is not None
        and isinstance(port.source, StateSelectionInputSource)
        and port.source.resource == resource
    )
    writes = any(effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH) for effect in declaration.effects)
    authored = authored_write_contract(task.function, fields, resource=resource) if fields and writes else None
    if base is None:
        return authored, CopyAll()
    copies = CopyOnly(tuple(LayoutFieldId(int(key)) for key, mode in base.fields if mode.requires_pre_copy))
    if authored is None:
        return base, copies
    modes = tuple((key, IN_PLACE if base.mode(key).requires_pre_copy else mode) for key, mode in authored.fields)
    return replace(authored, fields=modes), copies


def step_memory_copy_policy(
    contract: WriteContract, decisions: Mapping[tuple[str, int], FieldStorageDecision]
) -> CopyPolicy:
    """Split-slot recurrences read their source before claiming complete destinations."""
    for key, mode in contract.fields:
        if isinstance(mode, IndexedSparseWrite):
            if not isinstance(key, int) or decisions[contract.resource, key].resolved_sparse_dim != mode.dim:
                return CopyAll()
        elif mode.requires_pre_copy:
            return CopyAll()
    return DeferCopies() if contract.fields else CopyAll()
