"""Analyze whole-program state access and synthesize physical storage policy.

Layout synthesis is deterministic and consumes immutable logical facts only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING

from torch.fx import GraphModule, Node
from torch.utils._pytree import tree_leaves

from pllm.contracts.semantic_graph import (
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
    OVERWRITE,
    CopyAll,
    CopyOnly,
    CopyPolicy,
    DeferCopies,
    IndexedSparseWrite,
    WriteContract,
)
from pllm.execution.logical_state import FieldAccessSummary, FieldStorageDecision, LogicalFieldSpec, LogicalStateSchema
from pllm.execution.op_contract import authored_write_contract
from pllm.execution.residual_state import StepMemory
from pllm.execution.torch_private import tensor_node_metadata

if TYPE_CHECKING:
    from pllm.execution.residual_state_binding import StepMemoryAnalysis
    from pllm.execution.tensor_declaration import TensorDeclaration
    from pllm.execution.tensor_task import TensorTask
    from pllm.execution.workload_lowering import WorkloadContext

AUTO_SPARSE_MIN_BYTES = 64 * 1024
AUTO_SPARSE_MIN_ENTRIES = 8
AUTO_SPARSE_MAX_WRITE_RATIO = 0.25


def has_dense_read(graph: GraphModule, placeholder: Node, dim: int, *, identity_return: bool = False) -> bool:
    """Accept only complete entry reads and functional writes on the incoming state."""
    if placeholder.graph is not graph.graph:
        raise ValueError("placeholder does not belong to the functional graph")
    sample = tensor_node_metadata(placeholder)
    for user in placeholder.users:
        target = str(user.target)
        args = user.args
        # The functional transition returns every carry. Passing the incoming
        # field straight through its own output does not materialize its rows.
        if user.op == "output" and identity_return and sum(v is placeholder for v in tree_leaves(args)) == 1:
            continue
        if (
            user.op != "call_function"
            or not args
            or args[0] is not placeholder
            or any(arg is placeholder for arg in tree_leaves((args[1:], user.kwargs)))
        ):
            return True
        if target in ("aten.index_select.default", "aten.index_copy.default"):
            if (
                len(args) > 1
                and isinstance(args[1], int)
                and sample is not None
                and sample.ndim
                and args[1] % sample.ndim == dim % sample.ndim
            ):
                continue
        if target in ("aten.index.Tensor", "aten.index_put.default") and len(args) > 1:
            indices = args[1]
            if isinstance(indices, (tuple, list)):
                axes = tuple(i for i, index in enumerate(indices) if index is not None)
                if axes == (dim,):
                    continue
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
    cuda_sparse_fields: frozenset[tuple[str, int]] | None = None,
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
            sparse: list[IndexedSparseWrite] = []
            for writer in summary.write_modes:
                match writer:
                    case IndexedSparseWrite():
                        sparse.append(writer)
                    case _:
                        continue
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
                incompatible = len(sparse) != len(summary.write_modes) or any(
                    writer.dim % len(field.shape) != explicit for writer in sparse
                )
                reason = (
                    "Dense fallback: a writer does not preserve complete sparse entries."
                    if incompatible
                    else "Dense fallback: a dense reader materializes the field."
                    if summary.dense_read
                    else "Explicit sparse entry axis."
                )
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
            if cuda_sparse_fields is not None and resolved is not None:
                if summary.dense_read:
                    reason = "A dense reader requires full-tensor materialization on CUDA."
                elif (resource, field.field_id) not in cuda_sparse_fields or mode is None or resolved != mode.dim:
                    reason = "CUDA execution requires a verified indexed sparse step plan for every writer."
                else:
                    reason = ""
                if reason:
                    resolved, origin = None, "blocked_fallback"
                else:
                    reason = "A verified CUDA sparse step plan reads and updates complete entries."
            decisions[resource, field.field_id] = FieldStorageDecision(
                resource, field.field_id, field.name, explicit, resolved, origin, reason, mode
            )
            fields.append(TensorFieldSpec(field.field_id, field.shape, field.dtype, field.alignment_bytes, resolved))
        layouts.append(StateTensorLayout(resource, TensorLayoutSpec(f"{resource}@1", tuple(fields))))
    return TensorLayoutRequest(tuple(layouts)), decisions


_TaskContracts = dict[TaskSymbol, tuple[WriteContract | None, CopyPolicy]]


def analyze_field_accesses(
    ctx: WorkloadContext, binding: TensorDeclaration, analyses: tuple[StepMemoryAnalysis, ...] = ()
) -> tuple[dict[tuple[str, int], FieldAccessSummary], _TaskContracts]:
    """Combine residual, overlay and authored task contracts before storage selection."""
    if not analyses:
        from pllm.execution.residual_state_binding import analyze_step_memories

        analyses = analyze_step_memories(ctx, binding)
    task_contracts: _TaskContracts = {}
    summaries: dict[tuple[str, int], FieldAccessSummary] = {
        (resource, field.field_id): FieldAccessSummary(
            resource,
            field.field_id,
            field.name,
            (),
            (),
            False,
            field.shard or (),
            bool(next(state for state in binding.graph.states if state.resource == resource).writer_fields),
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

    def dense(resource: str, field_id: int) -> None:
        key = resource, field_id
        if key in summaries:
            summaries[key] = replace(summaries[key], dense_read=True)

    analyzed_names = {analysis.name for analysis in analyses}
    covered: set[str] = {f"{name}.memory" for name in analyzed_names}
    for analysis in analyses:
        memory = analysis.rewrites[0].memory
        assert isinstance(memory, StepMemory) and memory.recurrence is not None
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
        for port in next(task for task in binding.graph.tasks if task.symbol == symbol).inputs:
            if isinstance(port.source, StateSelectionInputSource):
                for field in binding.logical_states.get(
                    port.source.resource, LogicalStateSchema(port.source.resource, ())
                ).fields:
                    dense(str(port.source.resource), field.field_id)
    for symbol, task in binding.tensor_tasks.items():
        resource = task.writer.resource if task.writer is not None else task.resource
        declaration = next(item for item in binding.graph.tasks if item.symbol == symbol)
        contract, policy = resolve_task_write_policy(binding, task, declaration, resource)
        task_contracts[symbol] = contract, policy
        covered.add(str(symbol))
        if contract is not None:
            add(str(symbol), contract)
        elif any(effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH) for effect in declaration.effects):
            for effect in declaration.effects:
                schema = binding.logical_states.get(str(effect.resource))
                if schema is not None and effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH):
                    add(
                        str(symbol),
                        WriteContract(
                            tuple((field.field_id, IN_PLACE) for field in schema.fields), str(effect.resource)
                        ),
                    )
        for port in task.ports.values():
            if isinstance(port.source, StateSelectionInputSource):
                if port.field is not None:
                    dense(str(port.source.resource), port.field)
                else:
                    for field in binding.logical_states[port.source.resource].fields:
                        dense(str(port.source.resource), field.field_id)
    for task in binding.graph.tasks:
        if str(task.symbol) in covered:
            continue
        for effect in task.effects:
            if effect.kind in (StateEffectKind.READ, StateEffectKind.PUBLISH):
                continue
            schema = binding.logical_states.get(str(effect.resource))
            if schema is not None:
                add(
                    str(task.symbol),
                    WriteContract(tuple((field.field_id, IN_PLACE) for field in schema.fields), str(effect.resource)),
                )
    # Other model consumers read full fields unless their functional residual analysis proved otherwise.
    from pllm.execution.model_sites import StateInput

    for rewrite in binding.sites.rewrites:
        for _, source in rewrite.read_inputs:
            if isinstance(source, StateInput):
                dense(str(source.resource), source.view.field)
        for _, source in rewrite.inputs:
            if isinstance(source, StateInput):
                if (
                    rewrite.name in analyzed_names
                    and isinstance(rewrite.memory, StepMemory)
                    and source in rewrite.memory.carries
                ):
                    continue
                dense(str(source.resource), source.view.field)
        for result in rewrite.results:
            if result.producer is None:
                continue
            for _, source in result.producer.inputs:
                if isinstance(source, StateInput):
                    dense(str(source.resource), source.view.field)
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
        for _, source in method.inputs:
            if isinstance(source, StateInput):
                dense(str(source.resource), source.view.field)
    for program in (binding.custom_forward_programs or {}).values():
        for _, source in program.parameters:
            dense(str(source.resource), source.view.field)
    return summaries, task_contracts


def verified_cuda_fields(
    analyses: tuple[StepMemoryAnalysis, ...], summaries: Mapping[tuple[str, int], FieldAccessSummary]
) -> frozenset[tuple[str, int]]:
    """A physical entry pool can serve one scheduled writer per forward."""
    schedules: Counter[tuple[str, int]] = Counter()
    for analysis in analyses:
        for rewrite in analysis.rewrites:
            assert isinstance(rewrite.memory, StepMemory)
            schedules.update((str(source.resource), source.view.field) for source in rewrite.memory.carries)
    covered: set[tuple[str, int]] = set()
    for analysis in analyses:
        writers = {name for name, _ in analysis.write_contracts}
        for field in analysis.gpu_sparse_fields:
            if schedules[field] == 1 and writers.issuperset(summaries[field].writers):
                covered.add(field)
    return frozenset(covered)


def install_task_copy_policies(binding: TensorDeclaration, task_contracts: _TaskContracts) -> None:
    """Install the contracts and copy policies resolved during logical analysis."""
    binding.task_write_policies.update(task_contracts)


def resolve_task_write_policy(
    binding: TensorDeclaration, task: TensorTask, declaration: SemanticTask, resource: StateResource
) -> tuple[WriteContract | None, CopyPolicy]:
    """Resolve authored promises and partial views once, without constructing an executor."""
    base: WriteContract | None = None
    if task.writer is not None:
        shapes = binding.logical_states[task.writer.resource].shapes
        base = WriteContract(
            tuple(
                (
                    field_id,
                    OVERWRITE
                    if all(
                        view.offset == 0 and prod(view.shape) == prod(shapes[field_id])
                        for view in task.writer.fields
                        if view.field == field_id
                    )
                    else IN_PLACE,
                )
                for field_id in dict.fromkeys(view.field for view in task.writer.fields)
            ),
            task.writer.resource,
        )
    fields: dict[str, str | int] = {
        name: int(view.field) for (owner, name), view in binding.field_views.items() if owner == resource
    }
    fields.update(
        {
            name: int(port.field)
            for name, port in task.ports.items()
            if port.field is not None
            and isinstance(port.source, StateSelectionInputSource)
            and port.source.resource == resource
        }
    )
    writes = any(effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH) for effect in declaration.effects)
    authored = authored_write_contract(task.function, fields, resource=resource) if fields and writes else None
    contract = base
    if authored is not None:
        contract = (
            authored
            if base is None
            else replace(
                authored,
                fields=tuple(
                    (field_id, IN_PLACE if base.mode(field_id).requires_pre_copy else mode)
                    for field_id, mode in authored.fields
                ),
            )
        )
    if base is not None:
        return contract, CopyOnly(tuple(LayoutFieldId(int(key)) for key, mode in base.fields if mode.requires_pre_copy))
    if contract is not None:
        return contract, CopyOnly(tuple(field.field_id for field in binding.logical_states[resource].fields))
    return None, CopyAll()


def step_memory_copy_policy(
    contract: WriteContract, decisions: Mapping[tuple[str, int], FieldStorageDecision]
) -> CopyPolicy:
    """Split-slot recurrences read their source before claiming complete destinations."""
    for key, mode in contract.fields:
        match mode:
            case IndexedSparseWrite(dim=dim):
                if not isinstance(key, int):
                    return CopyAll()
                decision = decisions[contract.resource, key]
                if decision.resolved_sparse_dim != dim:
                    return CopyAll()
            case _:
                if mode.requires_pre_copy:
                    return CopyAll()
    return DeferCopies() if contract.fields else CopyAll()
