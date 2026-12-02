"""Bind immediate residual field writes and same-forward layer dependencies."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import DataDependentOutputException, DynamicOutputShapeException, FakeTensorMode
from torch.utils._pytree import tree_flatten, tree_unflatten

from pllm.contracts.cross_step import GatedTransition, RecurrenceGraph, StateEdge
from pllm.contracts.tensor_layout import LayoutFieldId
from pllm.contracts.write_contract import (
    IN_PLACE,
    OVERWRITE,
    CopyOnly,
    DeferCopies,
    FieldWriteMode,
    IndexedSparseWrite,
    InPlaceWrite,
    WriteContract,
)
from pllm.execution.cross_step import TransitionAnalysis, analyze_pure_transition
from pllm.execution.model_sites import ResidualRewrite, ResultInput, SiteInput, StateInput, TensorTree
from pllm.execution.module_graph import ModuleCall
from pllm.execution.op_contract import authored_write_contract
from pllm.execution.ptts.request_state import RequestStateSelection
from pllm.execution.residual_state import StepMemory
from pllm.execution.sparse_step import lower_sparse_step
from pllm.execution.task_memory import meta_site_state
from pllm.execution.tensor_frame import TensorFrame

if TYPE_CHECKING:
    from pllm.execution.tensor_declaration import TensorDeclaration
    from pllm.execution.workload_lowering import Operation, WorkloadContext


def merge_write_modes(previous: FieldWriteMode, inferred: FieldWriteMode) -> FieldWriteMode:
    """Combine token and chunk obligations without losing a shared sparse axis."""
    if previous == inferred:
        return inferred
    match previous, inferred:
        case (InPlaceWrite(), _) | (_, InPlaceWrite()):
            return IN_PLACE
        case IndexedSparseWrite(dim=left, max_writes=a), IndexedSparseWrite(dim=right, max_writes=b) if left == right:
            return IndexedSparseWrite(left, None if a is None or b is None else max(a, b))
        case _:
            return OVERWRITE


@dataclass(frozen=True)
class StepMemoryAnalysis:
    name: str
    rewrites: tuple[ResidualRewrite, ...]
    dense_reads: frozenset[tuple[str, int]]
    write_contracts: tuple[tuple[str, WriteContract], ...]
    gpu_sparse_fields: frozenset[tuple[str, int]]
    sparse_transition: TransitionAnalysis | None


@dataclass(frozen=True)
class _StepSamples:
    state: dict[str, torch.Tensor]
    x: torch.Tensor
    extras: dict[SiteInput, TensorTree]
    returned: set[str]
    mutated: set[str]


def _probe_step(binding: TensorDeclaration, rewrite: ResidualRewrite, memory: StepMemory, chunk: bool) -> _StepSamples:
    device = torch.device(binding.probe.device_kind.value if binding.probe is not None else "cpu")
    if device == torch.device("cuda"):
        # Shape-only probes must not ask CUDA for the current device.
        device = torch.device("cuda:0")
    with FakeTensorMode(allow_non_fake_inputs=True):

        def field(source: StateInput) -> torch.Tensor:
            spec = binding.logical_states[source.resource].fields[source.view.field]
            return torch.empty(source.view.shape, dtype=spec.dtype.torch, device=device)

        state = {name: field(source) for name, source in memory.fields}
        versions = {key: value._version for key, value in state.items()}
        width = memory.chunk if chunk or memory.buffered else 1
        extras: dict[SiteInput, TensorTree] = {}
        for _, source in rewrite.inputs:
            if isinstance(source, StateInput) and source not in memory.carries:
                extras[source] = field(source)
            elif isinstance(source, ResultInput):
                extras[source] = source.allocate(width, device)
        x = torch.empty((width, binding.dimensions.hidden_size), device=device, dtype=binding.dimensions.dtype.torch)
        returned: set[str] = set()
        try:
            output, _ = memory.invoke(
                rewrite, rewrite.places[0], state, x, x.clone(), extras, chunk=chunk, writes=returned
            )
            if output.shape != x.shape:
                raise ValueError("stateful residual must return one output row per input token")
        except (DataDependentOutputException, DynamicOutputShapeException):
            # A shape-only call cannot observe a Python data-dependent branch.
            pass
    mutated = {name for name, value in state.items() if value._version != versions[name]}
    return _StepSamples(state, x, extras, returned, mutated)


def _analyze_call(
    binding: TensorDeclaration, rewrite: ResidualRewrite, memory: StepMemory, chunk: bool
) -> tuple[dict[str, FieldWriteMode], set[tuple[str, int]], GatedTransition | None, TransitionAnalysis]:
    from pllm.execution.storage_policy import has_dense_read

    samples = _probe_step(binding, rewrite, memory, chunk)
    state, x, extras = samples.state, samples.x, samples.extras
    names = tuple(state)
    extra_sources = (*memory.invariants(rewrite), *rewrite.results)
    extra_values = tuple(extras[source] for source in extra_sources)
    extra_samples, structure = tree_flatten(extra_values)

    def transition(*args: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return memory.invoke(
            rewrite,
            rewrite.places[0],
            dict(zip(names, args[: len(names)], strict=True)),
            args[len(names)],
            args[len(names) + 1],
            dict(zip(extra_sources, tree_unflatten(list(args[len(names) + 2 :]), structure), strict=True)),
            chunk=chunk,
        )

    analysis = analyze_pure_transition(
        transition,
        (*state.values(), x, x.clone(), *extra_samples),
        state_fields=names,
    )
    gate = analysis.recurrence.gated if all(isinstance(value, torch.Tensor) for value in extra_values) else None
    aliases = {
        argument: name for argument, source in rewrite.inputs for name, carry in memory.fields if source == carry
    }
    function = memory.rule if chunk else rewrite.write
    expert = authored_write_contract(function, {**{name: name for name in state}, **aliases})
    local_modes: dict[str, FieldWriteMode] = {}
    dense_reads: set[tuple[str, int]] = set()
    graph = analysis.source
    graph_modes = dict(analysis.write_contract.fields)
    inferred_modes = graph_modes if expert is None else dict(expert.fields)
    placeholders = tuple(n for n in graph.graph.nodes if n.op == "placeholder") if graph is not None else ()
    for index, (name, source) in enumerate(memory.fields):
        inferred = inferred_modes.get(name)
        if name in samples.mutated or (graph is None and expert is None):
            inferred = IN_PLACE
        elif expert is not None and name in samples.returned and inferred is None:
            inferred = IN_PLACE
        dim = inferred.dim % state[name].ndim if isinstance(inferred, IndexedSparseWrite) else 0
        if graph is None or has_dense_read(graph, placeholders[index], dim, identity_return=name not in graph_modes):
            dense_reads.add((str(source.resource), source.view.field))
        if inferred is not None:
            if isinstance(inferred, IndexedSparseWrite):
                inferred = replace(inferred, dim=dim)
            local_modes[name] = inferred
    return local_modes, dense_reads, gate, analysis


@torch.inference_mode(False)
def analyze_step_memory(operation: Operation, rewrites: list[ResidualRewrite]) -> StepMemoryAnalysis:
    """Analyze logical carry tensors without installing physical execution policy."""
    binding = operation.context.binding
    memory = rewrites[0].memory
    assert isinstance(memory, StepMemory)
    dense_reads: set[tuple[str, int]] = set()
    write_contracts: list[tuple[str, WriteContract]] = []
    modes: dict[str, FieldWriteMode] = {}
    edges: list[StateEdge] = []
    gated: list[GatedTransition | None] = []
    sparse_fields: set[tuple[str, int]] = set()
    sparse_transition: TransitionAnalysis | None = None
    for rewrite in rewrites:
        token_gate: GatedTransition | None = None
        for chunk in (False, True) if memory.rule is not None else (False,):
            local_modes, reads, gate, transition = _analyze_call(binding, rewrite, memory, chunk)
            if len(rewrites) == 1 and memory.rule is None and not memory.buffered:
                for name, source in memory.fields:
                    key = str(source.resource), source.view.field
                    shape = binding.logical_states[source.resource].fields[source.view.field].shape
                    if key in reads or source.view.offset or source.view.shape != shape:
                        continue
                    inferred = dict(transition.write_contract.fields).get(name)
                    if isinstance(inferred, IndexedSparseWrite) and inferred == local_modes.get(name):
                        if lower_sparse_step(transition, (name,)) is not None:
                            sparse_fields.add(key)
                            sparse_transition = transition
            if not chunk and not memory.buffered:
                token_gate = gate
            dense_reads.update(reads)
            for name, inferred in local_modes.items():
                previous = modes.get(name)
                modes[name] = inferred if previous is None else merge_write_modes(previous, inferred)
            writer_name = f"{operation.name}@{rewrite.places[0]}:{'chunk' if chunk else 'token'}"
            write_contracts.append((writer_name, WriteContract(tuple(local_modes.items()), str(memory.carry.resource))))
        gated.append(token_gate)
        edges.extend(
            StateEdge.cross_layer(str(source.task), source.producer.source_layer, source.producer.target_layer)
            for source in rewrite.results
            if source.producer is not None
        )
    if memory.buffered:
        modes.update({name: OVERWRITE for name in ("_pending_rows_x", "_pending_rows_y", "_pending_length")})
    contract = WriteContract(tuple(modes.items()), resource=str(memory.carry.resource))
    recurrence = RecurrenceGraph(
        (*tuple(StateEdge(name, kill=modes.get(name) == OVERWRITE) for name, _ in memory.fields), *edges), contract
    )
    memory = replace(memory, recurrence=recurrence)
    analyzed = tuple(
        replace(
            rewrite,
            memory=replace(
                memory,
                recurrence=replace(
                    recurrence,
                    gated=gate
                    if gate is not None
                    and set(gate.written_fields) == set(modes)
                    and all(mode == OVERWRITE for mode in modes.values())
                    else None,
                ),
            ),
        )
        for rewrite, gate in zip(rewrites, gated, strict=True)
    )
    return StepMemoryAnalysis(
        operation.name,
        analyzed,
        frozenset(dense_reads),
        tuple(write_contracts),
        frozenset(sparse_fields),
        sparse_transition,
    )


def analyze_step_memories(context: WorkloadContext, binding: TensorDeclaration) -> tuple[StepMemoryAnalysis, ...]:
    groups: dict[str, list[ResidualRewrite]] = {}
    for rewrite in binding.sites.rewrites:
        if isinstance(rewrite.memory, StepMemory):
            groups.setdefault(rewrite.name, []).append(rewrite)
    operations = {operation.name: operation for operation in context.operations}
    return tuple(analyze_step_memory(operations[name], rewrites) for name, rewrites in groups.items())


def finalize_step_memories(
    context: WorkloadContext, binding: TensorDeclaration, analyses: tuple[StepMemoryAnalysis, ...]
) -> None:
    """Attach the analyzed recurrence and resolved sparse storage once, after synthesis."""
    replacements: dict[str, tuple[ResidualRewrite, ...]] = {}
    for analysis in analyses:
        finalized: list[ResidualRewrite] = []
        for rewrite in analysis.rewrites:
            memory = rewrite.memory
            assert isinstance(memory, StepMemory) and memory.recurrence is not None
            memory = replace(
                memory,
                sparse_dims=tuple(
                    (name, dim)
                    for name, source in memory.fields
                    if (dim := binding.layout_decisions[str(source.resource), source.view.field].resolved_sparse_dim)
                    is not None
                ),
            )
            if analysis.sparse_transition is not None:
                names = tuple(
                    name
                    for name, source in memory.fields
                    if name in dict(memory.sparse_dims)
                    and (str(source.resource), source.view.field) in analysis.gpu_sparse_fields
                )
                memory = replace(memory, sparse_program=lower_sparse_step(analysis.sparse_transition, names))
            finalized.append(replace(rewrite, memory=memory))
        replacements[analysis.name] = tuple(finalized)
        _bind_analyzed_memory(binding, analysis, finalized[0])
    operations = {operation.name: operation for operation in context.operations}
    from pllm.execution.model_sites import SiteMemory

    rewrites: list[ResidualRewrite] = []
    emitted: set[str] = set()
    for rewrite in binding.sites.rewrites:
        if rewrite.name in replacements:
            if rewrite.name not in emitted:
                rewrites.extend(replacements[rewrite.name])
                emitted.add(rewrite.name)
        elif isinstance(rewrite.memory, SiteMemory):
            rewrites.append(bind_legacy_memory(operations[rewrite.name], rewrite))
        else:
            rewrites.append(rewrite)
    binding.sites.rewrites = rewrites


def _bind_analyzed_memory(binding: TensorDeclaration, analysis: StepMemoryAnalysis, rewrite: ResidualRewrite) -> None:
    from pllm.execution.storage_policy import step_memory_copy_policy

    memory = rewrite.memory
    assert isinstance(memory, StepMemory) and memory.recurrence is not None
    contract = memory.recurrence.write_contract
    symbol = next(symbol for symbol in binding.operations if symbol == f"{analysis.name}.memory")
    physical = contract.remap(lambda name: next(source.view.field for key, source in memory.fields if key == name))
    written = tuple(LayoutFieldId(int(key)) for key, _ in physical.fields)

    # Hooks borrow initialized carry fields. Only written fields get private pages;
    # omitted fields keep their source slots, including across publications.
    def select_fields(
        data: TensorFrame, selection: RequestStateSelection, selected: tuple[int, ...]
    ) -> tuple[tuple[LayoutFieldId, ...], ...]:
        return tuple(written for _ in selected)

    # The CUDA program gathers every carry from its source and stores complete dense outputs
    # and sparse map deltas. A dense sibling therefore needs no eager page copy either.
    native_sparse = (
        memory.sparse_program is not None and binding.probe is not None and binding.probe.device_kind.value == "cuda"
    )
    binding.operations[symbol] = replace(
        binding.operations[symbol],
        write_contract=physical,
        copy_policy=DeferCopies() if native_sparse else step_memory_copy_policy(physical, binding.layout_decisions),
        in_place_fields=(),
        select_fields=select_fields,
    )


@torch.inference_mode(False)
def bind_legacy_memory(operation: Operation, rewrite: ResidualRewrite) -> ResidualRewrite:
    """Retain the optimized one-field scan, including read-only dictionary returns."""
    from pllm.execution.model_sites import DepthInput, SiteMemory
    from pllm.execution.residual_state import merge_state

    memory = rewrite.memory
    assert isinstance(memory, SiteMemory)
    binding = operation.context.binding
    kwargs: dict[str, torch.Tensor | int | ModuleCall] = {}
    carry = meta_site_state(binding, memory.carry, None)
    assert isinstance(carry, torch.Tensor)
    for name, source in rewrite.inputs:
        if isinstance(source, DepthInput):
            kwargs[name] = rewrite.depth(rewrite.places[0])
        elif isinstance(source, StateInput):
            kwargs[name] = carry if source == memory.carry else meta_site_state(binding, source, None)
    x = torch.empty((memory.chunk, binding.dimensions.hidden_size), device="meta", dtype=binding.dimensions.dtype.torch)
    version = carry._version
    try:
        _, update = rewrite.write(x, x.clone(), **kwargs)
    except (RuntimeError, NotImplementedError):
        # Preserve the existing opaque tensor-return path when meta execution is unavailable.
        return rewrite
    if isinstance(update, dict):
        merge_state({memory.field_name: carry}, update)
    mutated = carry._version != version
    writes_carry = not isinstance(update, dict) or memory.field_name in update or mutated
    named = (
        *(((memory.field_name, IN_PLACE if mutated else OVERWRITE),) if writes_carry else ()),
        ("_pending_rows_x", OVERWRITE),
        ("_pending_rows_y", OVERWRITE),
        ("_pending_length", OVERWRITE),
    )
    contract = WriteContract(named, resource=str(memory.carry.resource))
    fields = {
        memory.field_name: memory.carry.view.field,
        **dict(
            zip(
                ("_pending_rows_x", "_pending_rows_y", "_pending_length"),
                (view.field for view in memory.pending),
                strict=True,
            )
        ),
    }
    physical = contract.remap(lambda key: fields[str(key)])
    written = tuple(LayoutFieldId(int(key)) for key, _ in physical.fields)
    symbol = next(symbol for symbol in binding.operations if symbol == f"{operation.name}.memory")

    def select_fields(
        data: TensorFrame, selection: RequestStateSelection, selected: tuple[int, ...]
    ) -> tuple[tuple[LayoutFieldId, ...], ...]:
        return tuple(written for _ in selected)

    binding.operations[symbol] = replace(
        binding.operations[symbol],
        write_contract=physical,
        copy_policy=CopyOnly(written),
        select_fields=select_fields,
    )
    return replace(rewrite, memory=replace(memory, carry_written=writes_carry))
