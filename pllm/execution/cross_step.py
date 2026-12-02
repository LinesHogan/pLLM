"""Analyze pure transitions for gates, prefix liveness and indexed sparse writes.

Read contracts.cross_step for the resulting IR; gated_transition executes its
split-slot writes at runtime."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from operator import attrgetter
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import Argument, map_arg
from torch.utils._pytree import tree_leaves

from pllm.contracts.cross_step import GatedTransition, RecurrenceGraph, StateEdge
from pllm.contracts.tensor_layout import normalize_sparse_dim
from pllm.contracts.write_contract import (
    IN_PLACE,
    OVERWRITE,
    FieldKey,
    FieldWriteMode,
    IndexedSparseWrite,
    PrefixAppendWrite,
    WriteContract,
    get_op_contract,
)
from pllm.execution.gated_transition import execute_gated_transition as execute_gated_transition
from pllm.execution.scan_analysis import functional_graph
from pllm.execution.torch_private import needs_serial_scan


@dataclass(frozen=True, slots=True)
class TransitionAnalysis:
    """An optional pure graph plus conservative, usable results when tracing fails."""

    state_fields: tuple[str, ...]
    recurrence: RecurrenceGraph
    transitions: tuple[GatedTransition, ...] = ()
    source: GraphModule | None = None
    fallback_reason: str | None = None
    dense_fallbacks: tuple[tuple[str, str], ...] = ()

    @property
    def write_contract(self) -> WriteContract:
        return self.recurrence.write_contract


def _states(value: Argument, fields: tuple[str, ...]) -> dict[str, Argument]:
    if isinstance(value, dict):
        if set(value) != set(fields):
            raise ValueError("next-state keys must match state fields")
        return {key: value[key] for key in fields}
    if isinstance(value, tuple) and len(value) == len(fields):
        return dict(zip(fields, value, strict=True))
    raise ValueError("next states must be a tuple or dict matching state fields")


def _tensor_states(
    value: Mapping[str, torch.Tensor] | tuple[torch.Tensor, ...], fields: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    if isinstance(value, Mapping):
        if set(value) != set(fields):
            raise ValueError("next-state keys must match state fields")
        return {key: value[key] for key in fields}
    if isinstance(value, tuple) and len(value) == len(fields):  # pyright: ignore[reportUnnecessaryIsInstance]
        return dict(zip(fields, value, strict=True))
    raise ValueError("next states must be a tuple or dict matching state fields")


def _unpack_pair(value: tuple[Any, ...]) -> tuple[Argument, Argument]:
    if len(value) != 2:
        raise ValueError("transition must return (output, next_states)")
    return value[0], value[1]


def transition_outputs(source: GraphModule, fields: tuple[str, ...]) -> tuple[Argument, dict[str, Argument]]:
    """Separate readout expressions from the complete named carry result."""
    value = next(n for n in source.graph.nodes if n.op == "output").args[0]
    if not isinstance(value, tuple):
        raise ValueError("transition must return (output, next_states)")
    # PyTorch's recursive FX Argument stub widens tuple narrowing to tuple[Unknown, ...].
    output, states = _unpack_pair(value)  # pyright: ignore[reportUnknownArgumentType]
    return output, _states(states, fields)


def _cut(source: GraphModule, value: Argument, *, negate: bool = False) -> GraphModule:
    graph = Graph()
    mapping = {n: graph.placeholder(n.name) for n in source.graph.nodes if n.op == "placeholder"}

    def copy(node: Node) -> Node:
        if node not in mapping:
            mapping[node] = graph.node_copy(node, copy)
        return mapping[node]

    result = map_arg(value, copy)
    if negate:
        result = graph.call_function(torch.ops.aten.logical_not.default, (result,))
    graph.output(result)
    return GraphModule(source, graph)


def _dependencies(value: Argument) -> set[Node]:
    result: set[Node] = set()

    def visit(node: Node) -> Node:
        if node not in result:
            result.add(node)
            for parent in node.all_input_nodes:
                visit(parent)
        return node

    map_arg(value, visit)
    return result


def _recurrence(
    fields: tuple[str, ...], contract: WriteContract, transitions: tuple[GatedTransition, ...] = ()
) -> RecurrenceGraph:
    written = dict(contract.fields)
    gates = {key: transition.contract.gate for transition in transitions for key in transition.written_fields}
    return RecurrenceGraph(
        tuple(StateEdge(key, gate=gates.get(key, contract.gate), kill=written.get(key) == OVERWRITE) for key in fields),
        contract,
        transitions[0]
        if len(transitions) == 1
        and set(transitions[0].written_fields) == set(written)
        and all(mode == OVERWRITE for mode in written.values())
        else None,
    )


def _expert_transition(
    step: Callable[..., Any],
    fields: tuple[str, ...],
    contract: WriteContract,
    readout: Callable[..., Any] | None,
) -> tuple[GatedTransition, ...]:
    # A write promise does not provide a separable readout. Keep its copy contract
    # even when no independent readout is available to safely skip the black box.
    if readout is None or contract.gate is None or any(mode != OVERWRITE for _, mode in contract.fields):
        return ()
    signature = inspect.signature(step)
    name = contract.gate
    owner = step.__self__ if inspect.ismethod(step) else step
    raw_predicate = inspect.getattr_static(owner, name, None)
    predicate = (
        raw_predicate.__get__(owner) if inspect.isfunction(raw_predicate) and inspect.ismethod(step) else raw_predicate
    )
    if name in signature.parameters:

        def parameter_gate(*args: torch.Tensor) -> torch.Tensor:
            bound = signature.bind(*args)
            bound.apply_defaults()
            value = bound.arguments[name]
            assert isinstance(value, torch.Tensor)
            return value

        gate: Callable[..., torch.Tensor] = parameter_gate
    elif callable(predicate):

        def named_gate(*args: torch.Tensor) -> torch.Tensor:
            value = predicate(*args)
            assert isinstance(value, torch.Tensor)
            return value

        gate = named_gate
    else:
        return ()

    def heavy(*args: torch.Tensor) -> dict[FieldKey, torch.Tensor]:
        # Expert overwrite promises can include mutation. Isolate state arguments
        # so a readout alias still observes the incoming state after the update.
        private = tuple(value.clone() if i < len(fields) else value for i, value in enumerate(args))
        _, states = step(*private)
        values = _tensor_states(states, fields)
        return {key: values[str(key)] for key, _ in contract.fields}

    return (GatedTransition(gate, readout, heavy, tuple(k for k, _ in contract.fields), contract, fields),)


def _indexed_write(updated: Node, incoming: Node) -> IndexedSparseWrite | None:
    """Recognize complete-entry replacement directly on the incoming field."""
    if not updated.args or updated.args[0] is not incoming:
        return None
    original: torch.Tensor = incoming.meta["val"]
    if updated.target == torch.ops.aten.index_copy.default:
        dim, ids = updated.args[1:3]
        if type(dim) is not int:
            return None
        dim = dim % original.ndim
    elif updated.target == torch.ops.aten.index_put.default:
        indices = updated.args[1]
        if not isinstance(indices, (tuple, list)) or not indices:
            return None
        if any(index is not None for index in indices[:-1]):
            return None
        if (len(updated.args) > 3 and updated.args[3]) or updated.kwargs.get("accumulate", False):
            return None
        dim, ids = len(indices) - 1, indices[-1]
    else:
        return None
    if not isinstance(ids, Node):
        return None
    meta = ids.meta.get("val")
    if not isinstance(meta, torch.Tensor) or meta.ndim != 1 or meta.dtype not in (torch.int32, torch.int64):
        return None
    return IndexedSparseWrite(dim, int(meta.shape[0]))


def _has_meta_device(module: GraphModule) -> bool:
    """Reject extracted subgraphs that baked `device='meta'` into factory ops during meta tracing."""
    for value in (*module.parameters(), *module.buffers()):
        if value.is_meta or isinstance(value, FakeTensor):
            return True
    for node in module.graph.nodes:
        if node.op == "get_attr":
            value = attrgetter(str(node.target))(module)
            if isinstance(value, torch.Tensor) and (value.is_meta or isinstance(value, FakeTensor)):
                return True
        if any(
            isinstance(value, torch.device) and value.type == "meta"
            for value in (*tree_leaves(node.args), *tree_leaves(node.kwargs))
        ):
            return True
    return False


def analyze_pure_transition(
    step: Callable[..., Any],
    samples: tuple[torch.Tensor, ...],
    *,
    state_fields: tuple[str, ...],
    resource: str = "",
    readout: Callable[..., Any] | None = None,
    sparse_dims: Mapping[str, int] | None = None,
) -> TransitionAnalysis:
    """Infer writes and whole-field scalar where gates without executing real inputs.

    State tensors precede input tensors. Identity returns are omitted, including
    in a dict result. Views and aliases retain IN_PLACE. Unsupported effects,
    tracing failures and data-dependent Python control flow preserve the workload
    with IN_PLACE, or honor an explicit expert promise without tracing it.
    """
    if not state_fields or len(set(state_fields)) != len(state_fields) or len(state_fields) > len(samples):
        raise ValueError("state_fields must uniquely name the leading sample arguments")
    normalized_dims = {
        key: normalize_sparse_dim(dim, samples[state_fields.index(key)].ndim)
        for key, dim in (sparse_dims or {}).items()
    }
    fallback = WriteContract(tuple((key, IN_PLACE) for key in state_fields), resource)
    expert = get_op_contract(step)
    if expert is not None:
        contract = expert.bind({key: key for key in state_fields}, resource=resource)
        contract = replace(
            contract,
            fields=tuple(
                (
                    key,
                    replace(mode, dim=normalize_sparse_dim(mode.dim, samples[state_fields.index(str(key))].ndim)),
                )
                if isinstance(mode, IndexedSparseWrite)
                else (key, mode)
                for key, mode in contract.fields
            ),
        )
        try:
            expert_transitions = (
                ()
                if any(needs_serial_scan(t) for t in samples)
                else _expert_transition(step, state_fields, contract, readout)
            )
        except Exception:
            expert_transitions = ()
        return TransitionAnalysis(state_fields, _recurrence(state_fields, contract), expert_transitions)
    try:
        if any(needs_serial_scan(t) for t in samples):
            raise ValueError("autograd inputs require conservative execution")
        specs = tuple((t.shape, t.stride(), t.dtype, t.device) for t in samples)
        source = functional_graph(step, specs)
        if source is None:
            raise ValueError("transition contains effects or unsupported operations")
        output, states = transition_outputs(source, state_fields)
        placeholders = [n for n in source.graph.nodes if n.op == "placeholder"]
        writes: list[tuple[FieldKey, FieldWriteMode]] = []
        dense_fallbacks: list[tuple[str, str]] = []
        groups: dict[tuple[Node, bool], dict[str, Node]] = {}
        for key, incoming in zip(state_fields, placeholders, strict=False):
            updated = states[key]
            if updated is incoming:
                continue
            if not isinstance(updated, Node) or not isinstance(updated.meta.get("val"), torch.Tensor):
                raise ValueError("state outputs must be tensors")
            value: torch.Tensor = updated.meta["val"]
            original: torch.Tensor = incoming.meta["val"]
            if value.shape != original.shape or value.dtype != original.dtype:
                raise ValueError("state outputs must preserve shape and dtype")
            aliases = any(
                value.untyped_storage() == n.meta["val"].untyped_storage()
                for n in placeholders
                if isinstance(n.meta.get("val"), torch.Tensor)
            )
            indexed = _indexed_write(updated, incoming)
            mode = indexed or (IN_PLACE if aliases else OVERWRITE)
            if key in normalized_dims and (indexed is None or indexed.dim != normalized_dims[key]):
                dense_fallbacks.append((key, "operation does not replace complete entries along sparse_dim"))
                mode = IN_PLACE if aliases else OVERWRITE
            writes.append((key, mode))
            if updated.target == torch.ops.aten.where.self:
                condition, yes, no = updated.args
                negated = yes is incoming
                heavy = no if negated else yes
                if (yes is incoming or no is incoming) and isinstance(condition, Node) and isinstance(heavy, Node):
                    meta: torch.Tensor = condition.meta["val"]
                    heavy_meta = heavy.meta.get("val")
                    if (
                        meta.dtype == torch.bool
                        and meta.numel() == 1
                        and isinstance(heavy_meta, torch.Tensor)
                        and heavy_meta.shape == original.shape
                        and heavy_meta.dtype == original.dtype
                    ):
                        groups.setdefault((condition, negated), {})[key] = heavy
        transitions: list[GatedTransition] = []
        unconditional_output = _dependencies(output)
        for (condition, negated), values in groups.items():
            # Skip extraction only when unconditional work already computes the entire heavy slice.
            heavy_only = _dependencies(values) - (unconditional_output | _dependencies(condition))
            if not any(n.op == "call_function" for n in heavy_only):
                continue
            gate_graph = _cut(source, condition, negate=negated)
            readout_graph = _cut(source, output)
            heavy_graph = _cut(source, values)
            if any(_has_meta_device(sub) for sub in (gate_graph, readout_graph, heavy_graph)):
                continue
            gate_name = f"~{condition.name}" if negated else condition.name
            contract = WriteContract(tuple((key, OVERWRITE) for key in values), resource, gate_name)
            transitions.append(
                GatedTransition(
                    gate_graph,
                    readout_graph,
                    heavy_graph,
                    tuple(values),
                    contract,
                    state_fields,
                )
            )
        contract = WriteContract(tuple(writes), resource)
        extracted = tuple(transitions)
        analysis = TransitionAnalysis(
            state_fields,
            _recurrence(state_fields, contract, extracted),
            extracted,
            source,
            dense_fallbacks=tuple(dense_fallbacks),
        )
        return replace(analysis, recurrence=analyze_cross_step_liveness(analysis))
    except Exception as error:
        # Analysis is optional. Never let an opaque callable prevent eager execution.
        return TransitionAnalysis(
            state_fields, _recurrence(state_fields, fallback), fallback_reason=type(error).__name__
        )


_WHERE = (torch.ops.aten.where.self, torch.ops.aten.where.ScalarSelf, torch.ops.aten.where.ScalarOther)
_SHAPES = (torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten.unsqueeze.default)


def _literal(value: Argument, expected: int) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == expected


def _zero(value: Argument) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 0
    return isinstance(value, Node) and (
        value.target == torch.ops.aten.zeros_like.default
        or value.target == torch.ops.aten.full_like.default
        and _literal(value.args[1], 0)
        or value.target == torch.ops.aten.scalar_tensor.default
        and _literal(value.args[0], 0)
    )


def _increment(value: Argument, cursor: Node) -> bool:
    return (
        isinstance(value, Node)
        and value.target == torch.ops.aten.add.Tensor
        and value.args == (cursor, 1)
        and _literal(value.kwargs.get("alpha", 1), 1)
    )


def _reset(value: Argument, cursor: Node, capacity: int) -> bool:
    return (
        isinstance(value, Node)
        and value.target in (torch.ops.aten.eq.Scalar, torch.ops.aten.eq.Tensor)
        and len(value.args) == 2
        and _increment(value.args[0], cursor)
        and _literal(value.args[1], capacity)
    )


def _cycle(value: Argument, cursor: Node) -> int | None:
    meta: torch.Tensor = cursor.meta["val"]
    if meta.numel() != 1 or meta.dtype not in (torch.int32, torch.int64) or not isinstance(value, Node):
        return None
    if value.target == torch.ops.aten.remainder.Scalar and _increment(value.args[0], cursor):
        capacity = value.args[1]
        return capacity if type(capacity) is int and capacity > 0 else None
    if value.target in _WHERE:
        condition, yes, no = value.args
        if isinstance(condition, Node) and len(condition.args) == 2:
            capacity = condition.args[1]
            if type(capacity) is int and capacity > 0 and _reset(condition, cursor, capacity):
                if _zero(yes) and _increment(no, cursor):
                    return capacity
    return None


def _unshape(value: Argument, *, expand: bool = False) -> Argument:
    shapes = (*_SHAPES, torch.ops.aten.expand.default) if expand else _SHAPES
    while isinstance(value, Node) and value.target in shapes:
        value = value.args[0]
    return value


def _append(value: Argument, buffer: Node, cursor: Node) -> bool:
    if not isinstance(value, Node) or not value.args or value.args[0] is not buffer:
        return False
    if value.target == torch.ops.aten.index_put.default:
        indices = value.args[1]
        return (
            isinstance(indices, (list, tuple))
            and len(indices) == 1
            and _unshape(indices[0]) is cursor
            and (len(value.args) < 4 or value.args[3] is False)
            and not value.kwargs.get("accumulate", False)
        )
    if value.target == torch.ops.aten.scatter.src:
        index = value.args[2]
        meta: torch.Tensor = buffer.meta["val"]
        return (
            _literal(value.args[1], 0)
            and isinstance(index, Node)
            and _unshape(index, expand=True) is cursor
            and tuple(index.meta["val"].shape) == (1, *meta.shape[1:])
        )
    if value.target == torch.ops.aten.slice_scatter.default:
        return (
            len(value.args) >= 5
            and _literal(value.args[2], 0)
            and value.args[3] is cursor
            and _increment(value.args[4], cursor)
            and (len(value.args) < 6 or _literal(value.args[5], 1))
        )
    return False


def _prefix_mask(value: Argument, cursor: Node, capacity: int, buffer: Node, *, appended: bool) -> bool:
    if not isinstance(value, Node) or value.target != torch.ops.aten.lt.Tensor:
        return False
    positions, bound = value.args
    if not (bound is cursor or appended and _increment(bound, cursor)):
        return False
    if not isinstance(positions, Node):
        return False
    shape = tuple(positions.meta["val"].shape)
    meta: torch.Tensor = buffer.meta["val"]
    if shape != (capacity, *(1 for _ in meta.shape[1:])):
        return False
    positions = _unshape(positions)
    return (
        isinstance(positions, Node)
        and positions.target == torch.ops.aten.arange.default
        and positions.args == (capacity,)
        and positions.meta["val"].dtype in (torch.int32, torch.int64)
        and capacity <= min(torch.iinfo(positions.meta["val"].dtype).max, torch.iinfo(cursor.meta["val"].dtype).max)
    )


def _confined_reads(buffer: Node, allowed: Node, cursor: Node, capacity: int, *, appended: bool = False) -> bool:
    for user in buffer.users:
        if user is allowed or _zero(user):
            continue
        if (
            user.target in _WHERE
            and user.args[1] is buffer
            and _zero(user.args[2])
            and _prefix_mask(user.args[0], cursor, capacity, buffer, appended=appended)
        ):
            continue
        return False
    return True


_BUFFER_UPDATE_OPS = (
    torch.ops.aten.index_put.default,
    torch.ops.aten.scatter.src,
    torch.ops.aten.slice_scatter.default,
)


def _prove_prefix_append(
    source: GraphModule,
    buffer: Node,
    cursor: Node,
    updated: Argument,
    output: Argument,
    states: dict[str, Argument],
    key: str,
    length: str,
    capacity: int,
) -> FieldWriteMode | None:
    """Certify a cyclic append-and-reset buffer, or return IN_PLACE when an uncertified append is seen."""
    meta: torch.Tensor = buffer.meta["val"]
    if not meta.ndim or meta.shape[0] != capacity or not isinstance(updated, Node) or updated.target not in _WHERE:
        return None
    reset, cleared, appended = updated.args
    modifies_buffer = (
        isinstance(appended, Node) and appended.target in _BUFFER_UPDATE_OPS and appended.args[0] is buffer
    )
    if not _reset(reset, cursor, capacity) or not _zero(cleared) or not _append(appended, buffer, cursor):
        return IN_PLACE if modifies_buffer else None
    output_nodes = {n for n in source.graph.nodes if n.op == "output"}
    other_states = {other: value for other, value in states.items() if other != key}
    confined = (
        isinstance(appended, Node)
        and _confined_reads(buffer, appended, cursor, capacity)
        and _confined_reads(appended, updated, cursor, capacity, appended=True)
        and not (updated.users.keys() - output_nodes)
        and updated not in _dependencies((output, other_states))
    )
    return PrefixAppendWrite(length, capacity, zero_tail=True) if confined else IN_PLACE


def analyze_cross_step_liveness(analysis: TransitionAnalysis) -> RecurrenceGraph:
    """Prove cyclic row append liveness and close output-to-input carry edges.

    The cursor's initialization must satisfy 0 <= L < K. The induction proof
    recognizes +1 modulo K and its where-reset form. It accepts row index_put,
    scatter and traceable slice_scatter, a full zero reset, and prefix-masked reads.
    Unknown reads, accumulation, partial rows and nonmatching resets never gain
    PREFIX_APPEND. Direct Python slices with tensor bounds may fail fake tracing.
    """
    source = analysis.source
    if source is None:
        return analysis.recurrence
    try:
        output, states = transition_outputs(source, analysis.state_fields)
        inputs = dict(
            zip(analysis.state_fields, (n for n in source.graph.nodes if n.op == "placeholder"), strict=False)
        )
        modes = dict(analysis.write_contract.fields)
        for length, cursor in inputs.items():
            capacity = _cycle(states[length], cursor)
            if capacity is None:
                continue
            for key, buffer in inputs.items():
                proved = _prove_prefix_append(
                    source, buffer, cursor, states[key], output, states, key, length, capacity
                )
                if proved is not None:
                    modes[key] = proved
        contract = replace(analysis.write_contract, fields=tuple(modes.items()))
        recurrence = _recurrence(analysis.state_fields, contract, analysis.transitions)
        edges = tuple(
            replace(edge, region=f"[0:{mode.length_field}]")
            if isinstance(mode := modes.get(edge.field), PrefixAppendWrite)
            else edge
            for edge in recurrence.edges
        )
        layers = tuple(edge for edge in analysis.recurrence.edges if edge.delta_step == 0)
        return replace(recurrence, edges=(*edges, *layers))
    except Exception:
        # A liveness failure must not accidentally certify partial preservation.
        contract = WriteContract(
            tuple((key, IN_PLACE) for key in analysis.state_fields), analysis.write_contract.resource
        )
        return _recurrence(analysis.state_fields, contract)
