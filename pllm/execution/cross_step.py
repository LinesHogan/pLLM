"""Infer field writes and extract a single conditional update from a pure transition."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from operator import attrgetter
from typing import Any

import torch
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensor,
    UnsupportedFakeTensorException,
)
from torch.fx import GraphModule, Node
from torch.fx.node import Argument, map_arg
from torch.utils._pytree import tree_leaves

from pllm.contracts.write_contract import (
    IN_PLACE,
    OVERWRITE,
    FieldKey,
    FieldWriteMode,
    IndexedSparseWrite,
    WriteContract,
)
from pllm.execution.gated_transition import GatedTransition
from pllm.execution.indexed_sparse_access import cut_graph, indexed_sparse_access
from pllm.execution.scan_analysis import functional_graph
from pllm.execution.torch_private import needs_serial_scan


@dataclass(frozen=True, slots=True)
class TransitionAnalysis:
    """An optional pure graph plus conservative, usable results when tracing fails."""

    source: GraphModule | None
    write_contract: WriteContract
    gated: GatedTransition | None
    state_fields: tuple[str, ...]


def _states(value: Argument, fields: tuple[str, ...]) -> dict[str, Argument]:
    if isinstance(value, dict):
        if set(value) != set(fields):
            raise ValueError("next-state keys must match state fields")
        return {key: value[key] for key in fields}
    if isinstance(value, tuple) and len(value) == len(fields):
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


def _extract_gate(
    source: GraphModule,
    output: Argument,
    fields: tuple[str, ...],
    contract: WriteContract,
    groups: dict[tuple[Node, bool], dict[str, Node]],
) -> GatedTransition | None:
    if len(groups) != 1 or any(mode != OVERWRITE for _, mode in contract.fields):
        return None
    (condition, negated), values = next(iter(groups.items()))
    if len(values) != len(contract.fields):
        return None
    heavy_only = _dependencies(values) - (_dependencies(output) | _dependencies(condition))
    if not any(n.op == "call_function" for n in heavy_only):
        return None
    gate = cut_graph(source, condition, negate=negated)
    readout = cut_graph(source, output)
    heavy = cut_graph(source, values)
    if any(_has_meta_device(graph) for graph in (gate, readout, heavy)):
        return None
    return GatedTransition(gate, readout, heavy, fields, tuple(values))


def analyze_pure_transition(
    step: Callable[..., Any],
    samples: tuple[torch.Tensor, ...],
    *,
    state_fields: tuple[str, ...],
    resource: str = "",
) -> TransitionAnalysis:
    """Infer writes and whole-field scalar where gates without executing real inputs.

    State tensors precede input tensors. Identity returns are omitted, including
    in a dict result. Views and aliases retain IN_PLACE. Unsupported effects,
    tracing failures and data-dependent Python control flow preserve the workload
    with IN_PLACE.
    """
    if not state_fields or len(set(state_fields)) != len(state_fields) or len(state_fields) > len(samples):
        raise ValueError("state_fields must uniquely name the leading sample arguments")
    fallback = WriteContract(tuple((key, IN_PLACE) for key in state_fields), resource)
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
            access = indexed_sparse_access(updated, incoming, original.ndim)
            mode = IN_PLACE if aliases else OVERWRITE
            if access is not None and access.kind == "write":
                mode = IndexedSparseWrite(access.dim, int(access.ids.meta["val"].shape[0]))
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
        contract = WriteContract(tuple(writes), resource)
        gated = _extract_gate(source, output, state_fields, contract, groups)
        return TransitionAnalysis(source, contract, gated, state_fields)
    except (
        RuntimeError,
        NotImplementedError,
        ValueError,
        DataDependentOutputException,
        DynamicOutputShapeException,
        UnsupportedFakeTensorException,
    ):
        return TransitionAnalysis(None, fallback, None, state_fields)
