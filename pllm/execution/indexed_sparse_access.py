"""Recognize whole-entry ATen accesses for storage planning and sparse lowering."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from operator import attrgetter
from typing import Literal

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import Argument, map_arg
from torch.utils._pytree import tree_leaves, tree_map_only


@dataclass(frozen=True)
class IndexedSparseOp:
    """An indexed read or replacement on the selected table axis."""

    kind: Literal["read", "write"]
    ids: Node
    advanced: bool
    dim: int


def indexed_sparse_access(node: Node, table: Node, ndim: int, dim: int | None = None) -> IndexedSparseOp | None:
    """Match a vector of entry IDs, rejecting any additional use of the incoming table."""
    args = node.args
    if node.op != "call_function" or len(args) < 2 or args[0] is not table or not ndim:
        return None
    if any(value is table for value in tree_leaves((args[1:], node.kwargs))):
        return None
    aten = torch.ops.aten
    if node.target in (aten.index_select.default, aten.index_copy.default):
        if len(args) < 3 or type(args[1]) is not int:
            return None
        axis = args[1] % ndim
        ids, advanced = args[2], False
    elif node.target in (aten.index.Tensor, aten.index_put.default):
        indices = args[1]
        if node.target == aten.index_put.default and ((len(args) > 3 and args[3]) or node.kwargs.get("accumulate")):
            return None
        if not isinstance(indices, (tuple, list)):
            return None
        axes = [i for i, index in enumerate(indices) if index is not None]
        if len(axes) != 1:
            return None
        axis = axes[0]
        ids, advanced = indices[axis], True
    else:
        return None
    if not isinstance(ids, Node) or (dim is not None and axis != dim % ndim):
        return None
    meta = ids.meta.get("val")
    if not isinstance(meta, torch.Tensor) or meta.ndim != 1 or meta.dtype not in (torch.int64, torch.int32):
        return None
    return IndexedSparseOp(
        "read" if node.target in (aten.index_select.default, aten.index.Tensor) else "write", ids, advanced, axis
    )


def proven_in_bounds(node: Node, source: GraphModule, count: int, *, advanced: bool) -> bool:
    low = -count if advanced else 0
    if node.op == "get_attr":
        value = attrgetter(str(node.target))(source)
        return (
            isinstance(value, torch.Tensor)
            and not isinstance(value, FakeTensor)
            and value.device.type == "cpu"
            and bool(((value >= low) & (value < count)).all())
        )
    aten = torch.ops.aten
    args = node.args
    if node.op != "call_function":
        return False
    if node.target in (aten.detach.default, aten.lift_fresh_copy.default, aten.clone.default):
        return isinstance(args[0], Node) and proven_in_bounds(args[0], source, count, advanced=advanced)
    if node.target == aten.remainder.Scalar and len(args) == 2:
        return type(args[1]) is int and 0 < args[1] <= count
    if node.target == aten.bitwise_and.Scalar and len(args) == 2:
        return type(args[1]) is int and 0 <= args[1] < count
    if node.target == aten.clamp.default and len(args) == 3:
        lower, upper = args[1:]
        return type(lower) is int and type(upper) is int and low <= lower <= upper < count
    if len(args) == 3 and node.target in (
        aten.where.self,
        aten.where.ScalarSelf,
        aten.where.ScalarOther,
        aten.where.Scalar,
    ):
        return all(
            proven_in_bounds(arg, source, count, advanced=advanced)
            if isinstance(arg, Node)
            else type(arg) is int and low <= arg < count
            for arg in args[1:]
        )
    return False


def rebind_graph_device(module: GraphModule, device: torch.device) -> GraphModule:
    bound = GraphModule(module, deepcopy(module.graph)).to(device)
    for node in bound.graph.nodes:
        node.args = tree_map_only(torch.device, lambda _: device, node.args)
        node.kwargs = tree_map_only(torch.device, lambda _: device, dict(node.kwargs))
    bound.recompile()
    return bound


def cut_graph(
    source: GraphModule, value: Argument, gathered: Sequence[Node] = (), *, negate: bool = False
) -> GraphModule:
    graph = Graph()
    mapping = {n: graph.placeholder(n.name) for n in source.graph.nodes if n.op == "placeholder"}

    mapping.update({n: graph.placeholder(n.name) for n in gathered})

    def copy(node: Node) -> Node:
        if node not in mapping:
            mapping[node] = graph.node_copy(node, copy)
        return mapping[node]

    result = map_arg(value, copy)
    if negate:
        result = graph.call_function(torch.ops.aten.logical_not.default, (result,))
    graph.output(result)
    return GraphModule(source, graph)
