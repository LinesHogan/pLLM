"""Recognize whole-entry ATen accesses for storage planning and sparse lowering."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import Argument, map_arg
from torch.utils._pytree import tree_leaves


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
