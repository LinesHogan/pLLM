"""Recognize whole-entry ATen accesses for storage planning and sparse lowering."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.fx import Node
from torch.utils._pytree import tree_leaves


@dataclass(frozen=True)
class IndexedSparseOp:
    """An indexed read or replacement on the selected table axis."""

    kind: Literal["read", "write"]
    ids: Node
    advanced: bool


def indexed_sparse_access(node: Node, table: Node, dim: int, ndim: int) -> IndexedSparseOp | None:
    """Match a vector of entry IDs, rejecting any additional use of the incoming table."""
    args = node.args
    if node.op != "call_function" or len(args) < 2 or args[0] is not table or not ndim:
        return None
    if any(value is table for value in tree_leaves((args[1:], node.kwargs))):
        return None
    axis = dim % ndim
    aten = torch.ops.aten
    if node.target in (aten.index_select.default, aten.index_copy.default):
        if len(args) < 3 or type(args[1]) is not int or args[1] % ndim != axis:
            return None
        ids, advanced = args[2], False
    elif node.target in (aten.index.Tensor, aten.index_put.default):
        indices = args[1]
        if not isinstance(indices, (tuple, list)) or [i for i, index in enumerate(indices) if index is not None] != [
            axis
        ]:
            return None
        ids, advanced = indices[axis], True
    else:
        return None
    if not isinstance(ids, Node):
        return None
    meta = ids.meta.get("val")
    if not isinstance(meta, torch.Tensor) or meta.ndim != 1 or meta.dtype not in (torch.int64, torch.int32):
        return None
    return IndexedSparseOp(
        "read" if node.target in (aten.index_select.default, aten.index.Tensor) else "write", ids, advanced
    )
