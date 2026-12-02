"""Own tensor-leaf PyTree validation and reconstruction for parallel scan.
Read scan.py next for the scan algorithm; registered PyTrees use PyTorch's registry.
"""

from collections.abc import Callable
from typing import TypeVar, cast

from torch import Tensor
from torch.utils import _pytree

T = TypeVar("T")
_flatten = cast(Callable[[object], tuple[list[object], _pytree.TreeSpec]], _pytree.tree_flatten)
_unflatten = cast(Callable[[list[Tensor], _pytree.TreeSpec], object], _pytree.tree_unflatten)


def flatten(tree: object) -> tuple[list[Tensor], _pytree.TreeSpec]:
    leaves, spec = _flatten(tree)
    tensors: list[Tensor] = []
    for leaf in leaves:
        if not isinstance(leaf, Tensor):
            raise TypeError("Scan PyTrees must contain only Tensor leaves")
        tensors.append(leaf)
    if not tensors:
        raise ValueError("Scan requires at least one Tensor leaf")
    return tensors, spec


def rebuild(leaves: list[Tensor], spec: _pytree.TreeSpec, reference: T) -> T:
    return cast(T, _unflatten(leaves, spec))
