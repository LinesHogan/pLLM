"""Own differentiable inclusive parallel scans over tensor PyTrees.
Read examples/05_differentiable_scan.py next for accumulation and custom combines.
"""

from collections.abc import Callable
from typing import TypeVar

import torch
from torch import Tensor

from pllm_trainkit._tree import flatten, rebuild

T = TypeVar("T")


def associative_scan(combine: Callable[[T, T], T], elems: T, *, dim: int = 1) -> T:
    """Inclusive Hillis-Steele scan, O(log T) stages and O(T log T) work.

    combine(left, right) must be associative, preserve the tree and leaf shapes,
    and operate independently across the scan dimension. Leaves can differ in rank.
    Floating-point reassociation may differ from a sequential evaluation.
    """
    leaves, spec = flatten(elems)
    axes: list[int] = []
    for leaf in leaves:
        if not -leaf.ndim <= dim < leaf.ndim:
            raise ValueError("Scan dimension is outside a leaf's rank")
        axes.append(dim % leaf.ndim)
    length = leaves[0].shape[axes[0]]
    if any(leaf.shape[axis] != length for leaf, axis in zip(leaves, axes, strict=True)):
        raise ValueError("All scan leaves must have the same scan length")
    stride = 1
    while stride < length:
        left = [v.narrow(d, 0, length - stride) for v, d in zip(leaves, axes, strict=True)]
        right = [v.narrow(d, stride, length - stride) for v, d in zip(leaves, axes, strict=True)]
        merged, merged_spec = flatten(combine(rebuild(left, spec, elems), rebuild(right, spec, elems)))
        if merged_spec != spec:
            raise ValueError("combine must preserve the input PyTree structure")
        if any(a.shape != b.shape for a, b in zip(merged, right, strict=True)):
            raise ValueError("combine must preserve leaf shapes")
        leaves = [torch.cat((v.narrow(d, 0, stride), m), dim=d) for v, m, d in zip(leaves, merged, axes, strict=True)]
        stride *= 2
    return rebuild(leaves, spec, elems)


def _affine_combine(left: tuple[Tensor, Tensor], right: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    a, b = left
    c, d = right
    return c * a, c * b + d


def affine_scan(
    gates: Tensor,
    updates: Tensor,
    *,
    carry: Tensor | None = None,
    dim: int = 1,
    acc_dtype: torch.dtype | None = None,
) -> Tensor:
    """Return every h_t for h_t = gates_t * h_(t-1) + updates_t.

    gates and updates have identical shapes. carry has that shape with dim removed.
    Results stay in acc_dtype when specified; casts preserve gradients to inputs.
    """
    if gates.shape != updates.shape:
        raise ValueError("gates and updates must have identical shapes")
    if not -gates.ndim <= dim < gates.ndim:
        raise ValueError("Invalid affine scan dimension")
    axis = dim % gates.ndim
    a = gates.to(dtype=acc_dtype) if acc_dtype is not None else gates
    b = updates.to(dtype=acc_dtype) if acc_dtype is not None else updates
    prefix_a, prefix_b = associative_scan(_affine_combine, (a, b), dim=axis)
    if carry is None:
        return prefix_b
    expected = gates.shape[:axis] + gates.shape[axis + 1 :]
    if carry.shape != expected:
        raise ValueError(f"carry shape must be {tuple(expected)}, got {tuple(carry.shape)}")
    initial = carry.to(dtype=acc_dtype) if acc_dtype is not None else carry
    return prefix_a * initial.unsqueeze(axis) + prefix_b
