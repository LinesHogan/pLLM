"""Define sparse chunk results, undo records, and last-write canonicalization.
Read sparse_state.py next for the reversible loop and its first-order backward.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import Tensor


@dataclass(frozen=True)
class SparseChunkOutput:
    output: Tensor
    indices: Tensor
    values: Tensor


class SparseChunkFunction(Protocol):
    def __call__(self, table: Tensor, x_chunk: Tensor, /, *params: Tensor) -> SparseChunkOutput: ...


@dataclass(frozen=True)
class SparseMemoryStats:
    """Count table entries along sparse_dim, excluding inputs, outputs and indices.

    entries_total is N; entries_saved is sum(U_t); dense_equivalent_entries is C*N.
    The working table and backward scratch each occupy N additional entries.
    """

    entries_total: int
    entries_saved: int
    dense_equivalent_entries: int


@dataclass(frozen=True)
class SparseSpec:
    fn: SparseChunkFunction
    dim: int
    chunks: int


def canonicalize(step: SparseChunkOutput, table: Tensor, dim: int) -> tuple[Tensor, Tensor]:
    indices = step.indices
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be a one-dimensional int32 or int64 tensor")
    if indices.device != table.device:
        raise ValueError("indices must be on the table device")
    expected = list(table.shape)
    expected[dim] = indices.numel()
    if list(step.values.shape) != expected:
        raise ValueError("values shape must replace sparse_dim with the number of indices")
    if step.values.dtype != table.dtype or step.values.device != table.device:
        raise ValueError("values must match the table dtype and device")
    if bool(((indices < 0) | (indices >= table.shape[dim])).any()):
        raise ValueError("indices are outside the table")
    unique = cast(Callable[..., tuple[Tensor, Tensor]], getattr(torch, "unique"))
    ids, inverse = unique(indices.long(), sorted=True, return_inverse=True)
    positions = torch.arange(indices.numel(), device=indices.device)
    last = torch.full_like(ids, -1).scatter_reduce_(0, inverse, positions, reduce="amax")
    return ids, last


def local_gradients(
    outputs: tuple[Tensor, Tensor], inputs: tuple[Tensor, ...], weights: tuple[Tensor, Tensor]
) -> list[Tensor]:
    active = [(value, weight) for value, weight in zip(outputs, weights, strict=True) if value.requires_grad]
    targets = [value for value in inputs if value.requires_grad]
    if not active or not targets:
        return [torch.zeros_like(value) for value in inputs]
    values, projections = zip(*active, strict=True)
    gradients = iter(torch.autograd.grad(values, targets, grad_outputs=projections, allow_unused=True))
    result: list[Tensor] = []
    for value in inputs:
        gradient = next(gradients) if value.requires_grad else None
        result.append(torch.zeros_like(value) if gradient is None else gradient)
    return result
