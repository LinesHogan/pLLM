"""Verify undo storage, alias lifetime, frozen inputs, and parameter hook delivery.
Read test_sparse_state.py for float64 gradcheck and independent dense parity.
"""

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from pllm_trainkit import SparseChunkOutput, SparseMemoryStats, run_sparse_chunks
from test.trainkit.helpers import backward


def test_exact_memory_and_saved_tensor_sizes() -> None:
    saved_shapes: list[tuple[int, ...]] = []
    stats: list[SparseMemoryStats] = []

    def pack(value: Tensor) -> Tensor:
        saved_shapes.append(tuple(value.shape))
        return value

    def unpack(value: Tensor) -> Tensor:
        return value

    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(v.sum(), torch.tensor([1, 7]), v[[1, 7]] + x)

    table = torch.zeros(128, 3, requires_grad=True)
    chunks = torch.ones(16, 2, 3, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y, final = run_sparse_chunks(chunk, table, chunks, inspect=stats.append)
    assert stats == [SparseMemoryStats(128, 32, 2048)]
    assert saved_shapes.count((128, 3)) == 1
    assert saved_shapes.count((2, 3)) == 16
    backward(y.sum() + final.sum())


def test_duplicate_memory_and_empty_writes() -> None:
    for ids, count in [(torch.tensor([1, 1, 1]), 1), (torch.empty(0, dtype=torch.int64), 0)]:
        stats: list[SparseMemoryStats] = []

        def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
            return SparseChunkOutput(v.sum() + x, ids, v.index_select(0, ids) + x)

        table = torch.ones(4, requires_grad=True)
        chunks = torch.ones(3, requires_grad=True)
        y, final = run_sparse_chunks(chunk, table, chunks, inspect=stats.append)
        assert stats[0].entries_saved == 3 * count
        backward(y.sum() + final.sum())
        assert table.grad is not None and chunks.grad is not None


def test_aliased_outputs_and_repeated_backward() -> None:
    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(v, torch.tensor([0, 1]), v[:2] + x)

    table = torch.arange(4.0, requires_grad=True)
    chunks = torch.ones(3, 2, requires_grad=True)
    y, final = run_sparse_chunks(chunk, table, chunks)
    assert torch.equal(y[:, 0], torch.tensor([0.0, 1.0, 2.0]))
    snapshot = final.clone()
    first = torch.autograd.grad(y.sum() + final.sum(), (table, chunks), retain_graph=True)
    second = torch.autograd.grad(y.sum() + final.sum(), (table, chunks))
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(final, snapshot)


def test_shared_params_frozen_inputs_and_hooks() -> None:
    parameter = nn.Parameter(torch.tensor(2.0))
    unused = nn.Parameter(torch.tensor(9.0))
    frozen = torch.tensor(3.0)
    calls: list[Tensor] = []

    def hook(gradient: Tensor) -> Tensor:
        calls.append(gradient.clone())
        return gradient

    register = cast(Callable[[Callable[[Tensor], Tensor]], RemovableHandle], getattr(parameter, "register_hook"))
    handle = register(hook)

    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        values = v[:1] + params[0] + 2 * params[1] + params[2] + x
        return SparseChunkOutput(torch.tensor(0.0), torch.tensor([0], dtype=torch.int32), values)

    _, final = run_sparse_chunks(
        chunk, torch.zeros(4), torch.ones(3, dtype=torch.int64), parameter, parameter, frozen, unused
    )
    backward(final.sum())
    handle.remove()
    assert parameter.grad is not None and parameter.grad.item() == 9
    assert len(calls) == 1 and calls[0].item() == 9
    assert unused.grad is not None and unused.grad.item() == 0


@pytest.mark.parametrize("ids", [torch.tensor([4]), torch.tensor([-1]), torch.tensor([1.0]), torch.tensor([[1]])])
def test_invalid_indices(ids: Tensor) -> None:
    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(x, ids, torch.ones(1))

    with pytest.raises(ValueError):
        run_sparse_chunks(chunk, torch.zeros(4), torch.ones(2))


def test_shape_dimension_and_empty_chunk_validation() -> None:
    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(x, torch.tensor([0]), torch.ones(2))

    for table, chunks, dim in [
        (torch.zeros(4), torch.ones(2), 1),
        (torch.zeros(4), torch.empty(0), 0),
        (torch.zeros(4), torch.ones(2), 0),
        (torch.zeros(4, dtype=torch.int64), torch.ones(2), 0),
    ]:
        with pytest.raises(ValueError):
            run_sparse_chunks(chunk, table, chunks, sparse_dim=dim)


def test_higher_order_gradients_fail_explicitly() -> None:
    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(v.square().sum(), torch.tensor([0]), x.reshape(1))

    table = torch.ones(4, requires_grad=True)
    y, _ = run_sparse_chunks(chunk, table, torch.ones(2))
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(y.sum(), table, create_graph=True)
