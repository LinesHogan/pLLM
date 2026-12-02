"""Check duplicate-safe undo against an independent functional dense reference.
Read test_sparse_state_edges.py for memory retention, validation, and hook tests.
"""

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch import Tensor

from pllm_trainkit import SparseChunkFunction, SparseChunkOutput, run_sparse_chunks
from test.trainkit.helpers import custom_add


def rule(dim: int, duplicate: bool = True) -> SparseChunkFunction:
    def chunk(table: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        ids = torch.tensor([2, 0, 2] if duplicate else [2, 0], device=table.device)
        old = table.index_select(dim, ids)
        values = custom_add(old * params[0], x).tanh()
        return SparseChunkOutput(table.sin().sum() + values.square().sum(), ids, values)

    return chunk


def dense(fn: SparseChunkFunction, table: Tensor, chunks: Tensor, *params: Tensor, dim: int) -> tuple[Tensor, Tensor]:
    outputs: list[Tensor] = []
    for x in chunks.unbind(0):
        step = fn(table, x, *params)
        outputs.append(step.output.clone())
        # Independent last-write-wins reference: one functional write at a time.
        for position in range(step.indices.numel()):
            table = table.index_copy(dim, step.indices[position : position + 1], step.values.narrow(dim, position, 1))
    return torch.stack(outputs), table


def inputs(dim: int, duplicate: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    gen = torch.Generator().manual_seed(4)
    shape = (4, 2) if dim == 0 else (2, 4, 2)
    writes: list[int] = list(shape)
    writes[dim] = 3 if duplicate else 2
    return (
        torch.randn(shape, dtype=torch.float64, generator=gen, requires_grad=True),
        torch.randn((3, *writes), dtype=torch.float64, generator=gen, requires_grad=True),
        torch.randn((), dtype=torch.float64, generator=gen, requires_grad=True),
    )


@pytest.mark.parametrize("dim", [0, 1, -2])
@pytest.mark.parametrize("duplicate", [False, True])
def test_gradcheck(dim: int, duplicate: bool) -> None:
    args = inputs(dim, duplicate)
    fn = rule(dim, duplicate)

    def run(v: Tensor, x: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        return run_sparse_chunks(fn, v, x, p, sparse_dim=dim)

    gradcheck = cast(Callable[..., bool], torch.autograd.gradcheck)
    assert gradcheck(run, args, fast_mode=True)


@pytest.mark.parametrize("loss_mode", ["joint", "output", "final"])
@pytest.mark.parametrize("dim", [0, 1, -2])
def test_dense_parity(loss_mode: str, dim: int) -> None:
    args = inputs(dim)
    before = args[0].detach().clone()
    actual = run_sparse_chunks(rule(dim), *args, sparse_dim=dim)
    expected = dense(rule(dim), *args, dim=dim)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(args[0], before)

    def loss(result: tuple[Tensor, Tensor]) -> Tensor:
        y, final = result
        match loss_mode:
            case "output":
                return y.square().sum()
            case "final":
                return final.square().sum()
            case _:
                return y.square().sum() + final.square().sum()

    gradients = torch.autograd.grad(loss(actual), args)
    reference = torch.autograd.grad(loss(expected), args)
    for a, b in zip(gradients, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-14, atol=1e-14)
    assert torch.equal(actual[1], expected[1])


def test_bit_exact_gradients_and_overwritten_duplicates() -> None:
    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        ids = torch.tensor([1, 0, 1])
        return SparseChunkOutput(v.sum(), ids, v.index_select(0, ids) + x + params[0])

    args = (torch.ones(4, requires_grad=True), torch.ones(3, 3, requires_grad=True), torch.ones((), requires_grad=True))
    actual = run_sparse_chunks(chunk, *args)
    expected = dense(chunk, *args, dim=0)
    ga = torch.autograd.grad(actual[0].sum() + actual[1].sum(), args)
    gb = torch.autograd.grad(expected[0].sum() + expected[1].sum(), args)
    for a, b in zip((*actual, *ga), (*expected, *gb), strict=True):
        assert torch.equal(a, b)
    assert torch.equal(ga[1][:, 0], torch.zeros(3))


def test_custom_library_op_and_module() -> None:
    from torch import nn

    from test.trainkit.test_custom_ops import addition

    class Chunk(nn.Module):
        def forward(self, v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
            values = cast(Tensor, addition(v[:2], x * params[0]))
            return SparseChunkOutput(values.square().sum(), torch.tensor([0, 1]), values)

    args = inputs(0, False)
    actual = run_sparse_chunks(Chunk(), *args)
    expected = dense(Chunk(), *args, dim=0)
    ga = torch.autograd.grad(actual[0].sum() + actual[1].sum(), args)
    gb = torch.autograd.grad(expected[0].sum() + expected[1].sum(), args)
    for a, b in zip((*actual, *ga), (*expected, *gb), strict=True):
        torch.testing.assert_close(a, b)


def test_sparse_recomputation_preserves_forward_autocast() -> None:
    def amp_chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        out = torch.relu((v[:1] @ params[0]).float() - 1.0005)
        return SparseChunkOutput(out.squeeze(), torch.tensor([0]), out)

    table = torch.ones((2, 1), dtype=torch.float32, requires_grad=True)
    chunks = torch.zeros((1, 1), dtype=torch.float32)
    param = torch.tensor([[1.001]], dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_sparse, final_sparse = run_sparse_chunks(amp_chunk, table, chunks, param, sparse_dim=0)
        y_ref, final_ref = dense(amp_chunk, table, chunks, param, dim=0)
    torch.testing.assert_close(y_sparse, y_ref)
    torch.testing.assert_close(final_sparse, final_ref)
    (grad_sparse,) = torch.autograd.grad(y_sparse.sum(), (param,))
    (grad_ref,) = torch.autograd.grad(y_ref.sum(), (param,))
    torch.testing.assert_close(grad_sparse, grad_ref)
    assert torch.equal(grad_sparse, torch.zeros_like(param))
