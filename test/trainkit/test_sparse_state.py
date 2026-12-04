"""Duplicate-safe undo, independent dense parity, storage and hook lifetimes."""

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from pllm_trainkit import SparseChunkFunction, SparseChunkOutput, SparseMemoryStats, run_sparse_chunks
from test.trainkit.helpers import addition, custom_add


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


@pytest.mark.parametrize("dim", [0, -2])
@pytest.mark.parametrize("duplicate", [False, True])
def test_gradcheck(dim: int, duplicate: bool) -> None:
    args = inputs(dim, duplicate)
    fn = rule(dim, duplicate)

    def run(v: Tensor, x: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        return run_sparse_chunks(fn, v, x, p, sparse_dim=dim)

    gradcheck = cast(Callable[..., bool], torch.autograd.gradcheck)
    assert gradcheck(run, args, fast_mode=True)


@pytest.mark.parametrize("loss_mode", ["joint", "output", "final"])
@pytest.mark.parametrize("dim", [0, -2])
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
    torch.testing.assert_close(gradients, reference, rtol=1e-14, atol=1e-14)
    assert torch.equal(actual[1], expected[1])


def test_custom_library_op_and_module() -> None:
    class Chunk(nn.Module):
        def forward(self, v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
            values = cast(Tensor, addition(v[:2], x * params[0]))
            return SparseChunkOutput(values.square().sum(), torch.tensor([0, 1]), values)

    args = inputs(0, False)
    actual = run_sparse_chunks(Chunk(), *args)
    expected = dense(Chunk(), *args, dim=0)
    ga = torch.autograd.grad(actual[0].sum() + actual[1].sum(), args)
    gb = torch.autograd.grad(expected[0].sum() + expected[1].sum(), args)
    torch.testing.assert_close((*actual, *ga), (*expected, *gb))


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
    torch.autograd.backward(y.sum() + final.sum())


def test_duplicate_memory_and_empty_writes() -> None:
    for ids, count in [(torch.tensor([1, 1, 1]), 1), (torch.empty(0, dtype=torch.int64), 0)]:
        stats: list[SparseMemoryStats] = []

        def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
            return SparseChunkOutput(v.sum() + x, ids, v.index_select(0, ids) + x)

        table = torch.ones(4, requires_grad=True)
        chunks = torch.ones(3, requires_grad=True)
        y, final = run_sparse_chunks(chunk, table, chunks, inspect=stats.append)
        assert stats[0].entries_saved == 3 * count
        torch.autograd.backward(y.sum() + final.sum())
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
    torch.autograd.backward(final.sum())
    handle.remove()
    assert parameter.grad is not None and parameter.grad.item() == 9
    assert len(calls) == 1 and calls[0].item() == 9
    assert unused.grad is None
    optimizer = torch.optim.AdamW([parameter, unused], lr=0.1, weight_decay=0.1)
    optimizer.step()
    assert unused.item() == 9


@pytest.mark.parametrize(
    "ids,values,table,chunks,dim",
    [
        ([4], [1.0], torch.zeros(4), [1.0], 0),
        ([-1], [1.0], torch.zeros(4), [1.0], 0),
        ([1.0], [1.0], torch.zeros(4), [1.0], 0),
        ([[1]], [1.0], torch.zeros(4), [1.0], 0),
        ([0], [1.0], torch.zeros(4), [1.0], 1),
        ([0], [1.0], torch.zeros(4), [], 0),
        ([0], [1.0, 1.0], torch.zeros(4), [1.0], 0),
        ([0], [1.0], torch.zeros(4, dtype=torch.int64), [1.0], 0),
    ],
)
def test_invalid_sparse_chunks(ids, values, table, chunks, dim) -> None:
    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(x, torch.tensor(ids), torch.tensor(values))

    with pytest.raises(ValueError):
        run_sparse_chunks(chunk, table, torch.tensor(chunks), sparse_dim=dim)


def test_higher_order_gradients_fail_explicitly() -> None:
    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(v.square().sum(), torch.tensor([0]), x.reshape(1))

    table = torch.ones(4, requires_grad=True)
    y, _ = run_sparse_chunks(chunk, table, torch.ones(2))
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(y.sum(), table, create_graph=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_disconnected_chunks_and_excluded_writes(dtype: torch.dtype) -> None:
    chunks = torch.ones(3, dtype=dtype, requires_grad=dtype.is_floating_point)
    table = torch.ones(2, requires_grad=True)
    output_param = nn.Parameter(torch.tensor(1.0))
    write_param = nn.Parameter(torch.tensor(2.0))

    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        return SparseChunkOutput(0 * params[0], torch.tensor([0]), params[1].reshape(1))

    y, final = run_sparse_chunks(chunk, table, chunks, output_param, write_param)
    # Integer leaves discard any gradient at accumulation. Inspect the Function boundary as well.
    chunk_gradients: list[Tensor | None] = []

    def capture(inputs: tuple[Tensor | None, ...], outputs: tuple[Tensor | None, ...]) -> None:
        chunk_gradients.append(inputs[1])

    assert y.grad_fn is not None
    y.grad_fn.register_hook(capture)
    torch.autograd.backward(y.sum(), retain_graph=True)
    assert chunks.grad is None and table.grad is None and write_param.grad is None
    assert torch.equal(output_param.grad, torch.tensor(0.0))
    output_param.grad = None
    torch.autograd.backward(final.sum())
    assert chunks.grad is None and output_param.grad is None
    assert torch.equal(write_param.grad, torch.tensor(1.0))
    assert chunk_gradients == [None, None]


def test_partially_connected_chunks() -> None:
    chunks = torch.tensor([-1.0, 2.0, -3.0], requires_grad=True)

    def chunk(v: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
        output = x if x.item() > 0 else v.sum()
        return SparseChunkOutput(output, torch.tensor([0]), v[:1])

    y, _ = run_sparse_chunks(chunk, torch.ones(2), chunks)
    torch.autograd.backward(y.sum())
    assert torch.equal(chunks.grad, torch.tensor([0.0, 1.0, 0.0]))
