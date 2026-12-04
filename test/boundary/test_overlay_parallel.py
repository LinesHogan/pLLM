"""CPU graph proofs for projection updates with a row-parallel weight and multi-output tuple ops."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from pllm.contracts.parameter_overlay import Projection, ProjectionDelta, ProjectionShape
from pllm.execution.binding_base import Field
from pllm.execution.declaration import Dimensions
from pllm.execution.overlay_parallel import _check_graphs, admit_update


def _check(update, *, replicated_target=False):
    graphs = []
    for width in (8, 4):
        tensors = (
            torch.empty(3, width),
            torch.empty(5, width),
            torch.empty(3, 5) if replicated_target else torch.empty(5, width),
        )
        graph = make_fx(update, tracing_mode="fake")(*tensors).graph
        graph.eliminate_dead_code()
        graphs.append(tuple(graph.nodes))
    _check_graphs(*graphs, 2, allow_partial_outputs=(False, True))


def _select_weight(x, w, base):
    n = -w
    return (n if x.shape[-1] == 4 else w), x @ n.T


def _slice_shard(x, w, base):
    def cut(t):
        return torch.ops.aten.slice.Tensor(t, -1, -8, -3, 3)

    return w, cut(x) @ cut(w).T


def _narrow(x, w, base):
    y = x @ w.T
    return w, torch.mul(x.sum(), torch.ones_like(y, dtype=torch.float16), out=torch.zeros_like(y))


def _overwrite(x, w, base):
    y = x @ w.T
    ones = torch.ones_like(y)
    return w, torch.mul(ones, ones, out=y)


@pytest.mark.parametrize(
    ("update", "operation"),
    [
        (lambda x, w, base: (w + x.max(dim=-1).values.sum(), x @ w.T), "aten.max"),
        (lambda x, w, base: (w, (x @ w.T).int().float()), "aten._to_copy"),
        (lambda x, w, base: (w, (x @ w.T).bool().float()), "aten._to_copy"),
        (lambda x, w, base: (w + x.sort(dim=-1, stable=True).values[0:1], x @ w.T), "aten.sort"),
        (lambda x, w, base: (w, x.sum(-1, keepdim=True, dtype=torch.bool) * torch.ones_like(x @ w.T)), "aten.sum"),
        (lambda x, w, base: (w, (x @ w.T).half().float()), "aten._to_copy"),
        (lambda x, w, base: (w, (x @ w.T).bfloat16().float()), "aten._to_copy"),
        (lambda x, w, base: (w, (x.half() @ w.half().T).bfloat16().float()), "aten._to_copy"),
        (lambda x, w, base: (w, (x.sum() * torch.ones_like(x @ w.T, dtype=torch.float16)).float()), "aten.mul"),
        (lambda x, w, base: (w, (x.sum() / torch.ones_like(x @ w.T, dtype=torch.float16)).float()), "aten.div"),
        (_narrow, r"aten\.mul\.out"),
        (_overwrite, r"aten\.mul\.out"),
        (_slice_shard, "aten.slice"),
        (_select_weight, "output"),
        (lambda x, w, base: ((w if x.shape[-1] == 8 else base), x.float() @ w.T), "output"),
        (
            lambda x, w, base: (w + torch.full(x.shape, x.shape[-1], device=x.device).unbind(0)[-1], x @ w.T),
            "aten.full",
        ),
    ],
)
def test_rejects_nonlocal_row_update(update, operation):
    with pytest.raises(ValueError, match=operation):
        _check(update)


@pytest.mark.parametrize(
    "local_row",
    [
        lambda x: torch.ops.aten.slice.Tensor(x, -2, 0, 1),
        lambda x: x.max(dim=0).values,
        lambda x: torch.native_layer_norm(x.T, (3,), None, None, 1e-5)[0].T[0:1],
        lambda x: torch.var_mean(x, dim=0)[1],
        lambda x: x.topk(2, dim=0).values[0:1],
        lambda x: x.sort(dim=0).values[0:1],
        lambda x: x.sort(dim=0, stable=True).values[0:1],
        lambda x: x.unbind(0)[-1],
        lambda x: x.split(1, dim=0)[-1],
        lambda x: x.chunk(3, dim=0)[-1],
        lambda x: torch.full(x.shape, 7, device=x.device).unbind(0)[-1],
    ],
)
def test_admits_local_tuple_results_and_floating_partial_casts(local_row):
    _check(lambda x, w, base: (w + local_row(x), (x.bfloat16() @ w.bfloat16().T).float()))


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.int64, torch.float32])
def test_partial_sum_requires_floating_result_before_promotion(dtype):
    def update(x, w, base):
        total = x.sum(-1, keepdim=True, dtype=dtype)
        return w, total * torch.ones_like(x @ w.T)

    if dtype.is_floating_point:
        _check(update)
    else:
        with pytest.raises(ValueError, match="aten.sum"):
            _check(update)


@pytest.mark.parametrize(
    ("source", "result"),
    [
        (torch.int32, torch.float16),
        (torch.float32, torch.float16),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ],
)
def test_rejects_narrowing_partial_sum(source, result):
    def update(x, w, base):
        total = x.to(source).sum(-1, keepdim=True, dtype=result).float()
        return w, total * torch.ones_like(x @ w.T)

    with pytest.raises(ValueError, match="aten.sum"):
        _check(update)


@pytest.mark.parametrize(
    "readout,reason",
    [
        (lambda partial, target: partial.square(), "aten.pow"),
        (lambda partial, target: partial * partial, "aten.mul"),
        (lambda partial, target: target.float(), "replicated readout"),
        (lambda partial, target: torch.div(partial, 3.0, rounding_mode="floor"), "aten.div"),
        (lambda partial, target: torch.zeros_like(target).fill_(1.0), "replicated readout"),
    ],
)
def test_row_parallel_chunk_readout_must_sum_across_ranks(readout, reason):
    with pytest.raises(ValueError, match=reason):
        _check(lambda x, w, target: (w, readout(x @ w.T, target)), replicated_target=True)


def admit_chunk(update, arguments):
    target = Projection("down_proj", 0)
    dimensions = Dimensions(8, 32, (ProjectionShape(target, 4, 8, input_partitions=2),), tensor_parallel_size=2)

    admit_update(
        update,
        {"value": Field(lambda inputs, outputs: (outputs, inputs))},
        ProjectionDelta("weights", (target,)),
        dimensions,
        arguments,
        {},
        gradient=False,
        chunked=True,
    )


def admit(read, operand="input"):
    if operand == "input":

        def update(w, x):
            return w + read(x), x @ w.T

        admit_chunk(update, {"w": "value", "x": "input"})
    else:

        def update(w, x, inp):
            return w + read(x), inp @ w.T

        admit_chunk(update, {"w": "value", "x": operand, "inp": "input"})


def test_rejects_shape_dependent_output_operand():
    def update(w, x, base):
        return (w if x.shape[-1] == 8 else base), x.float() @ w.T

    with pytest.raises(ValueError, match="not shard-local at output"):
        admit_chunk(update, {"w": "value", "x": "input", "base": "weight"})


@pytest.mark.parametrize(
    ("read", "operation"),
    (
        (lambda x: torch.full(x.shape, x.shape[-1], device=x.device).unbind(0)[-1], "full"),
        (lambda x: x.new_full(x.shape, x.shape[-1]).unbind(0)[-1], "new_full"),
        (lambda x: torch.full_like(x, x.shape[-1]).unbind(0)[-1], "full_like"),
        (lambda x: x.max(dim=-1).values.sum(), "max"),
        (lambda x: torch.var_mean(x, dim=-1)[0].sum(), "var_mean"),
        (lambda x: x.topk(1, dim=-1).values.sum(), "topk"),
        (lambda x: x.unbind(0)[1].sum(), "add"),
    ),
)
def test_rejects_nonlocal_updates(read, operation):
    with pytest.raises(ValueError, match=rf"not shard-local at aten\.{operation}"):
        admit(read)


@pytest.mark.parametrize("read", (lambda x: x.unbind(0)[1], lambda x: x.split(1, dim=0)[1]))
def test_preserves_feature_shard_when_selecting_rows(read):
    admit(read)


def test_allows_tuple_reduction_of_replicated_target():
    admit(lambda x: x.max(dim=-1).values.sum(), operand="target")


def test_constant_fill_preserves_feature_shard():
    admit(lambda x: torch.full(x.shape, 3, device=x.device).unbind(0)[-1])
