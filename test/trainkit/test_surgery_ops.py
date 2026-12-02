"""Check custom residual operations, compile capture, stream algebra, and errors.
Read test_surgery.py for checkpointed history and reversible attachment tests.
"""

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch import Tensor, nn

from pllm_trainkit import LayerTap, ResidualWrapper, attach_residual, collapse_streams, expand_streams, run_layers
from test.trainkit.helpers import Add, backward, custom_add
from test.trainkit.test_custom_ops import addition
from test.trainkit.test_surgery import Layer


def test_arbitrary_combines() -> None:
    for combine in (Add, custom_add, cast(Callable[[Tensor, Tensor], Tensor], addition)):
        x = torch.randn(2, 3, requires_grad=True)
        wrapper = ResidualWrapper(nn.Identity(), combine)
        y = wrapper.forward(x)
        assert torch.equal(y, x * 2)
        backward(y.sum())
        assert x.grad is not None and torch.equal(x.grad, torch.full_like(x, 2))


def test_compile_residual_and_history() -> None:
    compile_fn = cast(Callable[..., Callable[[Tensor], Tensor]], getattr(torch, "compile"))
    wrapper = ResidualWrapper(nn.Tanh(), custom_add)
    compiled = compile_fn(wrapper, backend="eager", fullgraph=True)
    x = torch.ones(3, requires_grad=True)
    y = compiled(x)
    torch.testing.assert_close(y, x + x.tanh())
    backward(y.sum())
    assert x.grad is not None
    layers = [Layer(), Layer()]

    def execute(value: Tensor) -> Tensor:
        result, taps = run_layers(layers, value, schedule=(0, 1, 0), lookahead=2, taps=(LayerTap(0),), checkpoint=True)
        return result + taps[0]

    compiled_layers = compile_fn(execute, backend="eager", fullgraph=True)
    actual_x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    reference_x = actual_x.detach().clone().requires_grad_()
    actual, expected = compiled_layers(actual_x), execute(reference_x)
    assert torch.equal(actual, expected)
    ga = torch.autograd.grad(actual.sum(), (actual_x, *(layer.scale for layer in layers)))
    gb = torch.autograd.grad(expected.sum(), (reference_x, *(layer.scale for layer in layers)))
    for a, b in zip(ga, gb, strict=True):
        assert torch.equal(a, b)


def test_expand_collapse_gradients() -> None:
    x = torch.arange(24.0).reshape(2, 3, 4).requires_grad_()
    streams = expand_streams(x, 3)
    assert streams.shape == (2, 3, 3, 4)
    assert streams.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert torch.equal(collapse_streams(streams), x)
    weights = torch.tensor([0.5, 1.0, 1.5], requires_grad=True)
    collapsed = collapse_streams(streams, weights=weights)
    assert torch.equal(collapsed, x * 3)
    backward(collapsed.sum())
    assert x.grad is not None and torch.equal(x.grad, torch.full_like(x, 3))
    assert weights.grad is not None and torch.equal(weights.grad, x.detach().sum().expand(3))
    x.grad = None
    backward(collapse_streams(streams).sum())
    assert x.grad is not None and torch.equal(x.grad, torch.ones_like(x))


def test_empty_schedule_and_validation() -> None:
    x = torch.ones(2)
    y, taps = run_layers([], x)
    assert y is x and taps == {}
    with pytest.raises(ValueError, match="schedule"):
        run_layers([Layer()], x, schedule=(1,))
    with pytest.raises(ValueError, match="lookahead"):
        run_layers([Layer()], x, lookahead=-1)
    with pytest.raises(ValueError, match="tap"):
        run_layers([Layer()], x, taps=(LayerTap(1),))
    with pytest.raises(ValueError, match="positive"):
        expand_streams(x, 0)
    with pytest.raises(ValueError, match="stream axis"):
        collapse_streams(x)
    with pytest.raises(ValueError, match="weights"):
        collapse_streams(torch.ones(2, 3), weights=torch.ones(3))
    model = nn.Sequential(nn.Sequential(nn.Identity()))
    for names in [(), ("missing",), ("0", "0.0")]:
        with pytest.raises(ValueError):
            with attach_residual(model, custom_add, names=names):
                pass
    assert isinstance(model[0], nn.Sequential)
