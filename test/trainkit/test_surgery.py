"""Residual attachment, checkpointed layer history and stream algebra."""

from collections.abc import Callable
from copy import deepcopy
from typing import cast

import pytest
import torch
from torch import Tensor, nn

from pllm_trainkit import ResidualWrapper, attach_residual, collapse_streams, expand_streams, run_layers
from test.trainkit.helpers import Add, addition, custom_add


class Combine(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float64))

    def forward(self, x: Tensor, branch: Tensor) -> Tensor:
        return x + self.scale * branch


class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))

    def forward(self, x: Tensor, *, depth: int, history: tuple[Tensor, ...]) -> Tensor:
        past = history[0] if len(history) == 2 else torch.zeros_like(x)
        return (x * self.scale + 0.125 * past + depth * 0.01).tanh()


def test_attach_gradients_restore_and_registration() -> None:
    model = nn.Sequential(nn.Linear(3, 3, bias=False, dtype=torch.float64))
    base = model[0]
    combine = Combine()
    x = torch.ones(2, 3, dtype=torch.float64, requires_grad=True)
    with attach_residual(model, combine, names=("0",)):
        assert isinstance(model[0], ResidualWrapper)
        assert "0.combine.scale" in dict(model.named_parameters())
        y = cast(Tensor, model(x))
        torch.testing.assert_close(y, x + combine.scale * base(x))
        torch.autograd.backward(y.square().sum())
    assert model[0] is base
    assert x.grad is not None and combine.scale.grad is not None
    assert cast(nn.Linear, base).weight.grad is not None
    with pytest.raises(RuntimeError, match="intentional"):
        with attach_residual(model, combine, predicate=lambda name, module: name == "0"):
            raise RuntimeError("intentional")
    assert model[0] is base
    with attach_residual(model, combine, names=("0",)):
        outer = model[0]
        with attach_residual(model, combine, names=("0",)):
            assert model[0] is not outer
        assert model[0] is outer
    assert model[0] is base


def test_looped_history_checkpoint_exact_gradients_and_side_effects() -> None:
    layers = [Layer() for _ in range(4)]
    reference = deepcopy(layers)
    x = torch.linspace(-0.5, 0.5, 6, dtype=torch.float64).requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    order = (0, 1, 2, 1, 2, 3)
    events: list[int] = []

    def on_step(depth: int, value: Tensor) -> None:
        events.append(depth)

    y, taps = run_layers(layers, x, schedule=order, lookahead=2, checkpoint=True, taps=(1, 4), on_step=on_step)
    # Independent reference retains every h_l and selects h_(l-2) explicitly.
    states = [ref_x]
    ref_taps: dict[int, Tensor] = {}
    for depth, index in enumerate(order):
        past = states[depth - 2] if depth >= 2 else torch.zeros_like(ref_x)
        value = (states[-1] * reference[index].scale + 0.125 * past + depth * 0.01).tanh()
        states.append(value)
        if depth in (1, 4):
            ref_taps[depth] = value
    assert taps.keys() == ref_taps.keys()
    for depth, expected in ref_taps.items():
        assert torch.equal(taps[depth], expected)
    torch.autograd.backward(y.square().sum() + sum(t.square().sum() for t in taps.values()))
    torch.autograd.backward(states[-1].square().sum() + sum(t.square().sum() for t in ref_taps.values()))
    assert events == list(range(len(order)))
    assert torch.equal(y, states[-1])
    assert x.grad is not None and ref_x.grad is not None
    assert torch.equal(x.grad, ref_x.grad)
    for layer, ref in zip(layers, reference, strict=True):
        assert layer.scale.grad is not None and ref.scale.grad is not None
        assert torch.equal(layer.scale.grad, ref.scale.grad)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_tap_policies(checkpoint: bool) -> None:
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    layers = [Layer(), Layer()]
    y, kept = run_layers(layers, x, taps=(0,), detach_taps=False, checkpoint=checkpoint)
    _, detached = run_layers(layers, x, taps=(0,), detach_taps=True, checkpoint=checkpoint)
    assert kept[0].requires_grad
    assert not detached[0].requires_grad
    torch.testing.assert_close(kept[0], detached[0])
    torch.autograd.backward(kept[0].sum())
    assert layers[0].scale.grad is not None and layers[1].scale.grad is None
    assert y.requires_grad


def test_checkpoint_backward_after_attachment_scope() -> None:
    layer = Layer()
    combine = Combine()
    model = nn.ModuleList([layer])
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    with attach_residual(model, combine, names=("0",)):
        y, _ = run_layers(list(model), x, checkpoint=True)
    assert model[0] is layer
    torch.autograd.backward(y.sum())
    assert combine.scale.grad is not None and layer.scale.grad is not None


def test_arbitrary_combines() -> None:
    for combine in (Add, custom_add, cast(Callable[[Tensor, Tensor], Tensor], addition)):
        x = torch.randn(2, 3, requires_grad=True)
        wrapper = ResidualWrapper(nn.Identity(), combine)
        y = wrapper.forward(x)
        assert torch.equal(y, x * 2)
        torch.autograd.backward(y.sum())
        assert x.grad is not None and torch.equal(x.grad, torch.full_like(x, 2))


def test_compile_residual_and_history() -> None:
    wrapper = ResidualWrapper(nn.Tanh(), custom_add)
    compiled = torch.compile(wrapper, backend="eager", fullgraph=True)
    x = torch.ones(3, requires_grad=True)
    y = compiled(x)
    torch.testing.assert_close(y, x + x.tanh())
    torch.autograd.backward(y.sum())
    assert x.grad is not None
    layers = [Layer(), Layer()]

    def execute(value: Tensor) -> Tensor:
        result, taps = run_layers(layers, value, schedule=(0, 1, 0), lookahead=2, taps=(0,), checkpoint=True)
        return result + taps[0]

    compiled_layers = torch.compile(execute, backend="eager", fullgraph=True)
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
    torch.autograd.backward(collapsed.sum())
    assert x.grad is not None and torch.equal(x.grad, torch.full_like(x, 3))
    assert weights.grad is not None and torch.equal(weights.grad, x.detach().sum().expand(3))
    x.grad = None
    torch.autograd.backward(collapse_streams(streams).sum())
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
        run_layers([Layer()], x, taps=(1,))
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
