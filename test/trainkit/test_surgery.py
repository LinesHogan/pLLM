"""Test reversible residual attachment and explicit checkpoint-safe layer execution.
Read test_surgery_ops.py for custom ops, compilation, streams, and input validation.
"""

from copy import deepcopy
from typing import cast

import pytest
import torch
from torch import Tensor, nn

from pllm_trainkit import Detached, KeepGrad, LayerTap, ResidualWrapper, attach_residual, run_layers
from test.trainkit.helpers import backward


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
        backward(y.square().sum())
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

    y, taps = run_layers(
        layers, x, schedule=order, lookahead=2, checkpoint=True, taps=(LayerTap(1), LayerTap(4)), on_step=on_step
    )
    # Independent reference retains every h_l and selects h_(l-2) explicitly.
    states = [ref_x]
    ref_taps: dict[int, Tensor] = {}
    for depth, index in enumerate(order):
        past = states[depth - 2] if depth >= 2 else torch.zeros_like(ref_x)
        value = (states[-1] * reference[index].scale + 0.125 * past + depth * 0.01).tanh()
        states.append(value)
        if depth in (1, 4):
            ref_taps[depth] = value
    backward(y.square().sum() + sum(t.square().sum() for t in taps.values()))
    backward(states[-1].square().sum() + sum(t.square().sum() for t in ref_taps.values()))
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
    y, kept = run_layers(layers, x, taps=(LayerTap(0),), tap_policy=KeepGrad(), checkpoint=checkpoint)
    _, detached = run_layers(layers, x, taps=(LayerTap(0),), tap_policy=Detached(), checkpoint=checkpoint)
    assert kept[0].requires_grad
    assert not detached[0].requires_grad
    torch.testing.assert_close(kept[0], detached[0])
    backward(kept[0].sum())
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
    backward(y.sum())
    assert combine.scale.grad is not None and layer.scale.grad is not None
