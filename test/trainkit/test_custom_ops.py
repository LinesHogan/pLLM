"""Test open custom-op integration without graph inspection or operator lists.
Read test_overlay.py next for fast-state gradients and context lifetimes.
"""

from collections.abc import Callable, Mapping
from typing import cast

import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx

from pllm_trainkit import CustomOverlay, OverlayContext, ProjectionOverlay, associative_scan, run_chunked
from pllm_trainkit.surgery import ResidualWrapper
from test.trainkit.helpers import backward


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, x: Tensor, weight: Tensor, bias: Tensor | None, state: Mapping[str, Tensor]
    ) -> Tensor:
        ctx.save_for_backward(x, weight)
        return x @ weight.T

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None, None]:
        x, weight = cast(tuple[Tensor, Tensor], getattr(ctx, "saved_tensors"))
        gradient = grad_outputs[0]
        return gradient @ weight, gradient.T @ x, None, None


class CustomModule(nn.Module):
    def forward(self, x: Tensor, weight: Tensor, bias: Tensor | None, state: Mapping[str, Tensor]) -> Tensor:
        return x @ weight.T + state["offset"]


def test_callable_class_is_invoked_directly() -> None:
    class AddInputs(type):
        def __call__(cls, x: Tensor, weight: Tensor, *args: object) -> Tensor:
            return x + weight

    class Add(metaclass=AddInputs):
        pass

    x = torch.ones(2, 2)
    base = nn.Linear(2, 2)
    torch.testing.assert_close(ProjectionOverlay(base, CustomOverlay(Add)).forward(x), x + base.weight)
    torch.testing.assert_close(ResidualWrapper(nn.Identity(), Add).forward(x), x + x)


def test_function_class_and_module() -> None:
    x = torch.randn(2, 3, requires_grad=True)
    base = nn.Linear(3, 3, bias=False)
    y = ProjectionOverlay(base, CustomOverlay(Projection)).forward(x)
    torch.testing.assert_close(y, base.forward(x))
    backward(y.square().sum())
    assert x.grad is not None and base.weight.grad is not None
    offset = torch.randn(2, 3, requires_grad=True)
    context = OverlayContext(CustomOverlay(CustomModule()), {"offset": offset})
    result = ProjectionOverlay(base, context).forward(x)
    torch.testing.assert_close(result, base.forward(x) + offset)
    backward(result.square().sum())
    assert offset.grad is not None


@torch.library.custom_op("trainkit_tests::addition", mutates_args=())
def addition(left: Tensor, right: Tensor) -> Tensor:
    return left + right


def addition_backward(ctx: FunctionCtx, gradient: Tensor) -> tuple[Tensor, Tensor]:
    return gradient, gradient


cast(Callable[..., None], getattr(addition, "register_autograd"))(addition_backward)


@torch.library.custom_op(
    "trainkit_tests::projection",
    mutates_args=(),
    schema="(Tensor x, Tensor weight, Tensor? bias, Dict(str, Tensor) state) -> Tensor",
)
def projection(x: Tensor, weight: Tensor, bias: Tensor | None, state: dict[str, Tensor]) -> Tensor:
    return x @ weight.T


def projection_setup(
    ctx: FunctionCtx, inputs: tuple[Tensor, Tensor, Tensor | None, dict[str, Tensor]], output: Tensor
) -> None:
    ctx.save_for_backward(inputs[0], inputs[1])


cast(Callable[..., None], getattr(projection, "register_autograd"))(Projection.backward, setup_context=projection_setup)


def test_library_custom_ops() -> None:
    base = nn.Linear(3, 3, bias=False)
    x = torch.randn(2, 3, requires_grad=True)
    y = ProjectionOverlay(base, CustomOverlay(projection)).forward(x)
    backward(y.square().sum())
    assert x.grad is not None
    values = torch.randn(2, 5, 3, requires_grad=True)
    summed = associative_scan(cast(Callable[[Tensor, Tensor], Tensor], addition), values)
    torch.testing.assert_close(summed, values.cumsum(1))
    backward(summed.square().sum())
    assert values.grad is not None

    def step(token: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        h = cast(Tensor, addition(token, state["h"]))
        return h, {"h": h}

    def chunk(value: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        result = associative_scan(cast(Callable[[Tensor, Tensor], Tensor], addition), value) + state["h"].unsqueeze(1)
        return result, {"h": result[:, -1]}

    result, _ = run_chunked(step, chunk, values, {"h": torch.zeros(2, 3)}, chunk=2, checkpoint=True)
    torch.testing.assert_close(result, values.cumsum(1))
    backward(result.square().sum())
