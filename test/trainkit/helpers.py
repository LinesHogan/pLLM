"""Custom autograd and torch.library operators used by the CPU tests."""

from typing import cast

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx


class Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, left: Tensor, right: Tensor) -> Tensor:
        return left + right

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor]:
        return grad_outputs[0], grad_outputs[0]


def custom_add(left: Tensor, right: Tensor) -> Tensor:
    return cast(Tensor, Add.apply(left, right))


@torch.library.custom_op("trainkit_tests::addition", mutates_args=())
def addition(left: Tensor, right: Tensor) -> Tensor:
    return left + right


def addition_backward(ctx: FunctionCtx, gradient: Tensor) -> tuple[Tensor, Tensor]:
    return gradient, gradient


addition.register_autograd(addition_backward)
