"""Own typed test adapters and a nonlinear, coupled recurrence reference.
Read test_recurrence.py next for parity checks and deliberate derivative failures.
"""

from collections.abc import Mapping
from typing import Protocol, cast

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx

from pllm_trainkit.recurrence import Rule


class BackwardTensor(Protocol):
    def backward(self) -> None: ...


def backward(value: Tensor) -> None:
    cast(BackwardTensor, value).backward()


def coupled(parameter: Tensor) -> tuple[Rule, Rule]:
    def step(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        h = (x @ parameter + (state["h"].unsqueeze(-2) @ state["s"]).squeeze(-2)).tanh()
        s = 0.8 * state["s"] + 0.02 * h.unsqueeze(-1) * h.unsqueeze(-2)
        return h.sin() + (x * h).cos(), {"h": h, "s": s}

    def chunk(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        h, s = state["h"], state["s"]
        outputs: list[Tensor] = []
        for token in x.unbind(1):
            h = torch.tanh(torch.matmul(token, parameter) + torch.matmul(h.unsqueeze(-2), s).squeeze(-2))
            s = s * 0.8 + h.unsqueeze(-1) * h.unsqueeze(-2) * 0.02
            outputs.append(torch.sin(h) + torch.cos(token * h))
        return torch.stack(outputs, 1), {"h": h, "s": s}

    return step, chunk


class Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, left: Tensor, right: Tensor) -> Tensor:
        return left + right

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor]:
        return grad_outputs[0], grad_outputs[0]


def custom_add(left: Tensor, right: Tensor) -> Tensor:
    return cast(Tensor, Add.apply(left, right))
