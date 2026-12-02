"""Train residual surgery with repeated layers, two-step history, and taps.
Read surgery.py next for attachment lifetime and the explicit layer contract.
"""

import sys
from pathlib import Path

import torch
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pllm_trainkit import LayerTap, attach_residual, run_layers


class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Linear(4, 4)

    def forward(self, x: Tensor, *, depth: int, history: tuple[Tensor, ...]) -> Tensor:
        past = history[0] if len(history) == 2 else torch.zeros_like(x)
        return self.branch(x) + 0.1 * past / (depth + 1)


def combine(x: Tensor, branch: Tensor) -> Tensor:
    return x + scale * branch.tanh()


gen = torch.Generator().manual_seed(0)
x = torch.randn(2, 3, 4, generator=gen, requires_grad=True)
layers = nn.ModuleList([Layer() for _ in range(4)])
scale = nn.Parameter(torch.tensor(0.2))
with attach_residual(layers, combine, names=("branch",)):
    y, taps = run_layers(
        list(layers), x, schedule=(0, 1, 2, 1, 2, 3), lookahead=2, taps=(LayerTap(2),), checkpoint=True
    )
    loss = y.square().mean() + taps[2].square().mean()
    torch.autograd.backward(loss)
assert x.grad is not None and scale.grad is not None
print(f"loss={loss.item():.6f}; looped depth, history, tap, and checkpoint backward passed")
