"""Demonstrate a per-example fast-weight inner update and outer meta-gradient.
Read overlay.py next for reversible attachment and explicit state binding.
"""

import sys
from pathlib import Path

import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pllm_trainkit import LowRankAdapter, attach_overlay

gen = torch.Generator().manual_seed(0)
decoder = nn.Sequential(nn.Linear(4, 4))
x = torch.randn(2, 3, 4, generator=gen)
target = torch.randn(x.shape, generator=gen)
a = torch.randn(2, 2, 4, generator=gen, requires_grad=True)
b = torch.zeros(2, 4, 2, requires_grad=True)
# Differentiate through each sample's inner update without forking the decoder.
with attach_overlay(decoder, LowRankAdapter(a, b), names=("0",)):
    inner = (decoder(x) - target).square().mean()
    (gradient,) = torch.autograd.grad(inner, b, create_graph=True)
adapted = b - 0.1 * gradient
with attach_overlay(decoder, LowRankAdapter(a, adapted), names=("0",)):
    outer = (decoder(x + 0.2) - target).square().mean()
    torch.autograd.backward(outer)
assert a.grad is not None and b.grad is not None
assert decoder[0].weight.grad is not None
print(f"outer_loss={outer.item():.6f}, meta_grad_norm={b.grad.square().sum().sqrt().item():.6f}")
