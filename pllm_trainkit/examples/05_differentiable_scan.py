"""Demonstrate BF16 scan training with FP32 accumulation and an open combine.
Read scan.py next for the differentiable parallel algorithm and PyTree contract.
"""

import sys
from pathlib import Path

import torch
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pllm_trainkit import affine_scan, associative_scan


def combine(left: Tensor, right: Tensor) -> Tensor:
    return left + right


gen = torch.Generator().manual_seed(0)
gates = torch.full((2, 7, 4), 0.5, dtype=torch.bfloat16, requires_grad=True)
updates = torch.randn(2, 7, 4, dtype=torch.bfloat16, generator=gen, requires_grad=True)
# FP32 accumulation stabilizes BF16 training while gradients reach BF16 leaves.
y = affine_scan(gates, updates, acc_dtype=torch.float32)
h = torch.zeros(2, 4)
reference: list[Tensor] = []
for gate, update in zip(gates.float().unbind(1), updates.float().unbind(1), strict=True):
    h = gate * h + update
    reference.append(h)
sequential = torch.stack(reference, dim=1)
torch.testing.assert_close(y, sequential)
torch.autograd.backward(y.square().mean())
assert updates.grad is not None
(reference_grad,) = torch.autograd.grad(sequential.square().mean(), updates)
torch.testing.assert_close(updates.grad, reference_grad)
custom = associative_scan(combine, updates.float())
torch.testing.assert_close(custom, updates.float().cumsum(1))
print(f"scan_loss={y.square().mean().item():.6f}, grad_norm={updates.grad.square().sum().sqrt().item():.6f}")
