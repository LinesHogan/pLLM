"""Demonstrate chunk parity verification and activation checkpointed execution.
Read recurrence.py next for sparse state updates and tail routing.
"""

import sys
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pllm_trainkit import EquivalencePass, affine_scan, run_chunked, verify_chunk_equivalence


def step(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
    h = 0.5 * state["h"] + x
    return h.sin(), {"h": h}


def chunk_rule(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
    h = affine_scan(torch.full_like(x, 0.5), x, carry=state["h"])
    return h.sin(), {"h": h[:, -1]}


gen = torch.Generator().manual_seed(0)
x = torch.randn(2, 7, 4, dtype=torch.float64, generator=gen, requires_grad=True)
state = {"h": torch.randn(2, 4, dtype=torch.float64, generator=gen, requires_grad=True)}
# Check output/state-driven gradients before saving activations with checkpointing.
result = verify_chunk_equivalence(step, chunk_rule, x, state)
assert isinstance(result, EquivalencePass), result
y, terminal = run_chunked(step, chunk_rule, x, state, chunk=3, checkpoint=True)
torch.autograd.backward(y.square().mean() + terminal["h"].square().mean())
assert x.grad is not None
print(f"verified {len(result.checks)} comparisons; checkpointed backward passed")
