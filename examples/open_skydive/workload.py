"""Declarative Open-Skydive Aim-Lab workload: per-route EMA baseline + live 4-channel control probe."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

import pllm

PROBE_LABELS = ("acquire", "fire", "pan", "recenter")


def _build_probe_head(model: pllm.Dimensions) -> nn.Module:
    """Deterministic unit-norm linear probe head (or loaded from --probe-weights)."""
    layer = nn.Linear(model.hidden_size, len(PROBE_LABELS))
    generator = torch.Generator().manual_seed(2026)
    with torch.no_grad():
        weight = torch.randn(len(PROBE_LABELS), model.hidden_size, generator=generator, dtype=torch.float32)
        layer.weight.copy_(F.normalize(weight, dim=-1, eps=1e-5))
        layer.bias.zero_()
    return layer


@dataclass(frozen=True)
class SkydiveWorkload(pllm.Workload):
    """Track per-route hidden EMA state and emit 4-channel control probe probabilities."""

    ema_decay: float = 0.85
    probe_weights: str = ""

    @property
    def head(self) -> pllm.InstanceState:
        return pllm.InstanceState(
            dtype=torch.float32,
            init=pllm.FromModule(_build_probe_head, pretrained=self.probe_weights),
        )

    baseline = pllm.RequestState(
        {"mean": lambda model: (model.hidden_size,)},
        dtype=torch.float32,
        key_fields=("route",),
        init=pllm.Zeros(),
    )

    @pllm.decision
    def probe(
        self,
        hidden: torch.Tensor = pllm.final_hidden(tokens="prefill"),
        mean: torch.Tensor = pllm.parameter("baseline", "mean"),
        head: nn.Module = pllm.module("head"),
    ) -> torch.Tensor:
        centered = hidden.float() - mean.float()
        normed = F.normalize(centered, dim=-1, eps=1e-5)
        return torch.softmax(head(normed) * 4.0, dim=-1)

    @pllm.write(state="baseline", fields=("mean",))
    def update_baseline(
        self,
        hidden: torch.Tensor = pllm.final_hidden(tokens="prefill"),
        mean: torch.Tensor = pllm.parameter("baseline", "mean"),
    ) -> tuple[torch.Tensor]:
        return (self.ema_decay * mean.float() + (1.0 - self.ema_decay) * hidden.float(),)
