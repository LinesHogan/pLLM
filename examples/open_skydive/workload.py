"""A six-way prefill decision and a forkable, route-local running baseline."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

import pllm
from pllm.execution.method_inputs import InputMarker
from pllm.execution.workload_lowering import WorkloadContext

PROBE_CLASSES = ("LISTEN", "SPEAK", "ACT", "INTERRUPT", "ZOOM", "REVIEW")


def hidden_shape(inputs: int, outputs: int) -> tuple[int]:
    return (inputs,)


def probe_weight_shape(inputs: int, outputs: int) -> tuple[int, int]:
    return (len(PROBE_CLASSES), inputs)


def initialize(fields: Mapping[str, torch.Tensor], generator: torch.Generator) -> None:
    """Match the first six CPU sensor channels. Use a small gain for arbitrary decoder activations."""
    weight = fields["weight"]
    weight.zero_()
    weight.diagonal().fill_(0.125)
    fields["bias"].copy_(weight.new_tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))


class _Tap(InputMarker):
    """Resolve one site at declaration time so unused layers need no capture buffers."""

    def bind(self, context: WorkloadContext) -> InputMarker:
        owner = context.owner
        assert isinstance(owner, OpenSkydiveWorkload)
        if owner.probe_layer is None:
            return pllm.final_hidden(tokens="prefill")
        return pllm.residual(owner.probe_layer, tokens="prefill").bind(context)


@dataclass(frozen=True)
class OpenSkydiveWorkload(pllm.Workload):
    """Read the same prefill rows for both operations, before publishing the next EMA."""

    probe_layer: int | None = None
    probe_weights: Path | None = None
    ema_decay: float = 0.8

    def __post_init__(self) -> None:
        if not 0 <= self.ema_decay < 1:
            raise ValueError("expected EMA decay in [0, 1)")

    @property
    def head(self) -> pllm.InstanceState:
        init = pllm.Computed(initialize) if self.probe_weights is None else pllm.Pretrained(str(self.probe_weights))
        return pllm.InstanceState(
            {"weight": pllm.Field(probe_weight_shape), "bias": (len(PROBE_CLASSES),)}, dtype=torch.float32, init=init
        )

    session = pllm.RequestState(
        {"hidden_ema": pllm.Field(hidden_shape), "steps": (1,)}, dtype=torch.float32, key_fields=("route",)
    )

    @pllm.write(state="session", fields=("hidden_ema", "steps"))
    def remember(
        self,
        h: torch.Tensor | _Tap = _Tap(),
        ema: torch.Tensor = pllm.parameter("session", "hidden_ema"),
        steps: torch.Tensor = pllm.parameter("session", "steps"),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(h, torch.Tensor)
        return ema + (1 - self.ema_decay) * (h.float() - ema), steps + 1

    @pllm.decision
    def probe(
        self,
        h: torch.Tensor | _Tap = _Tap(),
        ema: torch.Tensor = pllm.parameter("session", "hidden_ema"),
        weight: torch.Tensor = pllm.parameter("head", "weight"),
        bias: torch.Tensor = pllm.parameter("head", "bias"),
    ) -> torch.Tensor:
        assert isinstance(h, torch.Tensor)
        return torch.nn.functional.linear(h.float() - ema, weight, bias)

    @pllm.export(name="trajectory", max_rows=1, max_cols=4096, overflow="block")
    def trajectory(
        self,
        h: torch.Tensor | _Tap = _Tap(),
        ema: torch.Tensor = pllm.parameter("session", "hidden_ema"),
        steps: torch.Tensor = pllm.parameter("session", "steps"),
    ) -> torch.Tensor:
        """Sample the exact pre-write feature and counter for controlled trajectory runs."""
        assert isinstance(h, torch.Tensor)
        return torch.cat((steps, h.float() - ema), dim=-1)
