"""Input reconstruction with per-request, gated delta-rule head weights."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.nn import functional as F

import pllm


@dataclass(frozen=True, slots=True)
class GatedDeltaConfig:
    """Chunk-level gated delta rule with constant, untrained gates."""

    targets: tuple[pllm.model.Projection, ...]
    head_width: int = 64
    chunk_size: int = 64
    alpha: float = 0.99
    beta: float = 0.1
    tokens: Literal["prefill", "decode", "all"] = "prefill"  # whose projection operands train the state
    visibility: Literal["forward_pinned", "exact"] = "exact"

    def __post_init__(self) -> None:
        if self.head_width < 1 or self.chunk_size < 1 or not 0 < self.alpha <= 1 or not 0 < self.beta < 2:
            raise ValueError("Gated delta needs positive head_width and chunk_size, 0 < alpha <= 1 and 0 < beta < 2")


@dataclass(frozen=True)
class GatedDeltaWorkload(pllm.Workload):
    """Learn per-request head residuals with exclusive chunk reads by default."""

    config: GatedDeltaConfig

    def _weight_shape(self, in_features: int, out_features: int) -> tuple[int, int, int]:
        width = self.config.head_width
        if in_features != out_features or in_features % width:
            raise ValueError(
                f"Gated delta needs a square projection divisible by head_width={width}, got {in_features}x{out_features}"
            )
        return in_features // width, width, width

    @property
    def fast_weights(self) -> pllm.RequestState:
        """Declare fp32 head weights for each request."""
        return pllm.RequestState({"weights": pllm.Field(self._weight_shape)})

    def targets(self) -> tuple[pllm.model.Projection, ...]:
        return self.config.targets

    def chunk_size(self) -> int:
        return self.config.chunk_size

    def tokens(self) -> Literal["prefill", "decode", "all"]:
        return self.config.tokens

    def visibility(self) -> Literal["forward_pinned", "exact"]:
        return self.config.visibility

    @pllm.train_in_forward(
        visibility=visibility,
        state="fast_weights",
        targets=targets,
        weight="weights",
        chunk=chunk_size,
        operator="per_head",
        tokens=tokens,
    )
    def step(
        self,
        state: torch.Tensor = pllm.parameter("fast_weights", "weights"),
        hidden: torch.Tensor = pllm.operand("input"),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One gated MSE update; read each chunk using its incoming state."""
        inputs = hidden.to(state.dtype).reshape(hidden.shape[0], *state.shape[:2])
        keys = F.normalize(inputs, dim=-1)
        values, keys = inputs.transpose(0, 1), keys.transpose(0, 1)
        decayed = state * self.config.alpha
        error = torch.bmm(keys, decayed.transpose(1, 2)) - values
        # Averaging over the chunk's rows keeps alpha*(I - beta*mean(k kᵀ)) contractive for 0 < beta < 2.
        updated = decayed - self.config.beta / self.config.chunk_size * torch.bmm(error.transpose(1, 2), keys)
        output = torch.bmm(values, state.transpose(1, 2)).transpose(0, 1)
        return updated, output.reshape(hidden.shape[0], hidden.shape[1])
