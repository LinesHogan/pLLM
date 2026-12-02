"""Own step/chunk execution with sparse state updates and optional checkpointing.
Read _equivalence.py next for independent forward and backward verification.
"""

from collections.abc import Callable, Mapping
from typing import cast

import torch
from torch import Tensor
from torch.utils import checkpoint as checkpoint_utils

from pllm_trainkit._comparison import EquivalenceFailure, EquivalencePass
from pllm_trainkit._equivalence import verify_chunk_equivalence
from pllm_trainkit._rules import Rule

__all__ = ["EquivalenceFailure", "EquivalencePass", "run_chunked", "verify_chunk_equivalence"]


def _checkpoint_rule(rule: Rule, x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
    keys = tuple(state)

    def call(value: Tensor, *values: Tensor) -> tuple[Tensor, Mapping[str, Tensor]]:
        return rule(value, dict(zip(keys, values, strict=True)))

    checkpoint_call = cast(Callable[..., tuple[Tensor, Mapping[str, Tensor]]], getattr(checkpoint_utils, "checkpoint"))
    return checkpoint_call(call, x, *state.values(), use_reentrant=False)


def run_chunked(
    step: Rule,
    chunk_rule: Rule,
    x: Tensor,
    state: Mapping[str, Tensor],
    *,
    chunk: int,
    checkpoint: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Run (batch, time, ...) input; step consumes (batch, ...) and emits likewise.

    chunk_rule consumes/emits (batch, chunk, ...). Returned state entries replace
    existing keys, while omitted entries persist. Callbacks must not mutate state.
    Empty sequences are rejected because output feature shape cannot be inferred.
    """
    if chunk < 1:
        raise ValueError("chunk must be positive")
    if x.ndim < 2 or x.shape[1] == 0:
        raise ValueError("x must have batch and nonempty time dimensions")
    current = dict(state)
    outputs: list[Tensor] = []
    boundary = x.shape[1] // chunk * chunk if x.shape[1] > 1 else 0
    for start in range(0, boundary, chunk):
        value = x[:, start : start + chunk]
        y, update = _checkpoint_rule(chunk_rule, value, current) if checkpoint else chunk_rule(value, current)
        if y.ndim < 2 or y.shape[:2] != value.shape[:2]:
            raise ValueError("chunk_rule output must preserve batch and time dimensions")
        outputs.append(y)
        current = {**current, **update}
    for index in range(boundary, x.shape[1]):
        y, update = step(x[:, index], current)
        outputs.append(y.unsqueeze(1))
        current = {**current, **update}
    return torch.cat(outputs, dim=1), current
