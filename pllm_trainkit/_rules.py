"""Own the open callable protocol for recurrence rules and the step reference.
Read recurrence.py next for chunk routing and checkpoint execution.
"""

from collections.abc import Mapping
from typing import Protocol

import torch
from torch import Tensor


class Rule(Protocol):
    def __call__(self, x: Tensor, state: Mapping[str, Tensor], /) -> tuple[Tensor, Mapping[str, Tensor]]: ...


def sequential(step: Rule, x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
    current = dict(state)
    outputs: list[Tensor] = []
    for token in x.unbind(1):
        y, update = step(token, current)
        outputs.append(y)
        current = {**current, **update}
    return torch.stack(outputs, dim=1), current
