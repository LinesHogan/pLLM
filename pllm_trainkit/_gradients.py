"""Compute projected gradients for sparse replay and chunk equivalence checks."""

from collections.abc import Sequence

import torch
from torch import Tensor


def projected_gradients(
    outputs: Sequence[Tensor], inputs: Sequence[Tensor], weights: Sequence[Tensor | None], *, retain_graph: bool = False
) -> list[Tensor | None]:
    """Differentiate connected outputs and preserve missing gradients for unused inputs."""
    active = [
        (value, weight)
        for value, weight in zip(outputs, weights, strict=True)
        if weight is not None and value.requires_grad
    ]
    targets = [value for value in inputs if value.requires_grad]
    if not active or not targets:
        return [None] * len(inputs)
    values, projections = zip(*active, strict=True)
    gradients = iter(
        torch.autograd.grad(values, targets, grad_outputs=projections, allow_unused=True, retain_graph=retain_graph)
    )
    return [next(gradients) if value.requires_grad else None for value in inputs]
