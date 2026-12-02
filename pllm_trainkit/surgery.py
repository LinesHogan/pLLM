"""Compose residual modules before sharding/compilation without forward hooks.
Read _layers.py for scheduled depth, history, checkpoints, and explicit taps.
"""

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import Protocol, cast

import torch
from torch import Tensor, nn

from pllm_trainkit._layers import Detached, KeepGrad, LayerTap, TapPolicy, run_layers

__all__ = [
    "Detached",
    "KeepGrad",
    "LayerTap",
    "ResidualWrapper",
    "TapPolicy",
    "attach_residual",
    "collapse_streams",
    "expand_streams",
    "run_layers",
]


class ResidualCombine(Protocol):
    def __call__(self, x: Tensor, branch_out: Tensor, /) -> Tensor: ...


class ResidualWrapper(nn.Module):
    """Compute combine(x, base(x, ...)); module combiners register their parameters.

    Wrap a branch at a residual boundary. The caller must consume this complete
    residual result; an existing outer x + branch(x) would add x a second time.
    Function subclasses are adapted to apply; other callables are used directly.
    """

    def __init__(self, base_sublayer: nn.Module, combine: ResidualCombine | type[torch.autograd.Function]) -> None:
        super().__init__()
        self.base_sublayer = base_sublayer
        self.combine = cast(ResidualCombine, getattr(combine, "apply")) if isinstance(combine, type) else combine

    def forward(self, x: Tensor, *args: object, **kwargs: object) -> Tensor:
        branch = cast(Tensor, self.base_sublayer(x, *args, **kwargs))
        return self.combine(x, branch)


@contextmanager
def attach_residual(
    model: nn.Module,
    combine: ResidualCombine | type[torch.autograd.Function],
    *,
    names: tuple[str, ...] = (),
    predicate: Callable[[str, nn.Module], bool] | None = None,
) -> Generator[nn.Module, None, None]:
    """Temporarily wrap exact paths/leaf names or predicate matches; always restore.

    Attach before fully_shard/compile and optimizer construction. Keep attachment
    active through backward for callers that look up modules during replay.
    Targets must be disjoint residual boundaries, without an outer residual add.
    """
    if not names and predicate is None:
        raise ValueError("Specify names or a predicate")
    targets: list[tuple[str, nn.Module]] = []
    modules = cast(Iterator[tuple[str, nn.Module]], model.named_modules(remove_duplicate=False))
    for path, module in modules:
        if not path:
            continue
        selected = path in names or path.rsplit(".", 1)[-1] in names
        if predicate is not None:
            selected = selected or predicate(path, module)
        if selected:
            targets.append((path, module))
    if not targets:
        raise ValueError("No residual boundaries matched")
    paths = {path for path, _ in targets}
    for path in paths:
        if any(path.startswith(parent + ".") for parent in paths):
            raise ValueError("Residual targets must not contain one another")
    replacements: list[tuple[nn.Module, str, nn.Module]] = []
    try:
        for path, base in targets:
            parent_path, _, name = path.rpartition(".")
            parent = model.get_submodule(parent_path)
            replacements.append((parent, name, base))
            setattr(parent, name, ResidualWrapper(base, combine))
        yield model
    finally:
        for parent, name, base in reversed(replacements):
            setattr(parent, name, base)


def expand_streams(x: Tensor, streams: int) -> Tensor:
    """Insert a stream axis before features as a shared-storage expanded view."""
    if x.ndim < 1 or streams < 1:
        raise ValueError("Require a feature axis and a positive stream count")
    return x.unsqueeze(-2).expand(*x.shape[:-1], streams, x.shape[-1])


def collapse_streams(x: Tensor, *, weights: Tensor | None = None) -> Tensor:
    """Average streams, or sum with explicit one-dimensional, unnormalized weights."""
    if x.ndim < 2 or x.shape[-2] == 0:
        raise ValueError("Require a nonempty stream axis before features")
    if weights is None:
        return x.mean(dim=-2)
    if weights.ndim != 1 or weights.shape[0] != x.shape[-2]:
        raise ValueError("weights must have shape (streams,)")
    return (x * weights.unsqueeze(-1)).sum(dim=-2)
