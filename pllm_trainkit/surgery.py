"""Attach residual modules and execute explicit depth schedules with optional taps."""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Protocol, cast

import torch
from torch import Tensor, nn
from torch.utils import checkpoint as checkpoint_utils

from pllm_trainkit._attachment import attach_slots

__all__ = ["ResidualWrapper", "attach_residual", "collapse_streams", "expand_streams", "run_layers"]

_checkpoint = cast(Callable[..., Tensor], getattr(checkpoint_utils, "checkpoint"))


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
        if isinstance(combine, type) and issubclass(combine, torch.autograd.Function):
            self.combine = cast(ResidualCombine, combine.apply)  # pyright: ignore[reportUnknownMemberType]
        else:
            self.combine = cast(ResidualCombine, combine)

    def forward(self, x: Tensor, *args: object, **kwargs: object) -> Tensor:
        branch = cast(Tensor, self.base_sublayer(x, *args, **kwargs))
        return self.combine(x, branch)


def attach_residual(
    model: nn.Module,
    combine: ResidualCombine | type[torch.autograd.Function],
    *,
    names: tuple[str, ...] = (),
    predicate: Callable[[str, nn.Module], bool] | None = None,
) -> AbstractContextManager[nn.Module]:
    """Temporarily wrap exact paths/leaf names or predicate matches; always restore.

    Attach before fully_shard/compile and optimizer construction. Keep attachment
    active through backward for callers that look up modules during replay.
    Targets must be disjoint residual boundaries, without an outer residual add.
    """
    return attach_slots(
        model,
        nn.Module,
        names,
        predicate,
        lambda base: ResidualWrapper(base, combine),
        "No residual boundaries matched",
        disjoint=True,
    )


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


def _execute(layer: nn.Module, x: Tensor, depth: int, history: tuple[Tensor, ...], checkpoint: bool) -> Tensor:
    def call(value: Tensor, *past: Tensor) -> Tensor:
        return cast(Tensor, layer(value, depth=depth, history=past))

    return _checkpoint(call, x, *history, use_reentrant=False) if checkpoint else call(x, *history)


def run_layers(
    layers: Sequence[nn.Module],
    x: Tensor,
    *,
    schedule: Sequence[int] | None = None,
    lookahead: int = 0,
    checkpoint: bool = False,
    taps: Sequence[int] = (),
    detach_taps: bool = False,
    on_step: Callable[[int, Tensor], None] | None = None,
) -> tuple[Tensor, dict[int, Tensor]]:
    """Call layer(x, *, depth, history) and return (final, taps_by_depth).

    At depth l, history contains h_max(0,l-d) through h_(l-1), oldest first;
    x is h_l. Taps select the output h_(l+1). Layers must be replay-safe: put
    logging/counters in on_step, which runs exactly once outside checkpointing.
    Checkpoint closures bind the selected module, depth, and immutable history.
    """
    order = tuple(range(len(layers))) if schedule is None else tuple(schedule)
    if lookahead < 0:
        raise ValueError("lookahead must be nonnegative")
    if any(index < 0 or index >= len(layers) for index in order):
        raise ValueError("schedule contains an invalid layer index")
    selected = set(taps)
    if any(depth < 0 or depth >= len(order) for depth in selected):
        raise ValueError("tap depth is outside the execution schedule")
    history: tuple[Tensor, ...] = ()
    captured: dict[int, Tensor] = {}
    for depth, index in enumerate(order):
        previous = x
        x = _execute(layers[index], x, depth, history, checkpoint)
        if depth in selected:
            captured[depth] = x.detach() if detach_taps else x
        if on_step is not None:
            on_step(depth, x)
        history = (history + (previous,))[-lookahead:] if lookahead else ()
    return x, captured
