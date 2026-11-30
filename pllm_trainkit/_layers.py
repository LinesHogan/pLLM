"""Execute explicit depth schedules, immutable history, and gradient-safe taps.
Read surgery.py next for residual attachment and stream shape helpers.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

from torch import Tensor, nn
from torch.utils import checkpoint as checkpoint_utils

_checkpoint = cast(Callable[..., Tensor], getattr(checkpoint_utils, "checkpoint"))


@dataclass(frozen=True)
class KeepGrad:
    """Keep the tap connected to its layer's autograd graph."""


@dataclass(frozen=True)
class Detached:
    """Detach the tap without copying its tensor storage."""


TapPolicy: TypeAlias = KeepGrad | Detached


@dataclass(frozen=True)
class LayerTap:
    """Select an execution depth, independently of the scheduled layer index."""

    depth: int


def _execute(layer: nn.Module, x: Tensor, depth: int, history: tuple[Tensor, ...], checkpoint: bool) -> Tensor:
    def call(value: Tensor, *past: Tensor) -> Tensor:
        return cast(Tensor, layer(value, depth=depth, history=past))

    if not checkpoint:
        return call(x, *history)
    return _checkpoint(call, x, *history, use_reentrant=False)


def run_layers(
    layers: Sequence[nn.Module],
    x: Tensor,
    *,
    schedule: Sequence[int] | None = None,
    lookahead: int = 0,
    checkpoint: bool = False,
    taps: Sequence[LayerTap] = (),
    tap_policy: TapPolicy = KeepGrad(),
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
    selected = {tap.depth for tap in taps}
    if any(depth < 0 or depth >= len(order) for depth in selected):
        raise ValueError("tap depth is outside the execution schedule")
    history: tuple[Tensor, ...] = ()
    captured: dict[int, Tensor] = {}
    for depth, index in enumerate(order):
        previous = x
        x = _execute(layers[index], x, depth, history, checkpoint)
        if depth in selected:
            match tap_policy:
                case KeepGrad():
                    captured[depth] = x
                case Detached():
                    captured[depth] = x.detach()
        if on_step is not None:
            on_step(depth, x)
        history = (history + (previous,))[-lookahead:] if lookahead else ()
    return x, captured
