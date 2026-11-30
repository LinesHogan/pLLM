"""Own reversible linear projection wrappers with explicit, immutable bindings.
Read recurrence.py next for checkpointed training loops using these projections.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol, TypeAlias, cast

import torch
from torch import Tensor, nn


class OverlayFunction(Protocol):
    def __call__(self, x: Tensor, weight: Tensor, bias: Tensor | None, state: Mapping[str, Tensor], /) -> Tensor: ...


@dataclass(frozen=True)
class DenseDelta:
    delta: Tensor


@dataclass(frozen=True)
class LowRankAdapter:
    a: Tensor
    b: Tensor
    scale: float = 1.0


@dataclass(frozen=True, init=False)
class CustomOverlay:
    """Return the complete projection through a callable or Function subclass."""

    fn: OverlayFunction
    is_function_class: bool

    def __init__(self, fn: OverlayFunction | type[torch.autograd.Function]) -> None:
        is_cls = isinstance(fn, type)
        callable_fn = cast(OverlayFunction, getattr(fn, "apply")) if is_cls else fn
        object.__setattr__(self, "fn", callable_fn)
        object.__setattr__(self, "is_function_class", is_cls)


OverlayMode: TypeAlias = DenseDelta | LowRankAdapter | CustomOverlay


@dataclass(frozen=True)
class OverlayContext:
    """Bind fast tensors without registering, copying, or detaching their graph."""

    mode: OverlayMode
    state: Mapping[str, Tensor] = field(default_factory=dict[str, Tensor])

    def __post_init__(self) -> None:
        object.__setattr__(self, "state", MappingProxyType(dict(self.state)))


def _project(x: Tensor, matrix: Tensor) -> Tensor:
    match matrix.ndim:
        case 2:
            return x @ matrix
        case 3:
            if x.ndim < 2 or x.shape[0] != matrix.shape[0]:
                raise ValueError("Per-example matrices require x shaped (batch, ..., features) with matching batch")
            return torch.einsum("b...i,bio->b...o", x, matrix)
        case _:
            raise ValueError("Overlay matrices must have rank 2 (shared) or 3 (per-example)")


class ProjectionOverlay(nn.Module):
    """Wrap a linear with a fixed binding; safe to capture directly for replay.

    Fast tensors remain caller-owned: move them explicitly with the input. Compile
    or checkpoint this wrapper directly when replay must outlive attach_overlay.
    """

    def __init__(self, base: nn.Linear, context: OverlayContext | OverlayMode) -> None:
        super().__init__()
        self.base = base
        self.context = context if isinstance(context, OverlayContext) else OverlayContext(context, {})

    def forward(self, x: Tensor) -> Tensor:
        match self.context.mode:
            case DenseDelta(delta):
                if delta.ndim not in (2, 3):
                    raise ValueError("delta must have rank 2 (shared) or 3 (per-example)")
                if delta.shape[-2:] != self.base.weight.shape:
                    raise ValueError("delta trailing dimensions must match the base weight")
                return cast(Tensor, self.base(x)) + _project(x, delta.transpose(-1, -2))
            case LowRankAdapter(a, b, scale):
                if a.ndim not in (2, 3) or b.ndim not in (2, 3):
                    raise ValueError("Adapter matrices must have rank 2 or 3")
                if (a.shape[-2], b.shape[-1]) != (self.base.in_features, self.base.out_features):
                    raise ValueError("Adapter input/output features must match the base projection")
                if a.shape[-1] != b.shape[-2]:
                    raise ValueError("Adapter inner ranks must match")
                return cast(Tensor, self.base(x)) + scale * _project(_project(x, a), b)
            case CustomOverlay(fn, is_function_class):
                if is_function_class and any(value.requires_grad for value in self.context.state.values()):
                    raise ValueError(
                        "CustomOverlay(FunctionSubclass) cannot propagate gradients to tensors inside "
                        "OverlayContext.state because autograd.Function.apply treats dicts as non-tensors; "
                        "wrap it in a callable unpacking state tensors as positional .apply(...) arguments instead"
                    )
                return fn(x, self.base.weight, self.base.bias, dict(self.context.state))


@contextmanager
def attach_overlay(
    model: nn.Module,
    context: OverlayContext | OverlayMode,
    *,
    names: tuple[str, ...] = (),
    predicate: Callable[[str, nn.Linear], bool] | None = None,
) -> Generator[nn.Module, None, None]:
    """Select exact paths or leaf names, or a predicate; restore even on failure.

    Structural attachment needs exclusive access to this model. Keep this scope
    around backward when checkpointing a callable that looks modules up on model.
    Separate ProjectionOverlay instances provide concurrent explicit bindings.
    """
    if not names and predicate is None:
        raise ValueError("Specify names or a predicate")
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for path, module in cast(Iterator[tuple[str, nn.Module]], model.named_modules(remove_duplicate=False)):
        if not path or not isinstance(module, nn.Linear):
            continue
        selected = path in names or path.rsplit(".", 1)[-1] in names
        if predicate is not None:
            selected = selected or predicate(path, module)
        if selected:
            parent_path, _, name = path.rpartition(".")
            replacements.append((model.get_submodule(parent_path), name, module))
    if not replacements:
        raise ValueError("No linear projections matched")
    try:
        for parent, name, base in replacements:
            setattr(parent, name, ProjectionOverlay(base, context))
        yield model
    finally:
        for parent, name, base in reversed(replacements):
            setattr(parent, name, base)
