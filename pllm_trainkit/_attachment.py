"""Resolve path selections to physical module slots for temporary training wrappers."""

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import TypeVar, cast

from torch import nn

ModuleT = TypeVar("ModuleT", bound=nn.Module)


def selected_slots(
    model: nn.Module,
    kind: type[ModuleT],
    names: tuple[str, ...],
    predicate: Callable[[str, ModuleT], bool] | None,
    *,
    disjoint: bool = False,
) -> list[tuple[nn.Module, str, ModuleT]]:
    """Validate every path before replacing any child on a shared parent."""
    if not names and predicate is None:
        raise ValueError("Specify names or a predicate")
    slots: dict[tuple[int, str], tuple[nn.Module, str, ModuleT]] = {}
    aliases: dict[tuple[int, str], list[str]] = {}
    selected: set[str] = set()
    for path, module in cast(Iterator[tuple[str, nn.Module]], model.named_modules(remove_duplicate=False)):
        if not path or not isinstance(module, kind):
            continue
        parent_path, _, name = path.rpartition(".")
        parent = model.get_submodule(parent_path)
        key = (id(parent), name)
        slots[key] = (parent, name, module)
        aliases.setdefault(key, []).append(path)
        if path in names or name in names or (predicate is not None and predicate(path, module)):
            selected.add(path)
    replacements: list[tuple[nn.Module, str, ModuleT]] = []
    for key, paths in aliases.items():
        if selected.isdisjoint(paths):
            continue
        if not selected.issuperset(paths):
            raise ValueError(f"Select all alias paths for the shared module slot: {', '.join(paths)}")
        replacements.append(slots[key])
    if disjoint and any(path.startswith(ancestor + ".") for path in selected for ancestor in selected):
        raise ValueError("Residual targets must not contain one another")
    return replacements


@contextmanager
def attach_slots(
    model: nn.Module,
    kind: type[ModuleT],
    names: tuple[str, ...],
    predicate: Callable[[str, ModuleT], bool] | None,
    wrap: Callable[[ModuleT], nn.Module],
    empty_message: str,
    *,
    disjoint: bool = False,
) -> Generator[nn.Module, None, None]:
    replacements = selected_slots(model, kind, names, predicate, disjoint=disjoint)
    if not replacements:
        raise ValueError(empty_message)
    try:
        for parent, name, base in replacements:
            setattr(parent, name, wrap(base))
        yield model
    finally:
        for parent, name, base in reversed(replacements):
            setattr(parent, name, base)
