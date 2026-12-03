"""Per-field writes and preservation policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import ClassVar

from pllm.contracts.tensor_layout import LayoutFieldId

FieldKey = str | int


@dataclass(frozen=True, slots=True)
class InPlaceWrite:
    requires_pre_copy: ClassVar[bool] = True


@dataclass(frozen=True, slots=True)
class OverwriteWrite:
    requires_pre_copy: ClassVar[bool] = False


@dataclass(frozen=True, slots=True)
class PrefixAppendWrite:
    length_field: FieldKey
    capacity: int
    requires_pre_copy: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError("prefix append capacity must be positive")


@dataclass(frozen=True, slots=True)
class IndexedSparseWrite:
    dim: int = 0
    max_writes: int | None = None
    requires_pre_copy: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if type(self.dim) is not int:
            raise ValueError("indexed sparse dim must be an integer axis")
        if self.max_writes is not None and (type(self.max_writes) is not int or self.max_writes < 0):
            raise ValueError("indexed sparse max_writes must be a nonnegative integer or None")


FieldWriteMode = InPlaceWrite | OverwriteWrite | PrefixAppendWrite | IndexedSparseWrite
IN_PLACE = InPlaceWrite()
OVERWRITE = OverwriteWrite()
PREFIX_APPEND = PrefixAppendWrite
INDEXED_SPARSE = IndexedSparseWrite


@dataclass(frozen=True, slots=True)
class CopyAll:
    """Preserve all selected fields before writing."""


@dataclass(frozen=True, slots=True)
class CopyOnly:
    fields: tuple[LayoutFieldId, ...]


@dataclass(frozen=True, slots=True)
class DeferCopies:
    """Let the split-slot writer claim destinations before inheritance."""


CopyPolicy = CopyAll | CopyOnly | DeferCopies


@dataclass(frozen=True, slots=True)
class WriteContract:
    """Written fields only; omitted/unknown modes default to full COW, never to overwrite.

    Names describe authored updates; lowering remaps both fields and length dependencies to layout IDs.
    Deferral requires a split-slot executor that claims every destination it overwrites. Unclaimed
    destinations still inherit their source at publication. PREFIX_APPEND additionally requires
    generation-guarded dirty bounds and the declared tail-zeroing policy.
    """

    fields: tuple[tuple[FieldKey, FieldWriteMode], ...] = ()
    # Bound contracts identify their resource; authored name contracts leave it empty.
    resource: str = ""

    def __post_init__(self) -> None:
        if len({key for key, _ in self.fields}) != len(self.fields):
            raise ValueError("write contract fields must be unique")

    def mode(self, field: FieldKey) -> FieldWriteMode:
        return next((mode for key, mode in self.fields if key == field), IN_PLACE)

    @property
    def copy_policy(self) -> CopyPolicy:
        return (
            DeferCopies() if self.fields and all(not mode.requires_pre_copy for _, mode in self.fields) else CopyAll()
        )

    @property
    def prefix_appends(self) -> tuple[tuple[FieldKey, PrefixAppendWrite], ...]:
        return tuple((key, mode) for key, mode in self.fields if isinstance(mode, PrefixAppendWrite))

    def remap(self, field: Callable[[FieldKey], FieldKey]) -> WriteContract:
        fields = tuple(
            (
                field(key),
                replace(mode, length_field=field(mode.length_field)) if isinstance(mode, PrefixAppendWrite) else mode,
            )
            for key, mode in self.fields
        )
        return replace(self, fields=fields)
