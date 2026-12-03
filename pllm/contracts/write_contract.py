"""Declare expert write promises and per-field preservation obligations."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial, wraps
from typing import Any, ClassVar, Literal, ParamSpec, TypeVar

from pllm.contracts.tensor_layout import LayoutFieldId

FieldKey = str | int


WriteKind = Literal["in_place", "overwrite", "indexed"]
P = ParamSpec("P")
R = TypeVar("R")


def _is_identifier(name: str) -> bool:
    return isinstance(name, str) and name.isidentifier()  # pyright: ignore[reportUnnecessaryIsInstance]


@dataclass(frozen=True, slots=True)
class OpContract:
    """Expert promise about state writes, not a change to the callable's behavior.

    ``overwrite`` promises to fill the entire field without reading its previous contents.
    A mapping names state fields or their method arguments; omitted fields remain in-place.
    Mappings are frozen as tuples so contracts remain hashable and serializable.
    ``when`` records a boolean argument or predicate name for subsequent gate lowering.
    Indexed writes retain full preservation copies unless the field uses sparse entry storage.
    """

    writes: WriteKind | Mapping[str, WriteKind] | tuple[tuple[str, WriteKind], ...]
    when: str | None = None
    dim: int = 0
    max_writes: int | None = None

    def __post_init__(self) -> None:
        writes = self.writes
        if isinstance(writes, Mapping):
            writes = tuple(writes.items())
            object.__setattr__(self, "writes", writes)
        if isinstance(writes, str):
            modes = (writes,)
        else:
            if not isinstance(writes, tuple) or not writes:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError("op_contract writes must be a mode or a non-empty mapping of field names to modes")
            if any(
                not isinstance(entry, tuple)  # pyright: ignore[reportUnnecessaryIsInstance]
                or len(entry) != 2
                or not _is_identifier(entry[0])
                for entry in writes
            ):
                raise ValueError("op_contract writes mapping keys must be Python field names")
            if len({key for key, _ in writes}) != len(writes):
                raise ValueError("op_contract writes mapping keys must be unique")
            modes = tuple(mode for _, mode in writes)
        if any(mode not in ("in_place", "overwrite", "indexed") for mode in modes):
            raise ValueError("op_contract writes modes must be 'in_place', 'overwrite', or 'indexed'")
        if self.when is not None and not _is_identifier(self.when):
            raise ValueError("op_contract when must be a boolean argument or predicate name, or None")
        if type(self.dim) is not int:
            raise ValueError("op_contract dim must be an integer axis")
        if self.max_writes is not None and (type(self.max_writes) is not int or self.max_writes < 0):
            raise ValueError("op_contract max_writes must be a nonnegative integer or None")
        if "indexed" not in modes and (self.dim != 0 or self.max_writes is not None):
            raise ValueError("op_contract dim and max_writes require writes='indexed' for at least one field")

    def bind(self, fields: Mapping[str, FieldKey], *, resource: str = "") -> WriteContract:
        """Resolve names to layout fields, rejecting misspelled declarations."""
        modes = dict.fromkeys(fields, self.writes) if isinstance(self.writes, str) else dict(self.writes)
        unknown = modes.keys() - fields.keys()
        if unknown:
            raise ValueError(f"op_contract writes names unknown fields: {', '.join(sorted(unknown))}")
        resolved: dict[FieldKey, FieldWriteMode] = dict.fromkeys(fields.values(), IN_PLACE)
        explicit: dict[FieldKey, FieldWriteMode] = {}
        for name, mode in modes.items():
            key = fields[name]
            value = OVERWRITE if mode == "overwrite" else IN_PLACE
            if mode == "indexed":
                value = IndexedSparseWrite(self.dim, self.max_writes)
            if explicit.setdefault(key, value) != value:
                raise ValueError(f"op_contract gives conflicting writes for field {name!r}")
        resolved.update(explicit)
        return WriteContract(tuple(resolved.items()), resource=resource, gate=self.when)


def op_contract(
    *,
    writes: WriteKind | Mapping[str, WriteKind],
    when: str | None = None,
    dim: int = 0,
    max_writes: int | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Declare expert write obligations without tracing or changing execution.

    Only declare overwrite when every touched field is fully replaced. ``when`` is
    metadata, not a Python conditional; decorating a function does not skip its calls.
    """
    contract = OpContract(writes, when, dim, max_writes)

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        if not callable(fn):
            raise ValueError("op_contract must decorate a callable")
        if get_op_contract(fn) is not None:
            raise ValueError("op_contract is already declared on this callable")
        try:
            vars(fn)["__pllm_op_contract__"] = contract
            return fn
        except TypeError:

            @wraps(fn)
            def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
                return fn(*args, **kwargs)

            vars(wrapped)["__pllm_op_contract__"] = contract
            return wrapped

    return decorate


def get_op_contract(fn: Callable[..., Any] | None) -> OpContract | None:
    """Find an attached contract through partials, bound methods and transparent wrappers."""
    seen: set[int] = set()
    current: Callable[..., Any] | None = fn
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        try:
            attrs = vars(current)
        except TypeError:
            attrs = {}
        value = attrs.get("__pllm_op_contract__")
        if isinstance(value, OpContract):
            return value
        if isinstance(current, partial):
            current = current.func
        elif inspect.ismethod(current):
            current = current.__func__
        else:
            wrapped = attrs.get("__wrapped__")
            current = wrapped if callable(wrapped) else None
    return None


def authored_write_contract(
    fn: Callable[..., Any] | None, fields: Mapping[str, FieldKey], *, resource: str = ""
) -> WriteContract | None:
    contract = get_op_contract(fn)
    return None if contract is None else contract.bind(fields, resource=resource)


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
    gate: str | None = None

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
