"""Own entry-addressed field versions and adapt ordinary PyTorch indexed access.

Each live version retains its entry slots. See residual_state for eager CPU
integration; CUDA-graph capture continues to use dense pools."""

from __future__ import annotations

from collections.abc import Callable
from math import prod
from typing import Protocol, cast

import torch
from torch.utils._pytree import tree_map

from pllm.contracts.tensor_layout import normalize_sparse_dim


class _IntegerVector(Protocol):
    def tolist(self) -> list[int]: ...


def _int_list(tensor: torch.Tensor) -> list[int]:
    """Read a one-dimensional integer tensor at this eager host boundary."""
    return cast(_IntegerVector, tensor).tolist()


class SparseFieldVersion:
    """An immutable entry map; release it after its final reader completes."""

    def __init__(self, pool: SparseFieldPool, slots: torch.Tensor) -> None:
        self.pool = pool
        self._slots = slots
        self.released = False
        pool.retain_slots(slots)

    @property
    def slots(self) -> torch.Tensor:
        self.pool.check_version(self)
        return self._slots.clone()

    def gather_entries(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read selected entries without cloning the full version map."""
        self.pool.check_version(self)
        slots = self._slots if ids is None else self._slots.index_select(0, ids)
        return self.pool.entries.index_select(0, slots)

    def replace_slots(self, ids: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Build a new entry map while keeping this version immutable."""
        self.pool.check_version(self)
        return self._slots.index_copy(0, ids, slots)

    def release(self) -> None:
        if not self.released:
            self.pool.release_slots(self._slots)
            self.released = True

    def __del__(self) -> None:
        self.release()


class SparseFieldPool:
    """A fixed-capacity flat entry pool with reference-counted slot recycling.

    Slot ownership is managed on the host. CUDA callers must order prior readers
    before releasing versions; this eager allocator cannot run inside CUDA capture.
    Entry counters exclude the int64 version map and initial field ingestion.
    """

    def __init__(self, initial: torch.Tensor, dim: int = 0, *, capacity: int | None = None) -> None:
        normalized = normalize_sparse_dim(dim, initial.ndim)
        assert normalized is not None
        self.dim = normalized
        self.shape = tuple(initial.shape)
        self.count = initial.shape[self.dim]
        self.entry_shape = tuple(initial.movedim(self.dim, 0).shape[1:])
        self.entry_bytes = prod(self.entry_shape) * initial.element_size()
        capacity = max(2 * self.count, 1) if capacity is None else capacity
        if type(capacity) is not int or capacity < self.count:
            raise ValueError("sparse entry pool capacity must hold the initial field")
        self.entries = initial.new_empty((capacity, *self.entry_shape))
        self._refs = [0] * capacity
        self._free = list(range(capacity - 1, -1, -1))
        self.written_entries = 0
        self.written_bytes = 0
        self.dense_fallbacks = 0
        self.materialized_entries = 0
        self._seed: torch.Tensor | None = initial

    def check_version(self, version: SparseFieldVersion) -> None:
        """Reject released versions and versions owned by another pool."""
        if version.pool is not self or version.released:
            raise ValueError("sparse field version belongs to another pool or has been released")

    def retain_slots(self, slots: torch.Tensor) -> None:
        """Acquire one version reference for each allocated entry slot."""
        for slot in _int_list(slots):
            self._refs[slot] += 1

    def release_slots(self, slots: torch.Tensor) -> None:
        """Drop a version's references and recycle entries with no remaining readers."""
        for slot in _int_list(slots):
            self._refs[slot] -= 1
            if self._refs[slot] == 0:
                self._free.append(slot)

    @property
    def copied_entries(self) -> int:
        """Entry values copied into storage; sharing old slot IDs copies no values."""
        return self.written_entries

    @property
    def copied_bytes(self) -> int:
        return self.written_bytes

    @property
    def free_count(self) -> int:
        return len(self._free)

    def _allocate(self, count: int) -> torch.Tensor:
        if count > len(self._free):
            raise RuntimeError("sparse entry pool is full; release completed versions or increase capacity")
        return torch.tensor([self._free.pop() for _ in range(count)], dtype=torch.int64, device=self.entries.device)

    def initial_version(self) -> SparseFieldVersion:
        """Ingest the initial field once; subsequent roots should fork its entry map."""
        if self._seed is None:
            raise ValueError("initial sparse field version has already been created")
        slots = self._allocate(self.count)
        self.entries.index_copy_(0, slots, self._seed.movedim(self.dim, 0))
        self._seed = None
        return SparseFieldVersion(self, slots)

    def fork(self, version: SparseFieldVersion) -> SparseFieldVersion:
        self.check_version(version)
        return SparseFieldVersion(self, version.slots)

    def normalize_ids(self, ids: torch.Tensor, *, negative: bool = False) -> torch.Tensor:
        """Validate entry indices and optionally resolve Python-style negative indices."""
        if ids.dtype not in (torch.int32, torch.int64) or ids.ndim != 1:
            raise ValueError("entry ids must be a one-dimensional integer tensor")
        ids = ids.to(device=self.entries.device, dtype=torch.int64)
        if negative:
            ids = torch.where(ids < 0, ids + self.count, ids)
        if bool(((ids < 0) | (ids >= self.count)).any()):
            raise IndexError("sparse field entry index is out of range")
        return ids

    def read_entries(self, version: SparseFieldVersion, ids: torch.Tensor) -> torch.Tensor:
        """Gather only requested entries, with the entry axis first."""
        self.check_version(version)
        return version.gather_entries(self.normalize_ids(ids))

    def materialize(self, version: SparseFieldVersion) -> torch.Tensor:
        self.check_version(version)
        self.materialized_entries += self.count
        return version.gather_entries().movedim(0, self.dim)

    def write_entries(
        self, version: SparseFieldVersion, dirty_ids: torch.Tensor, new_entries: torch.Tensor
    ) -> SparseFieldVersion:
        """Replace unique entries; repeated ids take their last supplied value."""
        self.check_version(version)
        ids = self.normalize_ids(dirty_ids)
        if tuple(new_entries.shape) != (len(ids), *self.entry_shape) or new_entries.dtype != self.entries.dtype:
            raise ValueError("new entries must match the selected entry count, entry shape and field dtype")
        if new_entries.device != self.entries.device:
            raise ValueError("new entries must be on the field device")
        last = {index: position for position, index in enumerate(_int_list(ids))}
        unique = torch.tensor(list(last), device=ids.device, dtype=torch.int64)
        positions = torch.tensor(list(last.values()), device=ids.device, dtype=torch.int64)
        slots = self._allocate(len(last))
        self.entries.index_copy_(0, slots, new_entries.index_select(0, positions))
        mapping = version.replace_slots(unique, slots)
        self.written_entries += len(last)
        self.written_bytes += len(last) * self.entry_bytes
        return SparseFieldVersion(self, mapping)

    def write_dense(self, version: SparseFieldVersion, full_tensor: torch.Tensor) -> SparseFieldVersion:
        """Preserve prior snapshots while replacing every entry."""
        if tuple(full_tensor.shape) != self.shape:
            raise ValueError("dense sparse-field replacement must preserve the field shape")
        updated = self.write_entries(
            version, torch.arange(self.count, device=self.entries.device), full_tensor.movedim(self.dim, 0)
        )
        self.dense_fallbacks += 1
        return updated


class _VersionCell:
    """Shared mutable handle so alias views observe and propagate writes consistently."""

    __slots__ = ("version", "dense", "dense_dirty", "dense_escaped")

    def __init__(self, version: SparseFieldVersion) -> None:
        self.version = version
        self.dense: torch.Tensor | None = None
        self.dense_dirty = False
        self.dense_escaped = False

    @property
    def pool(self) -> SparseFieldPool:
        return self.version.pool

    def sync(self) -> SparseFieldVersion:
        """Commit pending dense-view edits back into the entry pool.

        Once a writable dense view escapes `__torch_dispatch__`, it shares storage with
        `self.dense` without sharing an autograd version counter, so `self.dense` remains
        authoritative until replaced.
        """
        if self.dense is not None and (self.dense_dirty or self.dense_escaped):
            self.version = self.version.pool.write_dense(self.version, self.dense)
            self.dense_dirty = False
        return self.version

    def set_version(self, updated: SparseFieldVersion) -> None:
        self.version = updated
        self.dense = None
        self.dense_dirty = False
        self.dense_escaped = False

    def materialize(self, *, writable: bool = False, escaped: bool = False) -> torch.Tensor:
        if self.dense is None:
            self.dense = self.version.pool.materialize(self.version)
        if writable:
            self.dense_dirty = True
        if escaped:
            self.dense_escaped = True
        return self.dense


def sparse_tensor(version: SparseFieldVersion) -> torch.Tensor:
    """Borrow a version through the tensor protocol used by authored methods."""
    return _SparseFieldTensor(version)


def _is_full_slice(args: tuple[object, ...], shape: tuple[int, ...]) -> bool:
    axis = cast(int, args[1]) if len(args) > 1 else 0
    start = args[2] if len(args) > 2 else 0
    end = cast(int, args[3]) if len(args) > 3 else shape[axis]
    stride = args[4] if len(args) > 4 else 1
    return start == 0 and end >= shape[axis] and stride == 1


def _single_axis_ids(indices: object, dim: int) -> torch.Tensor | None:
    if not isinstance(indices, (tuple, list)):
        return None
    items = cast(tuple[object, ...] | list[object], indices)
    if len(items) != dim + 1 or any(index is not None for index in items[:-1]):
        return None
    ids = items[-1]
    if isinstance(ids, torch.Tensor) and ids.ndim == 1 and ids.dtype in (torch.int32, torch.int64):
        return ids
    return None


def _is_view_op(schema: torch.FunctionSchema) -> bool:
    return bool(schema.is_mutable) or any(ret.alias_info is not None for ret in schema.returns)


class _SparseFieldTensor(torch.Tensor):
    """Internal tensor adapter; unsupported operators receive a safe dense value."""

    cell: _VersionCell

    @staticmethod
    def __new__(
        cls: type[_SparseFieldTensor], version: SparseFieldVersion, cell: _VersionCell | None = None
    ) -> _SparseFieldTensor:
        pool = version.pool
        return torch.Tensor._make_wrapper_subclass(
            cls, pool.shape, dtype=pool.entries.dtype, device=pool.entries.device, requires_grad=False
        )

    def __init__(self, version: SparseFieldVersion, cell: _VersionCell | None = None) -> None:
        self.cell = _VersionCell(version) if cell is None else cell

    @property
    def version(self) -> SparseFieldVersion:
        return self.cell.sync()

    @classmethod
    def _from_cell(cls, cell: _VersionCell) -> _SparseFieldTensor:
        return cls(cell.version, cell)

    @classmethod
    def _try_alias_or_clone(
        cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...]
    ) -> _SparseFieldTensor | None:
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return cls._from_cell(value.cell)
        if func == torch.ops.aten.clone.default:
            return cls(value.cell.pool.fork(value.cell.sync()))
        if func == torch.ops.aten.slice.Tensor and _is_full_slice(args, tuple(value.shape)):
            return cls._from_cell(value.cell)
        return None

    @classmethod
    def _try_sparse_read(cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...]) -> torch.Tensor | None:
        pool = value.cell.pool
        if func == torch.ops.aten.index_select.default and cast(int, args[1]) % value.ndim == pool.dim:
            return pool.read_entries(value.cell.sync(), cast(torch.Tensor, args[2])).movedim(0, pool.dim)
        if func == torch.ops.aten.index.Tensor:
            ids = _single_axis_ids(args[1], pool.dim)
            if ids is not None:
                return pool.read_entries(value.cell.sync(), pool.normalize_ids(ids, negative=True)).movedim(0, pool.dim)
        return None

    @classmethod
    def _try_sparse_write(
        cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> _SparseFieldTensor | None:
        pool = value.cell.pool
        if func in (torch.ops.aten.index_copy.default, torch.ops.aten.index_copy_.default):
            if cast(int, args[1]) % value.ndim != pool.dim:
                return None
            ids, source = cast(torch.Tensor, args[2]), cast(torch.Tensor, args[3])
            updated = pool.write_entries(value.cell.sync(), ids, source.movedim(pool.dim, 0))
            if func == torch.ops.aten.index_copy_.default:
                value.cell.set_version(updated)
                return value
            return cls(updated)
        if func in (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default):
            indices, source = args[1], cast(torch.Tensor, args[2])
            accumulate = args[3] if len(args) > 3 else kwargs.get("accumulate", False)
            ids = None if accumulate else _single_axis_ids(indices, pool.dim)
            if ids is None:
                return None
            ids = pool.normalize_ids(ids, negative=True)
            shape = list(pool.shape)
            shape[pool.dim] = len(ids)
            entries = source.expand(shape).movedim(pool.dim, 0)
            updated = pool.write_entries(value.cell.sync(), ids, entries)
            if func == torch.ops.aten.index_put_.default:
                value.cell.set_version(updated)
                return value
            return cls(updated)
        return None

    @classmethod
    def _try_copy(cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...]) -> _SparseFieldTensor | None:
        if func != torch.ops.aten.copy_.default:
            return None
        pool = value.cell.pool
        source = args[1]
        if isinstance(source, cls) and source.cell.pool is pool:
            value.cell.set_version(pool.fork(source.cell.sync()))
        else:
            dense = cast(torch.Tensor, _dense(source)).expand(pool.shape).to(pool.entries.dtype)
            value.cell.set_version(pool.write_dense(value.cell.sync(), dense))
        return value

    @classmethod
    def __torch_dispatch__(
        cls,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        value = args[0] if args else None
        if isinstance(value, cls):
            for handler in (
                lambda: cls._try_alias_or_clone(func, value, args),
                lambda: cls._try_sparse_read(func, value, args),
                lambda: cls._try_sparse_write(func, value, args, kwargs),
                lambda: cls._try_copy(func, value, args),
            ):
                handled = handler()
                if handled is not None:
                    return handled
            # Unsupported views promote the shared cell to dense so mutations through the view persist.
            schema: torch.FunctionSchema | None = getattr(func, "_schema", None)
            if schema is not None and _is_view_op(schema):
                dense_receiver = value.cell.materialize(writable=True, escaped=not schema.is_mutable)
                dense_args = (dense_receiver, *tree_map(_dense, args[1:]))
                result = func(*dense_args, **tree_map(_dense, kwargs))
                if schema.is_mutable:
                    value.cell.sync()
                    return value
                return result
        dense_args = tree_map(_dense, args)
        return func(*dense_args, **tree_map(_dense, kwargs))


def _dense(value: object) -> object:
    if not isinstance(value, _SparseFieldTensor):
        return value
    if (value.cell.dense_dirty or value.cell.dense_escaped) and value.cell.dense is not None:
        return value.cell.dense
    return value.cell.materialize()


def sparse_version(value: torch.Tensor) -> SparseFieldVersion | None:
    """Inspect executor storage without adding an author-facing container API."""
    return value.cell.sync() if isinstance(value, _SparseFieldTensor) else None
