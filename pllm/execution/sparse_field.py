"""Own entry-addressed field versions and adapt ordinary PyTorch indexed access.

Each live version retains its entry slots. See residual_state for eager CPU
integration."""

from __future__ import annotations

import sys
from math import prod

import torch

from pllm.contracts.tensor_layout import normalize_sparse_dim
from pllm.execution.torch_private import (
    sparse_allocations as sparse_allocations,
    sparse_tensor as sparse_tensor,
    sparse_version as sparse_version,
)


def _int_list(tensor: torch.Tensor) -> list[int]:
    """Read a one-dimensional integer tensor at this eager host boundary."""
    return [int(value) for value in tensor.unbind()]


class SparseFieldVersion:
    """An immutable entry map; release it after its final reader completes."""

    _is_finalizing = staticmethod(sys.is_finalizing)
    released = True

    def __init__(self, pool: SparseFieldPool, slots: torch.Tensor, ownership: tuple[int, ...] | None = None) -> None:
        self.pool = pool
        self._slots = slots
        self._ownership = tuple(_int_list(slots)) if ownership is None else ownership
        pool.retain_slots(self._ownership)
        self.released = False

    def fork(self) -> SparseFieldVersion:
        """Share an immutable map with independent ownership of its entries."""
        self.pool.check_version(self)
        return SparseFieldVersion(self.pool, self._slots, self._ownership)

    @property
    def map_allocation(self) -> tuple[int, int]:
        """Address and byte count of this immutable map, shared by forks."""
        storage = self._slots.untyped_storage()
        return storage.data_ptr(), storage.nbytes()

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
            self.pool.release_slots(self._ownership)
            self.released = True

    def __del__(self) -> None:
        if not self._is_finalizing():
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

    def retain_slots(self, slots: tuple[int, ...]) -> None:
        """Acquire one version reference for each allocated entry slot."""
        for slot in slots:
            self._refs[slot] += 1

    def release_slots(self, slots: tuple[int, ...]) -> None:
        """Drop a version's references and recycle entries with no remaining readers."""
        for slot in slots:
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
        return version.fork()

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
        return version.gather_entries().movedim(0, self.dim).contiguous()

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


class VersionCell:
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
            self._replace_version(self.version.pool.write_dense(self.version, self.dense))
            self.dense_dirty = False
        return self.version

    def _replace_version(self, updated: SparseFieldVersion) -> None:
        self.version.release()
        self.version = updated

    def set_version(self, updated: SparseFieldVersion) -> None:
        self._replace_version(updated)
        if self.dense_escaped and self.dense is not None:
            # Escaped views share `self.dense` storage; update it in place so aliasing holds.
            self.dense.copy_(updated.pool.materialize(updated))
            self.dense_dirty = False
            return
        self.dense = None
        self.dense_dirty = False

    def materialize(self, *, writable: bool = False, escaped: bool = False) -> torch.Tensor:
        if self.dense is None:
            self.dense = self.version.pool.materialize(self.version)
        if writable:
            self.dense_dirty = True
        if escaped:
            self.dense_escaped = True
        return self.dense
