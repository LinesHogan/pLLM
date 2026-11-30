"""Describe state shapes and whole-program access facts before allocating storage.

These immutable records contain declarations and analysis evidence, never runtime pools.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Literal

from pllm.contracts.semantic_graph import StateResource
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType
from pllm.contracts.write_contract import FieldWriteMode


@dataclass(frozen=True, slots=True)
class LogicalFieldSpec:
    field_id: LayoutFieldId
    name: str
    shape: tuple[int, ...]
    dtype: TensorDType
    alignment_bytes: int
    shard: tuple[int, ...] | None
    storage_hint: Literal["auto", "dense"] | int


@dataclass(frozen=True, slots=True)
class LogicalStateSchema:
    resource: StateResource
    fields: tuple[LogicalFieldSpec, ...]

    def field(self, field_id: LayoutFieldId) -> LogicalFieldSpec:
        return next(field for field in self.fields if field.field_id == field_id)

    def by_name(self, name: str) -> LogicalFieldSpec:
        return next(field for field in self.fields if field.name == name)

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(field.shape for field in self.fields)

    @property
    def dtypes(self) -> tuple[TensorDType, ...]:
        return tuple(field.dtype for field in self.fields)

    def field_bytes(self, field_id: LayoutFieldId) -> int:
        field = self.field(field_id)
        return prod(field.shape) * field.dtype.itemsize


@dataclass(frozen=True, slots=True)
class FieldAccessSummary:
    resource: str
    field_id: LayoutFieldId
    field_name: str
    writers: tuple[str, ...]
    write_modes: tuple[FieldWriteMode, ...]
    dense_read: bool
    tp_sharded_axes: tuple[int, ...]
    packed_optimizer: bool


LayoutDecisionOrigin = Literal["explicit", "inferred", "dense_default", "dense_forced", "blocked_fallback"]


@dataclass(frozen=True, slots=True)
class FieldStorageDecision:
    resource: str
    field_id: LayoutFieldId
    field_name: str
    explicit_sparse_dim: int | None
    resolved_sparse_dim: int | None
    origin: LayoutDecisionOrigin
    reason: str
    inferred_mode: FieldWriteMode | None
