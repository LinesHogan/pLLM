"""Optimizer and state-field authoring values (pllm.SGD, pllm.Field) and the layouts they declare."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

import torch

from pllm.contracts.parameter_overlay import (
    ParameterOverlayOperator,
    ProjectionDelta,
    ProjectionShape,
)
from pllm.contracts.tensor_layout import TensorDType, normalize_sparse_dim
from pllm.execution.declaration import Dimensions, FieldShard, LayoutField
from pllm.execution.parameter_projection import ProjectionOp, WeightSpecs


@dataclass(frozen=True)
class SGD:
    lr: float

    def __post_init__(self) -> None:
        if not isfinite(self.lr) or self.lr <= 0:
            raise ValueError("SGD requires a positive finite learning rate")


@dataclass(frozen=True)
class Field:
    """A state field with an explicit dtype, or a shape computed from a projection's (in_features, out_features);
    a field read by an adapter gets one copy per target projection. Without a dtype it takes its state's dtype=;
    with neither, storage follows the declared role: accumulators use FP32, other fields use model precision."""

    shape: tuple[int, ...] | Callable[[int, int], tuple[int, ...]]
    dtype: torch.dtype | Literal["auto"] = "auto"
    sparse_dim: int | None = None
    dense: bool = False

    def __post_init__(self) -> None:
        if self.dense and self.sparse_dim is not None:
            raise ValueError("cannot specify both sparse_dim and dense=True")
        if not callable(self.shape):
            object.__setattr__(self, "sparse_dim", normalize_sparse_dim(self.sparse_dim, len(self.shape)))

    @property
    def storage_hint(self) -> Literal["dense", "auto"] | int:
        return self.sparse_dim if self.sparse_dim is not None else "dense" if self.dense else "auto"

    def size(self, in_features: int, out_features: int) -> tuple[int, ...]:
        """The shape for one target projection's widths, or for the hidden width outside adapters."""
        shape = self.shape(in_features, out_features) if callable(self.shape) else self.shape
        normalize_sparse_dim(self.sparse_dim, len(shape))
        return shape

    def at_projection(self, projection: ProjectionShape) -> Field:
        """Bind a field before computing its global and rank-local storage."""
        return self


@dataclass(frozen=True)
class TargetRows(Field):
    """Pending target rows append their projection's target width at layout binding."""

    shape: tuple[int, ...]

    def at_projection(self, projection: ProjectionShape) -> Field:
        """Keep target rows replicated when column output rows are partitioned."""
        return Field((*self.shape, projection.target_size), self.dtype, self.sparse_dim, self.dense)


def _storage_hint(field: Field, shape: tuple[int, ...]) -> Literal["auto", "dense"] | int:
    hint = field.storage_hint
    return hint % len(shape) if isinstance(hint, int) else hint


def layout_field(name: str, field: Field, dimensions: Dimensions, dtype: TensorDType) -> LayoutField:
    """Resolve a projection-sized field with the storage dtype chosen by authoring."""
    shape = field.size(dimensions.hidden_size, dimensions.hidden_size)
    return LayoutField(
        name,
        shape,
        dtype,
        8 if dtype is TensorDType.INT64 else 16,
        storage_hint=_storage_hint(field, shape),
    )


def overlay_fields(
    fields: Mapping[str, Field],
    effect: ProjectionDelta,
    dimensions: Dimensions,
    dtype: Callable[[str, Field], TensorDType],
    *,
    layer_bank: bool = False,
) -> tuple[LayoutField, ...]:
    """One copy of the fields per overlay target, laid out target by target and shaped by that target."""
    applied = effect.applied_fields
    op = ProjectionOp.resolve(effect.operator, effect.custom_operator)
    expected_arity = op.arity(len(applied))
    if (
        not effect.targets
        or tuple(sorted(set(effect.targets))) != effect.targets
        or not applied
        or len(applied) != expected_arity
        or len(set(applied)) != expected_arity
        or any(key not in fields for key in applied)
        or not isfinite(effect.scale)
    ):
        raise ValueError("an adapter needs sorted unique targets, the fields its operator applies and a finite scale")
    projections = dimensions.projections(effect.targets)
    leaders = _validate_shared_fields(effect, fields, projections)
    if dimensions.tensor_parallel_size > 1 and not op.supports_tp:
        raise ValueError(
            "per_head adapters need tensor_parallel_size=1; use dense or low_rank deltas under TP"
            if op.kind is ParameterOverlayOperator.HEAD_ADD
            else "custom projection operators need tensor_parallel_size=1; use dense or low_rank deltas under TP"
        )
    validated: set[tuple[int, int, WeightSpecs]] = set()
    result: list[LayoutField] = []
    for index, projection in enumerate(projections):
        target_fields: dict[str, LayoutField] = {}
        for key, field in fields.items():
            name = effect.target_field_name(key, index, layer_bank=layer_bank, leaders=leaders)
            resolved = overlay_field(name, field, projection, dimensions.tensor_parallel_size, dtype(name, field))
            target_fields[key] = resolved
            if (key, index) not in leaders:
                result.append(resolved)
        weights = tuple(target_fields[key] for key in applied)
        global_specs = tuple((f.shape if f.shard is None else f.shard.shape, f.dtype) for f in weights)
        signature = (*projection.global_shape, global_specs)
        if signature not in validated:
            op.validate_target(
                *projection.global_shape,
                dimensions.dtype,
                global_specs,
                f"{projection.target.name} of layer {projection.target.layer}",
            )
            validated.add(signature)
        if dimensions.tensor_parallel_size > 1:
            op.validate_target(
                projection.input_size,
                projection.output_size,
                dimensions.dtype,
                tuple((f.shape, f.dtype) for f in weights),
                "rank-local projection",
            )
    return tuple(result)


def _validate_shared_fields(
    effect: ProjectionDelta,
    fields: Mapping[str, Field],
    projections: tuple[ProjectionShape, ...],
) -> dict[tuple[str, int], int]:
    """Validate per-field layer sharing groups and return (field, follower_index) -> leader_index."""
    if not effect.share:
        return {}
    if effect.route is not None:
        raise ValueError("Adapter(share=...) cannot be combined with LayerRoute.adapter")
    by_target = {projection.target: projection for projection in projections}
    for field_name, groups in effect.share:
        if field_name not in fields:
            raise ValueError(f"Adapter(share=...): {field_name!r} is not a field of state {effect.state!r}")
        for group in groups:
            leader_layer = group[0]
            for follower_layer in group[1:]:
                for projection in projections:
                    if projection.target.layer != follower_layer:
                        continue
                    leader_target = replace(projection.target, layer=leader_layer)
                    if (leader_proj := by_target.get(leader_target)) is None:
                        raise ValueError(
                            f"Adapter(share[{field_name!r}]): follower target {projection.target} has no matching "
                            f"leader target {leader_target} in Adapter.targets"
                        )
                    if replace(projection, target=leader_target) != leader_proj:
                        raise ValueError(
                            f"Adapter(share[{field_name!r}]): {projection.target} and {leader_target} have different "
                            "projection shapes and cannot share a field"
                        )
    return effect.shared_leader_index()


def routed_overlay_fields(
    fields: Mapping[str, Field],
    effect: ProjectionDelta,
    dimensions: Dimensions,
    dtype: Callable[[str, Field], TensorDType],
    *,
    layer_bank: bool,
) -> tuple[LayoutField, ...]:
    """Validate projection homogeneity across `effect.route.over` and allocate single-slot or per-layer fields."""
    assert effect.route is not None
    projections = dimensions.projections(effect.targets)
    by_name: dict[str, list[ProjectionShape]] = {}
    for projection in projections:
        by_name.setdefault(projection.target.name, []).append(projection)
    for name, group in by_name.items():
        first = group[0]
        if any(
            (item.input_size, item.output_size, item.input_partitions, item.output_partitions)
            != (first.input_size, first.output_size, first.input_partitions, first.output_partitions)
            for item in group[1:]
        ):
            raise ValueError(
                f"LayerRoute.adapter: {name} does not have identical shapes across over={effect.route.over}"
            )
    if layer_bank:
        return overlay_fields(fields, effect, dimensions, dtype, layer_bank=True)
    # Single-slot O(1) mode: allocate one set of parameter fields per target projection name (using the first layer).
    representatives = replace(effect, targets=tuple(by_name[name][0].target for name in effect.target_names))
    return overlay_fields(fields, representatives, dimensions, dtype)


def overlay_field(name: str, field: Field, projection: ProjectionShape, size: int, dtype: TensorDType) -> LayoutField:
    """Partition the projection's feature axis; constant-sized fields remain replicated."""
    field = field.at_projection(projection)
    shape = field.size(*projection.global_shape)
    local = shape if projection.partitions == 1 else field.size(projection.input_size, projection.output_size)
    axes = tuple(i for i, (whole, part) in enumerate(zip(shape, local, strict=True)) if whole != part)
    shard = None
    if axes:
        if len(axes) != 1 or shape[axes[0]] != local[axes[0]] * projection.partitions:
            raise ValueError(f"{name}: TP fields must partition one feature axis evenly; use tensor_parallel_size=1")
        shard = FieldShard(shape, axes[0], size // projection.partitions)
    return LayoutField(name, local, dtype, 8 if dtype is TensorDType.INT64 else 16, shard, _storage_hint(field, local))
