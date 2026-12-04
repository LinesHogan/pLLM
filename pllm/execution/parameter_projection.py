"""Overlay arithmetic shared by training and inference, custom operator checks and pinned projection gathers."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import partial
from hashlib import sha256

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.parameter_overlay import ParameterOverlayFieldBinding, ParameterOverlayOperator
from pllm.contracts.tensor_layout import TensorDType
from pllm.execution.method_dependencies import callable_fingerprint, check_dependencies
from pllm.execution.torch_private import (
    CustomOpDef,
    CustomOpTrace,
    custom_op,
    disable_current_modes,
    fixed_shapes,
    measure,
)
from pllm.kernels.head_overlay import head_correction

ROWS_PER_BLOCK = 32


def is_static_instance(
    binding: ParameterOverlayFieldBinding,
    *,
    pinned: bool,
    updates_in_forward: bool,
    overlay_phases: tuple[HiddenPhase, ...],
    static_instances: Collection[str],
) -> bool:
    """Whether an overlay binding reads a frozen InstanceState directly without per-step tables or gathers."""
    return (
        pinned
        and not updates_in_forward
        and not overlay_phases
        and binding.route is None
        and binding.resource in static_instances
    )


def custom_operator_id(function: Callable[..., torch.Tensor]) -> str:
    """Stable identifier for a custom projection operator callable, folded into graph cache keys."""
    if isinstance(function, CustomOpDef):
        op = custom_op(function)
        assert op is not None
        payload = f"custom_op:{op.name}:{op.schema}"
    else:
        payload = callable_fingerprint(function)
    return sha256(payload.encode("utf-8")).hexdigest()[:24]


def validate_custom_projection_operator(
    function: Callable[..., torch.Tensor],
    inputs: int,
    outputs: int,
    hidden_dtype: TensorDType,
    weight_specs: tuple[tuple[tuple[int, ...], TensorDType], ...],
    projection: str,
) -> None:
    """Check dependencies, mutates_args=(), meta shape/dtype/device and 0 host syncs on a custom operator."""
    if isinstance(function, CustomOpDef):
        # Validates mutates_args=() and register_fake.
        custom_op(function)
    else:
        check_dependencies(function)
    rows = 2
    with (
        disable_current_modes(),
        torch.inference_mode(False),
        FakeTensorMode(),
        fixed_shapes(),
        CustomOpTrace() as trace,
    ):
        hidden = torch.empty((rows, inputs), dtype=hidden_dtype.torch, device="meta")
        weights = tuple(torch.empty(shape, dtype=dtype.torch, device="meta") for shape, dtype in weight_specs)
        result = function(hidden, *weights)
    for definition, _, _ in trace.calls:
        custom_op(definition)
    if not isinstance(result, torch.Tensor):
        raise ValueError(
            f"custom projection operator for {projection} must return a torch.Tensor shaped [{rows}, {outputs}]; "
            f"got {type(result).__name__}"
        )
    if tuple(result.shape) != (rows, outputs):
        raise ValueError(
            f"custom projection operator for {projection} must return shape ({rows}, {outputs}); "
            f"got {tuple(result.shape)}"
        )
    if result.dtype not in (hidden_dtype.torch, torch.float32):
        raise ValueError(
            f"custom projection operator for {projection} must return {hidden_dtype.torch} or torch.float32; "
            f"got {result.dtype}"
        )
    if result.device != hidden.device:
        raise ValueError(
            f"custom projection operator for {projection} must return a tensor on the input device; got {result.device}"
        )


WeightSpecs = tuple[tuple[tuple[int, ...], TensorDType], ...]


@dataclass(frozen=True, slots=True)
class ProjectionOp:
    """Executable projection semantics, resolved locally from the portable binding."""

    kind: ParameterOverlayOperator
    custom: Callable[..., torch.Tensor] | None = None
    operator_id: str = ""

    @classmethod
    def resolve(
        cls, operator: ParameterOverlayOperator, custom: Callable[..., torch.Tensor] | None = None
    ) -> ProjectionOp:
        if (operator is ParameterOverlayOperator.CUSTOM) != (custom is not None):
            raise ValueError("a custom projection operator requires its callable")
        return cls(operator, custom, custom_operator_id(custom) if custom is not None else "")

    @classmethod
    def from_binding(
        cls, binding: ParameterOverlayFieldBinding, operators: Mapping[str, Callable[..., torch.Tensor]]
    ) -> ProjectionOp:
        custom = operators[binding.operator_id] if binding.operator is ParameterOverlayOperator.CUSTOM else None
        return cls(binding.operator, custom, binding.operator_id)

    def arity(self, applied_count: int) -> int:
        if self.kind is ParameterOverlayOperator.CUSTOM:
            return max(1, applied_count)
        return 2 if self.kind is ParameterOverlayOperator.LOW_RANK_ADD else 1

    @property
    def supports_tp(self) -> bool:
        return self.kind in (ParameterOverlayOperator.DENSE_ADD, ParameterOverlayOperator.LOW_RANK_ADD)

    def validate_target(
        self, inputs: int, outputs: int, model_dtype: TensorDType, weight_specs: WeightSpecs, projection: str
    ) -> None:
        shapes = tuple(shape for shape, _ in weight_specs)
        match self.kind:
            case ParameterOverlayOperator.CUSTOM:
                assert self.custom is not None
                validate_custom_projection_operator(self.custom, inputs, outputs, model_dtype, weight_specs, projection)
                return
            case ParameterOverlayOperator.DENSE_ADD:
                rule, valid = "(outputs, inputs)", shapes == ((outputs, inputs),)
            case ParameterOverlayOperator.LOW_RANK_ADD:
                rank = shapes[0][0] if shapes and shapes[0] else 0
                rule, valid = (
                    "(rank, inputs) and (outputs, rank)",
                    rank > 0 and shapes == ((rank, inputs), (outputs, rank)),
                )
            case ParameterOverlayOperator.HEAD_ADD:
                shape = shapes[0] if len(shapes) == 1 else ()
                rule = "(heads, width, width) with heads * width == inputs == outputs"
                valid = (
                    len(shape) == 3
                    and shape[0] > 0
                    and shape[1] == shape[2]
                    and shape[0] * shape[1] == inputs == outputs
                )
        if not valid:
            raise ValueError(
                f"fields must be shaped {rule} for the {projection} (in_features={inputs}, out_features={outputs}); got {shapes}"
            )
        allowed = (model_dtype, TensorDType.FLOAT32, TensorDType.FLOAT64)
        if any(dtype not in allowed for _, dtype in weight_specs):
            raise ValueError(
                f"fields for {projection} must hold one of {allowed} for {self.kind}; set dtype=torch.float32"
            )

    def apply(self, hidden: torch.Tensor, weights: tuple[torch.Tensor, ...], *, batched: bool = False) -> torch.Tensor:
        if self.kind is ParameterOverlayOperator.HEAD_ADD:
            return head_correction(hidden, weights[0])
        if self.kind is ParameterOverlayOperator.CUSTOM:
            assert self.custom is not None
            if batched:
                return torch.vmap(self.custom)(hidden, *weights)
            return self.custom(hidden, *weights)
        multiply = torch.bmm if batched else torch.matmul
        result = multiply(hidden, weights[0].to(hidden.dtype).transpose(-1, -2))
        if self.kind is ParameterOverlayOperator.LOW_RANK_ADD:
            result = multiply(result, weights[1].to(hidden.dtype).transpose(-1, -2))
        return result

    def add_into(
        self, hidden: torch.Tensor, weights: tuple[torch.Tensor, ...], target: torch.Tensor, *, scale: float
    ) -> None:
        if (
            self.kind in (ParameterOverlayOperator.DENSE_ADD, ParameterOverlayOperator.LOW_RANK_ADD)
            and target.dtype == hidden.dtype
        ):
            if self.kind is ParameterOverlayOperator.LOW_RANK_ADD:
                hidden = torch.matmul(hidden, weights[0].to(hidden.dtype).transpose(-1, -2))
            target.addmm_(hidden, weights[-1].to(hidden.dtype).transpose(-1, -2), alpha=scale)
        else:
            result = self.apply(hidden, weights)
            scaled = result if scale == 1.0 else result * scale
            target.add_(scaled.to(target.dtype))


def parameter_correction(
    hidden: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    operator: ParameterOverlayOperator,
    *,
    batched: bool = False,
    custom_operator: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply one operator while retaining each caller's GEMM or block BMM geometry."""
    return ProjectionOp(operator, custom_operator).apply(hidden, weights, batched=batched)


def uses_pinned_projection(*, in_forward: bool, graphs: bool) -> bool:
    """Ordinary overlays use pinned reads except during eager in-forward training."""
    return graphs or not in_forward


def projection_block_rows(rows: int, requests: int) -> int:
    """Uniform decode uses one row per matrix; prefill amortizes each field gather."""
    return 1 if rows <= requests else ROWS_PER_BLOCK


def projection_blocks(rows: int, requests: int) -> int:
    """Bound row blocks including each request's partially filled last block."""
    return min(rows, (rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK + requests - 1)


def projection_read(
    hidden: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
    owners: torch.Tensor,
    *pools: torch.Tensor,
    op: ProjectionOp,
) -> tuple[torch.Tensor, ...]:
    """Gather bounded blocks; each block reads one pinned matrix or factor pair."""
    blocks, count = rows.shape
    inputs = hidden.index_select(0, rows.flatten()).view(blocks, count, hidden.shape[-1])
    weights = tuple(pool.index_select(0, slots[:, index]) for index, pool in enumerate(pools))
    result = op.apply(inputs, weights, batched=True).flatten(0, 1)
    return (result.index_select(0, owners.clamp_min(0)).masked_fill((owners < 0)[:, None], 0),)


_WorkspaceSpec = tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]


def _workspace_spec(value: torch.Tensor) -> _WorkspaceSpec:
    return value.shape, value.stride(), value.dtype, value.device


def _check_workspace_budget(
    specs: tuple[_WorkspaceSpec, ...],
    run: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
    budget: int,
    *,
    blas_workspace_bytes: int,
) -> int:
    with disable_current_modes(), torch.inference_mode(False), FakeTensorMode():
        samples = tuple(
            torch.empty_strided(shape, stride, dtype=dtype, device=device) for shape, stride, dtype, device in specs
        )
        usage = measure(lambda: run(*samples))
    if usage.workspace + blas_workspace_bytes > budget:
        raise ValueError("increase the projection execution budget to fund its tensor and BLAS workspace")
    return usage.workspace


def prepare_projection_read(
    examples: tuple[torch.Tensor, ...],
    op: ProjectionOp,
    budget: int,
    *,
    blas_workspace_bytes: int,
) -> Callable[..., tuple[torch.Tensor, ...]]:
    """Fund direct ATen temporaries without charging borrowed field-pool storage."""
    function = partial(projection_read, op=op)
    _check_workspace_budget(
        tuple(map(_workspace_spec, examples)), function, budget, blas_workspace_bytes=blas_workspace_bytes
    )
    return function


def prepare_static_projection_read(
    hidden_shape: tuple[int, int],
    hidden_dtype: torch.dtype,
    weights: tuple[torch.Tensor, ...],
    op: ProjectionOp,
    budget: int,
    *,
    blas_workspace_bytes: int,
) -> int:
    """Measure a contiguous hidden batch against the static weights' actual layouts."""

    def run(hidden: torch.Tensor, *samples: torch.Tensor) -> torch.Tensor:
        return op.apply(hidden, samples)

    hidden = (hidden_shape, (max(hidden_shape[1], 1), 1), hidden_dtype, weights[0].device)
    return _check_workspace_budget(
        (hidden, *map(_workspace_spec, weights)),
        run,
        budget,
        blas_workspace_bytes=blas_workspace_bytes,
    )
