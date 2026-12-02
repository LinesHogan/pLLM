"""Run sparse writes with one working table and a reversible, duplicate-safe log.
Read _sparse_types.py for the callable contract, validation, and memory counts.
"""

from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx

from pllm_trainkit._gradients import projected_gradients
from pllm_trainkit._sparse_types import (
    SparseChunkFunction,
    SparseChunkOutput,
    SparseMemoryStats,
    SparseSpec,
    canonicalize,
)

__all__ = ["SparseChunkFunction", "SparseChunkOutput", "SparseMemoryStats", "run_sparse_chunks"]


def _accumulate(total: Tensor | None, contribution: Tensor | None) -> Tensor | None:
    if contribution is None:
        return total
    if total is None:
        # A local derivative can be a view into replay storage or a broadcast gradient.
        return contribution.clone()
    return total.add_(contribution)


class _SparseLoop(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, spec: SparseSpec, table: Tensor, chunks: Tensor, *params: Tensor
    ) -> tuple[Tensor, Tensor, SparseMemoryStats]:
        ctx.set_materialize_grads(False)
        working = table.clone()
        outputs: list[Tensor] = []
        records: list[Tensor] = []
        saved = 0
        for chunk in chunks.unbind(0):
            step = spec.fn(working, chunk, *params)
            ids, last = canonicalize(step, working, spec.dim)
            old = working.index_select(spec.dim, ids).clone()
            # Outputs may alias the working table; preserve their pre-write value.
            outputs.append(step.output.clone())
            records.extend((ids, last, old))
            saved += ids.numel()
            working.index_copy_(spec.dim, ids, step.values.index_select(spec.dim, last))
        ctx.save_for_backward(working, chunks, *params, *records)
        device_type = table.device.type
        setattr(ctx, "spec", spec)
        setattr(ctx, "param_count", len(params))
        setattr(
            ctx,
            "autocast_state",
            (device_type, torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)),
        )
        stats = SparseMemoryStats(table.shape[spec.dim], saved, spec.chunks * table.shape[spec.dim])
        return torch.stack(outputs), working, stats

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor | None) -> tuple[Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError("run_sparse_chunks supports first-order gradients only")
        spec = cast(SparseSpec, getattr(ctx, "spec"))
        count = cast(int, getattr(ctx, "param_count"))
        device_type, autocast_enabled, autocast_dtype = cast(
            tuple[str, bool, torch.dtype], getattr(ctx, "autocast_state")
        )
        final, chunks, *saved = cast(tuple[Tensor, ...], getattr(ctx, "saved_tensors"))
        params, records = saved[:count], saved[count:]
        # One scratch copy preserves the returned final state and retained graphs.
        working = final.clone()
        grad_y, grad_final = grad_outputs[:2]
        grad_v = None if grad_final is None else grad_final.clone()
        grad_x = None
        grad_params: list[Tensor | None] = [None] * count
        _, table_grad, chunk_grad, *param_grads = cast(tuple[bool, ...], getattr(ctx, "needs_input_grad"))
        for t in reversed(range(spec.chunks)):
            ids, last, old = records[3 * t : 3 * t + 3]
            working.index_copy_(spec.dim, ids, old)
            with torch.enable_grad():
                # Intermediate tables carry gradients back to earlier writes even if the initial table is frozen.
                v = working.detach().requires_grad_(table_grad or t > 0)
                x = chunks[t].detach().requires_grad_(chunk_grad)
                leaves = tuple(p.detach().requires_grad_(needed) for p, needed in zip(params, param_grads, strict=True))
                with torch.amp.autocast(device_type, enabled=autocast_enabled, dtype=autocast_dtype):
                    step = spec.fn(v, x, *leaves)
                grad_values = None
                if grad_v is not None:
                    grad_values = torch.zeros_like(step.values)
                    grad_values.index_copy_(spec.dim, last, grad_v.index_select(spec.dim, ids))
                    grad_v.index_fill_(spec.dim, ids, 0)
                dv, dx, *dp = projected_gradients(
                    (step.output, step.values), (v, x, *leaves), (None if grad_y is None else grad_y[t], grad_values)
                )
            grad_v = _accumulate(grad_v, dv)
            if dx is not None:
                if grad_x is None:
                    grad_x = torch.zeros_like(chunks)
                grad_x[t] = dx
            for i, gradient in enumerate(dp):
                grad_params[i] = _accumulate(grad_params[i], gradient)
        return (None, grad_v if table_grad else None, grad_x, *grad_params)


def run_sparse_chunks(
    chunk_fn: SparseChunkFunction,
    table: Tensor,
    chunks: Tensor,
    *params: Tensor,
    sparse_dim: int = 0,
    inspect: Callable[[SparseMemoryStats], None] | None = None,
) -> tuple[Tensor, Tensor]:
    """Run chunks shaped (C, ...), returning stacked outputs and the final table.

    The deterministic rule must not mutate inputs. Return SparseChunkOutput; wrap
    Function.apply/custom ops in that dataclass. Pass every trainable parameter
    explicitly, including module parameters, and use those arguments in the rule.
    Only first-order gradients are supported. Integer chunks and frozen params
    are allowed. Memory counts cover undo entries, not inputs or output tensors.
    """
    if not table.is_floating_point():
        raise ValueError("table must have a real floating dtype")
    if not -table.ndim <= sparse_dim < table.ndim:
        raise ValueError("sparse_dim is outside the table rank")
    if chunks.ndim == 0 or chunks.shape[0] == 0:
        raise ValueError("chunks must have a nonempty leading chunk dimension")
    spec = SparseSpec(chunk_fn, sparse_dim % table.ndim, chunks.shape[0])
    outputs, final, stats = cast(
        tuple[Tensor, Tensor, SparseMemoryStats],
        _SparseLoop.apply(spec, table, chunks, *params),  # pyright: ignore[reportUnknownMemberType]
    )
    if inspect is not None:
        inspect(stats)
    return outputs, final
