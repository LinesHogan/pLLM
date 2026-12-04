"""Execute prepared coefficient windows with invocation-owned prefix storage."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch._higher_order_ops.associative_scan import associative_scan

from pllm.contracts.tensor_policy import ScanForm
from pllm.execution.scan_analysis import ScanAnalysis, stage
from pllm.execution.torch_private import (
    accepted_scan_input,
    carry_versions,
    has_positive_stride_overlap,
    private_scan_aliases,
    reject_carry_mutation,
    relative_storage_offsets,
    tensor_has_overlap,
    tracks_autograd,
)
from pllm.kernels.additive_scan import prefix as additive_prefix
from pllm.kernels.right_matrix_scan import MatrixPrefixBuffers, launch_prefix as matrix_prefix

Step = Callable[..., tuple[torch.Tensor, torch.Tensor]]


def _carry_coordinates(carry: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...] | None]:
    """Pack one lane's shared coordinates before cloning or masking a speculative carry."""
    strides = carry.stride()
    positive_overlap = has_positive_stride_overlap(carry)
    if 0 in strides:
        carry = carry[tuple(slice(0, 1) if stride == 0 else slice(None) for stride in strides)]
    if not positive_overlap:
        return carry, None

    # Interleaved vmap lanes can have an unfold stride of two (or more).
    # Compute their common stride with integer operations Dynamo can trace.
    unit = 0
    for stride, size in zip(strides, carry.shape, strict=True):
        if size > 1:
            while stride:
                unit, stride = stride, unit % stride
    layout = tuple(s // unit if size > 1 else 0 for s, size in zip(strides, carry.shape, strict=True))
    extents = tuple((s, (n - 1) * s) for s, n in zip(layout, carry.shape, strict=True))
    span = 1 + sum(extent for _, extent in extents)
    if any(s > 1 + sum(extent for smaller, extent in extents if smaller < s) for s in layout):
        # Intersecting spans can still address disjoint elements. Never read a
        # hole in this lane: another batch lane may occupy it.
        offsets = relative_storage_offsets(carry.shape, layout)
        if len(offsets) == carry.numel():
            return carry, None
        indices = torch.tensor([i if i in offsets else 0 for i in range(span)], device=carry.device)
        return carry.as_strided((span,), (unit,)).index_select(0, indices), layout
    return carry.as_strided((span,), (unit,)), layout


def _carry_view(values: torch.Tensor, shape: torch.Size, layout: tuple[int, ...] | None) -> torch.Tensor:
    if layout is None:
        return values.expand(shape) if values.shape != shape else values
    return values.as_strided(shape, tuple(s * values.stride(0) for s in layout))


def clone_carry(carry: torch.Tensor) -> torch.Tensor:
    """Snapshot a carry while preserving aliases used by the authored step."""
    if not tensor_has_overlap(carry) or tracks_autograd(carry):
        return carry.clone()
    source, layout = _carry_coordinates(carry)
    return _carry_view(source.clone(), carry.shape, layout)


def private_step(
    step: Step, carry: torch.Tensor, args: tuple[torch.Tensor, ...], active: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run an authored step on private storage, optionally masking its carry update."""
    overlap = tensor_has_overlap(carry)
    logical = overlap and tracks_autograd(carry)
    source, layout = _carry_coordinates(carry) if overlap and not logical else (carry, None)
    private = source.clone()
    candidate = _carry_view(private, carry.shape, layout)
    versions = carry_versions(candidate) if logical else None
    updated, output = step(candidate, *args)
    if versions is not None:
        if carry_versions(candidate) != versions:
            reject_carry_mutation()
        if updated is candidate:
            return carry, output
    if active is None:
        return updated, output
    shared = layout is not None or source.shape != carry.shape
    if shared and updated.shape == candidate.shape and updated.stride() == candidate.stride():
        # Mask shared coordinates once so updates through aliases survive into the next chunk.
        values = (
            private
            if updated is candidate
            else (updated if tracks_autograd(updated) else _carry_coordinates(updated)[0])
        )
        if values.shape == source.shape:
            return _carry_view(torch.where(active, values, source), carry.shape, layout), output
    del candidate, private
    return torch.where(active, updated, carry), output


def competitive(width: int, chunk: int, window: int, form: ScanForm) -> bool:
    """Both matrix work guards, independently of measured host or device latency."""
    depth = window if form is ScanForm.ORDERED else 2 * (window.bit_length() - 1) + 1
    return width <= chunk and depth * width <= window * chunk


def diagonal_prefix(gate: torch.Tensor, bias: torch.Tensor, carry: torch.Tensor) -> torch.Tensor:
    """Out-of-place associative doubling, including odd windows and inactive identities."""
    a, b = gate, bias
    offset = 1
    while offset < len(a):
        a, b = (
            torch.cat((a[:offset], a[:-offset] * a[offset:])),
            torch.cat((b[:offset], b[:-offset] * a[offset:] + b[offset:])),
        )
        offset *= 2
    return a * carry + b


def _compose(
    earlier: tuple[torch.Tensor, torch.Tensor], later: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = earlier
    c, d = later
    return a * c, b * c + d


def associative_prefix(gate: torch.Tensor, bias: torch.Tensor, carry: torch.Tensor) -> torch.Tensor:
    """PyTorch's pointwise affine prefix, compiled during cold CUDA preparation."""
    a, b = associative_scan(_compose, (gate, bias), dim=0, combine_mode="pointwise")
    return a * carry + b


@dataclass(frozen=True)
class PreparedScan:
    """A selected algorithm and its funded envelope, without retained mutable tensors."""

    step: Step
    chunk: int
    analysis: ScanAnalysis | None = None
    window: int = 1
    form: ScanForm = ScanForm.ORDERED
    workspace: int = 0
    pointwise: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = diagonal_prefix

    def __call__(
        self,
        carry: torch.Tensor,
        over: tuple[torch.Tensor, ...],
        invariants: tuple[torch.Tensor, ...],
        valid_rows: torch.Tensor | None,
        *,
        tracing: bool = False,
        preserve_source: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if self.analysis is None:
            outputs: list[torch.Tensor] = []
            aliases = (
                private_scan_aliases(carry, (*over, *invariants)) if valid_rows is not None and len(over[0]) else ()
            )
            for start in range(0, len(over[0]), self.chunk):
                end = start + self.chunk
                args = (*(t[start:end] for t in over), *invariants)
                if start == 0 and aliases and valid_rows is not None:
                    private, rows, fixed = aliases[0], aliases[1 : 1 + len(over)], aliases[1 + len(over) :]
                    versions = carry_versions(private) if tensor_has_overlap(carry) and tracks_autograd(carry) else None
                    updated, output = self.step(private, *(t[:end] for t in rows), *fixed)
                    if versions is not None and carry_versions(private) != versions:
                        reject_carry_mutation()
                    active = end <= valid_rows
                    carry = torch.where(active, updated, carry)
                    if end < len(over[0]):
                        over = tuple(accepted_scan_input(active, t, p) for t, p in zip(over, rows, strict=True))
                        invariants = tuple(
                            accepted_scan_input(active, t, p) for t, p in zip(invariants, fixed, strict=True)
                        )
                elif preserve_source or valid_rows is not None:
                    active = None if valid_rows is None else end <= valid_rows
                    carry, output = private_step(self.step, carry, args, active)
                else:
                    carry, output = self.step(carry, *args)
                outputs.append(output)
            return carry, tuple(outputs)
        return self.windows(carry, over, invariants, valid_rows, tracing=tracing)

    def windows(
        self,
        carry: torch.Tensor,
        over: tuple[torch.Tensor, ...],
        invariants: tuple[torch.Tensor, ...],
        valid_rows: torch.Tensor | None,
        *,
        tracing: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        assert self.analysis is not None
        count = len(over[0]) // self.chunk
        outputs: list[torch.Tensor] = []
        for start in range(0, count, self.window):
            size = min(self.window, count - start)
            packed = tuple(
                t[start * self.chunk : (start + size) * self.chunk].reshape(size, self.chunk, *t.shape[1:])
                for t in over
            )
            packed = tuple(stage(t, order, self.window) for t, order in zip(packed, self.analysis.orders, strict=True))
            coefficient, bias, *cuts = self.analysis.coefficients(carry, *packed, *invariants)
            if valid_rows is None:
                active = torch.ones(self.window, device=carry.device, dtype=torch.bool)
                active[size:].fill_(False)
            else:
                index = torch.arange(self.window, device=carry.device) + start
                active = (index < count) & ((index + 1) * self.chunk <= valid_rows)
            states, carry = self.prefix(carry, coefficient, bias, active, tracing=tracing)
            readout = self.analysis.readout(states, *cuts)[:size]
            if self.analysis.copy_readout or size != self.window:
                readout = readout.clone()
            outputs.extend(readout.unbind())
            # A completed window must not overlap the next window's coefficient allocation.
            del packed, coefficient, bias, cuts, states, active
        return carry, tuple(outputs)

    def prefix(
        self,
        carry: torch.Tensor,
        coefficient: torch.Tensor,
        bias: torch.Tensor,
        active: torch.Tensor,
        *,
        tracing: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.analysis is not None
        bias = torch.broadcast_to(bias, (self.window, *carry.shape))
        mask = active.reshape(self.window, *(1 for _ in carry.shape))
        if self.analysis.kind == "additive":
            matrix = carry.view(-1, carry.shape[-1] if carry.ndim else 1)
            increments = bias.reshape(self.window, *matrix.shape).contiguous()
            if tracing:
                return carry.new_empty((self.window, *carry.shape)), torch.empty_like(carry)
            states, final = additive_prefix(
                increments.unsqueeze(0), matrix.unsqueeze(0), active.unsqueeze(0), self.analysis.scale, self.form.value
            )
            return states.view(self.window, *carry.shape), final.view_as(carry)
        bias = torch.where(mask, bias, 0)
        if self.analysis.kind == "diagonal":
            coefficient = coefficient.reshape(
                (self.window,) + (1,) * (carry.ndim + 1 - coefficient.ndim) + coefficient.shape[1:]
            )
            gate = torch.where(mask, coefficient, 1)
            inclusive = self.pointwise(torch.broadcast_to(gate, bias.shape), bias, carry)
            states = torch.cat((carry.unsqueeze(0), inclusive[:-1]))
            return states, torch.where(active.any(), inclusive[-1], carry)
        left = self.analysis.kind == "left"
        state = carry.transpose(-1, -2).contiguous() if left else carry
        buffers = MatrixPrefixBuffers(state, self.window)
        aa = coefficient.transpose(-1, -2) if left else coefficient
        bb = bias.transpose(-1, -2) if left else bias
        eye = torch.eye(state.shape[-1], dtype=state.dtype, device=state.device)
        buffers.a.copy_(torch.where(mask, aa, eye))
        buffers.b.copy_(bb)
        matrix_prefix(state, active, buffers, self.form)
        states, final = buffers.states[:-1], buffers.final
        return (
            (states.transpose(-1, -2).contiguous(), final.transpose(-1, -2).contiguous()) if left else (states, final)
        )
