"""Execute prepared coefficient windows with invocation-owned prefix storage."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch._higher_order_ops.associative_scan import associative_scan

from pllm.contracts.tensor_policy import ScanForm
from pllm.execution.scan_analysis import ScanAnalysis, stage
from pllm.execution.torch_private import eager_carry_count, next_scan_inputs, private_scan_inputs
from pllm.kernels.additive_scan import prefix as additive_prefix
from pllm.kernels.right_matrix_scan import MatrixPrefixBuffers, launch_prefix as matrix_prefix

Step = Callable[..., tuple[torch.Tensor, torch.Tensor]]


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
            # An ordinary CPU count can skip speculative copies for active chunks.
            # Keep mapped and device counts in Torch throughout the scan.
            active_rows = (
                int(valid_rows)
                if valid_rows is not None
                and not preserve_source
                and valid_rows.device.type == "cpu"
                and eager_carry_count(valid_rows)
                else 0
            )
            outputs: list[torch.Tensor] = []
            for start in range(0, len(over[0]), self.chunk):
                # A counted step can mutate its argument even on an inactive chunk.
                # Keep the incoming state intact until the device selects the update.
                end = start + self.chunk
                rows, fixed = over, invariants
                candidate = carry
                speculative = valid_rows is not None and end > active_rows
                if speculative:
                    if start == 0:
                        candidate, *inputs = private_scan_inputs(carry, (*over, *invariants))
                        rows, fixed = tuple(inputs[: len(over)]), tuple(inputs[len(over) :])
                    else:
                        # The preceding where allocated a carry independent of every input.
                        candidate = carry.clone()
                updated, output = self.step(candidate, *(t[start:end] for t in rows), *fixed)
                if valid_rows is None:
                    carry = updated
                else:
                    active = end <= valid_rows
                    carry = torch.where(active, updated, carry)
                    if start == 0 and speculative and end < len(over[0]):
                        future = next_scan_inputs(active, (*over, *invariants), (*rows, *fixed))
                        over, invariants = future[: len(over)], future[len(over) :]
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
            if tracing:
                return carry.new_empty((self.window, *carry.shape)), torch.empty_like(carry)
            matrix = carry.view(-1, carry.shape[-1] if carry.ndim else 1)
            increments = bias.reshape(self.window, *matrix.shape)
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
