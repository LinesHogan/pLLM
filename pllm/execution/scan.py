"""Public chunk recurrences, execution-owned budgeted FX preparation, and the one-time warning when a
selected plan may change floating-point rounding."""

import warnings
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache
from math import prod
from threading import Lock
from time import perf_counter
from typing import ParamSpec, TypeVar

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from pllm.contracts.tensor_policy import ScanForm, TensorPolicy
from pllm.execution.scan_analysis import Specs, analyze
from pllm.execution.scan_execution import PreparedScan, Step, associative_prefix, competitive
from pllm.execution.torch_private import (
    MemoryTrace,
    blas_workspace_bytes,
    disable_current_modes,
    measure,
    needs_serial_scan,
    scan_storage,
)

R = TypeVar("R")
P = ParamSpec("P")
_warned: set[str] = set()
_warning_lock = Lock()


class NumericalTransformWarning(UserWarning):
    """The selected plan may change floating-point rounding, not algorithm semantics."""


def warn_numerical_transforms(signature: str, transformations: tuple[str, ...]) -> None:
    if not transformations:
        return
    with _warning_lock:
        if signature in _warned:
            return
        _warned.add(signature)
    warnings.warn(
        "pLLM selected "
        + ", ".join(transformations)
        + "; these transformations may change floating-point results, including rounding and overflow. "
        "Set ExecutionOptions(allow_numerical_transforms=False) to retain the original numerical path.",
        NumericalTransformWarning,
        stacklevel=3,
    )


class ScanContext:
    """An operation's numerical policy, maximum row count and workspace ceiling."""

    active: ContextVar["ScanContext | None"] = ContextVar("scan_context", default=None)

    def __init__(
        self,
        policy: TensorPolicy,
        max_rows: int,
        device: torch.device,
        payload_bytes: int | None = None,
        *,
        replay: bool = True,
        blas_workspace_bytes: int | None = None,
    ) -> None:
        self.policy, self.max_rows, self.device = policy, max_rows, device
        self.payload_bytes = payload_bytes
        self.replay = replay
        self.blas_workspace_bytes = blas_workspace_bytes

    def bind(self, function: Callable[P, R]) -> Callable[P, R]:
        """Use the same execution-owned scope for memory tracing and execution."""

        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            token = self.active.set(self)
            try:
                return function(*args, **kwargs)
            finally:
                self.active.reset(token)

        return run

    @lru_cache(maxsize=128)
    def _template(
        self, step: Step, specs: Specs, invariants: int, chunk: int, counted: bool, preserve_source: bool
    ) -> "ScanTemplate":
        return ScanTemplate(self, step, specs, invariants, chunk, counted, preserve_source)

    def specialize(
        self,
        step: Step,
        specs: Specs,
        invariants: int,
        chunk: int,
        count: int,
        counted: bool = False,
        *,
        preserve_source: bool = False,
    ) -> PreparedScan:
        """Reuse tracing and preparation across a bounded bucket of actual chunk counts."""
        tracing = specs[0][3].type == "meta"
        layouts = tuple(
            (shape, stride, dtype, self.device if device.type == "meta" else device)
            for shape, stride, dtype, device in specs
        )
        template = self._template(step, layouts, invariants, chunk, counted, preserve_source)
        if self.payload_bytes is not None and (trace := MemoryTrace.active.get()) is not None:
            template.tighten_budget(self.payload_bytes - trace.live)
        return template.for_count(count, tracing=tracing)


class ScanTemplate:
    """Cold shape analysis and one selected plan per count bucket; no carry storage."""

    def __init__(
        self,
        context: ScanContext,
        step: Step,
        specs: Specs,
        invariants: int,
        chunk: int,
        counted: bool,
        preserve_source: bool,
    ) -> None:
        self.context, self.step, self.specs = context, step, specs
        self.invariants, self.chunk, self.counted = invariants, chunk, counted
        self.preserve_source = preserve_source
        self.budget = context.payload_bytes
        self.maximum = (context.max_rows + chunk - 1) // chunk + 1
        sequences = specs[1 + invariants : -1] if counted else specs[1 + invariants :]
        # A prefix would replicate a carry larger than the rows it serves.
        # Keep those recurrences sequential instead of materializing per-chunk weights.
        self.analysis = (
            analyze(step, (specs[0], *sequences, *specs[1 : 1 + invariants]))
            if context.policy.allow_numerical_transforms
            and prod(specs[0][0]) <= sum(prod(spec[0]) for spec in sequences)
            else None
        )
        self.candidates: dict[int, tuple[PreparedScan, ...]] = {}
        self.plans: dict[int, PreparedScan] = {}

    def tighten_budget(self, available_bytes: int) -> None:
        if self.budget is not None and available_bytes < self.budget:
            self.budget = available_bytes
            self.candidates.clear()
            self.plans.clear()

    def samples(
        self, count: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor | None]:
        values = tuple(
            torch.empty_strided(shape, stride, dtype=dtype, device=device).zero_()
            for shape, stride, dtype, device in self.specs
        )
        sequences = values[1 + self.invariants : -1] if self.counted else values[1 + self.invariants :]
        over = tuple(t.new_zeros((count * self.chunk, *t.shape[1:])) for t in sequences)
        return (
            values[0],
            over,
            values[1 : 1 + self.invariants],
            values[-1].new_full((), count * self.chunk) if self.counted else None,
        )

    def funded(self, capacity: int) -> tuple[PreparedScan, ...]:
        source = PreparedScan(self.step, self.chunk)
        choices = [source]
        analysis = self.analysis
        if analysis is not None and self.specs[0][2] in (torch.float32, torch.bfloat16):
            maximum = 64 if self.context.payload_bytes is not None or analysis.kind in ("left", "right") else 8
            for window in (1, 2, 4, 8, 16, 32, 64):
                if window > min(maximum, 1 << (capacity - 1).bit_length()):
                    break
                form = ScanForm.HILLIS_STEELE if window >= 16 or analysis.kind == "diagonal" else ScanForm.ORDERED
                if analysis.kind in ("left", "right"):
                    width = self.specs[0][0][-1 if analysis.kind == "right" else -2]
                    if self.specs[0][2] != torch.float32 or not competitive(width, self.chunk, window, form):
                        continue
                choices.append(PreparedScan(self.step, self.chunk, analysis, window, form))
        funded: list[PreparedScan] = []
        with disable_current_modes(), torch.inference_mode(False), FakeTensorMode(allow_non_fake_inputs=True):
            args = self.samples(capacity)
            scratch = self.context.blas_workspace_bytes
            if scratch is None:
                scratch = blas_workspace_bytes() if self.context.device.type == "cuda" else 0
            for choice in choices:
                if choice.analysis is not None:
                    carry, over, invariants, _ = args
                    packed = tuple(t.new_empty((choice.window, self.chunk, *t.shape[1:])) for t in over)
                    choice = replace(choice, analysis=choice.analysis.batched((carry, *packed, *invariants), len(over)))
                usage = measure(lambda: choice(*args, tracing=True, preserve_source=self.preserve_source))
                workspace = usage.workspace + scratch
                if choice.analysis is not None and choice.analysis.kind == "diagonal":
                    # Pointwise HOP composition has two products and an addition per
                    # level. Fund every level's full arrays, even when Inductor fuses them.
                    workspace += (
                        4 * choice.window.bit_length() * choice.window * args[0].numel() * args[0].element_size()
                    )
                if self.budget is None or workspace <= self.budget:
                    funded.append(replace(choice, workspace=workspace))
        if not funded:
            raise ValueError("increase the scan execution budget to fund its tensor and BLAS workspace")
        return tuple(funded)

    def for_count(self, count: int, *, tracing: bool) -> PreparedScan:
        """Reserve the entire bucket before tuning at its first actual chunk count."""
        capacity = min(self.maximum, 1 << (max(1, count) - 1).bit_length())
        if capacity not in self.candidates:
            self.candidates[capacity] = self.funded(capacity)
        candidates = self.candidates[capacity]
        if tracing:
            return replace(candidates[-1], workspace=max(c.workspace for c in candidates))
        if capacity not in self.plans:
            self.plans[capacity] = self.prepare_plan(candidates, count)
        return self.plans[capacity]

    def prepare_plan(self, candidates: tuple[PreparedScan, ...], count: int) -> PreparedScan:
        """Prepare the selected scan plan for a count bucket, measuring candidates when requested."""
        selected = candidates[-1]
        if self.context.policy.tuning == "measured" and len(candidates) > 1:
            args = self.samples(count)
            selected = min(
                (self.executable(plan, args) for plan in candidates), key=lambda plan: self.latency(plan, args)
            )
        else:
            selected = (
                self.executable(selected, self.samples(count))
                if selected.analysis is not None and selected.analysis.kind == "diagonal"
                else selected
            )
        if selected.analysis is not None:
            warn_numerical_transforms(
                f"{selected.analysis.coefficients.code}:{selected.window}:{selected.form}",
                (f"{selected.analysis.kind} scan: batched coefficients and {selected.form.value} prefix",),
            )
        return selected

    @staticmethod
    def executable(
        plan: PreparedScan,
        args: tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor | None],
    ) -> PreparedScan:
        """Compile and warm the supported pointwise HOP before capture or selection."""
        if plan.analysis is not None and plan.analysis.kind == "diagonal":
            pointwise = torch.compile(  # pyright: ignore[reportUnknownMemberType]
                associative_prefix, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
            plan = replace(plan, pointwise=pointwise)
            plan(*args)
        return plan

    def latency(
        self,
        plan: PreparedScan,
        args: tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor | None],
    ) -> float:
        """Warm CUDA replay timing includes source execution as a real candidate."""
        for _ in range(3):
            plan(*args, preserve_source=self.preserve_source)
        torch.cuda.synchronize()
        if not self.context.replay:
            started = perf_counter()
            for _ in range(3):
                plan(*args, preserve_source=self.preserve_source)
                torch.cuda.synchronize()
            return (perf_counter() - started) * 1000 / 3
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = plan(*args, preserve_source=self.preserve_source)
        for _ in range(3):
            graph.replay()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        del result
        return start.elapsed_time(end) / 10


_context = lru_cache(maxsize=128)(ScanContext)


def scan(
    step: Step,
    *,
    carry: torch.Tensor,
    over: tuple[torch.Tensor, ...],
    chunk: int,
    invariants: tuple[torch.Tensor, ...] = (),
    valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run ``step(carry, *slices, *invariants)`` in chunk order, returning exclusive readouts.

    Counted calls advance carry only for complete chunks within the device row count.
    Inactive capacity still evaluates its readout. Counted steps must be functional
    because masking the returned carry cannot undo in-place changes to the caller's carry tensor.
    Strict, CPU, partial, aliased and differentiable calls preserve source operation order.
    Step owners and closures must be immutable. Pass varying tensors through explicit arguments.
    """
    if chunk < 1 or not over or any(t.ndim == 0 or t.shape[0] != over[0].shape[0] for t in over):
        raise ValueError("scan needs a positive chunk and aligned row tensors")
    if valid_rows is not None and (
        valid_rows.shape != () or valid_rows.dtype != torch.int64 or valid_rows.device != carry.device
    ):
        raise ValueError("scan valid_rows needs an int64 scalar on the carry device")
    prepared = prepare_scan(step, carry, over, chunk, invariants, valid_rows, preserve_source=valid_rows is not None)
    return execute_scan(prepared, carry, over, invariants, valid_rows, preserve_source=valid_rows is not None)


def execute_scan(
    prepared: PreparedScan,
    carry: torch.Tensor,
    over: tuple[torch.Tensor, ...],
    invariants: tuple[torch.Tensor, ...],
    valid_rows: torch.Tensor | None,
    *,
    preserve_source: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Execute a selected plan, funding opaque workspace at the prepared input frontier."""
    if carry.is_meta:
        MemoryTrace.reserve(prepared.workspace)
        state, outputs = PreparedScan(prepared.step, prepared.chunk)(
            carry, over, invariants, valid_rows, preserve_source=preserve_source
        )
        if prepared.analysis is not None:
            return state.clone(), tuple(output.clone() for output in outputs)
        return state, outputs
    return prepared(carry, over, invariants, valid_rows, preserve_source=preserve_source)


def prepare_scan(
    step: Step,
    carry: torch.Tensor,
    over: tuple[torch.Tensor, ...],
    chunk: int,
    invariants: tuple[torch.Tensor, ...] = (),
    valid_rows: torch.Tensor | None = None,
    *,
    preserve_source: bool = False,
) -> PreparedScan:
    """Select the scan using ordinary tensors before entering vmap or CUDA capture."""
    source = PreparedScan(step, chunk)
    # Cold CUDA plan selection runs outside compiled tensor math.
    if torch.compiler.is_compiling():
        return source
    context = ScanContext.active.get() or _context(TensorPolicy(), over[0].shape[0], carry.device)
    inputs = (carry, *over, *invariants)
    if (
        context.device.type == "cuda"
        and len(over[0])
        and len(over[0]) % chunk == 0
        and all(t.layout == torch.strided and not t.is_nested for t in inputs)
        and carry.is_contiguous()
        and (valid_rows is None or not needs_serial_scan(valid_rows))
        and not any(needs_serial_scan(t) for t in inputs)
        and len({scan_storage(t) for t in inputs}) == 1 + len(over) + len(invariants)
    ):
        samples = (carry, *invariants, *(t[:chunk] for t in over), *((valid_rows,) if valid_rows is not None else ()))
        return context.specialize(
            step,
            tuple((t.shape, t.stride(), t.dtype, t.device) for t in samples),
            len(invariants),
            chunk,
            len(over[0]) // chunk,
            valid_rows is not None,
            preserve_source=preserve_source,
        )
    return source
