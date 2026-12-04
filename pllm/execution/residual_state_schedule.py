"""Device-counted immediate carry updates over packed request spans."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

import torch
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_leaves, tree_map

from pllm.contracts.packed_rows import PackedPhaseRowBatch
from pllm.contracts.tensor_layout import TensorLayoutSpec
from pllm.execution.cuda_graph import device_branch
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.gated_transition import execute_gated_transition
from pllm.execution.model_sites import ResidualRewrite, ResultInput, SiteInput, TensorTree
from pllm.execution.ptts.page_bundle import PageBundleArena
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.residual_bucket import (
    dispatch_buckets,
    gather_site_inputs,
    pack_request_spans,
    scatter_dense_fields,
    scatter_rows,
    token_arguments,
)
from pllm.execution.residual_state import StepMemory
from pllm.execution.sparse_step_execution import SparseStepExecution
from pllm.execution.state_execution import StateTaskContext
from pllm.execution.torch_private import compile_math, compiling_method, needs_serial_scan


class StepMemorySchedule:
    """Schedule immediate or buffered residuals over authorized request-state slots."""

    numerics: bool = False

    def __init__(self, rewrite: ResidualRewrite, arena: PageBundleArena, requests: int, rows: int) -> None:
        memory = rewrite.memory
        assert memory is not None
        self.numerics = arena.plan.timeline.tensor_policy.allow_numerical_transforms
        self._bind(rewrite, memory, arena.pools[memory.carry.resource], requests, rows)

    @classmethod
    def for_meta(cls, rewrite: ResidualRewrite, layout: TensorLayoutSpec, rows: int) -> StepMemorySchedule:
        """Bind the lowered dense and indexed token programs to shape-only page storage."""
        memory = rewrite.memory
        assert memory is not None
        schedule = cls.__new__(cls)
        schedule._bind(
            rewrite, memory, SlotPools(layout, (rows,) * len(layout.fields), torch.device("meta")), rows, rows
        )
        schedule._counts = (1,) * rows
        return schedule

    def _bind(self, rewrite: ResidualRewrite, memory: StepMemory, storage: SlotPools, requests: int, rows: int) -> None:
        self._compiled_buckets: dict[tuple[int, int], Callable[..., tuple[dict[str, Tensor], Tensor]]] = {}
        self.memory = memory
        self.rewrite = rewrite
        self.views = tuple(source.view for source in memory.carries)
        self.storage: SlotPools | None = storage
        dense = {
            name: source.view.read(self.storage.dense_pool(source.view.field), pooled=True)
            for name, source in memory.fields
            if source.view.field in self.storage.dense_slabs
        }
        self.pools = tuple(dense.values())
        self._gated = memory.gated.for_device(self.storage.device) if memory.gated is not None else None
        self.table = torch.zeros((2 + 2 * len(self.views), requests), dtype=torch.long, device=self.storage.device)
        self.rows = torch.zeros(rows, dtype=torch.long, device=self.storage.device)
        entries = {
            name: self.storage.sparse_entries[source.view.field]
            for name, source in memory.fields
            if source.view.field in self.storage.sparse_entries
        }
        if entries:
            program = memory.sparse_program
            if program is None or set(program.writes) != set(entries):
                raise ValueError("Sparse state requires a lowered indexed residual for every sparse carry")
            self._sparse_step = SparseStepExecution(rewrite, memory, program, entries, dense, self.rows)
        slots = 3 if entries and self.table.is_cuda else 0
        self.staging = PinnedStaging(capacity=self.table.numel(), slots=slots, wait_if_busy=True)
        self.row_staging = PinnedStaging(capacity=rows, slots=slots, wait_if_busy=True)
        self._counts: tuple[int, ...] | None = None

    _sparse_step: SparseStepExecution | None = None

    @property
    def sparse_reads(self) -> tuple[Tensor, ...]:
        return self._sparse_step.read_buffers if self._sparse_step is not None else ()

    @property
    def sparse_writes(self) -> tuple[Tensor, ...]:
        return self._sparse_step.write_buffers if self._sparse_step is not None else ()

    def finish_step(self, *, abort: bool = False) -> None:
        """Cancellation can precede token release. Successful deltas belong to arena publication."""
        if abort and self._sparse_step is not None:
            self._sparse_step.finish(abort=True)

    def prepare(self, rows: PackedPhaseRowBatch, context: StateTaskContext) -> None:
        """Stage separate source and destination slots, claiming deferred writes once."""
        resource = self.memory.carry.resource
        write = context.pending_write(resource)
        assert write is not None
        _, slots = context.arena.slot_matrix(write, write.after_refs)
        memory = self.memory
        changed = memory.written_fields
        width = len(self.views)
        with self.staging.fill(self.table) as host, self.row_staging.fill(self.rows) as row_indices:
            refs, self._counts = pack_request_spans(rows, context.selection.scoped(resource), host, row_indices)
            host[2 + width :] = -1
            for index, position in enumerate(write.before_refs.positions(refs)):
                for field, (name, source) in enumerate(memory.fields):
                    slot = int(slots[position, source.view.field])
                    src, dst = slot, slot if name in changed else -1
                    if write.deferred is not None:
                        src, dst = write.deferred.slots(resource, source.view.field, slot, name in changed)
                    host[2 + field, index] = src
                    host[2 + width + field, index] = dst
        if self._sparse_step is not None:
            self._sparse_step.prepare(host, self._counts)
            context.arena.register_write_hooks(
                write,
                commit=partial(self._sparse_step.finish, abort=False, plans=self._sparse_step.plans),
                abort=partial(self._sparse_step.finish, abort=True, plans=self._sparse_step.plans),
            )

    def __call__(self, stream: Tensor, branch: Tensor, invariants: tuple[TensorTree, ...]) -> Tensor:
        counts = self._counts
        # Shape estimation on the meta device also uses exact host counts.
        if counts is not None and not stream.is_cuda:
            return self._run_cpu_exact(stream, branch, invariants, counts)
        return dispatch_buckets(self.table, counts, self.bucket, stream, branch, invariants)

    def _run_cpu_exact(
        self, stream: Tensor, branch: Tensor, invariants: tuple[TensorTree, ...], counts: tuple[int, ...]
    ) -> Tensor:
        written = torch.empty_like(stream)
        table = self.table[:, : len(counts)]
        for width in sorted(set(counts)):
            if not width:
                continue
            lanes = [lane for lane, count in enumerate(counts) if count == width]
            selected = table.index_select(1, table.new_tensor(lanes))
            active = torch.ones_like(selected[1], dtype=torch.bool)
            self.bucket(selected, active, width, stream, branch, written, invariants)
        return written

    def _can_run_gated(self, width: int, stream: Tensor, branch: Tensor, invariants: tuple[TensorTree, ...]) -> bool:
        memory = self.memory
        return (
            width == 1
            and not memory.buffered
            and memory.gated is not None
            and (self.storage is None or not self.storage.sparse_entries)
            and not any(
                needs_serial_scan(t)
                for t in (*self.pools, stream, branch, *tree_leaves(invariants))
                if isinstance(t, Tensor)
            )
        )

    def bucket(
        self,
        table: Tensor,
        active: Tensor,
        width: int,
        stream: Tensor,
        branch: Tensor,
        written: Tensor,
        invariants: tuple[TensorTree, ...],
    ) -> None:
        if self._sparse_step is not None:
            self._sparse_step.bucket(table, active, width, stream, branch, written, invariants)
        elif self._can_run_gated(width, stream, branch, invariants):
            self._run_gated_bucket(table, active, stream, branch, written, invariants)
        else:
            self._run_dense_bucket(table, active, width, stream, branch, written, invariants)

    def _run_dense_bucket(
        self,
        table: Tensor,
        active: Tensor,
        width: int,
        stream: Tensor,
        branch: Tensor,
        written: Tensor,
        invariants: tuple[TensorTree, ...],
    ) -> None:
        memory = self.memory
        src, dst = table[2:].chunk(2)
        fields = {
            name: pool.index_select(0, slots)
            for (name, _), pool, slots in zip(memory.fields, self.pools, src, strict=True)
        }
        positions = table[0, :, None] + torch.arange(width, device=stream.device)
        count = torch.where(active, table[1], 0)
        valid = torch.arange(width, device=stream.device)[None] < count[:, None]
        indices = self.rows.index_select(0, positions.clamp_max(len(stream) - 1).flatten())
        x, y = (value.index_select(0, indices).view(len(active), width, -1) for value in (stream, branch))
        sources = memory.bucket_sources(self.rewrite)

        extras = dict(gather_site_inputs(sources, invariants, indices.view(len(active), width)))
        if memory.buffered:
            # Inactive lanes gather slot 0, which can hold another request's tail length. Zero it so
            # vmap and make_fx keep those lanes' row indices in bounds.
            fields["_pending_length"].masked_fill_(~active, 0)
        fields, output = self.counted(fields, x, y, count, extras)
        changed = memory.written_fields
        lanes = torch.arange(len(active), device=stream.device)
        scatter_dense_fields(fields, changed, zip(fields, self.pools, strict=True), dst, active, lanes)
        scatter_rows(
            output.flatten(0, 1), written, indices, valid.flatten(), torch.arange(indices.numel(), device=stream.device)
        )

    def _run_gated_bucket(
        self,
        table: Tensor,
        active: Tensor,
        stream: Tensor,
        branch: Tensor,
        written: Tensor,
        invariants: tuple[TensorTree, ...],
    ) -> None:
        """Execute width-one lanes with masked state and output destinations."""
        memory = self.memory
        gated = self._gated
        assert gated is not None
        src, dst = table[2:].chunk(2)
        dst = dst.masked_fill(~active, -1)
        issued = (dst >= 0).any(dim=0)
        positions = table[0].masked_fill(~issued, 0).clamp_max(len(self.rows) - 1)
        indices = self.rows.index_select(0, positions).masked_fill(~issued, 0)
        inputs = token_arguments(stream, branch, memory.bucket_sources(self.rewrite), invariants, indices)
        outputs = execute_gated_transition(
            gated,
            dict(zip(gated.state_fields, self.pools, strict=True)),
            src,
            dst,
            tuple(inputs),
            active=issued,
            result_template=stream[:1],
        )
        tensors = [torch.zeros_like(stream[:1]) if output is None else output for output in outputs]
        if tensors:
            scatter_rows(torch.cat(tensors), written, indices, issued, torch.arange(len(active), device=stream.device))

    def counted(
        self,
        state: dict[str, Tensor],
        x: Tensor,
        y: Tensor,
        count: Tensor,
        extras: Mapping[SiteInput, TensorTree],
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Advance live lanes in a batch, keeping padded rows outside authored transitions."""
        if self.memory.buffered:
            return self._run_buffered(state, x, y, count, extras)
        batch = _ResidualBatch(self.rewrite, self.memory, state, x, y, extras)
        batch.immediate(count)
        return state, batch.output

    def _buffered_one(
        self, state: dict[str, Tensor], x: Tensor, y: Tensor, count: Tensor, extras: Mapping[SiteInput, TensorTree]
    ) -> tuple[dict[str, Tensor], Tensor]:
        output, updated = self.memory.run_buffered(
            self.rewrite, self.rewrite.places[0], state, x, y, extras, count=count
        )
        return updated, output

    def _run_buffered(
        self, state: dict[str, Tensor], x: Tensor, y: Tensor, count: Tensor, extras: Mapping[SiteInput, TensorTree]
    ) -> tuple[dict[str, Tensor], Tensor]:
        mapped = torch.vmap(self._buffered_one, in_dims=(0, 0, 0, 0, None))
        if not x.is_cuda or not self.numerics:
            return mapped(state, x, y, count, extras)
        key = len(x), x.shape[1]
        if key not in self._compiled_buckets:
            with compiling_method("model-site", self.rewrite.name):
                body = make_fx(lambda *args: mapped(*args), tracing_mode="fake", _allow_non_fake_inputs=True)(
                    state, x, y, count, extras
                )
                function = compile_math(body.forward)
                result = function(state, x, y, count, extras)
                self._compiled_buckets[key] = function
                return result
        return self._compiled_buckets[key](state, x, y, count, extras)


class _ResidualBatch:
    """Gather live lane operands and commit each invocation to its logical state and token rows."""

    def __init__(
        self,
        rewrite: ResidualRewrite,
        memory: StepMemory,
        state: dict[str, Tensor],
        x: Tensor,
        y: Tensor,
        extras: Mapping[SiteInput, TensorTree],
    ) -> None:
        self.rewrite, self.memory, self.state = rewrite, memory, state
        self.x, self.y, self.extras = x, y, extras
        self.output = torch.zeros_like(x)
        self.static = x.is_meta or x.is_cuda
        self.dims = {source: 0 if isinstance(source, ResultInput) else None for source in extras}
        self.written = tuple(map(str, memory.written_fields))

    def immediate(self, count: Tensor) -> None:
        width = self.x.shape[1]
        size = self.memory.chunk if self.memory.rule is not None and width > 1 else 1
        for start in range(0, width, size):
            end = min(start + size, width)
            full = count >= end
            if self.memory.rule is not None and width > 1 and end - start == size:
                self.advance(start, end, full, chunk=True)
                for index in range(start, end - 1):
                    self.advance(index, index + 1, (count > index) & ~full)
            else:
                for index in range(start, end):
                    self.advance(index, index + 1, count > index)

    def advance(
        self,
        start: int,
        end: int,
        active: Tensor,
        *,
        chunk: bool = False,
    ) -> None:
        if self.static:
            # Capture keeps a fixed batch shape. Duplicate a valid exemplar in
            # unused vector lanes. The IF skips the call when no exemplar exists.
            lanes = torch.where(active, torch.arange(len(active), device=active.device), active.long().argmax())
        else:
            lanes = active.nonzero().flatten()
            if not lanes.numel():
                return

        def rows(value: Tensor) -> Tensor:
            return value.index_select(0, lanes)[:, start:end]

        def invoke(
            fields: dict[str, Tensor], x: Tensor, y: Tensor, inputs: dict[SiteInput, TensorTree]
        ) -> tuple[Tensor, dict[str, Tensor]]:
            return self.memory.invoke(self.rewrite, self.rewrite.places[0], fields, x, y, inputs, chunk=chunk)

        with device_branch(active.any(), share_stream=True):
            inputs = {
                s: tree_map(rows, value) if isinstance(s, ResultInput) else value for s, value in self.extras.items()
            }
            values, updated = torch.vmap(invoke, in_dims=(0, 0, 0, self.dims))(
                {k: v.index_select(0, lanes) for k, v in self.state.items()}, rows(self.x), rows(self.y), inputs
            )
            self.store(self.output[:, start:end], values, lanes, active)
            for key in self.written:
                self.store(self.state[key], updated[key], lanes, active)

    def store(self, target: Tensor, value: Tensor, lanes: Tensor, active: Tensor) -> None:
        if self.static:
            target.copy_(torch.where(active.view(-1, *((1,) * (value.ndim - 1))), value, target))
        else:
            target.index_copy_(0, lanes, value)
