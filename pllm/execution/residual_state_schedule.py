"""Device-counted immediate carry updates over packed request spans."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import torch
from torch import Tensor
from torch.utils._pytree import tree_leaves, tree_map

from pllm.contracts.packed_rows import PackedPhaseRowBatch
from pllm.contracts.state_ref import StateRef
from pllm.execution.cuda_graph import device_branch
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.gated_transition import execute_gated_transition
from pllm.execution.model_sites import ResidualRewrite, ResultInput, SiteInput, TensorTree
from pllm.execution.overlay_task import save_tail
from pllm.execution.ptts.page_bundle import PageBundleArena
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.residual_state import StepMemory
from pllm.execution.site_memory import SiteMemorySchedule, request_spans
from pllm.execution.sparse_step_execution import SparseStepExecution
from pllm.execution.state_execution import StateTaskContext
from pllm.execution.torch_private import needs_serial_scan
from pllm.kernels.page_copy import copy_pages, prepend_rows


class StepMemorySchedule(SiteMemorySchedule):
    """Reuse request compaction and PTTS authorization without unfinished-chunk state."""

    def __init__(self, rewrite: ResidualRewrite, arena: PageBundleArena, requests: int, rows: int) -> None:
        memory = rewrite.memory
        assert isinstance(memory, StepMemory)
        self.memory = memory
        self.rewrite = rewrite
        self.name = rewrite.name
        self.views = tuple(source.view for source in memory.carries)
        self.storage: SlotPools | None = arena.pools[memory.carry.resource]
        self.pools = tuple(
            self.storage.leased_tensors[view.field]
            if view.field in self.storage.sparse or view.field in self.storage.sparse_entries
            else view.read(self.storage.dense_pool(view.field), pooled=True)
            for view in self.views
        )
        self.table = torch.zeros((2 + 2 * len(self.views), requests), dtype=torch.long, device=self.pools[0].device)
        self.rows = torch.zeros(rows, dtype=torch.long, device=self.pools[0].device)
        entries = {
            name: self.storage.sparse_entries[source.view.field]
            for name, source in memory.fields
            if source.view.field in self.storage.sparse_entries
        }
        if entries:
            program = memory.sparse_program
            if program is None or set(program.writes) != set(entries):
                raise ValueError("GPU sparse state requires a lowered indexed residual for every sparse carry")
            self._sparse_step = SparseStepExecution(rewrite, memory, program, entries, self.pools, self.rows)
        slots = 3 if entries else 0
        self.staging = PinnedStaging(capacity=self.table.numel(), slots=slots, wait_if_busy=True)
        self.row_staging = PinnedStaging(capacity=rows, slots=slots, wait_if_busy=True)
        self._counts = None
        self._buckets = {}

    _sparse_step: SparseStepExecution | None = None

    @property
    def sparse_reads(self) -> tuple[Tensor, ...]:
        return self._sparse_step.read_buffers if self._sparse_step is not None else ()

    @property
    def sparse_writes(self) -> tuple[Tensor, ...]:
        return self._sparse_step.write_buffers if self._sparse_step is not None else ()

    def finish_step(self, *, abort: bool = False) -> None:
        """Settle sparse entry ownership after forward completion or cancellation."""
        if self._sparse_step is not None:
            self._sparse_step.finish(abort=abort)

    _exact_width: int | None = None

    @property
    def _step_memory(self) -> StepMemory:
        memory = self.memory
        assert isinstance(memory, StepMemory)
        return memory

    def prepare(self, rows: PackedPhaseRowBatch, context: StateTaskContext) -> None:
        """Stage separate source and destination slots, claiming deferred writes once."""
        resource = self.memory.carry.resource
        write = context.pending_write(resource)
        assert write is not None
        selection = context.selection.scoped(resource)
        indices = dict(
            zip((row.identity for row in selection.rows), selection.for_resource(resource).state_indices, strict=True)
        )
        packed: dict[StateRef, list[int]] = {}
        for start, end in request_spans(rows):
            ref = selection.refs[int(indices[rows.identity(start)])]
            packed.setdefault(ref, []).extend(range(start, end))
        positions = write.before_refs.positions(StateRefs.of(tuple(packed)))
        _, slots = context.arena.slot_matrix(write, write.after_refs)
        memory = self._step_memory
        assert memory.recurrence is not None
        changed = dict(memory.recurrence.write_contract.fields)
        width = len(self.views)
        self._counts = tuple(map(len, packed.values()))
        with self.row_staging.fill(self.rows) as rows_host:
            rows_host[: sum(self._counts)] = tuple(i for group in packed.values() for i in group)
        with self.staging.fill(self.table) as host:
            host[2 + width :] = -1
            offset = 0
            for index, group in enumerate(packed.values()):
                host[0, index], host[1, index] = offset, len(group)
                for field, (name, source) in enumerate(memory.fields):
                    slot = int(slots[positions[index], source.view.field])
                    src, dst = slot, slot if name in changed else -1
                    if write.deferred is not None:
                        src, dst = write.deferred.slots(resource, source.view.field, slot, name in changed)
                    host[2 + field, index] = src
                    host[2 + width + field, index] = dst
                offset += len(group)
        if self._sparse_step is not None:
            self._sparse_step.prepare(host, self._counts)

    def destination_slots(self, table: Tensor) -> Tensor:
        """Accept legacy single-slot tables used by eager schedule consumers."""
        width = len(self.views)
        return table[2:] if table.shape[0] == 2 + width else table[2 + width :]

    def __call__(self, stream: Tensor, branch: Tensor, invariants: tuple[TensorTree, ...]) -> Tensor:
        counts = self._counts
        if counts is not None:
            if self._use_cpu_sparse(stream):
                return self._run_cpu_sparse(stream, branch, invariants, counts)
            if self._use_cpu_exact(stream):
                return self._run_cpu_exact(stream, branch, invariants, counts)
        return super().__call__(stream, branch, invariants)

    def _use_cpu_sparse(self, stream: Tensor) -> bool:
        return stream.device.type == "cpu" and self.storage is not None and bool(self.storage.sparse)

    @staticmethod
    def _use_cpu_exact(stream: Tensor) -> bool:
        # Shape estimation on the meta device also uses exact host counts.
        return not stream.is_cuda

    def _run_cpu_sparse(
        self, stream: Tensor, branch: Tensor, invariants: tuple[TensorTree, ...], counts: tuple[int, ...]
    ) -> Tensor:
        storage = self.storage
        assert storage is not None
        memory = self._step_memory
        written = torch.empty_like(stream)
        sources = (*memory.invariants(self.rewrite), *self.rewrite.results)
        for lane, count in enumerate(counts):
            if not count:
                continue
            start = int(self.table[0, lane])
            indices = self.rows[start : start + count]
            width = len(self.views)
            slots = tuple(int(slot) for slot in self.table[2 : 2 + width, lane].unbind())
            destinations = tuple(int(slot) for slot in self.destination_slots(self.table)[:, lane].unbind())
            state = {
                name: storage.sparse_view(source.view.field, slot)
                for (name, source), slot in zip(memory.fields, slots, strict=True)
            }

            def select(value: Tensor) -> Tensor:
                return value.index_select(0, indices)

            extras: dict[SiteInput, TensorTree] = {
                source: tree_map(select, value) if isinstance(source, ResultInput) else value
                for source, value in zip(sources, invariants, strict=True)
            }
            output, updated = memory.run(
                self.rewrite,
                self.rewrite.places[0],
                {
                    name: value.clone() if dst >= 0 and dst != src else value
                    for (name, value), src, dst in zip(state.items(), slots, destinations, strict=True)
                },
                stream.index_select(0, indices),
                branch.index_select(0, indices),
                extras,
            )
            # Snapshot all replacements before copying so simultaneous swaps ({"a": b, "b": a}) stay atomic.
            staged = {
                name: updated[name].clone()
                for (name, _), src, slot in zip(memory.fields, slots, destinations, strict=True)
                if slot >= 0 and (slot != src or updated[name] is not state[name])
            }
            for (name, source), slot in zip(memory.fields, destinations, strict=True):
                if name in staged:
                    storage.sparse_view(source.view.field, slot).copy_(staged[name])
            written.index_copy_(0, indices, output)
        return written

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
            self._exact_width = width
            try:
                self.bucket(selected, active, width, stream, branch, written, invariants)
            finally:
                self._exact_width = None
        return written

    def _can_run_gated(self, width: int, stream: Tensor, branch: Tensor, invariants: tuple[TensorTree, ...]) -> bool:
        memory = self._step_memory
        return (
            width == 1
            and not memory.buffered
            and memory.recurrence is not None
            and memory.recurrence.gated is not None
            and (self.storage is None or (not self.storage.sparse and not self.storage.sparse_entries))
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
        memory = self._step_memory
        fields = {
            name: pool.index_select(0, slots)
            for (name, _), pool, slots in zip(memory.fields, self.pools, table[2 : 2 + len(self.views)], strict=True)
        }
        positions = table[0, :, None] + torch.arange(width, device=stream.device)
        count = torch.where(active, table[1], 0)
        valid = torch.arange(width, device=stream.device)[None] < count[:, None]
        indices = self.rows.index_select(0, positions.clamp_max(len(stream) - 1).flatten())
        x, y = (value.index_select(0, indices).view(len(active), width, -1) for value in (stream, branch))
        sources = (*memory.invariants(self.rewrite), *self.rewrite.results)

        def select_result(value: Tensor) -> Tensor:
            return value.index_select(0, indices).reshape(len(active), width, *value.shape[1:])

        extras: dict[SiteInput, TensorTree] = {
            source: tree_map(select_result, value) if isinstance(source, ResultInput) else value
            for source, value in zip(sources, invariants, strict=True)
        }
        fields, output = self.counted(fields, x, y, count, extras)
        assert memory.recurrence is not None
        changed = dict(memory.recurrence.write_contract.fields)
        for (name, _), pool, slots in zip(memory.fields, self.pools, self.destination_slots(table), strict=True):
            if name in changed:
                copy_pages(
                    fields[name].contiguous(),
                    pool,
                    torch.arange(len(active), device=stream.device),
                    slots.masked_fill(~active, -1),
                )
        copy_pages(
            output.flatten(0, 1).contiguous(),
            written,
            torch.arange(indices.numel(), device=stream.device),
            indices.masked_fill(~valid.flatten(), -1),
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
        memory = self._step_memory
        assert memory.recurrence is not None
        gated = memory.recurrence.gated
        assert gated is not None
        fields = {name: index for index, (name, _) in enumerate(memory.fields)}
        order = tuple(fields[str(key)] for key in gated.state_fields)
        src = torch.stack(tuple(table[2 + index] for index in order))
        destinations = self.destination_slots(table)
        dst = torch.stack(tuple(destinations[index] for index in order)).masked_fill(~active[None], -1)
        active = (dst >= 0).any(dim=0)
        positions = table[0].masked_fill(~active, 0).clamp_max(len(self.rows) - 1)
        indices = self.rows.index_select(0, positions).masked_fill(~active, 0)
        inputs: list[Tensor] = [value.index_select(0, indices).unsqueeze(1) for value in (stream, branch)]
        sources = (*memory.invariants(self.rewrite), *self.rewrite.results)
        for source, value in zip(sources, invariants, strict=True):
            assert isinstance(value, Tensor)
            inputs.append(
                value.index_select(0, indices).unsqueeze(1)
                if isinstance(source, ResultInput)
                else value.unsqueeze(0).expand(len(active), *value.shape)
            )
        outputs = execute_gated_transition(
            gated,
            {key: self.pools[fields[str(key)]] for key in gated.state_fields},
            src,
            dst,
            tuple(inputs),
        )
        tensors: list[Tensor] = []
        for output in outputs:
            if output is None:
                tensors.append(torch.zeros_like(stream[:1]))
                continue
            if not isinstance(output, Tensor):
                raise TypeError("gated residual readout must return a tensor")
            tensors.append(output)
        if tensors:
            copy_pages(
                torch.cat(tensors).contiguous(),
                written,
                torch.arange(len(active), device=stream.device),
                indices.masked_fill(~active, -1),
            )

    def counted(
        self,
        state: dict[str, Tensor],
        x: Tensor,
        y: Tensor,
        count: Tensor,
        extras: Mapping[SiteInput, TensorTree],
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Advance live lanes in a batch, keeping padded rows outside authored transitions."""
        memory = self._step_memory
        batch = _ResidualBatch(self.rewrite, memory, state, x, y, extras)
        if memory.buffered:
            return state, batch.buffered(count)
        if self._exact_width is not None:
            batch.advance(0, x.shape[1], count > 0, span=True)
        else:
            batch.immediate(count)
        return state, batch.output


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
        self.static = x.is_meta or (x.is_cuda and torch.cuda.is_current_stream_capturing())
        self.dims = {source: 0 if isinstance(source, ResultInput) else None for source in extras}
        self.written = (
            tuple(str(key) for key, _ in memory.recurrence.write_contract.fields)
            if memory.recurrence is not None
            else tuple(state)
        )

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

    def buffered(self, count: Tensor) -> Tensor:
        # A partial legacy chunk still emits live readouts, but only a
        # complete chunk may advance the carry.
        width = self.x.shape[1]
        length = self.state["_pending_length"]
        tails = (self.state["_pending_rows_x"], self.state["_pending_rows_y"])
        size = self.memory.chunk
        joined = torch.vmap(partial(prepend_rows, chunk=size))(tails, (self.x, self.y), length)
        self.x, self.y = joined
        self.output = torch.zeros_like(self.x)
        valid = length + count
        trained = torch.div(valid, size, rounding_mode="floor") * size
        for start in range(0, self.x.shape[1], size):
            self.advance(start, start + size, (valid > start) & (count > 0), commit=trained >= start + size)
        indices = torch.arange(width, device=count.device) + length[:, None]
        result = torch.vmap(torch.index_select, in_dims=(0, None, 0))(self.output, 0, indices)
        torch.vmap(save_tail)(tails, joined, length, valid, trained)
        return result

    def advance(
        self,
        start: int,
        end: int,
        active: Tensor,
        *,
        chunk: bool = False,
        span: bool = False,
        commit: Tensor | None = None,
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
            if span:
                return self.memory.run(self.rewrite, self.rewrite.places[0], fields, x, y, inputs)
            return self.memory.invoke(self.rewrite, self.rewrite.places[0], fields, x, y, inputs, chunk=chunk)

        with device_branch(active.any(), share_stream=True):
            inputs = {
                s: tree_map(rows, value) if isinstance(s, ResultInput) else value for s, value in self.extras.items()
            }
            values, updated = torch.vmap(invoke, in_dims=(0, 0, 0, self.dims))(
                {k: v.index_select(0, lanes) for k, v in self.state.items()}, rows(self.x), rows(self.y), inputs
            )
            self.store(self.output[:, start:end], values, lanes, active if self.static else None)
            mask = (active if commit is None else active & commit) if self.static else commit
            for key in self.written:
                self.store(self.state[key], updated[key], lanes, mask)

    def store(self, target: Tensor, value: Tensor, lanes: Tensor, mask: Tensor | None) -> None:
        if self.static:
            assert mask is not None
            target.copy_(torch.where(mask.view(-1, *((1,) * (value.ndim - 1))), value, target))
        else:
            if mask is not None:
                selected = mask.index_select(0, lanes).view(-1, *((1,) * (value.ndim - 1)))
                value = torch.where(selected, value, target.index_select(0, lanes))
            target.index_copy_(0, lanes, value)
