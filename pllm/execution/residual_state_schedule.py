"""Device-counted immediate carry updates over packed request spans."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor
from torch.utils._pytree import tree_map

from pllm.contracts.packed_rows import PackedPhaseRowBatch
from pllm.contracts.state_ref import StateRef
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.gated_transition import execute_gated_transition
from pllm.execution.model_sites import ResidualRewrite, ResultInput, SiteInput, TensorTree
from pllm.execution.ptts.page_bundle import PageBundleArena
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.residual_state import StepMemory
from pllm.execution.site_memory import SiteMemorySchedule, request_spans
from pllm.execution.state_execution import StateTaskContext
from pllm.kernels.page_copy import copy_pages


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
            self.storage.tensors[view.field]
            if view.field in self.storage.sparse
            else view.read(arena.field_pool(memory.carry.resource, view.field), pooled=True)
            for view in self.views
        )
        self.table = torch.zeros((2 + 2 * len(self.views), requests), dtype=torch.long, device=self.pools[0].device)
        self.rows = torch.zeros(rows, dtype=torch.long, device=self.pools[0].device)
        self.staging = PinnedStaging()
        self.row_staging = PinnedStaging()
        self._counts = None
        self._buckets = {}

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
        with self.row_staging.fill(self.rows) as host:
            host[: sum(self._counts)] = tuple(i for group in packed.values() for i in group)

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
                state,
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
            active = table[1] == width
            self._exact_width = width
            try:
                self.bucket(table, active, width, stream, branch, written, invariants)
            finally:
                self._exact_width = None
        return written

    def _can_run_gated(self, width: int) -> bool:
        memory = self._step_memory
        return (
            width == 1
            and not memory.buffered
            and memory.recurrence is not None
            and memory.recurrence.gated is not None
            and (self.storage is None or (not self.storage.sparse and not self.storage.sparse_entries))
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
        if self._can_run_gated(width):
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
        dims = {source: 0 if isinstance(source, ResultInput) else None for source in extras}
        fields, output = torch.vmap(self.counted, in_dims=(0, 0, 0, 0, dims))(fields, x, y, count, extras)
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
        indices = self.rows.index_select(0, table[0].clamp_max(len(self.rows) - 1))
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
        """Bounded masked scan; full chunks commit only when all K rows are live.

        Candidate tails in a padded bucket have no state or output effect. Decode
        uses a width-one bucket, which never evaluates the chunk rule.
        """
        memory = self._step_memory
        if memory.buffered:
            output, state = memory.run_buffered(self.rewrite, self.rewrite.places[0], state, x, y, count, extras)
            return state, output
        if self._exact_width is not None:
            output, state = memory.run(self.rewrite, self.rewrite.places[0], state, x, y, extras)
            return state, output
        changed = dict(memory.recurrence.write_contract.fields) if memory.recurrence is not None else {}
        output = torch.zeros_like(x)

        def call(indices: Tensor, active: Tensor, *, chunk: bool) -> None:
            nonlocal state, output

            def select_result(value: Tensor) -> Tensor:
                return value.index_select(0, indices)

            kwargs = {s: tree_map(select_result, v) if isinstance(s, ResultInput) else v for s, v in extras.items()}
            value, updated = memory.invoke(
                self.rewrite,
                self.rewrite.places[0],
                {k: v.clone() if k in changed else v for k, v in state.items()},
                x.index_select(0, indices),
                y.index_select(0, indices),
                kwargs,
                chunk=chunk,
            )
            state = {k: torch.where(active, updated[k], v) if k in changed else v for k, v in state.items()}
            output = output.index_copy(0, indices, torch.where(active, value, output.index_select(0, indices)))

        if memory.rule is None or len(x) == 1:
            for index in range(len(x)):
                call(torch.arange(index, index + 1, device=x.device), count > index, chunk=False)
        else:
            width = memory.chunk
            full = torch.div(count, width, rounding_mode="floor") * width
            for start in range(0, len(x) - width + 1, width):
                call(torch.arange(start, start + width, device=x.device), count >= start + width, chunk=True)
            for tail in range(min(width - 1, len(x))):
                index = (full + tail).clamp_max(len(x) - 1).reshape(1)
                call(index, full + tail < count, chunk=False)
        return state, output
