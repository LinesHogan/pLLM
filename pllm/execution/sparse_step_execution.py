"""Own fixed GPU buffers and execute lowered indexed residual updates on packed token rows."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.utils._pytree import tree_leaves

from pllm.execution.cuda_graph import device_branch
from pllm.execution.model_sites import ResidualRewrite, ResultInput, TensorTree
from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool, SparseWritePlan
from pllm.execution.residual_state import StepMemory
from pllm.execution.sparse_step import SparseStepProgram
from pllm.kernels.page_copy import copy_pages
from pllm.kernels.sparse_entry import sparse_entry_scatter


class SparseStepExecution:
    """Bind a certified token program to its physical pools for one model site."""

    def __init__(
        self,
        rewrite: ResidualRewrite,
        memory: StepMemory,
        program: SparseStepProgram,
        entries: dict[str, SparseEntryPool],
        pools: tuple[Tensor, ...],
        rows: Tensor,
    ) -> None:
        self.program = program.for_device(rows.device)
        self.entries = entries
        self.rows = rows
        self.fields = tuple(name for name, _ in memory.fields)
        self.dense = {name: pool for name, pool in zip(self.fields, pools, strict=True) if name not in entries}
        assert memory.recurrence is not None
        self.changed = dict(memory.recurrence.write_contract.fields)
        self.sources = (*memory.invariants(rewrite), *rewrite.results)
        self.buffers = {
            name: pool.step_buffers(len(rows), int(program.writes[name].max_writes or 0))
            for name, pool in entries.items()
        }
        self.plans: dict[str, SparseWritePlan] = {}

    @property
    def read_buffers(self) -> tuple[Tensor, ...]:
        """Device operands read by a captured model hook."""
        return tuple(t for b in self.buffers.values() for t in (b.sources, b.destinations, b.new_eids))

    @property
    def write_buffers(self) -> tuple[Tensor, ...]:
        """Storage and delta outputs mutated by a captured model hook."""
        return (
            *(t for pool in self.entries.values() for t in (pool.entries, pool.entry_map)),
            *(t for buf in self.buffers.values() for t in (buf.out_replaced, buf.written_ids)),
        )

    def prepare(self, table: npt.NDArray[np.int64], counts: tuple[int, ...]) -> None:
        """Lease entries for actual token rows. Later tokens in each request read its private destination."""
        assert not self.plans
        try:
            for name, pool in self.entries.items():
                field = self.fields.index(name)
                src: list[int] = []
                dst: list[int] = []
                for lane, count in enumerate(counts):
                    before = int(table[2 + field, lane])
                    after = int(table[2 + len(self.fields) + field, lane])
                    src.append(before)
                    src.extend([after if after >= 0 else before] * (count - 1))
                    dst.extend((after,) * count)
                self.plans[name] = pool.prepare_step_into(self.buffers[name], src, dst, sequential=True)
        except Exception:
            self.finish(abort=True)
            raise

    def finish(self, *, abort: bool) -> None:
        """Publish deltas enqueued by replay, or discard the unpublished writes."""
        stream = torch.cuda.current_stream(self.rows.device) if self.rows.is_cuda else None
        for name in tuple(self.plans):
            plan = self.plans[name]
            pool, buffers = self.entries[name], self.buffers[name]
            if abort:
                pool.abort_step(plan, stream)
            else:
                pool.commit_step(plan, buffers.written_ids, buffers.out_replaced, stream)
            del self.plans[name]

    def bucket(
        self,
        table: Tensor,
        active: Tensor,
        width: int,
        x: Tensor,
        y: Tensor,
        written: Tensor,
        invariants: tuple[TensorTree, ...],
    ) -> None:
        """Run fixed-width token waves, preserving read-after-write order within each request."""
        lanes = torch.arange(len(active), device=x.device)
        for step in range(width):
            live = active & (table[1] > step)
            with device_branch(live.any(), share_stream=True):
                # Masked lanes borrow a real token's inputs so authored math sees valid indices.
                exemplar = torch.where(live, lanes, live.long().argmax())
                packed = (table[0] + step).index_select(0, exemplar).clamp_max(len(self.rows) - 1)
                indices = self.rows.index_select(0, packed).clamp(0, len(x) - 1)
                src, dst = table[2:].chunk(2)
                if step:
                    src = torch.where(dst >= 0, dst, src)
                args = self._arguments(src, exemplar, packed, indices, x, y, invariants)
                slots = {name: buf.sources.index_select(0, packed) for name, buf in self.buffers.items()}
                output, dense, updates = self.program.run(args, self.entries, slots)
                for name, value in dense.items():
                    if name in self.changed:
                        copy_pages(
                            value.contiguous(),
                            self.dense[name],
                            lanes,
                            dst[self.fields.index(name)].masked_fill(~live, -1),
                        )
                for name, (ids, values) in updates.items():
                    self._scatter(name, packed, slots[name], ids.long(), values, lanes, live)
                copy_pages(output.squeeze(1).contiguous(), written, lanes, indices.masked_fill(~live, -1))

    def _arguments(
        self,
        sources: Tensor,
        exemplar: Tensor,
        packed: Tensor,
        indices: Tensor,
        x: Tensor,
        y: Tensor,
        invariants: tuple[TensorTree, ...],
    ) -> list[Tensor]:
        arguments = [
            self.dense[name].index_select(0, slots.index_select(0, exemplar).clamp_min(0))
            if name in self.dense
            else packed  # Sparse table placeholders have no users in the extracted graphs.
            for name, slots in zip(self.fields, sources, strict=True)
        ]
        arguments.extend(value.index_select(0, indices).unsqueeze(1) for value in (x, y))
        for source, value in zip(self.sources, invariants, strict=True):
            for leaf in tree_leaves(value):
                assert isinstance(leaf, Tensor)
                if isinstance(source, ResultInput):
                    arguments.append(leaf.index_select(0, indices).unsqueeze(1))
                else:
                    arguments.append(leaf.unsqueeze(0).expand(len(indices), *leaf.shape))
        return arguments

    def _scatter(
        self, name: str, packed: Tensor, slots: Tensor, ids: Tensor, values: Tensor, lanes: Tensor, live: Tensor
    ) -> None:
        pool, buf = self.entries[name], self.buffers[name]
        if name in self.program.advanced_writes:
            ids = torch.where(ids < 0, ids + pool.num_entries, ids)
            target = (*pool.shape[: pool.dim], ids.shape[1], *pool.shape[pool.dim + 1 :])
            values = values.reshape(len(live), *(1,) * (len(target) + 1 - values.ndim), *values.shape[1:]).expand(
                len(live), *target
            )
        values = values.movedim(pool.dim + 1, 1).contiguous()
        replaced = torch.empty_like(ids, memory_format=torch.contiguous_format)
        sparse_entry_scatter(
            pool.entries,
            pool.entry_map,
            slots,
            buf.destinations.index_select(0, packed).masked_fill(~live, -1),
            ids,
            values,
            buf.new_eids.index_select(0, packed),
            replaced,
        )
        destinations = packed.masked_fill(~live, -1)
        copy_pages(ids.contiguous(), buf.written_ids, lanes, destinations)
        copy_pages(replaced, buf.out_replaced, lanes, destinations)
