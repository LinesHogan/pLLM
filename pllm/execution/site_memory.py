"""Device-indexed chunk schedules for ModelSites' request memories.

PTTS owns the storage and its lifetimes; this module uploads issued write slots and
maps the ordinary counted chunk scan over bounded, compacted request buckets.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx

from pllm.contracts.packed_rows import PackedPhaseRowBatch
from pllm.contracts.state_ref import StateRef
from pllm.contracts.tensor_layout import TensorLayoutSpec
from pllm.execution.cuda_graph import device_branch
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.model_sites import ResidualRewrite, SiteMemory, TensorTree
from pllm.execution.ptts.page_bundle import PageBundleArena
from pllm.execution.ptts.request_state import RequestStateSelection
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.scan_execution import PreparedScan
from pllm.execution.state_execution import StateTaskContext
from pllm.execution.torch_private import compile_math, compiling_method
from pllm.kernels.page_copy import copy_pages

_FIELDS = ("carry", "_pending_rows_x", "_pending_rows_y", "_pending_length")


def request_spans(rows: PackedPhaseRowBatch) -> tuple[tuple[int, int], ...]:
    if not rows.total_rows:
        return ()
    identities = rows.identity_indices
    starts = np.append(0, np.flatnonzero(identities[1:] != identities[:-1]) + 1)
    stops = np.append(starts[1:], rows.total_rows)
    first: list[int] = starts.tolist()
    last: list[int] = stops.tolist()
    return tuple(zip(first, last, strict=True))


def pack_request_spans(
    rows: PackedPhaseRowBatch,
    selection: RequestStateSelection,
    table: npt.NDArray[np.int64],
    row_indices: npt.NDArray[np.int64],
) -> tuple[StateRefs, tuple[int, ...]]:
    """Pack rows by state reference and fill the offset and length of each group."""
    packed: dict[StateRef, list[int]] = {}
    for start, end in request_spans(rows):
        ref = selection.refs[selection.row_states[rows.identity(start)]]
        packed.setdefault(ref, []).extend(range(start, end))
    offset = 0
    for lane, group in enumerate(packed.values()):
        table[0, lane], table[1, lane] = offset, len(group)
        row_indices[offset : offset + len(group)] = group
        offset += len(group)
    return StateRefs.of(tuple(packed)), tuple(map(len, packed.values()))


def dispatch_buckets(
    table: Tensor,
    counts: tuple[int, ...] | None,
    bucket: Callable[[Tensor, Tensor, int, Tensor, Tensor, Tensor, tuple[TensorTree, ...]], None],
    stream: Tensor,
    branch: Tensor,
    invariants: tuple[TensorTree, ...],
) -> Tensor:
    """Compact bounded request spans, skipping wider buckets on decode."""
    written = torch.empty_like(stream)
    table = table[:, : min(len(stream), table.shape[1])]

    def run(widths: tuple[int, ...], lower: int) -> None:
        lengths = table[1]
        capturing = stream.is_cuda and torch.cuda.is_current_stream_capturing()
        # A bucket of width w has at most capacity / (previous width + 1)
        # requests. Thus padding stays bounded even for a large prefill graph.
        for width in widths:
            if not capturing and counts is not None and not any(lower < count <= width for count in counts):
                lower = width
                continue
            active = (lengths > lower) & (lengths <= width)
            order = torch.argsort(~active, stable=True)[: min(len(lengths), len(stream) // (lower + 1))]
            bucket(
                table.index_select(1, order),
                active.index_select(0, order),
                width,
                stream,
                branch,
                written,
                invariants,
            )
            lower = width

    run((1,), 0)
    if len(stream) > 1:
        with device_branch((table[1] > 1).any(), share_stream=True):
            widths = (*tuple(2**p for p in range(1, (len(stream) - 1).bit_length())), len(stream))
            run(widths, 1)
    return written


class SiteMemorySchedule:
    """Stable PTTS pools and one uploaded table of request spans and private write slots."""

    def __init__(self, rewrite: ResidualRewrite, arena: PageBundleArena, requests: int, rows: int) -> None:
        memory = rewrite.memory
        assert isinstance(memory, SiteMemory)
        self._bind(rewrite, memory, arena.pools[memory.carry.resource], requests, rows)
        self.numerics = arena.plan.timeline.tensor_policy.allow_numerical_transforms

    @classmethod
    def for_meta(cls, rewrite: ResidualRewrite, layout: TensorLayoutSpec, rows: int) -> SiteMemorySchedule:
        """Bind one decode row per request to shape-only page storage."""
        memory = rewrite.memory
        assert isinstance(memory, SiteMemory)
        schedule = cls.__new__(cls)
        schedule._bind(
            rewrite, memory, SlotPools(layout, (rows,) * len(layout.fields), torch.device("meta")), rows, rows
        )
        schedule.numerics = False
        schedule._counts = (1,) * rows
        return schedule

    def _bind(self, rewrite: ResidualRewrite, memory: SiteMemory, storage: SlotPools, requests: int, rows: int) -> None:
        self.memory: SiteMemory = memory
        self.name = rewrite.name
        self.update = memory.update(rewrite, rewrite.places[0])
        self.views = (memory.carry.view, *memory.pending)
        self.pools = tuple(view.read(storage.raw_pool(view.field), pooled=True) for view in self.views)
        self.table = torch.zeros((2 + len(self.views), requests), dtype=torch.long, device=self.pools[0].device)
        self.rows = torch.zeros(rows, dtype=torch.long, device=self.pools[0].device)
        self.staging = PinnedStaging()
        self.row_staging = PinnedStaging()
        self._counts: tuple[int, ...] | None = None
        self._buckets: dict[tuple[int, int], Callable[..., tuple[dict[str, Tensor], Tensor]]] = {}

    def prepare(self, rows: PackedPhaseRowBatch, context: StateTaskContext) -> None:
        """Upload host scheduling facts and the exact slots authorized by the pending PTTS write."""
        resource = self.memory.carry.resource
        write = context.pending_write(resource)
        assert write is not None
        _, slots = context.arena.slot_matrix(write, write.after_refs)
        with self.staging.fill(self.table) as host, self.row_staging.fill(self.rows) as row_indices:
            refs, self._counts = pack_request_spans(rows, context.selection.scoped(resource), host, row_indices)
            for index, position in enumerate(write.before_refs.positions(refs)):
                host[2:, index] = slots[position, [view.field for view in self.views]]

    def __call__(self, stream: Tensor, branch: Tensor, invariants: tuple[TensorTree, ...]) -> Tensor:
        return dispatch_buckets(self.table, self._counts, self.bucket, stream, branch, invariants)

    def one(
        self, values: dict[str, Tensor], x: Tensor, y: Tensor, count: Tensor, invariants: tuple[Tensor, ...]
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Run the shared counted scan without changing the authored chunk's shapes."""
        values.update({name: value for name, value in zip(self.update.invariants, invariants, strict=True)})
        values.update(x=x, y=y)
        result = self.update.counted(
            PreparedScan(self.update.step, self.update.chunk), count, values, private_page=True
        )
        return {name: values[name] for name in _FIELDS}, result.output

    def compute(
        self,
        fields: dict[str, Tensor],
        x: Tensor,
        y: Tensor,
        count: Tensor,
        invariants: tuple[Tensor, ...],
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Fuse the mapped chunk math with explicit tensor inputs before model capture."""
        mapped = torch.vmap(self.one, in_dims=(0, 0, 0, 0, None))
        if not x.is_cuda or not self.numerics:
            return mapped(fields, x, y, count, invariants)
        key = len(x), x.shape[1]
        if key not in self._buckets:
            with compiling_method("model-site", self.name):
                body = make_fx(
                    lambda *args: mapped(*args),
                    tracing_mode="fake",
                    _allow_non_fake_inputs=True,
                )(fields, x, y, count, invariants)
                # FX module error formatting walks a traceback generator under Dynamo and masks runtime OOMs.
                function = compile_math(body.forward)
                result = function(fields, x, y, count, invariants)
                self._buckets[key] = function
                return result
        return self._buckets[key](fields, x, y, count, invariants)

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
        """Gather compacted requests, scan padded rows, and scatter only active outputs and writes."""
        invariant_tensors: list[Tensor] = []
        for value in invariants:
            assert isinstance(value, Tensor)
            invariant_tensors.append(value)
        fields = {
            name: pool.index_select(0, slots) for name, pool, slots in zip(_FIELDS, self.pools, table[2:], strict=True)
        }
        fields["_pending_length"].masked_fill_(~active, 0)
        positions = table[0, :, None] + torch.arange(width, device=stream.device)
        count = torch.where(active, table[1], 0)
        valid = torch.arange(width, device=stream.device)[None] < count[:, None]
        indices = self.rows.index_select(0, positions.clamp_max(len(stream) - 1).flatten())
        x, y = (value.index_select(0, indices).view(len(active), width, -1) for value in (stream, branch))
        fields, output = self.compute(fields, x, y, count, tuple(invariant_tensors))
        sources = torch.arange(len(active), device=stream.device)
        for name, pool, slots in zip(_FIELDS, self.pools, table[2:], strict=True):
            if name == "carry" and not self.memory.carry_written:
                continue
            copy_pages(fields[name], pool, sources, slots.masked_fill(~active, -1))
        copy_pages(
            output.flatten(0, 1),
            written,
            torch.arange(indices.numel(), device=stream.device),
            indices.masked_fill(~valid.flatten(), -1),
        )
