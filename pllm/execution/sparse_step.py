"""Lower certified residual transitions into entry gathers and compact tensor math for request buckets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from operator import getitem
from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensor,
    FakeTensorMode,
    UnsupportedFakeTensorException,
)
from torch.fx import GraphModule, Node
from torch.fx.node import Argument
from torch.utils._pytree import tree_leaves

from pllm.contracts.write_contract import IndexedSparseWrite
from pllm.execution.cross_step import TransitionAnalysis, transition_outputs
from pllm.execution.indexed_sparse_access import (
    IndexedSparseOp,
    cut_graph,
    indexed_sparse_access,
    proven_in_bounds,
    rebind_graph_device,
)

if TYPE_CHECKING:
    from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool


@dataclass(frozen=True)
class _Read:
    field: str
    indices: GraphModule
    advanced: bool


@dataclass(frozen=True)
class SparseStepProgram:
    """Straight-line token program with sparse table reads cut at their indexed consumers."""

    reads: tuple[_Read, ...]
    transition: GraphModule
    writes: dict[str, IndexedSparseWrite]
    advanced_writes: frozenset[str]
    bounds_proven: frozenset[str]

    @property
    def staging_bytes_per_row(self) -> int:
        """Two int64 slot IDs and three int64 delta arrays per sparse carry."""
        return sum(8 * (2 + 3 * (mode.max_writes or 0)) for mode in self.writes.values())

    def for_device(self, device: torch.device) -> SparseStepProgram:
        """Bind constants and factory devices privately for this worker before capture."""

        return replace(
            self,
            reads=tuple(replace(r, indices=rebind_graph_device(r.indices, device)) for r in self.reads),
            transition=rebind_graph_device(self.transition, device),
        )

    def run(
        self,
        arguments: list[torch.Tensor],
        pools: dict[str, SparseEntryPool],
        slots: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        """Evaluate each read-index expression, gather whole entries, then evaluate the output and write values."""
        args = list(arguments)
        for read in self.reads:
            pool = pools[read.field]
            ids: torch.Tensor = torch.vmap(read.indices)(*args)
            ids = ids.long()
            if read.advanced:
                ids = torch.where(ids < 0, ids + pool.num_entries, ids)
            gathered = pool.gather(slots[read.field], ids, check_bounds=read.field not in self.bounds_proven)
            args.append(gathered.movedim(1, pool.dim + 1).contiguous())
        output, dense, updates = torch.vmap(self.transition)(*args)
        return output, dense, updates


def lower_sparse_step(analysis: TransitionAnalysis, names: tuple[str, ...]) -> SparseStepProgram | None:
    """Prove that every use of the selected tables is an indexed read or their terminal functional replacement."""
    source = analysis.source
    if source is None or not names:
        return None
    if any(
        node.op == "call_function" and node.target is not getitem and not str(node.target).startswith("aten.")
        for node in source.graph.nodes
    ):
        # A custom op with a fake implementation can still synchronize the host in its CUDA kernel.
        return None
    output, states = transition_outputs(source, analysis.state_fields)
    inputs = (n for n in source.graph.nodes if n.op == "placeholder")
    fields = dict(zip(analysis.state_fields, inputs, strict=False))
    modes = dict(analysis.write_contract.fields)
    reads: dict[Node, tuple[str, IndexedSparseOp]] = {}
    updates: dict[str, tuple[Node, Argument]] = {}
    writes: dict[str, IndexedSparseWrite] = {}
    advanced: set[str] = set()
    proven: set[str] = set()
    for name in names:
        mode, updated, incoming = modes.get(name), states[name], fields[name]
        if not isinstance(mode, IndexedSparseWrite) or mode.max_writes is None or not isinstance(updated, Node):
            return None
        # A consumer of the new table (including returning it as the readout) would require a full materialization.
        if any(user.op != "output" for user in updated.users) or updated in tree_leaves(output):
            return None
        if any(v is updated for k, v in states.items() if k != name):
            return None
        ndim = incoming.meta["val"].ndim
        write = indexed_sparse_access(updated, incoming, ndim, mode.dim)
        if write is None or write.kind != "write":
            return None
        if write.advanced:
            advanced.add(name)
        for user in incoming.users:
            if user is updated:
                continue
            read = indexed_sparse_access(user, incoming, ndim, mode.dim)
            if read is None or read.kind != "read":
                return None
            reads[user] = name, read
        count = incoming.meta["val"].shape[write.dim]
        if all(
            proven_in_bounds(access.ids, source, count, advanced=access.advanced)
            for access in (write, *(read for owner, read in reads.values() if owner == name))
        ):
            proven.add(name)
        updates[name] = write.ids, updated.args[2 if write.advanced else 3]
        writes[name] = mode

    gathered: list[Node] = []
    cuts: list[_Read] = []
    for node in source.graph.nodes:
        if node in reads:
            name, read = reads[node]
            cuts.append(_Read(name, cut_graph(source, read.ids, gathered), read.advanced))
            gathered.append(node)
    dense = {name: value for name, value in states.items() if name not in updates}
    program = SparseStepProgram(
        tuple(cuts),
        cut_graph(source, (output, dense, updates), gathered),
        writes,
        frozenset(advanced),
        frozenset(proven),
    )
    return program if _can_batch(program, source, gathered) else None


def _can_batch(program: SparseStepProgram, source: GraphModule, gathered: list[Node]) -> bool:
    # A scalar trace alone does not establish that its math batches, or that constants can move to a worker.
    if any(isinstance(t, FakeTensor) or t.is_meta for t in (*source.buffers(), *source.parameters())):
        return False
    incoming = next(node for node in source.graph.nodes if node.op == "placeholder")
    sample: torch.Tensor = incoming.meta["val"]
    if any(
        isinstance(device := node.kwargs.get("device"), torch.device) and device.type != sample.device.type
        for node in source.graph.nodes
    ):
        return False
    try:
        with FakeTensorMode(allow_non_fake_inputs=True):

            def batch(node: Node) -> torch.Tensor:
                sample: torch.Tensor = node.meta["val"]
                return torch.empty((2, *sample.shape), device=sample.device, dtype=sample.dtype)

            args = [batch(node) for node in source.graph.nodes if node.op == "placeholder"]
            for read, node in zip(program.reads, gathered, strict=True):
                torch.vmap(read.indices)(*args)
                args.append(batch(node))
            torch.vmap(program.transition)(*args)
    except (
        RuntimeError,
        NotImplementedError,
        ValueError,
        DataDependentOutputException,
        DynamicOutputShapeException,
        UnsupportedFakeTensorException,
    ):
        # Shape-only execution is optional; any unsupported batching rule selects dense storage.
        return False
    return True
