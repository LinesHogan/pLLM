"""Lower certified residual transitions into entry gathers and compact tensor math for request buckets."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from operator import getitem
from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import Argument, map_arg
from torch.utils._pytree import tree_leaves

from pllm.contracts.write_contract import IndexedSparseWrite
from pllm.execution.cross_step import TransitionAnalysis, transition_outputs

if TYPE_CHECKING:
    from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool


def _index(node: Node) -> Node | None:
    if node.target in (torch.ops.aten.index_select.default, torch.ops.aten.index_copy.default):
        ids = node.args[2]
    else:
        axes = node.args[1]
        if not isinstance(axes, (list, tuple)):
            return None
        ids = axes[-1]
    if isinstance(ids, Node):
        meta = ids.meta.get("val")
        if isinstance(meta, torch.Tensor) and meta.ndim == 1 and meta.dtype in (torch.int64, torch.int32):
            return ids
    return None


def _cut(source: GraphModule, result: Argument, gathered: list[Node]) -> GraphModule:
    graph = Graph()
    inputs = [node for node in source.graph.nodes if node.op == "placeholder"]
    mapping = {node: graph.placeholder(node.name) for node in (*inputs, *gathered)}

    def copy(node: Node) -> Node:
        if node not in mapping:
            mapping[node] = graph.node_copy(node, copy)
        return mapping[node]

    graph.output(map_arg(result, copy))
    return GraphModule(source, graph)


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

    @property
    def staging_bytes_per_row(self) -> int:
        """Two int64 slot IDs and three int64 delta arrays per sparse carry."""
        return sum(8 * (2 + 3 * (mode.max_writes or 0)) for mode in self.writes.values())

    def for_device(self, device: torch.device) -> SparseStepProgram:
        """Bind constants and factory devices privately for this worker before capture."""

        def bind(module: GraphModule) -> GraphModule:
            bound = GraphModule(module, deepcopy(module.graph)).to(device)
            for node in bound.graph.nodes:
                if isinstance(node.kwargs.get("device"), torch.device):
                    node.kwargs = {**node.kwargs, "device": device}
            bound.recompile()
            return bound

        return replace(
            self, reads=tuple(replace(r, indices=bind(r.indices)) for r in self.reads), transition=bind(self.transition)
        )

    def run(
        self,
        arguments: list[torch.Tensor],
        pools: dict[str, SparseEntryPool],
        slots: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        """Evaluate each read-index expression, gather whole entries, then evaluate the output and write values."""
        for read in self.reads:
            pool = pools[read.field]
            ids: torch.Tensor = torch.vmap(read.indices)(*arguments)
            ids = ids.long()
            if read.advanced:
                ids = torch.where(ids < 0, ids + pool.num_entries, ids)
            gathered = pool.gather(slots[read.field], ids)
            arguments.append(gathered.movedim(1, pool.dim + 1).contiguous())
        output, dense, updates = torch.vmap(self.transition)(*arguments)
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
    reads: dict[Node, str] = {}
    updates: dict[str, tuple[Node, Argument]] = {}
    writes: dict[str, IndexedSparseWrite] = {}
    advanced: set[str] = set()
    for name in names:
        mode, updated, incoming = modes.get(name), states[name], fields[name]
        if not isinstance(mode, IndexedSparseWrite) or mode.max_writes is None or not isinstance(updated, Node):
            return None
        # A consumer of the new table (including returning it as the readout) would require a full materialization.
        if any(user.op != "output" for user in updated.users) or updated in tree_leaves(output):
            return None
        if any(v is updated for k, v in states.items() if k != name):
            return None
        ids = _index(updated)
        if ids is None:
            return None
        values = updated.args[-1] if updated.target == torch.ops.aten.index_copy.default else updated.args[2]
        if updated.target == torch.ops.aten.index_put.default:
            advanced.add(name)
        for user in incoming.users:
            if (
                not user.args
                or user.args[0] is not incoming
                or any(value is incoming for value in tree_leaves((user.args[1:], user.kwargs)))
            ):
                return None
            if user is updated:
                continue
            if user.target not in (torch.ops.aten.index_select.default, torch.ops.aten.index.Tensor):
                return None
            if _index(user) is None or not _reads_axis(user, mode.dim, incoming.meta["val"].ndim):
                return None
            reads[user] = name
        updates[name] = ids, values
        writes[name] = mode

    gathered: list[Node] = []
    cuts: list[_Read] = []
    for node in source.graph.nodes:
        if node in reads:
            ids = _index(node)
            assert ids is not None
            cuts.append(_Read(reads[node], _cut(source, ids, gathered), node.target == torch.ops.aten.index.Tensor))
            gathered.append(node)
    dense = {name: value for name, value in states.items() if name not in updates}
    program = SparseStepProgram(
        tuple(cuts), _cut(source, (output, dense, updates), gathered), writes, frozenset(advanced)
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
    except Exception:
        # Shape-only execution is optional; any unsupported batching rule selects dense storage.
        return False
    return True


def _reads_axis(node: Node, dim: int, ndim: int) -> bool:
    axis = node.args[1]
    if node.target == torch.ops.aten.index_select.default:
        return type(axis) is int and axis % ndim == dim
    return isinstance(axis, (tuple, list)) and len(axis) == dim + 1 and all(i is None for i in axis[:-1])
