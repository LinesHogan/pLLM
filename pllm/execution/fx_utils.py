"""FX graph operations shared by execution-time tracing and lowering."""

from collections.abc import Sequence
from copy import deepcopy
from operator import attrgetter

import torch
from torch._ops import OpOverload
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensor,
    UnsupportedFakeTensorException,
)
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import Argument, Target, map_arg
from torch.utils._pytree import tree_leaves, tree_map_only

FX_TRACE_ERRORS = (
    RuntimeError,
    NotImplementedError,
    ValueError,
    DataDependentOutputException,
    DynamicOutputShapeException,
    UnsupportedFakeTensorException,
)


def aten_op_name(target: Target) -> str:
    """Return the ATen operator name without its namespace or overload."""
    label = str(target)
    return label.split(".")[1] if isinstance(target, OpOverload) and target.namespace == "aten" else ""


def is_functional_op(target: Target, *, aten_only: bool = False) -> bool:
    return (
        isinstance(target, OpOverload)
        and (not aten_only or target.namespace == "aten")
        and not target._schema.is_mutable  # pyright: ignore[reportPrivateUsage]
        and torch.Tag.nondeterministic_seeded not in target.tags
    )


def has_unresolved_device(module: GraphModule, expected_device_type: str | None = None) -> bool:
    """Reject abstract captures and factory devices incompatible with the traced inputs."""

    def unresolved(device: torch.device) -> bool:
        return device.type == "meta" or (expected_device_type is not None and device.type != expected_device_type)

    def unresolved_tensor(value: torch.Tensor) -> bool:
        return isinstance(value, FakeTensor) or unresolved(value.device)

    if any(unresolved_tensor(t) for t in (*module.parameters(), *module.buffers())):
        return True
    for node in module.graph.nodes:
        if node.op == "get_attr":
            value = attrgetter(str(node.target))(module)
            if isinstance(value, torch.Tensor) and unresolved_tensor(value):
                return True
        if any(isinstance(v, torch.device) and unresolved(v) for v in tree_leaves((node.args, node.kwargs))):
            return True
    return False


def rebind_graph_device(module: GraphModule, device: torch.device) -> GraphModule:
    bound = GraphModule(module, deepcopy(module.graph)).to(device)
    for node in bound.graph.nodes:
        node.args = tree_map_only(torch.device, lambda _: device, node.args)
        node.kwargs = tree_map_only(torch.device, lambda _: device, dict(node.kwargs))
    bound.recompile()
    return bound


def cut_graph(
    source: GraphModule, value: Argument, gathered: Sequence[Node] = (), *, negate: bool = False
) -> GraphModule:
    graph = Graph()
    mapping = {n: graph.node_copy(n) for n in source.graph.nodes if n.op == "placeholder"}

    mapping.update({n: graph.placeholder(n.name) for n in gathered})

    def copy(node: Node) -> Node:
        if node not in mapping:
            mapping[node] = graph.node_copy(node, copy)
        return mapping[node]

    result = map_arg(value, copy)
    if negate:
        result = graph.call_function(torch.ops.aten.logical_not.default, (result,))
    graph.output(result)
    return GraphModule(source, graph)
