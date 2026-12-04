"""Prove projection updates commute with feature slicing before backend installation.

Authoring calls this with global and rank-local fake tensors. Only a conservative
set of ATen operations is admitted; execution adds no checks or collectives.
"""

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import cast

import torch
from torch._ops import OpOverload
from torch.fx import Node
from torch.fx.experimental.proxy_tensor import make_fx

from pllm.contracts.parameter_overlay import ParameterOverlayOperator, ProjectionDelta
from pllm.execution.binding_base import Field
from pllm.execution.declaration import Dimensions
from pllm.execution.tensor_frame import UpdateOutput


def _axis(whole: torch.Tensor, local: torch.Tensor, size: int) -> int | None:
    axes = tuple(i for i, (a, b) in enumerate(zip(whole.shape, local.shape, strict=True)) if a != b)
    if not axes:
        return None
    if len(axes) != 1 or whole.shape[axes[0]] != local.shape[axes[0]] * size:
        raise ValueError("TP updates must preserve one contiguous feature shard")
    return axes[0]


def _reject(operation: str) -> ValueError:
    return ValueError(
        f"TP projection update is not shard-local at {operation}; its update/gradient needs other ranks' shards "
        "or an unproved operation. Use a shard-local update or tensor_parallel_size=1"
    )


def _shape_factory(node: Node) -> bool:
    """Factories borrow shape/device metadata without consuming the source's values."""
    return str(node.target) in {
        "aten.new_zeros.default",
        "aten.new_ones.default",
        "aten.new_full.default",
        "aten.zeros_like.default",
        "aten.ones_like.default",
        "aten.full_like.default",
    }


def _live_nodes(nodes: tuple[Node, ...]) -> tuple[Node, ...]:
    live = {node for node in nodes if node.op == "output" or node.is_impure()}
    for node in reversed(nodes):
        if node in live and not _shape_factory(node):
            live.update(node.all_input_nodes)
    return tuple(node for node in nodes if node in live)


_Element = torch.Tensor | int | float | None
_Value = _Element | tuple[_Element, ...] | list[_Element]


def _element_axes(
    node: Node,
    value: Sequence[_Element],
    part: Sequence[_Element],
    size: int,
    axes: Mapping[Node, int | None],
) -> tuple[int | None, ...]:
    """Prove each result independently before a getitem may borrow its placement."""
    label = str(node.target)
    if len(value) != len(part):
        raise _reject(label)
    expected = None
    if any(axes[source] is not None for source in node.all_input_nodes):
        # Splitting along an unpartitioned dimension selects identical ranges on every rank.
        if len(node.all_input_nodes) != 1 or label not in (
            "aten.split.Tensor",
            "aten.split_with_sizes.default",
            "aten.unbind.int",
        ):
            raise _reject(label)
        source = node.all_input_nodes[0]
        axis = axes[source]
        tensor: torch.Tensor = source.meta["val"]
        dim_arg = 1 if label == "aten.unbind.int" else 2
        dim = node.args[dim_arg] if len(node.args) > dim_arg else node.kwargs.get("dim", 0)
        if axis is None or not isinstance(dim, int) or dim % tensor.ndim == axis:
            raise _reject(label)
        expected = axis - int(label == "aten.unbind.int" and dim % tensor.ndim < axis)
    placements: list[int | None] = []
    for element, shard in zip(value, part, strict=True):
        if not isinstance(element, torch.Tensor) or not isinstance(shard, torch.Tensor):
            raise _reject(label)
        axis = _axis(element, shard, size)
        if axis != expected:
            raise _reject(label)
        placements.append(axis)
    return tuple(placements)


def _matches(x: object, y: object, correspondence: Mapping[Node, Node]) -> bool:
    if isinstance(x, Node):
        return isinstance(y, Node) and correspondence.get(x) is y
    if type(x) is not type(y):
        return False
    if isinstance(x, (tuple, list)):
        left, right = cast(Sequence[object], x), cast(Sequence[object], y)
        return len(left) == len(right) and all(_matches(a, b, correspondence) for a, b in zip(left, right))
    if isinstance(x, Mapping):
        lhs, rhs = cast(Mapping[str, object], x), cast(Mapping[str, object], y)
        return lhs.keys() == rhs.keys() and all(_matches(item, rhs[key], correspondence) for key, item in lhs.items())
    if isinstance(x, slice) and isinstance(y, slice):
        a, b = cast("slice[object, object, object]", x), cast("slice[object, object, object]", y)
        return _matches((a.start, a.stop, a.step), (b.start, b.stop, b.step), correspondence)
    return x == y


def _check_arguments(a: Node, b: Node, axis: int | None, size: int, correspondence: Mapping[Node, Node]) -> None:
    """Only an explicit result shape can vary, and only along the result's shard axis."""
    label = str(a.target)
    if len(a.args) != len(b.args) or a.kwargs.keys() != b.kwargs.keys():
        raise _reject(label)
    op = a.target
    schema = op._schema.arguments if isinstance(op, OpOverload) else ()  # pyright: ignore[reportPrivateUsage]
    arguments = [(schema[i].name if schema else "", x, y) for i, (x, y) in enumerate(zip(a.args, b.args, strict=True))]
    arguments.extend((key, x, b.kwargs[key]) for key, x in a.kwargs.items())
    for name, x, y in arguments:
        if _matches(x, y, correspondence):
            continue
        if (
            schema
            and name in ("shape", "size")
            and axis is not None
            and isinstance(x, (tuple, list))
            and isinstance(y, (tuple, list))
            and type(x) is type(y)
            and len(x) == len(y)
            and axis < len(x)
            and type(x[axis]) is int
            and type(width := y[axis]) is int
            and x[axis] == width * size
            and _matches(x[:axis], y[:axis], correspondence)
            and _matches(x[axis + 1 :], y[axis + 1 :], correspondence)
        ):
            continue
        raise _reject(label)


def _check_tensor(a: Node, value: torch.Tensor, axis: int | None, axes: Mapping[Node, int | None]) -> None:
    """Check a single tensor result against its operands' shard axes."""
    op = a.target
    label = str(op)
    structural = {"t", "transpose", "permute", "unsqueeze", "squeeze", "detach", "clone", "alias", "_to_copy"}
    if a.op != "call_function":
        return
    if not isinstance(op, OpOverload):
        raise _reject(label)
    if _shape_factory(a):
        return
    inputs = tuple(node for node in a.all_input_nodes if axes[node] is not None)
    if not inputs and axis is None:
        return
    name = label.split(".")[1]
    if axis is None:
        raise _reject(label)
    if name in ("view", "_unsafe_view", "reshape"):
        source = inputs[0] if inputs else None
        if source is None:
            raise _reject(label)
        tensor: torch.Tensor = source.meta["val"]
        source_axis = axes[source]
        assert source_axis is not None
        if prod(tensor.shape[:source_axis]) != prod(value.shape[:axis]):
            raise _reject(label)
    elif name == "expand":
        # Autograd broadcasts replicated output gradients over each rank's output slice.
        source = a.all_input_nodes[0]
        source_axis = axes[source]
        if source_axis is not None:
            source_value: torch.Tensor = source.meta["val"]
            if axis != source_axis + value.ndim - source_value.ndim:
                raise _reject(label)
    elif (
        name in structural
        or name in ("mm", "bmm", "addmm", "sum", "mean", "slice", "copy_")
        or torch.Tag.pointwise in op.tags
    ):
        if name == "slice" and inputs and a.args[1] == axes[inputs[0]]:
            if a.args[2:] != (0, 9223372036854775807):
                raise _reject(label)
    elif name not in ("zeros", "zeros_like", "ones", "ones_like", "full", "full_like"):
        raise _reject(label)


def _check_graphs(whole: tuple[Node, ...], local: tuple[Node, ...], size: int) -> None:
    if len(whole) != len(local):
        raise _reject("shape-dependent control flow")
    live = set(_live_nodes(whole))
    correspondence: dict[Node, Node] = {}
    axes: dict[Node, int | None] = {}
    elements: dict[Node, tuple[int | None, ...]] = {}
    for a, b in zip(whole, local, strict=True):
        label = str(a.target)
        op = a.target
        if a.op != b.op or a.target != b.target:
            raise _reject(label)
        value: _Value = a.meta.get("val")
        part: _Value = b.meta.get("val")
        axis = _axis(value, part, size) if isinstance(value, torch.Tensor) and isinstance(part, torch.Tensor) else None
        _check_arguments(a, b, axis, size, correspondence)
        correspondence[a] = b
        if a not in live:
            continue
        # FX can give different tensor literals identical names after shape-dependent branches.
        if a.op == "get_attr":
            raise _reject(
                "tensor constants; use Python scalars, new_full/new_ones, or declared replicated state fields"
            )
        if isinstance(op, OpOverload) and torch.Tag.nondeterministic_seeded in op.tags:
            raise _reject("random updates; use deterministic shard-local math")
        if a.op == "output":
            continue
        if op is operator.getitem and isinstance(source := a.args[0], Node) and source in elements:
            index = a.args[1]
            if (
                not isinstance(index, int)
                or not isinstance(value, torch.Tensor)
                or not isinstance(part, torch.Tensor)
                or axis != elements[source][index]
            ):
                raise _reject(label)
            axes[a] = elements[source][index]
            continue
        if any(source in elements for source in a.all_input_nodes):
            raise _reject(label)
        if isinstance(value, (tuple, list)) and isinstance(part, (tuple, list)):
            elements[a] = _element_axes(a, value, part, size, axes)
            continue
        if not isinstance(value, torch.Tensor) or not isinstance(part, torch.Tensor):
            raise _reject(label)
        axes[a] = axis
        _check_tensor(a, value, axis, axes)


@dataclass(frozen=True)
class _Update:
    function: Callable[..., UpdateOutput | tuple[torch.Tensor, torch.Tensor] | torch.Tensor]
    arguments: Mapping[str, str]
    fields: tuple[str, ...]
    applied_fields: tuple[str, ...]
    gradient: bool
    chunked: bool

    def __call__(self, *values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        bound = dict(zip(self.arguments, values, strict=True))
        if self.gradient:
            parameters = {key: bound[key] for key, source in self.arguments.items() if source in self.applied_fields}
            constants = {key: value for key, value in bound.items() if key not in parameters}

            def loss(parameters: dict[str, torch.Tensor]) -> torch.Tensor:
                result = self.function(**parameters, **constants)
                assert isinstance(result, torch.Tensor)
                return result.sum()

            return tuple(torch.func.grad(loss)(parameters).values())
        result = self.function(**bound)
        if self.chunked:
            assert isinstance(result, tuple)
            return (result[0],)
        assert isinstance(result, UpdateOutput)
        return (
            *(bound[key] for key, source in self.arguments.items() if source in self.fields),
            result.changed,
            result.update_count,
            result.trained_rows,
        )


def admit_update(
    function: Callable[..., UpdateOutput | tuple[torch.Tensor, torch.Tensor] | torch.Tensor],
    fields: Mapping[str, Field],
    effect: ProjectionDelta,
    dimensions: Dimensions,
    arguments: Mapping[str, str],
    invariants: Mapping[str, tuple[torch.Tensor, ...]],
    *,
    gradient: bool,
    chunked: bool,
) -> None:
    """Reject an update whose fields or gradients depend on another feature shard.

    Trace just the updated fields, pruning the projection readout. In particular a
    reconstruction error contracts the input shard before updating either factor,
    while a target/input outer product preserves the input-feature axis.
    """
    if dimensions.tensor_parallel_size == 1:
        return
    update = _Update(function, arguments, tuple(fields), effect.applied_fields, gradient, chunked)
    for index, projection in enumerate(dimensions.projections(effect.targets)):
        samples: list[tuple[torch.Tensor, ...]] = []
        for inputs, outputs in (projection.global_shape, (projection.input_size, projection.output_size)):
            widths = {
                "input": (3, inputs),
                "target": (3, projection.target_size),
                "weight": (outputs, inputs),
                "embedding": (3, dimensions.hidden_size),
                "prompt_end": (),
            }
            values = {
                key: torch.empty(
                    field.size(inputs, outputs),
                    device="meta",
                    dtype=dimensions.dtype.torch if field.dtype in (None, "auto") else field.dtype,
                )
                for key, field in fields.items()
            }
            values.update(
                {key: torch.empty(shape, dtype=dimensions.dtype.torch, device="meta") for key, shape in widths.items()}
            )
            values.update({key: tensors[index] for key, tensors in invariants.items()})
            samples.append(tuple(values[source] for source in arguments.values()))

        graphs = [make_fx(update, tracing_mode="fake")(*sample).graph for sample in samples]
        for graph in graphs:
            graph.eliminate_dead_code()
        try:
            _check_graphs(tuple(graphs[0].nodes), tuple(graphs[1].nodes), projection.partitions)
        except ValueError as error:
            message = f"{projection.target}: {error}"
            if effect.operator is ParameterOverlayOperator.LOW_RANK_ADD:
                factor = effect.factors[0 if projection.output_partitions > 1 else 1]
                message += f". Keep replicated factor {factor!r} frozen when its gradient reduces feature shards"
            raise ValueError(message) from error
