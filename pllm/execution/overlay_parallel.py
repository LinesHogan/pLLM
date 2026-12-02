"""Prove projection updates commute with feature slicing before backend installation.

Authoring calls this with global and rank-local fake tensors. Only a conservative
set of ATen operations is admitted; execution adds no checks or collectives.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod
from operator import getitem
from typing import Literal

import torch
from torch._ops import OpOverload
from torch.fx import Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.node import Argument, map_arg
from torch.utils._pytree import tree_flatten, tree_leaves

from pllm.contracts.parameter_overlay import ParameterOverlayOperator, ProjectionDelta
from pllm.execution.binding_base import Field
from pllm.execution.declaration import Dimensions
from pllm.execution.tensor_frame import UpdateOutput

ShardRole = int | Literal["partial"] | None
_STRUCTURAL = frozenset({"t", "transpose", "permute", "unsqueeze", "squeeze", "detach", "clone", "alias", "_to_copy"})
_PARTIAL_LINEAR_UNARY = _STRUCTURAL | {"neg", "view", "_unsafe_view", "reshape", "slice"}


def _axis(whole: Argument, local: Argument, size: int) -> int | None:
    if not isinstance(whole, torch.Tensor) or not isinstance(local, torch.Tensor):
        raise _reject("non-tensor result")
    if whole.ndim != local.ndim or whole.dtype != local.dtype:
        raise _reject("shape-dependent rank or dtype")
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


_SIZES_AT_ZERO = {"ones", "zeros", "full"}
_SIZES_AT_ONE = {"view", "_unsafe_view", "reshape", "expand", "new_full", "new_ones", "new_zeros"}


def _shape_factory(node: Node) -> bool:
    """Factories borrow shape/device metadata without consuming the source's values."""
    return str(node.target).startswith(
        (
            "aten.new_full.",
            "aten.new_ones.",
            "aten.new_zeros.",
            "aten.zeros_like.",
            "aten.ones_like.",
            "aten.full_like.",
        )
    )


def _value_nodes(nodes: tuple[Node, ...]) -> set[Node]:
    live = {node for node in nodes if node.op == "output" or node.is_impure()}
    for node in reversed(nodes):
        if node in live:
            dependencies = tree_leaves((node.args[1:], node.kwargs)) if _shape_factory(node) else node.all_input_nodes
            live.update(arg for arg in dependencies if isinstance(arg, Node))
    return live


_LINEAR_DIV = (torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)


def _narrows_float(source: torch.Tensor, result: torch.Tensor) -> bool:
    src, dst = torch.finfo(source.dtype), torch.finfo(result.dtype)
    return dst.bits < src.bits or dst.max < src.max or dst.eps > src.eps


def _partial_role(name: str, a: Node, roles: Mapping[Node, ShardRole]) -> Literal["partial"] | None:
    """Return 'partial' only when an op produces or linearly preserves an additive rank-local sum."""
    op = a.target
    if not isinstance(op, OpOverload) or op._schema.is_mutable:  # pyright: ignore[reportPrivateUsage]
        return None
    result = a.meta.get("val")
    if not isinstance(result, torch.Tensor) or not result.is_floating_point():
        return None
    # Preserve operand multiplicity so nonlinear self-products like `z * z` see two partial inputs.
    tensor_inputs = tuple(
        arg
        for arg in (*tree_leaves(a.args), *tree_leaves(a.kwargs))
        if isinstance(arg, Node) and isinstance(arg.meta.get("val"), torch.Tensor)
    )
    input_roles = tuple(roles.get(node) for node in tensor_inputs)
    for node, role in zip(tensor_inputs, input_roles, strict=True):
        source: torch.Tensor = node.meta["val"]
        if role == "partial" and (not source.is_floating_point() or _narrows_float(source, result)):
            return None
    if name in ("mm", "bmm") and len(tensor_inputs) == 2:
        lhs, rhs = tensor_inputs
        lhs_role, rhs_role = input_roles
        lhs_val: torch.Tensor = lhs.meta["val"]
        rhs_val: torch.Tensor = rhs.meta["val"]
        if (
            lhs_role == lhs_val.ndim - 1
            and rhs_role == rhs_val.ndim - 2
            and lhs_val.is_floating_point()
            and rhs_val.is_floating_point()
            and not _narrows_float(lhs_val, result)
            and not _narrows_float(rhs_val, result)
        ):
            return "partial"
        if (lhs_role == "partial" and rhs_role is None) or (lhs_role is None and rhs_role == "partial"):
            return "partial"
        return None
    if name == "sum" and len(tensor_inputs) == 1 and isinstance(input_roles[0], int):
        val: torch.Tensor = tensor_inputs[0].meta["val"]
        if not val.is_floating_point() or _narrows_float(val, result):
            return None
        axes = _selected_dimensions(a, val.ndim) or range(val.ndim)
        return "partial" if input_roles[0] in axes else None
    if not any(role == "partial" for role in input_roles) or any(isinstance(role, int) for role in input_roles):
        return None
    if name in ("add", "sub"):
        return (
            "partial"
            if len(a.args) >= 2 and len(tensor_inputs) == 2 and all(r == "partial" for r in input_roles)
            else None
        )
    if name == "mul":
        return "partial" if input_roles.count("partial") == 1 else None
    if name == "div":
        return (
            "partial"
            if op in _LINEAR_DIV
            and a.kwargs.get("rounding_mode") is None
            and input_roles[0] == "partial"
            and all(r is None for r in input_roles[1:])
            else None
        )
    if name in _PARTIAL_LINEAR_UNARY and len(tensor_inputs) == 1:
        return "partial"
    return None


def _same_arguments(whole: Argument, local: Argument) -> bool:
    values, structure = tree_flatten(whole)
    parts, part_structure = tree_flatten(local)
    # Python equality alone conflates bools, integers, floats and the two signs of zero.
    return structure == part_structure and all(
        type(x) is type(y) and (x.hex() == y.hex() if isinstance(x, float) else x == y)
        for x, y in zip(values, parts, strict=True)
    )


def _check_arguments(a: Node, b: Node, correspondence: Mapping[Node, Node], size: int) -> None:
    args = map_arg(a.args, correspondence.__getitem__)
    if not _same_arguments(map_arg(a.kwargs, correspondence.__getitem__), b.kwargs):
        raise _reject(str(a.target))
    if _same_arguments(args, b.args):
        return
    label = str(a.target)
    name = label.split(".")[1] if isinstance(a.target, OpOverload) else ""
    if name not in _SIZES_AT_ZERO | _SIZES_AT_ONE:
        raise _reject(label)
    index = int(name in _SIZES_AT_ONE)
    whole: torch.Tensor = a.meta["val"]
    local: torch.Tensor = b.meta["val"]
    axis = _axis(whole, local, size)
    shape, part = args[index], b.args[index]
    if (
        axis is None
        or not isinstance(shape, (tuple, list))
        or not isinstance(part, (tuple, list))
        or len(shape) != len(part)
        or len(shape) != whole.ndim
        or shape[axis] != whole.shape[axis]
        or part[axis] != local.shape[axis]
        or shape[:axis] != part[:axis]
        or shape[axis + 1 :] != part[axis + 1 :]
        or not _same_arguments(args[:index] + args[index + 1 :], b.args[:index] + b.args[index + 1 :])
    ):
        raise _reject(label)


_PARTITIONS = {"split", "split_with_sizes", "chunk", "unbind"}
_DIMENSIONAL_TUPLES = _PARTITIONS | {"min", "max", "var_mean", "sort", "topk"}


def _selected_dimensions(node: Node, ndim: int) -> tuple[int, ...]:
    """Normalize the overload's positional, keyword-only or default dim against the input rank."""
    op = node.target
    assert isinstance(op, OpOverload)
    for index, parameter in enumerate(op._schema.arguments):  # pyright: ignore[reportPrivateUsage]
        if parameter.name == "dim":
            dim: Argument = (
                node.args[index] if index < len(node.args) else node.kwargs.get("dim", parameter.default_value)
            )
            if isinstance(dim, int):
                return (dim % ndim,)
            if isinstance(dim, (list, tuple)):
                axes = tuple(d % ndim for d in dim if isinstance(d, int))
                if len(axes) == len(dim):
                    return axes
            if dim is not None:
                raise _reject(str(node.target))
    return ()


def _tuple_roles(node: Node, axes: tuple[int | None, ...], roles: Mapping[Node, ShardRole]) -> tuple[ShardRole, ...]:
    op = node.target
    label = str(op)
    inputs = node.all_input_nodes
    if not inputs or any(source not in roles for source in inputs):
        raise _reject(label)
    if all(roles[source] is None for source in inputs):
        if any(axis is not None for axis in axes):
            raise _reject(label)
        return axes
    name = label.split(".")[1] if isinstance(op, OpOverload) else ""
    source = inputs[0]
    role = roles[source]
    if role is None or any(roles[extra] is not None for extra in inputs[1:]):
        raise _reject(label)
    if role == "partial":
        if not isinstance(op, OpOverload) or op._schema.is_mutable:  # pyright: ignore[reportPrivateUsage]
            raise _reject(label)
        if name in _PARTITIONS and all(axis is None for axis in axes):
            return tuple("partial" for _ in axes)
        raise _reject(label)
    value: torch.Tensor = source.meta["val"]
    if name == "native_layer_norm":
        shape = node.args[1]
        if not isinstance(shape, (list, tuple)) or role >= value.ndim - len(shape):
            raise _reject(label)
    else:
        # These operators inspect, partition or reorder the entire selected dimension.
        dims = _selected_dimensions(node, value.ndim) if name in _DIMENSIONAL_TUPLES else ()
        if not dims or role in dims:
            raise _reject(label)
    if any(axis is None for axis in axes):
        raise _reject(label)
    return axes


def _tensor_role(
    a: Node,
    value: torch.Tensor,
    axis: int | None,
    roles: Mapping[Node, ShardRole],
    elements: Mapping[Node, tuple[ShardRole, ...]],
) -> ShardRole:
    op = a.target
    label = str(op)
    if a.op != "call_function":
        return axis
    if op is getitem:
        source, index = a.args
        if not isinstance(source, Node) or source not in elements or not isinstance(index, int):
            raise _reject(label)
        return elements[source][index]
    if _shape_factory(a):
        if any(isinstance(arg, Node) and roles[arg] is not None for arg in tree_leaves((a.args[1:], a.kwargs))):
            raise _reject(label)
        return axis
    if any(node not in roles for node in a.all_input_nodes):
        raise _reject(label)
    inputs = tuple(node for node in a.all_input_nodes if roles.get(node) is not None)
    if not inputs and axis is None:
        return axis
    if not isinstance(op, OpOverload):
        raise _reject(label)
    name = label.split(".")[1]
    if axis is None:
        partial_role = _partial_role(name, a, roles)
        if partial_role is None:
            raise _reject(label)
        return partial_role
    if any(roles.get(node) == "partial" for node in inputs):
        raise _reject(label)
    if name in ("view", "_unsafe_view", "reshape"):
        source = inputs[0] if inputs else None
        if source is None:
            raise _reject(label)
        tensor: torch.Tensor = source.meta["val"]
        source_axis = roles[source]
        assert isinstance(source_axis, int)
        if prod(tensor.shape[:source_axis]) != prod(value.shape[:axis]):
            raise _reject(label)
    elif name == "expand":
        # Autograd broadcasts replicated output gradients over each rank's output slice.
        source = a.all_input_nodes[0]
        source_axis = roles.get(source)
        if isinstance(source_axis, int):
            source_value: torch.Tensor = source.meta["val"]
            if axis != source_axis + value.ndim - source_value.ndim:
                raise _reject(label)
    elif name == "slice" and inputs:
        tensor = inputs[0].meta["val"]
        full_slice = a.args[2:] == (0, 9223372036854775807)
        if roles[inputs[0]] in _selected_dimensions(a, tensor.ndim) and not full_slice:
            raise _reject(label)
    elif not (
        name in _STRUCTURAL
        or name in ("mm", "bmm", "addmm", "sum", "mean", "copy_", "zeros", "ones", "full")
        or torch.Tag.pointwise in op.tags
    ):
        raise _reject(label)
    return axis


def _check_graphs(
    whole: tuple[Node, ...],
    local: tuple[Node, ...],
    size: int,
    *,
    allow_partial_outputs: tuple[bool, ...] = (),
) -> None:
    if len(whole) != len(local):
        raise _reject("shape-dependent control flow")
    live = _value_nodes(whole)
    correspondence: dict[Node, Node] = {}
    roles: dict[Node, ShardRole] = {}
    elements: dict[Node, tuple[ShardRole, ...]] = {}
    for a, b in zip(whole, local, strict=True):
        label = str(a.target)
        op = a.target
        if a.op != b.op or a.target != b.target:
            raise _reject(label)
        _check_arguments(a, b, correspondence, size)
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
            outs = tree_leaves(a.args)
            for index, node in enumerate(outs):
                if not isinstance(node, Node):
                    continue
                allowed = index < len(allow_partial_outputs) and allow_partial_outputs[index]
                if node not in roles:
                    raise _reject(label)
                role = roles[node]
                if allowed and role != "partial":
                    raise _reject("replicated readout on row-parallel projection")
                if not allowed and role == "partial":
                    raise _reject("partial sum outside row-parallel readout")
            continue
        value: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor] | None = a.meta.get("val")
        part: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor] | None = b.meta.get("val")
        if isinstance(value, (tuple, list)) and isinstance(part, (tuple, list)):
            if len(value) != len(part):
                raise _reject(label)
            axes = tuple(_axis(x, y, size) for x, y in zip(value, part, strict=True))
            elements[a] = _tuple_roles(a, axes, roles)
            continue
        if not isinstance(value, torch.Tensor) or not isinstance(part, torch.Tensor):
            raise _reject(label)
        axis = _axis(value, part, size)
        roles[a] = _tensor_role(a, value, axis, roles, elements)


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
            return (result[0], result[1])
        assert isinstance(result, UpdateOutput)
        return (
            *(bound[key] for key, source in self.arguments.items() if source in self.fields),
            result.changed,
            result.update_count,
            result.trained_rows,
            result.output,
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
        row_parallel = projection.input_partitions > 1
        bound_fields = sum(1 for source in arguments.values() if source in fields)
        allow_partial = (
            ()
            if gradient
            else (False, row_parallel)
            if chunked
            else (*(False for _ in range(bound_fields)), False, False, False, row_parallel)
        )
        try:
            _check_graphs(
                tuple(graphs[0].nodes),
                tuple(graphs[1].nodes),
                projection.partitions,
                allow_partial_outputs=allow_partial,
            )
        except ValueError as error:
            message = f"{projection.target}: {error}"
            if effect.operator is ParameterOverlayOperator.LOW_RANK_ADD:
                factor = effect.factors[0 if projection.output_partitions > 1 else 1]
                message += f". Keep replicated factor {factor!r} frozen when its gradient reduces feature shards"
            raise ValueError(message) from error
