"""Prove projection updates commute with feature slicing before backend installation.

Authoring calls this with global and rank-local fake tensors. Only a conservative
set of ATen operations is admitted; execution adds no checks or collectives.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod
from typing import Literal

import torch
from torch._ops import OpOverload
from torch.fx import Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_leaves

from pllm.contracts.parameter_overlay import ParameterOverlayOperator, ProjectionDelta
from pllm.execution.binding_base import Field
from pllm.execution.declaration import Dimensions
from pllm.execution.tensor_frame import UpdateOutput

ShardRole = int | Literal["partial"] | None
_STRUCTURAL = frozenset({"t", "transpose", "permute", "unsqueeze", "squeeze", "detach", "clone", "alias", "_to_copy"})
_PARTIAL_LINEAR_UNARY = _STRUCTURAL | {"neg", "view", "_unsafe_view", "reshape", "slice"}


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
    return str(node.target).startswith(("aten.new_", "aten.zeros_like", "aten.ones_like", "aten.full_like"))


def _live_nodes(nodes: tuple[Node, ...]) -> tuple[Node, ...]:
    live = {node for node in nodes if node.op == "output" or node.is_impure()}
    for node in reversed(nodes):
        if node in live and not _shape_factory(node):
            live.update(node.all_input_nodes)
    return tuple(node for node in nodes if node in live)


_LINEAR_DIV = (torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)


def _partial_role(name: str, a: Node, b: Node, roles: Mapping[Node, ShardRole]) -> Literal["partial"] | None:
    """Return 'partial' only when an op produces or linearly preserves an additive rank-local sum."""
    if str(a.args) != str(b.args) or str(a.kwargs) != str(b.kwargs):
        return None
    # Preserve operand multiplicity so nonlinear self-products like `z * z` see two partial inputs.
    tensor_inputs = tuple(
        arg
        for arg in (*tree_leaves(a.args), *tree_leaves(a.kwargs))
        if isinstance(arg, Node) and isinstance(arg.meta.get("val"), torch.Tensor)
    )
    input_roles = tuple(roles.get(node) for node in tensor_inputs)
    if name in ("mm", "bmm") and len(tensor_inputs) == 2:
        lhs, rhs = tensor_inputs
        lhs_role, rhs_role = input_roles
        lhs_val: torch.Tensor = lhs.meta["val"]
        rhs_val: torch.Tensor = rhs.meta["val"]
        if lhs_role == lhs_val.ndim - 1 and rhs_role == rhs_val.ndim - 2:
            return "partial"
        if (lhs_role == "partial" and rhs_role is None) or (lhs_role is None and rhs_role == "partial"):
            return "partial"
        return None
    if name == "sum" and len(tensor_inputs) == 1 and isinstance(input_roles[0], int):
        dims = a.args[1] if len(a.args) > 1 else None
        val: torch.Tensor = tensor_inputs[0].meta["val"]
        axes: tuple[int, ...] = (
            tuple(range(val.ndim))
            if dims is None
            else tuple(d % val.ndim for d in dims if isinstance(d, int))
            if isinstance(dims, (tuple, list))
            else ()
        )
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
            if a.target in _LINEAR_DIV
            and a.kwargs.get("rounding_mode") is None
            and input_roles[0] == "partial"
            and all(r is None for r in input_roles[1:])
            else None
        )
    if name in _PARTIAL_LINEAR_UNARY and len(tensor_inputs) == 1:
        return "partial"
    return None


def _check_graphs(
    whole: tuple[Node, ...],
    local: tuple[Node, ...],
    size: int,
    *,
    allow_partial_outputs: tuple[bool, ...] = (),
) -> None:
    if len(whole) != len(local):
        raise _reject("shape-dependent control flow")
    roles: dict[Node, ShardRole] = {}
    for a, b in zip(whole, local, strict=True):
        label = str(a.target)
        op = a.target
        if a.op != b.op or a.target != b.target:
            raise _reject(label)
        # FX can give different tensor literals identical names after shape-dependent branches.
        if a.op == "get_attr":
            raise _reject(
                "tensor constants; use Python scalars, new_full/new_ones, or declared replicated state fields"
            )
        if isinstance(op, OpOverload) and torch.Tag.nondeterministic_seeded in op.tags:
            raise _reject("random updates; use deterministic shard-local math")
        if a.op == "output":
            outs = a.args[0] if a.args and isinstance(a.args[0], tuple) else ()
            for index, node in enumerate(outs):
                if not isinstance(node, Node):
                    continue
                allowed = index < len(allow_partial_outputs) and allow_partial_outputs[index]
                role = roles.get(node)
                if allowed and role != "partial":
                    raise _reject("replicated readout on row-parallel projection")
                if not allowed and role == "partial":
                    raise _reject("partial sum outside row-parallel readout")
            continue
        value: torch.Tensor | tuple[torch.Tensor, ...] | None = a.meta.get("val")
        part: torch.Tensor | tuple[torch.Tensor, ...] | None = b.meta.get("val")
        if not isinstance(value, torch.Tensor) or not isinstance(part, torch.Tensor):
            continue
        axis = _axis(value, part, size)
        roles[a] = axis
        if a.op != "call_function":
            continue
        if _shape_factory(a):
            start = 2 if str(a.target).startswith("aten.new_") else 1
            if str(a.args[start:]) != str(b.args[start:]) or str(a.kwargs) != str(b.kwargs):
                raise _reject(label)
            continue
        inputs = tuple(node for node in a.all_input_nodes if roles.get(node) is not None)
        if not inputs and axis is None:
            if str(a.args) != str(b.args) or str(a.kwargs) != str(b.kwargs):
                raise _reject(label)
            continue
        if not isinstance(op, OpOverload):
            raise _reject(label)
        name = label.split(".")[1]
        if axis is None:
            partial_role = _partial_role(name, a, b, roles)
            if partial_role is None:
                raise _reject(label)
            roles[a] = partial_role
            continue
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
            if a.args[2:] != b.args[2:] or a.kwargs != b.kwargs:
                raise _reject(label)
        elif (
            name in _STRUCTURAL
            or name in ("mm", "bmm", "addmm", "sum", "mean", "slice", "copy_")
            or torch.Tag.pointwise in op.tags
        ):
            if str(a.args) != str(b.args) or str(a.kwargs) != str(b.kwargs):
                raise _reject(label)
            if name == "slice" and inputs and a.args[1] == roles[inputs[0]]:
                if a.args[2:] != (0, 9223372036854775807):
                    raise _reject(label)
        elif name not in ("zeros", "zeros_like", "ones", "ones_like", "full", "full_like"):
            raise _reject(label)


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
                _live_nodes(tuple(graphs[0].nodes)),
                _live_nodes(tuple(graphs[1].nodes)),
                projection.partitions,
                allow_partial_outputs=allow_partial,
            )
        except ValueError as error:
            message = f"{projection.target}: {error}"
            if effect.operator is ParameterOverlayOperator.LOW_RANK_ADD:
                factor = effect.factors[0 if projection.output_partitions > 1 else 1]
                message += f". Keep replicated factor {factor!r} frozen when its gradient reduces feature shards"
            raise ValueError(message) from error
