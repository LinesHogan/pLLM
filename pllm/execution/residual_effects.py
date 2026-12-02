"""Bind residual rewrites, carried fields, chunk rules and earlier-layer results.

Start here for model-site declarations; residual_state_binding validates the
bound fields, and residual_state executes their token and chunk updates.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from inspect import Parameter as SignatureParameter, signature
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch.utils._pytree import tree_leaves

from pllm.contracts.semantic_graph import (
    StateScope,
)
from pllm.contracts.tensor_layout import TensorDType
from pllm.execution.binding_base import Field, layout_field
from pllm.execution.compile_facts import BackendRequirements
from pllm.execution.declaration import LayoutField, Shape, When
from pllm.execution.effect_base import Effect, initialize_author_fields
from pllm.execution.method_inputs import (
    CurrentResidual,
    InputMarker,
    Result,
)
from pllm.execution.model_effect_binding import (
    declare_site_memory,
)
from pllm.execution.model_sites import (
    DepthInput,
    EarlierInput,
    LayerComputation,
    PatchInput,
    Place,
    ResidualRewrite,
    ResultInput,
    Site,
    SiteInput,
    SiteMemory,
    StateInput,
)
from pllm.execution.residual_state import StepMemory
from pllm.execution.row_task_binding import declare_parameters

if TYPE_CHECKING:
    from pllm.execution.workload_lowering import Operation, WorkloadContext

SITE_TENSORS: dict[str, int] = {"attention": 2, "mlp": 2, "both": 2, "value": 1, "final": 1}
# The places a site owns in each chosen layer.
_SITE_KINDS: dict[str, tuple[Literal["attention", "mlp", "value"], ...]] = {
    "attention": ("attention",),
    "mlp": ("mlp",),
    "both": ("attention", "mlp"),
    "value": ("value",),
}


def _site_inputs(
    function: Callable[..., Any], leading: int, context: WorkloadContext, method: str, *, layer: int | None = None
) -> tuple[tuple[str, SiteInput], ...]:
    """The marker inputs after a method's `leading` site tensors (the stream and branch output, or value rows)."""
    parameters = tuple(signature(function, eval_str=False).parameters.items())
    if len(parameters) < leading or any(
        parameter.default is not SignatureParameter.empty for _, parameter in parameters[:leading]
    ):
        tensors = ("x", "y") if leading == 2 else ("x",)
        raise TypeError(f"{method}: take the site tensors {', '.join(tensors)} first, without defaults, then markers")
    inputs: list[tuple[str, SiteInput]] = []
    for name, parameter in parameters[leading:]:
        if not isinstance(parameter.default, InputMarker):
            raise TypeError(f"{name}: give every input after the site tensors a source as its default")
        marker = parameter.default.bind(context)
        if isinstance(marker, CurrentResidual):
            if layer is None:
                raise ValueError("pllm.residual() without a layer requires @pllm.on_layer")
            source = EarlierInput("residual", layer)
        elif (
            isinstance(marker, Result)
            and layer is not None
            and isinstance(
                effect := next(op.effect for op in context.operations if op.name == marker.operation), OnLayer
            )
        ):
            source = effect.result(context, marker.operation, layer)
        else:
            source = marker.site_input(context)
        inputs.append((name, source))
    return tuple(inputs)


@dataclass(frozen=True, kw_only=True)
class OnLayer(Effect):
    kind: ClassVar[str] = "on_layer"
    phase: ClassVar[When | None] = When.IN_FORWARD
    model_effect: ClassVar[bool] = True
    layers: tuple[int, ...]
    offset: int

    def __post_init__(self) -> None:
        if type(self.offset) is not int or self.offset >= 0:
            raise ValueError("on_layer offset must be a negative integer")
        if (
            not self.layers
            or tuple(sorted(set(self.layers))) != self.layers
            or any(type(layer) is not int or layer + self.offset < 0 for layer in self.layers)
        ):
            raise ValueError("on_layer needs sorted distinct targets with layer + offset >= 0")

    @property
    def reads_taps(self) -> bool:
        return False

    def requirements(self) -> BackendRequirements:
        return BackendRequirements(custom_residual=True)

    def declare(self, operation: Operation) -> None:
        if (
            operation.gradient is not None
            or operation.rows
            or operation.phase_override
            or operation.context.binding.host
        ):
            raise ValueError("on_layer is a pure model-site computation; remove gradient, rows and phase decorators")
        if self.layers[-1] >= operation.context.binding.dimensions.layer_count:
            raise ValueError("on_layer target exceeds the model layer count")
        for layer in self.layers:
            self.result(operation.context, operation.name, layer)

    @torch.inference_mode(False)
    def result(self, context: WorkloadContext, name: str, target: int) -> ResultInput:
        from pllm.contracts.semantic_graph import TaskSymbol
        from pllm.execution.module_graph import ModuleCall
        from pllm.execution.task_memory import meta_site_state

        if target not in self.layers:
            raise ValueError(f"{name}: target layer {target} is not declared by on_layer")
        source_layer = target + self.offset
        function = context.method(name)
        inputs = _site_inputs(function, 0, context, name, layer=source_layer)
        if any(
            not isinstance(source, (StateInput, EarlierInput, DepthInput))
            or isinstance(source, StateInput)
            and source.request
            or isinstance(source, EarlierInput)
            and (source.kind != "residual" or source.position > 3 * (source_layer + 1))
            for _, source in inputs
        ):
            raise ValueError("on_layer reads instance state, depth and available residual streams only")
        allowed = tuple(
            (key, source) for key, source in inputs if isinstance(source, (StateInput, EarlierInput, DepthInput))
        )
        producer = LayerComputation(function, allowed, source_layer, target)
        kwargs = {
            key: meta_site_state(context.binding, replace(source, module=None), None)
            if isinstance(source, StateInput)
            else source_layer
            if isinstance(source, DepthInput)
            else torch.empty(
                (1, context.binding.dimensions.hidden_size), dtype=context.binding.dimensions.dtype.torch, device="meta"
            )
            for key, source in allowed
        }
        tensors = tuple(value for value in kwargs.values() if isinstance(value, torch.Tensor))
        versions = tuple(value._version for value in tensors)
        call_kwargs = dict(kwargs)
        for key, source in allowed:
            if isinstance(source, StateInput) and source.module is not None:
                tensor = kwargs[key]
                assert isinstance(tensor, torch.Tensor)
                call_kwargs[key] = ModuleCall(source.module, tensor, False)
        output = function(**call_kwargs)
        if tuple(value._version for value in tensors) != versions:
            raise ValueError("on_layer must be pure; do not mutate its inputs")
        leaves = tree_leaves(output)
        if not leaves or any(
            not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != 1 for value in leaves
        ):
            raise ValueError("on_layer must return tensors with one leading row per input token")
        first = leaves[0]
        return ResultInput(
            TaskSymbol(name),
            tuple(first.shape[1:]),
            first.dtype,
            producer,
            None if isinstance(output, torch.Tensor) else output,
        )


def _is_allowed_stateful_input(source: SiteInput, memory: SiteMemory | StepMemory) -> bool:
    if isinstance(source, (EarlierInput, PatchInput)):
        return False
    if isinstance(source, StateInput):
        return not source.request or source in memory.carries
    if isinstance(source, ResultInput):
        return source.producer is not None and isinstance(memory, StepMemory) and not memory.buffered
    return True


def _validate_stateful_rewrite(rewrite: ResidualRewrite, memory: SiteMemory | StepMemory | None) -> None:
    if memory is None:
        return
    if rewrite.read is not None or not all(_is_allowed_stateful_input(source, memory) for _, source in rewrite.inputs):
        raise ValueError(
            "stateful custom residual reads its carry fields, instance state, depth and prograde on_layer results, without read="
        )


@dataclass(frozen=True, kw_only=True)
class CustomResidual(Effect):
    kind: ClassVar[str] = "custom_residual"

    site: Site
    layers: tuple[int, ...] | None
    read: str
    streams: int
    state: str
    chunk: int | None

    phase: ClassVar[When | None] = When.IN_FORWARD
    model_effect: ClassVar[bool] = True

    def accumulates(self, operation: Operation, field: str) -> bool:
        return bool(self.state)

    def requirements(self) -> BackendRequirements:
        return BackendRequirements(custom_residual=True, stateful_residual=bool(self.state))

    @property
    def declared_first(self) -> bool:
        """A stateful method allocates the carry state that other methods may read."""
        return bool(self.state)

    @property
    def reads_taps(self) -> bool:
        """It reads state and earlier values of the forward, never tapped rows."""
        return False

    def places(self, count: int) -> tuple[Place, ...]:
        """The owned places: the chosen layers' sublayer adds or value rows, or the final stream."""
        if self.site == "final":
            if self.layers is not None:
                raise ValueError('@pllm.custom_residual(site="final") rewrites the one final stream; remove layers=')
            return (("final", count),)
        layers = tuple(range(count)) if self.layers is None else self.layers
        if (
            not layers
            or tuple(sorted(set(layers))) != layers
            or not all(type(layer) is int and 0 <= layer < count for layer in layers)
        ):
            raise ValueError(f"@pllm.custom_residual(layers={layers!r}): give sorted distinct layers in 0..{count - 1}")
        return tuple((kind, layer) for layer in layers for kind in _SITE_KINDS[self.site])

    def declare(self, operation: Operation) -> None:
        """Own the chosen sites' residual updates (or value rows) with the method; it reads states and earlier values."""
        context = operation.context
        if operation.gradient is not None or operation.rows:
            raise ValueError(
                "@pllm.custom_residual rewrites every row of its sites: remove rows= and @pllm.differentiate"
            )
        if operation.phase is not When.IN_FORWARD:
            raise ValueError("@pllm.custom_residual runs inside the forward; remove @pllm.on")
        if context.binding.host:
            raise ValueError("@pllm.custom_residual acts inside a model forward; compile this workload with make_llm")
        places = self.places(context.binding.dimensions.layer_count)
        memory = None if not self.state else self.memory(operation, places)
        reader = context.method(self.read) if self.read else None
        rule_info = vars(operation.function).get("__pllm_chunk_rule__")
        if rule_info is not None:
            if not isinstance(memory, StepMemory) or memory.buffered:
                raise ValueError("chunk_rule requires state= without the legacy chunk= option")
            rule_name, setting = rule_info
            size = setting(context.owner)
            if type(size) is not int or size < 1:
                raise ValueError("chunk_rule chunk must be a positive integer")
            memory = replace(memory, chunk=size, rule=context.method(context.qualify(rule_name)))
        rewrites: list[ResidualRewrite] = []
        for place in places:
            inputs = _site_inputs(operation.function, SITE_TENSORS[self.site], context, operation.name, layer=place[1])
            if isinstance(memory, StepMemory) and memory.rule is not None:
                rule_inputs = _site_inputs(
                    memory.rule, SITE_TENSORS[self.site], context, operation.name, layer=place[1]
                )
                if rule_inputs != inputs:
                    raise ValueError("chunk_rule must use the same marker arguments as its step")
            rewrite = ResidualRewrite(
                operation.name,
                self.site,
                (place,),
                operation.function,
                inputs,
                reader,
                () if reader is None else _site_inputs(reader, 1, context, self.read),
                self.streams,
                memory,
            )
            if rewrite.streams < 1 or (self.read and self.site in ("value", "final")):
                raise ValueError("@pllm.custom_residual takes streams >= 1, and read= only at attention/MLP sites")
            _validate_stateful_rewrite(rewrite, memory)
            rewrites.append(rewrite)
        if memory is None and all(rewrite.inputs == rewrites[0].inputs for rewrite in rewrites):
            rewrites = [replace(rewrites[0], places=places)]
        for rewrite in rewrites:
            context.binding.sites.add(rewrite)
            context.binding.model_reads(
                tuple(
                    source.resource
                    for _, source in (*rewrite.inputs, *rewrite.read_inputs)
                    if isinstance(source, StateInput) and (memory is None or source not in memory.carries)
                )
                + tuple(
                    source.resource
                    for result in rewrite.results
                    if result.producer is not None
                    for _, source in result.producer.inputs
                    if isinstance(source, StateInput)
                )
            )

    def memory(self, operation: Operation, places: tuple[Place, ...]) -> SiteMemory | StepMemory:
        """Declare the request state the method carries chunk by chunk, with the framework's unfinished-chunk rows,
        and the transition that advances it inside the forward."""
        context, b = operation.context, operation.context.binding
        definition = context.state_definition(self.state, "@pllm.custom_residual(state=...) needs a declared state")
        if (
            self.chunk is None
            or len(definition.fields) > 1
            or any(isinstance(value, Field) for value in definition.fields.values())
        ):
            if (
                definition.scope is not StateScope.REQUEST
                or definition.optimizer is not None
                or not definition.fields
                or len(places) != 1
                or places[0][0] not in ("attention", "mlp")
            ):
                raise ValueError(
                    "stateful custom residual needs one attention or MLP site of one layer and a nonempty RequestState without optimizer"
                )
            if self.state in context.states:
                raise ValueError("each carried RequestState needs one custom residual owner")
            fields = tuple(
                layout_field(
                    name,
                    shape,
                    lambda d: (d.hidden_size, d.hidden_size),
                    context.field_dtype(self.state, name, shape.dtype),
                )
                if isinstance(shape, Field)
                else LayoutField(
                    name, shape, context.field_dtype(self.state, name, definition.dtype), definition.alignment
                )
                for name, shape in definition.fields.items()
            )
            initialize = definition.init.initializer(b, self.state, tuple(definition.fields))
            if self.chunk is not None:
                if self.chunk < 1 or len(places) != 1:
                    raise ValueError("legacy chunk= needs a positive size and one residual site")
                size = self.chunk
                rows: Shape = lambda d: (max(1, size - 1), d.hidden_size)
                fields += (
                    LayoutField("_pending_rows_x", rows, lambda d: d.dtype),
                    LayoutField("_pending_rows_y", rows, lambda d: d.dtype),
                    LayoutField("_pending_length", (), TensorDType.INT64),
                )
                if initialize is not None:
                    initialize = partial(initialize_author_fields, initialize, tuple(definition.fields))
            state, ports = declare_parameters(
                b,
                self.state,
                fields,
                optimizer=None,
                initialize=initialize,
                scope=StateScope.REQUEST,
                keys=definition.request_keys,
            )
            context.states[self.state] = state
            context.parameters.update({(self.state, key): port for key, port in ports.items()})
            declare_site_memory(b, operation.name, state)
            return StepMemory(
                tuple(
                    (item.name, StateInput(state.declaration.resource, b.field_views[self.state, item.name], True))
                    for item in fields
                ),
                chunk=self.chunk or 1,
                buffered=self.chunk is not None,
            )
        if (
            definition.scope is not StateScope.REQUEST
            or definition.optimizer is not None
            or not definition.fields
            or len(places) != 1
            or places[0][0] not in ("attention", "mlp")
        ):
            raise ValueError(
                f"@pllm.custom_residual(state={self.state!r}) needs one attention or MLP site of one layer, chunk=, "
                "and a nonempty pllm.RequestState without an optimizer"
            )
        chunk = self.chunk
        if chunk < 1:
            raise ValueError("@pllm.custom_residual(chunk=) must be positive")
        ((name, shape),) = definition.fields.items()
        if isinstance(shape, Field):
            raise TypeError(f"{name}: give the carry a fixed shape or a function of the model dimensions")
        rows: Shape = lambda dimensions: (max(1, chunk - 1), dimensions.hidden_size)  # noqa: E731
        initialize = definition.init.initializer(context.binding, self.state, (name,))
        if initialize is not None:
            initialize = partial(initialize_author_fields, initialize, (name,))
        state, ports = declare_parameters(
            b,
            self.state,
            (
                LayoutField(name, shape, context.field_dtype(self.state, name, definition.dtype), definition.alignment),
                LayoutField("_pending_rows_x", rows, lambda dimensions: dimensions.dtype),
                LayoutField("_pending_rows_y", rows, lambda dimensions: dimensions.dtype),
                LayoutField("_pending_length", (), TensorDType.INT64),
            ),
            optimizer=None,
            initialize=initialize,
            scope=StateScope.REQUEST,
            keys=definition.request_keys,
        )
        context.states[self.state] = state
        context.parameters.update({(self.state, field): port for field, port in ports.items()})
        declare_site_memory(b, operation.name, state)
        views = b.field_views
        return SiteMemory(
            StateInput(state.declaration.resource, views[self.state, name], True),
            (
                views[self.state, "_pending_rows_x"],
                views[self.state, "_pending_rows_y"],
                views[self.state, "_pending_length"],
            ),
            chunk,
            name,
        )
