"""What a workload method's result does: the effect its decorator marks (@pllm.write, @pllm.export,
@pllm.train, @pllm.add_logits / guide_sampling, @pllm.train_in_forward, @pllm.custom_attention,
@pllm.custom_residual, and @pllm.differentiate's gradient demand), and how each effect declares its tasks into the
TensorDeclaration. pllm.usage's decorators build the effects; pllm.execution.workload_lowering calls `declare`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from inspect import Parameter as SignatureParameter, signature
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, get_args

import torch

from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.host_batch import CausalTrainBatch, WeightedCEBatch, WeightedRowBatch
from pllm.contracts.kv_layout import Keep, KVLayout, expand_layouts
from pllm.contracts.member import MemberDeclaration
from pllm.contracts.parameter_overlay import FieldView, ParameterOverlayOperator, Projection, ProjectionDelta
from pllm.contracts.sampler import SamplerStage
from pllm.contracts.semantic_graph import (
    MathContract,
    SemanticOutputKind,
    StateEffectKind,
    StateScope,
    TrainingMode,
)
from pllm.contracts.visibility import VisibilityKind
from pllm.execution.attention_methods import AttentionFact, AttentionMethod
from pllm.execution.binding_base import SGD, Field, TargetRows
from pllm.execution.causal_batch import CausalModel, CausalPort, TrainingBatch, declare_batch_train
from pllm.execution.compile_facts import BackendRequirements
from pllm.execution.declaration import Dimensions, When
from pllm.execution.effect_base import (
    Effect as Effect,
    Initializer,
    TrainReduction as TrainReduction,
    initialize_author_fields,
)
from pllm.execution.method_inputs import (
    Attention,
    Batch,
    Carry,
    CausalModelInput,
    InputMarker,
    Operand,
    OperandName,
    Parameter,
)
from pllm.execution.model_effect_binding import (
    declare_parameter_overlay,
    write_result,
)
from pllm.execution.model_sites import (
    DepthInput,
    StateInput,
)
from pllm.execution.overlay_parallel import admit_update
from pllm.execution.overlay_task import ChunkUpdate, GradientUpdate, overlay_gradient
from pllm.execution.parameter_projection import ProjectionOp
from pllm.execution.residual_effects import (
    SITE_TENSORS as SITE_TENSORS,
    CustomResidual as CustomResidual,
    OnLayer as OnLayer,
)
from pllm.execution.row_task_binding import declare_weighted_train
from pllm.execution.state_init import Fed
from pllm.execution.tensor_frame import UpdateOutput
from pllm.execution.tensor_program import PoolSGD
from pllm.execution.tensor_task import TensorExport
from pllm.execution.token_program import Tokens
from pllm.kernels.adamw import AdamWConfig

if TYPE_CHECKING:
    from pllm.execution.workload_lowering import Operation, WorkloadContext
    from pllm.usage import InstanceState

# The tokens whose projection operands train a @pllm.train_in_forward state.
TOKEN_PHASES: dict[str, tuple[HiddenPhase, ...]] = {
    "prefill": (HiddenPhase.PREFILL,),
    "decode": (HiddenPhase.DECODE,),
    "all": (HiddenPhase.PREFILL, HiddenPhase.DECODE),
}


@dataclass(frozen=True, kw_only=True)
class Write(Effect):
    kind: ClassVar[str] = "write"

    state: str
    fields: tuple[str, ...]

    phase: ClassVar[When | None] = When.AUTOMATIC

    def qualify(self, qualify: Callable[[str], str]) -> Self:
        return replace(self, state=qualify(self.state))

    @property
    def written_state(self) -> str:
        return self.state

    def accumulates(self, operation: Operation, field: str) -> bool:
        return field in self.fields and operation.reads_field(self.state, field)

    def declare(self, operation: Operation) -> None:
        context = operation.context
        definition = context.state_definition(self.state, "write needs a declared state")
        if isinstance(definition.init, Fed):
            raise ValueError(f"@pllm.write: {self.state!r} is filled by its feed; write a state without init=pllm.Fed")
        if not self.fields or len(set(self.fields)) != len(self.fields) or operation.rows:
            raise ValueError("@pllm.write needs distinct field names and no rows=; it writes every row")
        for key in self.fields:
            context.parameter(self.state, key)
        call = operation.tensor(outputs=self.fields, tuple_output=True)
        state = context.states[self.state]
        update = write_result(context.binding, call, state, self.fields, operation.transition_window)
        context.writes[self.state] = (
            update,
            context.binding.publish(
                update, state, when=operation.transition_window.publication, name=f"{update.symbol}.publish"
            ),
        )


@dataclass(frozen=True)
class Decision(Effect):
    kind: ClassVar[str] = "decision"
    phase: ClassVar[When | None] = When.AFTER_FORWARD

    def declare(self, operation: Operation) -> None:
        binding = operation.context.binding
        if binding.has_decision:
            raise ValueError("at most one @pllm.decision method is allowed per workload")
        if binding.host or operation.phase is not When.AFTER_FORWARD or operation.rows or operation.gradient:
            raise ValueError("@pllm.decision runs after forward on every eligible row, without selectors or gradients")
        operation.tensor(result_schema="decision@1", decision=True)


@dataclass(frozen=True)
class Export(Effect):
    kind: ClassVar[str] = "export"

    name: str
    every: int
    max_rows: int
    max_cols: int
    enabled: bool
    overflow: Literal["drop", "block"]

    phase: ClassVar[When | None] = When.AFTER_FORWARD

    def declare(self, operation: Operation) -> None:
        """Publish bounded tensor observations to the host."""
        export = TensorExport(
            name=operation.context.emitted(self.name),
            every=self.every,
            max_rows=self.max_rows,
            max_cols=self.max_cols,
            enabled=self.enabled,
            overflow=self.overflow,
        )
        operation.context.binding.exports(operation.tensor(result_schema="hidden_export@1", export=export))


TRAINING_INPUTS: dict[TrainingMode, str] = {
    "request": "rows of running requests (no pllm.batch fields)",
    "batch": "WeightedRowBatch or CausalTrainBatch fields (or a causal model)",
    "weighted_batch": "WeightedCEBatch fields (base_logits or labels with hidden rows)",
}


def _training_schema(arguments: Mapping[str, InputMarker]) -> str:
    """Choose one batch from the method's complete field set; shared field names keep that schema."""
    fields = {source.field for source in arguments.values() if isinstance(source, Batch)}
    if not fields:
        return ""
    for batch in (WeightedRowBatch, CausalTrainBatch, WeightedCEBatch):
        if fields <= set(batch.names):
            return batch.schema
    raise ValueError(
        f"pllm.batch fields {sorted(fields)} must all come from one batch: WeightedRowBatch {WeightedRowBatch.names}, "
        f"CausalTrainBatch {CausalTrainBatch.names} or WeightedCEBatch {WeightedCEBatch.names}"
    )


def _batch_value(field: str, batch: TrainingBatch, fields: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    """Hand training math floating inputs in at least FP32, retaining integer IDs and absent masks."""
    value = batch.tensor(field)
    if value is None or not value.is_floating_point():
        return value
    return value.to(torch.promote_types(value.dtype, torch.float32))


def causal_training_port(source: InputMarker, context: WorkloadContext, schema: str) -> CausalPort:
    if isinstance(source, Batch):
        return CausalPort(context.binding.input("training", source.field, schema), partial(_batch_value, source.field))
    if isinstance(source, Parameter):
        context.parameter(source.state, source.field)
        view = context.binding.field_views[source.state, source.field]
        return CausalPort(context.states[source.state].read(), lambda batch, fields: view.read(fields[view.field]))
    if isinstance(source, CausalModelInput):
        adapter = context.adapters.get(source.name)
        if adapter is None:
            raise ValueError(f"pllm.causal_model({source.name!r}) must name a pllm.model.Adapter of the workload")
        if adapter.route is not None:
            raise ValueError(
                f"pllm.causal_model({source.name!r}) does not support dynamically routed LayerRoute.adapter; "
                "use a static pllm.model.Adapter for differentiable causal_model training"
            )
        if adapter.operator is ParameterOverlayOperator.CUSTOM:
            raise ValueError(f"pllm.causal_model({source.name!r}) does not support custom projection operators")
        state = context.states[adapter.state]
        bindings = context.adapter_bindings(adapter)
        forward = None if context.binding.causal is None else context.binding.causal(bindings)
        return CausalPort(
            state.read(),
            lambda batch, fields: CausalModel(
                forward, tuple(view.read(fields[view.field]) for binding in bindings for view in binding.fields)
            ),
        )

    raise ValueError("causal training inputs must name Batch, Parameter or causal_model ports")


def _training_mode(arguments: Mapping[str, InputMarker]) -> TrainingMode:
    """Batch fields choose the batch; without them or a causal model, train on request rows."""
    schema = _training_schema(arguments)
    if not schema:
        return "batch" if any(isinstance(source, CausalModelInput) for source in arguments.values()) else "request"
    return "weighted_batch" if schema == WeightedCEBatch.schema else "batch"


@dataclass(frozen=True, kw_only=True)
class Train(Effect):
    kind: ClassVar[str] = "train"

    state: str
    update_rows: str
    reduction: TrainReduction
    steps: int
    reset: str

    phase: ClassVar[When | None] = When.AUTOMATIC

    def qualify(self, qualify: Callable[[str], str]) -> Self:
        return replace(
            self,
            state=qualify(self.state),
            update_rows=qualify(self.update_rows),
            reset=qualify(self.reset),
        )

    @property
    def written_state(self) -> str:
        return self.state

    def declare(self, operation: Operation) -> None:
        """Train on what the method reads (see `_training_mode`); the state's optimizer must suit it."""
        arguments, carries = operation.arguments()
        definition = operation.context.state_definition(self.state, "@pllm.train needs a declared state")
        mode = _training_mode(arguments)
        if mode != "request" and self.reduction != "mean":
            raise ValueError("host-batch training returns one scalar and owns its reduction; remove reduction=")
        if mode != "request" and operation.phase is When.AUTOMATIC:
            operation = replace(operation, phase=When.AFTER_SAMPLE)
        match mode, definition.optimizer:
            case "weighted_batch", SGD() as optimizer:
                self.weighted(operation, arguments, carries, definition, optimizer)
            case "batch", AdamWConfig():
                self.batch(operation, arguments, carries)
            case "request", AdamWConfig():
                self.request(operation, arguments, carries)
            case _:
                expected = "pllm.SGD(lr)" if mode == "weighted_batch" else "pllm.AdamW(lr)"
                raise ValueError(
                    f"@pllm.train reads {TRAINING_INPUTS[mode]}, which trains with {expected}; declare "
                    f"{self.state!r} with optimizer={expected}"
                )

    def batch(self, operation: Operation, arguments: dict[str, InputMarker], carries: dict[str, Carry]) -> None:
        """One AdamW step on a host CausalTrainBatch or WeightedRowBatch."""
        context = operation.context
        if carries or operation.gradient or operation.rows or self.update_rows or self.reset or self.steps != 1:
            raise ValueError(
                "training on WeightedRowBatch or CausalTrainBatch fields takes one AdamW step over the whole batch: "
                "remove rows=, update_rows=, steps=, reset=, @pllm.differentiate and pllm.carry"
            )
        schema = _training_schema(arguments) or CausalTrainBatch.schema
        context.train(
            declare_batch_train(
                context.binding,
                operation.name,
                context.states[self.state],
                ports={key: causal_training_port(source, context, schema) for key, source in arguments.items()},
                function=operation.function,
                identity=operation.identity,
                when=operation.transition_window,
            ),
            self.state,
            "batch",
        )

    def request(self, operation: Operation, arguments: dict[str, InputMarker], carries: dict[str, Carry]) -> None:
        """Train each request's state on its rows; token commit owns the step unless a model effect does."""
        if self.reset or self.steps != 1:
            raise ValueError(
                "steps= and reset= apply to training on WeightedCEBatch fields (pllm.batch); remove them to train on "
                "request rows"
            )
        context = operation.context
        sampler = context.sampler
        request_training = sampler is not None or not context.has_model_effect
        unconditional = request_training and (sampler is None or sampler.stage is SamplerStage.PACKED_POST_FILTER_EXACT)
        if unconditional and (operation.rows or self.update_rows):
            raise ValueError(
                "rows= and update_rows= on request training require a model effect without sampler guidance, "
                "or @pllm.add_logits; standalone training and @pllm.guide_sampling update every selected state, "
                "so remove rows= and update_rows="
            )
        # Selectors keep their declared phase.
        when = When.AFTER_SAMPLE if request_training and operation.phase is When.AUTOMATIC else operation.phase
        context.train(
            operation.tensor(
                arguments,
                carries,
                update=context.states[self.state],
                when=when,
                update_kind=StateEffectKind.UPDATE if unconditional else StateEffectKind.UPDATE_MAYBE,
            ),
            self.state,
            "request",
        )

    def weighted(
        self,
        operation: Operation,
        arguments: dict[str, InputMarker],
        carries: dict[str, Carry],
        definition: InstanceState,
        optimizer: SGD,
    ) -> None:
        """Declare the weighted SGD batch transition, including its reset and input bindings."""
        if carries:
            raise ValueError("SGD batch training manages its own state writes")
        if not self.reset:
            raise ValueError(
                "training on WeightedCEBatch fields restarts each state before its SGD steps: give "
                "@pllm.train(reset=...) naming a method that sets the starting values"
            )
        if (
            operation.gradient is not None
            or operation.rows
            or self.update_rows
            or operation.phase is not When.AFTER_SAMPLE
        ):
            raise ValueError(
                "training on WeightedCEBatch fields uses the whole batch after sampling: remove rows=, update_rows=, "
                "@pllm.differentiate and @pllm.on"
            )
        context = operation.context
        sources: dict[str, tuple[str, str]] = {}
        for key, source in arguments.items():
            match source:
                case Batch(field):
                    sources[key] = "batch", field
                case Parameter(state, field, False) if state == self.state and field in definition.fields:
                    sources[key] = "parameter", field
                case _:
                    raise ValueError("batch training inputs must name its batch tensors or own parameters")
        reset = context.method(self.reset)
        context.train(
            declare_weighted_train(
                context.binding,
                operation.name,
                context.states[self.state],
                identity=operation.identity,
                optimizer=optimizer,
                steps=self.steps,
                reset=reset,
                function=operation.function,
                arguments=sources,
            ),
            self.state,
            "weighted_batch",
        )


@dataclass(frozen=True)
class Sampler(Effect):
    stage: SamplerStage
    beta: float | None = None  # None for additive logits, which have no guidance strength

    phase: ClassVar[When | None] = When.BEFORE_SAMPLE

    def description(self) -> MemberDeclaration:
        return MemberDeclaration("add_logits" if self.beta is None else "guide_sampling")

    def requirements(self) -> BackendRequirements:
        return BackendRequirements(sampler_stages=(self.stage,) if self.enabled else ())

    @property
    def reads_taps(self) -> bool:
        """Zero-strength guidance reads nothing."""
        return self.enabled

    @property
    def enabled(self) -> bool:
        """Zero-strength guidance has no sampler attachment."""
        return self.beta != 0

    def declare(self, operation: Operation) -> None:
        """Zero-strength guidance declares no computation or sampler attachment."""
        if self.enabled:
            call = operation.tensor(
                output_kind=SemanticOutputKind.SAMPLER,
                sampler_stage=self.stage,
                sampler_order=len(operation.context.predictions),
                sampler_beta=0.0 if self.beta is None else self.beta,
            )
            operation.context.predictions.append((call, self))


@dataclass(frozen=True)
class Gradient:
    inputs: tuple[str, ...]
    parameters: bool
    input_rows: str = ""
    parameter_rows: str = ""

    def contract(self, operation: Operation, arguments: dict[str, InputMarker]) -> MathContract:
        """Identify parameter resources and detachments."""
        train = operation.effect if isinstance(operation.effect, Train) else None
        parameters = {key: source for key, source in arguments.items() if isinstance(source, Parameter)}
        math = (
            MathContract(
                input_gradients=self.inputs,
                parameter_gradients=tuple(
                    dict.fromkeys(
                        operation.context.states[source.state].declaration.resource
                        for source in parameters.values()
                        if train is None or source.state == train.state
                    )
                )
                if self.parameters
                else (),
                detached_inputs=tuple(key for key in arguments if key not in parameters and key not in self.inputs),
            )
            if operation.gradient is not None or train is not None
            else MathContract()
        )

        return (
            replace(math, update_rows=next(iter(parameters), "__update_state"), reduction=train.reduction)
            if train is not None
            else math
        )


def _chunked_in_forward(
    function: Callable[..., Any],
    initialize: Initializer | None,
    bindings: dict[str, str],
    fields: dict[str, Field],
    effect: ProjectionDelta,
    chunk: int,
    optimizer: SGD | None,
    flush: str | None,
    invariants: tuple[str, ...],
    dimensions: Dimensions,
) -> tuple[Callable[..., UpdateOutput], Initializer | None]:
    """Generate pending state before layout interning and bind the existing chunk executor."""
    if initialize is not None:
        initialize = partial(initialize_author_fields, initialize, tuple(fields))
    arguments = tuple(key for key in bindings if key not in invariants)
    sources = tuple(bindings[key] for key in arguments)
    if chunk < 1:
        raise ValueError("@pllm.train_in_forward(chunk=) must be positive")
    if optimizer is None:
        if (
            len(sources) < 2
            or sources[0] != effect.weight
            or any(s not in ("input", "target", "embedding") for s in sources[1:])
        ):
            raise ValueError(
                "a chunked update without an optimizer takes the weight carry, then input/target/embedding operands"
            )
        rows = dimensions.dtype.torch
        pending = {
            f"_pending_rows_{name}": TargetRows((chunk,), dtype=rows)
            if source == "target"
            else Field(
                lambda inputs, _outputs, source=source: (
                    chunk,
                    inputs if source == "input" else dimensions.hidden_size,
                ),
                dtype=rows,
            )
            for name, source in zip(arguments[1:], sources[1:], strict=True)
        }
        if tuple(bindings) != (*arguments, *invariants):
            raise ValueError("put scan invariant arguments after the weight carry and input/target/embedding operands")
        update = ChunkUpdate(function, chunk, arguments, invariants)
    else:
        if (
            "input" not in sources
            or any(
                source not in (*effect.applied_fields, "input", "target", "embedding", "weight") for source in sources
            )
            or any(sources.count(name) != 1 for name in effect.applied_fields)
        ):
            raise ValueError('a chunked loss reads pllm.operand("input") and each applied state field exactly once')
        pending = {
            f"_pending_grad_{name}": replace(
                fields[source],
                dtype=torch.float32
                if fields[source].dtype in (torch.float16, torch.bfloat16)
                else fields[source].dtype,
            )
            for name, source in bindings.items()
            if source in effect.applied_fields
        }
        update = GradientUpdate(
            overlay_gradient(function),
            overlay_gradient(function, batched=True),
            PoolSGD(optimizer.lr),
            ProjectionOp.resolve(effect.operator, effect.custom_operator),
            effect.applied_fields,
            chunk,
            flush == "prompt_end",
            dict(bindings),
        )
    pending["_pending_length"] = Field((), dtype=torch.int64)
    if (pending.keys() | {"_prompt_end"}) & (fields.keys() | bindings.keys()):
        raise ValueError("rename the state fields or arguments that start with _pending_; pLLM reserves them")
    fields.update(pending)
    bindings.update((name, name) for name in pending)
    if optimizer is not None:
        bindings["_prompt_end"] = "prompt_end"
    return update, initialize


@dataclass(frozen=True, kw_only=True)
class TrainInForward(Effect):
    kind: ClassVar[str] = "train_in_forward"

    state: str
    targets: tuple[Projection, ...]
    weight: str
    operator: ParameterOverlayOperator
    factors: tuple[str, ...]
    scale: float
    tokens: Tokens
    visibility: VisibilityKind
    chunk: int | None
    flush: Literal["prompt_end"] | None

    phase: ClassVar[When | None] = When.IN_FORWARD
    model_effect: ClassVar[bool] = True

    def qualify(self, qualify: Callable[[str], str]) -> Self:
        return replace(self, state=qualify(self.state))

    @property
    def in_forward_state(self) -> str:
        return self.state

    def accumulates(self, operation: Operation, field: str) -> bool:
        return (self.chunk is not None and field == self.weight) or operation.reads_field(self.state, field)

    def projection_delta(self, layers: int) -> ProjectionDelta:
        """The configured projection delta, with all-layer targets resolved against the model."""
        return ProjectionDelta(self.state, self.targets, self.weight, self.operator, self.factors, self.scale).expand(
            layers
        )

    def bindings(
        self, operation: Operation, fields: Mapping[str, Field], targets: tuple[Projection, ...], optimizer: SGD | None
    ) -> tuple[dict[str, str], dict[str, tuple[str, tuple[FieldView, ...]]], tuple[str, ...]]:
        """Resolve carried operands and shared, per-layer invariant views at declaration time."""
        context = operation.context
        sources = context.arguments(operation.function)
        invariants: dict[str, tuple[str, tuple[FieldView, ...]]] = {}
        bindings: dict[str, str] = {}
        for key, source in sources.items():
            if isinstance(source, Parameter) and source.state != self.state:
                declared = context.state_definition(source.state, "scan invariant needs a declared state")
                if (
                    declared.scope is not StateScope.INSTANCE
                    or source.per_row
                    or self.chunk is None
                    or optimizer is not None
                ):
                    raise ValueError(
                        "chunk recurrences read other InstanceState fields as invariants; remove per_row and optimizer"
                    )
                views = tuple(
                    context.binding.field_views[
                        source.state, f"{source.field}_{target.layer}" if declared.layers else source.field
                    ]
                    for target in targets
                )
                name = f"__invariant_{key}"
                if name in fields:
                    raise ValueError("rename fields starting with __invariant_; pLLM reserves them")
                invariants[name] = (source.state, views)
                bindings[key] = name
            elif isinstance(source, Operand):
                bindings[key] = source.name
            elif isinstance(source, Parameter) and source.field in fields:
                bindings[key] = source.field
            else:
                raise TypeError(
                    "@pllm.train_in_forward inputs are pllm.operand(...) or pllm.parameter fields of its own state"
                )
        invariant_names = tuple(
            key
            for key, source in sources.items()
            if (isinstance(source, Parameter) and source.state != self.state) or bindings[key] == "weight"
        )
        return bindings, invariants, invariant_names

    def description(self) -> MemberDeclaration:
        return MemberDeclaration(self.kind, tokens=self.tokens, visibility=self.visibility)

    def requirements(self) -> BackendRequirements:
        """Exact visibility makes the forward read chunks trained earlier in the same forward."""
        return BackendRequirements(
            parameter_targets=self.targets,
            exact_phases=TOKEN_PHASES[self.tokens] if self.visibility == "exact" else (),
        )

    @property
    def reads_taps(self) -> bool:
        """Its inputs are projection operands inside the forward."""
        return False

    def declare(self, operation: Operation) -> None:
        """Declare the request state's in-forward transition and the delta it applies at the target projections."""
        if operation.gradient is not None or operation.rows:
            raise ValueError("@pllm.train_in_forward updates its own state: remove rows= and @pllm.differentiate")
        if operation.phase is not When.IN_FORWARD:
            raise ValueError("@pllm.train_in_forward runs in Phase.IN_FORWARD; remove @pllm.on")
        context = operation.context
        definition = context.state_definition(self.state, "@pllm.train_in_forward needs a declared request state")
        if definition.scope is not StateScope.REQUEST:
            raise ValueError(f"@pllm.train_in_forward trains per request; declare {self.state!r} as pllm.RequestState")
        optimizer = definition.optimizer
        if isinstance(optimizer, AdamWConfig):
            raise ValueError(
                f"@pllm.train_in_forward trains {self.state!r} with SGD once per chunk; declare it with optimizer=pllm.SGD(lr), "
                "or with no optimizer when the method returns the next carry itself"
            )
        if optimizer is not None and self.chunk is None:
            raise ValueError(
                f"{self.state!r} has an optimizer, so @pllm.train_in_forward trains it per chunk; give chunk="
            )
        if self.flush is not None and optimizer is None:
            raise ValueError(f"flush='prompt_end' trains a short final chunk; declare {self.state!r} with an optimizer")
        fields = {
            key: replace(value, dtype=context.field_dtype(self.state, key, value.dtype).torch)
            for key, value in definition.field_specs().items()
        }
        effect = self.projection_delta(context.binding.dimensions.layer_count)
        bindings, invariants, invariant_names = self.bindings(operation, fields, effect.targets, optimizer)
        if set(fields) & set(get_args(OperandName)):
            raise ValueError(
                "rename the state fields that repeat an operand name (input, target, embedding, weight, prompt_end)"
            )
        admit_update(
            operation.function,
            fields,
            effect,
            context.binding.dimensions,
            bindings,
            {
                key: tuple(torch.empty(view.shape, device="meta") for view in views)
                for key, (_, views) in invariants.items()
            },
            gradient=optimizer is not None,
            chunked=self.chunk is not None,
        )
        function: Callable[..., UpdateOutput] = operation.function
        initialize = definition.init.initializer(context.binding, self.state, tuple(definition.fields))
        if self.chunk is not None:
            function, initialize = _chunked_in_forward(
                function,
                initialize,
                bindings,
                fields,
                effect,
                self.chunk,
                optimizer,
                self.flush,
                invariant_names,
                context.binding.dimensions,
            )
        declare_parameter_overlay(
            context.binding,
            operation.name,
            effect,
            fields,
            initialize=initialize,
            keys=definition.request_keys,
            phases=TOKEN_PHASES[self.tokens],
            identity=operation.identity,
            function=function,
            arguments=bindings,
            visibility=self.visibility,
            invariants=invariants,
            reads=tuple(
                context.states[name] for name in dict.fromkeys(resource for resource, _ in invariants.values())
            ),
        )


@dataclass(frozen=True, kw_only=True)
class CustomAttention(Effect):
    kind: ClassVar[str] = "custom_attention"
    layers: tuple[int, ...] | None
    keep: Keep
    window: int
    source: int
    sink: bool
    phase: ClassVar[When | None] = When.IN_FORWARD
    model_effect: ClassVar[bool] = True

    def requirements(self) -> BackendRequirements:
        return BackendRequirements(custom_attention=True, kv_layouts=self.layouts())

    @property
    def reads_taps(self) -> bool:
        """It reads state and earlier attention facts inside the forward."""
        return False

    @property
    def declared_first(self) -> bool:
        """Methods reading pllm.attention(...) facts read the attention method this registers."""
        return True

    def layouts(self) -> tuple[KVLayout, ...]:
        """Validate storage declarations at the authoring boundary."""
        layers, window, source, sink = (
            (-1,) if self.layers is None else self.layers,
            self.window,
            self.source,
            self.sink,
        )
        if self.keep not in ("all", "window", "none"):
            raise ValueError('custom_attention keep must be "all", "window" or "none"')
        if self.keep == "window":
            if window < 1 or source:
                raise ValueError('keep="window" needs window > 0 and source=0')
        elif window or sink:
            raise ValueError('window and sink need keep="window"')
        if self.keep == "none":
            if source < 1 or not layers or any(layer < source for layer in layers):
                raise ValueError(
                    'keep="none" needs explicit layers and source >= 1 pointing to an earlier layer; use @pllm.custom_forward with kv="peek" for top-layer sources'
                )
        elif source:
            raise ValueError('source needs keep="none"')
        return tuple(KVLayout(layer, self.keep, window, source, sink) for layer in layers)

    def declare(self, operation: Operation) -> None:
        context, binding = operation.context, operation.context.binding
        if binding.host or operation.gradient is not None or operation.rows or operation.phase is not When.IN_FORWARD:
            raise ValueError(
                "@pllm.custom_attention runs every model row; remove rows=, on and differentiate, and use make_llm"
            )
        count = binding.dimensions.layer_count
        layers = tuple(range(count)) if self.layers is None else self.layers
        if (
            not layers
            or any(type(layer) is not int or not 0 <= layer < count for layer in layers)
            or tuple(sorted(set(layers))) != layers
        ):
            raise ValueError(f"@pllm.custom_attention needs sorted distinct layers in 0..{count - 1}")
        parameters = tuple(signature(operation.function, eval_str=False).parameters.items())
        if len(parameters) < 2 or any(p.default is not SignatureParameter.empty for _, p in parameters[:2]):
            raise TypeError(f"{operation.name}: take q and kv first, without defaults, then markers")
        inputs: list[tuple[str, StateInput | DepthInput | AttentionFact]] = []
        for name, parameter in parameters[2:]:
            source = parameter.default
            if not isinstance(source, InputMarker):
                raise TypeError(f"{name}: give every attention input after q and kv a marker default")
            if isinstance(source, Attention):
                value = AttentionFact(source.layer, source.fact)
            else:
                value = source.bind(context).site_input(context)
                if not isinstance(value, (StateInput, DepthInput)):
                    raise TypeError(
                        "@pllm.custom_attention reads instance parameters, modules, depth and earlier attention facts"
                    )
                if isinstance(value, StateInput) and value.request:
                    raise ValueError(
                        f"{name} reads RequestState {value.resource!r}, but @pllm.custom_attention runs for every "
                        "scheduled token with instance-wide inputs; read an InstanceState and select per request "
                        "inside the math"
                    )
            inputs.append((name, value))
        binding.attention.add(AttentionMethod(operation.name, layers, operation.function, tuple(inputs)))
        binding.attention.layouts += expand_layouts(self.layouts(), count)
        binding.model_reads(tuple(source.resource for _, source in inputs if isinstance(source, StateInput)))
