"""What one task invocation reads: its row index, input ports and differentiable state parameters.

A TensorFrame carries one step's rows; ports read hidden states, sampler feedback, state metadata and
parameters through a RowPlan and its per-invocation device RowIndex. Used by TensorDeclaration and TensorTask.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import torch

from pllm import _core
from pllm.contracts.backend_attachment import DecisionSpec
from pllm.contracts.hidden_locator import HiddenPhase, route_locator_tag
from pllm.contracts.packed_rows import PackedPhaseRow, PackedRows
from pllm.contracts.parameter_overlay import Projection
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.sampler import PackedSamplerGuidanceBatch
from pllm.contracts.semantic_graph import (
    HiddenInputSource,
    InputTokensInputSource,
    PackedSamplerRowsInputSource,
    SamplerFeedbackInputSource,
    SemanticInputSource,
    StateResource,
    TaskResultInputSource,
)
from pllm.contracts.state_ref import StateRef
from pllm.execution.cuda_stream import upload
from pllm.execution.module_graph import ModuleCall
from pllm.execution.ptts.page_bundle import PagePublication
from pllm.execution.ptts.request_state import RequestStateSelection
from pllm.execution.ptts.slot_pools import Slots
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.torch_private import register_gradient_hook

if TYPE_CHECKING:
    from pllm.execution.row_task_binding import WeightedBatch
    from pllm.execution.step_input import StepInput
    from pllm.execution.tensor_program import TensorBatch


Tensors = Mapping[str, torch.Tensor]
TensorMath = Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]
TensorReader = Callable[["TensorFrame", "TensorBatch"], torch.Tensor]


def field_values(
    values: tuple[torch.Tensor, ...], targets: tuple[torch.Tensor, ...], *, resource: str, validate: bool
) -> tuple[torch.Tensor, ...]:
    """Normalize imported or authored fields to storage precision, checking metadata at their input boundary."""
    if validate and (
        len(values) != len(targets)
        or any(
            value.shape != target.shape
            or value.device != target.device
            or (value.dtype != target.dtype and not (value.is_floating_point() and target.is_floating_point()))
            for value, target in zip(values, targets, strict=True)
        )
    ):
        raise ValueError(
            f"write to {resource} needs fields with layout shape/device and floating or matching integer dtypes"
        )
    return tuple(value.to(target.dtype) for value, target in zip(values, targets, strict=True))


def flat_gradient(fields: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return fields[0].flatten() if len(fields) == 1 else torch.cat(tuple(value.flatten() for value in fields))


def gradient_rows(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Give this consumer its own gradient edge without copying the forward value.
    result = value.view_as(value)
    register_gradient_hook(result, lambda gradient: gradient.masked_fill(~mask, 0))
    return result


# An immutable default that torch.compile can trace, unlike a default_factory.
_NO_METRICS: Mapping[str, torch.Tensor] = MappingProxyType({})


@dataclass(frozen=True)
class UpdateOutput:
    """What a training or overlay method returns: its output and 0-d device counters.

    `output` is the loss for `@pllm.train` methods; for `@pllm.train_in_forward` it is the unscaled residual
    the overlay adds, excluding the base projection. `changed` (bool) says whether state changed,
    `update_count` (int64) counts applied updates and `trained_rows` (int64) the rows that trained.
    All three are 0-d tensors on the output's device, never Python scalars, so the step needs no host sync.
    `metrics` are extra 0-d device tensors returned in the step result.
    """

    output: torch.Tensor
    changed: torch.Tensor
    update_count: torch.Tensor
    trained_rows: torch.Tensor
    metrics: Mapping[str, torch.Tensor] = field(default_factory=lambda: _NO_METRICS)

    @classmethod
    def unchanged(cls, output: torch.Tensor) -> "UpdateOutput":
        """A residual-only result with device-valued zero counters."""
        return cls(
            output,
            output.new_zeros((), dtype=torch.bool),
            output.new_zeros((), dtype=torch.int64),
            output.new_zeros((), dtype=torch.int64),
        )


@dataclass(frozen=True, slots=True)
class OverlayTargetResult:
    target: Projection
    update: UpdateOutput


@dataclass(frozen=True, slots=True)
class OverlayEntry:
    identity: RequestIdentity
    before_ref: StateRef
    after_ref: StateRef
    targets: tuple[OverlayTargetResult, ...]

    @property
    def changed(self) -> torch.Tensor:
        return torch.stack(tuple(target.update.changed for target in self.targets)).any()


@dataclass(frozen=True, slots=True)
class Observation:
    name: str
    value: torch.Tensor
    row: PackedPhaseRow | None = None
    ref: StateRef | None = None
    step_id: int | None = None
    gradient: bool = False
    identities: tuple[RequestIdentity, ...] = ()
    # Each exported row's token position within its request.
    positions: tuple[int, ...] = ()
    layers: torch.Tensor | None = None
    iteration: int = 0
    export: Literal["drop", "block"] | None = None
    dropped_rows: int = 0


@dataclass(frozen=True, slots=True)
class InvocationOutput:
    selection: RequestStateSelection
    guidance: tuple[PackedSamplerGuidanceBatch, ...]
    publication: PagePublication | None
    loss: torch.Tensor | None = None
    value: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class DecisionRows:
    """Owned device values and the fresh input rows that produced them, in the same order."""

    identities: tuple[RequestIdentity, ...]
    positions: tuple[int, ...]
    values: torch.Tensor

    def validate(self, spec: DecisionSpec, expected: PackedRows) -> None:
        # Fast path when row order matches packed order; fall back to set comparison only when reordered.
        expected_positions = tuple(expected.token_offsets.tolist())
        same_rows = len(self.identities) == len(expected) and len(self.positions) == len(expected)
        if same_rows and (self.identities != expected.identities or self.positions != expected_positions):
            same_rows = set(zip(self.identities, self.positions)) == set(zip(expected.identities, expected_positions))
        if not same_rows or self.values.shape != spec.shape(len(expected)) or self.values.dtype != spec.dtype.torch:
            raise ValueError(f"decision {spec.name!r} has missing or mismatched rows for step {expected.batch.step_id}")
        # Device scores are checked after the worker's asynchronous copy, never inside a graph.
        if self.values.device.type == "cpu" and not torch.isfinite(self.values).all():
            raise ValueError(f"decision {spec.name!r} returned nonfinite scores")


@dataclass(frozen=True, slots=True)
class StepResult:
    value: torch.Tensor | None
    invocation: InvocationOutput
    entries: tuple[OverlayEntry, ...] = ()
    input_gradients: Mapping[tuple[str, str], torch.Tensor] = field(
        default_factory=lambda: dict[tuple[str, str], torch.Tensor]()
    )
    parameter_gradient_fields: Mapping[StateRef, tuple[torch.Tensor, ...]] = field(
        default_factory=lambda: dict[StateRef, tuple[torch.Tensor, ...]]()
    )

    metrics: Mapping[str, torch.Tensor] = field(default_factory=lambda: dict[str, torch.Tensor]())
    # A host training step's state after its update, by field name: owned copies on the step's stream. Empty for
    # engine steps.
    parameters: Mapping[str, torch.Tensor] = field(default_factory=lambda: dict[str, torch.Tensor]())

    decision: DecisionRows | None = None

    @property
    def parameter_gradients(self) -> Mapping[StateRef, torch.Tensor]:
        """Explicit flat inspection; execution retains the original gradient fields."""
        return {ref: flat_gradient(values) for ref, values in self.parameter_gradient_fields.items()}

    @property
    def loss(self) -> torch.Tensor | None:
        return self.invocation.loss

    @property
    def guidance(self) -> tuple[PackedSamplerGuidanceBatch, ...]:
        return self.invocation.guidance

    @property
    def publication(self) -> PagePublication | None:
        return self.invocation.publication


TensorOutput = StepResult | torch.Tensor | None


@dataclass(frozen=True, slots=True)
class TensorPort:
    """A graph input, its tensor reader and the value handed to the declared method."""

    source: SemanticInputSource
    read: TensorReader
    rowwise: bool = True
    field: int | None = None
    row_input: str = ""
    adapt: Callable[[torch.Tensor], torch.Tensor | ModuleCall] = lambda value: value


def take_rows(values: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
    """`values[rows]` along dim 0: a view when the rows repeat one row or run consecutively, else one gather."""
    first = rows[0] if rows else 0
    if len(set(rows)) == 1:
        return values[first : first + 1].expand(len(rows), *values.shape[1:])
    if tuple(rows) == tuple(range(first, first + len(rows))):
        return values.narrow(0, first, len(rows))
    return values.index_select(0, upload(rows, values.device))


@dataclass(frozen=True, slots=True)
class RowPlan:
    """Host row facts and authorized slots that TensorExecutor stages into its fixed table.

    Columns serialize in sampler/samples/states/versions/packed order; sources are [state, field] slots. Writes pair the
    update-state positions with their issued destination slots.
    """

    columns: Slots
    sources: Slots
    updated: Slots
    last: Slots
    writes: tuple[tuple[int, ...], Slots] | None = None

    @classmethod
    def build(cls, data: "TensorFrame", batch: TensorBatch) -> "RowPlan":
        """Resolve invocation columns and last-state positions in one native array operation."""
        rows, selection = data.rows, batch.selection
        columns, updated, last = _core.row_plan(
            rows.batch.columns,
            rows.indices,
            data.step.sampler_rows.packed_indices,
            rows.batch.identity_data,
            rows.batch.identity_offsets,
            selection.rows.identity_indices,
            selection.state_indices,
            selection.refs.versions,
            selection.instance if selection.groups else False,
        )
        sources = batch.roots.slot_matrix()[1] if batch.roots else np.empty((0, 0), dtype=np.int64)
        return cls(columns, sources, updated, last)

    @property
    def packed(self) -> Slots:
        """Packed positions used to gather hidden slots."""
        return self.columns[4]

    @property
    def sampler(self) -> Slots:
        """Sampler positions, with -1 for tokens that have no sampled output."""
        return self.columns[0]


class RowIndex(NamedTuple):
    """An invocation's fixed device row columns (padding rows point at the sink state)."""

    sampler: torch.Tensor
    samples: torch.Tensor
    states: torch.Tensor
    versions: torch.Tensor
    packed: torch.Tensor


def row_plan(data: "TensorFrame", batch: TensorBatch) -> RowPlan:
    """The invocation's host row facts, built on first use; tasks without row inputs never need them."""
    if data.plan is None:
        data.plan = RowPlan.build(data, batch)
    return data.plan


class ParameterGradients(MutableMapping[StateRef, tuple[torch.Tensor, ...]]):
    """Stacked parameter derivatives; per-state views are created only when inspected."""

    def __init__(
        self, refs: StateRefs, values: torch.Tensor, previous: Mapping[StateRef, tuple[torch.Tensor, ...]]
    ) -> None:
        if isinstance(previous, ParameterGradients) and previous._fields is None and previous.refs == refs:
            previous = previous.previous
        self.refs, self.stacked = refs, values
        self.previous: Mapping[StateRef, tuple[torch.Tensor, ...]] = previous
        self._fields: dict[StateRef, tuple[torch.Tensor, ...]] | None = None

    def _materialize(self) -> dict[StateRef, tuple[torch.Tensor, ...]]:
        if self._fields is None:
            self._fields = dict(self.previous)
            self._fields.update((ref, (value,)) for ref, value in zip(self.refs, self.stacked.unbind(), strict=True))
        return self._fields

    def __getitem__(self, ref: StateRef) -> tuple[torch.Tensor, ...]:
        return self._materialize()[ref]

    def __setitem__(self, ref: StateRef, values: tuple[torch.Tensor, ...]) -> None:
        self._materialize()[ref] = values

    def __delitem__(self, ref: StateRef) -> None:
        del self._materialize()[ref]

    def __iter__(self) -> Iterator[StateRef]:
        return iter(self._materialize())

    def __len__(self) -> int:
        return len(self._materialize())


@dataclass(frozen=True, slots=True)
class FixedRows:
    """The gathered inputs of one fixed-table body, built by TensorExecutor; every row read goes through it.

    `fields` hold each field's pages for the `states` states and the padding sink at index `states`,
    `index` the device row columns,
    `active` marks real rows (padding rows are False), `hidden` the hidden slots per locator and `row_inputs`
    the indirectly addressed token and sampler rows. `leaf` is the differentiable copy of the flat parameter
    field when the body differentiates parameters; `resources` are the tables of other resources the task reads.
    """

    fields: tuple[torch.Tensor, ...]
    states: int
    index: RowIndex
    active: torch.Tensor
    hidden: Mapping[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]]
    row_inputs: Mapping[str, torch.Tensor]
    leaf: torch.Tensor | None = None
    resources: Mapping[StateResource, FixedRows] = field(default_factory=lambda: dict[StateResource, "FixedRows"]())

    def for_resource(self, resource: StateResource) -> FixedRows:
        """The table of `resource`: this one, or that of another resource the task also reads."""
        return self.resources.get(resource, self)


@dataclass(slots=True)
class TensorFrame:
    step: StepInput
    rows: PackedRows
    entries: list[OverlayEntry] = field(default_factory=lambda: list[OverlayEntry]())
    input_gradients: dict[tuple[str, str], torch.Tensor] = field(
        default_factory=lambda: dict[tuple[str, str], torch.Tensor]()
    )
    parameter_gradient_fields: MutableMapping[StateRef, tuple[torch.Tensor, ...]] = field(
        default_factory=lambda: dict[StateRef, tuple[torch.Tensor, ...]]()
    )
    training: UpdateOutput | None = None
    # A host training step's updated state fields, by name (StepResult.parameters).
    parameters: dict[str, torch.Tensor] = field(default_factory=lambda: dict[str, torch.Tensor]())
    replacements: tuple[tuple[int, tuple[torch.Tensor, ...]], ...] = ()
    plan: RowPlan | None = None
    # Set only on the copy a fixed-table body evaluates.
    fixed: FixedRows | None = None
    # Owned by row_task_binding's weighted batch training.
    weighted: WeightedBatch | None = None
    decision: DecisionRows | None = None

    def producer_rows(self, phase: HiddenPhase | None) -> PackedRows:
        """Select the producer's eligible rows in this frame's order without inspecting records. The frame holds
        one row per request, so every-token readers take all of the step's fresh tokens instead."""
        if phase is HiddenPhase.ALL:
            return self.step.rows.producer_rows(phase)
        return self.rows.producer(phase)

    @property
    def table(self) -> FixedRows:
        """The fixed-table inputs; only fixed bodies read rows."""
        assert self.fixed is not None
        return self.fixed


def feedback_port(name: Literal["base_logits", "sampled_tokens"]) -> TensorPort:
    return TensorPort(SamplerFeedbackInputSource(), lambda data, batch: data.table.row_inputs[name], row_input=name)


def training_observations(
    data: TensorFrame, batch: TensorBatch, losses: torch.Tensor, inputs: Tensors
) -> tuple[Observation, ...]:
    if not batch.observing:
        return ()
    return tuple(
        Observation(name, tensor, row, ref, data.step.rows.step_id, gradient)
        for position, row in enumerate(data.rows)
        for index in (batch.selection.row_states[row.identity],)
        for ref in (batch.selection.refs[index],)
        for name, tensor, gradient in (
            *((name, tensor[position], False) for name, tensor in inputs.items()),
            ("loss", losses if losses.ndim == 0 else losses[index], False),
            ("parameters.grad", flat_gradient(data.parameter_gradient_fields[ref]), True),
        )
    )


def hidden_locator_key(source: HiddenInputSource) -> tuple[str, str, str]:
    """Lookup key matching `PackedHiddenResourceBinding.locator_key`."""
    if source.route is not None:
        return (route_locator_tag(source.route), "wildcard", source.site.value)
    return (str(source.layer), "index", source.site.value)


def hidden_port(source: HiddenInputSource) -> TensorPort:
    """Gather the declared module's slots, promoting model dtypes for FP32 consumer math."""
    key = hidden_locator_key(source)

    def hidden(data: TensorFrame, batch: TensorBatch) -> torch.Tensor:
        value, slots = data.table.hidden[key]
        result = value.index_select(0, slots)
        return result.to(torch.float32) if result.dtype in (torch.float16, torch.bfloat16) else result

    return TensorPort(source, hidden)


def layer_logits_port(source: HiddenInputSource, columns: tuple[int, ...]) -> TensorPort:
    """Gather the step's layer logits, [rows, layers, vocab] in FP32, keeping the marker's `columns` of the probed
    layers; views and a stack keep the read free of host-to-device copies, so captured bodies replay it."""
    key = hidden_locator_key(source)

    def read(data: TensorFrame, batch: TensorBatch) -> torch.Tensor:
        value, slots = data.table.hidden[key]
        rows = value.index_select(0, slots)
        return rows if columns == tuple(range(rows.shape[1])) else torch.stack([rows[:, c] for c in columns], 1)

    return TensorPort(source, read)


def routed_layer_logits_port(source: HiddenInputSource) -> TensorPort:
    """Gather the step's dynamically routed layer logits [rows, vocab] in FP32."""
    key = hidden_locator_key(source)

    def read(data: TensorFrame, batch: TensorBatch) -> torch.Tensor:
        value, slots = data.table.hidden[key]
        return value.index_select(0, slots)

    return TensorPort(source, read)


def sample_index_port(source: PackedSamplerRowsInputSource) -> TensorPort:
    """Read packed sample indices for the invocation rows."""

    return TensorPort(source, lambda data, batch: data.table.index.samples)


def input_tokens_port(history: int) -> TensorPort:
    """Read the invocation's current token and lookbacks, in row order."""

    def read(data: TensorFrame, batch: TensorBatch) -> torch.Tensor:
        return data.table.row_inputs["input_tokens"][:, : history + 1]

    return TensorPort(InputTokensInputSource(history), read, row_input="input_tokens")


def result_port(source: TaskResultInputSource) -> TensorPort:
    """Read a previously evaluated task's named output."""

    def read(data: TensorFrame, batch: TensorBatch) -> torch.Tensor:
        value = batch.results[source.task, source.output]
        if batch.stream is not None and value.is_cuda:
            # The producer's allocation can otherwise be recycled before this lane finishes reading it.
            value.record_stream(batch.stream)
        return value

    return TensorPort(source, read)
