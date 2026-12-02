"""Define immutable loop-carried dependencies and gated transition boundaries.

See execution.cross_step for compile-time discovery and execution.gated_transition
for execution against split-slot pools."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from pllm.contracts.write_contract import FieldKey, WriteContract


@dataclass(frozen=True, slots=True)
class StateEdge:
    """A carry on (position, step, layer); region names the live part of a field.

    Step edges close an output back onto the next invocation's input. Same-step
    edges must advance the layer coordinate, which makes that subgraph acyclic.
    ``kill`` means the writer replaces the destination region, not that it has no reads.
    """

    field: FieldKey
    delta_pos: int = 0
    delta_step: int = 1
    delta_layer: int = 0
    gate: str | None = None
    region: str = "full"
    kill: bool = False
    source_layer: int | None = None

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in (self.delta_pos, self.delta_step, self.delta_layer)):
            raise ValueError("edge distances must be integers")
        if self.delta_step < 0 or self.delta_step == 0 and self.delta_layer <= 0:
            raise ValueError("same-step layer edges must be strictly prograde (delta_layer > 0)")
        if self.source_layer is not None and (
            type(self.source_layer) is not int or self.source_layer < 0 or self.source_layer + self.delta_layer < 0
        ):
            raise ValueError("layer coordinates must be nonnegative integers")

    @property
    def target_layer(self) -> int | None:
        return None if self.source_layer is None else self.source_layer + self.delta_layer

    @classmethod
    def cross_layer(cls, field: FieldKey, source_layer: int, target_layer: int) -> StateEdge:
        return cls(field, delta_step=0, delta_layer=target_layer - source_layer, source_layer=source_layer)


@dataclass(frozen=True, slots=True)
class RecurrenceGraph:
    """Closed state back-edges and prograde edges, with exact per-edge layer slack.

    ``lookahead_slacks`` follows the order of same-step edges in ``edges``. It is
    derived, so a consumer cannot supply stale or inconsistent scheduling slack.
    """

    edges: tuple[StateEdge, ...]
    write_contract: WriteContract
    lookahead_slacks: tuple[int, ...] = field(init=False)
    gated: GatedTransition | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "lookahead_slacks", tuple(e.delta_layer for e in self.edges if e.delta_step == 0))

    def with_layer_edge(self, field: FieldKey, source_layer: int, target_layer: int) -> RecurrenceGraph:
        return RecurrenceGraph(
            (*self.edges, StateEdge.cross_layer(field, source_layer, target_layer)), self.write_contract, self.gated
        )


@dataclass(frozen=True, slots=True)
class GatedTransition:
    """Independent readout, scalar boolean gate and conditional state computation.

    All three callables take ``(*state_fields, *inputs)`` for a single lane.
    ``heavy`` returns a mapping containing exactly ``written_fields``. An opaque
    expert callable needs an independent readout supplied by its internal lowering;
    write metadata alone cannot reveal an arbitrary black box's output computation.
    """

    gate: Callable[..., torch.Tensor]
    readout: Callable[..., Any]
    heavy: Callable[..., Mapping[FieldKey, torch.Tensor]]
    written_fields: tuple[FieldKey, ...]
    contract: WriteContract
    state_fields: tuple[FieldKey, ...] = ()

    def __post_init__(self) -> None:
        if not self.state_fields:
            object.__setattr__(self, "state_fields", self.written_fields)
        if len(set(self.state_fields)) != len(self.state_fields):
            raise ValueError("state fields must be unique")
        if tuple(key for key, _ in self.contract.fields) != self.written_fields:
            raise ValueError("transition contract must describe exactly its written fields")
        if not set(self.written_fields) <= set(self.state_fields):
            raise ValueError("written fields must be state fields")
