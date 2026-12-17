"""Shared bounded inference and trajectory contracts."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol

import torch

from pllm.backends.vllm.serving import (
    PreparedMedia,
    RebaseReceipt,
    SequenceCapacity,
    UnitStats,
)
from pllm.execution.trace import TraceSnapshot

from .sensors import Observation
from .telemetry import ExecutionMode


@dataclass(frozen=True)
class Prepared:
    observation: Observation
    token_count: int
    visual_tokens: int
    media_positions: int
    native: PreparedMedia | None = None

    def rendered(self) -> PreparedMedia:
        if self.native is None:
            raise ValueError("expected native media")
        return self.native


@dataclass(frozen=True)
class Unit:
    token_ids: tuple[int, ...]
    text: str
    logits: tuple[float, ...]
    stats: UnitStats
    committed_prefix: int


def read_trajectory(snapshot: TraceSnapshot, route: str) -> torch.Tensor:
    for event in reversed(snapshot.events):
        if event.tensor_name == "trajectory":
            for identity, row in zip(event.identities, event.tensor(), strict=True):
                if identity.route == route:
                    return row
    raise RuntimeError(f"missing prefill trajectory for {route}")


class Writer(Protocol):
    @property
    def capacity(self) -> SequenceCapacity: ...
    async def append_prepared(self, prepared: Prepared) -> None: ...
    async def advance(self, *, max_new_tokens: int) -> Unit: ...
    async def trajectory(self) -> torch.Tensor: ...


class BackendTrial(Writer, Protocol):
    async def promote(self) -> None: ...
    async def cancel(self) -> None: ...


class BackendSequence(Writer, Protocol):
    async def rebase(self, *, anchor: Prepared, preserve_route_state: bool = True) -> RebaseReceipt: ...
    def begin_trial(self, *, max_tokens: int) -> AbstractAsyncContextManager[BackendTrial]: ...


class Backend(Protocol):
    execution_mode: ExecutionMode

    def sequence(
        self, route: str, *, release_route_on_exit: bool = True
    ) -> AbstractAsyncContextManager[BackendSequence]: ...
    async def release_route(self, route: str) -> int: ...
    async def prepare_media(self, observation: Observation) -> Prepared: ...
