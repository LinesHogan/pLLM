"""Assisted CPU execution. One real pLLM prefill row per simulated decoder unit."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from math import ceil
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

import pllm
from pllm import testing
from pllm.backends.vllm.architecture import hidden_binding
from pllm.backends.vllm.serving import RebaseReceipt, SequenceCapacity, UnitStats
from pllm.contracts.hidden_locator import HiddenSite
from pllm.contracts.packed_hidden import HiddenRowBatch, HiddenRows
from pllm.contracts.request_identity import RequestIdentity
from pllm.execution.step_driver import StepDriver
from pllm.execution.step_input import StepInput
from pllm.execution.tensor_frame import StepResult

from .sensors import WIDTH, Observation
from .telemetry import ExecutionMode
from .units import BackendSequence, BackendTrial, Prepared, Unit, read_trajectory
from .workload import OpenSkydiveWorkload


class CpuBackend:
    execution_mode: ExecutionMode = "assisted"

    def __init__(self, workload: OpenSkydiveWorkload = OpenSkydiveWorkload(), *, max_model_len: int = 2048):
        self.limit = max_model_len
        layers = max(2, abs(workload.probe_layer or 0) + 1)
        self.binding = (
            testing.final_hidden_binding(layers)
            if workload.probe_layer is None
            else hidden_binding(workload.probe_layer, HiddenSite.RESIDUAL, layers)
        )
        facts = testing.backend_facts(WIDTH, (self.binding,), layer_count=layers, max_lineages=4, memory_bytes=1 << 20)
        attachment = workload.plan_backend(*workload.specialize(facts, pllm.ExecutionOptions()))
        self.driver = StepDriver(testing.compile_execution(workload, facts), attachment)

    def admit(self, route: str, key: str = "") -> RequestIdentity:
        identity = RequestIdentity(uuid4().hex, 0, 0, route)
        self.driver.stage_online(identity, import_key=key)
        self.driver.schedule((), (), (identity.request_id,))
        return identity

    def step(self, identity: RequestIdentity, offset: int, features: torch.Tensor) -> tuple[float, ...]:
        driver = self.driver
        sampler = driver.labeler.prepare(
            np.array([1], np.int32),
            np.array([offset + 1], np.int32),
            np.array([offset], np.int32),
            np.array([driver.labeler.ids[identity.request_id]], np.int64),
            driver.next_step_id,
            keep=True,
        )
        rows = sampler.row_batch
        tap = HiddenRows(self.binding, features, np.zeros(1, np.int64))
        step = StepInput(rows, sampler, HiddenRowBatch(rows, (tap,)))
        driver.begin(step, None)
        driver.after_forward(step, None)
        driver.sample(None, None)
        result = driver.commit()
        if not isinstance(result, StepResult) or result.decision is None or result.decision.positions != (offset,):
            raise RuntimeError("expected a fresh prefill decision")
        return tuple(float(v) for v in result.decision.values[0])

    @asynccontextmanager
    async def sequence(
        self, route: str, *, release_route_on_exit: bool = True
    ) -> AsyncGenerator[BackendSequence, None]:
        seq = _CpuSequence(self, self.admit(route))
        try:
            yield seq
        finally:
            self.driver.retire_online(seq.identity.request_id)
            if release_route_on_exit:
                await self.release_route(route)

    async def prepare_media(self, observation: Observation) -> Prepared:
        images = [tile.image for tile in observation.view.tiles] if observation.view else [observation.frame]
        visual = sum(ceil(img.width / 28) * ceil(img.height / 28) for img in images)
        media = visual + ceil(observation.audio.size / 640)
        return Prepared(observation, media + 32 + len(images) * 20, visual, media)

    async def release_route(self, route: str) -> int:
        return self.driver.release_route(route)

    def close(self) -> None:
        self.driver.finish_call()
        self.driver.release()
        self.driver.close()


class _CpuWriter:
    def __init__(self, backend: CpuBackend, identity: RequestIdentity):
        self.backend = backend
        self.identity = identity
        self.pending: Prepared | None = None
        self.features = torch.zeros((1, WIDTH))
        self.generation: int = 0
        self.prefix = self.offset = 0

    @property
    def capacity(self) -> SequenceCapacity:
        pending = self.pending.token_count if self.pending else 0
        limit = self.backend.limit
        tail = int(self.prefix > 0)
        return SequenceCapacity(
            self.prefix, tail, pending, limit - self.prefix - tail - pending, limit, self.generation
        )

    async def append_prepared(self, prepared: Prepared) -> None:
        if self.pending or prepared.token_count >= self.capacity.remaining_tokens:
            raise ValueError("advance pending inputs or rebase first")
        self.pending = prepared

    async def trajectory(self) -> torch.Tensor:
        return read_trajectory(self.backend.driver.execution.trace.snapshot(), self.identity.route)

    async def advance(self, *, max_new_tokens: int) -> Unit:
        started = perf_counter()
        capacity = self.capacity
        inputs = capacity.pending_tokens + capacity.pending_tail
        if not inputs or not 0 < max_new_tokens <= capacity.remaining_tokens:
            raise ValueError("expected input and a bounded generation")
        media = 0
        if self.pending:
            media = self.pending.media_positions
            self.features = self.pending.observation.features()
        # Cooperative cancellation points without synthetic GPU sleeps.
        for _ in range(max_new_tokens):
            await asyncio.sleep(0)
        scores = self.backend.step(self.identity, self.offset, self.features)
        observation = self.pending.observation if self.pending else None
        self.pending = None
        self.offset += 1
        self.prefix += inputs + max_new_tokens - 1
        tokens = tuple(1 + (i + int(self.features.sum())) % 4 for i in range(max_new_tokens))
        elapsed = (perf_counter() - started) * 1000
        stats = UnitStats(inputs, media, len(tokens), elapsed, elapsed, self.generation)
        text = " ".join(map(str, tokens))
        if observation and observation.instruction.startswith("Name the square color"):
            rgb = np.asarray(observation.frame).mean(axis=(0, 1))
            text = "blue" if rgb[2] > rgb[1] else "green"
        return Unit(tokens, text, scores, stats, self.prefix)


class _CpuSequence(_CpuWriter):
    async def rebase(self, *, anchor: Prepared, preserve_route_state: bool = True) -> RebaseReceipt:
        if self.pending or not 0 < anchor.token_count < self.backend.limit:
            raise ValueError("invalid reset")
        started = perf_counter()
        old = self.prefix
        route = self.identity.route
        self.backend.driver.retire_online(self.identity.request_id)
        if not preserve_route_state:
            await self.backend.release_route(route)
        self.identity = self.backend.admit(route)
        self.prefix = self.offset = 0
        self.generation += 1
        await self.append_prepared(anchor)
        return RebaseReceipt(
            route,
            self.generation - 1,
            self.generation,
            old,
            anchor.token_count,
            preserve_route_state,
            (perf_counter() - started) * 1000,
        )

    @asynccontextmanager
    async def begin_trial(self, *, max_tokens: int) -> AsyncGenerator[BackendTrial, None]:
        if self.pending or max_tokens < 1:
            raise ValueError("expected parked parent and positive trial budget")
        key = uuid4().hex
        self.backend.driver.begin_trial(key, self.identity.route, key, self.offset, key)
        child = _CpuTrial(self, key, max_tokens)
        try:
            yield child
        finally:
            if child.live:
                await child.cancel()


class _CpuTrial(_CpuWriter):
    def __init__(self, parent: _CpuSequence, key: str, budget: int):
        super().__init__(parent.backend, parent.backend.admit(key, key))
        self.parent = parent
        self.prefix, self.offset, self.generation = parent.prefix, parent.offset, parent.generation
        self.features = parent.features
        self.live = True
        self.remaining = budget
        self.task: asyncio.Task[Unit] | None = None

    async def advance(self, *, max_new_tokens: int) -> Unit:
        if not self.live or self.task or max_new_tokens > self.remaining:
            raise ValueError("trial not ready or budget exceeded")
        self.task = asyncio.create_task(super().advance(max_new_tokens=max_new_tokens))
        try:
            unit = await self.task
            self.remaining -= len(unit.token_ids)
            return unit
        finally:
            self.task = None

    async def cancel(self) -> None:
        if self.live:
            if self.task:
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)
            self.backend.driver.discard_trial(self.identity.route)
            self.live = False

    async def promote(self) -> None:
        if not self.live or self.task or self.pending or self.offset <= self.parent.offset:
            raise RuntimeError("expected a completed trial")
        self.backend.driver.promote_trial(self.identity.route)
        self.live = False
        self.parent.prefix = self.prefix
        self.parent.features = self.features
        # Keep the parent's row labeler in its own coordinate system after a CoW promotion.
