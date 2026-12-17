"""Bounded ingress, one sequence owner, and independently revocable egress."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from hashlib import sha256

import torch

from .effects import Egress, Intent
from .sandbox import DesktopSandbox
from .sensors import Observation, voice_cue
from .telemetry import Ledger
from .units import Backend, BackendSequence, Prepared, Unit, Writer
from .vision import DeltaVisionEncoder
from .workload import PROBE_CLASSES


def digest(obs: Observation) -> str:
    data = sha256(obs.instruction.encode())
    data.update(obs.audio.tobytes())
    if obs.video is not None:
        data.update(obs.video.tobytes())
    elif obs.view:
        for tile in obs.view.tiles:
            data.update(tile.header.encode())
            data.update(tile.image.tobytes())
    else:
        data.update(obs.frame.tobytes())
    return data.hexdigest()


async def prepare(
    backend: Backend,
    trace: Ledger,
    obs: Observation,
    session: str = "A",
    epoch: int = 0,
    encoder: DeltaVisionEncoder | None = None,
    *,
    force: bool = False,
) -> Prepared:
    with trace.span("prep", session, epoch, frame_id=obs.frame_id) as data:
        if encoder and obs.video is None:

            def encode():
                return encoder.encode(
                    obs.frame, obs.frame_id, display_rev=obs.display_rev, cursor_box=obs.cursor_box, force_anchor=force
                )

            view = await asyncio.to_thread(encode) if backend.execution_mode == "native-media" else encode()
            data.update(
                anchor=view.anchor_id, full=view.full, pixel_ratio=view.pixel_ratio, changed_ratio=view.changed_ratio
            )
            obs = replace(obs, view=view)
        data["payload_hash"] = digest(obs)
        media = await backend.prepare_media(obs)
        data.update(
            visual_tokens=media.visual_tokens, media_positions=media.media_positions, token_count=media.token_count
        )
        return media


async def advance(
    seq: Writer, trace: Ledger, tokens: int, session: str = "A", epoch: int = 0, *, capture: float | None = None
) -> Unit:
    with trace.span("prefill_decode", session, epoch, budget=tokens) as data:
        unit = await seq.advance(max_new_tokens=tokens)
        stats = unit.stats
        data.update(
            input_positions=stats.input_positions,
            media_positions=stats.media_positions,
            generated_tokens=stats.generated_tokens,
            context_generation=stats.context_generation,
            advance_ms=stats.advance_ms,
            first_token_ms=stats.first_token_ms,
            committed_prefix=unit.committed_prefix,
        )
    with trace.span("decision", session, epoch, choice=choice(unit), text=unit.text) as decision:
        if capture is not None:
            decision.update(capture_ms=capture, aoi_ms=trace.now() - capture)
    return unit


def choice(unit: Unit) -> str:
    return PROBE_CLASSES[unit.logits.index(max(unit.logits))]


@dataclass(frozen=True)
class Stimulus:
    observation: Observation
    trial: bool = False
    interrupt: bool = False
    tokens: int = 1


@dataclass(frozen=True)
class Packet:
    media: Prepared
    capture: float
    epoch: int
    stimulus: Stimulus
    delivered: asyncio.Event = field(default_factory=asyncio.Event)
    started: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(frozen=True)
class StreamOptions:
    delta: bool = True
    preserve: bool = True
    pipelined: bool = True
    plan_tokens: int = 0
    observe_state: bool = False
    pace_ms: int = 0
    interrupt_ms: int = 0
    effects: bool = True


class OpenSkydiveSession:
    def __init__(self, backend: Backend, trace: Ledger, options: StreamOptions = StreamOptions(), *, seed: int = 0):
        self.backend = backend
        self.trace = trace
        self.options = options
        self.output = Egress(trace, DesktopSandbox(seed))
        self.encoder = DeltaVisionEncoder(anchor_interval=5 if options.delta else 1)
        self.ready: asyncio.Queue[Packet | None] = asyncio.Queue(maxsize=1)
        self.steps: list[int] = []
        self.units: list[Unit] = []
        self.visual_tokens: list[int] = []
        self.cancel_ms: float | None = None
        self.trial_started = asyncio.Event()
        self.zoom = False

    def barge_in(self) -> None:
        self.output.barge_in()

    async def _ingress(self, inputs: Iterable[Stimulus]) -> None:
        source = iter(inputs)
        start = self.trace.now()
        index = 0
        while True:
            if self.options.pace_ms:
                await asyncio.sleep(max(0, start + index * self.options.pace_ms - self.trace.now()) / 1000)
            capture = self.trace.now()
            item = next(source, None)
            if item is None:
                break
            obs = item.observation
            with self.trace.span("capture", epoch=self.output.gate.epoch, since=capture) as data:
                data.update(frame_id=obs.frame_id, audio_start_ms=obs.start_ms, audio_samples=len(obs.audio))
            if not item.trial and (item.interrupt or (self.output.playing and voice_cue(obs.audio))):
                self.output.barge_in(obs.start_ms)
            epoch = self.output.gate.epoch
            if self.output.played_samples:
                obs = replace(obs, instruction=f"[played samples={self.output.played_samples}] " + obs.instruction)
            media = await prepare(self.backend, self.trace, obs, epoch=epoch, encoder=self.encoder, force=self.zoom)
            if item.interrupt and item.trial and self.output.gate.is_open:
                # Control playback state independently of probe accuracy in the stop test.
                if not self.output.playing and self.output.queue.empty():
                    self.output.queue.put_nowait(Intent(epoch, "Playback stimulus"))
                if not self.output.first_chunk.is_set():
                    await self._await_playback()
            packet = Packet(media, capture, epoch, item)
            await self.ready.put(packet)
            if item.interrupt and item.trial:
                await packet.started.wait()
                try:
                    await asyncio.wait_for(self.output.stopped.wait(), self.options.interrupt_ms / 1000)
                except TimeoutError:
                    pass
                if self.output.gate.epoch == epoch:
                    self.barge_in()
            # Only the actor knows when the next delta has a valid reference.
            await packet.delivered.wait()
            index += 1
        await self.ready.put(None)

    async def _await_playback(self) -> None:
        async with asyncio.TaskGroup() as group:
            first = group.create_task(self.output.first_chunk.wait())
            stopped = group.create_task(self.output.stopped.wait())
            await asyncio.wait((first, stopped), return_when=asyncio.FIRST_COMPLETED)
            first.cancel()
            stopped.cancel()

    async def _attach(self, seq: BackendSequence, packet: Packet) -> Prepared:
        media = packet.media
        capacity = seq.capacity
        demand = media.token_count + packet.stimulus.tokens + self.options.plan_tokens
        if capacity.committed_tokens and demand > capacity.remaining_tokens - capacity.max_model_len // 4:
            obs = media.observation
            if obs.view and not obs.view.full:
                media = await prepare(
                    self.backend, self.trace, obs, epoch=packet.epoch, encoder=self.encoder, force=True
                )
            with self.trace.span("rebase", epoch=packet.epoch, preserved=self.options.preserve) as data:
                receipt = await seq.rebase(anchor=media, preserve_route_state=self.options.preserve)
                data.update(
                    dropped=receipt.dropped_prefix_tokens,
                    context_generation=receipt.context_generation,
                    committed_prefix=seq.capacity.committed_tokens,
                )
        else:
            with self.trace.span("submit", epoch=packet.epoch):
                await seq.append_prepared(media)
        return media

    async def _trial(self, seq: BackendSequence, packet: Packet) -> Unit | None:
        epoch = packet.epoch
        budget = packet.stimulus.tokens
        async with AsyncExitStack() as stack:
            with self.trace.span("trial_fork", epoch=epoch):
                trial = await stack.enter_async_context(seq.begin_trial(max_tokens=budget))
            with self.trace.span("submit", epoch=epoch):
                await trial.append_prepared(packet.media)
            if epoch != self.output.gate.epoch:
                # Unblock ingress wait even when barge-in arrived during trial setup.
                packet.started.set()
                start = self.trace.now()
                with self.trace.span("trial_cancel", epoch=epoch, in_flight=False):
                    await trial.cancel()
                self.cancel_ms = self.trace.now() - start
                return None
            async with asyncio.TaskGroup() as group:
                work = group.create_task(advance(trial, self.trace, budget, epoch=epoch, capture=packet.capture))
                stopped = group.create_task(self.output.stopped.wait())
                self.trial_started.set()
                packet.started.set()
                await asyncio.wait((work, stopped), return_when=asyncio.FIRST_COMPLETED)
                if packet.stimulus.interrupt:
                    await stopped
                stopped.cancel()
                step = None
                if self.options.observe_state and epoch == self.output.gate.epoch:
                    step = int((await trial.trajectory())[0]) + 1
                if epoch != self.output.gate.epoch:
                    start = self.trace.now()
                    with self.trace.span("trial_cancel", epoch=epoch, in_flight=not work.done()):
                        await trial.cancel()
                    self.cancel_ms = self.trace.now() - start
                    return None
                with self.trace.span("trial_promote", epoch=epoch):
                    await trial.promote()
                if step is not None:
                    self.steps.append(step)
                return work.result()

    async def _accept(self, seq: BackendSequence, packet: Packet, unit: Unit) -> None:
        obs = packet.media.observation
        if obs.view:
            self.encoder.confirm(obs.frame_id)
        self.units.append(unit)
        self.visual_tokens.append(packet.media.visual_tokens)
        if self.options.observe_state:
            if not packet.stimulus.trial:
                row = await seq.trajectory()
                self.steps.append(int(row[0]) + 1)
            with self.trace.span(
                "feedback", epoch=packet.epoch, steps=self.steps[-1], context_generation=unit.stats.context_generation
            ):
                pass
        if not self.options.effects or packet.epoch != self.output.gate.epoch:
            return
        if not self.output.gate.is_open:
            self.output.open()
        mode = choice(unit)
        self.zoom = mode == "ZOOM"
        if mode == "INTERRUPT" and self.output.playing:
            self.barge_in()
        elif mode == "ACT":
            self.output.propose(
                obs, packet.epoch, tuple(float(x) for x in torch.tensor(unit.logits).softmax(0)), unit.text
            )
        elif mode == "SPEAK":
            self.output.queue.put_nowait(Intent(packet.epoch, unit.text))
        elif mode == "REVIEW":
            with self.trace.span("gate", epoch=packet.epoch, review="approval required"):
                pass

    async def _actor(self) -> None:
        async with self.backend.sequence("A") as seq:
            while (packet := await self.ready.get()) is not None:
                if packet.stimulus.trial and (packet.epoch != self.output.gate.epoch or not self.output.gate.is_open):
                    packet.started.set()
                    unit = None
                elif packet.stimulus.trial:
                    unit = await self._trial(seq, packet)
                else:
                    media = await self._attach(seq, packet)
                    packet = replace(packet, media=media)
                    unit = await advance(
                        seq, self.trace, packet.stimulus.tokens, epoch=packet.epoch, capture=packet.capture
                    )
                if unit is None:
                    self.encoder.drop(packet.media.observation.frame_id)
                else:
                    await self._accept(seq, packet, unit)
                if self.options.pipelined:
                    packet.delivered.set()
                if self.options.plan_tokens:
                    await advance(seq, self.trace, self.options.plan_tokens, epoch=packet.epoch)
                packet.delivered.set()
        await self.output.queue.put(None)

    async def run(self, inputs: Iterable[Stimulus]) -> None:
        self.output.open()
        async with asyncio.TaskGroup() as group:
            group.create_task(self._ingress(inputs), name="ingress")
            group.create_task(self._actor(), name="sequence actor")
            group.create_task(self.output.run(), name="egress")
