"""A single-owner actor on the sandbox's monotonic media clock."""

import hashlib
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Literal

from PIL import Image

from .backends import (
    CpuDriverBackend,
    Decision,
    PllmSequenceBackend as PllmSequenceBackend,
    SequenceBackend,
)
from .protocol import BargeInEvent, CausalExecutorGate, CommandAction, MediaChunk, SafetyEvent
from .sandbox import DesktopSandbox, RaceEvent, ScoreMetrics
from .sensors import Observation, voice_cue
from .vision import ActiveVisionCropper, CropTransform, FrameDelta, TileDiffGate

PolicyMode = Literal[
    "serial_fresh",
    "resumable",
    "resumable_tile_crop",
    "resumable_probe",
    "speculative_trial_no_apc",
    "speculative_trial_apc",
]
POLICIES: dict[PolicyMode, str] = {
    "serial_fresh": "Fresh request for every decision",
    "resumable": "Keep the sequence and its route memory",
    "resumable_tile_crop": "Skip identical frames and crop changed controls",
    "resumable_probe": "Add the four-class prefill safety probe",
    "speculative_trial_no_apc": "Fork at soft VAD and replay the prefix with seeded frontiers",
    "speculative_trial_apc": "Fork at soft VAD with automatic prefix caching",
}
StepKind = Literal[
    "frame",
    "crop",
    "probe",
    "trial_begin",
    "trial_tentative",
    "barge_in",
    "trial_discard",
    "trial_promote",
    "safety",
    "commit",
    "receipt",
]


def _elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000


@dataclass(frozen=True)
class TelemetryEvent:
    timestamp_ms: int
    epoch: int
    policy: PolicyMode
    kind: StepKind
    live_frame: MediaChunk
    consumed_frame: MediaChunk | None
    crop: CropTransform | None
    tile_heatmap: tuple[tuple[float, ...], ...]
    aoi_ms: int
    retained_prefix_tokens: int
    encoder_calls_saved: int
    probe_probabilities: tuple[float, ...]
    tentative_command: CommandAction | None
    committed_action: CommandAction | None
    latency_ms: dict[str, float]
    live_image: Image.Image
    consumed_image: Image.Image | None

    def to_dict(self) -> dict[str, Any]:
        """Keep binary images off the JSON control plane."""
        data = {k: v for k, v in vars(self).items() if not k.endswith("_image")}
        for key in ("live_frame", "consumed_frame", "tentative_command", "committed_action"):
            if data[key] is not None:
                data[key] = data[key].to_dict()
        data["crop"] = vars(self.crop).copy() if self.crop else None
        return data


@dataclass(frozen=True)
class EpisodeReport:
    events: tuple[TelemetryEvent, ...]
    metrics: ScoreMetrics
    trials_discarded: int
    trials_promoted: int
    rollback_latency_ms: float
    encoder_calls: int
    encoder_calls_saved: int
    retained_prefix_tokens: int
    greedy_parity: bool | None
    state_parity: bool | None
    elapsed_ms: float


def race(seed: int, barge_in_ms: int | None, *, live: bool = False) -> DesktopSandbox:
    """Pair every policy on the same layout, voice and delays. Coalesce speech and UI invalidation."""
    seeded = DesktopSandbox(seed)
    (render,) = (e for e in seeded.events if e.kind == "DELAYED_RENDER")
    if barge_in_ms is None:
        return DesktopSandbox(seed, events=(render,))
    (modal,) = (e for e in seeded.events if e.kind == "DELAYED_MODAL")
    (blink,) = (e for e in seeded.events if e.kind == "BLINK_TARGET")
    # Some layouts move before speech resumes. Invalidate as soon as either signal arrives.
    shift = barge_in_ms if live else max(601, barge_in_ms - (seed % 2) * 100)
    return DesktopSandbox(
        seed,
        events=(
            render,
            RaceEvent("VOICE_BARGE_IN", barge_in_ms),
            RaceEvent("TABLE_REORDER", shift),
            RaceEvent("DELAYED_MODAL", barge_in_ms, max(100, modal.duration_ms)),
            RaceEvent("BLINK_TARGET", barge_in_ms + 1100, blink.duration_ms),
        ),
    )


class OpenSkydiveSession:
    """Stream one race step by step or consume it to completion with run()."""

    def __init__(
        self,
        backend: SequenceBackend | None = None,
        *,
        seed: int = 0,
        policy: PolicyMode = "speculative_trial_apc",
        barge_in_ms: int | None = 850,
    ):
        if policy not in POLICIES or (barge_in_ms is not None and barge_in_ms <= 600):
            raise ValueError("invalid policy or barge-in must follow the soft endpoint")
        self.backend: SequenceBackend = backend or CpuDriverBackend()
        self.policy: PolicyMode = policy
        self.desktop = race(seed, barge_in_ms)
        self.gate = CausalExecutorGate()
        self.tiles = TileDiffGate()
        self.vision = ActiveVisionCropper(max_size=(672, 448))
        self.speculative = policy.startswith("speculative_trial")
        self.use_tiles = policy not in ("serial_fresh", "resumable")
        self.use_probe = self.speculative or policy == "resumable_probe"
        self.events: list[TelemetryEvent] = []
        self.live: MediaChunk
        self.image: Image.Image
        self.delta: FrameDelta
        self.consumed: MediaChunk | None = None
        self.view: Image.Image | None = None
        self.transform: CropTransform | None = None
        self.tentative: CommandAction | None = None
        self.committed: CommandAction | None = None
        self.probabilities: tuple[float, ...] = ()
        self.latency: dict[str, float] = {}
        self.now = self.retained = self.discarded = self.promoted = 0
        self.injected = False
        self.report: EpisodeReport | None = None
        self.candidate: CommandAction | None = None

    def barge_in(self) -> None:
        """Latch client input until the next actor boundary. Never undo an external click."""
        if self.committed is None and self.gate.epoch == 0:
            self.injected = True

    def _event(self, kind: StepKind) -> TelemetryEvent:
        age = self.now - self.consumed.capture_ts_ms if self.consumed else 0
        heat = tuple(tuple(float(v) for v in row) for row in self.delta.tile_heatmap)
        event = TelemetryEvent(
            self.now,
            self.gate.epoch,
            self.policy,
            kind,
            self.live,
            self.consumed,
            self.transform,
            heat,
            age,
            self.retained,
            self.vision.encoder_calls_saved,
            self.probabilities,
            self.tentative,
            self.committed,
            self.latency.copy(),
            self.image,
            self.view,
        )
        self.events.append(event)
        return event

    def _capture(self, at: int) -> None:
        self.now = at
        self.image = self.desktop.frame(at)
        rev = self.desktop.display_rev(at)
        self.delta = self.tiles.update(self.image, display_rev=rev)
        self.live = MediaChunk(
            "invoice",
            self.gate.epoch,
            len(self.events) + 1,
            at,
            rev,
            "frame",
            *self.image.size,
            hashlib.sha256(self.image.tobytes()).hexdigest(),
            None,
        )
        if not self.gate.receive_media(self.live):
            raise RuntimeError("unexpected capture binding")

    def _select(self) -> StepKind:
        if not self.use_tiles or self.consumed is None:
            self.view, _ = self.vision.crop(self.image, (0, 0, *self.image.size))
            self.transform = None
        elif self.delta.changed:
            # Intersect the changed tiles with the action column. Keep all rows when
            # the modal covers the entire table, regardless of the seeded row order.
            left, top, right, bottom = self.delta.hot_bbox or (0, 0, *self.image.size)
            roi = (max(left, self.image.width // 2), max(top, 132), right, min(bottom, 356))
            if roi[0] < roi[2] and roi[1] < roi[3]:
                self.view, self.transform = self.vision.crop(self.image, roi)
            else:
                self.view, _ = self.vision.crop(self.image, (0, 0, *self.image.size))
                self.transform = None
        else:
            self.vision.select(self.image, self.delta)
            return "frame"
        self.consumed = self.live
        if self.transform:
            self.consumed = replace(
                self.live,
                kind="crop",
                width=self.view.width,
                height=self.view.height,
                payload_digest=hashlib.sha256(self.view.tobytes()).hexdigest(),
            )
        return "crop" if self.transform else "frame"

    async def _advance(self, start: int) -> Decision:
        assert self.view is not None and self.consumed is not None
        fresh = self.policy == "serial_fresh"
        self.retained = 0 if fresh else self.backend.prefix
        obs = Observation(self.view, self.desktop.audio_chunk(start, self.now), self.consumed.seq == self.live.seq)
        before = perf_counter()
        decision = await self.backend.advance(obs, fresh=fresh)
        self.latency["advance"] = _elapsed(before)
        self.probabilities = decision.probabilities if self.use_probe else ()
        return decision

    def _command(self, decision: Decision) -> CommandAction | None:
        frame = self.consumed
        if decision.point is None or decision.color is None or frame is None:
            return None
        point = self.transform.crop_to_desktop(*decision.point) if self.transform else decision.point
        return CommandAction(
            decision.color,
            "click",
            *point,
            None,
            frame.seq,
            frame.capture_ts_ms,
            frame.display_rev,
            (),
            frame.capture_ts_ms + 250,
            False,
        )

    async def _interrupt(self, barge: int) -> AsyncIterator[TelemetryEvent]:
        shift = next(e.at_ms for e in self.desktop.events if e.kind == "TABLE_REORDER")
        at = min(shift, barge)
        reason = "user_input" if self.injected else "ui_shift" if shift < barge else "user_speech"
        self.gate.close_gate_and_advance_epoch(BargeInEvent("invoice", self.gate.epoch + 1, reason, at))
        self._capture(at)
        yield self._event("barge_in")
        if self.speculative and not self.promoted:
            before = perf_counter()
            await self.backend.discard()
            self.latency["rollback"] = _elapsed(before)
            self.discarded += 1
            yield self._event("trial_discard")
        self.tentative = None
        self.probabilities = ()
        if shift < barge:
            # The gate is already shut. Speech and the modal invalidate the same proposal.
            self._capture(barge)
            yield self._event("frame")
        self.gate.reopen(self.gate.epoch)
        async for event in self._ground(barge, self.desktop.audio_track.transcript[-1].end_ms):
            yield event

    async def _ground(self, start: int, end: int) -> AsyncIterator[TelemetryEvent]:
        self.revealed = perf_counter()
        self._capture(end)
        yield self._event(self._select())
        self.candidate = self._command(await self._advance(start))
        if self.use_probe:
            yield self._event("probe")

    async def _decide(self) -> AsyncIterator[TelemetryEvent]:
        soft = self.desktop.audio_track.soft_endpoint_ms
        self._capture(soft - 50)
        yield self._event(self._select())
        await self._advance(self.now)
        if self.use_probe:
            yield self._event("probe")
        self.now = soft
        if self.speculative:
            await self.backend.begin_trial()
            yield self._event("trial_begin")
            self._capture(soft)
            yield self._event(self._select())
            self.tentative = self._command(await self._advance(0))
            yield self._event("probe")
            yield self._event("trial_tentative")
        if self.injected:
            self.desktop = race(self.desktop.seed, soft + 1, live=True)
        barge = self.desktop.audio_track.barge_in_ms
        if barge is not None:
            async for event in self._interrupt(barge):
                yield event
        elif self.speculative:
            self.revealed = perf_counter()
            self.now = soft + 150
            await self.backend.promote()
            self.promoted += 1
            self.candidate = self.tentative
            self.tentative = None
            yield self._event("trial_promote")
        else:
            async for event in self._ground(0, soft + 150):
                yield event

    def _authorize(self, action: CommandAction) -> None:
        epoch = self.gate.epoch
        cue = voice_cue(self.desktop.audio_chunk(self.desktop.audio_track.barge_in_ms or 0, self.now))
        allowed = cue == action.action_id
        scores = self.probabilities if self.use_probe else (float(allowed),)
        if self.use_probe:
            allowed &= self.probabilities[1] == max(self.probabilities)
        self.gate.queue(action, epoch)
        self.gate.record_safety(
            SafetyEvent(action.action_id, epoch, 1, "finished", "allow" if allowed else "block", scores)
        )

    def _dispatch(self, action: CommandAction) -> bool:
        epoch = self.gate.epoch

        def execute(command: CommandAction) -> None:
            result = self.desktop.execute(command, epoch, self.now)
            self.gate.receive_result(result)
            self.committed = command

        return self.gate.dispatch(action.action_id, epoch, self.now, execute)

    async def _commit(self) -> AsyncIterator[TelemetryEvent]:
        while self.candidate:
            action = self.candidate
            self._authorize(action)
            yield self._event("safety")
            # A live client can interrupt even between authorization and dispatch.
            if self.injected and not self.gate.epoch:
                barge = self.now + 1
                self.desktop = race(self.desktop.seed, barge, live=True)
                async for event in self._interrupt(barge):
                    yield event
                continue
            if self._dispatch(action):
                self.latency["reveal_to_action"] = _elapsed(self.revealed)
                yield self._event("commit")
                delay = max((e.duration_ms for e in self.desktop.events if e.kind == "DELAYED_RENDER"), default=0)
                self._capture(self.now + delay)
                self.desktop.present(self.gate, self.now)
                if action.action_id in self.gate.observed_evidence:
                    self.live = replace(self.live, last_presented_action_id=action.action_id)
                    yield self._event("receipt")
            break

    async def stream(self) -> AsyncGenerator[TelemetryEvent, None]:
        if self.events:
            raise RuntimeError("start a new session to replay")
        try:
            await self.backend.start(apc=self.policy == "speculative_trial_apc")
            started = perf_counter()
            async for event in self._decide():
                yield event
            async for event in self._commit():
                yield event
            elapsed = _elapsed(started)
            if self.discarded:
                await self.backend.verify()
            self.report = EpisodeReport(
                tuple(self.events),
                self.desktop.metrics(self.now),
                self.discarded,
                self.promoted,
                self.latency.get("rollback", 0.0),
                self.vision.encoder_calls,
                self.vision.encoder_calls_saved,
                self.retained,
                self.backend.greedy_parity,
                self.backend.state_parity,
                elapsed,
            )
        finally:
            await self.backend.close()

    async def run(self) -> EpisodeReport:
        async for _ in self.stream():
            pass
        assert self.report is not None
        return self.report
