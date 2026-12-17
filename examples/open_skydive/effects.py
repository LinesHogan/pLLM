"""Epoch-fenced sandbox effects and an interruptible PCM playback sink."""

import asyncio
from dataclasses import dataclass
from hashlib import sha256

from .protocol import BargeInEvent, CausalExecutorGate, CommandAction, MediaChunk, SafetyEvent
from .sandbox import DesktopSandbox
from .sensors import Observation, button, voice_cue
from .telemetry import Ledger


@dataclass(frozen=True)
class Intent:
    epoch: int
    text: str
    action: CommandAction | None = None
    enqueued_ms: float = 0.0


class Egress:
    def __init__(self, ledger: Ledger, desktop: DesktopSandbox):
        self.trace = ledger
        self.desktop = desktop
        self.gate = CausalExecutorGate()
        self.queue: asyncio.Queue[Intent | None] = asyncio.Queue()
        self.playing = False
        self.stopped = asyncio.Event()
        self.played_samples = 0
        self.pcm = bytearray()
        self.first_chunk = asyncio.Event()
        self.local_stop_ms: float | None = None

    def barge_in(self, at: int = 850) -> None:
        """Synchronous revocation, independent of the actor's current engine await."""
        start = self.trace.now()
        epoch = self.gate.epoch + 1
        with self.trace.span("barge_in", epoch=epoch, played_samples=self.played_samples):
            self.playing = False
            self.stopped.set()
            self.pcm.clear()
            self.gate.close_gate_and_advance_epoch(BargeInEvent("invoice", epoch, "user_speech", at))
            while not self.queue.empty():
                if self.queue.get_nowait() is None:
                    self.queue.put_nowait(None)
                    break
            with self.trace.span("gate", epoch=epoch, state="CLOSED"):
                pass
        self.local_stop_ms = self.trace.now() - start

    def open(self) -> None:
        with self.trace.span("gate", epoch=self.gate.epoch, state="OPEN"):
            self.gate.reopen(self.gate.epoch)
            self.stopped = asyncio.Event()

    def propose(self, obs: Observation, epoch: int, scores: tuple[float, ...], text: str) -> None:
        cue = voice_cue(obs.audio)
        if not cue or epoch != self.gate.epoch:
            return
        if self.trace.execution_mode == "native-media" and cue not in text.upper():
            return
        point = button(obs.frame, cue)
        if point is None:
            return
        at = obs.start_ms + len(obs.audio) // 16
        frame = MediaChunk(
            "invoice",
            epoch,
            obs.frame_id,
            at,
            obs.display_rev,
            "frame",
            *obs.frame.size,
            sha256(obs.frame.tobytes()).hexdigest(),
            None,
        )
        action = CommandAction(cue, "click", *point, None, frame.seq, at, obs.display_rev, (), at + 250, False)
        with self.trace.span("gate", epoch=epoch, proposal=cue):
            if self.gate.receive_media(frame) and self.gate.queue(action, epoch):
                self.gate.record_safety(SafetyEvent(cue, epoch, 1, "finished", "allow", scores))
                self.queue.put_nowait(Intent(epoch, text, action, self.trace.now()))

    async def _play(self, intent: Intent) -> None:
        # Clock 10 ms synthesized PCM chunks. The Thinker has no Talker.
        audio = self.desktop.audio_chunk(0, 600)
        self.playing = True
        stop = self.stopped
        for offset in range(0, len(audio), 160):
            try:
                async with asyncio.timeout(0.01):
                    await stop.wait()
                break
            except TimeoutError:
                if stop.is_set():
                    break
                chunk = audio[offset : offset + 160]
                self.pcm.extend(chunk.tobytes())
                self.played_samples += len(chunk)
                self.first_chunk.set()
        self.playing = False
        with self.trace.span(
            "feedback", epoch=intent.epoch, played_samples=self.played_samples, interrupted=stop.is_set()
        ):
            pass

    def drain_pcm(self) -> bytes:
        data = bytes(self.pcm)
        self.pcm.clear()
        return data

    def _dispatch(self, action: CommandAction, epoch: int, enqueued_ms: float) -> None:
        # Advance the grounding clock by real host queue delay so max-age and deadlines fire.
        elapsed_ms = int(max(0.0, self.trace.now() - enqueued_ms))
        at = action.grounding_capture_ts_ms + elapsed_ms

        def execute(command: CommandAction) -> None:
            result = self.desktop.execute(command, epoch, at)
            with self.trace.span("ack", epoch=epoch, status=result.status):
                self.gate.receive_result(result)

        with self.trace.span("dispatch", epoch=epoch, action=action.action_id, age_ms=elapsed_ms) as data:
            data["committed"] = self.gate.dispatch(action.action_id, epoch, at, execute)
        if data["committed"]:
            delay = max((e.duration_ms for e in self.desktop.events if e.kind == "DELAYED_RENDER"), default=0)
            with self.trace.span("render", epoch=epoch):
                self.desktop.frame(at + delay)
                self.desktop.present(self.gate, at + delay)

    async def run(self) -> None:
        while (intent := await self.queue.get()) is not None:
            if intent.epoch != self.gate.epoch or not self.gate.is_open:
                continue
            with self.trace.span("feedback", epoch=intent.epoch, emit=intent.text):
                pass
            if intent.action:
                self._dispatch(intent.action, intent.epoch, intent.enqueued_ms)
            else:
                await self._play(intent)
