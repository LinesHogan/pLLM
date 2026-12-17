"""Offline profiler with measured reference arms and a live duplex WebSocket."""

import argparse
import asyncio
from base64 import b64encode
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .backends import open_backend
from .benchmark import TITLES
from .experiments import Controls, Row, run_experiment
from .protocol import SessionCreated
from .runtime import OpenSkydiveSession, StreamOptions
from .speculation import invoice
from .telemetry import ExecutionMode, Ledger, SpanRecord, VramMonitor
from .units import Backend
from .workload import OpenSkydiveWorkload


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    delay_ms: Literal[0, 150, 300, 500] = 300
    quantum: Literal[2, 4, 8, 16] = 4


@dataclass(frozen=True)
class Profile:
    experiment: int
    execution_mode: ExecutionMode
    controls: Controls
    rows: list[Row]
    spans: list[SpanRecord]
    selected_arm: str
    serial_reference: str


def _profile(number: int, trace: Ledger, controls: Controls, rows: list[Row]) -> Profile:
    q = controls.quantum
    delay = controls.delay_ms
    active, serial = {
        1: ("delta_vision", "full_frame"),
        2: ("delta_vision/pipelined_prepare_media", "delta_vision/serial"),
        3: (f"independent_overlap/{delay}", f"serial/{delay}"),
        4: (f"slack_deadline/{q}", f"non_yielding/{q}"),
        5: ("barge_in", "direct"),
    }[number]
    return Profile(
        number, trace.execution_mode, controls, rows, trace.spans, active if controls.overlap else serial, serial
    )


async def _reference(backend: Backend, trace: Ledger, seed: int) -> None:
    trace.arm = "direct"
    session = OpenSkydiveSession(backend, trace, StreamOptions(observe_state=True), seed=seed)
    await session.run(invoice(session, follow_up=True, speculative=False))


async def _live(socket: WebSocket, backend: Backend, settings: Settings) -> None:
    ledger = Ledger(backend.execution_mode, arm="barge_in")
    controls = Controls(True, settings.delay_ms, settings.quantum)
    options = StreamOptions(observe_state=True, interrupt_ms=5000)
    session = OpenSkydiveSession(backend, ledger, options, seed=settings.seed)

    async def listen() -> None:
        try:
            while True:
                message = await socket.receive_json()
                if message == {"type": "barge_in"}:
                    session.barge_in()
                    return
        except WebSocketDisconnect:
            session.barge_in()

    async with asyncio.TaskGroup() as group:
        run = group.create_task(session.run(invoice(session, follow_up=True)))
        listener = group.create_task(listen())
        while not run.done():
            await asyncio.sleep(0.04)
            profile = _profile(5, ledger, controls, [])
            try:
                pcm = b64encode(session.output.drain_pcm()).decode("ascii")
                await socket.send_json(
                    {"type": "telemetry", **asdict(profile), "playing": session.output.playing, "pcm": pcm}
                )
            except WebSocketDisconnect:
                session.barge_in()
                listener.cancel()
                return
        listener.cancel()
    await _reference(backend, ledger, settings.seed)
    summary: Row = dict(local_stop_ms=session.output.local_stop_ms, cancel_settle_ms=session.cancel_ms)
    with suppress(WebSocketDisconnect):
        await socket.send_json({"type": "complete", **asdict(_profile(5, ledger, controls, [summary]))})


class Profiler:
    def __init__(self, backend: str, probe_weights: Path | None):
        self.pending: dict[str, Settings] = {}
        self.lock = asyncio.Lock()
        self.monitor = VramMonitor()
        self.backend = backend
        self.workload = OpenSkydiveWorkload(probe_weights=probe_weights)
        self.engine: Backend

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncGenerator[None, None]:
        with self.monitor.sampling() if self.backend == "vllm" else nullcontext():
            async with open_backend(self.backend, self.workload) as self.engine:
                try:
                    yield
                finally:
                    del self.engine

    async def index(self) -> FileResponse:
        return FileResponse(Path(__file__).with_name("dashboard.html"))

    async def health(self) -> dict[str, str]:
        return {"status": "ok", "backend": self.backend, "execution_mode": self.engine.execution_mode}

    async def scenarios(self) -> tuple[str, ...]:
        return TITLES

    async def profile(
        self, experiment: int, overlap: bool = True, delay_ms: int = 300, quantum: int = 4, seed: int = 0
    ) -> Profile:
        if not 1 <= experiment <= 5 or delay_ms not in (0, 150, 300, 500) or quantum not in (2, 4, 8, 16) or seed < 0:
            raise HTTPException(422, "Invalid scenario or controls")
        async with self.lock:
            controls = Controls(overlap, delay_ms, quantum)
            ledger = Ledger(self.engine.execution_mode)
            rows = await run_experiment(experiment, self.engine, ledger, seed, controls)
            if experiment == 5:
                await _reference(self.engine, ledger, seed)
            if self.backend == "vllm":
                self.monitor.check_vram_budget()
            return _profile(experiment, ledger, controls, rows)

    async def create(self, request: Request, settings: Settings) -> dict[str, str | int | list[str]]:
        key = uuid4().hex
        if len(self.pending) >= 256:
            self.pending.pop(next(iter(self.pending)))
        self.pending[key] = settings
        handshake = SessionCreated(key, 0, "2.0", ("barge_in",))
        return dict(
            session_id=key,
            epoch=handshake.epoch,
            capabilities=list(handshake.capabilities),
            ws_url=str(request.url_for("connect", session_id=key)),
        )

    async def connect(self, socket: WebSocket, session_id: str) -> None:
        settings = self.pending.pop(session_id, None)
        if not settings:
            await socket.close(code=1008)
            return
        await socket.accept()
        async with self.lock:
            await _live(socket, self.engine, settings)


def create_app(backend: str = "cpu", probe_weights: Path | None = None) -> FastAPI:
    profiler = Profiler(backend, probe_weights)
    app = FastAPI(title="Open-Skydive", lifespan=profiler.lifespan)
    app.add_api_route("/", profiler.index)
    app.add_api_route("/health", profiler.health)
    app.add_api_route("/api/scenarios", profiler.scenarios)
    app.add_api_route("/api/traces/{experiment}", profiler.profile)
    app.add_api_route("/realtime/sd", profiler.create, methods=["POST"])
    app.add_api_websocket_route("/realtime/sd/ws/{session_id}", profiler.connect)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "vllm"), default="cpu")
    parser.add_argument("--probe-weights", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.backend, args.probe_weights), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
