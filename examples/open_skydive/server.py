"""Offline dashboard and bidirectional WebSocket control for Open-Skydive."""

import argparse
import asyncio
from base64 import b64encode
from collections.abc import Callable
from contextlib import aclosing, suppress
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .backends import OMNI, CpuDriverBackend, PllmSequenceBackend, SequenceBackend
from .protocol import SessionCreated
from .runtime import POLICIES, OpenSkydiveSession, PolicyMode, TelemetryEvent

Factory = Callable[[], SequenceBackend]


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    policy: PolicyMode = "speculative_trial_apc"
    barge_in: bool = True


class Control(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    type: Literal["freeze", "resume", "replay", "barge_in"]
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    policy: PolicyMode | None = None
    barge_in: bool | None = None


def _png(image: Image.Image | None) -> str | None:
    if image is None:
        return None
    stream = BytesIO()
    image.save(stream, format="PNG")
    return b64encode(stream.getvalue()).decode("ascii")


def _payload(event: TelemetryEvent) -> dict[str, Any]:
    return {
        "type": "telemetry",
        **event.to_dict(),
        "desktop_png": _png(event.live_image),
        "consumed_png": _png(event.consumed_image),
    }


class _Connection:
    """Keep the receiver live while the producer waits for the next presentation."""

    def __init__(self, socket: WebSocket, factory: Factory, settings: Settings, pace: float):
        self.socket = socket
        self.factory = factory
        self.settings = settings
        self.pace = pace
        self.running = asyncio.Event()
        self.task: asyncio.Task[None] | None = None
        self.actor: OpenSkydiveSession

    async def stop(self) -> None:
        if self.task:
            task = self.task
            self.task = None
            task.cancel()
            with suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                await task

    async def replay(self) -> None:
        await self.stop()
        self.running.set()
        s = self.settings
        self.actor = OpenSkydiveSession(
            self.factory(), seed=s.seed, policy=s.policy, barge_in_ms=850 if s.barge_in else None
        )
        self.task = asyncio.create_task(self._play())

    async def _play(self) -> None:
        try:
            async with aclosing(self.actor.stream()) as events:
                async for event in events:
                    await self.running.wait()
                    await self.socket.send_json(_payload(event))
                    await asyncio.sleep(self.pace * (5 if event.kind == "trial_tentative" else 1))
                    await self.running.wait()
            report = self.actor.report
            assert report is not None
            await self.socket.send_json(
                {
                    "type": "complete",
                    "metrics": report.metrics,
                    "trials_promoted": report.trials_promoted,
                    "trials_discarded": report.trials_discarded,
                    "state_parity": report.state_parity,
                    "greedy_parity": report.greedy_parity,
                }
            )
        except WebSocketDisconnect:
            return
        except Exception as error:
            with suppress(WebSocketDisconnect, RuntimeError):
                await self.socket.send_json({"type": "error", "detail": str(error)})

    async def listen(self) -> None:
        await self.replay()
        try:
            while True:
                try:
                    message = Control.model_validate_json(await self.socket.receive_text())
                except ValidationError:
                    await self.socket.send_json({"type": "error", "detail": "Invalid control message"})
                    continue
                match message.type:
                    case "freeze":
                        self.running.clear()
                    case "resume":
                        self.running.set()
                    case "barge_in":
                        self.actor.barge_in()
                    case "replay":
                        changes = message.model_dump(exclude={"type"}, exclude_none=True)
                        self.settings = self.settings.model_copy(update=changes)
                        await self.replay()
        except WebSocketDisconnect:
            pass
        finally:
            await self.stop()


def create_app(backend_factory: Factory = CpuDriverBackend, *, pace: float = 0.28) -> FastAPI:
    """Create independent sequences per connection. No engine starts at import time."""
    app = FastAPI(title="Open-Skydive")
    pending: dict[str, Settings] = {}
    backend_name = backend_factory().name

    async def index() -> FileResponse:
        return FileResponse(Path(__file__).with_name("dashboard.html"))

    async def health() -> dict[str, str]:
        return {"status": "ok", "backend": backend_name}

    async def policies() -> dict[PolicyMode, str]:
        return POLICIES

    async def create(request: Request, settings: Settings) -> dict[str, Any]:
        key = uuid4().hex
        if len(pending) >= 256:
            pending.pop(next(iter(pending)))
        pending[key] = settings
        handshake = SessionCreated(key, 0, "1.0", ("barge_in", "replay", "freeze", "resume"))
        return {**handshake.to_dict(), "ws_url": str(request.url_for("connect", session_id=key))}

    async def connect(socket: WebSocket, session_id: str) -> None:
        settings = pending.pop(session_id, None)
        if settings is None:
            await socket.close(code=1008)
            return
        await socket.accept()
        await _Connection(socket, backend_factory, settings, pace).listen()

    app.add_api_route("/", index)
    app.add_api_route("/health", health)
    app.add_api_route("/api/policies", policies)
    app.add_api_route("/realtime/sd", create, methods=["POST"])
    app.add_api_websocket_route("/realtime/sd/ws/{session_id}", connect)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--model", default=OMNI)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    factory: Factory = CpuDriverBackend if args.mode == "cpu" else lambda: PllmSequenceBackend(args.model)
    uvicorn.run(create_app(factory), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
