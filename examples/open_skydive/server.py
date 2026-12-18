"""FastAPI + WebSocket server for the Open-Skydive Aim-Lab real-time Hero App."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

import pllm
from examples.open_skydive.session import LiveAimSession, build_config, is_multimodal_model, model_family
from examples.open_skydive.workload import SkydiveWorkload
from pllm import testing
from pllm.backends.vllm import compat
from pllm.backends.vllm.serving import AsyncVllmLlm

DEFAULT_MODEL = "Tongyi-MAI/MAI-UI-2B"


def verify_cpu(model: str, *, probe_weights: str = "") -> None:
    """Verify the declarative workload on CPU without starting a GPU engine."""
    workload = SkydiveWorkload(probe_weights=probe_weights)
    config = build_config(model)
    report = pllm.explain(workload, config)
    assert report.decision is not None
    assert report.preemption == "keep"
    result = testing.check(workload, config)
    assert result.passed
    print(
        f"CPU check passed: model={report.model.architecture}, "
        f"decision={report.decision.name}, family={model_family(model)}"
    )


def create_app(
    *,
    model: str = DEFAULT_MODEL,
    probe_weights: str = "",
    max_model_len: int = 2048,
    gpu_memory_utilization: float = 0.55,
    kv_cache_memory_bytes: int | None = None,
    quantum: int = 4,
    start_engine: bool = True,
) -> FastAPI:
    """Create the Open-Skydive Aim-Lab FastAPI app backed by a real AsyncVllmLlm engine."""
    workload = SkydiveWorkload(probe_weights=probe_weights)
    config = build_config(
        model,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        kv_cache_memory_bytes=kv_cache_memory_bytes,
    )
    multimodal = is_multimodal_model(model)
    state: dict[str, AsyncVllmLlm | None] = {"llm": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        if not start_engine:
            yield
            return
        async with pllm.make_async_llm(config, workload=workload) as llm:
            state["llm"] = llm
            try:
                yield
            finally:
                state["llm"] = None

    app = FastAPI(title="Open-Skydive Aim-Lab on pLLM", lifespan=lifespan)

    async def index() -> FileResponse:
        return FileResponse(Path(__file__).with_name("index.html"))

    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model,
            "family": model_family(model),
            "multimodal": multimodal,
            "vllm_035": compat.VLLM_035,
            "engine_ready": state["llm"] is not None,
        }

    async def websocket_endpoint(socket: WebSocket) -> None:
        await socket.accept()
        llm = state["llm"]
        if llm is None:
            await socket.send_json({"type": "error", "message": "GPU engine is not running."})
            await socket.close(code=1011)
            return

        send_lock = asyncio.Lock()

        async def emit(payload: dict[str, Any]) -> None:
            async with send_lock:
                await socket.send_json(payload)

        async def run_command(coro: Any) -> None:
            try:
                await coro
            except asyncio.CancelledError:
                return
            except Exception as exc:
                await emit({"type": "error", "message": str(exc)})

        session = LiveAimSession(llm, model=model, emit=emit, quantum=quantum)
        active_tasks: set[asyncio.Task[Any]] = set()
        try:
            await session.start()
            while True:
                message: dict[str, Any] = await socket.receive_json()
                kind = str(message.get("type", ""))
                if kind == "barge_in":
                    await session.barge_in(
                        reason=str(message.get("reason", "camera_pan")),
                        client_epoch=int(message["epoch"]) if "epoch" in message else None,
                    )
                    continue
                if kind == "directive":
                    await session.set_directive(
                        color=message.get("color"),
                        text=message.get("text"),
                        reason=str(message.get("reason", "color_switch")),
                    )
                    continue
                if kind == "frame":
                    coro = session.process_frame(
                        image_b64=str(message.get("image", "")),
                        client_epoch=int(message.get("epoch", 0)),
                        force=bool(message.get("force", False)),
                    )
                elif kind == "options":
                    coro = session.set_options(
                        speculative_mode=message.get("speculative_mode"),
                        auto_compact=message.get("auto_compact"),
                    )
                elif kind == "compact":
                    coro = session.compact(keep_recent=int(message.get("keep_recent", 1)))
                elif kind == "rebase":
                    coro = session.rebase(preserve_route_state=bool(message.get("preserve_route_state", True)))
                else:
                    await emit({"type": "error", "message": f"Unknown command: {kind!r}"})
                    continue
                task = asyncio.create_task(run_command(coro))
                active_tasks.add(task)
                task.add_done_callback(active_tasks.discard)
        except WebSocketDisconnect:
            pass
        finally:
            for task in list(active_tasks):
                task.cancel()
            await session.close()

    app.add_api_route("/", index, methods=["GET"])
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_websocket_route("/ws", websocket_endpoint)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--probe-weights", default="", help="Optional safetensors path for the linear probe head.")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--quantum", type=int, default=4, help="Tokens per cooperative advance() unit.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check-only", action="store_true", help="Run CPU explain + contract check only.")
    args = parser.parse_args()
    if args.check_only:
        verify_cpu(args.model, probe_weights=args.probe_weights)
        return
    app = create_app(
        model=args.model,
        probe_weights=args.probe_weights,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        quantum=args.quantum,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
