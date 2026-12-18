"""Live Aim-Lab async session driving pLLM's multimodal streaming, CoW trials, and KV compaction."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from uuid import uuid4

from PIL import Image
from vllm import SamplingParams

import pllm
from examples.open_skydive.vision import (
    VALID_COLORS,
    DeltaFrameCompressor,
    FrameCompression,
    ParsedAction,
    decode_image_b64,
    extract_target_color,
    parse_grounding_action,
)
from examples.open_skydive.workload import PROBE_LABELS
from pllm.backends.vllm import compat
from pllm.backends.vllm.sequence import PreparedMedia, ResumableSequence, SpeculativeTrial
from pllm.backends.vllm.serving import AsyncVllmLlm
from pllm.contracts.feedback import DecisionOutput

EventSink = Callable[[dict[str, Any]], Awaitable[None]]

VIEWPORT_W = 560
VIEWPORT_H = 420

UITARS_SYSTEM = (
    "You are a fast Aim-Lab GUI agent. You receive viewport screenshots (560x420) with colored circular targets. "
    "Output ONLY one line: Action: click(start_box='(x,y)') in 0..1000 coordinates. "
    "Click the center of the circle matching the requested color. "
    "If no circle of that color is visible, click the matching colored edge arrow beacon to pan the camera."
)

MAI_UI_SYSTEM = (
    "You are a GUI agent. You are given a task and screenshots. Perform the next action using the mobile_use tool.\n\n"
    "# Tools\n"
    "You may call one function to assist with the user query.\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '{"type": "function", "function": {"name": "mobile_use", "description": "Use a touchscreen to interact with a screen.", '
    '"parameters": {"properties": {"action": {"enum": ["click", "swipe", "wait"], "type": "string"}, '
    '"coordinate": {"description": "(x, y) in 0..999 normalized coordinates.", "type": "array"}, '
    '"direction": {"enum": ["up", "down", "left", "right"], "type": "string"}}, "required": ["action"], "type": "object"}}}\n'
    "</tools>\n\n"
    "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": "mobile_use", "arguments": {"action": "click", "coordinate": [500, 500]}}\n'
    "</tool_call>\n\n"
    "# Rules\n"
    "- Output the JSON inside <tool_call></tool_call> immediately.\n"
    "- Click the circle matching the requested color. If no circle of that color exists, click the matching colored edge arrow button."
)


def model_family(model: str) -> str:
    lowered = model.lower()
    if "mai-ui" in lowered:
        return "mai-ui"
    if "ui-tars" in lowered:
        return "ui-tars"
    if "omni" in lowered:
        return "qwen-omni"
    if "qwen2.5-vl" in lowered or "qwen2-vl" in lowered or "qwen3-vl" in lowered or "minicpm" in lowered:
        return "qwen-vl"
    return "text"


def is_multimodal_model(model: str) -> bool:
    return model_family(model) != "text"


def _image_token(family: str) -> str:
    if family == "qwen-omni":
        return "<|vision_start|><|IMAGE|><|vision_end|>"
    return "<|vision_start|><|image_pad|><|vision_end|>"


def _system_prompt(family: str) -> str:
    return UITARS_SYSTEM if family == "ui-tars" else MAI_UI_SYSTEM


def build_config(
    model: str,
    *,
    max_model_len: int = 2048,
    gpu_memory_utilization: float = 0.55,
    kv_cache_memory_bytes: int | None = None,
) -> pllm.ModelConfig:
    """Build an engine config supporting resumable sequences, CoW trials, and vLLM 0.35 compaction."""
    family = model_family(model)
    multimodal = family != "text"
    mm_limits: dict[str, int] | None = None
    if family == "qwen-omni":
        mm_limits = {"image": 4, "audio": 0, "video": 0}
    elif multimodal:
        mm_limits = {"image": 6}
    return pllm.ModelConfig(
        model,
        dtype="bfloat16",
        # Multimodal wrappers require eager execution; text models keep CUDA graphs on.
        cuda_graphs=not multimodal,
        # Compaction requires exclusive writable KV blocks (no prefix cache sharing).
        enable_prefix_caching=False,
        max_num_seqs=4,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        kv_cache_memory_bytes=kv_cache_memory_bytes,
        limit_mm_per_prompt=mm_limits,
        # Speculative trials require publish_lag=0 for exact copy-on-write route-state isolation.
        execution=pllm.ExecutionOptions(publish_lag=0),
    )


def _format_decision(decisions: tuple[DecisionOutput, ...]) -> dict[str, Any] | None:
    if not decisions:
        return None
    decision = decisions[-1]
    if not decision.scores:
        return None
    latest_scores = decision.scores[-1]
    latest_pos = decision.positions[-1]
    labeled = {label: round(float(score), 4) for label, score in zip(PROBE_LABELS, latest_scores)}
    top_label = max(labeled, key=lambda key: labeled[key])
    return {"position": latest_pos, "top": top_label, "scores": labeled}


@dataclass(frozen=True)
class _CommittedSpan:
    label: str
    start: int
    end: int


class LiveAimSession:
    """Owns one browser player's ResumableSequence, CoW speculative aiming, and auto-compaction."""

    def __init__(
        self,
        llm: AsyncVllmLlm,
        *,
        model: str,
        emit: EventSink,
        quantum: int = 4,
    ) -> None:
        self._llm = llm
        self._model = model
        self._family = model_family(model)
        self._multimodal = self._family != "text"
        self._emit = emit
        self._quantum = max(1, quantum)
        self._route = f"aim-{uuid4().hex[:8]}"
        self._t0 = perf_counter()
        self._gpu_lock = asyncio.Lock()
        self._compressor = DeltaFrameCompressor()
        self._seq: ResumableSequence | None = None
        self._trial: SpeculativeTrial | None = None
        self._trial_task: asyncio.Task[None] | None = None
        self._trial_active = False
        self._parked_on_engine = False
        self._compacted_since_rebase = False
        self._post_compact_shots = 0
        self._last_finish_reason = "stop"
        self._spans: list[_CommittedSpan] = []
        self._system_end = 0
        self._last_stream_pos = 0
        self._epoch = 0
        self._gate = "OPEN"
        self._stale_blocked = 0
        self._shots_taken = 0
        self._compactions = 0
        self._target_color = "red"
        self._directive = "Click the red target circle."
        self._speculative_mode = True
        self._auto_compact = True
        self._sampling = SamplingParams(temperature=0.0, max_tokens=64)

    def _now_ms(self) -> float:
        return round((perf_counter() - self._t0) * 1000.0, 2)

    async def _record_span(self, lane: str, kind: str, start_ms: float, end_ms: float, **meta: Any) -> None:
        entry = {"lane": lane, "kind": kind, "t": start_ms, "end": max(end_ms, start_ms + 0.1), "meta": meta}
        await self._emit({"type": "span", "span": entry})

    def _build_turn_payload(self, image: Image.Image, *, close_prev: bool, include_system: bool = False) -> Any:
        sys_block = f"<|im_start|>system\n{_system_prompt(self._family)}<|im_end|>\n" if include_system else ""
        prefix = "<|im_end|>\n" if close_prev else ("\n" if not include_system else "")
        instruction = (
            f"Target color: {self._target_color}. {self._directive} "
            f"Click the {self._target_color} circle, or click the {self._target_color.upper()} edge arrow button to pan if no {self._target_color} circle is visible."
        )
        if self._multimodal:
            img_tok = _image_token(self._family)
            user_text = f"## User Instruction\n{instruction}" if self._family == "ui-tars" else instruction
            return {
                "prompt": (
                    f"{sys_block}{prefix}<|im_start|>user\n{img_tok}{user_text}<|im_end|>\n<|im_start|>assistant\n"
                ),
                "multi_modal_data": {"image": image},
            }
        return (
            f"{sys_block}{prefix}<|im_start|>user\n"
            f"[viewport {VIEWPORT_W}x{VIEWPORT_H}] {instruction}<|im_end|>\n<|im_start|>assistant\n"
        )

    async def _free_blocks(self) -> int | None:
        return await self._llm.free_kv_blocks() if compat.VLLM_035 else None

    async def _emit_state(self, *, decision: dict[str, Any] | None = None) -> None:
        assert self._seq is not None
        cap = self._seq.capacity
        free_blocks = await self._free_blocks()
        can_compact = compat.VLLM_035 and self._parked_on_engine and len(self._spans) >= 3 and not self._trial_active
        await self._emit(
            {
                "type": "state",
                "route": self._route,
                "model": self._model,
                "family": self._family,
                "multimodal": self._multimodal,
                "vllm_035": compat.VLLM_035,
                "epoch": self._epoch,
                "gate": self._gate,
                "target_color": self._target_color,
                "directive": self._directive,
                "speculative_mode": self._speculative_mode,
                "auto_compact": self._auto_compact,
                "kv_pos": cap.committed_tokens,
                "stream_pos": self._last_stream_pos,
                "remaining_tokens": cap.remaining_tokens,
                "max_model_len": cap.max_model_len,
                "context_generation": cap.context_generation,
                "free_kv_blocks": free_blocks,
                "spans": [{"label": s.label, "start": s.start, "end": s.end} for s in self._spans],
                "trial_active": self._trial_active,
                "compacted_since_rebase": self._compacted_since_rebase,
                "can_compact": can_compact,
                "stale_blocked": self._stale_blocked,
                "shots_taken": self._shots_taken,
                "compactions": self._compactions,
                "decision": decision,
            }
        )

    async def start(self) -> None:
        """Open the persistent route-keyed ResumableSequence."""
        self._seq = await self._llm.sequence(
            route=self._route,
            sampling_params=self._sampling,
            release_route_on_exit=True,
        ).__aenter__()
        await self._emit_state()

    async def close(self) -> None:
        if self._trial is not None:
            with suppress(Exception):
                await self.barge_in(reason="disconnect")
        if self._seq is not None:
            seq = self._seq
            self._seq = None
            await seq.__aexit__(None, None, None)

    async def set_options(self, *, speculative_mode: bool | None = None, auto_compact: bool | None = None) -> None:
        if speculative_mode is not None:
            self._speculative_mode = speculative_mode
        if auto_compact is not None:
            self._auto_compact = auto_compact
        await self._emit_state()

    async def set_directive(
        self, *, color: str | None = None, text: str | None = None, reason: str = "directive"
    ) -> None:
        """Switch target color or natural-language instruction, immediately barging in any stale shot."""
        new_color = self._target_color
        if color and color.lower() in VALID_COLORS:
            new_color = color.lower()
        if text:
            new_color = extract_target_color(text, new_color)
            self._directive = text.strip()
        else:
            self._directive = f"Click the {new_color} target circle."
        self._target_color = new_color
        await self.barge_in(reason=reason)

    async def barge_in(self, *, reason: str = "user_interrupt", client_epoch: int | None = None) -> dict[str, float]:
        """Immediately flip the local action epoch gate (<1 ms) and cancel any in-flight GPU trial."""
        gate_start = perf_counter()
        t_start = self._now_ms()
        self._epoch = max(self._epoch + 1, client_epoch or 0)
        was_aiming = self._trial_active or self._trial is not None
        if was_aiming:
            self._stale_blocked += 1
        self._gate = "BLOCKED" if was_aiming else "OPEN"
        local_stop_ms = round((perf_counter() - gate_start) * 1000.0, 4)
        await self._record_span(
            "Gate", "barge_in", t_start, self._now_ms(), epoch=self._epoch, reason=reason, blocked=was_aiming
        )
        await self._emit(
            {
                "type": "barge_in",
                "epoch": self._epoch,
                "reason": reason,
                "blocked_stale_shot": was_aiming,
                "local_stop_ms": local_stop_ms,
                "stale_blocked": self._stale_blocked,
            }
        )

        trial = self._trial
        task = self._trial_task
        self._trial = None
        self._trial_task = None
        self._trial_active = False
        cancel_ms = 0.0
        if trial is not None:
            c0 = perf_counter()
            t_cancel = self._now_ms()
            await trial.cancel()
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            await trial.__aexit__(None, None, None)
            cancel_ms = round((perf_counter() - c0) * 1000.0, 2)
            await self._record_span("Trial", "trial_cancel", t_cancel, self._now_ms(), cancel_ms=cancel_ms)
            await self._emit(
                {
                    "type": "trial_cancelled",
                    "epoch": self._epoch,
                    "local_stop_ms": local_stop_ms,
                    "cancel_settle_ms": cancel_ms,
                }
            )
        self._gate = "OPEN"
        await self._emit_state()
        return {"local_stop_ms": local_stop_ms, "cancel_settle_ms": cancel_ms}

    async def process_frame(self, *, image_b64: str, client_epoch: int, force: bool = False) -> None:
        """Prepare a live viewport frame on CPU, then run an interruptible CoW trial or parked step."""
        assert self._seq is not None
        if client_epoch < self._epoch:
            return
        if self._trial_active or self._gpu_lock.locked():
            return

        # 1. CPU decode + delta analysis + prepare_media() outside the GPU lock.
        t_prep = self._now_ms()
        frame = decode_image_b64(image_b64, width=VIEWPORT_W, height=VIEWPORT_H)
        compression: FrameCompression = self._compressor.analyze(frame, force_keyframe=force or not self._spans)
        await self._emit(
            {
                "type": "vision",
                "mode": compression.mode,
                "change_ratio": round(compression.change_ratio, 4),
                "pixel_ratio": round(compression.pixel_ratio, 4),
                "bbox": list(compression.bbox) if compression.bbox else None,
            }
        )
        if compression.mode == "skip" and not force and self._spans:
            await self._record_span("CPU Prep", "delta_skip", t_prep, self._now_ms())
            await self._emit({"type": "frame_skipped", "epoch": client_epoch})
            return

        first_turn = not self._spans
        use_rebase = self._compacted_since_rebase and self._post_compact_shots >= 1 and self._speculative_mode
        close_prev = not first_turn and not use_rebase and self._last_finish_reason != "stop"
        payload = self._build_turn_payload(frame, close_prev=close_prev, include_system=first_turn or use_rebase)
        prepared: PreparedMedia = await self._llm.prepare_media(payload)
        sys_only = (
            await self._llm.prepare_media(f"<|im_start|>system\n{_system_prompt(self._family)}<|im_end|>\n")
            if (first_turn or use_rebase)
            else None
        )
        await self._record_span(
            "CPU Prep",
            "prepare_media",
            t_prep,
            self._now_ms(),
            tokens=prepared.token_count,
            media_positions=prepared.media_positions,
        )

        # Drop stale CPU-prepared frame if user barged in during prepare_media().
        if client_epoch < self._epoch:
            return

        # 2. Acquire GPU actor lock for compaction / rebase / trial / parked advance.
        async with self._gpu_lock:
            if client_epoch < self._epoch:
                return

            # Auto-rebase after post-compact shot so CoW speculative trials re-engage smoothly.
            if use_rebase:
                await self._rebase_with_prepared_locked(prepared, sys_only.token_count if sys_only else 0, client_epoch)
                return

            # Auto-compact expired intermediate frames on vLLM 0.35 before KV fills up.
            need_compact = (
                self._auto_compact
                and compat.VLLM_035
                and self._parked_on_engine
                and len(self._spans) >= 3
                and (
                    self._seq.capacity.remaining_tokens < prepared.token_count + 80
                    or self._seq.capacity.committed_tokens >= int(self._seq.capacity.max_model_len * 0.55)
                )
            )
            if need_compact:
                await self._compact_locked(keep_recent=1)

            # Decide whether this shot runs inside a CoW SpeculativeTrial or directly on the parked sequence.
            # Keeping trials to <= 2 prior frames keeps CoW replay under ~200 ms while enabling live barge-in.
            run_as_trial = (
                self._speculative_mode
                and not first_turn
                and not self._compacted_since_rebase
                and self._parked_on_engine
                and len(self._spans) <= 3
                and self._seq.capacity.remaining_tokens >= prepared.token_count + 64
            )
            if run_as_trial:
                await self._run_trial_shot(prepared, client_epoch)
            else:
                await self._run_parked_shot(prepared, sys_only.token_count if sys_only else None, client_epoch)

    async def _run_parked_shot(self, prepared: PreparedMedia, sys_tokens: int | None, epoch: int) -> None:
        assert self._seq is not None
        if self._seq.capacity.remaining_tokens < prepared.token_count + 24:
            if compat.VLLM_035 and self._parked_on_engine and len(self._spans) >= 3:
                await self._compact_locked(keep_recent=1)
            else:
                await self._rebase_with_prepared_locked(prepared, sys_tokens or self._system_end, epoch)
                return

        t0 = perf_counter()
        t_gpu = self._now_ms()
        prev_kv = self._seq.capacity.committed_tokens
        await self._seq.append_prepared(prepared)
        raw, decision = await self._stream_quanta(self._seq, epoch, lane="Main GPU")
        if epoch < self._epoch:
            return
        dt_ms = round((perf_counter() - t0) * 1000.0, 1)
        new_kv = self._seq.capacity.committed_tokens
        self._parked_on_engine = True
        if sys_tokens is not None and prev_kv == 0:
            self._system_end = min(sys_tokens, new_kv)
            self._spans = [_CommittedSpan("system", 0, self._system_end)]
            if new_kv > self._system_end:
                self._spans.append(_CommittedSpan(f"shot-{self._shots_taken + 1}", self._system_end, new_kv))
        elif new_kv > prev_kv:
            self._spans.append(_CommittedSpan(f"shot-{self._shots_taken + 1}", prev_kv, new_kv))

        if self._compacted_since_rebase:
            self._post_compact_shots += 1
        await self._record_span("Main GPU", "advance", t_gpu, self._now_ms(), ms=dt_ms, kv_pos=new_kv)
        await self._emit_action(raw, epoch=epoch, shot_ms=dt_ms, via_trial=False, decision=decision)

    async def _run_trial_shot(self, prepared: PreparedMedia, epoch: int) -> None:
        assert self._seq is not None
        self._trial_active = True
        t0 = perf_counter()
        t_fork = self._now_ms()
        trial = self._seq.begin_trial(max_tokens=prepared.token_count + 72)
        await trial.__aenter__()
        self._trial = trial
        await trial.append_prepared(prepared)
        await self._record_span("Trial", "trial_fork", t_fork, self._now_ms(), epoch=epoch)
        await self._emit({"type": "trial_start", "epoch": epoch})

        # Stream trial quanta in a cancellable task so barge_in() can interrupt mid-flight.
        result_box: dict[str, Any] = {}

        async def _worker() -> None:
            raw, decision = await self._stream_quanta(trial, epoch, lane="Trial")
            result_box["raw"] = raw
            result_box["decision"] = decision

        self._trial_task = asyncio.create_task(_worker())
        try:
            await self._trial_task
        except asyncio.CancelledError:
            return
        finally:
            self._trial_task = None

        if epoch < self._epoch or self._trial is not trial:
            return

        # Uninterrupted: atomically promote CoW trial into parent sequence & route state!
        prev_kv = self._seq.capacity.committed_tokens
        t_prom = self._now_ms()
        promoted = await trial.promote()
        await trial.__aexit__(None, None, None)
        self._trial = None
        self._trial_active = False
        # Promotion stops the parent stream until the next parked shot materializes the suffix.
        self._parked_on_engine = False
        new_kv = self._seq.capacity.committed_tokens
        if new_kv > prev_kv:
            self._spans.append(_CommittedSpan(f"trial-{self._shots_taken + 1}", prev_kv, new_kv))
        self._last_stream_pos = promoted.committed_prefix
        dt_ms = round((perf_counter() - t0) * 1000.0, 1)
        await self._record_span("Trial", "trial_promote", t_prom, self._now_ms(), ms=dt_ms, kv_pos=new_kv)
        await self._emit_action(
            str(result_box.get("raw", "")),
            epoch=epoch,
            shot_ms=dt_ms,
            via_trial=True,
            decision=result_box.get("decision"),
        )

    async def _stream_quanta(
        self,
        runner: ResumableSequence | SpeculativeTrial,
        epoch: int,
        *,
        lane: str,
    ) -> tuple[str, dict[str, Any] | None]:
        chunks: list[str] = []
        latest_decision: dict[str, Any] | None = None
        remaining = 64
        while remaining > 0 and epoch == self._epoch:
            step = min(self._quantum, remaining)
            unit = await runner.advance(max_new_tokens=step)
            if epoch != self._epoch:
                break
            self._last_finish_reason = unit.finish_reason
            if isinstance(runner, ResumableSequence):
                self._last_stream_pos = unit.committed_prefix
            decision = _format_decision(unit.decisions)
            if decision is not None:
                latest_decision = decision
            if unit.text:
                chunks.append(unit.text)
                await self._emit(
                    {
                        "type": "stream_delta",
                        "lane": lane,
                        "epoch": epoch,
                        "text": "".join(chunks),
                        "decision": decision,
                    }
                )
            remaining -= max(1, len(unit.token_ids))
            if unit.finish_reason != "length" or not unit.token_ids:
                break
        return "".join(chunks), latest_decision

    async def _emit_action(
        self,
        raw: str,
        *,
        epoch: int,
        shot_ms: float,
        via_trial: bool,
        decision: dict[str, Any] | None,
    ) -> None:
        if epoch < self._epoch:
            return
        action: ParsedAction = parse_grounding_action(raw, width=VIEWPORT_W, height=VIEWPORT_H)
        self._shots_taken += 1
        await self._emit(
            {
                "type": "action",
                "epoch": epoch,
                "kind": action.kind,
                "x": action.x,
                "y": action.y,
                "dx": action.dx,
                "dy": action.dy,
                "thought": action.thought,
                "raw": raw.strip(),
                "shot_ms": shot_ms,
                "via_trial": via_trial,
                "target_color": self._target_color,
                "decision": decision,
            }
        )
        await self._emit_state(decision=decision)

    async def compact(self, *, keep_recent: int = 1) -> None:
        """Manually compact expired intermediate frames on vLLM 0.35."""
        if not compat.VLLM_035:
            await self._emit({"type": "error", "message": "Physical KV compaction requires vLLM 0.35."})
            return
        if self._trial_active:
            await self.barge_in(reason="compact")
        async with self._gpu_lock:
            await self._compact_locked(keep_recent=keep_recent)

    async def _compact_locked(self, *, keep_recent: int) -> None:
        assert self._seq is not None
        if not self._parked_on_engine or len(self._spans) < 2 + keep_recent:
            await self._emit({"type": "error", "message": "Let 2+ frames park in KV before compacting."})
            return
        kept_entries = [self._spans[0], *self._spans[-keep_recent:]]
        merged: list[tuple[int, int]] = []
        for entry in kept_entries:
            if entry.end <= entry.start:
                continue
            if merged and entry.start == merged[-1][1]:
                merged[-1] = (merged[-1][0], entry.end)
            else:
                merged.append((entry.start, entry.end))

        before_free = await self._free_blocks()
        t_compact = self._now_ms()
        receipt = await self._seq.compact(keep_spans=merged)
        after_free = await self._free_blocks()
        self._compactions += 1
        await self._record_span(
            "KV Ops",
            "compact",
            t_compact,
            self._now_ms(),
            kept_tokens=receipt.kept_tokens,
            dropped_tokens=receipt.dropped_tokens,
            freed_blocks=receipt.freed_blocks,
        )
        reindexed: list[_CommittedSpan] = []
        cursor = 0
        for entry in kept_entries:
            length = entry.end - entry.start
            reindexed.append(_CommittedSpan(entry.label, cursor, cursor + length))
            cursor += length
        self._spans = reindexed
        self._compacted_since_rebase = True
        self._post_compact_shots = 0
        await self._emit(
            {
                "type": "compacted",
                "kept_tokens": receipt.kept_tokens,
                "dropped_tokens": receipt.dropped_tokens,
                "copied_tokens": receipt.copied_tokens,
                "freed_blocks": receipt.freed_blocks,
                "free_blocks_before": before_free,
                "free_blocks_after": after_free,
                "compact_ms": round(receipt.compact_ms, 2),
            }
        )
        await self._emit_state()

    async def rebase(self, *, preserve_route_state: bool = True) -> None:
        """Manually rebase KV context while preserving route RequestState."""
        assert self._seq is not None
        if self._trial_active:
            await self.barge_in(reason="rebase")
        anchor_text = f"<|im_start|>system\n{_system_prompt(self._family)}<|im_end|>\n"
        anchor = await self._llm.prepare_media(anchor_text)
        async with self._gpu_lock:
            t_rebase = self._now_ms()
            receipt = await self._seq.rebase(anchor=anchor, preserve_route_state=preserve_route_state)
            unit = await self._seq.advance(max_new_tokens=1)
            self._last_finish_reason = unit.finish_reason
            self._system_end = self._seq.capacity.committed_tokens
            self._spans = [_CommittedSpan("system", 0, self._system_end)]
            self._parked_on_engine = True
            self._compacted_since_rebase = False
            self._post_compact_shots = 0
            self._last_stream_pos = unit.committed_prefix
            self._compressor.reset()
            await self._record_span("KV Ops", "rebase", t_rebase, self._now_ms(), gen=receipt.context_generation)
            await self._emit(
                {
                    "type": "rebased",
                    "context_generation": receipt.context_generation,
                    "dropped_prefix_tokens": receipt.dropped_prefix_tokens,
                    "preserved_route_state": receipt.preserved_route_state,
                }
            )
            await self._emit_state()

    async def _rebase_with_prepared_locked(self, prepared: PreparedMedia, sys_tokens: int, epoch: int) -> None:
        assert self._seq is not None
        t0 = perf_counter()
        t_rebase = self._now_ms()
        receipt = await self._seq.rebase(anchor=prepared, preserve_route_state=True)
        raw, decision = await self._stream_quanta(self._seq, epoch, lane="Main GPU")
        if epoch < self._epoch:
            return
        new_kv = self._seq.capacity.committed_tokens
        self._system_end = min(sys_tokens, new_kv) if sys_tokens > 0 else min(self._system_end, new_kv)
        self._spans = [_CommittedSpan("system", 0, self._system_end)]
        if new_kv > self._system_end:
            self._spans.append(_CommittedSpan(f"shot-{self._shots_taken + 1}", self._system_end, new_kv))
        self._parked_on_engine = True
        self._compacted_since_rebase = False
        self._post_compact_shots = 0
        await self._record_span("KV Ops", "rebase", t_rebase, self._now_ms(), gen=receipt.context_generation)
        await self._emit(
            {
                "type": "rebased",
                "context_generation": receipt.context_generation,
                "dropped_prefix_tokens": receipt.dropped_prefix_tokens,
                "preserved_route_state": receipt.preserved_route_state,
            }
        )
        dt_ms = round((perf_counter() - t0) * 1000.0, 1)
        await self._emit_action(raw, epoch=epoch, shot_ms=dt_ms, via_trial=False, decision=decision)
