"""One prepared-input and bounded-unit contract for the CPU driver and Omni Thinker."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import torch
from PIL import Image
from vllm import SamplingParams

import pllm
from pllm.backends.vllm.runtime import AsyncPromptInput
from pllm.backends.vllm.serving import (
    AsyncVllmLlm,
    RebaseReceipt,
    ResumableSequence,
    SequenceCapacity,
    SpeculativeTrial,
)

from .cpu import CpuBackend
from .sandbox import SAMPLE_RATE
from .sensors import Observation
from .telemetry import ExecutionMode
from .units import Backend, BackendSequence, BackendTrial, Prepared, Unit, read_trajectory
from .workload import OpenSkydiveWorkload

OMNI = "Qwen/Qwen2.5-Omni-3B"


def model_config(model: str = OMNI, *, apc: bool = False, max_model_len: int = 2048) -> pllm.ModelConfig:
    return pllm.ModelConfig(
        model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        kv_cache_memory_bytes=256 << 20,
        gpu_memory_utilization=0.49,
        cuda_graphs=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=apc,
        execution=pllm.ExecutionOptions(publish_lag=0),
        limit_mm_per_prompt={"image": 8, "audio": 8, "video": 2},
        mm_processor_kwargs={"use_audio_in_video": False},
    )


def prompt(obs: Observation) -> AsyncPromptInput:
    """Qwen2.5-Omni chat template. Audio is always a separate waveform."""
    text = "<|im_start|>user\n"
    images: list[Image.Image] = []
    if obs.video is not None:
        text += "<|vision_bos|><|VIDEO|><|vision_eos|>\n"
    elif obs.view is None:
        text += "<|vision_bos|><|IMAGE|><|vision_eos|>\n"
        images.append(obs.frame)
    else:
        for tile in obs.view.tiles:
            text += tile.header + "<|vision_bos|><|IMAGE|><|vision_eos|>\n"
            images.append(tile.image)
    if obs.audio.size:
        text += "<|audio_bos|><|AUDIO|><|audio_eos|>\n"
    text += obs.instruction + "<|im_end|>\n<|im_start|>assistant\n"
    if not images and obs.video is None and not obs.audio.size:
        return text
    return {
        "prompt": text,
        "multi_modal_data": {
            **({"video": obs.video} if obs.video is not None else {}),
            **({"image": images} if images else {}),
            **({"audio": (obs.audio, SAMPLE_RATE)} if obs.audio.size else {}),
        },
    }


class _NativeWriter:
    def __init__(self, seq: ResumableSequence | SpeculativeTrial):
        self.seq = seq

    @property
    def capacity(self) -> SequenceCapacity:
        return self.seq.capacity

    async def append_prepared(self, prepared: Prepared) -> None:
        # SamplingParams sets ignore_eos=True, so close the prior assistant turn before a new user turn.
        cap = self.seq.capacity
        if cap.committed_tokens > 0 and cap.pending_tokens == 0:
            await self.seq.append_media("<|im_end|>\n")
        await self.seq.append_prepared(prepared.rendered())

    async def advance(self, *, max_new_tokens: int) -> Unit:
        result = await self.seq.advance(max_new_tokens=max_new_tokens)
        (decision,) = result.decisions
        (scores,) = decision.scores
        return Unit(result.token_ids, result.text, scores, result.stats, result.committed_prefix)

    async def trajectory(self) -> torch.Tensor:
        return read_trajectory(await self.seq.llm.trace_snapshot(), self.seq.route)


class _NativeTrial(_NativeWriter):
    def __init__(self, trial: SpeculativeTrial):
        super().__init__(trial)
        self.trial = trial

    async def cancel(self) -> None:
        await self.trial.cancel()

    async def promote(self) -> None:
        await self.trial.promote()


class _NativeSequence(_NativeWriter):
    def __init__(self, parent: ResumableSequence):
        super().__init__(parent)
        self.parent = parent

    async def rebase(self, *, anchor: Prepared, preserve_route_state: bool = True) -> RebaseReceipt:
        return await self.parent.rebase(
            anchor=anchor.rendered(), preserve_route_state=preserve_route_state, tail="drop"
        )

    @asynccontextmanager
    async def begin_trial(self, *, max_tokens: int) -> AsyncGenerator[BackendTrial, None]:
        async with self.parent.begin_trial(max_tokens=max_tokens) as trial:
            yield _NativeTrial(trial)


class VllmBackend:
    execution_mode: ExecutionMode = "native-media"

    def __init__(self, engine: AsyncVllmLlm):
        self.engine = engine

    @asynccontextmanager
    async def sequence(
        self, route: str, *, release_route_on_exit: bool = True
    ) -> AsyncGenerator[BackendSequence, None]:
        params = SamplingParams(temperature=0, ignore_eos=True)
        async with self.engine.sequence(
            route=route, sampling_params=params, release_route_on_exit=release_route_on_exit
        ) as seq:
            yield _NativeSequence(seq)

    async def prepare_media(self, observation: Observation) -> Prepared:
        media = await self.engine.prepare_media(prompt(observation))
        part = media.part
        visual = 0
        if part["type"] == "multimodal":
            visual = sum(
                span.length
                for name, spans in part["mm_placeholders"].items()
                if name in ("image", "video")
                for span in spans
            )
        return Prepared(observation, media.token_count, visual, media.media_positions, media)

    async def release_route(self, route: str) -> int:
        return await self.engine.release_route(route)


@asynccontextmanager
async def open_backend(
    name: str, workload: OpenSkydiveWorkload = OpenSkydiveWorkload()
) -> AsyncGenerator[Backend, None]:
    if name == "cpu":
        backend = CpuBackend(workload)
        try:
            yield backend
        finally:
            backend.close()
    elif name == "vllm":
        async with pllm.make_async_llm(model_config(), workload=workload) as llm:
            yield VllmBackend(llm)
    else:
        raise ValueError("unknown backend")
