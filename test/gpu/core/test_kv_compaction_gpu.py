"""Qwen2.5 Omni Thinker BF16 continuation and persistent route tests on a single GPU."""

import asyncio
from dataclasses import dataclass

import pytest
import torch
from PIL import Image
from vllm import SamplingParams

import pllm
from pllm.backends.vllm import compat

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not compat.VLLM_035, reason="MRv2 compaction needs vLLM 0.35")]
LIMIT = 512


def _config():
    return pllm.ModelConfig(
        "Qwen/Qwen2.5-Omni-3B",
        dtype="bfloat16",
        cuda_graphs=False,
        enable_prefix_caching=False,
        max_num_seqs=1,
        max_model_len=LIMIT,
        max_num_batched_tokens=LIMIT,
        kv_cache_memory_bytes=256 << 20,
        gpu_memory_utilization=0.5,
        limit_mm_per_prompt={"image": 2, "audio": 0, "video": 0},
        execution=pllm.ExecutionOptions(publish_lag=0),
    )


def _frame(color, size=252):
    return {
        "prompt": "<|im_start|>user\n<|vision_start|><|IMAGE|><|vision_end|> What color is this image? Answer in one word.<|im_end|>\n<|im_start|>assistant\n",
        "multi_modal_data": {"image": Image.new("RGB", (size, size), color)},
    }


@dataclass(frozen=True)
class _Logits(pllm.Workload):
    @pllm.export(name="top_logits", max_rows=1, max_cols=8, overflow="block")
    def top_logits(self, logits=pllm.layer_logits((-1,))):
        return logits[:, 0].topk(8).values


@dataclass(frozen=True)
class _Oracle(_Logits):
    start: int
    end: int
    frontier: int

    @pllm.custom_attention()
    def selected(self, q, kv):
        # Both runs build the initial post-RoPE cache with the same native read.
        # The first turn has one prefill and no decode. Later queries omit the image.
        if len(q) == self.frontier:
            return kv.attend(q)[0]
        indices = torch.arange(LIMIT, device=q.device)
        drop = (indices >= self.start) & (indices < self.end)
        kept = indices.masked_fill(drop, -1).expand(len(q), -1)
        return kv.attend(q, topk=kept)[0]


async def _compact(llm, seq, spans):
    before = await llm.free_kv_blocks()
    capacity = seq.capacity
    receipt = await seq.compact(keep_spans=spans)
    assert receipt.freed_blocks == receipt.old_blocks - receipt.new_blocks > 0
    assert await llm.free_kv_blocks() == before + receipt.freed_blocks
    assert seq.capacity.committed_tokens == receipt.kept_tokens == sum(end - start for start, end in spans)
    assert seq.capacity.remaining_tokens == capacity.remaining_tokens + receipt.dropped_tokens
    assert seq.capacity.pending_tail == 1
    return receipt


async def _continuation(workload):
    async with pllm.make_async_llm(_config(), workload=workload) as llm:
        initial = await llm.free_kv_blocks()
        async with llm.sequence(sampling_params=SamplingParams(temperature=0, ignore_eos=True)) as seq:
            frame = await llm.prepare_media(_frame("red"))
            (image,) = frame.part["mm_placeholders"]["image"]
            await seq.append_prepared(frame)
            first = await seq.advance(max_new_tokens=1)
            start, end = image.offset, image.offset + image.length
            oracle = _Oracle(start, end, first.committed_prefix)
            if isinstance(workload, _Oracle):
                assert workload == oracle
            else:
                receipt = await _compact(llm, seq, [(0, start), (end, first.committed_prefix)])
                assert receipt.copied_tokens == first.committed_prefix - end
            immediate = await seq.advance(max_new_tokens=2)
            assert immediate.prompt_tokens == 1
            await seq.append_media(_frame("blue", 112))
            new_image = await seq.advance(max_new_tokens=2)
            assert new_image.stats.media_positions > 0
        assert await llm.free_kv_blocks() == initial
        rows = {
            position: values
            for event in (await llm.trace_snapshot()).events
            if event.tensor_name == "top_logits"
            for position, values in zip(event.positions, event.tensor(), strict=True)
        }
        units = (first, immediate, new_image)
        logits = torch.stack(
            [
                rows[i]
                for unit in units
                for i in range(unit.committed_prefix - len(unit.token_ids), unit.committed_prefix)
            ]
        )
        return oracle, [unit.token_ids for unit in units], logits


def test_omni_compaction_matches_masked_oracle():
    async def run():
        # Sequential engines keep only one BF16 Thinker resident at a time.
        oracle, actual, scores = await _continuation(_Logits())
        _, expected, reference = await _continuation(oracle)
        assert actual == expected
        # BF16 FA2 and the selected FP32 softmax use different reduction orders.
        torch.testing.assert_close(scores, reference, atol=0.25, rtol=0.015)

    asyncio.run(run())


@dataclass(frozen=True)
class _FrameCounter(pllm.Workload):
    session = pllm.RequestState({"steps": (1,)}, dtype=torch.float32, key_fields=("route",))

    @pllm.write(state="session", fields=("steps",))
    def remember(self, h=pllm.final_hidden(tokens="prefill"), steps=pllm.parameter("session", "steps")):
        return (steps + 1 + h[:, :1].float() * 0,)

    @pllm.decision
    def current(self, h=pllm.final_hidden(tokens="prefill"), steps=pllm.parameter("session", "steps")):
        return steps[:, 0].int() + h[:, 0].int() * 0


def test_multiframe_stream_reclaims_pages_and_preserves_route():
    async def run():
        async with pllm.make_async_llm(_config(), workload=_FrameCounter()) as llm:
            initial = await llm.free_kv_blocks()
            params = SamplingParams(temperature=0, ignore_eos=True)
            async with llm.sequence(route="camera", sampling_params=params, release_route_on_exit=True) as seq:
                system = await llm.prepare_media("<|im_start|>system\nDescribe each frame.<|im_end|>\n")
                await seq.append_prepared(system)
                previous = -1
                for step, color in enumerate(("red", "blue", "yellow", "green", "purple", "orange")):
                    start = seq.capacity.committed_tokens + seq.capacity.pending_tail
                    await seq.append_media(_frame(color))
                    unit = await seq.advance(max_new_tokens=2)
                    (decision,) = unit.decisions
                    assert decision.codes == (step,)
                    assert decision.positions == (unit.committed_prefix - 2,)
                    assert decision.positions[0] > previous
                    previous = decision.positions[0]
                    if step:
                        await _compact(llm, seq, [(0, system.token_count), (start, seq.capacity.committed_tokens)])
                assert previous > LIMIT
            assert await llm.free_kv_blocks() == initial
            assert (await llm.diagnostics()).active_states == 0

    asyncio.run(run())


def test_concurrent_peer_decode_survives_compaction_intact():
    """Verify a peer session decoding concurrently with another session's compact() suffers no corruption."""

    async def run():
        cfg = pllm.ModelConfig(
            "Qwen/Qwen2.5-0.5B-Instruct",
            max_model_len=256,
            max_num_seqs=2,
            max_num_batched_tokens=256,
            gpu_memory_utilization=0.35,
            enable_prefix_caching=False,
        )
        params = SamplingParams(temperature=0, ignore_eos=True)
        # First capture the solo greedy reference for the peer prompt.
        async with pllm.make_async_llm(cfg) as llm:
            async with llm.sequence(sampling_params=params) as peer:
                await peer.append_media("List five prime numbers in order:")
                solo = []
                for _ in range(4):
                    solo.append((await peer.advance(max_new_tokens=4)).token_ids)

        # Now run peer concurrently while a second session repeatedly compacts.
        async with pllm.make_async_llm(cfg) as llm:
            initial = await llm.free_kv_blocks()
            async with llm.sequence(sampling_params=params) as compactor, llm.sequence(sampling_params=params) as peer:
                await compactor.append_media("System header.\n" + " ".join(f"item{i}" for i in range(60)))
                await compactor.advance(max_new_tokens=2)
                await peer.append_media("List five prime numbers in order:")

                async def run_peer():
                    out = []
                    for _ in range(4):
                        out.append((await peer.advance(max_new_tokens=4)).token_ids)
                    return out

                async def run_compactor():
                    for _ in range(2):
                        kv_len = compactor.capacity.committed_tokens
                        receipt = await compactor.compact(keep_spans=[(0, 8), (kv_len - 16, kv_len)])
                        assert receipt.freed_blocks >= 0 and receipt.kept_tokens == 24
                        await compactor.append_media(" ".join(f"extra{i}" for i in range(40)))
                        await compactor.advance(max_new_tokens=2)

                peer_tokens, _ = await asyncio.gather(run_peer(), run_compactor())
                assert peer_tokens == solo
            assert await llm.free_kv_blocks() == initial

    asyncio.run(run())
