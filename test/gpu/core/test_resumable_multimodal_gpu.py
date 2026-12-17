"""Greedy streaming and isolated suffixes on Qwen, and real Omni decoder probes."""

import asyncio
from contextlib import aclosing
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from PIL import Image
from vllm import SamplingParams

import pllm
from pllm.backends.vllm import compat
from pllm.backends.vllm.compat import VLLM_RESUMABLE_CAPABLE

pytestmark = pytest.mark.gpu
resumable = pytest.mark.skipif(not VLLM_RESUMABLE_CAPABLE, reason="streaming input needs vLLM >= 0.32")
TEXT = "Qwen/Qwen2.5-0.5B-Instruct"
OMNI = "Qwen/Qwen2.5-Omni-3B"


@dataclass(frozen=True)
class _RouteVersion(pllm.Workload):
    memory = pllm.RequestState({"bias": (4,)}, key_fields=("route",), optimizer=pllm.AdamW(lr=0.05))

    @pllm.decision
    def version_at_prompt(self, h=pllm.final_hidden(tokens="prefill"), version=pllm.version("memory")):
        return version.int() + h[:, 0].int() * 0

    @pllm.train(state="memory")
    def update(self, h=pllm.final_hidden(tokens="prefill"), bias=pllm.parameter("memory", "bias")):
        return (h[:, :4] - bias).square().mean(1)


def _version(unit):
    (decision,) = unit.decisions
    assert decision.positions == (unit.committed_prefix - len(unit.token_ids),)
    (version,) = decision.codes
    return version


@resumable
@pytest.mark.parametrize("apc", [False, True])
def test_greedy_continuation_discard_and_promote(apc):
    async def run():
        config = pllm.ModelConfig(
            TEXT,
            max_model_len=128,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            gpu_memory_utilization=0.25,
            enable_prefix_caching=apc,
            execution=pllm.ExecutionOptions(publish_lag=0),
        )
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=12)
        prefix = [151644, 872, 198] + [16, 11, 220, 17, 11, 220, 18, 11, 220] * 3
        async with pllm.make_async_llm(config, workload=_RouteVersion()) as llm:
            oracle = await llm.generate({"prompt_token_ids": prefix}, params, route="oracle")
            greedy = tuple(oracle.outputs[0].token_ids)
            async with llm.sequence(route="committed", sampling_params=params) as seq:
                await seq.append_tokens(prefix)
                first = await seq.advance(max_new_tokens=3)
                assert first.token_ids == greedy[:3] and first.pending_tail_token == greedy[2]
                assert first.committed_prefix == len(prefix) + 2
                assert _version(first) == 0
                async with seq.begin_trial() as shadow:
                    await shadow.append_tokens([17, 18])
                    rejected = await shadow.advance(max_new_tokens=3)
                    assert _version(rejected) == 1
                    await shadow.discard()
                second = await seq.advance(max_new_tokens=3)
                assert second.token_ids == greedy[3:6] and _version(second) == 1
                assert second.prompt_tokens == 1 and second.committed_prefix == len(prefix) + 5
                async with seq.begin_trial() as shadow:
                    proposed = await shadow.advance(max_new_tokens=3)
                    assert proposed.token_ids == greedy[6:9] and _version(proposed) == 2
                    accepted = await shadow.promote()
                    assert accepted.sequence_id == first.sequence_id
                    assert accepted.committed_prefix == len(prefix) + 8
                last = await seq.advance(max_new_tokens=3)
                assert last.token_ids == greedy[9:] and _version(last) == 3
                assert last.committed_prefix == len(prefix) + 11
            assert (await llm.diagnostics()).active_states == 2

    asyncio.run(run())


@dataclass(frozen=True)
class _OmniProbe(pllm.Workload):
    @pllm.decision
    def scores(self, h=pllm.final_hidden(tokens="prefill")):
        return h[:, :4].float() - h[:, 4:8].float()


def _omni_config():
    return pllm.ModelConfig(
        OMNI,
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.50,
        cuda_graphs=False,
        limit_mm_per_prompt={"image": 2, "audio": 2, "video": 0},
    )


def _media():
    audio = np.sin(2 * np.pi * 440 * np.arange(8000) / 16000).astype(np.float32)
    image = Image.new("RGB", (112, 112), (180, 25, 80))
    return {
        "prompt": "<|im_start|>user\n<|vision_start|><|IMAGE|><|vision_end|> Listen: <|audio_bos|><|AUDIO|><|audio_eos|> Describe both.<|im_end|>\n<|im_start|>assistant\n",
        "multi_modal_data": {"image": image, "audio": (audio, 16000)},
    }


def test_omni_decoder_matches_pytorch_on_interleaved_media():
    config = _omni_config()
    assert pllm.explain(_OmniProbe(), config).model.architecture == "Qwen2_5OmniThinkerForConditionalGeneration"
    with pllm.make_llm(config, workload=_OmniProbe()) as llm:
        expected_inner = "Qwen3ForCausalLM" if compat.VLLM_035 else "Qwen2ForCausalLM"
        assert type(llm.runner.decoder.model).__name__ == expected_inner
        result = llm.generate_completions(_media(), SamplingParams(temperature=0, max_tokens=1), group_id="media")
        (sample,) = result.completions.entries
        (decision,) = sample.decisions
        # The completion path captures the native sampling row independently of the final-norm tap.
        hidden = result.hidden.cpu().float()
        expected = torch.nn.functional.linear(hidden[:, :8], torch.cat((torch.eye(4), -torch.eye(4)), dim=1))
        torch.testing.assert_close(torch.tensor(decision.scores), expected, rtol=0, atol=0)


@resumable
def test_resumable_omni_interleaved_turns():
    async def run():
        async with pllm.make_async_llm(_omni_config(), workload=_OmniProbe()) as llm:
            async with llm.sequence(sampling_params=SamplingParams(temperature=0, ignore_eos=True)) as seq:
                await seq.append_media(_media())
                first, prepared = await asyncio.gather(seq.advance(max_new_tokens=2), llm.prepare_media(_media()))
                assert prepared.model_id == OMNI
                assert prepared.media_items == (("audio", 1), ("image", 1))
                assert prepared.media_positions == first.stats.media_positions > 0
                await seq.append_media("<|im_end|>\n")
                await seq.append_prepared(prepared)
                second = await seq.advance(max_new_tokens=2)
                assert second.stats.media_positions == prepared.media_positions
                assert second.stats.input_positions == second.prompt_tokens
                assert second.stats.generated_tokens == 2
                for unit in (first, second):
                    (decision,) = unit.decisions
                    assert decision.positions == (unit.committed_prefix - 2,)
                    assert torch.isfinite(torch.tensor(decision.scores)).all()
                assert second.committed_prefix == first.committed_prefix + second.prompt_tokens + 1
                assert second.prompt_tokens > first.prompt_tokens

    asyncio.run(run())


async def _cancel_after_first_token(llm, seq, monkeypatch):
    first_token = asyncio.Event()
    generate = llm.engine.generate

    async def observed(*args):
        async with aclosing(generate(*args)) as stream:
            async for output in stream:
                yield output
                if output.outputs[0].token_ids:
                    first_token.set()
                    await asyncio.sleep(0)

    with monkeypatch.context() as patch:
        patch.setattr(llm.engine, "generate", observed)
        async with seq.begin_trial(max_tokens=64) as trial:
            advance = asyncio.create_task(trial.advance(max_new_tokens=64))
            await asyncio.wait_for(first_token.wait(), timeout=60)
            assert not advance.done()
            await trial.cancel()
            with pytest.raises(asyncio.CancelledError):
                await advance
            assert seq.trial is None and not seq.failed
            assert (await llm.diagnostics()).active_states == 1


@resumable
def test_live_rebase_retains_route_across_kv_reset_and_cancel(monkeypatch):
    async def run():
        config = pllm.ModelConfig(
            TEXT,
            max_model_len=128,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            gpu_memory_utilization=0.25,
            execution=pllm.ExecutionOptions(publish_lag=0),
        )
        params = SamplingParams(temperature=0, ignore_eos=True)
        async with pllm.make_async_llm(config, workload=_RouteVersion()) as llm:
            async with llm.sequence(route="session", sampling_params=params) as seq:
                await seq.append_tokens([151644, 872, 198, 16, 11, 220, 17])
                first, anchor = await asyncio.gather(seq.advance(max_new_tokens=3), llm.prepare_media("Continue"))
                assert _version(first) == 0
                receipt = await seq.rebase(anchor=anchor, preserve_route_state=True)
                assert receipt.dropped_prefix_tokens == first.committed_prefix
                assert seq.capacity.committed_tokens == 0 and seq.capacity.pending_tail == 0
                second = await seq.advance(max_new_tokens=2)
                assert second.stats.context_generation == 1
                assert second.committed_prefix == anchor.token_count + 1
                assert _version(second) == 1
                await _cancel_after_first_token(llm, seq, monkeypatch)
                assert _version(await seq.advance(max_new_tokens=2)) == 2
                await seq.rebase(anchor=[18, 11], preserve_route_state=False)
                assert _version(await seq.advance(max_new_tokens=2)) == 0
            assert await llm.release_route("session") == 1
            assert await llm.release_route("session") == 0
            assert (await llm.diagnostics()).active_states == 0

    asyncio.run(run())
