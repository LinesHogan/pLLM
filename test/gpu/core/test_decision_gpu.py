"""Compare captured decisions to independent CPU math on Qwen's original hidden rows."""

import asyncio
from dataclasses import dataclass

import pytest
import torch
from vllm import SamplingParams

import pllm

pytestmark = pytest.mark.gpu


@dataclass(frozen=True)
class _Scores(pllm.Workload):
    @pllm.decision
    def scores(self, h=pllm.final_hidden()):
        return h[:, :4].float() - h[:, 4:8].float()

    @pllm.export(name="oracle", max_rows=2, max_cols=8, overflow="block")
    def hidden_rows(self, h=pllm.final_hidden()):
        return h[:, :8].float()


def _config():
    return pllm.ModelConfig(
        "Qwen/Qwen2.5-0.5B-Instruct",
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        gpu_memory_utilization=0.25,
        cuda_graphs=True,
        enable_prefix_caching=True,
    )


def test_decision_graph_replays_match_cpu_for_each_position():
    with pllm.make_llm(_config(), workload=_Scores()) as handle:
        result = handle.generate_completions(
            ["Name a river in Asia", "Count from one to ten in English"],
            SamplingParams(max_tokens=6, temperature=0, ignore_eos=True),
            group_id="oracle",
        )
        assert not handle.diagnostics().eager_reason
        assert any(
            fact.task == "scores" and fact.resident_bytes for fact in handle.attachment.plan.timeline.task_resources
        )
        oracle = {
            (identity, offset): hidden[:4] - hidden[4:]
            for event in handle.trace_snapshot().events
            if event.tensor_name == "oracle"
            for identity, offset, hidden in zip(event.identities, event.positions, event.tensor(), strict=True)
        }
        for completion in result.completions.entries:
            (decision,) = completion.decisions
            assert decision.name == "scores" and len(decision.positions) == 5
            expected = torch.stack([oracle[completion.identity, p] for p in decision.positions])
            torch.testing.assert_close(torch.tensor(decision.scores), expected, rtol=0, atol=0)


def test_async_decisions_match_final_hidden():
    async def run():
        async with pllm.make_async_llm(_config(), workload=_Scores()) as handle:
            result = await handle.generate_completions(
                ["One", "List the colors"],
                SamplingParams(max_tokens=4, temperature=0, ignore_eos=True),
                group_id="async",
            )
            for completion, hidden in zip(result.completions.entries, result.hidden.cpu(), strict=True):
                (decision,) = completion.decisions
                assert len(decision.positions) == 3
                torch.testing.assert_close(torch.tensor(decision.scores[-1]), hidden[:4] - hidden[4:8], rtol=0, atol=0)

    asyncio.run(run())
