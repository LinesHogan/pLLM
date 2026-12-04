"""FTTT edit training against an independent Adam oracle, plus the judge-driven retry loop.

The retry loop is the vLLM handle's ``generate_feedback`` driven by a scripted
generator, so retry, stop, update barriers and reward-head vote quorums run without a model.
"""

import re
from dataclasses import replace
from hashlib import blake2b
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch

from pllm.host import Completion, CompletionBatch, CompletionInput, FinishReason, HostConfig, RetryAction, make_host
from pllm.testing import RequestIdentity
from pllm.workloads.fttt import FTTTConfig, FTTTFeedback, FTTTFeedbackQueue, FTTTJudge, FTTTJudgeResult


class ArithmeticJudge(FTTTJudge):
    def judge(self, completion: Completion) -> FTTTJudgeResult:
        correct = completion.text == "4"
        return FTTTJudgeResult(
            correct, float(correct), "correct" if correct else "wrong carry", (11, 12), "arithmetic", "exact", ""
        )


@pytest.mark.parametrize("peak_budget", (None, 1 << 20))
def test_fttt_matches_edit_oracle_and_settles_judge_retry(peak_budget) -> None:
    with pytest.raises(ValueError):
        FTTTConfig(edit_scale=float("nan"))
    config = FTTTConfig(rank=2, learning_rate=0.05, feedback_feature_size=3, max_retries=2)
    service = FTTTFeedbackQueue(config, ArithmeticJudge())
    host = HostConfig(
        torch.device("cpu"), hidden_size=4, seed=7, max_input_rows=1, execution_peak_budget_bytes=peak_budget
    )
    workload = FTTTFeedback(service, host)
    identity = RequestIdentity("arithmetic", 0, 0)
    hidden = torch.tensor([[-1.0, -0.25, 0.5, 1.0]])
    wrong = Completion(identity, 0, "round", (1, 2), "3", FinishReason.STOP)
    # A failed step (two failed rows exceed max_input_rows=1) publishes no edit and drops the queue.
    extra = replace(wrong, identity=RequestIdentity("excess", 1, 0))
    with pytest.raises(ValueError):
        workload(CompletionInput(CompletionBatch((wrong, extra)), hidden.expand(2, -1)))
    assert workload.edit.diagnostics().update_count == 0 and service.queued_feedback == 0

    # Spell out the feature projection and use PyTorch Adam, not production helpers.
    feature = torch.zeros(3)
    text = (
        "feedback: wrong carry\nfailed_completion: 3\n"
        "failed_tokens: failed_tok_1 failed_tok_2\nfeedback_tokens: feedback_tok_11 feedback_tok_12"
    )
    for token in re.findall(r"[a-z0-9_]+", text):
        digest = blake2b(token.encode(), digest_size=8).digest()
        feature[int.from_bytes(digest[:4], "little") % 3] += (
            1.0 if int.from_bytes(digest[4:], "little") % 2 == 0 else -1.0
        )
    feature /= feature.norm().clamp_min(1.0)
    inputs = torch.cat((hidden, feature[None], torch.zeros(1, 1)), dim=1)
    target = torch.cat((feature, torch.zeros(1)))[None]
    generator = torch.Generator().manual_seed(7)
    down = (torch.randn(2, 8, generator=generator) / (8**0.5)).requires_grad_()
    up = torch.zeros(4, 2, requires_grad=True)
    optimizer = torch.optim.Adam((down, up), lr=config.learning_rate, betas=config.betas, eps=config.eps)
    for version, action in ((1, RetryAction.RETRY), (2, RetryAction.STOP)):
        optimizer.zero_grad()
        loss = ((inputs @ down.T @ up.T - target) ** 2).mean()
        loss.backward()
        optimizer.step()
        retry_batch = CompletionBatch((replace(wrong, identity=RequestIdentity(f"attempt-{version}", 0, version)),))
        result = workload(CompletionInput(retry_batch, hidden))
        assert result.update_count == 1
        torch.testing.assert_close(result.losses[0], loss.detach())
        torch.testing.assert_close(result.edit_delta, (inputs @ down.T @ up.T).detach())
        assert result.state_version == version
        assert result.retry_controls[0].action is action
        state = service.lifecycle("round", 0)
        assert state.retries == state.adapter_version == version
    accepted = Completion(identity, 0, "round", (4,), "4", FinishReason.STOP)
    assert not service.enqueue(CompletionInput(CompletionBatch((accepted,)), hidden))
    result = workload.step()
    assert result.update_count == 0 and result.losses == () and result.state_version == 2
    assert result.retry_controls[0].action is RetryAction.ACCEPT
    assert service.queued_feedback == 0
    if find_spec("vllm") is not None:
        _automatic_retry_uses_original_control_and_quorum()


def _automatic_retry_uses_original_control_and_quorum() -> None:
    from vllm import SamplingParams

    from pllm.backends.vllm.runtime import VllmLlm
    from pllm.workloads.reward_head import RewardHeadConfig, RewardHeadFeedback, RewardHeadWorkload

    class Generation:
        """Scripted generation: prompt 7 answers correctly; with votes, two of three agree."""

        generate_feedback = VllmLlm.generate_feedback
        resolve_prompt_indices = VllmLlm.resolve_prompt_indices
        _sample_limit = None

        def __init__(self, votes=False):
            self.calls = []
            self.votes = votes

        def _completion_device(self, requested):
            return requested

        def _generate(self, texts, sampling_params, use_tqdm, batch, first_samples, prompt_indices, routes, device):
            assert routes is None
            self.calls.append(prompt_indices)
            return SimpleNamespace(
                completion_input=lambda group_id: self._completions(group_id, prompt_indices, first_samples)
            )

        def _completions(self, group_id, prompt_indices, first_samples):
            entries = tuple(
                Completion(
                    RequestIdentity(f"request-{sample}-{row}", index, sample),
                    0,
                    group_id,
                    (1,),
                    (r"\boxed{1}" if row < 2 else r"\boxed{2}") if self.votes else "4" if index == 7 else "3",
                    FinishReason.STOP,
                )
                for row, (index, sample) in enumerate(zip(prompt_indices, first_samples))
            )
            return CompletionInput(CompletionBatch(entries), torch.ones(len(entries), 4))

    service = FTTTFeedbackQueue(FTTTConfig(rank=2, max_retries=2), ArithmeticJudge())
    processor = FTTTFeedback(service, HostConfig(torch.device("cpu"), hidden_size=4))
    generator = Generation()
    rounds = list(
        generator.generate_feedback(
            ["accepted", "retry"],
            SamplingParams(max_tokens=1),
            feedback=processor,
            group_id="retry",
            max_rounds=5,
            prompt_indices=(7, 9),
        )
    )
    assert generator.calls == [(7, 9), (9,)]
    assert service.lifecycle("retry", 9).retries == 2
    assert rounds[-1][1].retry_controls[0].action is RetryAction.STOP
    assert service.queued_feedback == 0
    update = rounds[0][1].state_update()
    torch.testing.assert_close(update.values[0], rounds[0][1].edit_delta)

    # Retries that wait for an update stop when nothing was published.
    def no_published_update(batch):
        result = processor(batch)
        return replace(result, update_count=0)

    blocked = Generation()
    assert (
        len(
            list(
                blocked.generate_feedback(
                    ["retry"],
                    SamplingParams(max_tokens=1),
                    feedback=no_published_update,
                    group_id="blocked",
                    max_rounds=5,
                    prompt_indices=(9,),
                )
            )
        )
        == 1
    )
    # A callback with nothing to feed back ends the loop after its first round.
    idle = Generation()
    feedback = idle.generate_feedback(
        ["retry"],
        SamplingParams(max_tokens=1),
        feedback=lambda batch: None,
        group_id="idle",
        max_rounds=5,
        prompt_indices=(9,),
    )
    assert list(feedback) == [] and len(idle.calls) == 1

    config = RewardHeadConfig(rank=2, votes_per_prompt=3, samples_per_prompt=3)
    head = make_host(HostConfig(torch.device("cpu"), hidden_size=4), RewardHeadWorkload(config))

    votes = Generation(votes=True)
    # A vote group retries as a whole after its quorum update.
    rounds = list(
        votes.generate_feedback(
            ["vote"] * 3,
            SamplingParams(max_tokens=1),
            feedback=RewardHeadFeedback(head, config),
            group_id="votes",
            max_rounds=2,
            prompt_indices=(11, 11, 11),
        )
    )
    assert votes.calls == [(11, 11, 11), (11, 11, 11)]
    assert len(rounds) == 2 and head.diagnostics().update_count == 2
    head.close()
