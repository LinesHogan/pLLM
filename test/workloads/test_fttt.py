"""FTTT edit training against an independent Adam oracle, plus the judge-driven retry loop.

The retry loop is the vLLM handle's ``generate_feedback`` driven by a scripted
generator, so retry, stop, update barriers and reward-head vote quorums run without a model.
"""

from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch

from pllm.host import Completion, CompletionBatch, CompletionInput, FinishReason, HostConfig, RetryAction, make_host
from pllm.testing import RequestIdentity
from pllm.workloads.fttt import (
    FTTTConfig,
    FTTTDefaultJudge,
    FTTTFeedback,
    FTTTFeedbackQueue,
    FTTTJudge,
    FTTTJudgeResult,
)
from pllm.workloads.fttt.math import feedback_features, feedback_rows
from pllm.workloads.fttt.types import FTTTFeedbackRecord


def test_feedback_features_signed_buckets_and_normalization():
    features = feedback_features("wrong carry b", feature_size=3)
    assert features == pytest.approx([0, -1 / 5**0.5, 2 / 5**0.5])
    assert feedback_features("WRONG, carry b!", feature_size=3) == features
    assert feedback_features("wrong a", feature_size=3) == [0, 0, 0]
    assert feedback_features("", feature_size=3) == [0, 0, 1]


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
    try:
        identity = RequestIdentity("arithmetic", 0, 0)
        hidden = torch.tensor([[-1.0, -0.25, 0.5, 1.0]])
        wrong = Completion(identity, 0, "round", (1, 2), "3", FinishReason.STOP)
        # A failed step (two failed rows exceed max_input_rows=1) publishes no edit and drops the queue.
        extra = replace(wrong, identity=RequestIdentity("excess", 1, 0))
        with pytest.raises(ValueError):
            workload(CompletionInput(CompletionBatch((wrong, extra)), hidden.expand(2, -1)))
        assert workload.edit.diagnostics().update_count == 0 and service.queued_feedback == 0

        record = FTTTFeedbackRecord(wrong, "wrong carry", (11, 12), 0.0)
        target = torch.tensor(feedback_rows((record,), feature_size=config.feedback_feature_size))
        torch.testing.assert_close(target, torch.tensor([[2 / 3, -1 / 3, 2 / 3, 0.0]]))
        inputs = torch.cat((hidden, target), dim=1)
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
    finally:
        workload.edit.close()


@pytest.mark.skipif(find_spec("vllm") is None, reason="requires vllm")
def test_automatic_retry_uses_original_control_and_quorum() -> None:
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
            self.calls.append((prompt_indices, first_samples, sampling_params.n, batch))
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
    try:
        generator = Generation()
        rounds = list(
            generator.generate_feedback(
                ["accepted", "retry"],
                SamplingParams(max_tokens=1),
                feedback=processor,
                edit=lambda result: result.state_update(),
                group_id="retry",
                max_rounds=5,
                prompt_indices=(7, 9),
            )
        )
        first, retry = generator.calls
        assert first == ((7, 9), (0, 0), 1, None)
        assert retry[:3] == ((9,), (1,), 1)
        torch.testing.assert_close(retry[3].values[0], rounds[0][1].edit_delta)
        assert service.lifecycle("retry", 9).retries == 2
        assert rounds[-1][1].retry_controls[0].action is RetryAction.STOP
        assert service.queued_feedback == 0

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
    finally:
        processor.edit.close()

    config = RewardHeadConfig(rank=2, votes_per_prompt=3, samples_per_prompt=3)
    head = make_host(HostConfig(torch.device("cpu"), hidden_size=4), RewardHeadWorkload(config))

    try:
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
        assert votes.calls == [((11, 11, 11), (i, i, i), 1, None) for i in (0, 1)]
        assert len(rounds) == 2 and head.diagnostics().update_count == 2
    finally:
        head.close()


def feedback_batch(*texts, group="group"):
    completions = tuple(
        Completion(RequestIdentity(str(i), i, 0), 0, group, (), text, FinishReason.STOP) for i, text in enumerate(texts)
    )
    return CompletionInput(
        CompletionBatch(completions), torch.arange(len(texts) * 4, dtype=torch.float32).reshape(-1, 4)
    )


@pytest.mark.parametrize(
    "text", ["not correct", "unsolved", "isn't correct", "no success", "not passed", "correctly", "unsuccessful"]
)
def test_default_judge_rejects_negation_and_partial_words(text):
    judge = FTTTDefaultJudge()
    assert not judge.judge(feedback_batch(text).completions.entries[0]).is_correct
    assert judge.judge(feedback_batch("Correct!").completions.entries[0]).is_correct


def test_corrective_feedback_trains_only_snapshotted_rows():
    class CorrectiveJudge(ArithmeticJudge):
        def judge(self, completion):
            return replace(super().judge(completion), feedback_text="The correct answer is 4")

    config = FTTTConfig(rank=2)
    queue = FTTTFeedbackQueue(config, CorrectiveJudge())
    batch = feedback_batch("4", "3", "4", "2")
    expected = batch.hidden[[1, 3]]
    assert queue.enqueue(batch)
    batch.hidden.fill_(-1)
    queued = queue._queue[0]
    assert [entry.row for entry in queued.trained] == [1, 3]
    assert all(entry.control.action is RetryAction.RETRY for entry in queued.trained)
    torch.testing.assert_close(queued.hidden, expected)
    assert queued.hidden.untyped_storage().nbytes() == expected.numel() * expected.element_size()
    service = FTTTFeedback(queue, HostConfig(torch.device("cpu"), hidden_size=4, max_input_rows=2))
    try:
        result = service.step()
        assert result.edit_delta.shape == (2, 4) and result.update_count == 1
    finally:
        service.edit.close()


@pytest.mark.parametrize("limit", [0, 2])
def test_feedback_queue_evicts_oldest_batch_and_accounts_for_records(limit):
    queue = FTTTFeedbackQueue(FTTTConfig(max_queue_size=limit), ArithmeticJudge())
    for i in range(10):
        queue.enqueue(feedback_batch("3", group=str(i)))
        assert len(queue._queue) <= max(1, limit)
    assert queue.queued_feedback == limit
    assert queue.dropped_feedback == 10 - limit
    for i in range(10 - max(1, limit), 10):
        batch = queue.begin()
        assert batch.entries[0].key == (str(i), 0)
        assert batch.hidden.shape == (int(limit > 0), 4)
    assert queue.begin() is None


def test_lifecycle_eviction_prefers_stopped_then_oldest_active():
    with pytest.raises(ValueError, match="max_lifecycles"):
        FTTTConfig(max_lifecycles=0)
    queue = FTTTFeedbackQueue(FTTTConfig(max_lifecycles=2), ArithmeticJudge())
    for group, text in (("old", "3"), ("stopped", "4"), ("new", "3"), ("newest", "3")):
        queue.enqueue(feedback_batch(text, group=group))
        assert len(queue._projected_lifecycles) <= 2
        queue.commit(queue.begin(), 1)
        assert queue._lifecycles == queue._projected_lifecycles
        if group == "new":
            assert list(queue._lifecycles) == [("old", 0), ("new", 0)]
    assert list(queue._lifecycles) == [("new", 0), ("newest", 0)]


def test_projected_lifecycles_follow_eviction_and_published_version():
    queue = FTTTFeedbackQueue(FTTTConfig(max_queue_size=2, max_lifecycles=2), ArithmeticJudge())
    assert not queue.enqueue(feedback_batch("4", group="old"))
    assert queue.enqueue(feedback_batch("3", group="active"))
    # Dropping the pending acceptance makes "old" eligible for its first edit again.
    assert queue.enqueue(feedback_batch("3", group="old"))
    first = queue.begin()
    queue.commit(first, 7)
    assert queue._projected_lifecycles[("active", 0)].adapter_version == 7
    assert queue.enqueue(feedback_batch("3", group="active"))
    second = queue.begin()
    queue.commit(second, 8)
    last = queue.begin()
    assert last.entries[0].next_lifecycle.adapter_version == 7
    queue.commit(last, 9)
    assert queue.lifecycle("active", 0).retries == 2
