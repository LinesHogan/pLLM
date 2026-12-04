"""FTTT's values: configuration, judge results, queued feedback, retry lifecycles and the per-step result."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from pllm.host import Completion, RetryAction, RetryControl, RewardOutcome, UpdateBarrier
from pllm.io import StateImport


@dataclass(frozen=True, slots=True)
class FTTTConfig:
    rank: int = 16
    learning_rate: float = 1e-3
    max_queue_size: int = 128
    feedback_feature_size: int = 32
    positive_reward_threshold: float = 1.0
    max_retries: int = 0
    edit_scale: float = 1.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    max_lifecycles: int = 4096

    @property
    def feedback_width(self) -> int:
        """The width of each failed row's feedback: its hashed features and its reward."""
        return self.feedback_feature_size + 1

    def __post_init__(self) -> None:
        if (
            self.rank < 1
            or self.feedback_feature_size < 1
            or self.max_lifecycles < 1
            or self.max_queue_size < 0
            or self.max_retries < 0
            or not isfinite(self.edit_scale)
            or self.edit_scale < 0.0
            or not isfinite(self.positive_reward_threshold)
        ):
            raise ValueError(
                "FTTTConfig needs positive rank/feedback_feature_size/max_lifecycles, nonnegative max_queue_size/max_retries/edit_scale, and finite thresholds"
            )


@dataclass(frozen=True, slots=True)
class FTTTJudgeResult:
    is_correct: bool
    reward: float
    feedback_text: str
    feedback_token_ids: tuple[int, ...]
    label: str
    judge: str
    skip_reason: str


@dataclass(frozen=True, slots=True)
class FTTTFeedbackRecord:
    completion: Completion
    feedback_text: str
    feedback_token_ids: tuple[int, ...]
    reward: float


@dataclass(frozen=True, slots=True)
class FTTTRequestLifecycle:
    retries: int = 0
    stopped: bool = False
    adapter_version: int = 0


@dataclass(frozen=True, slots=True)
class FTTTEntry:
    row: int
    outcome: RewardOutcome
    control: RetryControl
    barrier: UpdateBarrier
    next_lifecycle: FTTTRequestLifecycle
    record: FTTTFeedbackRecord | None = None

    @property
    def key(self) -> tuple[str, int]:
        completion = self.outcome.completion
        return completion.group_id, completion.identity.prompt_index


@dataclass(frozen=True, slots=True)
class FTTTQueuedFeedback:
    """One judged completion batch waiting for its edit step."""

    hidden: torch.Tensor
    entries: tuple[FTTTEntry, ...]

    @property
    def trained(self) -> tuple[FTTTEntry, ...]:
        return tuple(entry for entry in self.entries if entry.record is not None)


@dataclass(frozen=True, slots=True)
class FTTTResult:
    edit_delta: torch.Tensor
    entries: tuple[FTTTEntry, ...]
    losses: tuple[torch.Tensor, ...]
    update_count: int
    state_version: int

    @property
    def reward_outcomes(self) -> tuple[RewardOutcome, ...]:
        return tuple(entry.outcome for entry in self.entries)

    @property
    def retry_controls(self) -> tuple[RetryControl, ...]:
        return tuple(entry.control for entry in self.entries)

    @property
    def update_barriers(self) -> tuple[UpdateBarrier, ...]:
        return tuple(entry.barrier for entry in self.entries)

    @property
    def feedback_records(self) -> tuple[FTTTFeedbackRecord, ...]:
        return tuple(entry.record for entry in self.entries if entry.record is not None)

    def state_update(self) -> StateImport[torch.Tensor]:
        """Return one row per retried prompt in feedback order, using its first retrying sample."""
        trained = (entry for entry in self.entries if entry.record is not None)
        rows: dict[int, torch.Tensor] = {}
        for entry, delta in zip(trained, self.edit_delta, strict=True):
            if entry.control.action is RetryAction.RETRY:
                rows.setdefault(entry.outcome.completion.identity.prompt_index, delta)
        values = torch.stack(tuple(rows.values())) if rows else self.edit_delta[:0]
        return StateImport((values,))


__all__ = [
    "FTTTConfig",
    "FTTTFeedbackRecord",
    "FTTTQueuedFeedback",
    "FTTTRequestLifecycle",
    "FTTTJudgeResult",
    "FTTTEntry",
]
