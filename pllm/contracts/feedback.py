"""Shared completion, reward and retry boundary; identities remain original references."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Protocol

from pllm.contracts.request_identity import RequestIdentity


@dataclass(frozen=True, slots=True)
class RebaseReceipt:
    """The committed prefix removed by a context reset, excluding its unconsumed tail."""

    sequence_id: str
    previous_generation: int
    context_generation: int
    dropped_prefix_tokens: int
    anchor_tokens: int
    preserved_route_state: bool
    rebase_ms: float


@dataclass(frozen=True, slots=True)
class CompactReceipt:
    """Physical token and allocation counts at the parked compaction barrier."""

    sequence_id: str
    kept_tokens: int
    dropped_tokens: int
    old_blocks: int
    new_blocks: int
    freed_blocks: int
    copied_tokens: int
    compact_ms: float


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    ERROR = "error"


class RetryAction(StrEnum):
    ACCEPT = "accept"
    RETRY = "retry"
    STOP = "stop"


class BarrierState(StrEnum):
    READY = "ready"
    BLOCKED = "blocked"


class ControlReason(StrEnum):
    CORRECT_OUTPUT = "correct_output"
    POSITIVE_FEEDBACK = "positive_feedback"
    INSTANCE_STOPPED = "instance_stopped"
    FEEDBACK_UPDATE = "feedback_update"
    RETRY_LIMIT = "retry_limit"
    FEEDBACK_QUEUE_FULL = "feedback_queue_full"
    MAJORITY_ANSWER = "majority-answer"
    NON_MAJORITY_ANSWER = "non-majority-answer"
    MISSING_ANSWER = "missing-boxed-answer"
    REWARD_READY = "majority-reward-ready"
    NO_REWARD = "no-trainable-reward"


@dataclass(frozen=True, slots=True)
class DecisionOutput:
    """One decision's values in consumed token order for a single completion."""

    name: str
    positions: tuple[int, ...]
    codes: tuple[int, ...] = ()
    scores: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        if (
            not self.name
            or any(p < 0 for p in self.positions)
            or any(a >= b for a, b in zip(self.positions, self.positions[1:]))
        ):
            raise ValueError("decision requires a name and strictly increasing token positions")
        if (self.codes and self.scores) or len(self.codes) + len(self.scores) != len(self.positions):
            raise ValueError("decision requires exactly one code or score row per position")
        if any(type(code) is not int or not -(2**31) <= code < 2**31 for code in self.codes):
            raise ValueError("decision codes must be int32")
        if self.scores:
            width = len(self.scores[0])
            if not 1 <= width <= 16 or any(len(row) != width for row in self.scores):
                raise ValueError("decision scores require a fixed width between 1 and 16")
            if any(not isfinite(score) for row in self.scores for score in row):
                raise ValueError(f"decision {self.name!r} returned nonfinite scores")


@dataclass(frozen=True, slots=True)
class Completion:
    identity: RequestIdentity
    output_index: int
    group_id: str
    token_ids: tuple[int, ...]
    text: str
    finish_reason: FinishReason
    decisions: tuple[DecisionOutput, ...] = ()


@dataclass(frozen=True, slots=True)
class CompletionBatch:
    entries: tuple[Completion, ...]

    def __post_init__(self) -> None:
        identities = tuple(entry.identity for entry in self.entries)
        if not self.entries or len(set(identities)) != len(identities):
            raise ValueError("completion batch requires unique exact entries")


@dataclass(frozen=True, slots=True)
class RewardOutcome:
    completion: Completion
    reward: float | None
    is_correct: bool | None
    feedback_text: str
    judge: str
    label: str
    skip_reason: str


@dataclass(frozen=True, slots=True)
class RetryControl:
    completion: Completion
    action: RetryAction
    reason: ControlReason
    retry_after_update: bool


@dataclass(frozen=True, slots=True)
class UpdateBarrier:
    barrier_id: str
    group_id: str
    state: BarrierState
    request_ids: tuple[str, ...]
    ready_count: int
    reason: ControlReason


class CompletionFeedback(Protocol):
    """Borrow the final control values; no second feedback envelope."""

    @property
    def retry_controls(self) -> tuple[RetryControl, ...]: ...

    @property
    def update_barriers(self) -> tuple[UpdateBarrier, ...]: ...

    @property
    def update_count(self) -> int: ...
