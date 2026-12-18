"""Host updates, feed transfers and completion rows exchanged between vLLM clients and workers."""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from traceback import format_exception
from typing import TypeVar

import torch
from vllm import SamplingParams

from pllm.contracts.backend_attachment import DecisionSpec
from pllm.contracts.codec import (
    decode_boundary,
    decode_pickle_b64,
    decode_tensor_b64,
    encode_pickle_b64,
    encode_tensor_b64,
)
from pllm.contracts.feedback import DecisionOutput
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.host_batch import HostBatch, StateImport, map_host_batch
from pllm.contracts.tensor_layout import TensorDType
from pllm.execution.shared_tensor import SharedTensor
from pllm.execution.state_feed import FanoutFeed, Feed, decode_feed
from pllm.execution.step_driver import StepDriver, TrainStep

T = TypeVar("T")

CONTROL_KEY = "pllm.control_request"


def control_key(params: SamplingParams | None) -> str:
    """Read the staged host input key assigned to a child before EngineCore submission."""
    value = (params.extra_args or {}).get(CONTROL_KEY) if params is not None else None
    return value if isinstance(value, str) else ""


def reported_call(call: Callable[[], T]) -> str:
    """Return a result or a typed exception with its worker traceback to the client."""
    result: T | Exception
    try:
        result = call()
    except Exception as error:
        error.add_note("EngineCore worker traceback:\n" + "".join(format_exception(error)))
        result = error
    return encode_pickle_b64(result)


def reported_result(reply: str, expected: type[T]) -> T:
    """Unwrap a trusted worker reply, preserving the type of a reported failure."""
    result = decode_pickle_b64(reply)
    if isinstance(result, Exception):
        raise result
    assert isinstance(result, expected)
    return result


@dataclass(frozen=True, slots=True)
class CpuTensor:
    """Contiguous CPU tensor bytes with the dtype and shape needed to reconstruct them."""

    dtype: TensorDType
    shape: tuple[int, ...]
    data: str

    @classmethod
    def of(cls, tensor: torch.Tensor) -> CpuTensor:
        spec = SharedTensor.describe(tensor)
        return cls(spec.dtype, spec.shape, encode_tensor_b64(tensor))

    def tensor(self) -> torch.Tensor:
        """Reconstruct writable CPU storage from the wire representation."""
        return decode_tensor_b64(self.data, self.shape, self.dtype.torch)


@dataclass(frozen=True, slots=True)
class BackendImport:
    """Host field values and the optional route whose version they replace."""

    values: tuple[CpuTensor, ...]
    route: str = ""

    @classmethod
    def of(cls, update: StateImport[torch.Tensor], route: str = "") -> BackendImport:
        return cls(tuple(CpuTensor.of(tensor) for tensor in update.values), route)

    def update(self) -> StateImport[torch.Tensor]:
        """Restore an import ready for validation on the worker."""
        return StateImport(tuple(value.tensor() for value in self.values))


@dataclass(frozen=True, slots=True)
class BackendBeginTrial:
    trial_id: str
    parent_route: str
    child_route: str
    committed_prefix: int
    control_key: str


@dataclass(frozen=True, slots=True)
class BackendTrial:
    trial_id: str


@dataclass(frozen=True, slots=True)
class BackendReleaseRoute:
    route: str


@dataclass(frozen=True, slots=True)
class BackendSequence:
    """Reserve a decision generation and a replay frontier, or release both."""

    control_key: str
    committed_prefix: int = 0
    close: bool = False


@dataclass(frozen=True, slots=True)
class BackendOnlineImport:
    """An import shared by these samples, or a cancellation of their staged input."""

    request_ids: tuple[str, ...]
    update: BackendImport | None


@dataclass(frozen=True, slots=True)
class BackendTrain:
    """A training batch with CPU-backed fields for transport to every rank."""

    batch: HostBatch[CpuTensor]

    @classmethod
    def of(cls, batch: HostBatch[torch.Tensor]) -> BackendTrain:
        encoded = map_host_batch(batch, CpuTensor.of)
        assert encoded is not None
        return cls(encoded)


@dataclass(frozen=True, slots=True)
class BackendCompletions:
    """Capture targets and prompt lengths. Online targets learn their prompt length at admission."""

    requests: tuple[tuple[str, int], ...]
    discard: bool = False


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    request_id: str
    generation: str
    prompt_length: int
    generated: int

    def positions(self, spec: DecisionSpec) -> tuple[int, ...]:
        if not self.generation or self.prompt_length < 1 or self.generated < 1:
            raise ValueError("missing decision generation, prompt or completion tokens")
        # The prompt ending predicts the first token. The final sampled token was never consumed.
        if spec.phase is HiddenPhase.PREFILL:
            return (self.prompt_length - 1,)
        return tuple(range(self.prompt_length, self.prompt_length + self.generated - 1))


@dataclass(frozen=True, slots=True)
class BackendDecisions:
    requests: tuple[DecisionRequest, ...]


@dataclass(frozen=True, slots=True)
class DecisionBatch:
    entries: tuple[tuple[str, str, DecisionOutput], ...]


def _scores_agree(
    first: tuple[tuple[float, ...], ...],
    other: tuple[tuple[float, ...], ...],
    *,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-4,
) -> bool:
    if len(first) != len(other):
        return False
    return all(
        len(row_a) == len(row_b)
        and all(math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol) for a, b in zip(row_a, row_b, strict=True))
        for row_a, row_b in zip(first, other, strict=True)
    )


def decision_outputs(
    replies: Sequence[str], command: BackendDecisions, spec: DecisionSpec
) -> dict[str, tuple[DecisionOutput, ...]]:
    """Require every rank to acknowledge the same generation, consumed positions, and agreed values."""
    if not replies or not command.requests:
        raise ValueError("missing required decision reply")
    outputs: dict[str, tuple[DecisionOutput, ...]] = {}
    for reply in replies:
        batch = decode_boundary(reported_result(reply, str), DecisionBatch)
        if len(batch.entries) != len(command.requests):
            raise ValueError("missing decision request")
        for (key, generation, output), request in zip(batch.entries, command.requests, strict=True):
            if (key, generation) != (request.request_id, request.generation):
                raise ValueError(f"stale decision generation for {request.request_id}")
            if output.name != spec.name or output.positions != request.positions(spec):
                raise ValueError(f"missing or mismatched decision positions for {key}")
            if output.positions and (
                bool(output.codes) != (spec.dtype is TensorDType.INT32)
                or any(len(row) != spec.width for row in output.scores)
            ):
                raise ValueError(f"invalid decision layout for {key}")
            existing = outputs.get(key)
            if existing is None:
                outputs[key] = (output,)
            else:
                first = existing[0]
                if output.codes != first.codes:
                    raise ValueError(f"TP workers disagreed on decision codes for {key}")
                if output.scores and not _scores_agree(first.scores, output.scores):
                    raise ValueError(f"TP workers disagreed on decision scores for {key}")
    if len(outputs) != len(command.requests):
        raise ValueError("duplicate decision requests")
    return outputs


@dataclass(slots=True)
class CompletionRows:
    """The last sampled position of one request, updated only once its prompt is complete."""

    prompt_length: int
    request_id: str
    offset: int = -1
    hidden: torch.Tensor | None = None
    sampled_token: torch.Tensor | None = None

    def record(self, offset: int, hidden: torch.Tensor, token: torch.Tensor) -> None:
        if offset >= max(self.offset, self.prompt_length - 1):
            self.offset = offset
            self.hidden = hidden.detach().clone()
            self.sampled_token = token.detach().clone()

    @staticmethod
    def encode(rows: Sequence[CompletionRows]) -> bytes:
        """Copy final hidden and sampled token rows off device for the requesting client."""
        hidden: list[torch.Tensor] = []
        tokens: list[torch.Tensor] = []
        for row in rows:
            if row.hidden is None or row.sampled_token is None:
                raise ValueError("completion capture is missing a sampled row")
            hidden.append(row.hidden)
            tokens.append(row.sampled_token)
        buffer = io.BytesIO()
        torch.save((torch.stack(hidden).float().cpu(), torch.stack(tokens).cpu()), buffer)
        return buffer.getvalue()


def completion_hidden(replies: Sequence[str]) -> torch.Tensor:
    """Read the output rank's completion rows after checking every worker's reply."""
    payload, *_ = [reported_result(reply, bytes) for reply in replies]
    hidden, _tokens = torch.load(io.BytesIO(payload), weights_only=True)
    assert isinstance(hidden, torch.Tensor)
    return hidden


def run_import_state(driver: StepDriver, command: BackendImport) -> int:
    """Apply a worker import and acknowledge the published version."""
    return driver.import_state(command.update(), route=command.route)


def run_train_batch(driver: StepDriver, command: BackendTrain) -> TrainStep:
    """Return the worker's loss and parameters in CPU storage."""
    batch = map_host_batch(command.batch, CpuTensor.tensor)
    assert batch is not None
    result = driver.train_batch(batch)
    return TrainStep(
        None if result.loss is None else result.loss.detach().cpu(),
        {name: value.detach().cpu() for name, value in result.parameters.items()},
    )


def route_roots(replies: Sequence[str]) -> int:
    """Require the same number of route roots on every worker, including zero."""
    counts = {reported_result(reply, int) for reply in replies}
    if len(counts) != 1:
        raise ValueError("missing or inconsistent route acknowledgement")
    return counts.pop()


def all_rejected_cleanly(replies: Sequence[str]) -> bool:
    """True when every rank reported an error before mutating state (zero partial commits)."""
    return bool(replies) and all(isinstance(decode_pickle_b64(reply), Exception) for reply in replies)


def import_versions(replies: Sequence[str]) -> None:
    """Require every rank to acknowledge the same published version."""
    versions = [reported_result(reply, int) for reply in replies]
    assert len(set(versions)) == 1, "TP ranks published different import versions"


def train_result(replies: Sequence[str]) -> TrainStep:
    """Read the first rank's training result after checking worker errors."""
    result, *_ = (reported_result(reply, TrainStep) for reply in replies)
    return result


def unwrap_feeds(replies: Sequence[str]) -> Feed | FanoutFeed:
    """Claim each rank's producer endpoint exactly once."""
    feeds = tuple(decode_feed(reported_result(reply, str)) for reply in replies)
    return feeds[0] if len(feeds) == 1 else FanoutFeed(feeds)
