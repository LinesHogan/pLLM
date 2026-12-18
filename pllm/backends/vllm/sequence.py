"""Resumable streaming sequences and transactional speculative trials over AsyncVllmLlm.

This module owns one sequence's parked stream, committed replay history, media preparation,
context rebase, and copy-on-write trial state machine so the entire lifecycle lives in one place.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4
from weakref import ReferenceType, ref

from vllm import RequestOutput, SamplingParams
from vllm.engine.protocol import StreamingInput
from vllm.inputs import MultiModalInput, TokensInput, mm_input, tokens_input
from vllm.multimodal.inputs import MultiModalKwargsItem, MultiModalKwargsItems, PlaceholderRange
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind

from pllm.backends.vllm import compat
from pllm.backends.vllm.compat import admit_resumable
from pllm.backends.vllm.control import (
    BackendBeginTrial,
    BackendDecisions,
    BackendSequence,
    BackendTrial,
    DecisionRequest,
    all_rejected_cleanly,
    decision_outputs,
    reported_result,
    route_roots,
)
from pllm.backends.vllm.kv_compact import CompactRequest, PackedBlocks, validated_spans
from pllm.backends.vllm.runtime import AsyncPromptInput, BackendCommand, validate_prompt
from pllm.config import ModelConfig
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.contracts.feedback import CompactReceipt, DecisionOutput, RebaseReceipt

if TYPE_CHECKING:
    from pllm.backends.vllm.serving import AsyncVllmLlm, Submission

_Part = TokensInput | MultiModalInput
_Result = TypeVar("_Result")


@dataclass(frozen=True, slots=True)
class PreparedMedia:
    """Engine-bound input. Treat the rendered vLLM payload as read-only."""

    _part: _Part = field(repr=False)
    token_count: int
    media_positions: int
    media_items: tuple[tuple[str, int], ...]
    prepare_ms: float
    model_id: str
    cache_salt: str | None
    _owner: ReferenceType[AsyncVllmLlm] = field(repr=False)

    def belongs_to(self, llm: AsyncVllmLlm) -> bool:
        return self._owner() is llm

    @property
    def part(self) -> _Part:
        """Copy mutable input containers while sharing the rendered media tensors."""
        return _join_inputs([self._part])


@dataclass(frozen=True, slots=True)
class SequenceCapacity:
    """Positions in the current context. The sampled tail occupies zero or one position."""

    committed_tokens: int
    pending_tail: int
    pending_tokens: int
    remaining_tokens: int
    max_model_len: int
    context_generation: int


@dataclass(frozen=True, slots=True)
class UnitStats:
    """New input positions include the previous tail and exclude replayed history."""

    input_positions: int
    media_positions: int
    generated_tokens: int
    advance_ms: float
    first_token_ms: float
    context_generation: int


@dataclass(frozen=True, slots=True)
class UnitBoundary:
    """One completed turn. The final sample will be consumed with the next input."""

    sequence_id: str
    unit_id: int
    prompt_tokens: int
    committed_prefix: int
    token_ids: tuple[int, ...]
    pending_tail_token: int | None
    text: str
    finish_reason: str
    decisions: tuple[DecisionOutput, ...] = ()
    stats: UnitStats = field(kw_only=True)


def _elapsed_ms(started: float) -> float:
    return (perf_counter() - started) * 1000


def _media_positions(part: _Part) -> int:
    if part["type"] == "token":
        return 0
    return sum(span.length for spans in part["mm_placeholders"].values() for span in spans)


async def _settle(operation: Awaitable[_Result]) -> _Result:
    """Finish a submitted transaction even if its caller is cancelled repeatedly."""
    task = asyncio.ensure_future(operation)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


def _join_inputs(parts: Sequence[_Part]) -> _Part:
    """Make a fresh engine input. vLLM extends prompt IDs in place on subsequent turns."""
    ids: list[int] = []
    items: dict[str, list[MultiModalKwargsItem | None]] = {}
    hashes: dict[str, list[str]] = {}
    spans: dict[str, list[PlaceholderRange]] = {}
    salts = {part["cache_salt"] for part in parts if "cache_salt" in part}
    if len(salts) > 1:
        raise ValueError("use a single cache salt throughout a sequence")
    salt = next(iter(salts), None)
    for part in parts:
        if part["type"] == "multimodal":
            for name, ranges in part["mm_placeholders"].items():
                spans.setdefault(name, []).extend(replace(span, offset=span.offset + len(ids)) for span in ranges)
                hashes.setdefault(name, []).extend(part["mm_hashes"][name])
                items.setdefault(name, []).extend(part["mm_kwargs"][name])
        ids.extend(part["prompt_token_ids"])
    if not spans:
        return tokens_input(ids, cache_salt=salt)
    return mm_input(ids, MultiModalKwargsItems[MultiModalKwargsItem | None](items), hashes, spans, cache_salt=salt)


async def prepare_media_input(llm: AsyncVllmLlm, prompt: AsyncPromptInput) -> PreparedMedia:
    """Render a reusable decoder input independently of any sequence or trial."""
    started = perf_counter()
    engine = llm.require_open()
    validate_prompt(prompt)
    if not isinstance(prompt, str) and "type" in prompt:
        rendered = prompt
    else:
        parsed = parse_model_prompt(engine.model_config, prompt)
        (rendered,) = await engine.renderer.render_cmpl_async([parsed], skip_mm_cache=True)
    if rendered["type"] != "token" and rendered["type"] != "multimodal":
        raise ValueError("streaming requires token or multimodal decoder inputs")
    part = _join_inputs([rendered])
    ids = part["prompt_token_ids"]
    vocab = llm.vocab_size
    if not ids or any(type(token) is not int or not 0 <= token < vocab for token in ids):
        raise ValueError("provide non-empty, non-negative integer token IDs within vocab_size")
    items = ()
    if part["type"] == "multimodal":
        items = tuple(sorted((name, len(spans)) for name, spans in part["mm_placeholders"].items()))
    return PreparedMedia(
        part,
        len(ids),
        _media_positions(part),
        items,
        _elapsed_ms(started),
        llm.model_id,
        part.get("cache_salt"),
        ref(llm),
    )


@dataclass(slots=True)
class _History:
    parts: list[_Part] = field(default_factory=list[_Part])
    boundary: UnitBoundary | None = None
    dropped: int = 0

    @property
    def prefix(self) -> int:
        return 0 if self.boundary is None else self.boundary.committed_prefix

    @property
    def tail(self) -> int | None:
        return None if self.boundary is None else self.boundary.pending_tail_token


class _Sequence:
    """A parked input generator and the committed inputs needed to replay it."""

    def __init__(self, llm: AsyncVllmLlm, route: str, params: SamplingParams, config: ModelConfig) -> None:
        self.llm, self.route, self.params, self.config = llm, route, params.clone(), config
        self.sequence_id = uuid4().hex
        self.history = _History()
        self.context_generation: int = 0
        self._cache_salt: str | None = None
        self.control_key = uuid4().hex
        self._pending: list[_Part] = []
        self._pending_size = 0
        self._queue: asyncio.Queue[StreamingInput]
        self._stream: AsyncGenerator[RequestOutput, None] | None = None
        self._submission: Submission | None = None
        self._stack = AsyncExitStack()
        self.active = False
        self.busy = False
        self.failed = False
        self.trial: SpeculativeTrial | None = None
        self.remaining: int | None = None

    def check_ready(self) -> None:
        if not self.active or self.failed:
            raise RuntimeError("sequence is closed or failed")
        if self.trial is not None or self.busy:
            raise RuntimeError("finish the active trial or unit before modifying its parent")

    @property
    def capacity(self) -> SequenceCapacity:
        prefix, tail = self.history.prefix - self.history.dropped, int(self.history.tail is not None)
        limit = self.config.max_model_len
        return SequenceCapacity(
            prefix, tail, self._pending_size, limit - prefix - tail - self._pending_size, limit, self.context_generation
        )

    def _append(self, part: _Part) -> None:
        size = len(part["prompt_token_ids"])
        if not size or size >= self.capacity.remaining_tokens:
            raise ValueError("append non-empty input leaving room for generation within max_model_len")
        self._pending.append(part)
        self._pending_size += size
        if "cache_salt" in part:
            self._cache_salt = part["cache_salt"]

    def _tokens(self, token_ids: Sequence[int]) -> TokensInput:
        vocab = self.llm.vocab_size
        if len(token_ids) > self.config.max_model_len or any(
            type(token) is not int or not 0 <= token < vocab for token in token_ids
        ):
            raise ValueError("provide bounded non-negative integer token IDs within vocab_size")
        return tokens_input(list(token_ids))

    def _prepared_part(self, prepared: PreparedMedia) -> _Part:
        if not prepared.belongs_to(self.llm):
            raise ValueError("prepared media belongs to a different engine")
        if self._cache_salt is not None and prepared.cache_salt not in (None, self._cache_salt):
            raise ValueError("use a single cache salt throughout a sequence")
        return prepared.part

    async def append_tokens(self, token_ids: Sequence[int]) -> None:
        self.check_ready()
        self._append(self._tokens(token_ids))

    async def append_prepared(self, prepared: PreparedMedia) -> None:
        self.check_ready()
        self._append(self._prepared_part(prepared))

    async def append_media(self, prompt: AsyncPromptInput) -> None:
        """Render once so shadow replay uses identical tokens, hashes and placeholder positions."""
        self.check_ready()
        self.busy = True
        try:
            prepared = await self.llm.prepare_media(prompt)
            self._append(self._prepared_part(prepared))
        finally:
            self.busy = False

    async def _inputs(self) -> AsyncGenerator[StreamingInput, None]:
        while True:
            yield await self._queue.get()

    async def _register(self, command: BackendSequence) -> None:
        replies = await self.llm.command(BackendCommand.SEQUENCE, encode_boundary(command))
        if not replies:
            raise ValueError("missing sequence acknowledgement")
        for reply in replies:
            reported_result(reply, type(None))

    async def _start_stream(self, params: SamplingParams) -> None:
        request_id = f"pllm-unit-{uuid4().hex}"
        if self.llm.backend_attachment is not None and self.remaining is None:
            command = BackendSequence(self.control_key, self.history.prefix)
            self._stack.push_async_callback(self._register, replace(command, close=True))
            await self._register(command)
        engine = self.llm.engine
        self._submission = await self._stack.enter_async_context(
            engine.submission(request_id, 1, None, capture=False, control_key=self.control_key)
        )
        self._queue = asyncio.Queue(maxsize=1)
        self._stream = engine.generate(self._inputs(), params, request_id)
        self._stack.push_async_callback(self._stream.aclose)

    async def stop_stream(self) -> None:
        """Closing vLLM's output generator aborts its request and cancels the input reader."""
        await self._stack.aclose()
        self._stream = None
        self._submission = None
        self.control_key = uuid4().hex

    async def _decisions(self, prompt_length: int, generated: int) -> tuple[DecisionOutput, ...]:
        attachment = self.llm.backend_attachment
        if attachment is None or attachment.spec.decision is None:
            return ()
        if self._submission is None or 0 not in self._submission.identities:
            raise ValueError("missing admitted decision request")
        request_id = self._submission.identities[0].request_id
        command = BackendDecisions((DecisionRequest(request_id, self.control_key, prompt_length, generated),))
        replies = await self.llm.command(BackendCommand.COLLECT_DECISIONS, encode_boundary(command))
        return decision_outputs(replies, command, attachment.spec.decision)[request_id]

    async def advance(self, *, max_new_tokens: int, sampling_params: SamplingParams | None = None) -> UnitBoundary:
        """Consume the previous tail exactly once and park on the next finish reason."""
        self.check_ready()
        return await self._advance(max_new_tokens, sampling_params)

    async def _advance(self, max_new_tokens: int, sampling_params: SamplingParams | None) -> UnitBoundary:
        started = perf_counter()
        if (
            type(max_new_tokens) is not int
            or max_new_tokens < 1
            or (self.remaining is not None and max_new_tokens > self.remaining)
        ):
            raise ValueError("max_new_tokens must be positive and fit the remaining trial budget")
        capacity = self.capacity
        delta = capacity.pending_tokens + capacity.pending_tail
        if not delta or max_new_tokens > capacity.remaining_tokens:
            raise ValueError("provide input and keep the unit within max_model_len")
        params = (sampling_params or self.params).clone()
        if params.n != 1 or params.stop or params.min_tokens > max_new_tokens:
            raise ValueError("streaming needs n=1, no stop strings and min_tokens <= max_new_tokens")
        params.max_tokens = max_new_tokens
        params.output_kind = RequestOutputKind.DELTA
        if self.llm.engine.pllm_has_route_state:
            params.extra_args = {**(params.extra_args or {}), "pllm_route": self.route}
        parts = self._pending.copy()
        if self.history.tail is not None:
            parts.insert(0, tokens_input([self.history.tail]))
        prompt = _join_inputs(self.history.parts + parts if self._stream is None else parts)
        if self._cache_salt is not None:
            prompt["cache_salt"] = self._cache_salt
        self.busy = True
        try:
            if self._stream is None:
                await self._start_stream(params)
            self._queue.put_nowait(StreamingInput(prompt, params))
            boundary = await self._read_unit(delta, max_new_tokens, started)
            if not self.history.dropped:
                self.history.parts.extend(parts)
                if len(boundary.token_ids) > 1:
                    self.history.parts.append(tokens_input(list(boundary.token_ids[:-1])))
            self.history.boundary = boundary
            self._pending.clear()
            self._pending_size = 0
            if self.remaining is not None:
                self.remaining -= len(boundary.token_ids)
            return boundary
        except BaseException:
            self.failed = True
            await self.stop_stream()
            raise
        finally:
            self.busy = False

    async def _read_unit(self, delta: int, limit: int, started: float) -> UnitBoundary:
        assert self._stream is not None
        tokens: list[int] = []
        text: list[str] = []
        first_token_ms = 0.0
        async for output in self._stream:
            (sample,) = output.outputs
            if not tokens and sample.token_ids:
                first_token_ms = _elapsed_ms(started)
            tokens.extend(sample.token_ids)
            text.append(sample.text)
            if sample.finish_reason is None:
                continue
            if sample.finish_reason in ("abort", "error") or not tokens or len(tokens) > limit:
                raise ValueError(f"invalid streaming completion ({sample.finish_reason})")
            prompt_length = self.history.prefix + delta
            decisions = await self._decisions(prompt_length, len(tokens))
            media = sum(_media_positions(part) for part in self._pending)
            stats = UnitStats(delta, media, len(tokens), _elapsed_ms(started), first_token_ms, self.context_generation)
            return UnitBoundary(
                self.sequence_id,
                1 if self.history.boundary is None else self.history.boundary.unit_id + 1,
                delta,
                prompt_length + len(tokens) - 1,
                tuple(tokens),
                tokens[-1],
                "".join(text),
                sample.finish_reason,
                decisions,
                stats=stats,
            )
        raise RuntimeError("stream ended before a unit boundary")


class ResumableSequence(_Sequence):
    """An async context owning one logical history across stock vLLM streaming turns."""

    def __init__(
        self,
        llm: AsyncVllmLlm,
        route: str,
        params: SamplingParams,
        config: ModelConfig,
        *,
        release_route_on_exit: bool = False,
    ) -> None:
        super().__init__(llm, route, params, config)
        self._release_route_on_exit = release_route_on_exit

    async def __aenter__(self) -> ResumableSequence:
        if self.active or self.failed:
            raise RuntimeError("sequence already used")
        await self.llm.start()
        if self.llm.engine.pllm_requires_route and not self.route:
            raise ValueError("a route-keyed sequence requires a route")
        self.active = True
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        try:
            if self.trial is not None:
                await self.trial.cancel()
        finally:
            self.active = False
            self.failed = True
            await self.stop_stream()
            # Only release the route after any child trial has cleanly retired.
            if self._release_route_on_exit and self.trial is None and self.llm.engine.pllm_has_route_state:
                try:
                    await self.llm.release_route(self.route)
                except Exception as cleanup:
                    if exc is None:
                        raise
                    exc.add_note(f"route cleanup also failed: {cleanup}")

    async def compact(self, *, keep_spans: Sequence[tuple[int, int]]) -> CompactReceipt:
        """Keep ordered half-open spans of the committed KV, preserving the rotary cursor and pending tail."""
        self.check_ready()
        if not compat.VLLM_035:
            raise ValueError("install vLLM 0.35 to compact a parked sequence")
        if self.config.enable_prefix_caching or self.config.kv_offload is not None:
            raise ValueError("compact requires enable_prefix_caching=False and kv_offload=None")
        if self._pending:
            raise RuntimeError("advance pending inputs before compacting")
        started = perf_counter()
        if self._submission is None or 0 not in self._submission.identities:
            raise RuntimeError("advance to a parked streaming boundary before compacting")
        old_len = self.capacity.committed_tokens
        spans = validated_spans(old_len, keep_spans)
        request_id = self._submission.identities[0].request_id
        self.busy = True
        try:
            return await _settle(self._compact(CompactRequest(request_id, old_len, spans), started))
        finally:
            self.busy = False

    async def _compact(self, command: CompactRequest, started: float) -> CompactReceipt:
        try:
            client = self.llm.require_open().engine_core
            result = await client.call_utility_async("pllm_kv", encode_boundary(command))
            blocks = decode_boundary(result, PackedBlocks)
        except BaseException:
            # A rank may have already written pages. Never resume an ambiguous commit.
            self.failed = True
            await self.stop_stream()
            raise
        kept = sum(end - start for start, end in command.spans)
        dropped = command.old_len - kept
        self.history.dropped += dropped
        self.history.parts.clear()
        return CompactReceipt(
            self.sequence_id,
            kept,
            dropped,
            blocks.old_blocks,
            blocks.new_blocks,
            blocks.old_blocks - blocks.new_blocks,
            blocks.copied_tokens,
            _elapsed_ms(started),
        )

    async def rebase(
        self,
        *,
        anchor: PreparedMedia | AsyncPromptInput | Sequence[int],
        preserve_route_state: bool = True,
    ) -> RebaseReceipt:
        """Replace the KV context and unconsumed tail with one validated pending anchor."""
        self.check_ready()
        if self._pending:
            raise RuntimeError("advance pending inputs before rebasing")
        started = perf_counter()
        previous, dropped = self.context_generation, self.capacity.committed_tokens
        self.busy = True
        try:
            if isinstance(anchor, PreparedMedia):
                part = self._prepared_part(anchor)
            elif isinstance(anchor, (str, Mapping)):
                part = self._prepared_part(await self.llm.prepare_media(anchor))
            else:
                part = self._tokens(anchor)
            size = len(part["prompt_token_ids"])
            if not 0 < size < self.config.max_model_len:
                raise ValueError("provide a non-empty anchor leaving room for generation within max_model_len")
            await _settle(self._replace_context(part, preserve_route_state))
            return RebaseReceipt(
                self.sequence_id,
                previous,
                self.context_generation,
                dropped,
                size,
                preserve_route_state,
                _elapsed_ms(started),
            )
        finally:
            self.busy = False

    async def _replace_context(self, part: _Part, preserve_route_state: bool) -> None:
        try:
            # Perform every fallible async transition before mutating local sequence history;
            # on failure, poison the sequence so callers cannot resume a half-reset stream.
            await self.stop_stream()
            if not preserve_route_state and self.llm.engine.pllm_has_route_state:
                await self.llm.release_route(self.route)
        except BaseException:
            self.failed = True
            raise
        self.history = _History()
        self.context_generation += 1
        self._append(part)

    def begin_trial(self, *, max_tokens: int = 32) -> SpeculativeTrial:
        admit_resumable("speculative trials")
        self.check_trial()
        return SpeculativeTrial(self, max_tokens)

    def check_trial(self) -> None:
        self.check_ready()
        if self.history.dropped:
            raise RuntimeError("rebase before starting a trial after KV compaction")
        if self._pending:
            raise RuntimeError("advance pending inputs before beginning a speculative trial")


class _TrialState(Enum):
    LIVE = auto()
    ADVANCING = auto()
    PROMOTING = auto()
    CANCELLING = auto()
    CANCEL_FAILED = auto()
    PROMOTED = auto()
    DISCARDED = auto()
    FAILED = auto()


class SpeculativeTrial(_Sequence):
    """Private suffix. Only explicit promotion replaces the parent's committed history."""

    def __init__(self, parent: ResumableSequence, max_tokens: int) -> None:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("trial max_tokens must be positive")
        super().__init__(parent.llm, f"trial-{uuid4().hex}", parent.params, parent.config)
        self.parent = parent
        self.remaining = max_tokens
        self._state = _TrialState.LIVE
        self._advance_task: asyncio.Task[UnitBoundary] | None = None
        self._cancel_task: asyncio.Task[None] | None = None

    def _poison_uncertain(self) -> None:
        """An ambiguous RPC outcome may have mutated a worker; forbid resuming either trial or parent."""
        self._state = _TrialState.FAILED
        self.active = False
        self.failed = True
        self.parent.failed = True
        self.parent.trial = None

    async def __aenter__(self) -> SpeculativeTrial:
        parent = self.parent
        parent.check_trial()
        if self.failed:
            raise RuntimeError("trial already used")
        if parent.config.max_num_seqs < 2 and parent.history.prefix:
            raise ValueError("a parked parent and its trial need max_num_seqs >= 2")
        parent.trial = self
        self.context_generation = parent.context_generation
        self._cache_salt = parent._cache_salt
        self.history = _History(parent.history.parts.copy(), parent.history.boundary)
        try:
            await _settle(self._begin())
            return self
        except BaseException:
            if self.active:
                await self.discard()
            elif self._state is _TrialState.FAILED:
                with suppress(Exception):
                    await parent.stop_stream()
            else:
                parent.trial = None
            raise

    async def _begin(self) -> None:
        if self.llm.backend_attachment is not None:
            command = BackendBeginTrial(
                self.sequence_id,
                self.parent.route or self.parent.sequence_id,
                self.route,
                self.history.prefix,
                self.control_key,
            )
            try:
                replies = await self.llm.command(BackendCommand.BEGIN_TRIAL, encode_boundary(command))
            except BaseException:
                # Transport failure after dispatch may leave a worker holding a forked branch.
                self._poison_uncertain()
                raise
            if all_rejected_cleanly(replies):
                # Every rank rejected validation before mutating state; parent remains reusable.
                route_roots(replies)
            try:
                route_roots(replies)
            except BaseException:
                # Partial multi-rank commit or malformed reply leaves worker state uncertain.
                self._poison_uncertain()
                raise
        self.active = True

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        if self.active:
            await self.cancel()

    def check_ready(self) -> None:
        if self._state is not _TrialState.LIVE:
            raise RuntimeError(f"trial is {self._state.name.lower()}")
        super().check_ready()

    async def advance(self, *, max_new_tokens: int, sampling_params: SamplingParams | None = None) -> UnitBoundary:
        self.check_ready()
        self._state = _TrialState.ADVANCING
        self._advance_task = asyncio.create_task(self._advance(max_new_tokens, sampling_params))
        try:
            return await self._advance_task
        finally:
            self._advance_task = None
            if self._state is _TrialState.ADVANCING:
                self._state = _TrialState.LIVE

    def _finish(self, outcome: _TrialState) -> None:
        self._state = outcome
        self.active = False
        self.failed = True
        self.parent.trial = None

    async def discard(self) -> None:
        if not self.active or self.busy or self._state is not _TrialState.LIVE:
            raise RuntimeError("discard a live, parked trial")
        await self.cancel()

    async def cancel(self) -> None:
        """Abort only this suffix and wait for the worker to retire its branch."""
        if self._state is _TrialState.DISCARDED:
            return
        if self._state is _TrialState.CANCELLING:
            assert self._cancel_task is not None
            await _settle(self._cancel_task)
            return
        if self._state in (_TrialState.PROMOTING, _TrialState.PROMOTED, _TrialState.FAILED):
            raise RuntimeError(f"cannot cancel a {self._state.name.lower()} trial")
        if self._state is not _TrialState.CANCEL_FAILED and (
            not self.active or (self.busy and self._advance_task is None)
        ):
            raise RuntimeError("cancel a live trial after finishing any pending append")
        self._state = _TrialState.CANCELLING
        task = self._advance_task
        if task is not None:
            task.cancel()
        self._cancel_task = asyncio.create_task(self._discard(task))
        await _settle(self._cancel_task)

    async def _discard(self, task: asyncio.Task[UnitBoundary] | None) -> None:
        try:
            if task is not None:
                # advance() reports its own failure to its caller; cancel() must still
                # unwind the aborted stream and retire the worker branch.
                with suppress(Exception, asyncio.CancelledError):
                    await task
            await self.stop_stream()
        finally:
            await self._discard_branch()

    async def _discard_branch(self) -> None:
        try:
            if self.llm.backend_attachment is not None:
                replies = await self.llm.command(
                    BackendCommand.DISCARD_TRIAL, encode_boundary(BackendTrial(self.sequence_id))
                )
                if not replies:
                    raise ValueError("missing trial discard acknowledgement")
                for reply in replies:
                    reported_result(reply, type(None))
            self._finish(_TrialState.DISCARDED)
        except BaseException:
            # Leave parent.trial set so sequence exit skips releasing a route still held by a worker,
            # while allowing callers to retry cancel() (and forbidding advance/promote).
            self._state = _TrialState.CANCEL_FAILED
            self.active = False
            self.failed = True
            self.parent.failed = True
            raise

    async def promote(self) -> UnitBoundary:
        self.check_ready()
        boundary = self.history.boundary
        if boundary is None or boundary.sequence_id != self.sequence_id or self._pending:
            raise ValueError("advance the trial to a completed boundary before promotion")
        self._state = _TrialState.PROMOTING
        return await _settle(self._promote(boundary))

    async def _promote(self, boundary: UnitBoundary) -> UnitBoundary:
        try:
            await self.stop_stream()
            if self.llm.backend_attachment is not None:
                route_roots(
                    await self.llm.command(
                        BackendCommand.PROMOTE_TRIAL, encode_boundary(BackendTrial(self.sequence_id))
                    )
                )
        except BaseException:
            # Worker may have already promoted before the ACK failed; forbid resuming either branch.
            self._poison_uncertain()
            with suppress(Exception):
                await self.parent.stop_stream()
            raise
        self.history.boundary = replace(boundary, sequence_id=self.parent.sequence_id)
        self.parent.history = self.history
        self.parent._cache_salt = self._cache_salt
        try:
            # Restart on the committed route. Its replay frontier skips every promoted writer.
            await self.parent.stop_stream()
        finally:
            self._finish(_TrialState.PROMOTED)
        return self.history.boundary
