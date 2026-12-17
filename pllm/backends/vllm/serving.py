"""Async per-request engine handle and OpenAI-compatible HTTP serving on vLLM."""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from itertools import count
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar
from uuid import uuid4
from weakref import ReferenceType, ref

import torch
from fastapi import FastAPI
from uvicorn import Config as UvicornConfig, Server as UvicornServer
from vllm import RequestOutput, SamplingParams
from vllm.config import KVTransferConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.inputs import MultiModalInput, TokensInput, mm_input, tokens_input
from vllm.multimodal.inputs import MultiModalKwargsItem, MultiModalKwargsItems, PlaceholderRange
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import RequestOutputCollector
from vllm.v1.engine.parallel_sampling import ParentRequest

from pllm.backends.vllm import compat
from pllm.backends.vllm.compat import admit_parallel, admit_resumable, build_openai_server_app, init_openai_server_state
from pllm.backends.vllm.control import (
    CONTROL_KEY,
    BackendBeginTrial,
    BackendCompletions,
    BackendDecisions,
    BackendImport,
    BackendOnlineImport,
    BackendReleaseRoute,
    BackendSequence,
    BackendTrain,
    BackendTrial,
    DecisionRequest,
    completion_hidden,
    decision_outputs,
    import_versions,
    reported_result,
    route_roots,
    train_result,
    unwrap_feeds,
)
from pllm.backends.vllm.kv_compact import CompactRequest, PackedBlocks, validated_spans
from pllm.backends.vllm.prefix_cache import CachePolicy, OnlineRequest, read_online
from pllm.backends.vllm.runtime import (
    SCHEDULED_WORKER_OPTIONS,
    AsyncPromptInput,
    BackendCommand,
    agreed_install_result,
    agreed_worker_state,
    common_engine_kwargs,
    decode_traces,
    engine_environment,
    free_cuda_garbage,
    install_from_probes,
    validate_prompt,
    workload_engine_setup,
)
from pllm.config import ModelConfig
from pllm.contracts.backend_attachment import BackendAttachment
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.contracts.feedback import (
    CompactReceipt,
    Completion,
    CompletionBatch,
    DecisionOutput,
    FinishReason,
    RebaseReceipt,
)
from pllm.contracts.host_batch import HostBatch, StateImport
from pllm.contracts.request_identity import RequestIdentity, RequestKeyField
from pllm.contracts.semantic_graph import TaskId
from pllm.execution.compile_facts import BackendCompileFacts, BackendRequirements
from pllm.execution.host_runtime import CompletionInput
from pllm.execution.state_execution import StateDiagnostics
from pllm.execution.state_feed import FanoutFeed, Feed
from pllm.execution.step_driver import TrainStep
from pllm.execution.trace import TraceSelection, TraceSnapshot

if TYPE_CHECKING:
    from pllm.workload import Workload

_logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Submission:
    """Worker inputs and internal child ids for one external async request."""

    requests: tuple[tuple[str, int], ...]
    prompt_index: int
    identities: dict[int, RequestIdentity] = field(default_factory=dict[int, RequestIdentity])

    def stamp(self, request: EngineCoreRequest, index: int) -> None:
        params = request.sampling_params
        assert params is not None
        online = read_online(params) or OnlineRequest(sample_index=index, prompt_index=self.prompt_index)
        self.identities[index] = RequestIdentity(
            request.request_id, online.prompt_index, online.sample_index, online.route
        )
        params = params.clone()
        params.extra_args = {**(params.extra_args or {}), CONTROL_KEY: self.requests[index][0]}
        request.sampling_params = params


class _KvClient(Protocol):
    async def call_utility_async(self, method: Literal["pllm_kv"], payload: str) -> str: ...


class _WorkloadAsyncLLM(AsyncLLM):
    """AsyncLLM subclass stamping pLLM cache policy and online identity onto every outgoing request."""

    engine_core: _KvClient
    pllm_policy: CachePolicy | None = None
    pllm_sample_limit: int | None = None
    pllm_requires_route: bool = False
    pllm_has_route_state: bool = False
    _pllm_prompt_counter: count[int] | None = None
    _pllm_parent_prompts: dict[str, tuple[int, str]] | None = None
    _pllm_hooked: bool = False
    _pllm_stream_identities: dict[str, OnlineRequest]

    _submissions: dict[str, _Submission] | None = None

    @asynccontextmanager
    async def submission(
        self, request_id: str, samples: int, update: BackendImport | None, *, capture: bool, control_key: str = ""
    ) -> AsyncGenerator[_Submission]:
        """Stage each child's control input before vLLM allocates its internal request id."""
        self._hook_requests()
        if self._submissions is None:
            self._submissions = {}
        if request_id in self._submissions:
            raise ValueError(f"duplicate online request {request_id}")
        keys = (control_key,) if control_key else tuple(uuid4().hex for _ in range(samples))
        requests = tuple((key, 0) for key in keys)
        submission = _Submission(requests, self._allocate_prompt_index() if self.pllm_policy is None else 0)
        self._submissions[request_id] = submission
        try:
            if update is not None:
                await self._stage_command(BackendCommand.STAGE_ONLINE_IMPORT, BackendOnlineImport(keys, update))
            if capture:
                await self._stage_command(BackendCommand.STAGE_COMPLETIONS, BackendCompletions(requests))
            yield submission
        except BaseException:
            if capture:
                await self.collective_rpc(
                    "workload_command",
                    timeout=30.0,
                    args=(
                        BackendCommand.FINISH_COMPLETIONS.value,
                        encode_boundary(BackendCompletions(requests, discard=True)),
                    ),
                )
            raise
        finally:
            del self._submissions[request_id]
            for identity in submission.identities.values():
                self._pllm_stream_identities.pop(identity.request_id, None)
            if update is not None:
                await self._stage_command(BackendCommand.STAGE_ONLINE_IMPORT, BackendOnlineImport(keys, None))

    async def _stage_command(self, command: BackendCommand, payload: BackendOnlineImport | BackendCompletions) -> None:
        replies = await self.collective_rpc(
            "workload_command", timeout=30.0, args=(command.value, encode_boundary(payload))
        )
        for reply in replies:
            reported_result(reply, type(None))

    def bind_online_policy(
        self,
        *,
        policy: CachePolicy,
        sample_limit: int | None,
        requires_route: bool,
        has_route_state: bool,
    ) -> None:
        self.pllm_policy = policy
        self.pllm_sample_limit = sample_limit
        self.pllm_requires_route = requires_route
        self.pllm_has_route_state = has_route_state
        self._pllm_prompt_counter = count()
        self._pllm_parent_prompts = {}
        self._hook_requests()

    def _hook_requests(self) -> None:
        if not self._pllm_hooked:
            self._pllm_stream_identities = {}
            register_request = self.output_processor.add_request
            abort_requests = self.output_processor.abort_requests

            def add_request(
                request: EngineCoreRequest,
                prompt: str | None,
                parent_req: ParentRequest | None = None,
                request_index: int = 0,
                queue: RequestOutputCollector | None = None,
            ) -> None:
                registered_online: OnlineRequest | None = None
                retire_stream = False
                if request.request_id not in self.output_processor.request_states:
                    self._stamp_request(request, parent_req, request_index)
                    if request.resumable and self.pllm_policy is not None:
                        registered_online = read_online(request.sampling_params)
                        assert registered_online is not None
                    if self._submissions:
                        submission = self._submissions.get(request.external_req_id or request.request_id)
                        if submission is not None:
                            submission.stamp(request, request_index)
                elif self.pllm_policy is not None and request.request_id in self._pllm_stream_identities:
                    identity = self._pllm_stream_identities[request.request_id]
                    params = self.pllm_policy.online_sampling(request.sampling_params, identity)
                    if params.extra_args:
                        params.extra_args.pop(CONTROL_KEY, None)
                    request.sampling_params = params
                    retire_stream = not request.resumable
                register_request(request, prompt, parent_req, request_index, queue)
                # Commit stream identity changes only after registration succeeds, avoiding leaks on failure.
                if registered_online is not None:
                    self._pllm_stream_identities[request.request_id] = registered_online
                elif retire_stream:
                    self._pllm_stream_identities.pop(request.request_id, None)

            def hooked_abort(request_ids: Iterable[str], internal: bool = False) -> list[str]:
                aborted = abort_requests(request_ids, internal)
                # Aborted streaming requests never send a final resumable=False sentinel.
                for request_id in aborted:
                    self._pllm_stream_identities.pop(request_id, None)
                return aborted

            self.output_processor.add_request = add_request
            self.output_processor.abort_requests = hooked_abort
            self._pllm_hooked = True

    def _allocate_prompt_index(self) -> int:
        if self._pllm_prompt_counter is None:
            self._pllm_prompt_counter = count()
        return next(self._pllm_prompt_counter)

    def _stamp_request(
        self,
        request: EngineCoreRequest,
        parent_req: ParentRequest | None,
        index: int,
    ) -> None:
        policy = self.pllm_policy
        if policy is None:
            return
        params = request.sampling_params
        if params is None:
            raise ValueError("online serving supports sampling generation requests only")
        extras = params.extra_args or {}
        raw_route = extras.get("pllm_route", "")
        if not isinstance(raw_route, str):
            raise ValueError("pllm_route in extra_args must be a string")
        if raw_route and not self.pllm_has_route_state:
            raise ValueError('routes= needs a request state keyed by "route" and one value per prompt')
        if self.pllm_requires_route and not raw_route:
            raise ValueError("a route-keyed request state requires per-prompt routes")
        requested = index + 1 if parent_req is None else max(index + 1, parent_req.n)
        if self.pllm_sample_limit is not None and requested > self.pllm_sample_limit:
            raise ValueError(
                f"sample index {requested - 1}: this workload reads pllm.sample_index(limit={self.pllm_sample_limit}); "
                f"keep n at most {self.pllm_sample_limit} or raise the workload's limit"
            )
        if self._pllm_parent_prompts is None:
            self._pllm_parent_prompts = {}
        if parent_req is not None:
            prompt_index, _ = self._pllm_parent_prompts.setdefault(
                parent_req.request_id, (self._allocate_prompt_index(), raw_route)
            )
            if index + 1 == parent_req.n:
                self._pllm_parent_prompts.pop(parent_req.request_id, None)
        else:
            prompt_index = self._allocate_prompt_index()
        request.sampling_params = policy.online_sampling(
            params, OnlineRequest(route=raw_route, sample_index=index, prompt_index=prompt_index)
        )


@dataclass(slots=True, weakref_slot=True)
class AsyncVllmLlm:
    """Async continuous-batching engine handle returned by `pllm.make_async_llm`."""

    engine: _WorkloadAsyncLLM
    _config: ModelConfig
    _requirements: BackendRequirements | None = None
    _definition: str = ""
    _eager_reason: str = ""
    backend_attachment: BackendAttachment | None = None
    compile_facts: BackendCompileFacts | None = None
    cache_policy: CachePolicy | None = None
    _started: bool = False
    _closed: bool = False
    _start_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _request_ids: count[int] = field(default_factory=count)

    @property
    def attachment(self) -> BackendAttachment:
        """The installed workload's plan; workload-only operations require one."""
        self.require_open()
        if self.backend_attachment is None:
            raise ValueError("pass workload= to make_llm to use workload operations")
        return self.backend_attachment

    @property
    def hidden_size(self) -> int:
        self.require_open()
        return (
            self.compile_facts.probe.hidden_size
            if self.compile_facts is not None
            else self.engine.model_config.get_hidden_size()
        )

    @property
    def vocab_size(self) -> int:
        self.require_open()
        return (
            self.compile_facts.vocab_size
            if self.compile_facts is not None
            else self.engine.model_config.get_vocab_size()
        )

    def require_open(self) -> _WorkloadAsyncLLM:
        if self._closed:
            raise RuntimeError("model handle is closed")
        return self.engine

    async def start(self) -> AsyncVllmLlm:
        """Probe workers and install the workload if one was given."""
        async with self._start_lock:
            self.require_open()
            if self._started:
                return self
            if self._requirements is None:
                self._started = True
                return self
            replies = await self.engine.collective_rpc(
                "workload_command",
                timeout=30.0,
                args=(BackendCommand.PROBE.value, encode_boundary(self._requirements)),
            )
            install = install_from_probes(replies, self._config, self._definition)
            replies = await self.engine.collective_rpc(
                "workload_command",
                timeout=30.0,
                args=(BackendCommand.INSTALL.value, encode_boundary(install)),
            )
            installed = agreed_install_result(replies)
            self.backend_attachment = installed.attachment
            self.compile_facts = installed.facts
            self.cache_policy = installed.cache_policy
            has_route = any(
                RequestKeyField.ROUTE in state.key_fields for state in installed.attachment.plan.semantic_graph.states
            )
            self.engine.bind_online_policy(
                policy=installed.cache_policy,
                sample_limit=self._requirements.sample_limit,
                requires_route=has_route,
                has_route_state=has_route,
            )
            self._started = True
            return self

    async def __aenter__(self) -> AsyncVllmLlm:
        return await self.start()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        try:
            await self.close()
        except Exception as cleanup:
            if exc is None:
                raise
            exc.add_note(f"model cleanup also failed: {cleanup}")

    def sequence(
        self, *, route: str = "", sampling_params: SamplingParams | None = None, release_route_on_exit: bool = False
    ) -> ResumableSequence:
        """Open a single-sample streaming request with explicit unit boundaries."""
        admit_resumable("sequence")
        self.require_open()
        return ResumableSequence(
            self, route, sampling_params or SamplingParams(), self._config, release_route_on_exit=release_route_on_exit
        )

    async def release_route(self, route: str) -> int:
        """Retire dormant route state on every worker and return the number of roots per rank."""
        if not route:
            raise ValueError("provide a non-empty route")
        replies = await self.command(BackendCommand.RELEASE_ROUTE, encode_boundary(BackendReleaseRoute(route)))
        return route_roots(replies)

    async def free_kv_blocks(self) -> int:
        """Read the scheduler's physical free block count between steps."""
        if not compat.VLLM_035:
            raise ValueError("free_kv_blocks requires vLLM 0.35")
        result = await self.require_open().engine_core.call_utility_async("pllm_kv", "")
        return decode_boundary(result, int)

    async def prepare_media(self, prompt: AsyncPromptInput) -> PreparedMedia:
        """Render a reusable decoder input independently of any sequence or trial."""
        started = perf_counter()
        engine = self.require_open()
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
        vocab = self.vocab_size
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
            self._config.model,
            part.get("cache_salt"),
            ref(self),
        )

    async def stream(
        self,
        prompt: AsyncPromptInput,
        sampling_params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        route: str = "",
        state_import: StateImport[torch.Tensor] | None = None,
    ) -> AsyncIterator[RequestOutput]:
        """Submit one asynchronous request and yield RequestOutput chunks as tokens generate."""
        validate_prompt(prompt)
        await self.start()
        params = SamplingParams() if sampling_params is None else sampling_params.clone()
        if route:
            params.extra_args = {**(params.extra_args or {}), "pllm_route": route}
        req_id = request_id or f"pllm-{next(self._request_ids)}"
        if state_import is None:
            async for output in self._outputs(prompt, params, req_id):
                yield output
            return
        self.attachment
        async with self.engine.submission(req_id, params.n, BackendImport.of(state_import), capture=False):
            async for output in self._outputs(prompt, params, req_id):
                yield output

    async def _outputs(
        self, prompt: AsyncPromptInput, params: SamplingParams, req_id: str
    ) -> AsyncIterator[RequestOutput]:
        finished = False
        try:
            async for output in self.engine.generate(prompt, params, req_id):
                finished = output.finished
                yield output
        finally:
            if not finished and not self._closed:
                await self.engine.abort(req_id)

    async def generate(
        self,
        prompt: AsyncPromptInput,
        sampling_params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        route: str = "",
        state_import: StateImport[torch.Tensor] | None = None,
    ) -> RequestOutput:
        """Run one asynchronous request to completion and return its final RequestOutput."""
        params = SamplingParams() if sampling_params is None else sampling_params.clone()
        params.output_kind = RequestOutputKind.FINAL_ONLY
        last: RequestOutput | None = None
        async for output in self.stream(prompt, params, request_id=request_id, route=route, state_import=state_import):
            last = output
        assert last is not None
        return last

    async def generate_completions(
        self,
        prompts: AsyncPromptInput | Sequence[AsyncPromptInput],
        sampling_params: SamplingParams,
        *,
        group_id: str,
        routes: tuple[str, ...] | None = None,
        completion_device: torch.device | None = None,
    ) -> CompletionInput:
        """Generate each prompt's samples and collect their final hidden rows in prompt order."""
        texts = [prompts] if isinstance(prompts, (str, Mapping)) else prompts
        for prompt in texts:
            validate_prompt(prompt)
        if not group_id or not texts:
            raise ValueError("provide non-empty prompts and a non-empty group_id")
        if routes is not None and len(routes) != len(texts):
            raise ValueError("provide one route per prompt")
        await self.start()
        async with asyncio.TaskGroup() as group:
            calls = [
                group.create_task(self._completion(prompt, sampling_params, group_id, route))
                for prompt, route in zip(texts, routes or ("",) * len(texts), strict=True)
            ]
        batches = [call.result() for call in calls]
        entries = tuple(entry for batch in batches for entry in batch.completions.entries)
        hidden = torch.cat([batch.hidden for batch in batches])
        return CompletionInput(CompletionBatch(entries), hidden.to(completion_device or torch.device("cpu")))

    async def _completion(
        self, prompt: AsyncPromptInput, params: SamplingParams, group_id: str, route: str
    ) -> CompletionInput:
        key = f"pllm-{next(self._request_ids)}"
        async with self.engine.submission(key, params.n, None, capture=True) as submission:
            output = await self.generate(prompt, params, request_id=key, route=route)
            decisions = None
            spec = None if self.backend_attachment is None else self.backend_attachment.spec.decision
            if spec is not None:
                command = BackendDecisions(
                    tuple(
                        DecisionRequest(
                            submission.identities[sample.index].request_id,
                            submission.requests[sample.index][0],
                            len(output.prompt_token_ids or ()),
                            len(sample.token_ids),
                        )
                        for sample in output.outputs
                    )
                )
                decisions = decision_outputs(
                    await self.command(BackendCommand.COLLECT_DECISIONS, encode_boundary(command)), command, spec
                )
                if len(decisions) != len(submission.requests):
                    raise ValueError("missing decision completion")
            replies = await self.command(
                BackendCommand.FINISH_COMPLETIONS, encode_boundary(BackendCompletions(submission.requests))
            )
            hidden = completion_hidden(replies)
            entries = tuple(
                Completion(
                    submission.identities[sample.index],
                    sample.index,
                    group_id,
                    tuple(sample.token_ids),
                    sample.text,
                    FinishReason(sample.finish_reason),
                    () if decisions is None else decisions[submission.identities[sample.index].request_id],
                )
                for sample in sorted(output.outputs, key=lambda sample: sample.index)
            )
            return CompletionInput(CompletionBatch(entries), hidden)

    async def import_state(self, state_import: StateImport[torch.Tensor], *, route: str = "") -> None:
        """Publish instance or route state while the engine is serving."""
        import_versions(
            await self.command(BackendCommand.IMPORT_STATE, encode_boundary(BackendImport.of(state_import, route)))
        )

    async def train_batch(self, batch: HostBatch[torch.Tensor]) -> TrainStep:
        """Run a host batch update and return its loss and parameter snapshots."""
        return train_result(await self.command(BackendCommand.TRAIN_BATCH, encode_boundary(BackendTrain.of(batch))))

    async def feed(self, name: str) -> Feed | FanoutFeed:
        """Claim the producer endpoint on each worker."""
        return unwrap_feeds(await self.command(BackendCommand.FEED, encode_boundary(name)))

    async def abort(self, request_id: str | Iterable[str]) -> None:
        """Cancel an in-flight request by ID."""
        await self.start()
        await self.engine.abort(request_id)

    async def command(self, command: BackendCommand, payload: str = "", *, timeout: float = 30.0) -> list[str]:
        """Send a workload command to every worker rank asynchronously."""
        await self.start()
        if command not in (BackendCommand.STAGE_COMPLETIONS, BackendCommand.FINISH_COMPLETIONS):
            self.attachment
        return await self.engine.collective_rpc("workload_command", timeout=timeout, args=(command.value, payload))

    async def diagnostics(self) -> StateDiagnostics:
        """Read exact workload health and vLLM KV capacity from workers."""
        state = agreed_worker_state(await self.command(BackendCommand.DIAGNOSTICS))
        return replace(state.diagnostics, eager_reason=self._eager_reason)

    async def trace_snapshots(self) -> tuple[TraceSnapshot, ...]:
        """Return every worker's trace in rank order."""
        return decode_traces(await self.command(BackendCommand.TRACE))

    async def trace_snapshot(self) -> TraceSnapshot:
        return (await self.trace_snapshots())[0]

    async def profile_tasks(self, tasks: tuple[TaskId, ...]) -> None:
        await self.command(BackendCommand.PROFILE, encode_boundary(tasks))

    async def select_trace(self, selection: TraceSelection) -> None:
        await self.command(BackendCommand.SELECT_TRACE, encode_boundary(selection))

    async def close(self) -> None:
        """Detach workload resources and shut down worker processes."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._started and self.backend_attachment is not None:
                # Async shutdown can have requests in flight. closing=True lets the worker drain them on detach.
                await self.engine.collective_rpc(
                    "workload_command", timeout=30.0, args=(BackendCommand.DETACH.value, encode_boundary(True))
                )
        finally:
            self.engine.shutdown()
            free_cuda_garbage()


_Part = TokensInput | MultiModalInput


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


_Result = TypeVar("_Result")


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
        self._submission: _Submission | None = None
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
        tail: Literal["drop"] = "drop",
    ) -> RebaseReceipt:
        """Replace the KV context and unconsumed tail with one validated pending anchor."""
        self.check_ready()
        if self._pending:
            raise RuntimeError("advance pending inputs before rebasing")
        if tail not in ("drop",):
            raise ValueError("rebase only supports tail='drop'")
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
    PROMOTED = auto()
    DISCARDED = auto()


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
            route_roots(await self.llm.command(BackendCommand.BEGIN_TRIAL, encode_boundary(command)))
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
        if self._state in (_TrialState.PROMOTING, _TrialState.PROMOTED):
            raise RuntimeError(f"cannot cancel a {self._state.name.lower()} trial")
        if not self.active or (self.busy and self._advance_task is None):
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
            self._state = _TrialState.LIVE
            self.failed = True
            raise

    async def promote(self) -> UnitBoundary:
        self.check_ready()
        boundary = self.history.boundary
        if boundary is None or boundary.sequence_id != self.sequence_id or self._pending:
            raise ValueError("advance the trial to a completed boundary before promotion")
        self._state = _TrialState.PROMOTING
        try:
            return await _settle(self._promote(boundary))
        finally:
            if self._state is _TrialState.PROMOTING:
                self._state = _TrialState.LIVE

    async def _promote(self, boundary: UnitBoundary) -> UnitBoundary:
        await self.stop_stream()
        if self.llm.backend_attachment is not None:
            route_roots(
                await self.llm.command(BackendCommand.PROMOTE_TRIAL, encode_boundary(BackendTrial(self.sequence_id)))
            )
        self.history.boundary = replace(boundary, sequence_id=self.parent.sequence_id)
        self.parent.history = self.history
        self.parent._cache_salt = self._cache_salt
        try:
            # Restart on the committed route. Its replay frontier skips every promoted writer.
            await self.parent.stop_stream()
        finally:
            self._finish(_TrialState.PROMOTED)
        return self.history.boundary


def _async_engine_args(
    config: ModelConfig,
    engine_options: dict[str, Any],
    *,
    cuda_graphs: bool,
) -> AsyncEngineArgs:
    kv_transfer = (
        None
        if config.kv_offload is None
        else KVTransferConfig(
            kv_connector=config.kv_offload.connector,
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": config.kv_offload.cpu_bytes,
                "blocks_per_chunk": 1,
                "offload_prompt_only": config.kv_offload.prompt_only,
            },
        )
    )
    return AsyncEngineArgs(
        **common_engine_kwargs(config, cuda_graphs=cuda_graphs),
        kv_transfer_config=kv_transfer,
        **engine_options,
    )


def create_async_llm(
    workload: Workload | None,
    config: ModelConfig,
    *,
    definition: str = "",
) -> AsyncVllmLlm:
    """Build an AsyncVllmLlm handle for continuous per-request serving."""
    config.uses_multiprocessing(async_engine=True)
    if workload is None:
        admit_parallel(config)
        requirements = None
        eager_reason = ""
        cuda_graphs = config.cuda_graphs is not False
        engine_options = SCHEDULED_WORKER_OPTIONS.copy()
        environment: dict[str, str] = {}
    else:
        requirements = workload.backend_requirements()
        eager_reason, engine_options, environment = workload_engine_setup(config, requirements)
        cuda_graphs = not eager_reason
    with engine_environment(config, environment, async_engine=True):
        engine_args = _async_engine_args(config, engine_options, cuda_graphs=cuda_graphs)
        vllm_config = engine_args.create_engine_config()
        engine = _WorkloadAsyncLLM.from_vllm_config(vllm_config, start_engine_loop=True)
    assert isinstance(engine, _WorkloadAsyncLLM)
    return AsyncVllmLlm(engine, config, requirements, definition, eager_reason)


def _parse_openai_args(
    model: str,
    *,
    host: str,
    port: int,
    served_model_name: str | None,
    api_key: str | None,
    chat_template: str | None,
    uvicorn_log_level: str,
) -> argparse.Namespace:
    cli_tokens = ["serve", model, "--host", host, "--port", str(port), "--uvicorn-log-level", uvicorn_log_level]
    if served_model_name is not None:
        cli_tokens.extend(["--served-model-name", served_model_name])
    if api_key is not None:
        cli_tokens.extend(["--api-key", api_key])
    if chat_template is not None:
        cli_tokens.extend(["--chat-template", chat_template])
    parser = FlexibleArgumentParser()
    ServeSubcommand().subparser_init(parser.add_subparsers())  # pyright: ignore[reportUnknownMemberType]
    args = parser.parse_args(cli_tokens)
    assert args is not None
    args.model = model
    return args


async def build_openai_app(
    llm: AsyncVllmLlm,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    served_model_name: str | None = None,
    api_key: str | None = None,
    chat_template: str | None = None,
    uvicorn_log_level: str = "info",
) -> tuple[FastAPI, AsyncExitStack]:
    """Build vLLM's OpenAI-compatible FastAPI application backed by `llm`."""
    await llm.start()
    args = _parse_openai_args(
        llm.engine.model_config.model,
        host=host,
        port=port,
        served_model_name=served_model_name,
        api_key=api_key,
        chat_template=chat_template,
        uvicorn_log_level=uvicorn_log_level,
    )
    supported_tasks = await llm.engine.get_supported_tasks()
    app = build_openai_server_app(args, supported_tasks, llm.engine.model_config)
    stack = AsyncExitStack()
    await init_openai_server_state(llm.engine, app.state, args, supported_tasks)
    app.state.server = UvicornServer(UvicornConfig(app, host=host, port=port, log_level=uvicorn_log_level))
    return app, stack


async def serve_openai_llm(
    llm: AsyncVllmLlm,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    served_model_name: str | None = None,
    api_key: str | None = None,
    chat_template: str | None = None,
    uvicorn_log_level: str = "info",
) -> None:
    """Start and serve an OpenAI-compatible HTTP endpoint for an initialized `AsyncVllmLlm`."""
    async with llm:
        app, stack = await build_openai_app(
            llm,
            host=host,
            port=port,
            served_model_name=served_model_name,
            api_key=api_key,
            chat_template=chat_template,
            uvicorn_log_level=uvicorn_log_level,
        )
        async with stack:
            server = UvicornServer(UvicornConfig(app, host=host, port=port, log_level=uvicorn_log_level))
            app.state.server = server
            await server.serve()


__all__ = [
    "AsyncVllmLlm",
    "PreparedMedia",
    "RebaseReceipt",
    "CompactReceipt",
    "SequenceCapacity",
    "UnitStats",
    "UnitBoundary",
    "ResumableSequence",
    "SpeculativeTrial",
    "build_openai_app",
    "create_async_llm",
    "serve_openai_llm",
]
