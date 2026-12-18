"""Streaming identity, per-unit delivery, and speculative state lifetimes on CPU."""

import asyncio
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.inputs import mm_input, tokens_input
from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.output_processor import OutputProcessor

import pllm
from pllm import testing
from pllm.backends.vllm import compat
from pllm.backends.vllm.control import BackendDecisions, DecisionBatch, control_key, reported_call
from pllm.backends.vllm.prefix_cache import CachePolicy, OnlineRequest, read_online
from pllm.backends.vllm.runtime import BackendCommand
from pllm.backends.vllm.serving import AsyncVllmLlm, SequenceCapacity
from pllm.contracts.backend_attachment import DecisionSpec
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.contracts.feedback import DecisionOutput
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.tensor_layout import TensorDType
from pllm.execution.step_driver import StepDriver
from test.boundary.test_online_admission import _StubWorkloadAsyncLLM
from test.boundary.test_route_branch import PARENT, RouteTraining

_STATS_OFF = {"collect_stats" if compat.VLLM_035 else "log_stats": False}


def test_version_gate(monkeypatch):
    assert compat.VLLM_RESUMABLE_CAPABLE == (compat.VLLM_MINOR >= (0, 32))
    monkeypatch.setattr(compat, "VLLM_RESUMABLE_CAPABLE", False)
    with pytest.raises(ValueError, match="0.32"):
        compat.admit_resumable("sequence")
    monkeypatch.setattr(compat, "VLLM_RESUMABLE_CAPABLE", True)
    compat.admit_resumable("sequence")


def test_streaming_control_applied_once_including_terminal():
    async def run():
        states = {}
        engine = _StubWorkloadAsyncLLM(
            Mock(
                spec=OutputProcessor,
                request_states=states,
                add_request=lambda request, *_: states.update({request.request_id: request}),
            )
        )
        policy = CachePolicy(3, False, "reuse")
        engine.bind_online_policy(policy=policy, sample_limit=None, requires_route=True, has_route_state=True)
        async with engine.submission("external", 1, None, capture=False) as submission:
            for i, resumable in enumerate((True, True, True, False)):
                request = Mock(
                    spec=EngineCoreRequest,
                    request_id="internal",
                    external_req_id="external",
                    resumable=resumable,
                    sampling_params=SamplingParams(extra_args={"pllm_route": "tenant"} if i == 0 else None),
                )
                engine.output_processor.add_request(request, None)
                assert CachePolicy.read(request.sampling_params) == policy
                assert read_online(request.sampling_params) == OnlineRequest("tenant", 0, 0)
                assert control_key(request.sampling_params) == (submission.requests[0][0] if i == 0 else "")
            assert not engine._pllm_stream_identities
            assert submission.identities == {0: RequestIdentity("internal", 0, 0, "tenant")}

    asyncio.run(run())


class _Stateless(pllm.Workload):
    @pllm.decision
    def choose(self, h=pllm.final_hidden()):
        return h.argmax(1).int()


def _driver(workload):
    facts = testing.backend_facts(
        4, (testing.final_hidden_binding(2),), layer_count=2, max_lineages=4, memory_bytes=1 << 20
    )
    deployment = workload.compile_backend(facts, pllm.ExecutionOptions(publish_lag=0))
    return StepDriver(deployment.execution, deployment.attachment)


def _replay(driver, identity):
    ids = np.array([driver.labeler.ids[identity.request_id]], dtype=np.int64)
    counts = [np.array([n], dtype=np.int32) for n in (6, 6, 0)]
    rows = driver.labeler.prepare(*counts, ids, 0, True).row_batch
    assert [row.recomputed for row in rows.rows] == [True] * 4 + [False] * 2
    assert rows.producer_rows(HiddenPhase.ALL).token_offsets.tolist() == [4, 5]


@pytest.mark.parametrize("action", ["discard", "promote", "release"])
@pytest.mark.parametrize("finished", [True, False])
def test_transaction_rebinds_frontier_and_releases_pages(action, finished):
    driver = _driver(RouteTraining())
    execution = driver.execution
    arena = execution.arena
    free = arena.usage().free_field_pages
    child = RequestIdentity("vllm-assigned", 103, 0, "private")
    try:
        driver.stage_online(PARENT)
        driver.schedule((), (), (PARENT.request_id,))
        (base,) = execution.latest((PARENT,))
        driver.begin_trial("test", "tenant", "private", 4, "control")
        with pytest.raises(RuntimeError, match="active requests"):
            driver.require_idle()
        with pytest.raises(ValueError, match="unique"):
            driver.begin_trial("test", "tenant", "other", 4, "other")
        with pytest.raises(ValueError, match="private route"):
            driver.stage_online(RequestIdentity("bad", 3, 0, "other"), import_key="control")
        driver.stage_online(child, import_key="control")
        driver.schedule((), (), (child.request_id,))
        _replay(driver, child)
        (shared,) = execution.latest((child,))
        assert arena.root(shared).pages == arena.root(base).pages
        step = testing.step_input((child,), {testing.final_hidden_binding(2): torch.ones(1, 4)}, step_id=0)
        execution.step(step)
        (updated,) = execution.latest((child,))
        assert updated.version_id == base.version_id + 1
        assert arena.root(updated).pages != arena.root(base).pages
        assert execution.latest((PARENT,)) == (base,)
        if finished:
            driver.schedule((child.request_id,), (), ())
        if action == "promote":
            assert driver.promote_trial("test") == 1
        elif action == "discard":
            driver.discard_trial("test")
        if action != "release":
            assert child.request_id not in driver.admitted
            driver.schedule((child.request_id,), (), ())
            assert execution.latest((PARENT,)) == ((updated if action == "promote" else base),)
            assert arena.active_states == 1
    finally:
        driver.finish_call()
        driver.release()
        driver.require_idle()
        assert arena.active_states == 0 and arena.usage().free_field_pages == free
        driver.close()


def test_trial_without_route_state_and_cancel_before_admission():
    driver = _driver(_Stateless())
    try:
        for routes in (("", "child"), ("parent", ""), ("parent", "parent")):
            with pytest.raises(ValueError, match="distinct"):
                driver.begin_trial("test", *routes, 4, "key")
        driver.preemption = "reset"
        with pytest.raises(ValueError, match="keep"):
            driver.begin_trial("test", "parent", "child", 4, "key")
        driver.preemption = "keep"
        for scheduled in (False, True):
            assert driver.begin_trial("test", "parent", "child", 4, "key") == 0
            child = RequestIdentity("child", 5, 0)
            driver.stage_online(child, import_key="key")
            if scheduled:
                driver.schedule((), (), ("child",))
                _replay(driver, child)
            driver.discard_trial("test")
            driver.require_idle()
            assert not driver._pending_frontiers
    finally:
        driver.finish_call()
        driver.release()
        driver.close()


class _StreamingEngine(_StubWorkloadAsyncLLM):
    def __init__(self):
        self.prompts = []
        self.commands = []
        self.closed = []
        self.missing = False
        super().__init__(Mock(spec=OutputProcessor, request_states={}, add_request=self.register))
        self.bind_online_policy(
            policy=CachePolicy(1, False, "isolate"), sample_limit=None, requires_route=True, has_route_state=True
        )

    def register(self, request, *args):
        self.output_processor.request_states[request.request_id] = request

    async def generate(self, stream, params, request_id):
        try:
            async for unit in stream:
                request = Mock(
                    spec=EngineCoreRequest,
                    request_id=request_id + "-v1",
                    external_req_id=request_id,
                    resumable=True,
                    sampling_params=unit.sampling_params,
                    prompt_token_ids=unit.prompt["prompt_token_ids"],
                )
                self.output_processor.add_request(request, None)
                self.prompts.append(unit.prompt)
                for index in range(unit.sampling_params.max_tokens):
                    yield SimpleNamespace(
                        outputs=[
                            SimpleNamespace(
                                token_ids=[10 + index],
                                text="a",
                                finish_reason="length" if index + 1 == unit.sampling_params.max_tokens else None,
                            )
                        ]
                    )
        finally:
            self.closed.append(request_id)

    async def collective_rpc(self, method, *, args, timeout):
        command, payload = args
        self.commands.append(command)
        if command == BackendCommand.COLLECT_DECISIONS:
            (req,) = decode_boundary(payload, BackendDecisions).requests
            output = DecisionOutput("token", (req.prompt_length - 1,), codes=(7,))
            entries = () if self.missing else ((req.request_id, req.generation, output),)
            return [reported_call(lambda: encode_boundary(DecisionBatch(entries)))]
        return [
            reported_call(lambda: 1 if command in (BackendCommand.BEGIN_TRIAL, BackendCommand.PROMOTE_TRIAL) else None)
        ]


def _handle(monkeypatch):
    monkeypatch.setattr(compat, "VLLM_RESUMABLE_CAPABLE", True)
    spec = DecisionSpec("token", TensorDType.INT32, 1, HiddenPhase.PREFILL, 2)
    attachment = SimpleNamespace(spec=SimpleNamespace(decision=spec))
    return AsyncVllmLlm(_StreamingEngine(), pllm.ModelConfig("fake"), backend_attachment=attachment, _started=True)


def test_unit_lag_media_offsets_discard_and_promotion(monkeypatch):
    async def run():
        llm = _handle(monkeypatch)
        async with llm.sequence(route="parent") as seq:
            await seq.append_tokens([1, 2])
            first = await seq.advance(max_new_tokens=2)
            assert first.text == "aa" and first.committed_prefix == 3 and first.pending_tail_token == 11
            assert first.decisions[0].positions == (1,)
            media = mm_input(
                [3, 4],
                MultiModalKwargsItems({"image": [None]}),
                {"image": ["hash"]},
                {"image": [PlaceholderRange(0, 2)]},
            )
            await seq.append_media(media)
            second = await seq.advance(max_new_tokens=1)
            assert second.committed_prefix == 6 and second.decisions[0].positions == (5,)
            assert llm.engine.prompts[-1]["prompt_token_ids"] == [11, 3, 4]
            assert llm.engine.prompts[-1]["mm_placeholders"]["image"][0].offset == 1
            async with seq.begin_trial(max_tokens=2) as trial:
                with pytest.raises(RuntimeError, match="trial"):
                    await seq.advance(max_new_tokens=1)
                with pytest.raises(RuntimeError, match="trial"):
                    seq.begin_trial()
                await trial.append_tokens([9])
                await trial.advance(max_new_tokens=2)
                with pytest.raises(ValueError, match="budget"):
                    await trial.advance(max_new_tokens=1)
            assert llm.engine.commands[-1] == BackendCommand.DISCARD_TRIAL
            assert seq.history.boundary == second
            async with seq.begin_trial() as trial:
                await trial.append_tokens([8])
                shadow = await trial.advance(max_new_tokens=2)
                assert llm.engine.prompts[-1]["prompt_token_ids"] == [1, 2, 10, 11, 3, 4, 10, 8]
                assert llm.engine.prompts[-1]["mm_placeholders"]["image"][0].offset == 4
                promoted = await trial.promote()
                assert promoted.committed_prefix == shadow.committed_prefix == 9
                assert promoted.sequence_id == first.sequence_id
                with pytest.raises(RuntimeError, match="promoted"):
                    await trial.cancel()
            last = await seq.advance(max_new_tokens=2)
            assert llm.engine.prompts[-1]["prompt_token_ids"] == [1, 2, 10, 11, 3, 4, 10, 8, 10, 11]
            assert last.committed_prefix == 11 and last.decisions[0].positions == (9,)
        assert len(llm.engine.closed) == 4 and not llm.engine._pllm_stream_identities

    asyncio.run(run())


def test_missing_decision_fails_closed(monkeypatch):
    async def run():
        llm = _handle(monkeypatch)
        llm.engine.missing = True
        async with llm.sequence(route="parent") as seq:
            await seq.append_tokens([1])
            with pytest.raises(ValueError, match="missing decision"):
                await seq.advance(max_new_tokens=1)
            with pytest.raises(RuntimeError, match="failed"):
                await seq.advance(max_new_tokens=1)

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["sequence", "promote", "discard"])
def test_session_retains_decisions_across_units_and_scheduler_retirement(mode):
    from pllm.backends.vllm.control import CONTROL_KEY, BackendBeginTrial, BackendSequence, DecisionRequest
    from pllm.backends.vllm.decisions import DecisionCollector
    from pllm.backends.vllm.session import VllmSession
    from pllm.execution.tensor_frame import DecisionRows

    driver = _driver(_Stateless())
    policy = CachePolicy(4, False, "isolate")
    spec = DecisionSpec("choose", TensorDType.INT32, 1, HiddenPhase.DECODE, 1)
    session = VllmSession.__new__(VllmSession)
    session.driver = driver
    session.decisions = DecisionCollector(spec, torch.device("cpu"))
    session.cache_envelope = encode_boundary(policy)
    session._frontiers, session._sequence_requests = {}, {}
    try:
        if mode == "sequence":
            session.sequence(BackendSequence("key", 4))
        else:
            session.begin_trial(BackendBeginTrial("test", "parent", "child", 4, "key"))
        params = policy.online_sampling(SamplingParams(extra_args={CONTROL_KEY: "key"}), OnlineRequest())
        request = SimpleNamespace(req_id="internal", sampling_params=params)
        schedule = SimpleNamespace(scheduled_new_reqs=[request], finished_req_ids=set(), preempted_req_ids=set())
        session.before_execute(schedule)
        identity = driver.admitted["internal"]
        _replay(driver, identity)
        for position in (6, 10):
            expected = testing.step_input((identity,), token_offset=position).rows.latest_decode_rows
            session.decisions.record(
                expected, DecisionRows((identity,), (position,), torch.tensor([position], dtype=torch.int32))
            )
            if position == 10:
                session.before_execute(
                    SimpleNamespace(scheduled_new_reqs=[], finished_req_ids={"internal"}, preempted_req_ids=set())
                )
            query = DecisionRequest("internal", "key", position, 2)
            assert session.collect_decisions((query,)).entries[0][2].codes == (position,)
        if mode == "sequence":
            session.sequence(BackendSequence("key", close=True))
        elif mode == "promote":
            session.promote_trial("test")
        else:
            session.discard_trial("test")
        with pytest.raises(ValueError, match="missing"):
            session.collect_decisions((query,))
        assert not session._frontiers and not session._sequence_requests
        driver.require_idle()
    finally:
        driver.finish_call()
        driver.release()
        driver.close()


@pytest.mark.parametrize("cancel_at", [BackendCommand.BEGIN_TRIAL, BackendCommand.PROMOTE_TRIAL])
def test_cancellation_waits_for_transaction_outcome(monkeypatch, cancel_at):
    async def run():
        llm = _handle(monkeypatch)
        entered, resume = asyncio.Event(), asyncio.Event()
        original = llm.engine.collective_rpc

        async def pause(method, *, args, timeout):
            if args[0] == cancel_at:
                entered.set()
                await resume.wait()
            return await original(method, args=args, timeout=timeout)

        monkeypatch.setattr(llm.engine, "collective_rpc", pause)
        async with llm.sequence(route="parent") as seq:
            await seq.append_tokens([1])
            await seq.advance(max_new_tokens=1)

            async def speculate():
                async with seq.begin_trial() as trial:
                    await trial.advance(max_new_tokens=2)
                    await trial.promote()

            task = asyncio.create_task(speculate())
            await entered.wait()
            task.cancel()
            resume.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert seq.trial is None
            after = await seq.advance(max_new_tokens=1)
            if cancel_at == BackendCommand.BEGIN_TRIAL:
                assert BackendCommand.DISCARD_TRIAL in llm.engine.commands
                assert after.committed_prefix == 2
            else:
                assert BackendCommand.DISCARD_TRIAL not in llm.engine.commands
                assert after.committed_prefix == 4

    asyncio.run(run())


def _stock_handle():
    """Use the upstream streaming reader, delta accumulator and abort path without a GPU."""
    from vllm.v1.engine import EngineCoreOutput, FinishReason

    processor = OutputProcessor(None, **_STATS_OFF)
    engine = _StubWorkloadAsyncLLM(processor)
    engine.log_requests = False
    engine.output_handler = asyncio.current_task()
    engine.model_config = SimpleNamespace(is_encoder_decoder=False, is_diffusion=False, get_vocab_size=lambda: 1000)
    engine.vllm_config = SimpleNamespace(
        is_mm_encoder_only=False,
        parallel_config=SimpleNamespace(enable_fault_tolerance=False),
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
    )
    engine.scheduler_config = SimpleNamespace(max_num_queued_reqs=None, max_num_queued_tokens=None)
    engine._supported_tasks = ("generate",)
    received = []
    child_started = asyncio.Event()
    internal_ids = iter(("parent", "child"))

    def process_inputs(request_id, prompt, params, resumable=False, **kwargs):
        return EngineCoreRequest(
            request_id=request_id,
            prompt_token_ids=prompt["prompt_token_ids"],
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            resumable=resumable,
        )

    def assign_id(request):
        request.external_req_id = request.request_id
        request.request_id = next(internal_ids)

    async def submit(request):
        if request.request_id == "child":
            processor.process_outputs([EngineCoreOutput("child", [17])])
            child_started.set()
            return
        received.append(tuple(request.prompt_token_ids))
        for token in range(request.sampling_params.max_tokens):
            reason = FinishReason.LENGTH if token + 1 == request.sampling_params.max_tokens else None
            processor.process_outputs([EngineCoreOutput(request.request_id, [token + 20], finish_reason=reason)])

    engine.input_processor = SimpleNamespace(process_inputs=process_inputs, assign_request_id=assign_id)
    engine.engine_core = SimpleNamespace(
        resources=SimpleNamespace(engine_dead=False), add_request_async=submit, abort_requests_async=AsyncMock()
    )
    return AsyncVllmLlm(engine, pllm.ModelConfig("fake"), _started=True), received, child_started


@pytest.mark.skipif(not compat.VLLM_RESUMABLE_CAPABLE, reason="requires native vLLM streaming")
def test_stock_async_generator_parks_and_aborts_one_engine_request():
    async def run():
        llm, received, _ = _stock_handle()
        async with llm.sequence(sampling_params=SamplingParams(detokenize=False)) as seq:
            await seq.append_tokens([5, 6])
            one = await seq.advance(max_new_tokens=3)
            assert one.token_ids == (20, 21, 22)
            assert llm.engine.output_processor.has_request("parent")
            await seq.append_tokens([9])
            two = await seq.advance(max_new_tokens=2)
            assert two.token_ids == (20, 21) and two.committed_prefix == 7
            assert received == [(5, 6), (22, 9)]
        assert not llm.engine.output_processor.has_request("parent")
        llm.engine.engine_core.abort_requests_async.assert_awaited_once_with(["parent"])

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.skipif(not compat.VLLM_RESUMABLE_CAPABLE, reason="requires native vLLM streaming")
def test_stock_async_generator_cancellation_aborts_only_the_child():
    async def run():
        llm, _, child_started = _stock_handle()
        processor = llm.engine.output_processor
        abort = llm.engine.engine_core.abort_requests_async
        async with llm.sequence(sampling_params=SamplingParams(detokenize=False)) as seq:
            await seq.append_tokens([5, 6])
            await seq.advance(max_new_tokens=2)
            async with seq.begin_trial() as trial:
                advance = asyncio.create_task(trial.advance(max_new_tokens=4))
                await child_started.wait()
                assert processor.has_request("child")
                await trial.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await advance
                abort.assert_awaited_once_with(["child"])
                assert processor.has_request("parent") and not processor.has_request("child")
            assert (await seq.advance(max_new_tokens=1)).token_ids == (20,)
        abort.assert_awaited_with(["parent"])
        assert abort.await_count == 2

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_reset_preemption_rejects_trial_and_replay_frontier():
    driver = _driver(RouteTraining())
    driver.preemption = "reset"
    try:
        with pytest.raises(ValueError, match="preemption='keep'"):
            driver.begin_trial("t0", "parent", "child", 0, "k0")
        with pytest.raises(ValueError, match="preemption='keep'"):
            driver.stage_online(RequestIdentity("r0", 0, 0, "parent"), frontier=4)
        with pytest.raises(ValueError, match="non-negative"):
            driver.stage_online(RequestIdentity("r1", 0, 0, "parent"), frontier=-1)
    finally:
        driver.close()


def test_stream_identity_map_cleans_up_on_mid_stream_abort_and_failed_registration():
    processor = OutputProcessor(None, **_STATS_OFF)
    engine = _StubWorkloadAsyncLLM(processor)
    policy = CachePolicy(3, False, "reuse")
    engine.bind_online_policy(policy=policy, sample_limit=None, requires_route=False, has_route_state=False)

    req_ok = EngineCoreRequest(
        request_id="stream-1",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=2, detokenize=False),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=True,
        external_req_id="ext-1",
    )
    processor.add_request(req_ok, None)
    assert "stream-1" in engine._pllm_stream_identities
    aborted = processor.abort_requests(["stream-1"], internal=True)
    assert aborted == ["stream-1"]
    assert not engine._pllm_stream_identities

    # Failing register_request must not leave a leaked entry in _pllm_stream_identities.
    class _FailingProcessor(OutputProcessor):
        def add_request(self, request, prompt, parent_req=None, request_index=0, queue=None):
            raise RuntimeError("boom")

    failing_processor = _FailingProcessor(None, **_STATS_OFF)
    failing_engine = _StubWorkloadAsyncLLM(failing_processor)
    failing_engine.bind_online_policy(policy=policy, sample_limit=None, requires_route=False, has_route_state=False)
    req_bad = EngineCoreRequest(
        request_id="stream-bad",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=2, detokenize=False),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=True,
        external_req_id="ext-bad",
    )
    with pytest.raises(RuntimeError, match="boom"):
        failing_processor.add_request(req_bad, None)
    assert not failing_engine._pllm_stream_identities


def test_trial_rejects_unisolated_mutable_state_scopes():
    class _RequestScopedWrite(pllm.Workload):
        mem = pllm.RequestState({"x": (4,)}, dtype=torch.float32)

        @pllm.write(state="mem", fields=("x",))
        def bump(
            self,
            h: torch.Tensor = pllm.final_hidden(),
            x: torch.Tensor = pllm.parameter("mem", "x"),
        ) -> tuple[torch.Tensor]:
            return (x + h.float(),)

        @pllm.decision
        def probe(self, x: torch.Tensor = pllm.parameter("mem", "x")) -> torch.Tensor:
            return x

    class _InstanceScopedWrite(pllm.Workload):
        shared = pllm.InstanceState({"x": (4,)}, dtype=torch.float32)

        @pllm.write(state="shared", fields=("x",))
        def bump(
            self,
            h: torch.Tensor = pllm.final_hidden(),
            x: torch.Tensor = pllm.parameter("shared", "x"),
        ) -> tuple[torch.Tensor]:
            return (x + h.float().mean(dim=0),)

        @pllm.decision
        def probe(self, h: torch.Tensor = pllm.final_hidden()) -> torch.Tensor:
            return h.float()

    class _RouteWithImportedHead(pllm.Workload):
        head = pllm.InstanceState({"w": (4,)}, dtype=torch.float32, init=pllm.Imported())
        mem = pllm.RequestState({"x": (4,)}, dtype=torch.float32, key_fields=("route",))

        @pllm.write(state="mem", fields=("x",))
        def bump(
            self,
            h: torch.Tensor = pllm.final_hidden(),
            w: torch.Tensor = pllm.parameter("head", "w"),
            x: torch.Tensor = pllm.parameter("mem", "x"),
        ) -> tuple[torch.Tensor]:
            return (x + h.float() + w,)

        @pllm.decision
        def probe(self, x: torch.Tensor = pllm.parameter("mem", "x")) -> torch.Tensor:
            return x

    for bad_workload, pattern in (
        (_RequestScopedWrite(), "route-keyed mutable RequestState"),
        (_InstanceScopedWrite(), "step-written InstanceState"),
    ):
        driver = _driver(bad_workload)
        try:
            with pytest.raises(ValueError, match=pattern):
                driver.begin_trial("t0", "parent", "child", 0, "k0")
        finally:
            driver.close()

    ok_driver = _driver(_RouteWithImportedHead())
    try:
        ok_driver.execution.admit((), ok_driver._stream())
        ok_driver.import_state(pllm.io.StateImport((torch.zeros(4),)))
        parent = RequestIdentity("p0", 0, 0, "parent")
        ok_driver.stage_online(parent)
        ok_driver.schedule((), (), (parent.request_id,))
        assert ok_driver.begin_trial("t0", "parent", "child", 0, "k0") == 1
        ok_driver.discard_trial("t0")
    finally:
        ok_driver.finish_call()
        ok_driver.release()
        ok_driver.close()


def test_begin_trial_rejects_unadvanced_pending_parent_inputs(monkeypatch):
    llm = _handle(monkeypatch)

    async def run():
        async with llm.sequence(route="tenant") as seq:
            await seq.append_tokens([1])
            await seq.advance(max_new_tokens=1)
            await seq.append_tokens([2])
            with pytest.raises(RuntimeError, match="advance pending inputs"):
                seq.begin_trial()
            await seq.advance(max_new_tokens=1)
            trial = seq.begin_trial()
            await seq.append_tokens([3])
            with pytest.raises(RuntimeError, match="advance pending inputs"):
                async with trial:
                    pass

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def _interleaved_media():
    return mm_input(
        [3, 4, 5, 6, 7, 8],
        MultiModalKwargsItems({"image": [None, None], "audio": [None]}),
        {"image": ["a", "b"], "audio": ["c"]},
        {"image": [PlaceholderRange(0, 2), PlaceholderRange(5, 1)], "audio": [PlaceholderRange(3, 2)]},
        cache_salt="shared",
    )


def test_prepare_overlaps_advance_and_accounts_only_new_positions(monkeypatch):
    async def run():
        llm = _handle(monkeypatch)
        engine = llm.engine
        engine.model_config = SimpleNamespace(is_encoder_decoder=False, get_vocab_size=lambda: 1000)
        engine.renderer = SimpleNamespace(render_cmpl_async=AsyncMock(return_value=[_interleaved_media()]))
        entered, resume = asyncio.Event(), asyncio.Event()
        rpc = engine.collective_rpc

        async def pause(method, *, args, timeout):
            if args[0] == BackendCommand.COLLECT_DECISIONS:
                entered.set()
                await resume.wait()
            return await rpc(method, args=args, timeout=timeout)

        monkeypatch.setattr(engine, "collective_rpc", pause)
        async with llm.sequence(route="tenant") as seq:
            await seq.append_tokens([1, 2])
            assert seq.capacity == SequenceCapacity(0, 0, 2, 510, 512, 0)
            task = asyncio.create_task(seq.advance(max_new_tokens=2))
            await entered.wait()
            prepared = await llm.prepare_media("frame")
            assert prepared.media_items == (("audio", 1), ("image", 2))
            assert prepared.media_positions == 5 and prepared.token_count == 6
            assert prepared.model_id == "fake" and prepared.prepare_ms >= 0 and prepared.cache_salt == "shared"
            with pytest.raises(RuntimeError, match="unit"):
                await seq.append_prepared(prepared)
            resume.set()
            first = await task
            assert first.stats.input_positions == 2 and first.stats.media_positions == 0
            assert first.stats.generated_tokens == 2 and first.stats.context_generation == 0
            assert 0 <= first.stats.first_token_ms <= first.stats.advance_ms
            await seq.append_prepared(prepared)
            assert seq.capacity == SequenceCapacity(3, 1, 6, 502, 512, 0)
            second = await seq.advance(max_new_tokens=1)
            assert second.stats.input_positions == second.prompt_tokens == 7
            assert second.stats.media_positions == 5 and second.stats.generated_tokens == 1
            assert engine.prompts[-1]["prompt_token_ids"] == [11, 3, 4, 5, 6, 7, 8]
            assert seq.capacity == SequenceCapacity(10, 1, 0, 501, 512, 0)
            engine.renderer.render_cmpl_async.assert_awaited_once_with([{"prompt": "frame"}], skip_mm_cache=True)
            async with seq.begin_trial() as trial:
                await trial.append_prepared(await llm.prepare_media(tokens_input([1])))
                shadow = await trial.advance(max_new_tokens=1)
                assert shadow.stats.media_positions == 0 and shadow.stats.input_positions == 2

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_invalid_anchor_or_append_preserves_the_live_context(monkeypatch):
    async def run():
        llm = _handle(monkeypatch)
        foreign = await _handle(monkeypatch).prepare_media(tokens_input([1]))
        mismatch = await llm.prepare_media(tokens_input([1], cache_salt="other"))
        too_large = await llm.prepare_media(tokens_input([1] * 512))
        media = _interleaved_media()
        prepared = await llm.prepare_media(media)
        media["prompt_token_ids"].clear()
        prepared.part["prompt_token_ids"].clear()
        async with llm.sequence(route="tenant") as seq:
            await seq.append_prepared(prepared)
            with pytest.raises(RuntimeError, match="advance pending"):
                await seq.rebase(anchor=[7])
            first = await seq.advance(max_new_tokens=2)
            before = seq.capacity
            for invalid, reason in ((foreign, "engine"), (mismatch, "cache salt"), (too_large, "max_model_len")):
                with pytest.raises(ValueError, match=reason):
                    await seq.append_prepared(invalid)
                with pytest.raises(ValueError, match=reason):
                    await seq.rebase(anchor=invalid, preserve_route_state=False)
            for anchor in ([], [False], [-1], [1000], [0] * 512, "", tokens_input([]), tokens_input([1000])):
                with pytest.raises(ValueError):
                    await seq.rebase(anchor=anchor, preserve_route_state=False)
            assert seq.capacity == before and not llm.engine.closed
            assert BackendCommand.RELEASE_ROUTE not in llm.engine.commands
            assert (await seq.advance(max_new_tokens=1)).committed_prefix == first.committed_prefix + 1
            assert llm.engine.prompts[-1]["prompt_token_ids"] == [11]
            receipt = await seq.rebase(anchor=prepared)
            assert receipt.anchor_tokens == 6 and receipt.context_generation == 1
            assert seq.capacity == SequenceCapacity(0, 0, 6, 506, 512, 1)
            unit = await seq.advance(max_new_tokens=1)
            assert unit.stats.context_generation == 1 and unit.stats.media_positions == 5
            assert unit.decisions[0].positions == (5,)
            async with seq.begin_trial() as trial:
                assert trial.capacity == seq.capacity
                assert (await trial.advance(max_new_tokens=1)).stats.context_generation == 1

    asyncio.run(run())


class _RouteEngine(_StreamingEngine):
    """Use actual worker commands, native row labeling and a CPU optimizer on each new stream."""

    def __init__(self, driver):
        from pllm.backends.vllm.session import VllmSession

        super().__init__()
        self.session = VllmSession.__new__(VllmSession)
        self.session.driver = driver
        self.session.decisions = None
        self.session.cache_envelope = encode_boundary(self.pllm_policy)
        self.session._frontiers, self.session._sequence_requests = {}, {}
        self.workload_runner = SimpleNamespace(require_session=lambda: self.session)

    async def collective_rpc(self, method, *, args, timeout):
        from pllm.worker import GPUWorker

        self.commands.append(args[0])
        return [GPUWorker.workload_command(self, *args)]

    def register(self, request, *args):
        from pllm.contracts.packed_hidden import HiddenRowBatch, HiddenRows
        from pllm.execution.step_input import StepInput

        super().register(request, *args)
        driver = self.session.driver
        key = request.request_id
        if key in driver.admitted:
            return
        new = SimpleNamespace(req_id=key, sampling_params=request.sampling_params)
        self.session.before_execute(
            SimpleNamespace(scheduled_new_reqs=[new], finished_req_ids=set(), preempted_req_ids=set())
        )
        # Execute the first decode position. A stale replay frontier would mask this row.
        length = len(request.prompt_token_ids)
        counts = [np.array([n], dtype=np.int32) for n in (1, length, length)]
        ids = np.array([driver.labeler.ids[key]], dtype=np.int64)
        sampler = driver.labeler.prepare(*counts, ids, len(self.prompts), True)
        rows = sampler.row_batch
        assert rows.producer_rows(HiddenPhase.ALL).token_offsets.tolist() == [length]
        tap = HiddenRows(testing.final_hidden_binding(2), torch.ones(1, 4), np.array([0], dtype=np.int64))
        driver.execution.step(StepInput(rows, sampler, HiddenRowBatch(rows, (tap,))))


@pytest.fixture
def route_llm(monkeypatch):
    monkeypatch.setattr(compat, "VLLM_RESUMABLE_CAPABLE", True)
    driver = _driver(RouteTraining())
    try:
        yield AsyncVllmLlm(
            _RouteEngine(driver), pllm.ModelConfig("fake"), backend_attachment=driver.attachment, _started=True
        )
    finally:
        driver.finish_call()
        driver.release()
        driver.close()


@pytest.mark.parametrize("preserve", [True, False])
def test_rebase_restarts_the_frontier_and_controls_route_lifetime(route_llm, preserve):
    async def run():
        llm = route_llm
        execution = llm.engine.session.driver.execution
        free = execution.arena.usage().free_field_pages
        async with llm.sequence(route=PARENT.route) as seq:
            await seq.append_tokens([1, 2, 3, 4])
            first = await seq.advance(max_new_tokens=2)
            (base,) = execution.latest((PARENT,))
            assert base.version_id == 1
            with pytest.raises(RuntimeError, match="admitted"):
                await llm.release_route(seq.route)
            receipt = await seq.rebase(anchor=tokens_input([9]), preserve_route_state=preserve)
            assert receipt.sequence_id == first.sequence_id and receipt.rebase_ms >= 0
            assert (receipt.previous_generation, receipt.context_generation) == (0, 1)
            assert receipt.dropped_prefix_tokens == first.committed_prefix == 5
            assert receipt.preserved_route_state is preserve and receipt.anchor_tokens == 1
            assert not seq.history.parts and seq.history.prefix == 0 and seq.history.tail is None
            assert not llm.engine.session._frontiers
            assert execution.arena.active_states == int(preserve)
            second = await seq.advance(max_new_tokens=2)
            assert llm.engine.prompts[-1]["prompt_token_ids"] == [9]
            assert second.committed_prefix == 2 and second.stats.context_generation == 1
            assert llm.engine.session._frontiers == {seq.control_key: 0}
            (updated,) = execution.latest((PARENT,))
            assert updated.version_id == (2 if preserve else 1)
            assert (updated.lineage_id == base.lineage_id) is preserve
        assert await llm.release_route(PARENT.route) == 1
        assert await llm.release_route(PARENT.route) == 0
        assert execution.arena.usage().free_field_pages == free

    asyncio.run(run())


def _pause_child(monkeypatch, engine):
    generating, discarding, acknowledge = asyncio.Event(), asyncio.Event(), asyncio.Event()
    generate, rpc = engine.generate, engine.collective_rpc

    async def pause_stream(*args):
        async with aclosing(generate(*args)) as stream:
            async for output in stream:
                yield output
                generating.set()
                await asyncio.Event().wait()

    async def pause_discard(method, *, args, timeout):
        if args[0] == BackendCommand.DISCARD_TRIAL:
            discarding.set()
            await asyncio.wait_for(acknowledge.wait(), timeout=5)
        return await rpc(method, args=args, timeout=timeout)

    monkeypatch.setattr(engine, "generate", pause_stream)
    monkeypatch.setattr(engine, "collective_rpc", pause_discard)
    return generating, discarding, acknowledge


def test_cancel_in_flight_awaits_discard_even_if_caller_cancelled(route_llm, monkeypatch):
    async def run():
        llm = route_llm
        engine = llm.engine
        driver = engine.session.driver
        arena = driver.execution.arena
        empty = arena.usage().free_field_pages
        async with llm.sequence(route=PARENT.route, release_route_on_exit=True) as seq:
            await seq.append_tokens([1, 2])
            first = await seq.advance(max_new_tokens=2)
            holders, free = driver.admitted.copy(), arena.usage().free_field_pages
            generating, discarding, acknowledge = _pause_child(monkeypatch, engine)
            async with seq.begin_trial() as trial:
                advance = asyncio.create_task(trial.advance(max_new_tokens=3))
                await generating.wait()
                assert len(driver.admitted) == 2 and arena.usage().free_field_pages < free
                cancel = asyncio.create_task(trial.cancel())
                await discarding.wait()
                cancel.cancel()
                await asyncio.sleep(0)
                cancel.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await advance
                with pytest.raises(RuntimeError, match="cancelling"):
                    await trial.promote()
                with pytest.raises(RuntimeError, match="cancelling"):
                    await trial.append_tokens([5])
                assert seq.trial is trial and not cancel.done()
                acknowledge.set()
                with pytest.raises(asyncio.CancelledError):
                    await cancel
                await trial.cancel()
                assert engine.commands.count(BackendCommand.DISCARD_TRIAL) == 1
                assert seq.trial is None and not seq.failed
                assert driver.admitted == holders and not driver._trials
                assert arena.usage().free_field_pages == free and arena.active_states == 1
                assert len(engine._pllm_stream_identities) == 1
                assert (await seq.advance(max_new_tokens=1)).committed_prefix == first.committed_prefix + 1
        driver.require_idle()
        assert not engine._pllm_stream_identities and not engine.session._frontiers
        assert arena.usage().free_field_pages == empty

    asyncio.run(asyncio.wait_for(run(), timeout=10))


def test_parked_cancel_retires_branch_even_if_stream_close_fails(route_llm, monkeypatch):
    async def run():
        llm = route_llm
        async with llm.sequence(route=PARENT.route, release_route_on_exit=True) as seq:
            await seq.append_tokens([4, 5])
            await seq.advance(max_new_tokens=2)
            async with seq.begin_trial() as trial:
                await trial.advance(max_new_tokens=2)
                stop = trial.stop_stream

                async def failing_close():
                    await stop()
                    raise RuntimeError("stream close failed")

                monkeypatch.setattr(trial, "stop_stream", failing_close)
                with pytest.raises(RuntimeError, match="stream close failed"):
                    await trial.cancel()
                await trial.cancel()
                assert llm.engine.commands.count(BackendCommand.DISCARD_TRIAL) == 1
                assert seq.trial is None and not seq.failed
                assert llm.engine.session.driver.execution.arena.active_states == 1
                assert (await seq.advance(max_new_tokens=1)).token_ids == (10,)

    asyncio.run(run())


def test_rebase_failure_poisons_sequence_without_mutating_history(route_llm, monkeypatch):
    async def run():
        llm = route_llm
        rpc = llm.engine.collective_rpc
        async with llm.sequence(route=PARENT.route, release_route_on_exit=True) as seq:
            await seq.append_tokens([1, 2])
            await seq.advance(max_new_tokens=2)
            before = seq.capacity

            async def fail_release(method, *, args, timeout):
                if args[0] == BackendCommand.RELEASE_ROUTE:
                    raise RuntimeError("release failed")
                return await rpc(method, args=args, timeout=timeout)

            monkeypatch.setattr(llm.engine, "collective_rpc", fail_release)
            with pytest.raises(RuntimeError, match="release failed"):
                await seq.rebase(anchor=[9], preserve_route_state=False)
            assert seq.failed and seq.capacity == before
            with pytest.raises(RuntimeError, match="failed"):
                await seq.advance(max_new_tokens=1)
            monkeypatch.setattr(llm.engine, "collective_rpc", rpc)

    asyncio.run(run())


def test_sequence_exit_preserves_body_exception_and_skips_route_release_on_failed_trial_cancel(route_llm, monkeypatch):
    async def run():
        llm = route_llm
        rpc = llm.engine.collective_rpc

        async def fail_release(method, *, args, timeout):
            if args[0] == BackendCommand.RELEASE_ROUTE:
                raise RuntimeError("cleanup boom")
            return await rpc(method, args=args, timeout=timeout)

        monkeypatch.setattr(llm.engine, "collective_rpc", fail_release)
        with pytest.raises(ValueError, match="body boom") as exc_info:
            async with llm.sequence(route=PARENT.route, release_route_on_exit=True) as seq:
                await seq.append_tokens([1, 2])
                await seq.advance(max_new_tokens=2)
                raise ValueError("body boom")
        assert any("cleanup boom" in note for note in getattr(exc_info.value, "__notes__", ()))
        monkeypatch.setattr(llm.engine, "collective_rpc", rpc)
        assert await llm.release_route(PARENT.route) == 1

        released = False

        async def fail_discard(method, *, args, timeout):
            nonlocal released
            if args[0] == BackendCommand.DISCARD_TRIAL:
                raise RuntimeError("discard boom")
            if args[0] == BackendCommand.RELEASE_ROUTE:
                released = True
            return await rpc(method, args=args, timeout=timeout)

        monkeypatch.setattr(llm.engine, "collective_rpc", fail_discard)
        with pytest.raises(RuntimeError, match="discard boom"):
            async with llm.sequence(route=PARENT.route, release_route_on_exit=True) as seq:
                await seq.append_tokens([1, 2])
                await seq.advance(max_new_tokens=2)
                trial = await seq.begin_trial().__aenter__()
                assert trial.active
        assert not released
        monkeypatch.setattr(llm.engine, "collective_rpc", rpc)
        await trial.cancel()
        assert await llm.release_route(PARENT.route) == 1

    asyncio.run(run())


def test_cancel_retires_branch_when_inflight_advance_raises(route_llm, monkeypatch):
    async def run():
        llm = route_llm
        engine = llm.engine
        entered = asyncio.Event()
        generate = engine.generate

        async def failing_stream(*args):
            async with aclosing(generate(*args)) as stream:
                async for output in stream:
                    yield output
                    entered.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        raise RuntimeError("advance boom")

        async with llm.sequence(route=PARENT.route, release_route_on_exit=True) as seq:
            await seq.append_tokens([1, 2])
            await seq.advance(max_new_tokens=2)
            monkeypatch.setattr(engine, "generate", failing_stream)
            async with seq.begin_trial() as trial:
                adv = asyncio.create_task(trial.advance(max_new_tokens=3))
                await entered.wait()
                # Cancel while in-flight; the cancelled generator raises RuntimeError on unwind,
                # and cancel() must still retire the worker branch instead of propagating it.
                await trial.cancel()
                with pytest.raises(RuntimeError, match="advance boom"):
                    await adv
                assert seq.trial is None and not seq.failed
                assert engine.commands.count(BackendCommand.DISCARD_TRIAL) == 1

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_stateless_rebase_preserve_false_skips_route_release(monkeypatch):
    async def run():
        llm = _handle(monkeypatch)
        llm.engine.bind_online_policy(
            policy=llm.engine.pllm_policy, sample_limit=None, requires_route=False, has_route_state=False
        )
        async with llm.sequence(route="tenant", release_route_on_exit=True) as seq:
            await seq.append_tokens([1, 2])
            await seq.advance(max_new_tokens=2)
            receipt = await seq.rebase(anchor=[7, 8], preserve_route_state=False)
            assert receipt.context_generation == 1 and receipt.anchor_tokens == 2
            assert BackendCommand.RELEASE_ROUTE not in llm.engine.commands
            unit = await seq.advance(max_new_tokens=1)
            assert unit.stats.context_generation == 1
        assert BackendCommand.RELEASE_ROUTE not in llm.engine.commands

    asyncio.run(run())


def test_uncertain_begin_and_promote_rpc_failures_poison_sequence(monkeypatch):
    """Ambiguous BEGIN or PROMOTE RPC outcomes must forbid resuming either trial or parent."""

    async def run():
        # 1. Clean all-rank rejection on BEGIN leaves parent reusable.
        llm = _handle(monkeypatch)
        base_rpc = llm.engine.collective_rpc
        clean_err = reported_call(lambda: (_ for _ in ()).throw(ValueError("static isolation rejected")))

        async def reject_all(method, *, args, timeout):
            if args[0] == BackendCommand.BEGIN_TRIAL:
                return [clean_err, clean_err]
            return await base_rpc(method, args=args, timeout=timeout)

        monkeypatch.setattr(llm.engine, "collective_rpc", reject_all)
        async with llm.sequence(route="r") as seq:
            await seq.append_tokens([1, 2])
            await seq.advance(max_new_tokens=2)
            with pytest.raises(ValueError, match="static isolation rejected"):
                async with seq.begin_trial():
                    pass
            assert not seq.failed and seq.trial is None
            assert (await seq.advance(max_new_tokens=1)).unit_id == 2

        # 2. Partial multi-rank failure on BEGIN (rank 0 forked, rank 1 errored) poisons parent.
        llm2 = _handle(monkeypatch)
        base_rpc2 = llm2.engine.collective_rpc
        ok_reply = reported_call(lambda: 1)

        async def partial_begin(method, *, args, timeout):
            if args[0] == BackendCommand.BEGIN_TRIAL:
                return [ok_reply, clean_err]
            return await base_rpc2(method, args=args, timeout=timeout)

        monkeypatch.setattr(llm2.engine, "collective_rpc", partial_begin)
        async with llm2.sequence(route="r") as seq:
            await seq.append_tokens([1, 2])
            await seq.advance(max_new_tokens=2)
            with pytest.raises(ValueError, match="static isolation rejected"):
                async with seq.begin_trial():
                    pass
            assert seq.failed
            with pytest.raises(RuntimeError, match="closed or failed"):
                await seq.advance(max_new_tokens=1)

        # 3. Transport TimeoutError after BEGIN dispatch poisons parent.
        llm3 = _handle(monkeypatch)
        base_rpc3 = llm3.engine.collective_rpc

        async def timeout_begin(method, *, args, timeout):
            if args[0] == BackendCommand.BEGIN_TRIAL:
                raise TimeoutError("begin ack lost")
            return await base_rpc3(method, args=args, timeout=timeout)

        monkeypatch.setattr(llm3.engine, "collective_rpc", timeout_begin)
        async with llm3.sequence(route="r") as seq:
            await seq.append_tokens([1, 2])
            await seq.advance(max_new_tokens=2)
            with pytest.raises(TimeoutError, match="begin ack lost"):
                async with seq.begin_trial():
                    pass
            assert seq.failed
            with pytest.raises(RuntimeError, match="closed or failed"):
                await seq.advance(max_new_tokens=1)

        # 4. Transport TimeoutError on PROMOTE poisons both trial (NOT reset to LIVE) and parent.
        llm4 = _handle(monkeypatch)
        base_rpc4 = llm4.engine.collective_rpc

        async def timeout_promote(method, *, args, timeout):
            if args[0] == BackendCommand.PROMOTE_TRIAL:
                raise TimeoutError("promote ack lost")
            return await base_rpc4(method, args=args, timeout=timeout)

        monkeypatch.setattr(llm4.engine, "collective_rpc", timeout_promote)
        async with llm4.sequence(route="r") as seq:
            await seq.append_tokens([1, 2])
            await seq.advance(max_new_tokens=2)
            async with seq.begin_trial() as trial:
                await trial.advance(max_new_tokens=1)
                with pytest.raises(TimeoutError, match="promote ack lost"):
                    await trial.promote()
                assert trial.failed and seq.failed
                with pytest.raises(RuntimeError, match="failed"):
                    await trial.advance(max_new_tokens=1)
                with pytest.raises(RuntimeError, match="failed"):
                    await trial.cancel()
            with pytest.raises(RuntimeError, match="closed or failed"):
                await seq.advance(max_new_tokens=1)

    asyncio.run(run())
