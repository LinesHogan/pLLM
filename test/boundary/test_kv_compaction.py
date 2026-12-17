"""CPU oracles for parked streaming KV selection and coordinate transfer."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from weakref import WeakSet

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange

import pllm
from pllm.backends.vllm import compat
from pllm.backends.vllm.admission import admit_architecture_requirements, admit_workload
from pllm.backends.vllm.kv_compact import (
    CompactionPlan,
    CompactRequest,
    PackedBlocks,
    PackRequest,
    pack_pages,
)
from pllm.backends.vllm.prefix_cache import WorkloadScheduler
from pllm.backends.vllm.runtime import BackendCommand
from pllm.backends.vllm.stream_positions import resume_positions, shifted_positions, suffix_features
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.contracts.kv_layout import KVLayout
from test.boundary.test_multimodal_admission import OMNI, _config
from test.boundary.test_resumable_sequence import _handle

mrv2 = pytest.mark.skipif(not compat.VLLM_035, reason="vLLM 0.35 scheduler and model state")


@pytest.mark.parametrize(
    "spans",
    [
        [],
        [(0, 16)],
        [(0, 3), (3, 16)],
        [(-1, 2)],
        [(3, 3)],
        [(4, 2)],
        [(2, 17)],
        [(3, 8), (6, 9)],
        [(9, 12), (2, 3)],
        [(False, 2)],
        [(1, 2.5)],
    ],
)
def test_invalid_selection(spans):
    with pytest.raises(ValueError, match="keep_spans"):
        CompactionPlan.build(16, spans, 16)


def test_plan_identity_and_whole_pages():
    plan = CompactionPlan.build(83, [(0, 8), (8, 16), (48, 64), (80, 83)], 16)
    assert plan.block_indices == (0, 3, 5)
    assert (plan.kept_tokens, plan.dropped_tokens, plan.copied_tokens) == (35, 48, 0)
    assert CompactionPlan.build(83, [(0, 29)], 16).copied_tokens == 0
    plan = CompactionPlan.build(83, [(0, 7), (7, 19), (48, 64), (68, 83)], 16)
    assert plan.block_indices == (0, 1, 2, 3)
    assert plan.copied_tokens == 31
    with pytest.raises(ValueError, match="block_size"):
        CompactionPlan.build(83, [(0, 29)], 0)


@pytest.mark.parametrize("size,kernel", [(16, 16), (64, 64), (64, 16)])
@pytest.mark.parametrize("aligned", [False, True])
def test_exact_paged_pack(size, kernel, aligned):
    old = 5 * size + 7
    spans = [(0, size), (3 * size, old)] if aligned else [(0, 9), (11, 2 * size + 3), (3 * size + 6, old)]
    plan = CompactionPlan.build(old, spans, size)
    table = [7, 3, 6, 1, 5, 0]
    retained = [table[i] for i in plan.block_indices]
    pages = torch.randn(9 * size // kernel, 3, 2, kernel, 12, generator=torch.Generator().manual_seed(12))
    original = pages.clone()
    pack_pages(pages.unbind(1), plan, table)

    def read(cache, blocks, indices):
        slots = torch.tensor(blocks)[indices // size] * size + indices % size
        return cache[slots // kernel, :, :, slots % kernel]

    expected = torch.cat([torch.arange(a, b) for a, b in spans])
    assert torch.equal(read(pages, retained, torch.arange(plan.kept_tokens)), read(original, table, expected))
    changed = (pages != original).any(dim=(1, 2, 4)).flatten().nonzero().flatten().sort().values
    targets = torch.arange(plan.kept_tokens - plan.copied_tokens, plan.kept_tokens)
    slots = torch.tensor(retained)[targets // size] * size + targets % size
    assert torch.equal(changed, slots.sort().values)
    with pytest.raises(ValueError, match="exclusive"):
        pack_pages(pages.unbind(1), plan, [1] * 6)


def _image(offset):
    return MultiModalFeatureSpec(
        data=None, modality="image", identifier="frame", mm_position=PlaceholderRange(offset, 4)
    )


def test_three_coordinates_multiple_media_turns():
    # A 2x2 image occupies four KV slots and advances the rotary cursor by two.
    relative = torch.tensor([[0, 1, 1, 1, 1, 3], [0, 1, 1, 2, 2, 3], [0, 1, 2, 1, 2, 3]])
    stream, physical, cursor, delta = 12, 12, 10, -2
    for removed in (4, 0, 7, 3):
        physical -= removed
        delta += removed
        features = [_image(0), _image(physical + 1)]
        assert suffix_features(features, physical) == [_image(1)]
        assert features[1].mm_position.offset == physical + 1
        positions, delta = resume_positions(relative, physical, delta)
        assert torch.equal(positions, relative + cursor)
        assert positions[:, 0].tolist() == [cursor] * 3
        slots = torch.tensor([physical, physical + 1, 8])
        rope = shifted_positions(
            slots, torch.tensor([1, 0]), torch.tensor([0, 2, 3]), torch.tensor([0, stream - physical])
        )
        assert rope.tolist() == [stream, stream + 1, 8]
        assert slots.tolist() == [physical, physical + 1, 8]
        physical += 8
        stream += 8
        cursor += 6
        assert physical + delta == cursor


class _Oracle(pllm.Workload):
    @pllm.custom_attention()
    def read(self, q, kv):
        return kv.attend(q)[0]


def test_omni_reads_only(monkeypatch):
    _config(monkeypatch, OMNI, None)
    requirements = _Oracle().backend_requirements()
    assert requirements.kv_layouts == (KVLayout(-1),)
    admit_architecture_requirements(OMNI, requirements)
    config = pllm.ModelConfig("fixture")
    assert "custom_attention" in admit_workload(config, requirements)
    for options in (dict(enable_prefix_caching=True), dict(kv_offload=pllm.KVOffload())):
        with pytest.raises(ValueError, match="prefix caching"):
            admit_workload(replace(config, **options), requirements)
    for layout in (KVLayout(0, keep="none"), KVLayout(0, keep="window", window=16), KVLayout(0, sink=True)):
        with pytest.raises(ValueError, match="KVLayout"):
            admit_architecture_requirements(OMNI, replace(requirements, kv_layouts=(KVLayout(-1), layout)))
    with pytest.raises(ValueError, match="read-only"):
        admit_architecture_requirements("MiniCPMO", requirements)


def test_sequence_lag_capacity_frontier_and_trials(monkeypatch):
    async def run():
        llm = _handle(monkeypatch)
        engine = llm.engine
        rpc = AsyncMock(side_effect=[encode_boundary(PackedBlocks(4, 2, 0)), encode_boundary(PackedBlocks(2, 1, 0))])
        engine.engine_core = SimpleNamespace(call_utility_async=rpc)
        async with llm.sequence(route="camera") as seq:
            await seq.append_tokens(list(range(63)))
            first = await seq.advance(max_new_tokens=2)
            capacity = seq.capacity
            assert capacity.committed_tokens == 64
            async with seq.begin_trial():
                with pytest.raises(RuntimeError, match="trial"):
                    await seq.compact(keep_spans=[(0, 16)])
            before = seq.begin_trial()
            with pytest.raises(ValueError, match="keep_spans"):
                await seq.compact(keep_spans=[(1, 65)])
            receipt = await seq.compact(keep_spans=[(0, 16), (48, 64)])
            assert isinstance(receipt, pllm.CompactReceipt)
            assert receipt.sequence_id == seq.sequence_id
            assert (receipt.kept_tokens, receipt.dropped_tokens, receipt.freed_blocks, receipt.copied_tokens) == (
                32,
                32,
                2,
                0,
            )
            assert seq.capacity.remaining_tokens == capacity.remaining_tokens + 32
            await seq.compact(keep_spans=[(0, 16)])
            assert seq.capacity.committed_tokens == 16 and seq.capacity.pending_tail == 1
            commands = [decode_boundary(call.args[1], CompactRequest) for call in rpc.await_args_list]
            assert [cmd.old_len for cmd in commands] == [64, 32]
            assert commands[0].request_id == commands[1].request_id
            with pytest.raises(RuntimeError, match="rebase"):
                seq.begin_trial()
            with pytest.raises(RuntimeError, match="rebase"):
                async with before:
                    pytest.fail("stale trial")
            second = await seq.advance(max_new_tokens=2)
            assert engine.prompts[-1]["prompt_token_ids"] == [first.pending_tail_token]
            assert second.committed_prefix == 66 and seq.capacity.committed_tokens == 18
            await seq.append_tokens([8, 9])
            with pytest.raises(RuntimeError, match="pending"):
                await seq.compact(keep_spans=[(0, 8)])
            third = await seq.advance(max_new_tokens=1)
            assert [unit.decisions[0].positions for unit in (first, second, third)] == [(62,), (64,), (68,)]
            assert engine.prompts[-1]["prompt_token_ids"] == [second.pending_tail_token, 8, 9]
            assert engine.commands.count(BackendCommand.SEQUENCE) == 1
            assert BackendCommand.RELEASE_ROUTE not in engine.commands
            assert (await seq.rebase(anchor=[1])).dropped_prefix_tokens == 21
            assert seq.capacity.context_generation == 1
            await seq.advance(max_new_tokens=1)
            async with seq.begin_trial():
                pass

    monkeypatch.setattr(compat, "VLLM_035", True)
    asyncio.run(run())


@pytest.mark.parametrize(
    "version,options,reason",
    [
        (False, {}, "0.35"),
        (True, {"enable_prefix_caching": True}, "prefix_caching"),
        (True, {"kv_offload": pllm.KVOffload()}, "offload"),
    ],
)
def test_compaction_rejected_before_rpc(monkeypatch, version, options, reason):
    async def run():
        llm = _handle(monkeypatch)
        llm._config = replace(llm._config, **options)
        async with llm.sequence(route="camera") as seq:
            with pytest.raises(ValueError, match=reason):
                await seq.compact(keep_spans=[(0, 1)])

    monkeypatch.setattr(compat, "VLLM_035", version)
    asyncio.run(run())


@pytest.fixture
def parked():
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.request import Request, RequestStatus

    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
    config = KVCacheConfig(12, [], [group])
    cache = KVCacheManager(config, 128, 16, 16, enable_caching=False)
    pool = cache.block_pool
    free = pool.get_num_free_blocks()
    params = SamplingParams(max_tokens=2)
    request = Request("req", list(range(63)), params, None, resumable=True, mm_features=[_image(12)])
    request.append_output_token_ids([63, 64])
    request.num_computed_tokens = 64
    request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    scheduler = WorkloadScheduler.__new__(WorkloadScheduler)
    scheduler.kv_cache_manager = cache
    scheduler.kv_cache_config = config
    scheduler.encoder_cache_manager = EncoderCacheManager(128)
    scheduler.vllm_config = SimpleNamespace(kv_transfer_config=None)
    scheduler.cache_config = SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto")
    scheduler.connector = None
    scheduler.parallel_config = SimpleNamespace(tensor_parallel_size=2)
    scheduler.queued_workload_tally = None
    scheduler.requests = {"req": request}
    scheduler._compacted = WeakSet()
    scheduler._pending_encoder_input_ids = {"req": {0}}
    (manager,) = cache.coordinator.single_type_managers
    blocks = manager.allocate_new_blocks("req", 64, 64)
    command = CompactRequest("req", 64, ((0, 16), (48, 64)))
    return scheduler, command, blocks, free


@mrv2
def test_scheduler_rejects_unsafe_compaction(parked, monkeypatch):
    from vllm.v1.request import RequestStatus

    scheduler, command, blocks, _ = parked
    pack = Mock()
    request = scheduler.requests["req"]
    for target, field, value, reason in (
        (scheduler.cache_config, "enable_prefix_caching", True, "prefix caching"),
        (scheduler.cache_config, "cache_dtype", "fp8", "cache_dtype"),
        (scheduler.vllm_config, "kv_transfer_config", Mock(), "offload"),
        (scheduler.kv_cache_config, "kv_cache_groups", [], "single full"),
        (scheduler.kv_cache_manager.coordinator, "single_type_managers", [Mock()], "single full"),
        (request, "status", RequestStatus.RUNNING, "parked"),
        (request, "num_computed_tokens", 65, "frontier"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, field, value)
            with pytest.raises((ValueError, RuntimeError), match=reason):
                scheduler.compact(command, pack)
    blocks[0].ref_cnt += 1
    with pytest.raises(ValueError, match="exclusive"):
        scheduler.compact(command, pack)
    pack.assert_not_called()


@mrv2
def test_scheduler_park_pack_reclaim_and_resume(parked):
    from vllm.v1.request import StreamingUpdate

    from pllm.backends.vllm.control import reported_call
    from pllm.backends.vllm.prefix_cache import _kv_utility

    scheduler, command, blocks, free = parked
    request = scheduler.requests["req"]
    cache = scheduler.kv_cache_manager
    (manager,) = cache.coordinator.single_type_managers
    pool = cache.block_pool
    with pytest.raises(RuntimeError, match="worker"):
        scheduler.compact(command, Mock(side_effect=RuntimeError("worker")))
    assert request.num_computed_tokens == 64

    def pack(method, args):
        assert method == "pack_kv"
        job = decode_boundary(args[0], PackRequest)
        assert pool.get_num_free_blocks() == free - 4
        assert job.block_ids == tuple(b.block_id for b in blocks)
        assert all(pool.is_block_writable(b) for b in blocks)

        return [reported_call(lambda: None)] * 2

    core = SimpleNamespace(scheduler=scheduler, collective_rpc=pack)
    result = _kv_utility(core, encode_boundary(command))
    assert decode_boundary(result, PackedBlocks) == PackedBlocks(4, 2, 0)
    assert decode_boundary(_kv_utility(core, ""), int) == free - 2
    assert pool.get_num_free_blocks() == free - 2
    assert manager.req_to_blocks["req"] == [blocks[0], blocks[3]]
    recycled = pool.get_new_blocks(2)
    assert {b.block_id for b in recycled} == {blocks[1].block_id, blocks[2].block_id}
    pool.free_blocks(recycled)
    scheduler.max_model_len, scheduler.hash_block_size = 128, 16
    scheduler.num_waiting_for_streaming_input = scheduler.num_sampled_tokens_per_step = 1
    scheduler.collect_stats = False
    update = StreamingUpdate([_image(1)], [64, 65, 66, 67, 68], 2, 0.0, request.sampling_params)
    assert scheduler._update_request_as_session(request, update)
    assert request.prompt_token_ids == list(range(16)) + list(range(48, 69))
    assert request.num_computed_tokens == 32 and request.mm_features == [_image(33)]
    cache.free(request)
    assert pool.get_num_free_blocks() == free


@mrv2
def test_thinker_positions_match_uncut_stream_on_slot_replacement():
    from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniThinkerForConditionalGeneration
    from vllm.multimodal.inputs import MultiModalFieldElem, MultiModalKwargsItem, MultiModalSharedField
    from vllm.v1.worker.gpu.mm.rope import RopeState
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from pllm.backends.vllm.stream_positions import StreamPositions

    cls = Qwen2_5OmniThinkerForConditionalGeneration
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
    grid = MultiModalFieldElem(data=torch.tensor([1, 4, 4]), field=MultiModalSharedField(batch_size=1))

    def image(start):
        return replace(_image(start), data=MultiModalKwargsItem({"image_grid_thw": grid}))

    rope = RopeState.__new__(RopeState)
    rope.num_dims = 3
    rope.prefill_delta = SimpleNamespace(np=np.zeros(2, dtype=np.int32))
    rope.prefill_positions = Mock()
    state = DefaultModelState.__new__(DefaultModelState)
    state.model, state.max_num_reqs, state.rope_state = model, 2, rope
    coords = StreamPositions(state)
    slot, physical, stream = 0, 8, 8
    full = [image(1)]
    _, rope.prefill_delta.np[slot] = model.get_mrope_input_positions([0] * stream, full)
    local = []
    for drops in ((2, 3), (), (5,), ()):
        for dropped in drops:
            coords.compact(slot, dropped)
            physical -= dropped
            local.clear()
        full.append(image(stream + 1))
        local.append(image(physical + 1))
        req = SimpleNamespace(
            req_id="r", num_computed_tokens=physical, prefill_token_ids=[0] * (physical + 6), mm_features=local
        )
        coords.before_add([req], {"r": slot})
        slot = 1 - slot
        state.add_request(slot, req)
        expected, _ = model.get_mrope_input_positions([0] * (stream + 6), full)
        rows = rope.prefill_positions.stage_write.call_args_list[-3:]
        for dim, call in enumerate(rows):
            row, start, values = call.args
            assert (row, start) == (slot * 3 + dim, physical)
            assert torch.equal(torch.from_numpy(values), expected[dim, stream:])
        assert physical + 6 + rope.get_prefill_delta(slot) == int(expected.max()) + 1
        assert physical + coords.stream_shift[slot] == stream
        stream += 8
        physical += 8


@mrv2
def test_1d_position_hooks_keep_slots_and_replay_frontier_separate():
    from pllm.backends.vllm.packed_rows import encode_mrv2_rows
    from pllm.backends.vllm.stream_positions import StreamPositions
    from pllm.contracts.packed_rows import RowLabeler
    from pllm.contracts.request_identity import RequestIdentity

    state = SimpleNamespace(
        max_num_reqs=2,
        max_num_tokens=4,
        device="cpu",
        rope_state=None,
        add_request=Mock(),
        get_mrope_position_delta=lambda _: None,
    )
    coords = StreamPositions(state)
    coords.compact(0, 20)
    coords.compact(0, 12)
    req = SimpleNamespace(req_id="a")
    coords.before_add([req], {"a": 0})
    state.add_request(1, req)
    state.add_request(0, SimpleNamespace(req_id="b"))
    batch = SimpleNamespace(
        idx_mapping_np=np.array([1, 0]),
        idx_mapping=torch.tensor([1, 0]),
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=3,
        num_tokens_after_padding=4,
        positions=torch.tensor([5, 6, 4, 0]),
        query_start_loc=torch.tensor([0, 2, 3]),
        num_scheduled_tokens=np.array([2, 1], dtype=np.int32),
        num_computed_tokens_np=np.array([5, 4], dtype=np.int32),
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
        cu_num_logits_np=np.arange(3),
        logits_indices=SimpleNamespace(ndim=1, device=torch.device("cuda"), numel=lambda: 2),
    )
    dummy = state.prepare_dummy_inputs(2, 4)["positions"]
    positions = state.prepare_inputs(batch, None)["positions"]
    assert positions.data_ptr() == dummy.data_ptr()
    assert positions.tolist() == [37, 38, 4, 0] and batch.positions.tolist() == [5, 6, 4, 0]
    labeler = RowLabeler()
    for name, slot, frontier in (("a", 1, 37), ("b", 0, 4)):
        labeler.admit(RequestIdentity(name, slot, 0), frontier)
        labeler.bind(name, slot, 2)
    rows = encode_mrv2_rows(
        batch,
        np.array([7, 5], dtype=np.int32),
        labeler,
        step_id=0,
        keep=True,
        stream_shift=coords.stream_shift[batch.idx_mapping_np],
    )
    assert rows.row_batch.token_offsets.tolist() == [37, 38, 4]
    assert not any(row.recomputed for row in rows.row_batch.rows)
    assert batch.num_computed_tokens_np.tolist() == [5, 4]


def test_cancelled_compaction_settles_before_reuse(monkeypatch):
    async def run():
        llm = _handle(monkeypatch)
        submitted, finish = asyncio.Event(), asyncio.Event()

        async def commit(method, payload):
            submitted.set()
            await finish.wait()
            return encode_boundary(PackedBlocks(2, 1, 0))

        llm.engine.engine_core = SimpleNamespace(call_utility_async=commit)
        async with llm.sequence(route="camera") as seq:
            await seq.append_tokens(list(range(32)))
            await seq.advance(max_new_tokens=1)
            pending = asyncio.create_task(seq.compact(keep_spans=[(0, 16)]))
            await submitted.wait()
            pending.cancel()
            with pytest.raises(RuntimeError, match="active"):
                await seq.advance(max_new_tokens=1)
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert seq.capacity.committed_tokens == 16
            assert (await seq.advance(max_new_tokens=1)).committed_prefix == 33

    monkeypatch.setattr(compat, "VLLM_035", True)
    asyncio.run(run())
