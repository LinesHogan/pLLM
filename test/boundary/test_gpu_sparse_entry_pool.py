"""Verify indirect entry ownership and width-one gated residual execution.

CPU paths are exact oracles; GPU arms exercise static-address graph replay and
asynchronous host accounting with the same payloads and reference counts.
"""

from __future__ import annotations

# Boundary tests inspect host shadows and construct isolated schedule fixtures.
# pyright: reportPrivateUsage=false
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import pllm
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType, TensorFieldSpec, TensorLayoutSpec
from pllm.execution.cuda_graph import conditional_graph_pool
from pllm.execution.declaration import Dimensions
from pllm.execution.model_sites import ResidualRewrite
from pllm.execution.ptts.page_bundle_planning import sparse_entry_capacity
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool, SparseWritePlan
from pllm.execution.residual_state import StepMemory
from pllm.execution.residual_state_schedule import StepMemorySchedule
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.workload_lowering import lower_workload
from pllm.kernels.sparse_entry import sparse_entry_gather, sparse_entry_materialize, sparse_entry_scatter
from pllm.workload import read_workload


def _prepare_step(pool: SparseEntryPool, src: list[int], dst: list[int], k: int) -> SparseWritePlan:
    return pool.prepare_step_into(pool.step_buffers(len(src), k), src, dst)


def _scatter(pool: SparseEntryPool, plan: SparseWritePlan, ids: torch.Tensor, values: torch.Tensor) -> None:
    sparse_entry_scatter(
        pool.entries,
        pool.entry_map,
        plan.buffers.sources,
        plan.buffers.destinations,
        ids,
        values,
        plan.buffers.new_eids,
        plan.buffers.out_replaced,
    )


def _live_slots(pool: SparseEntryPool) -> list[int]:
    pool.collect_completed(wait=True)
    return (pool._host_map >= 0).any(axis=1).nonzero()[0].tolist()


def _device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA hardware is required")
    return torch.device(name)


@pytest.mark.parametrize("in_place", [False, True])
def test_kernels_duplicates_and_sentinels(device_name: str, in_place: bool) -> None:
    device = _device(device_name)
    entries = torch.arange(24, dtype=torch.float32, device=device).reshape(12, 2)
    mapping = torch.tensor([[0, 1, 2], [-1, -1, -1], [3, 4, 5]], device=device)
    src = torch.tensor([0, 2], device=device)
    dst = torch.tensor([0 if in_place else 1, -1], device=device)
    ids = torch.tensor([[1, 1, -1], [0, 1, 2]], device=device)
    new = torch.tensor([[6, 7, 8], [9, 10, 11]], device=device)
    values = torch.tensor([[[40.0, 41.0], [50.0, 51.0], [60.0, 61.0]]] * 2, device=device)
    replaced = torch.empty_like(ids)
    before = entries.clone()
    sparse_entry_scatter(entries, mapping, src, dst, ids, values, new, replaced)
    assert torch.equal(replaced.cpu(), torch.tensor([[1, 6, -1], [-1, -1, -1]]))
    assert torch.equal(mapping[int(dst[0])].cpu(), torch.tensor([0, 7, 2]))
    assert torch.equal(entries[8:], before[8:])
    gathered = sparse_entry_gather(entries, mapping, dst, ids)
    assert torch.equal(gathered[0, 0], values[0, 1])
    assert torch.equal(gathered[0, 1], values[0, 1])
    assert torch.count_nonzero(gathered[0, 2]) == 0 and torch.count_nonzero(gathered[1]) == 0
    dense = sparse_entry_materialize(entries, mapping, dst)
    assert torch.equal(dense[0], torch.stack((before[0], values[0, 1], before[2])))
    assert torch.count_nonzero(dense[1]) == 0


def test_missing_entries_negative_new_ids_and_empty_grids(device_name: str) -> None:
    device = _device(device_name)
    entries = torch.zeros((2, 3), device=device)
    mapping = torch.full((2, 4), -1, device=device)
    src, dst = torch.tensor([-1], device=device), torch.tensor([1], device=device)
    ids, new = torch.tensor([[1, -1]], device=device), torch.tensor([[-1, 1]], device=device)
    replaced = torch.zeros_like(ids)
    sparse_entry_scatter(entries, mapping, src, dst, ids, torch.ones((1, 2, 3), device=device), new, replaced)
    assert torch.equal(replaced, torch.full_like(replaced, -1))
    assert torch.count_nonzero(sparse_entry_gather(entries, mapping, dst, ids)) == 0
    empty = torch.empty((0, 0), dtype=torch.int64, device=device)
    assert sparse_entry_gather(entries, mapping, dst[:0], empty).shape == (0, 0, 3)
    assert sparse_entry_materialize(entries, mapping, dst[:0]).shape == (0, 4, 3)
    sparse_entry_scatter(entries, mapping, src[:0], dst[:0], empty, entries.new_empty((0, 0, 3)), empty, empty.clone())


def test_custom_ops_fake_shapes() -> None:
    with FakeTensorMode():
        entries = torch.empty((12, 2, 3))
        mapping = torch.empty((4, 5), dtype=torch.int64)
        slots = torch.empty(2, dtype=torch.int64)
        ids = torch.empty((2, 3), dtype=torch.int64)
        values = sparse_entry_gather(entries, mapping, slots, ids)
        assert values.shape == (2, 3, 2, 3)
        assert sparse_entry_materialize(entries, mapping, slots).shape == (2, 5, 2, 3)
        assert sparse_entry_scatter(entries, mapping, slots, slots, ids, values, ids, ids.clone()) is None


@pytest.mark.parametrize("dim", [0, 1])
def test_pool_lifecycle_exact_conservation(device_name: str, dim: int) -> None:
    device = _device(device_name)
    shape = (4, 3) if dim == 0 else (3, 4)
    pool = SparseEntryPool(shape, dim, 5, 16, device=device)
    pool.init_zero_slots([0, 1])
    assert pool.live_entries == 1
    pool.init_zero_slots([2])
    assert pool.live_entries == 1
    ids = torch.tensor([[1, 1, -1], [0, -1, -1]], device=device)
    values = torch.arange(18, dtype=torch.float32, device=device).reshape(2, 3, 3)
    plan = _prepare_step(pool, [0, 1], [3, -1], 3)
    _scatter(pool, plan, ids, values)
    pool.commit_step(plan, ids, plan.buffers.out_replaced)
    # retire_slots(wait=True) fences only pending deltas that touch these slots.
    pool.retire_slots([0], wait=True)
    assert pool.live_entries == 2  # One shared zero plus the last duplicate.
    expected = torch.zeros((4, 3), device=device)
    expected[1] = values[0, 1]
    assert torch.equal(pool.materialize(torch.tensor([3], device=device))[0], expected.movedim(0, dim))
    assert (pool._host_map[3, [0, 2, 3]] == pool._host_map[1, [0, 2, 3]]).all()
    plan = _prepare_step(pool, [3], [4], 1)
    next_ids = torch.tensor([[2]], device=device)
    next_values = torch.full((1, 1, 3), 19.0, device=device)
    _scatter(pool, plan, next_ids, next_values)
    pool.commit_step(plan, next_ids, plan.buffers.out_replaced)
    pool.retire_slots([3], wait=True)
    assert pool.live_entries == 3
    expected[2] = 19
    assert torch.equal(pool.materialize(torch.tensor([4], device=device))[0], expected.movedim(0, dim))
    plan = _prepare_step(pool, [4], [4], 2)
    ids_in_place = torch.tensor([[1, -1]], device=device)
    _scatter(pool, plan, ids_in_place, torch.full((1, 2, 3), 23.0, device=device))
    pool.commit_step(plan, ids_in_place, plan.buffers.out_replaced)
    expected[1] = 23
    assert torch.equal(pool.materialize(torch.tensor([4], device=device))[0], expected.movedim(0, dim))
    pool.retire_slots([1, 2, 4], wait=True)
    assert pool.free_entries == 16 and pool.live_entries == 0
    pool.init_zero_slots([0])
    assert pool.live_entries == 1
    pool.retire_slots([0], wait=True)
    assert pool.free_entries == 16


@pytest.mark.parametrize("dim", [0, 1])
def test_dense_roundtrip_and_abort(device_name: str, dim: int) -> None:
    device = _device(device_name)
    dense = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    pool = SparseEntryPool((3, 4), dim, 3, 20, device=device)
    pool.init_dense_slot(0, dense)
    assert torch.equal(pool.materialize(torch.tensor([0], device=device))[0], dense)
    initial = pool.free_entries
    plan = _prepare_step(pool, [0, -1], [1, -1], 3)
    pool.abort_step(plan)
    assert pool.free_entries == initial
    with pytest.raises(ValueError, match="consumed"):
        pool.abort_step(plan)
    # Executed split-slot cancellation restores the old destination map.
    pool.init_zero_slots([1])
    plan = _prepare_step(pool, [0], [1], 2)
    _scatter(
        pool, plan, torch.tensor([[0, 0]], device=device), torch.ones((1, 2, *pool.entries.shape[1:]), device=device)
    )
    pool.abort_step(plan)
    assert torch.count_nonzero(pool.materialize(torch.tensor([1], device=device))) == 0
    plan = _prepare_step(pool, [0], [0], 1)
    pool.abort_step(plan)  # Aborting before an in-place scatter is safe.
    pool.retire_slots([0, 1], wait=True)
    assert pool.free_entries == 20


def test_capacity_pressure_and_replacing_live_destination(device_name: str) -> None:
    device = _device(device_name)
    pool = SparseEntryPool((4, 2), 0, 3, 4, device=device)
    pool.init_zero_slots([0, 1])
    for _ in range(8):
        plan = _prepare_step(pool, [0], [1], 3)
        ids = torch.tensor([[1, 1, -1]], device=device)
        _scatter(pool, plan, ids, torch.ones((1, 3, 2), device=device))
        pool.commit_step(plan, ids, plan.buffers.out_replaced)
        pool.retire_slots([1], wait=True)
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        _prepare_step(pool, [0], [1], 4)
    assert pool.live_entries == 1
    pool.retire_slots([0], wait=True)
    assert pool.free_entries == 4


def test_reject_conflicting_lanes_and_pending_release() -> None:
    pool = SparseEntryPool((4, 2), 0, 3, 10)
    pool.init_zero_slots([0, 1])
    with pytest.raises(AssertionError):
        _prepare_step(pool, [0, 0], [1, 1], 1)
    with pytest.raises(AssertionError):
        _prepare_step(pool, [0, 1], [1, 0], 1)
    plan = _prepare_step(pool, [0], [2], 1)
    with pytest.raises(RuntimeError, match="uncommitted"):
        pool.retire_slots([0], wait=True)
    pool.abort_step(plan)
    pool.retire_slots([0, 1], wait=True)
    assert pool.free_entries == 10


class _GatedResidual(pllm.Workload):
    memory = pllm.RequestState(fields={"state": pllm.Field((3,), torch.float32)}, dtype=torch.float32)

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        state: torch.Tensor = pllm.parameter("memory", "state"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        gate = x.sum() > 0
        return x + y + state, {"state": torch.where(gate, state.square() + y.squeeze(0), state)}


def _rewrite() -> tuple[ResidualRewrite, StepMemory]:
    binding = TensorDeclaration("generic", Dimensions(3, 16, layer_count=1))
    lower_workload(read_workload(_GatedResidual()), binding)
    (rewrite,) = binding.sites.rewrites
    assert isinstance(rewrite.memory, StepMemory)
    assert rewrite.memory.gated is not None
    return rewrite, rewrite.memory


def _schedule(device: torch.device, single_slot: bool) -> tuple[StepMemorySchedule, torch.Tensor]:
    rewrite, memory = _rewrite()
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    schedule._gated = memory.gated.for_device(device) if memory.gated is not None else None
    schedule.views = tuple(source.view for source in memory.carries)
    layout = TensorLayoutSpec("test", (TensorFieldSpec(LayoutFieldId(0), (3,), TensorDType.FLOAT32, 16),))
    schedule.storage = SlotPools(layout, (6,), device)
    schedule.pools = (schedule.storage.dense_pool(0),)
    initial = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], device=device)
    schedule.pools[0][:3].copy_(initial)
    schedule.pools[0][3:].fill_(-99)
    rows = [[0, 1, 2], [1, 1, 1], [0, 1, 2]]
    rows.append([0, 1, 2] if single_slot else [3, 4, 5])
    schedule.table = torch.tensor(rows, device=device)
    schedule.rows = torch.tensor([2, 0, 1], device=device)
    schedule._counts = (1, 1, 1)
    return schedule, initial


@pytest.mark.parametrize("gates", [(False, False, False), (True, True, True), (True, False, True)])
@pytest.mark.parametrize("single_slot", [False, True])
def test_schedule_gates_exact_outputs(gates: tuple[bool, ...], single_slot: bool) -> None:
    schedule, initial = _schedule(torch.device("cpu"), single_slot)
    memory = schedule.memory
    assert isinstance(memory, StepMemory) and memory.write_contract is not None
    gated = memory.gated
    assert gated is not None
    x = torch.tensor([[1.0 if gate else -1.0] * 3 for gate in gates])
    y = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    expected = torch.empty_like(x)
    terminal = initial.clone()
    for lane, row in enumerate(schedule.rows):
        expected[row], updates = _GatedResidual().step(x[row : row + 1], y[row : row + 1], initial[lane])
        terminal[lane] = updates["state"]
    calls: list[int] = []

    def heavy(*args: torch.Tensor) -> object:
        calls.append(1)
        return gated.heavy(*args)

    schedule._gated = replace(gated, heavy=heavy)
    actual = schedule(x, y, ())
    assert len(calls) == sum(gates)
    assert torch.equal(actual, expected)
    assert torch.equal(schedule.pools[0][:3] if single_slot else schedule.pools[0][3:], terminal)
    if not single_slot:
        assert torch.equal(schedule.pools[0][:3], initial)


def test_schedule_inactive_lane_masks_state_and_output() -> None:
    schedule, _ = _schedule(torch.device("cpu"), False)
    x, y = torch.ones((3, 3)), torch.ones((3, 3))
    written = torch.full_like(x, -77)
    schedule.bucket(schedule.table, torch.tensor([True, False, True]), 1, x, y, written, ())
    assert torch.equal(schedule.pools[0][4], torch.full((3,), -99.0))
    assert torch.equal(written[0], torch.full((3,), -77.0))


def test_gated_bucket_skips_unissued_lane_with_stale_indices() -> None:
    schedule, _ = _schedule(torch.device("cpu"), False)
    schedule.table[-1, 1] = -1
    schedule.table[2, 1] = 99
    schedule.rows[1] = 99
    x = torch.ones((3, 3))
    written = torch.full_like(x, -77)
    schedule.bucket(schedule.table, torch.ones(3, dtype=torch.bool), 1, x, x, written, ())
    torch.testing.assert_close(written[0], torch.full((3,), -77.0))
    torch.testing.assert_close(written[1:], x[1:] * 2 + schedule.pools[0][[2, 0]])


@pytest.mark.gpu
@pytest.mark.parametrize("in_place", [False, True])
def test_sparse_cuda_graph_replay_and_async_commit(in_place: bool) -> None:
    device = _device("cuda:0")
    pool = SparseEntryPool((4, 3), 0, 3, 16, device=device)
    pool.init_zero_slots([0])
    destination = 0 if in_place else 1
    plan = _prepare_step(pool, [0], [destination], 3)
    ids = torch.tensor([[1, 1, -1]], device=device)
    values = torch.arange(9, dtype=torch.float32, device=device).reshape(1, 3, 3)
    stream = torch.cuda.Stream(device=device)
    plan.buffers.destinations.fill_(-1)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        _scatter(pool, plan, ids, values)
        pool.gather(plan.buffers.destinations, ids)
        pool.materialize(plan.buffers.destinations)
    torch.cuda.current_stream(device).wait_stream(stream)
    plan.buffers.destinations.fill_(destination)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _scatter(pool, plan, ids, values)
        gathered = pool.gather(plan.buffers.destinations, ids)
        dense = pool.materialize(plan.buffers.destinations)
    # The same captured buffers serve fresh leases for every replay.
    for iteration in range(3):
        if iteration:
            fresh = _prepare_step(pool, [0], [destination], 3)
            plan.buffers.new_eids.copy_(fresh.buffers.new_eids)
        else:
            fresh = plan
        with patch.object(torch.cuda.Event, "synchronize", side_effect=AssertionError("hot-path host wait")):
            graph.replay()
            pool.commit_step(fresh, ids, plan.buffers.out_replaced)
        pool.retire_slots([destination], wait=True)
        if in_place:
            pool.init_zero_slots([0])
        assert pool.live_entries == 1
        assert torch.equal(gathered[0, :2].cpu(), values[0, 1].cpu().expand(2, 3))
        assert torch.equal(dense[0, 1].cpu(), values[0, 1].cpu())
    pool.retire_slots([0], wait=True)
    assert pool.free_entries == 16


@pytest.mark.gpu
def test_slot_pools_cuda_bounded_capacity_and_materialization() -> None:
    device = _device("cuda:0")
    layout = TensorLayoutSpec("test", (TensorFieldSpec(LayoutFieldId(0), (128, 3), TensorDType.FLOAT32, 16, 0),))
    storage = SlotPools(layout, (8,), device)
    pool = storage.sparse_entries[0]
    assert pool.entry_capacity == sparse_entry_capacity(8, 128)
    pool.init_zero_slots([0])
    expected = torch.arange(384, dtype=torch.float32, device=device).reshape(128, 3)
    pool.init_dense_slot(1, expected)
    storage.record_stream(torch.cuda.current_stream(device))
    with pytest.raises(ValueError, match="sparse step"):
        storage.dense_pool(0)
    dense = pool.materialize(torch.tensor([0, 1], device=device))
    assert storage.sparse_entries[0] is pool
    assert torch.equal(dense[1], expected)
    assert torch.count_nonzero(dense[0]) == 0


@pytest.mark.gpu
def test_schedule_cuda_conditional_graph(monkeypatch) -> None:
    from pllm.execution.gated_transition import execute_gated_transition

    device = _device("cuda:0")
    if not hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node"):
        pytest.skip("Torch conditional CUDA Graph API is required")
    schedule, initial = _schedule(device, False)
    x = torch.ones((3, 3), device=device)
    y = torch.ones_like(x)
    active = torch.ones(3, dtype=torch.bool, device=device)
    output = torch.empty_like(x)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        schedule.bucket(schedule.table, active, 1, x, y, output, ())
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    graph_pool = torch.cuda.graph_pool_handle()
    captured = []

    def retain_readouts(*args, **kwargs):
        outputs = execute_gated_transition(*args, **kwargs)
        captured.extend(outputs)
        return outputs

    monkeypatch.setattr("pllm.execution.residual_state_schedule.execute_gated_transition", retain_readouts)
    with conditional_graph_pool(graph_pool), torch.cuda.graph(graph, pool=graph_pool):
        schedule.bucket(schedule.table, active, 1, x, y, output, ())
    for gates in ((False, False, False), (True, False, True), (True, True, True)):
        x.copy_(torch.tensor([[1.0 if gate else -1.0] * 3 for gate in gates], device=device))
        graph.replay()
        expected = x + y + initial.index_select(0, torch.argsort(schedule.rows))
        assert torch.equal(output, expected)
        ordered = torch.tensor(gates, device=device).index_select(0, schedule.rows)
        assert torch.equal(schedule.pools[0][3:], torch.where(ordered[:, None], initial.square() + 1, initial))

    active[1] = False
    output.fill_(-99)
    schedule.pools[0][4].fill_(-99)
    graph.replay()
    torch.testing.assert_close(schedule.pools[0][4], torch.full_like(initial[1], -99))
    torch.testing.assert_close(output[schedule.rows[1]], torch.full_like(initial[1], -99))
    torch.testing.assert_close(captured[1], torch.zeros_like(captured[1]))


def test_zero_cache_recycling_and_zero_write_inheritance(device_name: str) -> None:
    device = _device(device_name)
    pool = SparseEntryPool((1, 2), 0, 3, 2, device=device)
    pool.init_zero_slots([0])
    for value in (7.0, 9.0):
        plan = _prepare_step(pool, [0], [0], 1)
        ids = torch.tensor([[0]], device=device)
        _scatter(pool, plan, ids, torch.full((1, 1, 2), value, device=device))
        pool.commit_step(plan, ids, plan.buffers.out_replaced)
    # The original zero ID now contains a nonzero payload after clock-hand reuse.
    pool.init_zero_slots([1])
    assert torch.count_nonzero(pool.materialize(torch.tensor([1], device=device))) == 0
    plan = _prepare_step(pool, [0], [2], 0)
    ids = torch.empty((1, 0), dtype=torch.int64, device=device)
    _scatter(pool, plan, ids, torch.empty((1, 0, 2), device=device))
    pool.commit_step(plan, ids, plan.buffers.out_replaced)
    pool.retire_slots([0], wait=True)
    assert torch.equal(pool.materialize(torch.tensor([2], device=device))[0], torch.full((1, 2), 9.0, device=device))
    pool.retire_slots([1, 2], wait=True)
    assert pool.free_entries == 2


def test_pending_unused_entries_are_reclaimed_under_pressure(device_name: str) -> None:
    device = _device(device_name)
    pool = SparseEntryPool((4, 2), 0, 2, 4, device=device)
    pool.init_zero_slots([0])
    for _ in range(8):
        plan = _prepare_step(pool, [0], [0], 3)
        ids = torch.full((1, 3), -1, dtype=torch.int64, device=device)
        _scatter(pool, plan, ids, torch.ones((1, 3, 2), device=device))
        pool.commit_step(plan, ids, plan.buffers.out_replaced)
    pool.retire_slots([0], wait=True)
    assert pool.free_entries == 4


def test_tiled_map_copy_and_padded_payload_stride(device_name: str) -> None:
    device = _device(device_name)
    # Both map and payload cross tile boundaries; rows have physical padding.
    entries = torch.arange(604 * 260, dtype=torch.float32, device=device).reshape(604, 260)[:, :257]
    mapping = torch.arange(600, device=device).reshape(2, 300)
    src, dst = torch.tensor([0], device=device), torch.tensor([1], device=device)
    ids = torch.tensor([[299, 0, 299]], device=device)
    new = torch.tensor([[600, 601, 602]], device=device)
    replaced = torch.empty_like(ids)
    values = torch.full((1, 3, 257), -4.0, device=device)
    sparse_entry_scatter(entries, mapping, src, dst, ids, values, new, replaced)
    assert torch.equal(replaced.cpu(), torch.tensor([[299, 0, 600]]))
    expected = entries[:300].clone()
    expected[0] = -4
    expected[299] = -4
    assert torch.equal(sparse_entry_materialize(entries, mapping, dst)[0], expected)


def test_gated_schedule_ptts_prepare_and_publication() -> None:
    from pllm.contracts.packed_rows import label_rows
    from pllm.contracts.request_identity import RequestIdentity
    from pllm.execution.step_input import StepInput
    from pllm.testing import backend_facts, compile_execution

    facts = backend_facts(3, layer_count=1, max_rows=8, pages=16, memory_bytes=1 << 20)
    workload = _GatedResidual()
    with compile_execution(workload, facts) as execution:
        identity = RequestIdentity("gated", 0, 0)
        execution.admit((identity,))
        (rewrite,) = execution.math.model_sites
        schedule = StepMemorySchedule(rewrite, execution.arena, 1, 8)
        state = torch.zeros(3)
        for step, enabled in enumerate((True, False, True)):
            rows = label_rows((identity,), [1], [1], [step], step)
            context = execution.start_step(StepInput(rows.row_batch, rows))
            execution.advance_to(context, "model.execute")
            schedule.prepare(rows.row_batch, context)
            x = torch.full((1, 3), 1.0 if enabled else -1.0)
            y = torch.full((1, 3), float(step + 1))
            expected, update = workload.step(x, y, state)
            state = update["state"]
            assert torch.equal(schedule(x, y, ()), expected)
            execution.advance_to(context, "next.prepare")
            execution.finish_step(context)
            (ref,) = execution.latest((identity,))
            assert torch.equal(execution.snapshot(ref)[0], state)


def test_sparse_entry_oob_index_parity_and_atomic_dense_init(device_name: str) -> None:
    device = _device(device_name)
    pool = SparseEntryPool((4, 3), 0, 2, 6, device=device)
    pool.init_zero_slots([0])
    plan = _prepare_step(pool, [0], [0], 3)
    ids = torch.tensor([[1, 4, -1]], device=device)
    values = torch.tensor([[[1.0, 2.0, 3.0], [9.0, 9.0, 9.0], [8.0, 8.0, 8.0]]], device=device)
    _scatter(pool, plan, ids, values)
    pool.commit_step(plan, ids, plan.buffers.out_replaced)
    gathered = pool.gather(torch.tensor([0], device=device), ids)
    torch.testing.assert_close(gathered[0, 0].cpu(), torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(gathered[0, 1].cpu(), torch.zeros(3))
    torch.testing.assert_close(gathered[0, 2].cpu(), torch.zeros(3))
    # Exhaust remaining capacity on slot 1, then verify a failing init_dense_slot leaves slot 0 intact.
    pool.init_dense_slot(1, torch.ones((4, 3), device=device))
    with pytest.raises(RuntimeError, match="sparse entry capacity exhausted"):
        pool.init_dense_slot(0, torch.full((4, 3), 5.0, device=device))
    materialized = pool.materialize(torch.tensor([0], device=device))[0].cpu()
    torch.testing.assert_close(materialized[1], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(materialized[0], torch.zeros(3))
    pool.retire_slots([0, 1], wait=True)
    assert pool.free_entries == 6


def test_sparse_dense_replacement_reconciles_pending_split_before_releasing(device_name: str) -> None:
    device = _device(device_name)
    pool = SparseEntryPool((4, 1), 0, 2, 4, device=device)
    original = torch.arange(1.0, 5.0, device=device).reshape(4, 1)
    pool.init_dense_slot(0, original)
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        pool.init_dense_slot(0, -original)
    torch.testing.assert_close(pool.materialize(torch.tensor([0], device=device))[0], original)
    plan = _prepare_step(pool, [0], [1], 0)
    ids = torch.empty((1, 0), dtype=torch.long, device=device)
    _scatter(pool, plan, ids, torch.empty((1, 0, 1), device=device))
    with patch.object(pool, "collect_completed", return_value=None):
        pool.commit_step(plan, ids, plan.buffers.out_replaced)
        with pytest.raises(RuntimeError, match="sparse entry capacity exhausted"):
            pool.init_dense_slot(0, 2 * original)
    torch.testing.assert_close(pool.materialize(torch.tensor([0], device=device))[0], original)
    torch.testing.assert_close(pool.materialize(torch.tensor([1], device=device))[0], original)
    pool.retire_slots([0, 1], wait=True)
    assert pool.free_entries == 4


@pytest.mark.gpu
def test_step_memory_dense_bucket_cuda_graph_capture() -> None:
    device = _device("cuda:0")

    class UngatedStepMemory(pllm.Workload):
        memory = pllm.RequestState({"carry": (3,)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, carry: torch.Tensor = pllm.parameter("memory", "carry")
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            next_carry = 0.5 * carry + y.squeeze(0)
            return x + y + next_carry, {"carry": next_carry}

    binding = TensorDeclaration("generic", Dimensions(3, 16, layer_count=1))
    lower_workload(read_workload(UngatedStepMemory()), binding)
    (rewrite,) = binding.sites.rewrites
    assert isinstance(rewrite.memory, StepMemory)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = rewrite.memory, rewrite
    schedule.views = tuple(source.view for source in rewrite.memory.carries)
    layout = TensorLayoutSpec("test", (TensorFieldSpec(LayoutFieldId(0), (3,), TensorDType.FLOAT32, 16),))
    schedule.storage = SlotPools(layout, (4,), device)
    schedule.pools = (schedule.storage.dense_pool(0),)
    schedule.pools[0][:2].zero_()
    schedule.table = torch.tensor([[0, 1], [1, 1], [0, 1], [2, 3]], device=device)
    schedule.rows = torch.tensor([0, 1], device=device)
    schedule._counts = (1, 1)
    x = torch.ones((2, 3), device=device)
    y = torch.full((2, 3), 2.0, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        schedule(x, y, ())
        schedule._counts = (2,)
        schedule.table[1].copy_(torch.tensor([2, 0], device=device))
        schedule(x, y, ())
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    graph_pool = torch.cuda.graph_pool_handle()
    with conditional_graph_pool(graph_pool), torch.cuda.graph(graph, stream=stream, pool=graph_pool):
        captured = schedule(x, y, ())

    for step, counts in enumerate(((0, 1), (1, 1), (1, 0)), start=1):
        schedule.table[1].copy_(torch.tensor(counts, device=device))
        schedule.pools[0][:2].fill_(2 * step)
        schedule.pools[0][2:].fill_(-99)
        captured.fill_(-88)
        x.fill_(step)
        y.fill_(step + 1)
        graph.replay()
        for lane, active in enumerate(counts):
            carry = 2 * step + 1
            torch.testing.assert_close(schedule.pools[0][2 + lane], torch.full_like(y[lane], carry if active else -99))
            torch.testing.assert_close(captured[lane], torch.full_like(x[lane], 4 * step + 2 if active else -88))


class _IndexedResidual(pllm.Workload):
    memory = pllm.RequestState(fields={"bank": pllm.Field((8, 3), torch.float32, sparse_dim=0)})

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ids = x[0, :1].long().remainder(8)
        values = bank.index_select(0, ids) + y
        return x + values, {"bank": bank.index_copy(0, ids, values)}


def test_zero_sparse_admission_uses_only_the_shared_entry():
    from pllm.contracts.request_identity import RequestIdentity
    from pllm.testing import backend_facts, compile_execution

    facts = backend_facts(3, device="cpu", layer_count=1, max_rows=2, pages=8, memory_bytes=1 << 20)
    with compile_execution(_IndexedResidual(), facts, None) as execution:
        pool = execution.arena.pools["memory"].sparse_entries[0]
        with (
            patch.object(pool, "materialize", side_effect=AssertionError("dense admission")),
            patch.object(torch, "count_nonzero", side_effect=AssertionError("device scalar read")),
        ):
            requests = (RequestIdentity("zero", 0, 0),)
            execution.admit(requests, None)
        assert pool.live_entries == 1
        execution.retire(requests, wait=True)
        assert pool.live_entries == 0


@pytest.mark.gpu
def test_sparse_step_memory_graph_through_publication_and_retirement() -> None:
    from pllm.contracts.packed_rows import label_rows
    from pllm.contracts.request_identity import RequestIdentity
    from pllm.execution.step_input import StepInput
    from pllm.testing import backend_facts, compile_execution

    device = _device("cuda:0")
    current = torch.cuda.current_stream(device)
    facts = backend_facts(3, device=str(device), layer_count=1, max_rows=2, pages=8, memory_bytes=1 << 20)
    workload = _IndexedResidual()
    requests = tuple(RequestIdentity(f"sparse-{lane}", 0, 0) for lane in range(2))
    states = {identity: torch.zeros(8, 3) for identity in requests}
    x, y = (torch.empty((2, 3), device=device) for _ in range(2))
    graph = torch.cuda.CUDAGraph()
    graph_pool = torch.cuda.graph_pool_handle()
    with compile_execution(workload, facts, current) as execution:
        execution.admit(requests, current)
        (rewrite,) = execution.math.model_sites
        schedule = StepMemorySchedule(rewrite, execution.arena, 2, 2)
        storage = execution.arena.pools["memory"]
        pool = storage.sparse_entries[0]
        captured = torch.empty_like(x)
        batches = (requests, requests[:1] * 2, requests, requests[1:], requests[:1] * 2, requests)
        computed = dict.fromkeys(requests, 0)
        for step, tokens in enumerate(batches):
            live = tuple(dict.fromkeys(tokens))
            counts = [tokens.count(identity) for identity in live]
            rows = label_rows(live, counts, [2] * len(live), [computed[identity] for identity in live], step)
            context = execution.start_step(StepInput(rows.row_batch, rows), current)
            execution.advance_to(context, "model.execute")
            schedule.prepare(rows.row_batch, context)
            assert storage.sparse_entries[0] is pool
            inputs = torch.arange(6, dtype=torch.float32).view(2, 3) + step % 2
            branches = torch.full_like(inputs, step + 1)
            x.copy_(inputs)
            y.copy_(branches)
            if step < 2:
                output = schedule(x, y, ())
            else:
                if step == 2:
                    with conditional_graph_pool(graph_pool), torch.cuda.graph(graph, pool=graph_pool):
                        captured = schedule(x, y, ())
                captured.fill_(-99)
                graph.replay()
                output = captured
            with patch.object(torch.cuda.Event, "synchronize", side_effect=AssertionError("commit waited for CUDA")):
                schedule.finish_step()
            execution.advance_to(context, "next.prepare")
            execution.finish_step(context, current)
            for lane, identity in enumerate(tokens):
                computed[identity] += 1
                expected, update = workload.step(inputs[lane : lane + 1], branches[lane : lane + 1], states[identity])
                states[identity] = update["bank"]
                torch.testing.assert_close(output[lane : lane + 1].cpu(), expected, rtol=0, atol=0)
            for identity in live:
                (ref,) = execution.latest((identity,))
                torch.testing.assert_close(execution.snapshot(ref, current)[0].cpu(), states[identity], rtol=0, atol=0)
                assert storage.sparse_entries[0] is pool
        execution.retire(requests, wait=True)
        execution.release_history()
        execution.arena.collect_completed(wait=True)
        current.synchronize()
        pool.collect_completed()
        assert storage.sparse_entries[0] is pool and pool.free_entries == pool.entry_capacity


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sparse_prefill_plan_funds_every_packed_row_write(device: str) -> None:
    from pllm.execution.ptts.page_bundle_planning import sparse_entry_bytes
    from pllm.testing import backend_facts

    class TwoWrites(_IndexedResidual):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            ids = x[0, :2].long().remainder(8)
            values = bank.index_select(0, ids) + y
            return x + values.sum(), {"bank": bank.index_copy(0, ids, values)}

    facts = backend_facts(3, device=device, layer_count=1, max_rows=513, memory_bytes=1 << 20)
    workload = TwoWrites()
    plan = workload.plan_backend(facts, workload.build(facts)).plan
    (provider,) = plan.states.plans
    field = plan.tensor_layout_request.layouts[0].layout.fields[0]
    assert plan.sparse_step_entries == (("memory", 0, 1026),)
    assert provider.reserved_bytes == sparse_entry_bytes(field, provider.page_capacities[0], 1026)


def test_sparse_prefill_reserves_shared_zero_and_all_step_leases() -> None:
    pool = SparseEntryPool((128, 128), 0, 2, sparse_entry_capacity(2, 128))
    pool.init_zero_slots([0])
    plan = pool.prepare_step_into(pool.step_buffers(512, 1), [0] + [1] * 511, [1] * 512, sequential=True)
    assert len(plan.allocated) == 512
    pool.abort_step(plan)
    pool.retire_slots([0], wait=True)
    assert pool.free_entries == pool.entry_capacity


def test_ptts_private_pages_share_entries_and_preserve_pinned_source() -> None:
    layout = TensorLayoutSpec("test", (TensorFieldSpec(LayoutFieldId(0), (128, 4), TensorDType.FLOAT32, 16, 0),))
    storage = SlotPools(layout, (2,), torch.device("cpu"))
    slots, _ = storage.allocate(0, 2, None)
    src, dst = torch.from_numpy(slots).split(1)
    pool = storage.sparse_entries[0]
    pool.init_dense_slot(int(src.item()), torch.ones(128, 4))
    storage.copy_from(0, None, src, dst)
    assert pool.live_entries == 128
    plan = _prepare_step(pool, [int(dst.item())], [int(dst.item())], 2)
    ids = torch.tensor([[3, 79]])
    _scatter(pool, plan, ids, torch.full((1, 2, 4), 9.0))
    pool.commit_step(plan, ids, plan.buffers.out_replaced)
    assert pool.live_entries == 130
    torch.testing.assert_close(pool.materialize(src)[0], torch.ones(128, 4))
    torch.testing.assert_close(pool.gather(dst, ids), torch.full((1, 2, 4), 9.0))
    storage.release(slots.reshape(-1, 1))
    assert pool.free_entries == pool.entry_capacity


def test_sparse_entry_arena_rejects_raw_writes(device_name: str) -> None:
    from pllm.testing import backend_facts, compile_execution

    device = _device(device_name)
    facts = backend_facts(3, device=str(device), layer_count=1, max_rows=2, pages=4, memory_bytes=1 << 20)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    with compile_execution(_IndexedResidual(), facts, stream) as execution:
        arena = execution.arena
        storage = arena.pools["memory"]
        pool = storage.sparse_entries[0]
        token = arena.prepare_admission(("memory",), stream)
        with pytest.raises(ValueError, match="initialize=True"):
            arena.writable_roots(token)
        with pytest.raises(ValueError, match="sparse step"):
            arena.write_field(token, 0, LayoutFieldId(0))
        assert storage.sparse_entries[0] is pool
        (root,) = arena.writable_roots(token, initialize=True)
        root[0].fill_(7)
        arena.publish(token)
        reader = arena.pin_exact(token.after_refs, stream)
        with pytest.raises(ValueError, match="sparse field"):
            arena.send_field(reader, token.after_refs[0], LayoutFieldId(0), Mock(), 0)
        arena.release_pin(reader)
        torch.testing.assert_close(pool.materialize(torch.tensor(_live_slots(pool), device=device))[0], root[0])
        arena.retire(token.after_refs)


def test_sparse_staging_rollback_and_reuse() -> None:
    pool = SparseEntryPool((3, 2), 0, 2, 8)
    start = torch.arange(6, dtype=torch.float32).view(3, 2)
    pool.init_dense_slot(0, start)
    buffers = pool.step_buffers(3, 1)
    free = pool.free_entries
    with pytest.raises(AssertionError):
        pool.init_dense_slot(0, torch.empty_like(start, device="meta"))
    with patch.object(torch.Tensor, "copy_", side_effect=torch.OutOfMemoryError("staging")):
        with pytest.raises(torch.OutOfMemoryError):
            pool.prepare_step_into(buffers, [0], [0])
    assert pool.free_entries == free
    with patch.object(pool, "_record", side_effect=torch.OutOfMemoryError("completion event")):
        with pytest.raises(torch.OutOfMemoryError):
            pool.init_zero_slots((0, 1))
        assert pool._zero_eid is None and pool._zero_holds == 0
        with pytest.raises(torch.OutOfMemoryError):
            pool.init_dense_slot(0, -start)
        with pytest.raises(torch.OutOfMemoryError):
            pool.prepare_step_into(buffers, [0], [0])
    torch.testing.assert_close(pool.materialize(torch.tensor([0]))[0], start)
    assert pool.free_entries == free
    for _ in range(2):
        plan = pool.prepare_step_into(buffers, [0], [0])
        assert plan.buffers.new_eids.data_ptr() == buffers.new_eids.data_ptr()
        ids = torch.tensor([[1], [-1], [-1]])
        _scatter(pool, plan, ids, torch.full((3, 1, 2), 93.0))
        pool.abort_step(plan)
        torch.testing.assert_close(pool.materialize(torch.tensor([0]))[0], start)
        assert pool.free_entries == free


def test_sparse_page_release_waits_for_last_holder() -> None:
    layout = TensorLayoutSpec("test", (TensorFieldSpec(LayoutFieldId(0), (3, 2), TensorDType.FLOAT32, 16, 0),))
    storage = SlotPools(layout, (2,), torch.device("cpu"))
    slots, _ = storage.allocate(0, 1, None)
    pool = storage.sparse_entries[0]
    pool.init_dense_slot(int(slots[0]), torch.full((3, 2), 9.0))
    storage.hold(slots.reshape(1, 1))
    storage.release(slots.reshape(1, 1))
    assert _live_slots(pool) == slots.tolist()
    with (
        patch.object(pool, "retire_slots", side_effect=RuntimeError("busy")),
        pytest.raises(RuntimeError, match="busy"),
    ):
        storage.release(slots.reshape(1, 1))
    assert storage.free_count(0) == 1
    assert _live_slots(pool) == slots.tolist()
    storage.reclaim(storage._events, None)
    assert storage.free_count(0) == 2
    assert _live_slots(pool) == []


def test_sparse_arena_reserves_only_entry_slab_and_maps(device_name: str) -> None:
    from pllm.testing import backend_facts, compile_execution

    device = _device(device_name)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    facts = backend_facts(3, device=str(device), layer_count=1, max_rows=2, pages=8, memory_bytes=1 << 20)
    with compile_execution(_IndexedResidual(), facts, stream) as execution:
        arena = execution.arena
        pools = arena.pools["memory"]
        usage = arena.usage()
        payload = pools.sparse_entries[0].entries.nbytes
        reserved_maps = pools.sparse_entries[0].entry_map.nbytes
        assert 0 not in pools.dense_slabs
        assert usage.reserved_sparse_payload_bytes == payload
        assert usage.reserved_sparse_map_bytes == reserved_maps
        assert usage.allocated_sparse_map_bytes == 0
        assert usage.reserved_bytes == payload + reserved_maps
        assert usage.reserved_padding_bytes == 0
        assert sum(size for _, _, size in arena.allocation_ranges) == payload + reserved_maps
        admission = arena.prepare_admission(("memory", "memory"), stream)
        with torch.cuda.stream(stream) if stream is not None else torch.no_grad():
            first, second = arena.writable_roots(admission, initialize=True)
            assert arena.usage().allocated_sparse_map_bytes == 2 * pools.sparse_entries[0].entry_map[0].nbytes
            first[0].index_copy_(0, torch.tensor([3], device=device), torch.full((1, 3), 7.0, device=device))
            assert second[0].count_nonzero() == 0
        assert arena.usage().allocated_sparse_map_bytes == 2 * pools.sparse_entries[0].entry_map[0].nbytes
        _, slots = arena.slot_matrix(admission, admission.after_refs)
        arena.publish(admission)
        dense = pools.sparse_entries[0].materialize(torch.as_tensor(slots[:, 0], device=device))
        torch.testing.assert_close(dense[0, 3], torch.full((3,), 7.0, device=device))
        assert dense[1].count_nonzero() == 0
        arena.retire(admission.after_refs)


def test_uncaptured_cuda_residual_batch_uses_static_lane_count() -> None:
    from pllm.execution.residual_state_schedule import _ResidualBatch

    rewrite, memory = _rewrite()
    from contextlib import nullcontext

    x = torch.ones((3, 1, 3))
    state = {"state": torch.ones(3, 3)}
    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch("pllm.execution.residual_state_schedule.device_branch", return_value=nullcontext()),
        patch.object(torch.Tensor, "nonzero", side_effect=AssertionError("blocking lane compaction")),
    ):
        batch = _ResidualBatch(rewrite, memory, state, x, x, {})
        batch.immediate(torch.tensor([1, 0, 1]))
    torch.testing.assert_close(batch.output[:, 0, 0], torch.tensor([3.0, 0.0, 3.0]))
