"""Sole-owner append, exact-pin forks, abort recovery and split-slot residual writes."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import pllm
from pllm import _core, testing
from pllm.config import ExecutionOptions
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.packed_rows import PackedRows, label_rows
from pllm.contracts.parameter_overlay import ParameterOverlayOperator, Projection, ProjectionOperands, ProjectionShape
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.semantic_graph import StateResource, TaskSymbol
from pllm.contracts.tensor_layout import LayoutFieldId
from pllm.contracts.tensor_policy import TensorPolicy
from pllm.contracts.visibility import VisibilitySource
from pllm.contracts.write_contract import INDEXED_SPARSE, OVERWRITE, PREFIX_APPEND, FieldWriteMode
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.overlay_batch import DecodeOverlay, OverlayBatch, OverlayTile
from pllm.execution.overlay_task import ChunkUpdate, OverlayTransition
from pllm.execution.ptts.page_bundle import PageBundleArena, PageWrite
from pllm.execution.ptts.request_state import RequestStateSelection, ResourceSelection
from pllm.execution.ptts.slot_pools import Slots
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.residual_state import StepMemory
from pllm.execution.residual_state_binding import merge_write_modes
from pllm.execution.residual_state_schedule import StepMemorySchedule
from pllm.execution.scan_execution import PreparedScan
from pllm.execution.state_execution import StateTaskContext
from pllm.execution.step_input import StepInput
from pllm.execution.tensor_program import TensorBatch, read_batch
from pllm.execution.trace import ExecutionTrace
from pllm.kernels.page_copy import append_tail, clear_tail
from test.dense_update import DenseUpdate, DenseUpdateConfig

EMPTY = np.empty(0, dtype=np.int64)
RESOURCE = StateResource("dense_fast_weights")
IDENTITY = RequestIdentity("append", 0, 0)
TAIL = LayoutFieldId(1)
LEN = LayoutFieldId(3)


def columns(refs: Slots) -> tuple[Slots, Slots, Slots, Slots]:
    return refs[0], refs[1], refs[2], refs[3]


def native(pinned: bool = True, capacity: int = 3) -> tuple[_core.PageLedger, _core.SlotLedger, Slots]:
    pool = _core.SlotLedger([capacity])
    ledger = _core.PageLedger([pool], np.array([[0, 1, 0]], dtype=np.int64), [[pinned]])
    operation, refs, _, _, _ = ledger.prepare_admission(np.array([0], dtype=np.int64), EMPTY)
    ledger.publish(operation, 0, EMPTY, False)
    return ledger, pool, refs


@pytest.mark.parametrize("abort", [False, True])
def test_native_reuse_preserves_generation_and_exact_refcounts(abort: bool) -> None:
    ledger, pool, refs = native(capacity=1)
    initial = ledger.inspect("live")[0]
    for _ in range(4):
        operation, after, copies, _, _ = ledger.prepare_transition(columns(refs), None, None, EMPTY, np.array([0]))
        _, _, src, dst = copies[0]
        np.testing.assert_array_equal(src, dst)
        np.testing.assert_array_equal(ledger.inspect("private")[0][3], initial[3])
        assert pool.free_count(0) == 0
        ledger.publish(operation, 0, EMPTY, abort)
        if not abort:
            refs = after
    # A single release must reclaim the sole remaining hold.
    ledger.retire(columns(refs))
    assert pool.free_count(0) == 1


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("abort", [False, True])
def test_reader_pin_forks_and_writer_only_history_pin_reuses(pinned: bool, abort: bool) -> None:
    ledger, pool, refs = native(pinned)
    pin, _ = ledger.pin_exact(columns(refs), 0)
    operation, after, copies, _, _ = ledger.prepare_transition(columns(refs), None, None, EMPTY, np.array([0]))
    _, _, src, dst = copies[0]
    assert bool(np.array_equal(src, dst)) == (not pinned)
    ledger.publish(operation, 0, EMPTY, abort)
    ledger.release_pin(pin, 0, False, 0, EMPTY)
    assert pool.free_count(0) == 2
    ledger.retire(columns(refs if abort else after))
    assert pool.free_count(0) == 3


def test_native_shared_hold_forks_and_default_stays_copy_on_write() -> None:
    ledger, pool, refs = native()
    slots = ledger.inspect("live")[0][2]
    pool.hold(slots)  # Same physical hold as another lineage; Rust tests cover the second table row.
    operation, _, copies, _, _ = ledger.prepare_transition(columns(refs), None, None, EMPTY, np.array([0]))
    assert not np.array_equal(copies[0][2], copies[0][3])
    ledger.publish(operation, 0, EMPTY, True)
    pool.release(slots, 0, EMPTY)
    operation, _, copies, _, _ = ledger.prepare_transition(columns(refs), None, None, EMPTY)
    assert not np.array_equal(copies[0][2], copies[0][3])
    ledger.publish(operation, 0, EMPTY, True)
    ledger.retire(columns(refs))
    assert pool.free_count(0) == 3


def step(weight: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return weight + y.T @ x, x @ weight.T


def arena_and_math() -> tuple[PageBundleArena, OverlayTransition]:
    target = Projection("down_proj", 0)
    workload = DenseUpdate(DenseUpdateConfig((target,), chunk_size=4, tokens="all"))
    facts = testing.backend_facts(3, pages=6, max_rows=8, memory_bytes=1 << 20, targets={target: (3, 2)})
    plan = workload.plan_backend(*workload.specialize(facts, ExecutionOptions())).plan
    arena = PageBundleArena(plan)
    chunk = ChunkUpdate(step, 4, ("weight", "x", "y"))
    buffers = ("delta", "_pending_rows_x", "_pending_rows_y", "_pending_length")
    math = OverlayTransition(
        buffers,
        (ProjectionShape(target, 3, 2),),
        (HiddenPhase.DECODE,),
        lambda x, state: x,
        chunk,
        {"weight": "delta", "x": "input", "y": "target", **{name: name for name in buffers[1:]}},
        VisibilitySource.post_sampler(0),
        TaskSymbol("append"),
        ParameterOverlayOperator.DENSE_ADD,
        RESOURCE,
        {},
        chunk,
    )
    return arena, math


def selection(refs: StateRefs, offset: int = 0) -> RequestStateSelection:
    rows = label_rows((IDENTITY,), [1], [1], [offset + 1], offset).row_batch
    return RequestStateSelection(
        PackedRows(rows, np.array([0], dtype=np.int64)),
        (ResourceSelection(RESOURCE, {}, refs, np.array([0], dtype=np.int64)),),
    )


class CPUStaging(PinnedStaging):
    """Exercise decode tables on CPU without allocating a CUDA staging ring."""

    def __init__(self, *, capacity: int = 0, slots: int = 0) -> None:
        self.host = np.zeros(capacity, dtype=np.int64)

    def take(self, size: int) -> Slots:
        self.host = np.zeros(size, dtype=np.int64)
        return self.host

    def copy_to(self, destination: torch.Tensor) -> None:
        destination.copy_(torch.tensor(self.host).reshape(destination.shape))


def cpu_decode(arena: PageBundleArena, math: OverlayTransition, requests: int) -> DecodeOverlay:
    pools = arena.pools[math.resource]
    with patch("pllm.execution.overlay_batch.PinnedStaging", CPUStaging):
        return DecodeOverlay(
            math, 0, pools.leased_tensors, {}, requests, TensorPolicy(), (), track_tail=pools.track_tail
        )


def write_batch(arena: PageBundleArena, write: PageWrite, selected: RequestStateSelection) -> TensorBatch:
    roots = arena.lazy_roots((write,), np.zeros(len(write.after_refs), dtype=np.int64), write.after_refs)
    return TensorBatch(
        selected,
        roots,
        write.after_refs,
        None,
        deferred=write.deferred,
        slot_matrix=roots.slot_matrix,
        unclaimed_field_slots=roots.unclaimed_field_slots,
        field_slots=roots.field_slots,
        tail_bounds=roots.tail_bounds,
    )


def prepare_decode(arena: PageBundleArena, decode: DecodeOverlay, write: PageWrite) -> None:
    batch = write_batch(arena, write, selection(write.after_refs))
    decode.reserve()
    decode.prepare(batch, (IDENTITY,), arena.write_generations(write, RESOURCE))


def test_decode_reuse_fork_and_abort_watermark_recovery() -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    decode = cpu_decode(arena, math, 1)
    pools = arena.pools[RESOURCE].leased_tensors
    original = arena.root(refs[0]).pages[TAIL]
    for length in range(2):
        write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
        prepare_decode(arena, decode, write)
        assert int(decode.table[TAIL, 0]) == int(decode.table[len(pools) + TAIL, 0]) == original.slot_id
        decode.append(TAIL, slice(0, 1), torch.full((1, 3), float(length + 1)), torch.tensor([length]))
        decode.pools[LEN][decode.table[len(decode.pools) + LEN, :1]] = length + 1
        refs = arena.publish(write).after_refs
        assert arena.root(refs[0]).pages[TAIL] == original
        assert decode.tail_bounds[TAIL].values[original.slot_id].tolist() == [original.generation, length + 1]
    expected = torch.tensor([[1.0] * 3, [2.0] * 3, [0.0] * 3, [0.0] * 3])
    torch.testing.assert_close(pools[TAIL][original.slot_id], expected)
    pin = arena.pin_exact(refs)
    write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    assert int(decode.table[TAIL, 0]) != int(decode.table[len(pools) + TAIL, 0])
    decode.append(TAIL, slice(0, 1), torch.full((1, 3), 9.0), torch.tensor([2]))
    torch.testing.assert_close(pools[TAIL][original.slot_id], expected)
    fork = int(decode.table[len(pools) + TAIL, 0])
    torch.testing.assert_close(pools[TAIL][fork, :2], expected[:2])
    arena.abort(write)
    arena.wait_release(arena.release_pin(pin))
    # Aborting a longer speculative suffix must not preserve its dirty watermark.
    write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    for length in (2, 3):
        decode.append(TAIL, slice(0, 1), torch.full((1, 3), 7.0), torch.tensor([length]))
    arena.abort(write)
    assert int(decode.tail_bounds[TAIL].values[original.slot_id, 0]) == -2
    write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    decode.append(TAIL, slice(0, 1), torch.full((1, 3), 5.0), torch.tensor([2]))
    pools[LEN][decode.table[len(pools) + LEN, 0]] = 3
    refs = arena.publish(write).after_refs
    assert decode.tail_bounds[TAIL].values[original.slot_id].tolist() == [original.generation, 3]
    torch.testing.assert_close(
        pools[TAIL][original.slot_id], torch.tensor([[1.0] * 3, [2.0] * 3, [5.0] * 3, [0.0] * 3])
    )
    arena.retire(refs)


def test_late_tail_tracking_only_distrusts_borrowed_slots() -> None:
    arena, _ = arena_and_math()
    write = arena.prepare_admission((RESOURCE, RESOURCE))
    _, slots = arena.slot_matrix(write, write.after_refs)
    gens = arena.write_generations(write, RESOURCE)[:, TAIL]
    escaped = arena.write_field(write, 0, TAIL)
    bounds = arena.track_tail(RESOURCE, TAIL)
    np.testing.assert_array_equal(bounds.generations(slots[:, TAIL], gens), [-1, gens[1]])
    escaped.fill_(1)
    arena.abort(write)


def test_eager_fill_skips_reused_copies_and_chunk_completion_needs_private_tail() -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    pools = arena.pools[RESOURCE]
    with patch.object(pools, "copy_from", wraps=pools.copy_from) as copy:
        write = arena.prepare_transition(refs, fields=((TAIL,),), in_place_fields=(TAIL,))
        assert copy.call_count == 0
    arena.abort(write)
    rows = label_rows((IDENTITY,), [1], [1], [1], 0).row_batch
    for offset in range(4):
        with patch.object(OverlayTransition, "chunk_offset", return_value=offset):
            fields = math.in_place_fields(rows, selection(refs))
        assert (TAIL in fields) == (offset < 3)
    arena.retire(refs)


@pytest.mark.parametrize("same_slot", [False, True])
def test_contiguous_append_avoids_prefix_cat_on_same_slot(same_slot: bool) -> None:
    chunk = ChunkUpdate(step, 4, ("weight", "x", "y"))
    values = {
        "weight": torch.ones(2, 3),
        "x": torch.full((1, 3), 2.0),
        "y": torch.full((1, 2), 3.0),
        "_pending_rows_x": torch.zeros(4, 3),
        "_pending_rows_y": torch.zeros(4, 2),
        "_pending_length": torch.tensor(0),
    }
    values["_pending_rows_x"][0].fill_(1)
    values["_pending_rows_y"][0].fill_(1)
    dest = values if same_slot else {name: torch.empty_like(value) for name, value in values.items()}
    with patch("torch.cat", wraps=torch.cat) as cat:
        result = chunk.contiguous(values, PreparedScan(step, 4), 1, dest)
    assert cat.call_count == (1 if same_slot else 3)
    torch.testing.assert_close(result.output, torch.full((1, 2), 6.0))
    torch.testing.assert_close(dest["_pending_rows_x"], torch.tensor([[1.0] * 3, [2.0] * 3, [0.0] * 3, [0.0] * 3]))


@pytest.mark.parametrize("destinations", [(1,), (0, -1, 2)])
def test_clear_tail_all_destination_lanes(destinations: tuple[int, ...]) -> None:
    pool = torch.ones(3, 4, 2)
    bounds = torch.tensor([[4, 3]] * 3)
    clear_tail(pool, bounds, torch.tensor(destinations))
    for slot in range(3):
        assert bool(torch.all(pool[slot] == (0 if slot in destinations else 1)))
        assert int(bounds[slot, 1]) == (0 if slot in destinations else 3)
        assert int(bounds[slot, 0]) == 4


@pytest.mark.parametrize("left,right,expected", [(1, 4, 4), (None, 4, None), (4, None, None)])
def test_sparse_mode_merge_keeps_axis_and_max_writes(left: int | None, right: int | None, expected: int | None) -> None:
    assert merge_write_modes(INDEXED_SPARSE(0, left), INDEXED_SPARSE(0, right)) == INDEXED_SPARSE(0, expected)
    assert merge_write_modes(INDEXED_SPARSE(0, left), INDEXED_SPARSE(1, right)) == OVERWRITE


class SparseTokenChunk(pllm.Workload):
    memory = pllm.RequestState(fields={"bank": pllm.Field((8, 3), torch.float32, sparse_dim=0)})

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return x + y, {"bank": bank.index_copy(0, torch.tensor([0], device=x.device), x)}

    @step.chunk_rule(chunk=2)
    def block(
        self, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return x + y, {"bank": bank.index_copy(0, torch.tensor([0, 1], device=x.device), x)}


def test_binding_merges_token_and_chunk_sparse_limits() -> None:
    with testing.compile_execution(
        SparseTokenChunk(), testing.backend_facts(3, layer_count=1, max_rows=8)
    ) as execution:
        memory = execution.math.model_sites[0].memory
        assert isinstance(memory, StepMemory) and memory.recurrence is not None
        assert memory.recurrence.write_contract.mode("bank") == INDEXED_SPARSE(0, 2)


class DenseCarry(pllm.Workload):
    memory = pllm.RequestState(fields={"value": (3,)})

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self, x: torch.Tensor, y: torch.Tensor, value: torch.Tensor = pllm.parameter("memory", "value")
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return x + value, {"value": value + y.sum(0)}


@pytest.mark.parametrize("mode", [OVERWRITE, PREFIX_APPEND(0, 3)])
def test_step_memory_reads_source_and_writes_destination_without_precopy(mode: FieldWriteMode) -> None:
    facts = testing.backend_facts(3, layer_count=1, max_rows=8, pages=6, memory_bytes=1 << 20)
    with testing.compile_execution(DenseCarry(), facts) as execution:
        execution.admit((IDENTITY,))
        (rewrite,) = execution.math.model_sites
        memory = rewrite.memory
        assert isinstance(memory, StepMemory) and memory.recurrence is not None
        # Both modes use the same full-result schedule; test its split-slot transport independently.
        contract = replace(memory.recurrence.write_contract, fields=(("value", mode),))
        rewrite = replace(
            rewrite, memory=replace(memory, recurrence=replace(memory.recurrence, write_contract=contract))
        )
        schedule = StepMemorySchedule(rewrite, execution.arena, 1, 8)
        rows = label_rows((IDENTITY,), [1], [1], [0], 0)
        pool = execution.arena.pools[memory.carry.resource]
        with patch.object(pool, "copy_from", wraps=pool.copy_from) as copy:
            context = execution.start_step(StepInput(rows.row_batch, rows))
            execution.advance_to(context, "model.execute")
            assert copy.call_count == 0
            write = context.pending_write(memory.carry.resource)
            assert write is not None and write.deferred is not None
            schedule.prepare(rows.row_batch, context)
            src, dst = int(schedule.table[2, 0]), int(schedule.table[3, 0])
            assert src != dst
            pool.tensors[0][dst].fill_(123)
            output = schedule(torch.ones(1, 3), torch.ones(1, 3), ())
            torch.testing.assert_close(output, torch.ones(1, 3))
            torch.testing.assert_close(pool.tensors[0][src], torch.zeros(3))
            torch.testing.assert_close(pool.tensors[0][dst], torch.ones(3))
            execution.advance_to(context, "next.prepare")
            execution.finish_step(context)
            assert copy.call_count == 0


@pytest.mark.parametrize("abort", [False, True])
def test_mixed_transition_copies_only_the_pinned_lane(abort: bool) -> None:
    arena, _ = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE, RESOURCE))).after_refs
    before = tuple(arena.root(ref).pages[TAIL] for ref in refs)
    pin = arena.pin_exact(refs.take((0,)))
    pools = arena.pools[RESOURCE]
    with patch.object(pools, "copy_from", wraps=pools.copy_from) as copy:
        write = arena.prepare_transition(refs, fields=((TAIL,), (TAIL,)), in_place_fields=(TAIL,))
    assert copy.call_count == 1
    assert copy.call_args.args[2].numel() == copy.call_args.args[3].numel() == 1
    _, slots = arena.slot_matrix(write, write.after_refs)
    assert slots[0, TAIL] != before[0].slot_id
    assert slots[1, TAIL] == before[1].slot_id
    if abort:
        arena.abort(write)
    else:
        refs = arena.publish(write).after_refs
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("destinations", [(1,), (0, -1, 2)])
def test_cuda_graph_clear_tail_all_destination_lanes(destinations: tuple[int, ...]) -> None:
    pool = torch.ones(3, 4, 2, device="cuda")
    bounds = torch.tensor([[4, 3]] * 3, device="cuda")
    slots = torch.tensor(destinations, device="cuda")
    clear_tail(pool, bounds, slots)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        clear_tail(pool, bounds, slots)
    pool.fill_(2)
    bounds[:, 1].fill_(3)
    graph.replay()
    expected = torch.full_like(pool, 2)
    expected_bounds = torch.tensor([[4, 3]] * 3, device="cuda")
    for slot in destinations:
        if slot >= 0:
            expected[slot].zero_()
            expected_bounds[slot, 1] = 0
    torch.testing.assert_close(pool, expected)
    torch.testing.assert_close(bounds, expected_bounds)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_cuda_graph_append_replays_reuse_and_fork_with_fixed_tables() -> None:
    pool = torch.zeros(2, 4, 3, device="cuda")
    bounds = torch.full((2, 2), -2, dtype=torch.long, device="cuda")
    rows = torch.ones(1, 3, device="cuda")
    sources = torch.zeros(1, dtype=torch.long, device="cuda")
    destinations = sources.clone()
    lengths = sources.clone()
    generations = sources.clone()
    sequence = sources.clone()
    last_write = torch.zeros(2, dtype=torch.long, device="cuda")
    append_tail(pool, rows, bounds, sources, destinations, lengths, generations, last_write, sequence)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        append_tail(pool, rows, bounds, sources, destinations, lengths, generations, last_write, sequence)
    for length in range(3):
        sequence.fill_(length + 1)
        lengths.fill_(length)
        rows.fill_(length + 1)
        graph.replay()
        assert last_write.tolist() == [length + 1, 0]
    expected = torch.tensor([[1.0] * 3, [2.0] * 3, [3.0] * 3, [0.0] * 3], device="cuda")
    torch.testing.assert_close(pool[0], expected)
    destinations.fill_(1)
    sequence.fill_(4)
    lengths.fill_(3)
    rows.fill_(4)
    graph.replay()
    assert last_write.tolist() == [3, 4]
    torch.testing.assert_close(pool[0], expected)
    torch.testing.assert_close(pool[1, :3], expected[:3])
    torch.testing.assert_close(pool[1, 3], torch.full((3,), 4.0, device="cuda"))


def test_serial_overlay_preserves_same_slot_tensor_identity() -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    fields = (TAIL, LayoutFieldId(2), LEN)
    write = arena.prepare_transition(refs, fields=(fields,), copy_fields="defer", in_place_fields=fields[:2])
    batch = write_batch(arena, write, selection(write.after_refs))
    operand = append_operand(math)
    with patch.object(OverlayTransition, "chunk_offset", return_value=1), patch("torch.cat", wraps=torch.cat) as cat:
        OverlayBatch(math).run((operand,), 0, (0,), batch)
    assert cat.call_count == 1  # Only the output concatenation, with no tail-prefix concatenations.
    arena.abort(write)
    arena.retire(refs)


def test_in_place_write_blocks_late_pin_and_abort_restores_exact_snapshot() -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    decode = cpu_decode(arena, math, 1)
    pools = arena.pools[RESOURCE].leased_tensors
    for length in range(2):
        write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
        prepare_decode(arena, decode, write)
        decode.append(TAIL, slice(0, 1), torch.full((1, 3), float(length + 1)), torch.tensor([length]))
        decode.pools[LEN][decode.table[len(decode.pools) + LEN, :1]] = length + 1
        refs = arena.publish(write).after_refs
    expected = torch.tensor([[1.0] * 3, [2.0] * 3, [0.0] * 3, [0.0] * 3])
    write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    with pytest.raises(RuntimeError, match="in-place write"):
        arena.pin_exact(refs)
    decode.append(TAIL, slice(0, 1), torch.full((1, 3), 9.0), torch.tensor([2]))
    arena.abort(write)
    pin = arena.pin_exact(refs)
    try:
        torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], expected)
    finally:
        arena.wait_release(arena.release_pin(pin))
    # Aborting a prepared decode BEFORE append must preserve the committed prefix.
    write_unused = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write_unused)
    arena.abort(write_unused)
    pin = arena.pin_exact(refs)
    try:
        torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], expected)
    finally:
        arena.wait_release(arena.release_pin(pin))
    # Aborting a serial in-place append must also restore the committed prefix.
    fields = (TAIL, LayoutFieldId(2), LEN)
    write_serial = arena.prepare_transition(refs, fields=(fields,), copy_fields="defer", in_place_fields=fields[:2])
    serial_batch = write_batch(arena, write_serial, selection(write_serial.after_refs))
    serial_operand = ProjectionOperands(
        IDENTITY,
        math.targets[0],
        HiddenPhase.DECODE,
        torch.full((1, 3), 8.0),
        torch.ones(1, 2),
        torch.zeros(2, 3),
        torch.tensor(False),
        embedding=torch.empty(0, 0),
    )
    with patch.object(OverlayTransition, "chunk_offset", return_value=6):
        OverlayBatch(math).run((serial_operand,), 0, (0,), serial_batch)
    arena.abort(write_serial)
    pin = arena.pin_exact(refs)
    try:
        torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], expected)
    finally:
        arena.wait_release(arena.release_pin(pin))
    # The owner can release the pin even after its exact-read access was revoked.
    owner_pin = arena.pin_exact(refs)
    try:
        torch.testing.assert_close(arena.borrow_field(owner_pin, refs[0], TAIL), expected)
        write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,), owner_pin=owner_pin)
        prepare_decode(arena, decode, write)
        decode.append(TAIL, slice(0, 1), torch.full((1, 3), 19.0), torch.tensor([2]))
        pools[LEN][decode.table[len(pools) + LEN, 0]] = 3
        with pytest.raises(RuntimeError, match="in-place write"):
            arena.snapshot(owner_pin, refs[0])
        with pytest.raises(RuntimeError, match="in-place write"):
            arena.borrow_field(owner_pin, refs[0], TAIL)
        next_refs = arena.publish(write).after_refs
        with pytest.raises(RuntimeError, match="reused in place"):
            arena.snapshot(owner_pin, refs[0])
        with pytest.raises(RuntimeError, match="reused in place"):
            arena.borrow_field(owner_pin, refs[0], TAIL)
        with pytest.raises(RuntimeError, match="reused in place"):
            arena.pin_exact(refs)
    finally:
        arena.wait_release(arena.release_pin(owner_pin))
    arena.retire(next_refs)


@pytest.mark.parametrize("reuse_length", [False, True])
def test_reused_tail_needs_a_private_length(reuse_length: bool) -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    decode = cpu_decode(arena, math, 1)
    fields = None if reuse_length else ((LayoutFieldId(0), TAIL, LayoutFieldId(2)),)
    reuse = (TAIL, LEN) if reuse_length else (TAIL,)
    write = arena.prepare_transition(refs, fields=fields, copy_fields="defer", in_place_fields=reuse)
    with pytest.raises(ValueError, match="private _pending_length" if reuse_length else "requires ownership"):
        prepare_decode(arena, decode, write)
    arena.abort(write)
    arena.retire(refs)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    ("fields", "reuse", "requested", "error"),
    [
        ((TAIL, LEN), (TAIL,), TAIL, "rollback-guarded append"),
        ((TAIL, LEN), (TAIL,), LayoutFieldId(-3), "field index out of range"),
        ((LEN,), (), TAIL, "requires ownership"),
    ],
)
def test_raw_field_slots_rejects_unsafe_access(lazy, fields, reuse, requested, error) -> None:
    arena, _ = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    arena.write_field(admission, 0, TAIL).fill_(91)
    refs = arena.publish(admission).after_refs
    write = arena.prepare_transition(refs, fields=(fields,), copy_fields="defer", in_place_fields=reuse)
    roots = arena.lazy_roots((write,), np.array([0]), write.after_refs)
    with pytest.raises(ValueError, match=error):
        if lazy:
            roots.field_slots(requested)
        else:
            arena.field_slots((write,), write.after_refs, requested)
    if requested < 0:
        with pytest.raises(ValueError, match=error):
            roots.unclaimed_field_slots(requested, writable=False)
    if TAIL not in fields:
        batch = write_batch(arena, write, selection(write.after_refs))
        pool, (slot,) = batch.read_field_slots(TAIL)
        torch.testing.assert_close(pool[slot], torch.full((4, 3), 91.0))
    arena.abort(write)
    pin = arena.pin_exact(refs)
    assert torch.equal(arena.snapshot(pin, refs[0])[TAIL], torch.full((4, 3), 91.0))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


@pytest.mark.parametrize("masked_append", [False, True])
def test_aborting_unexecuted_decode_preserves_raw_tail_suffix(masked_append: bool) -> None:
    arena, math = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    arena.write_field(admission, 0, TAIL).fill_(91)
    arena.write_field(admission, 0, LEN).fill_(1)
    refs = arena.publish(admission).after_refs
    decode = cpu_decode(arena, math, 1)
    write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    if masked_append:
        decode.append(TAIL, slice(0, 1), torch.ones(1, 3), torch.tensor([-1]))
    arena.abort(write)
    pin = arena.pin_exact(refs)
    assert torch.equal(arena.snapshot(pin, refs[0])[TAIL], torch.full((4, 3), 91.0))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def test_raw_write_rejects_reused_slot_before_exposing_views() -> None:
    arena, _ = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    arena.write_field(admission, 0, TAIL).fill_(5)
    refs = arena.publish(admission).after_refs
    write = arena.prepare_transition(refs, in_place_fields=(TAIL,))
    with pytest.raises(ValueError, match="rollback-guarded append"):
        arena.write_field(write, 0, TAIL)
    with pytest.raises(ValueError, match="rollback-guarded append"):
        arena.writable_roots(write, initialize=True)
    arena.abort(write)
    pin = arena.pin_exact(refs)
    torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], torch.full((4, 3), 5.0))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def append_operand(math: OverlayTransition) -> ProjectionOperands:
    return ProjectionOperands(
        IDENTITY,
        math.targets[0],
        HiddenPhase.DECODE,
        torch.ones(1, 3),
        torch.ones(1, 2),
        torch.zeros(2, 3),
        torch.tensor(False),
        embedding=torch.empty(0, 0),
    )


@pytest.mark.parametrize("path", ["serial", "tiled", "decode"])
def test_planned_incomplete_overlay_shares_carry_and_aborts(path: str) -> None:
    arena, math = arena_and_math()
    math = replace(math, visibility=replace(math.visibility, scope="overlay", policy="exact"))
    admission = arena.prepare_admission((RESOURCE,))
    arena.write_field(admission, 0, LayoutFieldId(0)).fill_(7)
    refs = arena.publish(admission).after_refs
    selected = selection(refs)
    rows = selected.rows.batch
    fields = math.row_written_fields(rows, selected, (0,))
    reuse = math.in_place_fields(rows, selected)
    assert fields == ((LEN, TAIL, 2),) and reuse == (TAIL, 2)
    write = arena.prepare_transition(
        refs, fields=fields, copy_fields=math.write_contract.copy_policy, in_place_fields=reuse
    )
    batch = write_batch(arena, write, selected)
    pools = arena.pools[RESOURCE].leased_tensors
    _, slots = batch.slot_matrix()
    carry, tail, target, length = (pool[slot] for pool, slot in zip(pools, slots[0], strict=True))
    operand = append_operand(math)
    if path == "decode":
        decode = cpu_decode(arena, math, 1)
        decode.reserve()
        decode.prepare(batch, (IDENTITY,), None)
        assert int(decode.write_page(0, "delta")[1]) == -1
        decode.run(operand.hidden, operand.desired, operand.embedding, operand.base_weight)
    else:
        with patch.object(OverlayTile, "batchable", path == "tiled"):
            OverlayBatch(math).run((operand,), 0, (0,), batch)
    torch.testing.assert_close(carry, torch.full_like(carry, 7))
    torch.testing.assert_close(tail[:1], operand.hidden)
    torch.testing.assert_close(target[:1], operand.desired)
    assert int(length) == 1
    arena.abort(write)
    pin = arena.pin_exact(refs)
    carry, tail, target, length = arena.snapshot(pin, refs[0])
    torch.testing.assert_close(carry, torch.full_like(carry, 7))
    assert not tail.any() and not target.any() and int(length) == 0
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


@pytest.mark.parametrize("path", ["serial", "tiled", "decode"])
@pytest.mark.parametrize("deferred", [False, True])
def test_overlay_carry_ownership_follows_each_selected_state(path: str, deferred: bool) -> None:
    arena, math = arena_and_math()
    math = replace(math, visibility=replace(math.visibility, scope="overlay", policy="exact"))
    admission = arena.prepare_admission((RESOURCE, RESOURCE))
    arena.write_field(admission, 1, LEN).fill_(3)
    refs = arena.publish(admission).after_refs
    identities = (IDENTITY, replace(IDENTITY, request_id="completing"))
    rows = label_rows(identities, [1, 1], [1, 1], [1, 4], 0).row_batch
    indices = np.arange(2, dtype=np.int64)
    selected = RequestStateSelection(PackedRows(rows, indices), (ResourceSelection(RESOURCE, {}, refs, indices),))
    fields = math.row_written_fields(rows, selected, (0, 1))
    # Visit the completing lane first, opposite to the root selection order.
    operands = tuple(replace(append_operand(math), identity=identity) for identity in reversed(identities))
    policy = math.write_contract.copy_policy if deferred else None
    invalid = arena.prepare_transition(refs, fields=(fields[0], fields[0]), copy_fields=policy)

    def run(batch: TensorBatch) -> None:
        if path == "decode":
            decode = cpu_decode(arena, math, 2)
            decode.reserve()
            decode.prepare(batch, tuple(op.identity for op in operands), None)
            destinations = decode.table[len(math.buffers)]
            assert destinations[0] >= 0 and destinations[1] == -1
            decode.run(
                torch.cat([op.hidden for op in operands]),
                torch.cat([op.desired for op in operands]),
                operands[0].embedding,
                operands[0].base_weight,
            )
            complete, pending = decode.outputs[2]
        else:
            with patch.object(OverlayTile, "batchable", path == "tiled"):
                complete, pending = OverlayBatch(math).run(operands, 0, (1, 0), batch)
        assert int(complete.update_count) == 1 and int(pending.update_count) == 0

    with pytest.raises(ValueError, match="requires ownership"):
        run(write_batch(arena, invalid, selected))
    arena.abort(invalid)
    write = arena.prepare_transition(refs, fields=fields, copy_fields=policy)
    batch = write_batch(arena, write, selected)
    run(batch)
    pool = arena.pools[RESOURCE].leased_tensors[0]
    shared, private = batch.slot_matrix()[1][:, 0]
    torch.testing.assert_close(pool[shared], torch.zeros_like(pool[shared]))
    torch.testing.assert_close(pool[private], torch.ones_like(pool[private]))
    arena.abort(write)
    arena.retire(refs)


def test_overlay_cannot_train_through_private_read_pin() -> None:
    arena, math = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    arena.write_field(admission, 0, TAIL).fill_(91)
    refs = arena.publish(admission).after_refs
    arena.track_tail(RESOURCE, TAIL)
    pin = arena.pin_exact(refs)
    context = StateTaskContext(selection(refs), arena, pin, ExecutionTrace(arena.plan.schedule), 0)
    batch = read_batch(context, "private", RESOURCE, defer_copies=True)
    decode = cpu_decode(arena, math, 1)
    decode.reserve()
    with pytest.raises(ValueError, match="raw writable access requires ownership of the requested field"):
        decode.prepare(batch, (IDENTITY,), None)
    with pytest.raises(ValueError, match="requires ownership"):
        OverlayBatch(math).run((append_operand(math),), 0, (0,), batch)
    with pytest.raises(ValueError, match="requires ownership"):
        batch.unclaimed_field_slots(TAIL, True)
    with pytest.raises(ValueError, match="requires ownership"):
        batch.field_slots(TAIL)
    _, inspected = arena.field_slots((pin,), refs, TAIL)
    assert inspected == (arena.root(refs[0]).pages[TAIL].slot_id,)
    values = arena.snapshot(pin, refs[0])
    assert int(values[LEN]) == 0
    torch.testing.assert_close(values[TAIL], torch.full_like(values[TAIL], 91))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def test_private_values_borrows_only_participating_states() -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE, RESOURCE))).after_refs
    pin = arena.pin_exact(refs.take((1,)))
    write = arena.prepare_transition(refs.take((0,)))
    private = StateRefs.join((write.after_refs, refs.take((1,))))
    indices = np.arange(2, dtype=np.int64)
    rows = label_rows((IDENTITY, replace(IDENTITY, request_id="idle")), [1, 1], [1, 1], [1, 1], 0).row_batch
    selected = RequestStateSelection(PackedRows(rows, indices), (ResourceSelection(RESOURCE, {}, private, indices),))
    roots = arena.lazy_roots((write, pin), indices, private)
    batch = TensorBatch(selected, roots, private, None, field_slots=roots.field_slots)
    math = replace(math, chunk=None)
    (values,) = math.private_values(0, (0,), batch, writing=True)
    values["delta"].fill_(7)
    torch.testing.assert_close(arena.write_field(write, 0, LayoutFieldId(0)), torch.full_like(values["delta"], 7))
    with pytest.raises(ValueError, match="requires ownership"):
        math.private_values(0, (1,), batch, writing=True)
    assert not arena.snapshot(pin, refs[1])[0].any()
    arena.abort(write)
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def test_overlay_with_tracked_tail_requires_writable_fields() -> None:
    arena, math = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    tail = arena.write_field(admission, 0, TAIL)
    tail.fill_(91)
    committed = tail.clone()
    refs = arena.publish(admission).after_refs
    arena.track_tail(RESOURCE, TAIL)
    write = arena.prepare_transition(refs, fields=((LEN,),))
    batch = write_batch(arena, write, selection(write.after_refs))
    operand = append_operand(math)
    with pytest.raises(ValueError, match="requires ownership"):
        OverlayBatch(math).run((operand,), 0, (0,), batch)
    arena.abort(write)
    pin = arena.pin_exact(refs)
    torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], committed)
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def test_aborted_lazy_roots_reject_recycled_length_slot() -> None:
    arena, _ = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    write = arena.prepare_transition(refs, fields=((LEN,),))
    roots = arena.lazy_roots((write,), np.array([0]), write.after_refs)
    pool, (old,) = roots.read_field_slots(LEN)
    arena.abort(write)
    for _ in range(len(pool)):
        replacement = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
        if arena.root(replacement[0]).slots[LEN] == old:
            break
        arena.retire(replacement)
    else:
        pytest.fail("admissions did not recycle the aborted length slot")
    with pytest.raises(RuntimeError, match="page access is no longer valid"):
        roots.read_field_slots(LEN)
    arena.retire(replacement)
    arena.retire(refs)


@pytest.mark.parametrize("defer", [False, True])
def test_tiled_overlay_abort_restores_every_reused_tail(defer: bool) -> None:
    arena, math = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    tails = (TAIL, LayoutFieldId(2))
    for field in tails:
        page = arena.write_field(admission, 0, field)
        page.fill_(91)  # Preserve even the bytes outside the live prefix on cancellation.
        page[0].fill_(field + 1)
    arena.write_field(admission, 0, LEN).fill_(1)
    refs = arena.publish(admission).after_refs
    pin = arena.pin_exact(refs)
    committed = arena.snapshot(pin, refs[0])
    arena.wait_release(arena.release_pin(pin))
    pools = arena.pools[RESOURCE].leased_tensors
    slots = arena.root(refs[0]).slots
    bounds = {f: arena.track_tail(RESOURCE, f) for f in tails}
    for field in tails:
        bounds[field].values[slots[field], 0] = 17
    write = arena.prepare_transition(refs, copy_fields="defer" if defer else None, in_place_fields=tails)
    batch = write_batch(arena, write, selection(write.after_refs))
    operand = ProjectionOperands(
        IDENTITY,
        math.targets[0],
        HiddenPhase.DECODE,
        torch.full((1, 3), 8.0),
        torch.full((1, 2), 9.0),
        torch.zeros(2, 3),
        torch.tensor(False),
        embedding=torch.empty(0, 0),
    )
    overlay = OverlayBatch(math)
    # Select the tiled path directly: dense scan specialization normally selects it on CUDA.
    with torch.no_grad(), patch("pllm.execution.overlay_batch.OverlayTile.batchable", True):
        overlay.run((operand,), 0, (0,), batch)
        overlay.run((operand,), 0, (0,), batch)
    for field, row in zip(tails, (operand.hidden, operand.desired), strict=True):
        torch.testing.assert_close(pools[field][slots[field], 1:3], row.expand(2, -1))
        assert int(bounds[field].values[slots[field], 0]) == -2
        bounds[field].values[slots[field], 0] = 18
    arena.abort(write)
    assert all(int(bounds[f].values[slots[f], 0]) == -2 for f in tails)
    pin = arena.pin_exact(refs)
    for actual, expected in zip(arena.snapshot(pin, refs[0]), committed, strict=True):
        assert torch.equal(actual, expected)
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def test_deferred_decode_prepare_handles_unchunked_overwrite_overlay() -> None:
    @pllm.op_contract(writes="overwrite")
    def overwrite_update(weight: torch.Tensor, inputs: torch.Tensor) -> pllm.UpdateOutput:
        weight.copy_(inputs.mean(0, keepdim=True).expand_as(weight))
        return pllm.UpdateOutput.unchanged(inputs @ weight.T)

    class UnchunkedOverwrite(pllm.Workload):
        dense_fast_weights = pllm.RequestState({"value": pllm.Field(lambda i, o: (o, i))})

        @pllm.train_in_forward(
            state="dense_fast_weights", targets=(pllm.model.Projection("down_proj", 0),), tokens="all"
        )
        def update(
            self,
            value: torch.Tensor = pllm.parameter("dense_fast_weights", "value"),
            inputs: torch.Tensor = pllm.operand("input"),
        ) -> pllm.UpdateOutput:
            return overwrite_update(value, inputs)

    facts = testing.backend_facts(
        3,
        layer_count=1,
        max_rows=4,
        pages=4,
        memory_bytes=1 << 20,
        targets={pllm.model.Projection("down_proj", 0): (3, 2)},
    )
    with testing.compile_execution(UnchunkedOverwrite(), facts) as execution:
        execution.admit((IDENTITY,))
        math = execution.math.parameter_overlay
        assert math is not None
        decode = cpu_decode(execution.arena, math, 1)
        refs = StateRefs.of(execution.latest((IDENTITY,)))
        write = execution.arena.prepare_transition(refs, fields=((LayoutFieldId(0),),), copy_fields="defer")
        prepare_decode(execution.arena, decode, write)
        execution.arena.abort(write)
        execution.retire((IDENTITY,))


def test_partial_lane_direct_append_abort_preserves_untouched_lane() -> None:
    arena, math = arena_and_math()
    id0, id1 = IDENTITY, RequestIdentity("req-1", 1, 0)
    refs = arena.publish(arena.prepare_admission((RESOURCE, RESOURCE))).after_refs
    decode = cpu_decode(arena, math, 2)

    def prepare_two(write: PageWrite) -> None:
        rows = label_rows((id0, id1), [1, 1], [1, 1], [1, 1], 0).row_batch
        sel = RequestStateSelection(
            PackedRows(rows, np.array([0, 1], dtype=np.int64)),
            (ResourceSelection(RESOURCE, {}, write.after_refs, np.array([0, 1], dtype=np.int64)),),
        )
        batch = write_batch(arena, write, sel)
        decode.reserve()
        decode.prepare(batch, (id0, id1), arena.write_generations(write, RESOURCE))

    for length in range(2):
        write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
        prepare_two(write)
        decode.append(TAIL, slice(0, 2), torch.full((2, 3), float(length + 1)), torch.tensor([length, length]))
        decode.pools[LEN][decode.table[len(decode.pools) + LEN, :2]] = length + 1
        refs = arena.publish(write).after_refs
    expected = torch.tensor([[1.0] * 3, [2.0] * 3, [0.0] * 3, [0.0] * 3])
    write = arena.prepare_transition(refs, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_two(write)
    # Lane 1 is skipped by length=-1; abort must restore lane 0 and preserve lane 1's committed prefix.
    decode.append(TAIL, slice(0, 2), torch.full((2, 3), 9.0), torch.tensor([2, -1]))
    arena.abort(write)
    pin = arena.pin_exact(refs)
    try:
        torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], expected)
        torch.testing.assert_close(arena.snapshot(pin, refs[1])[TAIL], expected)
    finally:
        arena.wait_release(arena.release_pin(pin))
    # Preparing a second disjoint write B before aborting write A must not lose A's rollback state.
    refs_a, refs_b = refs.take((0,)), refs.take((1,))
    write_a = arena.prepare_transition(refs_a, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write_a)
    decode.append(TAIL, slice(0, 1), torch.full((1, 3), 9.0), torch.tensor([2]))
    write_b = arena.prepare_transition(refs_b, copy_fields="defer", in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write_b)
    arena.abort(write_a)
    arena.abort(write_b)
    pin = arena.pin_exact(refs)
    try:
        torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], expected)
        torch.testing.assert_close(arena.snapshot(pin, refs[1])[TAIL], expected)
    finally:
        arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)
