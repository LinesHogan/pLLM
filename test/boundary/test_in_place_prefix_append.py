"""Sole-owner append, exact-pin forks, abort recovery and split-slot residual writes."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from pllm import _core, testing
from pllm.config import ExecutionOptions
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.packed_rows import PackedRows, label_rows
from pllm.contracts.parameter_overlay import Projection, ProjectionOperands
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.semantic_graph import StateResource
from pllm.contracts.tensor_layout import LayoutFieldId
from pllm.contracts.tensor_policy import TensorPolicy
from pllm.contracts.write_contract import CopyAll, DeferCopies
from pllm.execution.overlay_batch import DecodeOverlay, OverlayBatch, OverlayTile, decode_step_slots
from pllm.execution.overlay_task import ChunkUpdate, OverlayTransition
from pllm.execution.ptts.page_bundle import PageBundleArena, PageWrite
from pllm.execution.ptts.request_state import RequestStateSelection, ResourceSelection
from pllm.execution.ptts.slot_pools import Slots
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.scan_execution import PreparedScan
from pllm.execution.tensor_program import TensorBatch
from pllm.kernels.page_copy import append_tail, clear_tail
from test.dense_update import DenseUpdate, DenseUpdateConfig
from test.state_fixtures import CPUStaging, transition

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
    chunk = ChunkUpdate(step, 4, ("weight", "x", "y"))
    buffers = ("delta", "_pending_rows_x", "_pending_rows_y", "_pending_length")
    arguments = {"weight": "delta", "x": "input", "y": "target", **{name: name for name in buffers[1:]}}
    return PageBundleArena(plan), transition(chunk, buffers, arguments, 1, inputs=3, resource=RESOURCE)


def selection(refs: StateRefs, offset: int = 0) -> RequestStateSelection:
    rows = label_rows((IDENTITY,), [1], [1], [offset + 1], offset).row_batch
    return RequestStateSelection(
        PackedRows(rows, np.array([0], dtype=np.int64)),
        (ResourceSelection(RESOURCE, {}, refs, np.array([0], dtype=np.int64)),),
    )


def cpu_decode(arena: PageBundleArena, math: OverlayTransition, requests: int) -> DecodeOverlay:
    pools = arena.pools[math.resource]
    with patch("pllm.execution.overlay_batch.PinnedStaging", CPUStaging):
        return DecodeOverlay(
            math, 0, tuple(pools.dense_slabs.values()), {}, requests, TensorPolicy(), (), track_tail=pools.track_tail
        )


def write_batch(arena: PageBundleArena, write: PageWrite, selected: RequestStateSelection) -> TensorBatch:
    roots = arena.lazy_roots((write,), np.zeros(len(write.after_refs), dtype=np.int64), write.after_refs)
    return TensorBatch(
        selected,
        roots,
        write.after_refs,
        None,
        deferred=write.deferred,
        reuse=write.reuse,
    )


def prepare_decode(arena: PageBundleArena, decode: DecodeOverlay, write: PageWrite) -> None:
    batch = write_batch(arena, write, selection(write.after_refs))
    decode.reserve()
    decode.prepare(batch, (IDENTITY,), arena.write_generations(write, RESOURCE))


def test_decode_without_participating_states_keeps_layout_width() -> None:
    arena, _ = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    write = arena.prepare_transition(refs)
    batch = write_batch(arena, write, selection(refs))
    states, slots, owned = decode_step_slots(batch, ())
    assert not len(states)
    assert slots.shape == owned.shape == (0, len(arena.pools[RESOURCE].layout.fields))
    arena.abort(write)
    arena.retire(refs)


def test_decode_reuse_fork_and_abort_watermark_recovery() -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    decode = cpu_decode(arena, math, 1)
    pools = tuple(arena.pools[RESOURCE].dense_slabs.values())
    original = arena.root(refs[0]).pages[TAIL]
    for length in range(2):
        write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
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
    write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    assert int(decode.table[TAIL, 0]) != int(decode.table[len(pools) + TAIL, 0])
    decode.append(TAIL, slice(0, 1), torch.full((1, 3), 9.0), torch.tensor([2]))
    torch.testing.assert_close(pools[TAIL][original.slot_id], expected)
    fork = int(decode.table[len(pools) + TAIL, 0])
    torch.testing.assert_close(pools[TAIL][fork, :2], expected[:2])
    arena.abort(write)
    arena.wait_release(arena.release_pin(pin))
    # Aborting a longer speculative suffix must not preserve its dirty watermark.
    write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    for length in (2, 3):
        decode.append(TAIL, slice(0, 1), torch.full((1, 3), 7.0), torch.tensor([length]))
    arena.abort(write)
    assert int(decode.tail_bounds[TAIL].values[original.slot_id, 0]) == -2
    write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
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
    fields = (TAIL, LayoutFieldId(2), LEN)
    write = arena.prepare_transition(refs, fields=(fields,), copy_fields=CopyAll())
    batch = write_batch(arena, write, selection(write.after_refs))
    operand = append_operand(math)
    with patch.object(OverlayTransition, "chunk_offset", return_value=1), patch("torch.cat", wraps=torch.cat) as cat:
        OverlayBatch(math).run((operand,), 0, (0,), batch)
    assert cat.call_count == 1  # Only the output concatenation, with no tail-prefix concatenations.
    arena.abort(write)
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


def test_in_place_write_blocks_late_pin_and_abort_restores_exact_snapshot() -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    decode = cpu_decode(arena, math, 1)
    pools = tuple(arena.pools[RESOURCE].dense_slabs.values())
    for length in range(2):
        write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
        prepare_decode(arena, decode, write)
        decode.append(TAIL, slice(0, 1), torch.full((1, 3), float(length + 1)), torch.tensor([length]))
        decode.pools[LEN][decode.table[len(decode.pools) + LEN, :1]] = length + 1
        refs = arena.publish(write).after_refs
    expected = torch.tensor([[1.0] * 3, [2.0] * 3, [0.0] * 3, [0.0] * 3])
    write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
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
    write_unused = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write_unused)
    arena.abort(write_unused)
    pin = arena.pin_exact(refs)
    try:
        torch.testing.assert_close(arena.snapshot(pin, refs[0])[TAIL], expected)
    finally:
        arena.wait_release(arena.release_pin(pin))
    # Aborting a serial COW append must also restore the committed prefix.
    fields = (TAIL, LayoutFieldId(2), LEN)
    write_serial = arena.prepare_transition(refs, fields=(fields,), copy_fields=DeferCopies())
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
        write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,), owner_pin=owner_pin)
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
    write = arena.prepare_transition(refs, fields=fields, copy_fields=DeferCopies(), in_place_fields=reuse)
    with pytest.raises(ValueError, match="private _pending_length" if reuse_length else "requires ownership"):
        prepare_decode(arena, decode, write)
    arena.abort(write)
    arena.retire(refs)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    ("fields", "reuse", "error"),
    [
        ((TAIL, LEN), (TAIL,), "rollback-guarded append"),
        ((LEN,), (), "requires ownership"),
    ],
)
def test_raw_field_slots_rejects_unsafe_access(lazy, fields, reuse, error) -> None:
    arena, _ = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    arena.write_field(admission, 0, TAIL).fill_(91)
    refs = arena.publish(admission).after_refs
    write = arena.prepare_transition(refs, fields=(fields,), copy_fields=DeferCopies(), in_place_fields=reuse)
    roots = arena.lazy_roots((write,), np.array([0]), write.after_refs)
    with pytest.raises(ValueError, match=error):
        if lazy:
            roots.field_slots(TAIL)
        else:
            arena.field_slots((write,), write.after_refs, TAIL)
    if TAIL not in fields:
        batch = write_batch(arena, write, selection(write.after_refs))
        pool, (slot,) = batch.roots.read_field_slots(TAIL)
        torch.testing.assert_close(pool[slot], torch.full((4, 3), 91.0))
    arena.abort(write)
    pin = arena.pin_exact(refs)
    assert torch.equal(arena.snapshot(pin, refs[0])[TAIL], torch.full((4, 3), 91.0))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


@pytest.mark.parametrize("length", [None, -1, 1])
@pytest.mark.parametrize("inherit", [False, True])
def test_decode_abort_preserves_raw_tail_suffix(length: int | None, inherit: bool) -> None:
    arena, math = arena_and_math()
    admission = arena.prepare_admission((RESOURCE,))
    arena.write_field(admission, 0, TAIL).fill_(91)
    arena.write_field(admission, 0, LEN).fill_(1)
    refs = arena.publish(admission).after_refs
    if inherit:
        refs = arena.publish(arena.prepare_transition(refs, copy_fields=DeferCopies())).after_refs
    decode = cpu_decode(arena, math, 1)
    write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write)
    if length is not None:
        decode.append(TAIL, slice(0, 1), torch.ones(1, 3), torch.tensor([length]))
    arena.abort(write)
    pin = arena.pin_exact(refs)
    assert torch.equal(arena.snapshot(pin, refs[0])[TAIL], torch.full((4, 3), 91.0))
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
        refs,
        fields=fields,
        copy_fields=math.write_contract.copy_policy,
        in_place_fields=reuse if path == "decode" else (),
    )
    batch = write_batch(arena, write, selected)
    pools = tuple(arena.pools[RESOURCE].dense_slabs.values())
    _, slots = batch.roots.slot_matrix()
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
    policy = math.write_contract.copy_policy if deferred else CopyAll()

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

    write = arena.prepare_transition(refs, fields=fields, copy_fields=policy)
    batch = write_batch(arena, write, selected)
    run(batch)
    pool = arena.pools[RESOURCE].dense_pool(0)
    shared, private = batch.roots.slot_matrix()[1][:, 0]
    if path != "decode":
        slots = np.array([shared, private])
        generations = arena.write_generations(write, RESOURCE)[:, 0]
        assert arena.pools[RESOURCE].track_tail(0).generations(slots, generations).tolist() == [generations[0], -1]
    torch.testing.assert_close(pool[shared], torch.zeros_like(pool[shared]))
    torch.testing.assert_close(pool[private], torch.ones_like(pool[private]))
    arena.abort(write)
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
    batch = TensorBatch(selected, roots, private, None)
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
def test_overlay_batch_rejects_reused_slots(defer: bool) -> None:
    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    write = arena.prepare_transition(refs, copy_fields=DeferCopies() if defer else CopyAll(), in_place_fields=(TAIL,))
    assert (write.deferred is not None) == defer
    with pytest.raises(AssertionError):
        OverlayBatch(math).run((append_operand(math),), 0, (0,), write_batch(arena, write, selection(refs)))
    arena.abort(write)
    arena.retire(refs)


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
        write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
        prepare_two(write)
        decode.append(TAIL, slice(0, 2), torch.full((2, 3), float(length + 1)), torch.tensor([length, length]))
        decode.pools[LEN][decode.table[len(decode.pools) + LEN, :2]] = length + 1
        refs = arena.publish(write).after_refs
    expected = torch.tensor([[1.0] * 3, [2.0] * 3, [0.0] * 3, [0.0] * 3])
    write = arena.prepare_transition(refs, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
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
    write_a = arena.prepare_transition(refs_a, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
    prepare_decode(arena, decode, write_a)
    decode.append(TAIL, slice(0, 1), torch.full((1, 3), 9.0), torch.tensor([2]))
    write_b = arena.prepare_transition(refs_b, copy_fields=DeferCopies(), in_place_fields=(TAIL,))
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


@pytest.mark.parametrize("dirty", [None, TAIL, LEN])
def test_projection_prepares_private_tails_for_untrusted_fields(dirty) -> None:
    from pllm.execution.overlay_task import ProjectionTask
    from pllm.execution.state_execution import StateTaskContext
    from pllm.execution.trace import ExecutionTrace

    arena, math = arena_and_math()
    math = replace(math, visibility=replace(math.visibility, scope="overlay", policy="exact"))
    admission = arena.prepare_admission((RESOURCE,))
    if dirty is not None:
        arena.write_field(admission, 0, dirty).fill_(1)
    refs = arena.publish(admission).after_refs
    selected = selection(refs)
    context = StateTaskContext(selected, arena, arena.pin_exact(refs), ExecutionTrace(arena.plan.schedule), 0)
    rows = label_rows((IDENTITY,), [1], [1], [1], 0)
    original = arena.root(refs[0]).slots.copy()
    batch, _ = ProjectionTask(Mock(), context, rows, 0, math.targets).prepare(math)
    slots = batch.roots.slot_matrix()[1][0]
    assert (slots[TAIL] == original[TAIL]) == (dirty is None)
    assert (slots[2] == original[2]) == (dirty != LEN)
    context.finish_pages()
    arena.retire(refs)


def test_decode_readers_share_one_ownership_and_slot_snapshot() -> None:
    from pllm.backends.vllm.parameter_overlay import ParameterOverlay

    arena, math = arena_and_math()
    refs = arena.publish(arena.prepare_admission((RESOURCE,))).after_refs
    write = arena.prepare_transition(refs, copy_fields=CopyAll())
    rows = label_rows((IDENTITY,), [1], [1], [1], 0)
    batch = write_batch(arena, write, selection(write.after_refs))
    task = Mock()
    task.prepare.return_value = batch, arena.write_generations(write, RESOURCE)
    overlay = object.__new__(ParameterOverlay)
    overlay.math = math
    decodes = [cpu_decode(arena, math, 1) for _ in range(3)]
    overlay.readers = [Mock(decode=decode, apply_count=0, updated_apply_count=0) for decode in decodes]
    for decode in decodes:
        decode.reserve()
    with (
        patch.object(arena, "slots", wraps=arena.slots) as slots,
        patch.object(arena, "written_fields", wraps=arena.written_fields) as writable,
    ):
        overlay.prepare_decode(rows.row_batch, task)
        assert slots.call_count == writable.call_count == 1
    for decode in decodes[1:]:
        torch.testing.assert_close(decode.table, decodes[0].table)
    arena.abort(write)
    arena.retire(refs)
