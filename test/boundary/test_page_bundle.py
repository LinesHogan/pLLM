"""PTTS evidence 9/10/12: copy-on-write versions, exact pins, atomic failure and reclamation."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from pllm import testing
from pllm.config import ExecutionOptions
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.parameter_overlay import Projection, ProjectionOperands
from pllm.contracts.tensor_layout import LayoutFieldId
from pllm.contracts.write_contract import CopyAll, CopyOnly, DeferCopies
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.overlay_batch import DecodeOverlay, OverlayBatch, OverlayTile
from pllm.execution.ptts.page_bundle import PageBundleArena
from pllm.execution.ptts.request_state import RequestStateSelection, ResourceSelection
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.tensor_program import TensorBatch
from test.dense_update import DenseUpdate, DenseUpdateConfig
from test.state_fixtures import page_arena

F0 = LayoutFieldId(0)


class _TailUpdates:
    """A decode reader and the private pages shared with the other overlay writers."""

    def __init__(self, device, monkeypatch):
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        target = Projection("down_proj", 0)
        workload = DenseUpdate(DenseUpdateConfig((target,), tokens="all", chunk_size=4))
        facts = testing.backend_facts(1, pages=3, memory_bytes=65536, max_rows=8, targets={target: (1, 1)})
        plan = workload.plan_backend(*workload.specialize(facts, ExecutionOptions())).plan
        self.arena = PageBundleArena(plan, device=device)
        self.math = workload.build(facts).overlay_math
        self.resource = str(self.math.resource)
        self.field = LayoutFieldId(self.math.buffers.index("_pending_rows_inputs"))
        self.identity = testing.RequestIdentity("tail", 0, 0)
        self.row = torch.ones((1, 1), device=device)
        self.length = self.row.new_zeros((1,), dtype=torch.long)
        self.indices = np.array([0], dtype=np.int64)
        rows = testing.step_input((self.identity,), tokens=(HiddenPhase.DECODE,), sampler_order=()).rows.rows
        if device.type == "cpu":
            # vLLM stages decode tables in pinned memory. Use the table directly in the CPU oracle.
            monkeypatch.setattr("pllm.execution.overlay_batch.PinnedStaging", lambda **_: PinnedStaging())
        self.pools = tuple(self.arena.pools[self.resource].dense_slabs.values())
        self.decode = DecodeOverlay(
            self.math,
            0,
            self.pools,
            {},
            1,
            plan.timeline.tensor_policy,
            self.math.keys,
            track_tail=partial(self.arena.track_tail, self.resource),
        )
        if device.type == "cpu":
            self.decode.host = self.decode.table.numpy()
            monkeypatch.setattr(self.decode.staging, "copy_to", lambda _: None)
        self.refs = self.arena.publish(self.arena.prepare_admission((self.resource,), self.stream)).after_refs
        group = ResourceSelection(self.math.resource, {}, self.refs, self.indices)
        self.selection = RequestStateSelection(rows, (group,))

    def transition(self):
        return self.arena.prepare_transition(self.refs, self.stream, copy_fields=DeferCopies())

    def append_first_row(self, write, value, *, known_generation=True):
        roots = self.arena.lazy_roots((write,), self.indices, write.after_refs)
        batch = self.batch(write, roots)
        generations = self.arena.write_generations(write, self.resource)
        if self.row.is_cuda:
            self.decode.reserve()
        self.decode.prepare(batch, (self.identity,), generations if known_generation else None)
        for field in self.decode.tail_fields:
            self.decode.append(field, slice(0, 1), self.row * value, self.length)
        slots = roots.slot_matrix()[1][0]
        self.pools[-1][slots[-1]] = 1
        return batch, int(slots[self.field]), generations[0, self.field]

    def batch(self, write, roots):
        return TensorBatch(
            self.selection,
            roots,
            write.after_refs,
            self.stream,
            deferred=write.deferred,
            slot_matrix=roots.slot_matrix,
            field_slots=roots.field_slots,
            unclaimed_field_slots=roots.unclaimed_field_slots,
            tail_bounds=roots.tail_bounds,
        )

    def extend(self, writer, write, batch, slot, monkeypatch):
        if writer in ("serial", "tile"):
            operand = ProjectionOperands(
                self.identity,
                self.math.targets[0],
                HiddenPhase.DECODE,
                self.row * 2,
                self.row * 2,
                self.row,
                self.length.new_zeros((), dtype=torch.bool),
                self.row,
            )
            monkeypatch.setattr(OverlayTile, "batchable", writer == "tile")
            # Invoke the writers on the already leased pools. Neither gets a fresh field_slots borrow.
            executor = OverlayBatch(self.math)
            slots = batch.slot_matrix()[1].T
            tile = OverlayTile(self.math, self.pools, operand, 1, 1, True, {})
            writable = batch.roots.writable_matrix().T
            if writer == "tile":
                reads, writes = executor.page_slots(0, slots, batch, writable)
                tile.run((operand,), reads, writes, self.pools, self.stream, batch.overlay_tails(0, len(self.pools)))
            else:
                executor.serial(
                    (operand,),
                    0,
                    slots,
                    writable,
                    self.pools,
                    batch,
                    tile.plan,
                    {},
                    batch.overlay_tails(0, len(self.pools)),
                )
        elif writer in ("write_field", "unknown_generation"):
            self.arena.write_field(write, 0, self.field)[1] = 2
        elif writer == "fill_versions":
            source = self.arena.prepare_admission((self.resource,), self.stream)
            self.arena.write_field(source, 0, self.field)[:2, 0] = self.row.new_tensor([1, 2])
            _, slots = self.arena.slot_matrix(source, source.after_refs)
            self.arena.fill_versions([(0, self.field, slots[:, self.field], np.array([slot]))])
            self.arena.abort(source)
        elif writer == "pool_tensors":
            self.arena.pools[self.resource].tensors[self.field][slot, 1] = 2
        elif writer == "pool_views":
            _, slots = batch.slot_matrix()
            gens = self.arena.write_generations(write, self.resource)
            self.arena.pools[self.resource].views(slots[0], gens[0])[self.field][1] = 2
        else:
            self.arena.field_pool(self.resource, self.field)[slot, 1] = 2


@pytest.mark.parametrize(
    "writer",
    ("serial", "tile", "write_field", "fill_versions", "raw_pool", "pool_tensors", "pool_views", "unknown_generation"),
)
def test_decode_recycles_tail_after_another_writer_extends_it(device_name, writer, monkeypatch):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    updates = _TailUpdates(device, monkeypatch)
    pool = updates.pools[updates.field]
    write = updates.transition()
    batch, slot, generation = updates.append_first_row(write, 1)
    assert updates.decode.tail_bounds[updates.field].values[slot].tolist() == [generation, 1]
    updates.extend(writer, write, batch, slot, monkeypatch)
    torch.testing.assert_close(pool[slot, :, 0], pool.new_tensor([1, 2, 0, 0]), rtol=0, atol=0)
    updates.arena.abort(write)

    # Cycle the allocator without writing any intervening pages.
    for _ in range(len(pool)):
        if updates.stream is not None:
            updates.stream.synchronize()
        write = updates.transition()
        if updates.arena.slot_matrix(write, write.after_refs)[1][0, updates.field] == slot:
            break
        updates.arena.abort(write)
    else:
        pytest.fail("the physical tail slot was never recycled")
    _, _, recycled = updates.append_first_row(write, 9, known_generation=writer != "unknown_generation")
    assert recycled == generation + 1
    torch.testing.assert_close(pool[slot, :, 0], pool.new_tensor([9, 0, 0, 0]), rtol=0, atol=0)
    updates.arena.abort(write)
    updates.arena.retire(updates.refs)


def _admit(arena, count: int = 2):
    write = arena.prepare_admission(("dense_fast_weights",) * count)
    for index in range(count):
        arena.write_field(write, index, F0).fill_(index + 1)
    receipt = arena.publish(write)
    return receipt.after_refs


def test_no_grad_overlay_tile_never_reads_mapped_count(device_name, monkeypatch):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    updates = _TailUpdates(device, monkeypatch)
    operand = ProjectionOperands(
        updates.identity,
        updates.math.targets[0],
        HiddenPhase.DECODE,
        updates.row,
        updates.row,
        updates.row,
        updates.length.new_zeros((), dtype=torch.bool),
        updates.row,
    )
    monkeypatch.setattr(OverlayTile, "batchable", True)
    tile = OverlayTile(updates.math, updates.pools, operand, 2, 1, True, {})
    tile.table[-1].fill_(1)
    updates.pools[-1][:2] = updates.length.new_tensor([0, 3])
    tile.table[:-1, 1] = 1

    def forbid_read(*_):
        pytest.fail("OverlayTile.one read a scalar from a mapped lane")

    with torch.no_grad(), monkeypatch.context() as guard:
        for method in ("item", "__bool__", "__int__", "__index__", "__float__"):
            guard.setattr(torch.Tensor, method, forbid_read)
        tile.body(operand.base_weight)
    assert tile.output[3].tolist() == [0, 4]


def test_repeated_private_serial_update_never_reads_device_count(device_name, monkeypatch):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    updates = _TailUpdates(device, monkeypatch)
    write = updates.transition()
    roots = updates.arena.lazy_roots((write,), updates.indices, write.after_refs)
    batch = updates.batch(write, roots)
    math = updates.math
    monkeypatch.setattr(type(math), "chunk_offset", lambda *_: None)
    operand = ProjectionOperands(
        updates.identity,
        math.targets[0],
        HiddenPhase.DECODE,
        updates.row,
        updates.row,
        updates.row,
        updates.length.new_zeros((), dtype=torch.bool),
        updates.row,
    )
    plan = math.chunk.prepare(math.inputs(operand, dict(zip(math.buffers, (p[0] for p in updates.pools), strict=True))))
    slots = np.repeat(roots.slot_matrix()[1].T, 5, axis=1)
    writable = np.repeat(roots.writable_matrix().T, 5, axis=1)

    def forbid_read(*_):
        pytest.fail("serial update read its device count")

    with torch.no_grad(), monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "item", forbid_read)
        guard.setattr(torch.Tensor, "__bool__", forbid_read)
        results = OverlayBatch(math).serial(
            (operand,) * 5,
            0,
            slots,
            writable,
            updates.pools,
            batch,
            plan,
            {},
            batch.overlay_tails(0, len(updates.pools)),
        )
    assert [int(result.trained_rows) for result in results] == [0, 0, 0, 4, 0]
    carry = updates.pools[0][slots[0, 0]]
    expected = carry.new_full(carry.shape, 4 * 1e-3)
    torch.testing.assert_close(carry, expected, atol=0, rtol=0)
    torch.testing.assert_close(results[-1].output, expected, atol=0, rtol=0)
    updates.arena.abort(write)
    updates.arena.retire(updates.refs)


def test_partial_write_cannot_expose_unowned_fields() -> None:
    arena = page_arena()
    refs = _admit(arena, 1)
    pin = arena.pin_exact(refs)
    before = arena.snapshot(pin, refs[0])
    write = arena.prepare_transition(refs, fields=((F0,),), copy_fields=DeferCopies())
    with pytest.raises(ValueError, match="every field"):
        arena.writable_roots(write)
    with pytest.raises(ValueError, match="requested field"):
        arena.write_field(write, 0, LayoutFieldId(1))
    arena.write_field(write, 0, F0).fill_(17)
    arena.abort(write)
    torch.testing.assert_close(arena.snapshot(pin, refs[0]), before, rtol=0, atol=0)
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


@pytest.mark.parametrize("policy", [CopyAll(), CopyOnly(()), DeferCopies()])
def test_reused_raw_write_rejected_even_when_all_fields_owned(policy) -> None:
    arena = page_arena()
    refs = _admit(arena, 2)
    owner = arena.pin_exact(refs)
    before = tuple(arena.snapshot(owner, ref) for ref in refs)
    lazy = arena.lazy_roots((owner,), np.zeros(2, dtype=np.int64), refs)
    lazy.slot_matrix()
    _ = lazy[0]
    write = arena.prepare_transition(refs[:1], in_place_fields=(F0,), owner_pin=owner, copy_fields=policy)
    with pytest.raises(ValueError, match="rollback-guarded append"):
        arena.writable_roots(write)
    with pytest.raises(ValueError, match="rollback-guarded append"):
        arena.write_field(write, 0, F0)
    with pytest.raises(RuntimeError, match="in-place write"):
        lazy.slot_matrix()
    with pytest.raises(RuntimeError, match="in-place write"):
        _ = lazy[0]
    torch.testing.assert_close(arena.snapshot(owner, refs[1]), before[1], rtol=0, atol=0)
    arena.abort(write)
    torch.testing.assert_close(arena.snapshot(owner, refs[0]), before[0], rtol=0, atol=0)
    arena.wait_release(arena.release_pin(owner))
    arena.retire(refs)


def test_snapshot_waits_for_mapped_host_views_before_cloning(monkeypatch) -> None:
    arena = page_arena()
    refs = _admit(arena, 1)
    stream = Mock(cuda_stream=0)
    monkeypatch.setattr(arena, "_require_stream", lambda _: None)
    monkeypatch.setattr(arena, "_record", lambda _: None)
    monkeypatch.setattr("pllm.execution.ptts.page_bundle.stream_scope", lambda _: nullcontext())
    pin = arena.pin_exact(refs, stream)
    value = arena.borrow_field(pin, refs[0], F0)
    stream.synchronize.side_effect = lambda: value.fill_(7)
    snapshot = arena.snapshot(pin, refs[0])
    stream.synchronize.assert_called_once_with()
    torch.testing.assert_close(snapshot[0], torch.full_like(value, 7))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def test_copy_on_write_transition_keeps_the_pinned_version_unchanged() -> None:
    arena = page_arena()
    a, b = _admit(arena)
    pin = arena.pin_exact(StateRefs.of((a, b)))
    (old_a0,) = arena.snapshot(pin, a)[:1]
    update = arena.prepare_transition(StateRefs.of((a,)), fields=((F0,),))
    arena.write_field(update, 0, F0).add_(4)
    receipt = arena.publish(update)
    (new_a,) = receipt.after_refs
    assert new_a.version_id == 1
    assert arena.latest(a.lineage_id) == new_a and arena.latest(b.lineage_id) == b
    new_pin = arena.pin_exact(StateRefs.of((new_a,)))
    resource, slots = arena.slot_matrix(pin, pin.refs)
    assert resource == "dense_fast_weights"
    selected = pin.refs.take(np.array([1, 0, 1]))
    np.testing.assert_array_equal(arena.slot_matrix(pin, selected)[1], slots[[1, 0, 1]])
    with pytest.raises(KeyError):
        arena.slot_matrix(pin, new_pin.refs)
    both = arena.pin_exact(StateRefs.of((a, new_a)))
    _, versions = arena.slot_matrix(both, both.refs.take(np.array([1, 0])))
    assert versions[0, 0] != versions[1, 0]
    arena.wait_release(arena.release_pin(both))

    # Unwritten fields share storage; the written field got fresh pages.
    assert (
        arena.borrow_field(new_pin, new_a, LayoutFieldId(1)).data_ptr()
        == arena.borrow_field(pin, a, LayoutFieldId(1)).data_ptr()
    )
    assert arena.borrow_field(new_pin, new_a, F0).data_ptr() != arena.borrow_field(pin, a, F0).data_ptr()
    # An exact pin sees only its own version.
    with pytest.raises(KeyError):
        arena.borrow_field(pin, new_a, F0)
    torch.testing.assert_close(arena.snapshot(pin, a)[0], old_a0)
    torch.testing.assert_close(arena.snapshot(new_pin, new_a)[0], old_a0 + 4)


def test_retired_roots_hold_storage_until_pages_are_free() -> None:
    arena = page_arena()
    a, b = _admit(arena)
    pin = arena.pin_exact(StateRefs.of((a, b)))
    arena.retire(StateRefs.of((a, b)))
    assert arena.active_states == 2  # retired roots retain storage, not the admission budget
    replacement = arena.publish(arena.prepare_admission(("dense_fast_weights",)))
    with pytest.raises(RuntimeError):
        arena.prepare_admission(("dense_fast_weights",) * 2)
    arena.wait_release(arena.release_pin(pin))
    arena.retire(replacement.after_refs)
    assert arena.active_states == 0 and arena.free_pages == 6


def test_versions_stack_until_pool_exhaustion_and_pins_keep_their_version() -> None:
    arena = page_arena()
    write = arena.prepare_admission(("dense_fast_weights",) * 2)
    for index in range(2):
        arena.write_field(write, index, F0).fill_(0)
    published = arena.publish(write)
    current, idle = published.after_refs
    retained = []
    sequence = []
    for value in range(5):
        held = arena.pin_exact(StateRefs.of((current,)))
        retained.append(held)
        sequence.append(
            (
                published.operation_id,
                held.pin_id,
                current.version_id,
                int(arena.slot_matrix(held, held.refs)[1][0, 0]),
                arena.root(current).pages[0].generation,
            )
        )
        borrowed = arena.borrow_field(held, current, F0)
        torch.testing.assert_close(borrowed, torch.full_like(borrowed, float(value)))
        if value < 4:
            update = arena.prepare_transition(StateRefs.of((current,)), fields=((F0,),), copy_fields=CopyOnly(()))
            arena.write_field(update, 0, F0).fill_(value + 1)
            published = arena.publish(update)
            (current,) = published.after_refs
    # Recorded from the Python ledger: exact publication/pin/version/slot/generation order.
    assert sequence == [(1, 1, 0, 0, 0), (2, 2, 1, 2, 0), (3, 3, 2, 3, 0), (4, 4, 3, 4, 0), (5, 5, 4, 5, 0)]
    assert current.version_id == 4 and arena.free_pages == 0
    with pytest.raises(RuntimeError):
        arena.prepare_transition(StateRefs.of((current,)), fields=((F0,),))
    for value, held in enumerate(retained):
        borrowed = arena.borrow_field(held, held.refs[0], F0)
        torch.testing.assert_close(borrowed, torch.full_like(borrowed, float(value)))
    arena.wait_release(arena.release_pin(retained.pop(0)))
    update = arena.prepare_transition(StateRefs.of((current,)), fields=((F0,),))
    arena.abort(update)
    assert arena.free_pages == 1
    for held in retained:
        arena.wait_release(arena.release_pin(held))
    arena.retire(StateRefs.of((current, idle)))
    assert arena.active_states == 0 and arena.free_pages == 6


def test_multi_lineage_admission_failures_roll_back_atomically(monkeypatch: pytest.MonkeyPatch) -> None:
    arena = page_arena(heterogeneous=True)
    capacity = arena.free_pages
    with pytest.raises(RuntimeError):
        arena.prepare_admission(("dense_fast_weights",) * 3)
    assert arena.free_pages == capacity and arena.active_states == 0
    original_fill = torch.Tensor.index_fill_

    def fail_second_resource(tensor: torch.Tensor, *args: object) -> torch.Tensor:
        if tensor.shape[1:] == (2, 5):
            raise RuntimeError("injected initialization failure")
        return original_fill(tensor, *args)

    # Inject a torch failure so admission dies after the first resource is written.
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "index_fill_", fail_second_resource)
        with pytest.raises(RuntimeError):
            arena.prepare_admission(("dense_fast_weights", "global_factors"))
    assert arena.free_pages == capacity and arena.active_states == 0


def test_multi_resource_update_is_atomic_and_write_handles_are_single_use() -> None:
    arena = page_arena(heterogeneous=True)
    admitted = arena.publish(arena.prepare_admission(("dense_fast_weights", "global_factors")))
    refs = admitted.after_refs
    pin = arena.pin_exact(refs)
    before = tuple(arena.snapshot(pin, ref) for ref in refs)
    update = arena.prepare_transition(refs)
    arena.write_field(update, 0, F0).fill_(99)
    arena.abort(update)
    assert tuple(arena.latest(ref.lineage_id) for ref in refs) == tuple(refs)
    for ref, expected in zip(refs, before, strict=True):
        for actual, value in zip(arena.snapshot(pin, ref), expected, strict=True):
            torch.testing.assert_close(actual, value)
    update = arena.prepare_transition(refs)
    for index in range(2):
        arena.write_field(update, index, F0).fill_(index + 5)
    published = arena.publish(update)
    assert tuple(arena.latest(ref.lineage_id) for ref in refs) == tuple(published.after_refs)
    new_pin = arena.pin_exact(published.after_refs)
    for index, ref in enumerate(published.after_refs):
        actual = arena.snapshot(new_pin, ref)[0]
        torch.testing.assert_close(actual, torch.full_like(actual, index + 5))
    arena.wait_release(arena.release_pin(new_pin))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(published.after_refs)
    assert arena.active_states == 0


@pytest.mark.parametrize("lazy", (False, True))
def test_deferred_field_slots_preserve_raw_read_and_write(lazy):
    arena = page_arena()
    write = arena.prepare_transition(_admit(arena, 2), copy_fields=DeferCopies())
    if lazy:
        roots = arena.lazy_roots((write,), np.zeros(2, dtype=np.int64), write.after_refs)
        pool, slots = roots.field_slots(F0)
    else:
        pool, slots = arena.field_slots((write,), write.after_refs, F0)
    for index, slot in enumerate(slots):
        torch.testing.assert_close(pool[slot], torch.full_like(pool[slot], index + 1))
        pool[slot].fill_(23 + index)
    refs = arena.publish(write).after_refs
    pin = arena.pin_exact(refs)
    for index, ref in enumerate(refs):
        torch.testing.assert_close(arena.snapshot(pin, ref)[0], torch.full_like(pool[slots[index]], 23 + index))
    arena.wait_release(arena.release_pin(pin))
    arena.retire(refs)


def test_deferred_overwrite_preserves_pins_abort_and_unvisited_fields() -> None:
    arena = page_arena()
    refs = _admit(arena, 1)
    pin = arena.pin_exact(refs)
    original = arena.snapshot(pin, refs[0])
    resource, before = arena.slot_matrix(pin, refs)
    for abort in (True, False):
        write = arena.prepare_transition(refs, copy_fields=DeferCopies())
        _, after = arena.slot_matrix(write, write.after_refs)
        deferred = write.deferred
        assert deferred is not None
        src, dst = int(before[0, 0]), int(after[0, 0])
        assert src != dst
        assert deferred.slots(resource, 0, dst, False) == (src, -1)
        assert deferred.slots(resource, 0, dst, True) == (src, dst)
        arena.field_pool(resource, F0)[dst].fill_(23)
        assert deferred.slots(resource, 0, dst, True) == (dst, dst)
        # Poison an unvisited destination: publishing a partial projection must inherit its source.
        arena.field_pool(resource, LayoutFieldId(1))[after[0, 1]].fill_(99)
        if abort:
            arena.abort(write)
            assert arena.latest(refs[0].lineage_id) == refs[0]
        else:
            receipt = arena.publish(write)
            current = arena.pin_exact(receipt.after_refs)
            actual = arena.snapshot(current, current.refs[0])
            torch.testing.assert_close(actual[0], torch.full_like(actual[0], 23))
            torch.testing.assert_close(actual[1:], original[1:])
            arena.wait_release(arena.release_pin(current))
            arena.retire(receipt.after_refs)
        torch.testing.assert_close(arena.snapshot(pin, pin.refs[0]), original)
    arena.wait_release(arena.release_pin(pin))


def test_clock_rotates_across_fenced_slots_and_skips_pins() -> None:
    from pllm import _core

    ledger = _core.SlotLedger([3])
    events = np.empty(0, dtype=np.int64)

    def allocate(count):
        slots, _, waits, _ = ledger.allocate(0, count, events)
        return slots.tolist(), waits.tolist()

    def release(slot, event):
        ledger.release(np.array([[slot]], dtype=np.int64), event, events)

    for event, expected in enumerate((0, 1, 2, 0), 1):
        assert allocate(0) == ([], [])
        assert allocate(1) == ([expected], [1] if event == 4 else [])
        release(expected, event)
    assert allocate(2) == ([1, 2], [2, 3])
    ledger.hold(np.array([[1]], dtype=np.int64))
    release(1, 0)
    release(2, 5)
    # Slot 1 stays pinned while the hand wraps across it.
    assert allocate(1) == ([0], [4])
    release(0, 6)
    assert allocate(1) == ([2], [5])
    release(2, 0)
    # Hand is at 0, fenced. The later ready slot wins even in a mixed batch.
    assert allocate(2) == ([2, 0], [6])
    release(0, 0)
    release(1, 0)
    assert allocate(1) == ([1], [])


def test_invalid_batch_leaves_pages_and_lineages_unchanged():
    arena = page_arena()
    refs = _admit(arena)
    unknown = replace(refs, lineages=np.full_like(refs.lineages, 999))
    stale = replace(refs, versions=refs.versions + 1)
    bad_row = replace(refs, rows=np.array([0, -1], dtype=np.int64))
    free = arena.free_pages
    for invalid in (unknown, StateRefs.join((refs[:1], unknown[:1])), stale, bad_row):
        for action in (arena.prepare_transition, arena.pin_exact):
            with pytest.raises((ValueError, KeyError)):
                action(invalid)
    duplicates = refs.take([0, 0])
    with pytest.raises(ValueError):
        arena.prepare_transition(duplicates)
    pin = arena.pin_exact(duplicates)
    assert arena.slot_matrix(pin, duplicates)[1].tolist() == [arena.root(refs[0]).slots.tolist()] * 2
    arena.release_pin(pin)
    assert arena.free_pages == free
    arena.abort(arena.prepare_transition(refs))
    arena.retire(refs)


def test_token_ids_collide_only_within_the_issuing_arena():
    left, right = page_arena(), page_arena()
    refs = _admit(left, 1)
    other = _admit(right, 1)
    pin, own = left.pin_exact(refs), right.pin_exact(other)
    write, private = left.prepare_transition(refs), right.prepare_transition(other)
    wrong_stream = Mock(cuda_stream=0)
    with pytest.raises(RuntimeError):
        left.abort(replace(write, stream=wrong_stream))
    with pytest.raises(RuntimeError):
        left.slot_matrix(replace(pin, stream=wrong_stream), refs)
    assert pin.pin_id == own.pin_id and write.operation_id == private.operation_id
    for action in (
        lambda: right.release_pin(pin),
        lambda: right.slot_matrix(pin, refs),
        lambda: right.publish(write),
        lambda: right.abort(write),
        lambda: right.slot_matrix(write, write.after_refs),
        lambda: right.send_field(pin, refs[0], F0, Mock(), 0),
    ):
        with pytest.raises(ValueError, match="another arena"):
            action()
    for arena, token, reader, states in ((left, write, pin, refs), (right, private, own, other)):
        arena.abort(token)
        arena.release_pin(reader)
        arena.retire(states)


def test_exported_owner_forces_copy_until_remote_ack(monkeypatch):
    arena = page_arena()
    refs = _admit(arena, 1)
    stream = Mock(cuda_stream=0)
    monkeypatch.setattr(arena, "_require_stream", lambda _: None)
    monkeypatch.setattr(arena, "_record", lambda _: None)
    monkeypatch.setattr("pllm.execution.ptts.page_bundle.stream_scope", lambda _: nullcontext())
    pin = arena.pin_exact(refs, stream)
    channel = Mock()
    monkeypatch.setattr("pllm.execution.ptts.page_bundle.CudaIpcStorage.export", lambda *_: None)
    arena.send_field(pin, refs[0], F0, channel, 0)
    write = arena.prepare_transition(refs, stream, owner_pin=pin, in_place_fields=(F0,))
    assert arena.slot_matrix(write, write.after_refs)[1][0, 0] != arena.root(refs[0]).slots[0]
    arena.publish(write)
    receipt = arena.release_pin(pin)
    channel.poll.return_value = False
    assert not arena.release_complete(receipt)
    channel.poll.return_value = True
    channel.recv_bytes.return_value = channel.send_bytes.call_args.args[0]
    assert arena.release_complete(receipt)
    arena.retire(write.after_refs)


def test_abort_callback_failure_releases_native_write():
    arena = page_arena()
    refs = _admit(arena, 1)
    write = arena.prepare_transition(refs, in_place_fields=(F0,))
    assert write.reuse is not None
    write.reuse.abort_callbacks.append(Mock(side_effect=RuntimeError("rollback callback")))
    with pytest.raises(RuntimeError, match="rollback callback"):
        arena.abort(write)
    arena.abort(arena.prepare_transition(refs))
    arena.retire(refs)
