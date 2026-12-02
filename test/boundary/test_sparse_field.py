"""Generic entry COW, indexed FX contracts, author advice and structured results."""

from __future__ import annotations

# Boundary tests inspect executor ownership and report builders.
# pyright: reportPrivateUsage=false
import subprocess
import sys
from dataclasses import replace
from typing import Any, NamedTuple, cast

import pytest
import torch

import pllm
from pllm.contracts.parameter_overlay import FieldView
from pllm.contracts.semantic_graph import StateResource, TaskSymbol
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType, TensorFieldSpec, TensorLayoutSpec
from pllm.contracts.write_contract import INDEXED_SPARSE, OVERWRITE
from pllm.execution.cross_step import analyze_pure_transition
from pllm.execution.declaration import Dimensions
from pllm.execution.model_sites import ResultInput, StateInput
from pllm.execution.ptts.slot_pools import PageSlot, SlotPools
from pllm.execution.residual_state import StepMemory, _slice_result
from pllm.execution.sparse_field import SparseFieldPool, sparse_tensor, sparse_version
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.workload_lowering import lower_workload
from pllm.explanation import _advice
from pllm.workload import read_workload


@pytest.mark.parametrize("dim,expected", [(None, None), (0, 0), (-4, 0), (-1, 3), (3, 3)])
def test_field_axis_validation_and_layout(dim: int | None, expected: int | None) -> None:
    field = pllm.Field((128, 4, 16, 16), sparse_dim=dim)
    assert field.size(3, 4) == (128, 4, 16, 16) and field.sparse_dim == expected
    spec = TensorFieldSpec(LayoutFieldId(0), field.size(3, 4), TensorDType.FLOAT32, 16, dim)
    assert spec.sparse_dim == expected
    assert pllm.Field((3,)).sparse_dim is None


@pytest.mark.parametrize("dim", [-5, 4, True, 0.5, "0"])
def test_invalid_sparse_axis(dim: Any) -> None:
    with pytest.raises(ValueError, match="sparse_dim must be an integer"):
        pllm.Field((128, 4, 16, 16), sparse_dim=dim)
    with pytest.raises(ValueError, match="sparse_dim"):
        TensorFieldSpec(LayoutFieldId(0), (128, 4, 16, 16), TensorDType.FLOAT32, 16, dim)


def test_callable_shape_and_scalar_validation() -> None:
    field = pllm.Field(lambda inputs, outputs: (inputs, outputs), sparse_dim=-2)
    assert field.size(3, 4) == (3, 4)
    with pytest.raises(ValueError, match="sparse_dim"):
        pllm.Field(lambda inputs, outputs: (inputs,), sparse_dim=1).size(3, 4)
    with pytest.raises(ValueError, match="sparse_dim"):
        pllm.Field((), sparse_dim=0)


def test_two_of_128_entry_cow_and_recycling() -> None:
    initial = torch.arange(128 * 4 * 16 * 16, dtype=torch.float32).reshape(128, 4, 16, 16)
    pool = SparseFieldPool(initial, capacity=130)
    before = pool.initial_version()
    ids = torch.tensor([3, 79])
    values = torch.full((2, 4, 16, 16), -7.0)
    after = pool.write_entries(before, ids, values)
    mask = torch.ones(128, dtype=torch.bool)
    mask[ids] = False
    assert torch.equal(before.slots[mask], after.slots[mask])
    assert torch.all(before.slots[ids] != after.slots[ids])
    assert pool.free_count == 0 and pool.written_entries == 2
    assert pool.written_bytes == 8192 == initial.numel() * initial.element_size() // 64
    assert pool.copied_entries == 2 and pool.copied_bytes == 8192
    assert pool.materialized_entries == 0
    torch.testing.assert_close(pool.read_entries(after, ids), values)
    torch.testing.assert_close(pool.read_entries(before, ids), initial[ids])
    after.release()
    assert pool.free_count == 2
    replacement = pool.write_entries(before, ids, values + 1)
    torch.testing.assert_close(pool.materialize(before), initial)
    replacement.release()
    before.release()
    assert pool.free_count == 130
    with pytest.raises(ValueError, match="released"):
        pool.materialize(before)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_axis_views_duplicate_ids_and_dense_fallback(dim: int) -> None:
    initial = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    axis = dim % initial.ndim
    pool = SparseFieldPool(initial, dim, capacity=4 * initial.shape[axis])
    before = pool.initial_version()
    ids = torch.tensor([1, 1, 2])
    entries = torch.full((3, *pool.entry_shape), -2.0)
    entries[1].fill_(5)
    after = pool.write_entries(before, ids, entries)
    expected = initial.clone().movedim(axis, 0)
    expected[1], expected[2] = entries[1], entries[2]
    torch.testing.assert_close(pool.materialize(after), expected.movedim(0, axis))
    assert pool.written_entries == 2
    dense = pool.write_dense(after, initial * 0.99)
    torch.testing.assert_close(pool.materialize(dense), initial * 0.99, rtol=0, atol=0)
    torch.testing.assert_close(pool.materialize(before), initial)
    assert pool.dense_fallbacks == 1 and pool.written_entries == 2 + pool.count


def test_nonleading_advanced_index_can_flatten_as_dense_view() -> None:
    dense = torch.arange(32).reshape(4, 8, 1)
    pool = SparseFieldPool(dense, 1)
    bank = sparse_tensor(pool.initial_version())
    ids = torch.tensor([2, 0])
    result = bank[:, ids]
    expected = dense[:, ids]
    assert result.stride() == expected.stride()
    torch.testing.assert_close(result.view(-1), expected.view(-1))
    assert pool.materialized_entries == 0


@pytest.mark.parametrize("op", ["index_copy", "index_copy_"])
@pytest.mark.parametrize("index", [1, [1]])
@pytest.mark.parametrize("source", [7, [7]])
def test_vector_index_copy_single_entry(op, index, source):
    dense = torch.arange(3)
    pool = SparseFieldPool(dense, 0)
    bank = sparse_tensor(pool.initial_version())
    index, source = torch.tensor(index), torch.tensor(source)
    result = getattr(bank, op)(0, index, source)
    version = sparse_version(result)
    assert version is not None and pool.written_entries == 1 and pool.materialized_entries == 0
    torch.testing.assert_close(pool.materialize(version), getattr(dense, op)(0, index, source))
    assert (result is bank) == (op == "index_copy_")


@pytest.mark.parametrize("op", ["index_copy", "index_copy_"])
@pytest.mark.parametrize(
    ("shape", "dim", "index", "source"),
    [
        ((3,), 2, 1, 7),
        ((3,), -2, 1, 7),
        ((3,), 0, 1, [7, 8]),
        ((3,), 0, [0, 1], 7),
        ((3,), 0, 1, [[7]]),
        ((3, 2), 0, 1, 7),
        ((3, 2), 0, 1, [7, 8]),
        ((3, 2), 0, 1, [[7]]),
    ],
)
def test_invalid_sparse_index_copy_matches_dense(op, shape, dim, index, source):
    dense = torch.zeros(shape, dtype=torch.long)
    bank = sparse_tensor(SparseFieldPool(dense, 0).initial_version())
    index, source = torch.tensor(index), torch.tensor(source)
    with pytest.raises((RuntimeError, IndexError)) as error:
        getattr(dense, op)(dim, index, source)
    with pytest.raises(type(error.value)):
        getattr(bank, op)(dim, index, source)


@pytest.mark.parametrize("op", ["index_copy", "index_copy_"])
def test_index_copy_int32_matches_dense_error(op):
    dense = torch.arange(3)
    bank = sparse_tensor(SparseFieldPool(dense, 0).initial_version())
    index, source = torch.tensor(1, dtype=torch.int32), torch.tensor(7)
    with pytest.raises(RuntimeError) as error:
        getattr(dense, op)(0, index, source)
    with pytest.raises(type(error.value)) as sparse_error:
        getattr(bank, op)(0, index, source)
    assert str(sparse_error.value) == str(error.value)


@pytest.mark.parametrize("op", ["index_copy_", "index_put_"])
@pytest.mark.parametrize(
    "arguments",
    [
        lambda value, index: (index, value),
        lambda value, index: (index, value.detach()),
        lambda value, index: (index, value.view(-1)),
        lambda value, index: (value, index),
        lambda value, index: (value, value),
    ],
    ids=["source", "detached_source", "view_source", "index", "both"],
)
def test_in_place_index_overlap_matches_dense_error(op, arguments):
    dense = torch.arange(3)
    bank = sparse_tensor(SparseFieldPool(dense, 0).initial_version())
    index = torch.tensor([2, 1, 0])

    def write(value):
        ids, source = arguments(value, index)
        if op == "index_put_":
            value.index_put_((ids,), source)
        else:
            value.index_copy_(0, ids, source)

    with pytest.raises(RuntimeError) as error:
        write(dense)
    with pytest.raises(type(error.value)) as sparse_error:
        write(bank)
    assert str(sparse_error.value) == str(error.value)


@pytest.mark.parametrize("in_place", [False, True])
def test_scalar_index_copy_on_sparse_axis(in_place: bool) -> None:
    dense = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    pool = SparseFieldPool(dense, 1)
    bank = sparse_tensor(pool.initial_version())
    index, source = torch.tensor(1), torch.ones(2, 1)
    result = bank.index_copy_(1, index, source) if in_place else bank.index_copy(1, index, source)
    version = sparse_version(result)
    assert version is not None and pool.written_entries == 1 and pool.materialized_entries == 0
    expected = dense.index_copy(1, index, source)
    torch.testing.assert_close(pool.materialize(version), expected)
    if in_place:
        assert result is bank
    else:
        before = sparse_version(bank)
        assert before is not None
        torch.testing.assert_close(pool.materialize(before), dense)


@pytest.mark.parametrize("put", [False, True])
def test_ordinary_pytorch_ops_and_fx(put: bool) -> None:
    initial = torch.arange(512, dtype=torch.float32).reshape(128, 4)
    ids, values = torch.tensor([3, 71]), torch.full((2, 4), -3.0)

    def step(value: torch.Tensor, dirty: torch.Tensor, updates: torch.Tensor) -> Any:
        updated = value.index_put((dirty,), updates) if put else value.index_copy(0, dirty, updates)
        return value[dirty], {"bank": updated}

    analysis = analyze_pure_transition(step, (initial, ids, values), state_fields=("bank",), sparse_dims={"bank": 0})
    assert analysis.source is not None and analysis.dense_fallbacks == ()
    assert analysis.write_contract.mode("bank") == INDEXED_SPARSE(0, 2)
    pool = SparseFieldPool(initial)
    old = pool.initial_version()
    output, updated = step(sparse_tensor(old), ids, values)
    torch.testing.assert_close(output, initial[ids])
    version = sparse_version(updated["bank"])
    assert version is not None
    assert pool.materialized_entries == 0 and pool.written_entries == 2
    torch.testing.assert_close(pool.materialize(version), step(initial, ids, values)[1]["bank"])
    torch.testing.assert_close(pool.materialize(old), initial)


def test_dense_fx_reason_and_tensor_math() -> None:
    initial = torch.randn(128, 4)

    def dense(value: torch.Tensor) -> Any:
        return value[:1], {"bank": 0.99 * value}

    analysis = analyze_pure_transition(dense, (initial,), state_fields=("bank",), sparse_dims={"bank": 0})
    assert analysis.write_contract.mode("bank") == OVERWRITE
    assert analysis.dense_fallbacks and analysis.dense_fallbacks[0][0] == "bank"
    pool = SparseFieldPool(initial)
    before = pool.initial_version()
    _, state = dense(sparse_tensor(before))
    after = pool.write_dense(before, state["bank"])
    torch.testing.assert_close(pool.materialize(after), 0.99 * initial, rtol=0, atol=0)
    torch.testing.assert_close(pool.materialize(before), initial)


class IndexedMemory(pllm.Workload):
    memory = pllm.RequestState(fields={"bank": pllm.Field((128, 4, 16, 16), torch.float32, sparse_dim=0)})

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        bank: torch.Tensor = pllm.parameter("memory", "bank"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ids = torch.tensor([2, 9], device=x.device)
        values = torch.ones((2, 4, 16, 16), device=x.device) * x.sum()
        return x + y, {"bank": bank.index_copy(0, ids, values)}


class DenseMemory(IndexedMemory):
    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self: IndexedMemory,
        x: torch.Tensor,
        y: torch.Tensor,
        bank: torch.Tensor = pllm.parameter("memory", "bank"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return x + y, {"bank": bank * 0.99}


class PageMemory(IndexedMemory):
    memory = pllm.RequestState(fields={"bank": pllm.Field((128, 4, 16, 16), torch.float32)})


def _binding(owner: pllm.Workload) -> TensorDeclaration:
    binding = TensorDeclaration("generic", Dimensions(3, 16, layer_count=2))
    lower_workload(read_workload(owner), binding)
    return binding


def test_bound_indexed_contract_step_memory_and_hints() -> None:
    binding = _binding(IndexedMemory())
    rewrite = binding.sites.rewrites[0]
    memory = rewrite.memory
    assert isinstance(memory, StepMemory) and memory.recurrence is not None
    assert memory.recurrence.write_contract.mode("bank") == INDEXED_SPARSE(0, 2)
    assert memory.sparse_dims == (("bank", 0),)
    x = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    initial = torch.zeros(128, 4, 16, 16)
    output, state = memory.run(rewrite, rewrite.places[0], {"bank": initial}, x, x)
    torch.testing.assert_close(output, x + x)
    version = sparse_version(state["bank"])
    assert version is not None and version.pool.written_entries == 10
    assert version.pool.materialized_entries == 0
    torch.testing.assert_close(
        version.pool.read_entries(version, torch.tensor([2, 9])), torch.ones(2, 4, 16, 16) * x[-1].sum()
    )
    assert _advice(binding, {}) == ()
    automatic = _binding(PageMemory())
    assert automatic.layout_decisions["memory", 0].origin == "inferred"
    assert _advice(automatic, {}) == ()
    warning = _advice(_binding(DenseMemory()), {})[0]
    assert "bypassed sparse_dim=0" in warning.summary and "128 entries" in warning.summary
    assert "index_copy or index_put" in warning.suggestion
    assert "CUDA graph sparse pools" in warning.expected_benefit


def test_ptts_private_pages_share_entries_and_preserve_pinned_source() -> None:
    layout = TensorLayoutSpec("generic", (TensorFieldSpec(LayoutFieldId(0), (128, 4), TensorDType.FLOAT32, 16, 0),))
    storage = SlotPools(layout, (3,), torch.device("cpu"))
    slots, generations = storage.allocate(0, 2, None)
    before = storage.tensor(0, PageSlot(int(slots[0]), int(generations[0])))
    before.fill_(1)
    storage.copy_from(0, storage.leased_tensors[0], torch.tensor([slots[0]]), torch.tensor([slots[1]]))
    after = storage.tensor(0, PageSlot(int(slots[1]), int(generations[1])))
    old, new = sparse_version(before), sparse_version(after)
    assert old is not None and new is not None
    assert torch.equal(old.slots, new.slots)
    pool = old.pool
    count = pool.written_entries
    after.copy_(after.index_copy(0, torch.tensor([3, 79]), torch.full((2, 4), 9.0)))
    new = sparse_version(after)
    assert new is not None and pool.written_entries - count == 2
    torch.testing.assert_close(pool.materialize(old), torch.ones(128, 4))
    assert int((old.slots == new.slots).sum()) == 126
    dense = storage.dense_pool(0)
    torch.testing.assert_close(dense[slots[1], [3, 79]], torch.full((2, 4), 9.0))


class RoutedRows(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor


class RowResults(pllm.Workload):
    @pllm.on_layer(layers=(1,), offset=-1)
    def tuple_rows(self, x: torch.Tensor = pllm.residual()) -> tuple[torch.Tensor, torch.Tensor]:
        return x[:, :1].long(), x * 0.5

    @pllm.on_layer(layers=(1,), offset=-1)
    def dict_rows(self, x: torch.Tensor = pllm.residual()) -> dict[str, Any]:
        return {"rows": [RoutedRows(x[:, :1].long(), x * 0.5)], "tag": "rows"}


@pytest.mark.parametrize("structured", [False, True])
def test_structured_on_layer_results_chunks_and_remainder(structured: bool) -> None:
    owner = RowResults()
    x = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    result = owner.dict_rows(x) if structured else owner.tuple_rows(x)
    source = ResultInput(TaskSymbol("route"))
    carry = StateInput(StateResource("memory"), FieldView(LayoutFieldId(0), 0, (3,)), True)
    calls: list[int] = []

    def step(x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor, route: Any) -> Any:
        calls.append(len(x))
        ids, weights = route["rows"][0] if structured else route
        assert len(ids) == len(weights) == len(x)
        torch.testing.assert_close(ids, x[:, :1].long())
        return x + y + weights, {"bank": bank + weights.sum(0)}

    base = _binding(IndexedMemory()).sites.rewrites[0]
    rewrite = replace(base, write=step, inputs=(("bank", carry), ("route", source)))
    memory = StepMemory((("bank", carry),), chunk=4, rule=step)
    output, state = memory.run(rewrite, rewrite.places[0], {"bank": torch.zeros(3)}, x, x, {source: result})
    assert calls == [4, 4, 1, 1]
    torch.testing.assert_close(output, 2.5 * x)
    torch.testing.assert_close(state["bank"], (0.5 * x).sum(0))
    if structured:
        sliced = cast(dict[str, Any], _slice_result(result, 8, 10))
        assert isinstance(sliced["rows"][0], RoutedRows) and sliced["tag"] == "rows"


def test_ptts_schedule_publication_and_reused_slots() -> None:
    from pllm.contracts.packed_rows import label_rows
    from pllm.contracts.request_identity import RequestIdentity
    from pllm.execution.residual_state_schedule import StepMemorySchedule
    from pllm.execution.step_input import StepInput
    from pllm.testing import backend_facts, compile_execution

    facts = backend_facts(3, layer_count=1, max_rows=8, pages=16, memory_bytes=32 << 20)
    with compile_execution(IndexedMemory(), facts) as execution:
        identity = RequestIdentity("request", 0, 0)
        execution.admit((identity,))
        (rewrite,) = execution.math.model_sites
        assert isinstance(rewrite.memory, StepMemory)
        schedule = StepMemorySchedule(rewrite, execution.arena, 1, 8)
        storage = execution.arena.pools[rewrite.memory.carry.resource]
        assert 0 in storage.sparse
        pool = storage.sparse[0]
        snapshots: list[torch.Tensor] = []
        for step_id in range(20):
            rows = label_rows((identity,), [1], [1], [step_id], step_id)
            context = execution.start_step(StepInput(rows.row_batch, rows))
            execution.advance_to(context, "model.execute")
            schedule.prepare(rows.row_batch, context)
            before = pool.written_entries
            x = torch.full((1, 3), float(step_id + 1))
            torch.testing.assert_close(schedule(x, x, ()), 2 * x)
            assert pool.written_entries - before == 2
            execution.advance_to(context, "next.prepare")
            execution.finish_step(context)
            (ref,) = execution.latest((identity,))
            (snapshot,) = execution.snapshot(ref)
            snapshots.append(snapshot)
            torch.testing.assert_close(snapshot[[2, 9]], torch.full((2, 4, 16, 16), x.sum().item()))
            torch.testing.assert_close(snapshot[[0, 1]], torch.zeros(2, 4, 16, 16))

        for index, snapshot in enumerate(snapshots):
            torch.testing.assert_close(snapshot[[2, 9]], torch.full((2, 4, 16, 16), 3.0 * (index + 1)))


def test_explicit_indexed_hint_and_layout_identity() -> None:
    from pllm.contracts.tensor_layout import StateTensorLayout, TensorLayoutRequest
    from pllm.execution.scheduler import intern_tensor_layouts

    class ContractMemory(PageMemory):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        @pllm.op_contract(writes="indexed", dim=-4, max_writes=2)
        def step(
            self: IndexedMemory,
            x: torch.Tensor,
            y: torch.Tensor,
            bank: torch.Tensor = pllm.parameter("memory", "bank"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return IndexedMemory.step(self, x, y, bank)

    automatic = _binding(ContractMemory())
    assert automatic.layout_decisions["memory", 0].origin == "inferred"
    assert _advice(automatic, {}) == ()
    dense = TensorLayoutSpec("bank", (TensorFieldSpec(LayoutFieldId(0), (128, 4), TensorDType.FLOAT32, 16),))
    sparse = replace(dense, fields=(replace(dense.fields[0], sparse_dim=0),))
    request = TensorLayoutRequest((StateTensorLayout("dense", dense), StateTensorLayout("sparse", sparse)))
    decision = intern_tensor_layouts(request)
    assert decision.bindings[0].layout_id != decision.bindings[1].layout_id


def test_nonleading_axis_tensor_read_does_not_materialize() -> None:
    initial = torch.arange(512, dtype=torch.float32).reshape(4, 128)
    pool = SparseFieldPool(initial, dim=1)
    version = pool.initial_version()
    value = sparse_tensor(version)
    ids = torch.tensor([2, 79])
    torch.testing.assert_close(value[:, ids], initial[:, ids])
    torch.testing.assert_close(value.index_select(1, ids), initial.index_select(1, ids))
    updated = value.index_copy(1, ids, torch.full((4, 2), -1.0))
    result = sparse_version(updated)
    assert result is not None and pool.materialized_entries == 0 and pool.written_entries == 2
    torch.testing.assert_close(pool.materialize(result), initial.index_copy(1, ids, torch.full((4, 2), -1.0)))


def test_step_memory_dense_fallback_preserves_exact_math() -> None:
    rewrite = _binding(DenseMemory()).sites.rewrites[0]
    memory = rewrite.memory
    assert isinstance(memory, StepMemory)
    initial = torch.arange(128 * 4 * 16 * 16, dtype=torch.float32).reshape(128, 4, 16, 16)
    x = torch.ones(3, 3)
    _, final = memory.run(rewrite, rewrite.places[0], {"bank": initial}, x, x)
    version = sparse_version(final["bank"])
    assert version is not None and version.pool.dense_fallbacks == 3
    assert version.pool.written_entries == 3 * 128
    torch.testing.assert_close(version.pool.materialize(version), ((initial * 0.99) * 0.99) * 0.99, rtol=0, atol=0)


def test_sparse_pool_invalid_and_empty_updates_are_atomic() -> None:
    pool = SparseFieldPool(torch.ones(128, 4), capacity=130)
    version = pool.initial_version()
    with pytest.raises(IndexError, match="out of range"):
        pool.write_entries(version, torch.tensor([128]), torch.zeros(1, 4))
    with pytest.raises(ValueError, match="entry shape"):
        pool.write_entries(version, torch.tensor([3]), torch.zeros(1, 3))
    with pytest.raises(ValueError, match="one-dimensional integer"):
        pool.read_entries(version, torch.tensor([1.5]))
    assert pool.free_count == 2 and pool.written_entries == 0
    updated = pool.write_entries(version, torch.empty(0, dtype=torch.long), torch.empty(0, 4))
    assert torch.equal(updated.slots, version.slots) and pool.free_count == 2
    with pytest.raises(RuntimeError, match="pool is full"):
        pool.write_entries(version, torch.tensor([1, 2, 3]), torch.zeros(3, 4))
    torch.testing.assert_close(pool.materialize(version), torch.ones(128, 4))


@pytest.mark.parametrize("dense", [False, True])
def test_explain_result_renders_sparse_advice(dense: bool) -> None:
    from pllm.backends.vllm.model_shape import ModelShape
    from pllm.explanation import explain_facts
    from pllm.testing import backend_facts

    facts = backend_facts(3, layer_count=1, vocab_size=16, max_rows=8, pages=16, memory_bytes=32 << 20)
    report = explain_facts(
        DenseMemory() if dense else PageMemory(),
        pllm.ModelConfig("generic", dtype="float32", max_num_seqs=1),
        ModelShape("GenericDecoder", 3, 1, 16, 16, ()),
        facts,
        (),
    )
    rendered = str(report)
    if dense:
        assert report.advice
        assert "bypassed sparse_dim=0" in rendered
        assert "[sparse_dim=0, explicit]" in rendered
    else:
        assert not report.advice
        assert "[sparse_dim=0, inferred]" in rendered


class StructuredMemory(pllm.Workload):
    memory = pllm.RequestState(fields={"bank": (3,)}, dtype=torch.float32)

    def __init__(self, structured: bool) -> None:
        self.structured = structured

    @pllm.on_layer(layers=(1,), offset=-1)
    def route(self, x: torch.Tensor = pllm.residual()) -> Any:
        rows = RoutedRows(x[:, :1].long(), x * 0.5)
        return {"rows": [rows]} if self.structured else tuple(rows)

    @pllm.custom_residual(site="mlp", layers=(1,), state="memory")
    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        bank: torch.Tensor = pllm.parameter("memory", "bank"),
        route: Any = pllm.result("route"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, weights = route["rows"][0] if self.structured else route
        return x + y + weights, {"bank": bank + weights.sum(0)}

    @step.chunk_rule(chunk=4)
    def block(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        bank: torch.Tensor = pllm.parameter("memory", "bank"),
        route: Any = pllm.result("route"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.step(x, y, bank, route)


@pytest.mark.parametrize("structured", [False, True])
def test_structured_results_bind_and_flow_through_model_buffers(structured: bool) -> None:
    from pllm.backends.vllm.model_sites import ModelSites
    from pllm.execution.model_sites import EarlierInput
    from pllm.execution.residual_state_schedule import StepMemorySchedule

    owner = StructuredMemory(structured)
    rewrite = _binding(owner).sites.rewrites[0]
    memory = rewrite.memory
    assert isinstance(memory, StepMemory)
    (source,) = rewrite.results
    assert source.producer is not None and source.row_bytes == 20
    x = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    sites = object.__new__(ModelSites)
    sites._result_sources = (source,)
    sites._prefetch = {}
    sites.result_values = {source: source.allocate(10, "cpu")}
    sites.count, sites.rows = 10, None
    sites.earlier_values = {item: x for _, item in source.producer.inputs if isinstance(item, EarlierInput)}
    sites.produce(("mlp", 0))
    result = sites.result(source)
    output, terminal = memory.run(rewrite, rewrite.places[0], {"bank": torch.zeros(3)}, x, x, {source: result})
    torch.testing.assert_close(output, 2.5 * x)
    torch.testing.assert_close(terminal["bank"], (0.5 * x).sum(0))
    if structured:
        assert isinstance(result["rows"][0], RoutedRows)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    from torch.utils._pytree import tree_map

    def lane(t: torch.Tensor) -> torch.Tensor:
        return t.unsqueeze(0)

    state, padded = schedule.counted(
        {"bank": torch.zeros(1, 3)}, x[None], x[None], torch.tensor([7]), {source: tree_map(lane, result)}
    )
    torch.testing.assert_close(padded[0, :7], 2.5 * x[:7])
    torch.testing.assert_close(state["bank"][0], (0.5 * x[:7]).sum(0))


def test_sparse_views_preserve_mutations_and_clones_stay_isolated() -> None:
    pool = SparseFieldPool(torch.zeros(8, 3), dim=0, capacity=48)
    v0 = pool.initial_version()
    bank = sparse_tensor(v0)
    cloned = bank.clone()
    bank[0].fill_(7.0)
    torch.testing.assert_close(bank[torch.tensor([0])], torch.full((1, 3), 7.0))
    bank.view(-1)[3:6].fill_(5.0)
    torch.testing.assert_close(bank[torch.tensor([1])], torch.full((1, 3), 5.0))
    bank[:].fill_(2.0)
    torch.testing.assert_close(bank[torch.tensor([0, 7])], torch.full((2, 3), 2.0))
    bank.detach().fill_(9.0)
    torch.testing.assert_close(bank[torch.tensor([3])], torch.full((1, 3), 9.0))
    # Prior clone remains completely untouched by mutations on bank and its views.
    torch.testing.assert_close(cloned[torch.tensor([0, 1, 3, 7])], torch.zeros(4, 3))


def test_simultaneous_swap_and_dense_fallback_capacity_in_sparse_schedule() -> None:
    from types import SimpleNamespace

    from pllm.execution.ptts.slot_pools import SlotPools
    from pllm.execution.residual_state_schedule import StepMemorySchedule

    class SwapMemory(pllm.Workload):
        memory = pllm.RequestState(
            fields={
                "a": pllm.Field((4, 3), dtype=torch.float32, sparse_dim=0),
                "b": pllm.Field((4, 3), dtype=torch.float32, sparse_dim=0),
            }
        )

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return x + y, {"a": b, "b": a}

    owner = SwapMemory()
    binding = _binding(owner)
    rewrite = binding.sites.rewrites[0]
    layout = next(item.layout for item in binding.layouts.layouts if item.resource == "memory")

    def make_arena(pool_set: SlotPools) -> Any:
        def field_pool(_resource: str, field: int) -> torch.Tensor:
            return pool_set.tensors[field]

        return SimpleNamespace(pools={"memory": pool_set}, field_pool=field_pool)

    pools = SlotPools(layout, (2, 2), torch.device("cpu"))
    pools.sparse_view(0, 0).copy_(torch.full((4, 3), 1.0))
    pools.sparse_view(1, 0).copy_(torch.full((4, 3), 2.0))
    pools.sparse_view(0, 1).copy_(torch.full((4, 3), 3.0))
    pools.sparse_view(1, 1).copy_(torch.full((4, 3), 4.0))
    schedule = StepMemorySchedule(rewrite, make_arena(pools), requests=1, rows=3)
    schedule._counts = (1,)
    schedule.table = torch.tensor([[0], [1], [0], [0]], dtype=torch.long)
    schedule.rows = torch.tensor([0, 1, 2], dtype=torch.long)
    x = torch.zeros(3, 3)
    schedule(x, x, ())
    torch.testing.assert_close(pools.sparse_view(0, 0)[torch.tensor([0])], torch.full((1, 3), 2.0))
    torch.testing.assert_close(pools.sparse_view(1, 0)[torch.tensor([0])], torch.full((1, 3), 1.0))

    # Multi-token dense fallback with populated page slots must not exhaust the sparse entry pool.
    dense_owner = DenseMemory()
    dense_binding = _binding(dense_owner)
    dense_rewrite = dense_binding.sites.rewrites[0]
    dense_layout = next(item.layout for item in dense_binding.layouts.layouts if item.resource == "memory")
    dense_pools = SlotPools(dense_layout, (2,), torch.device("cpu"))
    dense_pools.sparse_view(0, 0).copy_(torch.ones(128, 4, 16, 16))
    dense_pools.sparse_view(0, 1).copy_(torch.full((128, 4, 16, 16), 2.0))
    dense_schedule = StepMemorySchedule(dense_rewrite, make_arena(dense_pools), requests=1, rows=3)
    dense_schedule._counts = (3,)
    dense_schedule.table = torch.tensor([[0], [3], [0]], dtype=torch.long)
    dense_schedule.rows = torch.tensor([0, 1, 2], dtype=torch.long)
    dense_schedule(torch.zeros(3, 3), torch.zeros(3, 3), ())
    torch.testing.assert_close(dense_pools.sparse_view(0, 0)[torch.tensor([0])], torch.full((1, 4, 16, 16), 0.99**3))


def test_escaped_dense_view_subsequent_mutation_persists() -> None:
    pool = SparseFieldPool(torch.zeros((4, 3)), dim=0, capacity=20)
    bank = sparse_tensor(pool.initial_version())
    ids = torch.tensor([0, 1])
    view = bank[:2]
    view.add_(1.0)
    torch.testing.assert_close(bank.index_select(0, ids), torch.ones((2, 3)))
    view.add_(2.0)
    torch.testing.assert_close(bank.index_select(0, ids), torch.full((2, 3), 3.0))
    committed = sparse_version(bank)
    assert committed is not None
    torch.testing.assert_close(pool.materialize(committed)[:2], torch.full((2, 3), 3.0))


def test_escaped_dense_view_aliases_across_index_copy() -> None:
    pool = SparseFieldPool(torch.zeros((4, 3)), dim=0, capacity=20)
    bank = sparse_tensor(pool.initial_version())
    view = bank[:2]
    bank.index_copy_(0, torch.tensor([1]), torch.full((1, 3), 5.0))
    torch.testing.assert_close(view[1], torch.full((3,), 5.0))
    view[0].fill_(7.0)
    committed = sparse_version(bank)
    assert committed is not None
    torch.testing.assert_close(pool.materialize(committed)[:2], torch.tensor([[7.0] * 3, [5.0] * 3]))


def test_cuda_provider_plan_reserves_sparse_entry_pool_bytes() -> None:
    from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType, TensorFieldSpec
    from pllm.execution.ptts.page_bundle_planning import page_stride_bytes, sparse_entry_bytes

    dense_field = TensorFieldSpec(LayoutFieldId(0), (128, 128), TensorDType.FLOAT32, 256, sparse_dim=None)
    sparse_field = TensorFieldSpec(LayoutFieldId(0), (128, 128), TensorDType.FLOAT32, 256, sparse_dim=0)
    assert sparse_entry_bytes(dense_field, 8) == 0
    extra = sparse_entry_bytes(sparse_field, 8)
    assert extra > 0
    assert extra == ((8 * 128 + 1 + 512) * 128 * 4) + (8 * 128 * 8)
    assert page_stride_bytes(sparse_field) * 8 + extra > page_stride_bytes(dense_field) * 8


@pytest.mark.parametrize("escaped", [False, True])
def test_schema_writes_through_out_and_tensor_lists(escaped: bool) -> None:
    dense = torch.arange(6, dtype=torch.float32).view(2, 3)
    bank = sparse_tensor(SparseFieldPool(torch.zeros_like(dense)).initial_version())
    other = sparse_tensor(SparseFieldPool(torch.ones_like(dense)).initial_version())
    view = bank.view(-1) if escaped else None
    before = sparse_version(bank)
    assert before is not None
    assert torch.add(dense, dense, out=bank) is bank
    if view is not None:
        torch.testing.assert_close(view, (2 * dense).flatten())
    ids = torch.tensor([1, 0])
    torch.testing.assert_close(bank + 0, 2 * dense)
    torch.testing.assert_close(bank.index_select(0, ids), (2 * dense)[ids])
    before.release()
    torch._foreach_add_([other, bank], 3.0)
    torch.testing.assert_close(other.index_select(0, ids), torch.full_like(dense, 4.0))
    torch.testing.assert_close(bank.index_select(0, ids), (2 * dense + 3)[ids])


def test_tuple_out_returns_the_supplied_wrapper_for_each_alias() -> None:
    source = torch.tensor([[3.0, 4.0, 1.0], [7.0, 2.0, 1.0]])
    bank = sparse_tensor(SparseFieldPool(source).initial_version())
    values = sparse_tensor(SparseFieldPool(torch.zeros_like(source)).initial_version())
    indices = sparse_tensor(SparseFieldPool(torch.zeros_like(source, dtype=torch.long)).initial_version())
    result = torch.sort(bank, out=(values, indices))
    assert result.values is values and result.indices is indices
    expected = torch.sort(source)
    ids = torch.arange(len(source))
    torch.testing.assert_close(values.index_select(0, ids), expected.values)
    torch.testing.assert_close(indices.index_select(0, ids), expected.indices)
    torch.testing.assert_close(bank + 0, source)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_nonleading_axis_scalar_select_and_contiguous_view(dtype: torch.dtype) -> None:
    source = torch.arange(6).view(2, 3)
    pool = SparseFieldPool(source, dim=1)
    bank = sparse_tensor(pool.initial_version())
    index = torch.tensor(0, dtype=dtype)
    torch.testing.assert_close(bank.index_select(1, index), source.index_select(1, index))
    assert pool.materialized_entries == 0
    assert bank.stride() == source.stride()
    torch.testing.assert_close(bank.view(-1), source.view(-1))


def test_live_sparse_field_at_interpreter_shutdown() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch\n"
            "from pllm.execution.sparse_field import SparseFieldPool, sparse_tensor\n"
            "bank = sparse_tensor(SparseFieldPool(torch.ones(2, 3)).initial_version())",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


def test_row_tensor_task_only_borrows_the_fields_it_reads() -> None:
    from pllm.config import ExecutionOptions
    from pllm.execution.task_memory import example
    from pllm.execution.tensor_executor import TensorExecutor
    from pllm.testing import backend_facts

    class ReadLabel(pllm.Workload):
        memory = pllm.RequestState(fields={"bank": pllm.Field((8, 3), sparse_dim=0), "label": (3,)})

        @pllm.export(max_rows=2, max_cols=3)
        def inspect_label(self, label=pllm.parameter("memory", "label", per_row=True)):
            return label + 1

    binding = _binding(ReadLabel())
    data, batch = example(binding, backend_facts(3, layer_count=2), ExecutionOptions())
    task = next(task for task in binding.tensor_tasks.values() if task.export is not None)
    executor = TensorExecutor(task, binding.tensor_tasks)
    borrowed: list[int] = []

    def borrow(field: int) -> tuple[torch.Tensor, tuple[int, ...]]:
        borrowed.append(field)
        return batch.field_slots(field)

    executor._inputs(data, replace(batch, field_slots=borrow))
    assert borrowed == [binding.field_views["memory", "label"].field]


def test_dense_commit_preserves_independently_held_version() -> None:
    pool = SparseFieldPool(torch.ones(4, 3))
    seed = pool.initial_version()
    bank = sparse_tensor(seed)
    snapshot = sparse_version(bank)
    assert snapshot is not None
    bank.fill_(2.0)
    torch.testing.assert_close(pool.materialize(seed), torch.ones(4, 3))
    torch.testing.assert_close(pool.materialize(snapshot), torch.ones(4, 3))
    seed.release()
    snapshot.release()
    assert pool.free_count == 4
    torch.testing.assert_close(bank.index_select(0, torch.tensor([0])), torch.full((1, 3), 2.0))
