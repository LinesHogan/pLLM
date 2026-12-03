"""Logical declarations, whole-program safety gates and physical provenance."""

from dataclasses import FrozenInstanceError, replace
from typing import assert_never

import pytest
import torch

import pllm
from pllm.contracts.semantic_graph import StateResource
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType
from pllm.contracts.write_contract import (
    CopyAll,
    CopyOnly,
    CopyPolicy,
    DeferCopies,
    FieldWriteMode,
    IndexedSparseWrite,
    InPlaceWrite,
    OverwriteWrite,
    PrefixAppendWrite,
)
from pllm.execution.cross_step import analyze_pure_transition
from pllm.execution.declaration import Dimensions, LayoutField
from pllm.execution.logical_state import FieldAccessSummary, LogicalFieldSpec, LogicalStateSchema
from pllm.execution.residual_state import StepMemory
from pllm.execution.storage_policy import has_dense_read, synthesize_physical_layouts
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.workload_lowering import lower_workload
from pllm.workload import read_workload


class AutoMemory(pllm.Workload):
    memory = pllm.RequestState(fields={"bank": pllm.Field((128, 128), torch.float32)})

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        bank: torch.Tensor = pllm.parameter("memory", "bank"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ids = torch.tensor([2, 9], device=x.device)
        entries = bank.index_select(0, ids)
        return x + y + entries.sum(), {"bank": bank.index_copy(0, ids, entries + x.sum())}


def binding(owner: pllm.Workload) -> TensorDeclaration:
    declaration = TensorDeclaration("stages", Dimensions(3, 16, layer_count=2))
    lower_workload(read_workload(owner), declaration)
    return declaration


def test_layouts_require_synthesis() -> None:
    declaration = TensorDeclaration("stages", Dimensions(3, 16))
    declaration.state("memory", (LayoutField("bank", (128, 128)),))
    assert declaration.logical_states["memory"].shapes == ((128, 128),)
    with pytest.raises(RuntimeError, match="physical layouts are not finalized until storage synthesis completes"):
        _ = declaration.layouts


def test_auto_sparse_and_finish_are_idempotent() -> None:
    declaration = binding(AutoMemory())
    decision = declaration.layout_decisions["memory", 0]
    assert decision.origin == "inferred" and decision.resolved_sparse_dim == 0
    assert declaration.layouts.layouts[0].layout.fields[0].sparse_dim == 0
    memory = declaration.sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and memory.sparse_dims == (("bank", 0),)
    effects, feeds = declaration.effects, declaration.feeds
    first, second = declaration.finish(), declaration.finish()
    assert first == second
    assert declaration.effects is effects and declaration.feeds is feeds


def schema() -> LogicalStateSchema:
    return LogicalStateSchema(
        StateResource("memory"),
        (LogicalFieldSpec(LayoutFieldId(0), "bank", (128, 128), TensorDType.FLOAT32, 16, None, "auto"),),
    )


def access() -> FieldAccessSummary:
    return FieldAccessSummary(
        "memory", LayoutFieldId(0), "bank", ("step",), (IndexedSparseWrite(0, 2),), False, (), False
    )


@pytest.mark.parametrize(
    "summary,fragment",
    [
        (replace(access(), dense_read=True), "dense reader"),
        (
            replace(access(), writers=("step", "dense"), write_modes=(IndexedSparseWrite(0, 2), OverwriteWrite())),
            "Conflicting",
        ),
        (replace(access(), write_modes=(IndexedSparseWrite(0, None),)), "Dynamic max_writes"),
        (replace(access(), write_modes=(IndexedSparseWrite(0, 33),)), "High write ratio"),
        (replace(access(), packed_optimizer=True), "Packed optimizer"),
        (replace(access(), tp_sharded_axes=(0,)), "tensor-parallel"),
    ],
)
def test_safety_gates(summary: FieldAccessSummary, fragment: str) -> None:
    logical = {"memory": schema()}
    accesses = {("memory", 0): summary}
    before = logical.copy(), accesses.copy()
    layouts, decisions = synthesize_physical_layouts(logical, accesses)
    assert decisions["memory", 0].origin == "blocked_fallback"
    assert fragment in decisions["memory", 0].reason
    assert layouts.layouts[0].layout.fields[0].sparse_dim is None
    assert (logical, accesses) == before
    assert synthesize_physical_layouts(logical, accesses) == (layouts, decisions)


@pytest.mark.parametrize(
    "shape,fragment", [((128, 127), "64 KiB"), ((4, 8192), "entry count"), ((16384, 1), "dense copy cost")]
)
def test_small_fields(shape: tuple[int, ...], fragment: str) -> None:
    logical = schema()
    logical = replace(logical, fields=(replace(logical.fields[0], shape=shape),))
    _, decisions = synthesize_physical_layouts({"memory": logical}, {("memory", 0): access()})
    assert decisions["memory", 0].origin == "blocked_fallback"
    assert fragment in decisions["memory", 0].reason


def test_forced_dense_and_explicit_sparse() -> None:
    class DenseMemory(AutoMemory):
        memory = pllm.RequestState(fields={"bank": pllm.Field((128, 128), torch.float32, dense=True)})

    declaration = binding(DenseMemory())
    assert declaration.layout_decisions["memory", 0].origin == "dense_forced"
    assert declaration.layouts.layouts[0].layout.fields[0].sparse_dim is None
    assert pllm.Field((3, 4)).storage_hint == "auto"
    assert pllm.Field((3, 4), sparse_dim=-1).storage_hint == 1
    assert pllm.Field((3, 4), dense=True).storage_hint == "dense"
    with pytest.raises(ValueError, match="cannot specify both sparse_dim and dense=True"):
        pllm.Field((128, 128), sparse_dim=0, dense=True)
    logical = schema()
    logical = replace(logical, fields=(replace(logical.fields[0], storage_hint=0),))
    _, decisions = synthesize_physical_layouts(
        {"memory": logical}, {("memory", 0): replace(access(), write_modes=(OverwriteWrite(),))}
    )
    assert decisions["memory", 0].origin == "blocked_fallback"
    assert decisions["memory", 0].resolved_sparse_dim is None
    assert "verified indexed sparse step plan" in decisions["memory", 0].reason


@pytest.mark.parametrize("dense", [False, True])
def test_fx_read_uses_include_dense_consumers(dense: bool) -> None:
    def step(bank: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        entries = bank.index_select(0, ids)
        output = bank.mean() if dense else entries.sum()
        return output, {"bank": bank.index_copy(0, ids, entries + 1)}

    analysis = analyze_pure_transition(step, (torch.empty(128, 128), torch.tensor([1, 2])), state_fields=("bank",))
    assert analysis.source is not None
    placeholder = next(node for node in analysis.source.graph.nodes if node.op == "placeholder")
    assert has_dense_read(analysis.source, placeholder, 0) is dense
    assert has_dense_read(analysis.source, placeholder, 1)


def test_sparse_write_using_state_as_index_requires_dense_storage() -> None:
    from pllm.execution.sparse_step import lower_sparse_step

    def step(s: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return x, {"s": s.index_put((s,), x)}

    analysis = analyze_pure_transition(step, (torch.tensor([0]), torch.tensor([7])), state_fields=("s",))
    assert analysis.source is not None
    incoming = next(node for node in analysis.source.graph.nodes if node.op == "placeholder")
    assert has_dense_read(analysis.source, incoming, 0)
    assert lower_sparse_step(analysis, ("s",)) is None


def describe(mode: FieldWriteMode) -> str:
    match mode:
        case InPlaceWrite():
            return "in_place"
        case OverwriteWrite():
            return "overwrite"
        case PrefixAppendWrite(length_field=length, capacity=capacity):
            return f"{length}:{capacity}"
        case IndexedSparseWrite(dim=dim, max_writes=limit):
            return f"{dim}:{limit}"
        case _:
            assert_never(mode)


def copied(policy: CopyPolicy) -> str:
    match policy:
        case CopyAll():
            return "all"
        case CopyOnly(fields):
            return str(len(fields))
        case DeferCopies():
            return "defer"
        case _:
            assert_never(policy)


def test_closed_write_and_copy_adts() -> None:
    assert [
        describe(mode)
        for mode in (InPlaceWrite(), OverwriteWrite(), PrefixAppendWrite("length", 8), IndexedSparseWrite(0, 2))
    ] == ["in_place", "overwrite", "length:8", "0:2"]
    assert [copied(policy) for policy in (CopyAll(), CopyOnly(()), DeferCopies())] == ["all", "0", "defer"]
    with pytest.raises(FrozenInstanceError):
        setattr(IndexedSparseWrite(), "dim", 1)


def test_dense_read_blocks_real_lowering() -> None:
    class DenseReader(AutoMemory):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self: AutoMemory,
            x: torch.Tensor,
            y: torch.Tensor,
            bank: torch.Tensor = pllm.parameter("memory", "bank"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            ids = torch.tensor([2, 9], device=x.device)
            return x + y + bank.sum(), {"bank": bank.index_copy(0, ids, bank.index_select(0, ids))}

    decision = binding(DenseReader()).layout_decisions["memory", 0]
    assert decision.origin == "blocked_fallback"
    assert "dense reader" in decision.reason


def test_chunk_writer_conflict_retains_indexed_evidence() -> None:
    class ConflictingChunk(AutoMemory):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self: AutoMemory,
            x: torch.Tensor,
            y: torch.Tensor,
            bank: torch.Tensor = pllm.parameter("memory", "bank"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            ids = torch.tensor([2, 9], device=x.device)
            return x + y, {"bank": bank.index_copy(0, ids, bank.index_select(0, ids))}

        @step.chunk_rule(chunk=4)
        def block(
            self: AutoMemory,
            x: torch.Tensor,
            y: torch.Tensor,
            bank: torch.Tensor = pllm.parameter("memory", "bank"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return x + y, {"bank": bank.clone()}

    decision = binding(ConflictingChunk()).layout_decisions["memory", 0]
    assert decision.origin == "blocked_fallback"
    assert "Conflicting writers" in decision.reason


def test_explicit_sparse_dim_on_tp_sharded_axis_is_rejected() -> None:
    schema = LogicalStateSchema(
        StateResource("adapter"),
        (LogicalFieldSpec(LayoutFieldId(0), "weight", (64, 64), TensorDType.FLOAT32, 16, None, 0),),
    )
    summary = FieldAccessSummary(
        resource="adapter",
        field_id=LayoutFieldId(0),
        field_name="weight",
        writers=("step",),
        write_modes=(IndexedSparseWrite(0, 2),),
        dense_read=False,
        tp_sharded_axes=(0,),
        packed_optimizer=False,
    )
    with pytest.raises(ValueError, match="tensor-parallel sharded axis"):
        synthesize_physical_layouts({"adapter": schema}, {("adapter", 0): summary})


class IdentityFields(pllm.Workload):
    memory = pllm.RequestState(fields={"a": (3,), "b": (3,)})

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor = pllm.parameter("memory", "a"),
        b: torch.Tensor = pllm.parameter("memory", "b"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        update = a + 2 if a.device.type == "cpu" else a - 2
        return x + y, {"a": torch.where(b.sum() >= 0, update, a), "b": b}


def test_identity_return_preserves_gate_and_device_specific_math() -> None:
    from unittest.mock import patch

    with torch.inference_mode(), patch("pllm.execution.storage_policy.has_dense_read", wraps=has_dense_read) as reads:
        declaration = binding(IdentityFields())
    memory = declaration.sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and memory.write_contract is not None
    gate = memory.gated
    assert gate is not None
    assert memory.write_contract.fields == (("a", OverwriteWrite()),)
    assert isinstance(next(iter(declaration.operations.values())).copy_policy, DeferCopies)
    graph, field, dim = reads.call_args_list[1].args
    assert has_dense_read(graph, field, dim, identity_return=True)
    one = torch.ones(3)
    torch.testing.assert_close(gate.heavy(one, one, one[None], one[None])["a"], torch.full((3,), 3.0))


def test_opaque_device_branch_preserves_every_carried_field() -> None:
    class Opaque(IdentityFields):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            x = x.clone()
            x.add_(1)
            return x + y, {"b": b + 1} if x.is_cuda else {"a": a + 1}

    memory = binding(Opaque()).sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and memory.write_contract is not None
    assert memory.written_fields == dict.fromkeys(("a", "b"), InPlaceWrite())


def test_gated_schedule_declines_ad_operands() -> None:
    from pllm.execution.residual_state_schedule import StepMemorySchedule

    rewrite = binding(IdentityFields()).sites.rewrites[0]
    assert isinstance(rewrite.memory, StepMemory)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.storage, schedule.pools = rewrite.memory, None, (torch.ones(1, 3),)
    row = torch.ones(1, 3)
    assert schedule._can_run_gated(1, row, row, ())
    grad = row.clone().requires_grad_()
    assert not schedule._can_run_gated(1, row, row, ({"nested": grad},))
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(row, row)
        assert not schedule._can_run_gated(1, dual, row, ())


def test_data_dependent_python_binding_is_conservative() -> None:
    class Opaque(IdentityFields):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return x + y, {"a": a + 1} if x.sum().item() else {"b": b + 2}

    memory = binding(Opaque()).sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and memory.write_contract is not None
    assert memory.written_fields == dict.fromkeys(("a", "b"), InPlaceWrite())


@pytest.mark.parametrize("dense", [False, True])
def test_chunk_rule_requires_dense_storage(dense: bool) -> None:
    class ChunkReader(AutoMemory):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self: AutoMemory, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return AutoMemory.step(self, x, y, bank)

        @step.chunk_rule(chunk=2)
        def block(
            self: AutoMemory, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return x + y + (bank.sum() if dense else 0), {"bank": bank}

    decision = binding(ChunkReader()).layout_decisions["memory", 0]
    assert decision.resolved_sparse_dim is None
    if dense:
        assert "dense reader" in decision.reason
    else:
        assert "verified indexed sparse step plan" in decision.reason


def test_sparse_token_program_matches_dense_recurrence_with_packed_chains() -> None:
    from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool
    from pllm.execution.sparse_step_execution import SparseStepExecution

    class ColumnMemory(pllm.Workload):
        memory = pllm.RequestState({"bank": pllm.Field((2, 8), torch.float32, sparse_dim=1)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            ids = torch.cat((x[0, :1].long() % 8, torch.tensor([3], device=x.device)))
            values = bank.index_select(-1, ids)
            return x + values.sum(), {"bank": bank.index_copy(-1, ids, values + y.sum())}

    owner = ColumnMemory()
    (rewrite,) = binding(owner).sites.rewrites
    memory = rewrite.memory
    assert isinstance(memory, StepMemory) and memory.sparse_program is not None
    pool = SparseEntryPool((2, 8), 1, 4, 64)
    bank = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    pool.init_dense_slot(0, bank)
    pool.init_dense_slot(1, bank + 10)
    rows = torch.tensor([0, 2, 3, 1])
    program = SparseStepExecution(rewrite, memory, memory.sparse_program, {"bank": pool}, {}, rows)
    # One three-token chain and one independent request use different source and destination slots.
    table = torch.tensor([[0, 3], [3, 1], [0, 1], [2, 3]])
    program.prepare(table.numpy(), (3, 1))
    x = torch.arange(12, dtype=torch.float32).view(4, 3)
    y = x * 2
    output = torch.full_like(x, -99)
    program.bucket(table, torch.tensor([True, False]), 3, x, y, output, ())
    torch.testing.assert_close(output[1], torch.full((3,), -99.0))
    program.bucket(table, torch.tensor([False, True]), 1, x, y, output, ())
    program.finish(abort=False)
    for lane, tokens in enumerate(((0, 2, 3), (1,))):
        state = bank + lane * 10
        for index in tokens:
            expected, update = owner.step(x[index : index + 1], y[index : index + 1], state)
            torch.testing.assert_close(output[index : index + 1], expected)
            state = update["bank"]
        torch.testing.assert_close(pool.materialize(torch.tensor([2 + lane]))[0], state)
    pool.retire_slots((0, 1, 2, 3), wait=True)
    assert pool.free_entries == pool.entry_capacity


@pytest.mark.parametrize("optimizer", [pllm.AdamW(0.01), pllm.SGD(0.01)])
def test_optimizer_rejects_sparse_parameters_before_packing(optimizer: pllm.AdamW | pllm.SGD) -> None:
    class SparseParameter(pllm.Workload):
        memory = pllm.RequestState(fields={"bank": pllm.Field((16, 3), sparse_dim=0)}, optimizer=optimizer)

    with pytest.raises(ValueError, match=r"memory\.bank: omit sparse_dim"):
        binding(SparseParameter())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_step_requires_a_lowerable_plan_even_with_explicit_axis(device: str) -> None:
    from pllm.testing import backend_facts

    class ReadUpdated(AutoMemory):
        memory = pllm.RequestState(fields={"bank": pllm.Field((8, 3), torch.float32, sparse_dim=1)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            ids = x[0, :1].long().remainder(3)
            updated = bank.index_copy(-1, ids, bank.index_select(-1, ids) + y.sum())
            return x + updated.sum(), {"bank": updated}

    facts = backend_facts(3, device=device, layer_count=1, max_rows=2)
    declaration = ReadUpdated().build(facts)
    decision = declaration.layout_decisions["memory", 0]
    assert decision.origin == "blocked_fallback"
    assert decision.resolved_sparse_dim is None and "verified indexed sparse step plan" in decision.reason
    assert declaration.layouts.layouts[0].layout.fields[0].sparse_dim is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sparse_schedule_defers_copies_for_mixed_carries(device: str) -> None:
    from pllm.testing import backend_facts

    class Mixed(pllm.Workload):
        memory = pllm.RequestState({"bank": pllm.Field((8, 3), sparse_dim=0), "bias": pllm.Field((8, 3), dense=True)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            bank: torch.Tensor = pllm.parameter("memory", "bank"),
            bias: torch.Tensor = pllm.parameter("memory", "bias"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            ids = x[0, :1].long().remainder(8)
            values = bank.index_select(0, ids) + bias.index_select(0, ids) + y
            return x + values, {"bank": bank.index_copy(0, ids, values), "bias": bias.index_copy(0, ids, y)}

    declaration = Mixed().build(backend_facts(3, device=device, layer_count=1, max_rows=2))
    memory = declaration.sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and memory.sparse_dims == (("bank", 0),)
    assert memory.sparse_program is not None
    (operation,) = declaration.operations.values()
    assert isinstance(operation.copy_policy, DeferCopies)


@pytest.mark.parametrize("read", [False, True])
def test_unproven_indices_require_explicit_sparse_storage_and_check_active_lanes(read: bool) -> None:
    from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool
    from pllm.execution.sparse_step_execution import SparseStepExecution

    class Unknown(AutoMemory):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x: torch.Tensor, y: torch.Tensor, bank: torch.Tensor = pllm.parameter("memory", "bank")):
            ids = x[0, :1].long()
            entry = bank.index_select(0, ids) if read else x.new_ones((1, 128))
            return x + entry.sum(), {"bank": bank.index_copy(0, ids, entry)}

    class Explicit(Unknown):
        memory = pllm.RequestState({"bank": pllm.Field((128, 128), torch.float32, sparse_dim=0)})

    assert binding(Unknown()).layouts.layouts[0].layout.fields[0].sparse_dim is None
    rewrite = binding(Explicit()).sites.rewrites[0]
    memory = rewrite.memory
    assert isinstance(memory, StepMemory) and memory.sparse_program is not None
    pool = SparseEntryPool((128, 128), 0, 2, 256)
    pool.init_zero_slots([0])
    executor = SparseStepExecution(rewrite, memory, memory.sparse_program, {"bank": pool}, {}, torch.tensor([0]))
    table = torch.tensor([[0], [1], [0], [1]])
    executor.prepare(table.numpy(), (1,))
    x = torch.full((1, 3), 128.0)
    output = torch.zeros_like(x)
    executor.bucket(table, torch.tensor([False]), 1, x, x, output, ())
    with pytest.raises(IndexError, match="read" if read else "write"):
        executor.bucket(table, torch.tensor([True]), 1, x, x, output, ())
    executor.finish(abort=True)


def test_joint_sparse_verification_precedes_layout_installation(monkeypatch) -> None:
    from pllm.execution import sparse_step

    class Pair(pllm.Workload):
        memory = pllm.RequestState({name: pllm.Field((8, 3), sparse_dim=0) for name in ("a", "b")})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x, y, a=pllm.parameter("memory", "a"), b=pllm.parameter("memory", "b")):
            ids = x[0, :1].long().remainder(8)
            return x + y, {"a": a.index_copy(0, ids, y), "b": b.index_copy(0, ids, x)}

    owner = Pair()
    memory = binding(owner).sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and set(dict(memory.sparse_dims)) == {"a", "b"}
    lower = sparse_step.lower_sparse_step
    monkeypatch.setattr(
        sparse_step, "lower_sparse_step", lambda analysis, names: None if len(names) > 1 else lower(analysis, names)
    )
    declaration = binding(owner)
    memory = declaration.sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and memory.sparse_program is None
    assert all(f.sparse_dim is None for f in declaration.layouts.layouts[0].layout.fields)


@pytest.mark.parametrize("form", ["remainder", "clamp", "mask", "where"])
def test_automatic_sparse_proves_bounded_input_expressions(form: str) -> None:
    class Bounded(AutoMemory):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x, y, bank=pllm.parameter("memory", "bank")):
            route = x[0, :1].long()
            if form == "remainder":
                ids = route.remainder(128)
            elif form == "clamp":
                ids = route.clamp(0, 127)
            elif form == "mask":
                ids = route.bitwise_and(127)
            else:
                ids = torch.where(route < 0, route.bitwise_and(63), route.clamp(32, 127))
            return x + bank.index_select(0, ids).sum(), {"bank": bank.index_copy(0, ids, x.new_zeros((1, 128)))}

    memory = binding(Bounded()).sites.rewrites[0].memory
    assert isinstance(memory, StepMemory) and memory.sparse_program is not None
    assert memory.sparse_program.bounds_proven == {"bank"}
