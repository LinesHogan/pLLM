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


@pytest.mark.parametrize("shape,fragment", [((128, 127), "64 KiB"), ((4, 8192), "entry count")])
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
    assert decisions["memory", 0].origin == "explicit"
    assert decisions["memory", 0].resolved_sparse_dim == 0
    assert "Dense fallback" in decisions["memory", 0].reason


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
