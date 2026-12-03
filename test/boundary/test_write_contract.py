"""Internal write obligations and split-slot stores preserve bytes outside the declared write."""

from __future__ import annotations

# Boundary tests inspect the private cost and funding calculations.
# pyright: reportPrivateUsage=false
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

from pllm import _core
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.packed_rows import PackedRows, label_rows
from pllm.contracts.parameter_overlay import (
    FieldView,
    ParameterOverlayOperator,
    Projection,
    ProjectionDelta,
    ProjectionOperands,
    ProjectionShape,
)
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.semantic_graph import ImplementationId, StateResource, TaskSymbol
from pllm.contracts.state_ref import LayoutId, LineageId, StateRef, VersionId
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType, TensorFieldSpec, TensorLayoutSpec
from pllm.contracts.tensor_policy import TensorPolicy
from pllm.contracts.visibility import VisibilitySource
from pllm.contracts.write_contract import (
    IN_PLACE,
    INDEXED_SPARSE,
    OVERWRITE,
    PREFIX_APPEND,
    CopyAll,
    CopyOnly,
    CopyPolicy,
    DeferCopies,
    PrefixAppendWrite,
    WriteContract,
)
from pllm.cost_estimates import _copy_kernels
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.overlay_batch import DecodeOverlay, OverlayBatch
from pllm.execution.overlay_task import ChunkUpdate, GradientUpdate, OverlayTransition, overlay_gradient
from pllm.execution.ptts.page_bundle import DeferredCopies, PageWrite
from pllm.execution.ptts.request_state import RequestStateSelection, ResourceSelection
from pllm.execution.ptts.slot_pools import SlotPools, TailBounds
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.state_execution import StateTaskContext
from pllm.execution.tensor_executor import FieldWriteExecutor
from pllm.execution.tensor_frame import TensorFrame
from pllm.execution.tensor_program import PoolSGD, TaskOutput, TensorBatch, TensorOperation
from pllm.execution.tensor_task import FieldWriter


def operation(
    *,
    mode: Literal["read", "write", "transition"],
    copy_policy: CopyPolicy = CopyAll(),
    write_contract: WriteContract | None = None,
) -> TensorOperation:
    return TensorOperation(
        ImplementationId("test"),
        lambda data, batch, context: TaskOutput(),
        lambda data, batch: TaskOutput(),
        mode=mode,
        copy_policy=copy_policy,
        write_contract=write_contract,
    )


def unused_step(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raise AssertionError("this contract-only fixture must not execute its step")


def refs(*lineages: int) -> StateRefs:
    return StateRefs.of(tuple(StateRef(LayoutId(0), LineageId(i), VersionId(0)) for i in lineages))


def selection_for(selected: StateRefs, resource: str = "state") -> RequestStateSelection:
    rows = label_rows((), [], [], [], 0).row_batch.rows
    group = ResourceSelection(StateResource(resource), {}, selected, np.empty(0, dtype=np.int64))
    return RequestStateSelection(rows, (group,))


def transition(
    chunk: ChunkUpdate | GradientUpdate, buffers: tuple[str, ...], arguments: dict[str, str], targets: int = 2
) -> OverlayTransition:
    return OverlayTransition(
        buffers,
        tuple(ProjectionShape(Projection("down_proj", i), 2, 2) for i in range(targets)),
        (HiddenPhase.DECODE,),
        lambda value, state: value,
        chunk,
        arguments,
        VisibilitySource.post_sampler(0),
        TaskSymbol("test"),
        ParameterOverlayOperator.DENSE_ADD,
        StateResource("state"),
        {},
        chunk,
    )


def test_contract_modes_fallback_and_remapping() -> None:
    assert WriteContract().copy_policy == CopyAll()
    assert WriteContract().mode(9) == IN_PLACE
    assert WriteContract(((0, IN_PLACE), (1, OVERWRITE))).copy_policy == CopyAll()
    assert WriteContract(((0, INDEXED_SPARSE(dim=1, max_writes=3)),)).copy_policy == CopyAll()
    contract = WriteContract((("length", OVERWRITE), ("tail", PREFIX_APPEND("length", 8))))
    bound = contract.remap(lambda field: {"length": 2, "tail": 7}[str(field)])
    assert bound.copy_policy == DeferCopies()
    mode = bound.mode(7)
    assert isinstance(mode, PrefixAppendWrite)
    assert mode.length_field == 2
    assert mode.capacity == 8
    assert (
        operation(mode="transition", write_contract=bound, copy_policy=bound.copy_policy).copy_policy == DeferCopies()
    )
    assert operation(mode="transition", copy_policy=CopyOnly(()), write_contract=bound).copy_policy == CopyOnly(())
    with pytest.raises(ValueError, match="unique"):
        WriteContract(((0, IN_PLACE), (0, OVERWRITE)))


@patch("pllm.execution.overlay_batch.PinnedStaging", lambda **kwargs: PinnedStaging())
def test_chunk_contract_and_decode_funding() -> None:
    chunk = ChunkUpdate(unused_step, 3, ("weight", "x", "y"))
    buffers = ("delta", "_pending_rows_x", "_pending_rows_y", "_pending_length", "frozen")
    arguments = {"weight": "delta", **{name: name for name in buffers[1:]}}
    math = transition(chunk, buffers, arguments)
    assert chunk.write_contract.mode("weight") == OVERWRITE
    assert len(math.write_contract.fields) == 8  # The extra immutable field is not written.
    assert math.write_contract.mode(1) == PREFIX_APPEND(3, 3)
    assert math.write_contract.mode(6) == PREFIX_APPEND(8, 3)
    assert math.write_contract.copy_policy == DeferCopies()
    assert replace(math, chunk=None).write_contract.copy_policy == CopyAll()
    assert replace(math, custom_forward=True).write_contract.copy_policy == CopyAll()
    from pllm import ExecutionOptions, testing
    from pllm.contracts.semantic_graph import AnchorSymbol, SemanticTask, TimingConstraint
    from pllm.execution.declaration import Dimensions
    from pllm.execution.tensor_declaration import TensorDeclaration
    from pllm.workload import AttachmentGraphMode, _decode_tail_buffer_bytes

    declaration = TensorDeclaration("pricing", Dimensions(3, 8))
    task = SemanticTask(
        math.task,
        TimingConstraint(AnchorSymbol("model.execute"), AnchorSymbol("model.execute")),
        (),
        (),
        (),
        visibility=replace(math.visibility, policy="exact", scope="overlay"),
    )
    graph = replace(declaration.graph, tasks=(task,))
    facts = testing.backend_facts(3, pages=20, max_rows=7)
    facts = replace(facts, probe=replace(facts.probe, graph_mode=AttachmentGraphMode.CUDA_GRAPH))
    for overlay in (math, replace(math, chunk=None)):
        declaration.overlay_math = overlay
        readers = []
        for target in range(len(overlay.targets)):
            pools = tuple(torch.zeros(20, 3) for _ in overlay.buffers)
            readers.append(
                DecodeOverlay(
                    overlay,
                    target,
                    pools,
                    {},
                    7,
                    TensorPolicy(),
                    (),
                    track_tail=lambda field: TailBounds(pools[field % len(pools)]),
                )
            )
        backing = sum(
            t.untyped_storage().nbytes()
            for reader in readers
            for t in (
                reader.table,
                reader.sources,
                reader.source,
                reader.prompt_end,
                *reader.last_tail_write.values(),
                *(b.values for b in reader.tail_bounds.values()),
            )
        )
        assert _decode_tail_buffer_bytes(declaration, facts, graph, ExecutionOptions()) == backing


@pytest.mark.parametrize(
    "copies,expected", [(CopyAll(), 3), (CopyOnly(()), 0), (DeferCopies(), 0), (CopyOnly((LayoutFieldId(1),)), 1)]
)
def test_copy_kernel_estimates(copies: CopyPolicy, expected: int) -> None:
    pools = tuple(torch.empty((2, 4), device="meta") for _ in range(3))
    batch = TensorBatch(
        selection_for(refs()), (tuple(pool[0] for pool in pools),), (), None, field_slots=lambda f: (pools[f], (0,))
    )
    assert _copy_kernels(operation(mode="transition", copy_policy=copies), batch) == expected
    assert _copy_kernels(operation(mode="read", copy_policy=copies), batch) == 0
    contract = WriteContract(((0, OVERWRITE), (1, PREFIX_APPEND(2, 4)), (2, OVERWRITE)))
    assert (
        _copy_kernels(operation(mode="transition", write_contract=contract, copy_policy=contract.copy_policy), batch)
        == 0
    )


@pytest.mark.parametrize("offset,size,expected_copies", [(0, 4, ()), (1, 2, (0,)), (0, 2, (0,))])
@pytest.mark.parametrize("mixed_resources", [False, True])
def test_field_writer_preserves_slices_other_fields_and_unselected_rows(
    offset: int, size: int, expected_copies: tuple[LayoutFieldId, ...], mixed_resources: bool
) -> None:
    layout = TensorLayoutSpec(
        "state", tuple(TensorFieldSpec(LayoutFieldId(f), (4,), TensorDType.FLOAT32, 16) for f in range(2))
    )
    storage = SlotPools(layout, (4, 4), torch.device("cpu"))
    bounds = storage.track_tail(0)
    bounds.values.fill_(7)
    pools = tuple(storage.dense_slabs.values())
    for i, pool in enumerate(pools):
        pool.copy_(torch.arange(16.0).view(4, 4) + i * 16)
    before = tuple(pool.clone() for pool in pools)
    selected_refs = refs(1, 2)
    selection = selection_for(selected_refs)
    batch = TensorBatch(
        selection,
        tuple(tuple(pool[i] for pool in pools) for i in (0, 1)),
        selected_refs,
        None,
        field_slots=lambda f: (pools[f], (0, 1)),
        tail_bounds=lambda: storage.tail_bounds,
    )
    selected = 0
    scoped = batch
    if mixed_resources:
        # Imports retain indices in the invocation's complete selection, including other resources.
        selected = 1
        batch = replace(
            batch,
            selection=RequestStateSelection(
                selection.rows, (*selection_for(refs(3), "other").groups, *selection.groups)
            ),
            roots=((torch.zeros(1),), *batch.roots),
            resources={StateResource("state"): scoped},
        )
    writer = FieldWriter(None, (FieldView(LayoutFieldId(0), offset, (size,)),), StateResource("state"), None)
    executor = FieldWriteExecutor(writer)
    issued: list[tuple[StateRefs, tuple[tuple[LayoutFieldId, ...], ...], tuple[LayoutFieldId, ...]]] = []

    def prepare(
        sources: StateRefs, *, fields: tuple[tuple[LayoutFieldId, ...], ...], copy_fields: CopyPolicy
    ) -> PageWrite:
        assert isinstance(copy_fields, CopyOnly)
        issued.append((sources, fields, copy_fields.fields))
        for field in copy_fields.fields:
            pools[field][2].copy_(pools[field][0])
        return cast(PageWrite, SimpleNamespace(after_refs=refs(4)))

    def slot_matrix(write: PageWrite, after_refs: StateRefs) -> tuple[str, np.ndarray[Any, np.dtype[np.int64]]]:
        return "state", np.array([[2, 0]], dtype=np.int64)

    # These doubles implement only the capabilities exercised by the field writer.
    context = cast(
        StateTaskContext,
        SimpleNamespace(
            prepare_owned_write=prepare,
            arena=SimpleNamespace(
                slot_matrix=slot_matrix,
                write_generations=lambda *args: np.ones((1, 2), dtype=np.int64),
                pools={"state": storage},
            ),
        ),
    )
    data = cast(TensorFrame, SimpleNamespace(replacements=((selected, (torch.full((size,), 99.0),)),)))
    output = executor(data, batch, context)
    assert bounds.values[:, 0].tolist() == [7, 7, -2, 7]
    assert bounds.generations(np.array([0, 2]), np.array([1, 1])).tolist() == [1, -1]
    assert output.changed == (selected,)
    assert issued == [(refs(1), ((0,),), expected_copies)]
    expected = before[0][0].clone()
    expected[offset : offset + size] = 99
    torch.testing.assert_close(pools[0][2], expected)
    torch.testing.assert_close(pools[0][:2], before[0][:2])
    torch.testing.assert_close(pools[1], before[1])
    assert executor.write_contract is not None
    assert executor.write_contract.mode(0) == (IN_PLACE if expected_copies else OVERWRITE)

    # The writer owns the partial-page preservation copies.
    def meta_slots(field: int) -> tuple[torch.Tensor, tuple[int, ...]]:
        return pools[field].to("meta"), (0, 1)

    assert _copy_kernels(
        operation(mode="write", write_contract=executor.write_contract, copy_policy=CopyOnly(expected_copies)),
        replace(
            scoped,
            roots=tuple(tuple(t.to("meta") for t in row) for row in scoped.roots),
            field_slots=meta_slots,
        ),
    ) == len(expected_copies)


@pytest.mark.parametrize("path", ["tile", "serial", "decode"])
@pytest.mark.parametrize("flush", [False, True])
def test_gradient_split_slots_preserve_source_and_accumulate_across_calls(path: str, flush: bool) -> None:
    def loss(weight: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x @ weight.T - y).square().sum(-1)

    effect = ProjectionDelta("state", (), weight="delta")
    update = GradientUpdate(
        overlay_gradient(loss),
        overlay_gradient(loss, batched=True),
        PoolSGD(0.1),
        effect,
        2,
        flush,
        {"weight": "delta", "x": "input", "y": "target"},
    )
    buffers = ("delta", "_pending_grad_weight", "_pending_length")
    math = transition(
        update,
        buffers,
        {
            "weight": "delta",
            "x": "input",
            "y": "target",
            "_prompt_end": "prompt_end",
            **{name: name for name in buffers[1:]},
        },
        targets=1,
    )
    pools = (torch.zeros(3, 2, 2), torch.zeros(3, 2, 2), torch.zeros(3, dtype=torch.long))
    pools[0][0].fill_(0.5)
    for pool in pools:
        pool[1].fill_(97)  # An uninitialized COW destination must never be read.
    original = tuple(pool[0].clone() for pool in pools)
    deferred = DeferredCopies({"state": 0}, {("state", f): {1: 0} for f in range(3)})
    selection = selection_for(refs())
    batch = TensorBatch(selection, (), (), None, unclaimed_field_slots=lambda f: (pools[f], (1,)), deferred=deferred)
    overlay = OverlayBatch(math)
    operand = ProjectionOperands(
        RequestIdentity("request", 0, 0),
        math.targets[0],
        HiddenPhase.DECODE,
        torch.tensor([[1.0, 2.0]]),
        torch.tensor([[2.0, 1.0]]),
        torch.zeros(2, 2),
        torch.tensor(flush),
        embedding=torch.empty(0, 0),
    )
    reference = {name: value.clone() for name, value in zip(buffers, original, strict=True)}

    def cpu_staging(**kwargs: Any) -> PinnedStaging:
        return PinnedStaging()

    decode: DecodeOverlay | None = None
    if path == "decode":
        # CPU counted arithmetic uses ordinary tensors; the production constructor reserves CUDA staging.
        with patch("pllm.execution.overlay_batch.PinnedStaging", side_effect=cpu_staging):
            decode = DecodeOverlay(
                math, 0, pools, {}, 1, TensorPolicy(False), (), track_tail=lambda f: TailBounds(pools[f])
            )
        decode.prompt_end.fill_(flush)
    assert math.write_contract.copy_policy == DeferCopies() and not math.write_contract.prefix_appends
    with torch.no_grad():
        for _ in range(2):
            expected = math.result(operand, reference)
            slots = np.ones((3, 1), dtype=np.int64)
            writable = np.ones(slots.shape, dtype=np.bool_)
            if path == "serial":
                (actual,) = overlay.serial((operand,), 0, slots, writable, pools, batch, None, {}, {})
            elif path == "decode":
                assert decode is not None
                reads, writes = overlay.page_slots(0, slots, batch, writable)
                decode.table[:3].copy_(torch.tensor(reads))
                decode.table[3:6].copy_(torch.tensor(writes))
                decode.table[-1].fill_(1)
                actual = decode.counted(0, operand.hidden, operand.desired, operand.embedding, operand.base_weight)
            else:
                (actual,) = overlay.run((operand,), 0, (0,), batch)
            torch.testing.assert_close(actual.output, expected.output)
            torch.testing.assert_close(actual.update_count, expected.update_count)
            for name, pool, source in zip(buffers, pools, original, strict=True):
                torch.testing.assert_close(pool[0], source)
                torch.testing.assert_close(pool[1], reference[name])
                assert torch.count_nonzero(pool[2]) == 0
    copies: list[_core.PageCopy] = []
    deferred.materialize(copies.extend)
    assert copies == []


def test_write_decorator_skips_cow_and_preserves_pinned_version() -> None:
    import pllm
    from pllm import testing
    from pllm.execution.ptts.state_refs import StateRefs
    from pllm.workloads.state_producers import TARGETS, FactorAdapterWorkload

    class Written(FactorAdapterWorkload):
        @pllm.write(state="factors", fields=("a_0",))
        def produce(self, value: torch.Tensor = pllm.parameter("factors", "a_0")) -> tuple[torch.Tensor]:
            return (torch.full_like(value, 19),)

    workload = Written()
    facts = testing.backend_facts(
        4,
        tuple(testing.hidden_binding(h.layer, 10) for h in workload.backend_requirements().hidden_inputs),
        memory_bytes=1 << 20,
        max_rows=8,
        layer_count=10,
        targets=dict(zip(TARGETS, ((4, 4), (4, 2)), strict=True)),
    )
    execution = testing.compile_execution(workload, facts)
    identity = testing.RequestIdentity("writer", 0, 0)
    (ref,) = execution.admit((identity,))
    arena = execution.arena
    pin = arena.pin_exact(StateRefs.of((ref,)))
    original = arena.snapshot(pin, ref)
    with patch.object(arena, "fill_versions", wraps=arena.fill_versions) as fill:
        result = testing.run_step(execution, testing.step_input((identity,)))
    assert not any(copies for (copies,), _ in fill.call_args_list)
    assert result is not None and not isinstance(result, torch.Tensor)
    assert result.publication is not None
    current = execution.snapshot(result.publication.after_refs[0])
    torch.testing.assert_close(current[0], torch.full_like(original[0], 19))
    torch.testing.assert_close(current[1:], original[1:])
    torch.testing.assert_close(arena.snapshot(pin, ref), original)
    arena.wait_release(arena.release_pin(pin))
    execution.retire((identity,))


def test_mixed_field_views_only_precopy_partial_pages() -> None:
    writer = FieldWriter(
        None,
        (
            FieldView(LayoutFieldId(0), 0, (4,)),
            FieldView(LayoutFieldId(1), 1, (2,)),
            FieldView(LayoutFieldId(1), 3, (1,)),
        ),
        StateResource("state"),
        None,
    )
    contract = FieldWriteExecutor(writer).contract_for(((2, 2), (4,), (8,)))
    assert contract.fields == ((0, OVERWRITE), (1, IN_PLACE))
    assert contract.mode(2) == IN_PLACE


@pytest.mark.parametrize("count,offset,expected", [(1, 0, (1, 2)), (1, 2, (0, 2, 1)), (1, None, (0, 2, 1))])
def test_written_fields_keep_incomplete_carry_shared(count: int, offset: int | None, expected: tuple[int, ...]) -> None:
    chunk = ChunkUpdate(unused_step, 3, ("weight", "x"))
    math = transition(
        chunk,
        ("delta", "_pending_rows_x", "_pending_length"),
        {
            "weight": "delta",
            "_pending_rows_x": "_pending_rows_x",
            "_pending_length": "_pending_length",
        },
        targets=1,
    )
    identity = RequestIdentity("request", 0, 0)
    rows = label_rows((identity,), [count], [0], [0], 0).row_batch
    selection = RequestStateSelection(
        PackedRows(rows, np.array([0], dtype=np.int64)),
        (ResourceSelection(StateResource("state"), {}, refs(1), np.array([0], dtype=np.int64)),),
    )
    with patch.object(OverlayTransition, "chunk_offset", return_value=offset):
        (fields,) = math.row_written_fields(rows, selection, (0,))
    assert set(fields) == set(expected)
