"""Generic nonlinear transitions and per-lane carry ownership."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch
from torch.fx import GraphModule

import pllm
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType, TensorFieldSpec, TensorLayoutSpec
from pllm.contracts.write_contract import (
    IN_PLACE,
    OVERWRITE,
    DeferCopies,
    FieldKey,
    WriteContract,
)
from pllm.execution.cross_step import analyze_pure_transition
from pllm.execution.cuda_graph import conditional_graph_pool
from pllm.execution.gated_transition import GatedTransition, execute_gated_transition
from pllm.execution.model_sites import ResidualRewrite
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.residual_state import StepMemory
from pllm.execution.residual_state_schedule import StepMemorySchedule
from pllm.testing import backend_facts, compile_execution


def _nonlinear(memory: torch.Tensor, statistic: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.sin(memory @ statistic) + torch.tanh(x[:, None] * memory).square()


def _transition(*, negate: bool = False, dictionary: bool = False) -> Callable[..., Any]:
    def step(
        memory: torch.Tensor, statistic: torch.Tensor, untouched: torch.Tensor, x: torch.Tensor, tau: torch.Tensor
    ):
        score = x.square().sum()
        heavy = _nonlinear(memory, statistic, x)
        updated = torch.where(score <= tau, memory, heavy) if negate else torch.where(score > tau, heavy, memory)
        output = memory @ x
        states = {"memory": updated, "statistic": statistic, "untouched": untouched}
        return output, states if dictionary else tuple(states.values())

    return step


def _samples() -> tuple[torch.Tensor, ...]:
    return torch.eye(3), torch.ones(3, 3), torch.ones(2), torch.ones(3), torch.tensor(2.0)


_FIELDS = ("memory", "statistic", "untouched")


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("dictionary", [False, True])
def test_nonlinear_where_extraction_and_read_only_fields(negate: bool, dictionary: bool) -> None:
    step = _transition(negate=negate, dictionary=dictionary)
    samples = _samples()
    result = analyze_pure_transition(step, samples, state_fields=_FIELDS)
    assert result.source is not None
    assert result.write_contract.fields == (("memory", OVERWRITE),)
    assert result.write_contract.copy_policy == DeferCopies()
    transition = result.gated
    assert transition is not None
    assert transition.heavy_fields == ("memory",)
    assert all(isinstance(fn, GraphModule) for fn in (transition.gate, transition.readout, transition.heavy))
    assert torch.equal(cast(torch.Tensor, transition.readout(*samples)), step(*samples)[0])
    assert bool(transition.gate(*samples))
    assert torch.equal(
        cast(dict[str, torch.Tensor], transition.heavy(*samples))["memory"],
        _nonlinear(samples[0], samples[1], samples[3]),
    )
    assert (
        "sin" not in cast(GraphModule, transition.readout).code and "sin" not in cast(GraphModule, transition.gate).code
    )


def test_unconditional_fresh_identity_and_alias_classification() -> None:
    def step(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
        return a.sum(), (a.sin(), b, c.view_as(c))

    result = analyze_pure_transition(step, (torch.ones(2),) * 3, state_fields=("a", "b", "c"))
    assert result.write_contract.fields == (("a", OVERWRITE), ("c", IN_PLACE))
    assert result.gated is None

    def identity(a: torch.Tensor):
        return a.sum(), (a,)

    untouched = analyze_pure_transition(identity, (torch.ones(2),), state_fields=("a",))
    assert untouched.write_contract.fields == ()


@pytest.mark.parametrize("negate", [False, True])
def test_per_lane_heavy_skip_inheritance_and_untouched_pools(negate: bool) -> None:
    step = _transition(negate=negate)
    result = analyze_pure_transition(step, _samples(), state_fields=_FIELDS)
    transition = result.gated
    assert transition is not None
    generator = torch.Generator().manual_seed(17)
    pools: dict[FieldKey, torch.Tensor] = {
        "memory": torch.randn(10, 3, 3, generator=generator),
        "statistic": torch.randn(10, 3, 3, generator=generator),
        "untouched": torch.randn(10, 2, generator=generator),
    }
    before = {key: value.clone() for key, value in pools.items()}
    # A firing lane and a non-firing lane each get a fresh destination. Other
    # lanes exercise shared sources, a borrowed page, in-place ownership and -1.
    src = torch.tensor([[0, 0, 2, 3, 4, 5]] * 3)
    dst = torch.tensor([[6, 7, 2, 3, -1, -1], [-1] * 6, [-1] * 6])
    x = torch.tensor([[1.0] * 3, [0.0] * 3, [0.0] * 3, [2.0] * 3, [1.0] * 3, [0.0] * 3])
    tau = torch.full((6,), 2.0)
    expected = [
        step(*(before[key][src[i, lane]] for i, key in enumerate(_FIELDS)), x[lane], tau[lane]) for lane in range(6)
    ]
    calls: list[int] = []
    predicates: list[bool] = []

    def counted(*args: torch.Tensor):
        calls.append(1)
        return transition.heavy(*args)

    @contextmanager
    def branch(predicate: torch.Tensor, *, share_stream: bool) -> Generator[None]:
        assert share_stream
        predicates.append(bool(predicate))
        yield

    with patch("pllm.execution.gated_transition.device_branch", branch):
        outputs = execute_gated_transition(replace(transition, heavy=counted), pools, src, dst, (x, tau))
    assert len(calls) == 2  # Unissued destinations skip the heavy branch.
    assert sum(predicates) == 3  # Two heavy branches, one carry branch.
    for lane, (output, states) in enumerate(expected):
        if dst[0, lane] < 0:
            assert outputs[lane] is None
            continue
        assert torch.equal(
            cast(torch.Tensor, outputs[lane]).contiguous().view(torch.uint8), output.contiguous().view(torch.uint8)
        )
        destination = int(dst[0, lane])
        if destination >= 0:
            assert torch.equal(pools["memory"][destination].view(torch.uint8), states[0].contiguous().view(torch.uint8))
    assert torch.equal(pools["memory"][:3], before["memory"][:3])
    assert torch.equal(pools["memory"][4:6], before["memory"][4:6])
    assert torch.equal(pools["memory"][8:], before["memory"][8:])
    assert torch.equal(pools["statistic"], before["statistic"])
    assert torch.equal(pools["untouched"], before["untouched"])


@pytest.mark.parametrize("indexed", ["readout", "gate", "heavy"])
def test_inactive_lane_skips_indexed_operands_even_during_speculation(indexed: str) -> None:
    def readout(i: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, i) if indexed == "readout" else x

    def gate(i: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return (x.index_select(0, i) if indexed == "gate" else x).sum() > 0

    def heavy(i: torch.Tensor, x: torch.Tensor) -> dict[FieldKey, torch.Tensor]:
        return {"i": x.index_select(0, i).long() if indexed == "heavy" else i + 1}

    transition = GatedTransition(gate, readout, heavy, ("i",), ("i",))
    pool = torch.tensor([[0], [99], [-1]])
    outputs = execute_gated_transition(
        transition, {"i": pool}, torch.tensor([[0, 1]]), torch.tensor([[2, -1]]), (torch.ones(2, 1),), speculative=True
    )
    torch.testing.assert_close(outputs[0], torch.ones(1))
    torch.testing.assert_close(outputs[1], torch.ones(1))
    assert pool.tolist() == [[0], [99], [1]]


@pytest.mark.parametrize("failure", ["opaque", "in_place", "autograd", "forward_ad", "random", "shape"])
def test_failed_analysis_preserves_samples_and_falls_back(failure: str) -> None:
    sample = torch.ones(3, requires_grad=failure == "autograd")

    def step(state: torch.Tensor):
        if failure == "opaque":
            raise RuntimeError("opaque implementation")
        if failure == "in_place":
            state.add_(1)
        if failure == "random":
            state = state + torch.rand_like(state)
        if failure == "shape":
            state = state[:1]
        if failure == "forward_ad":
            return state, (torch.where(state.sum() > 0, state.sin(), state),)
        return state, (state,)

    with torch.autograd.forward_ad.dual_level():
        operand = (
            torch.autograd.forward_ad.make_dual(sample, torch.ones_like(sample)) if failure == "forward_ad" else sample
        )
        result = analyze_pure_transition(step, (operand,), state_fields=("state",))
    assert result.source is None
    assert result.write_contract == WriteContract((("state", IN_PLACE),))
    assert result.gated is None
    assert torch.equal(sample, torch.ones(3))


def _distinct_gates(a, b, c, x):
    gate = x.sum() > 0
    return x, (torch.where(gate, a.sin(), a), torch.where(gate, b.cos(), b), torch.where(x.sum() < -2, c.exp(), c))


def _shared_heavy(state, x):
    heavy = state.sin()
    return heavy.sum(), (torch.where(x.sum() > 0, heavy, state),)


@pytest.mark.parametrize(
    "step,fields,samples",
    [
        (lambda s, x: (s.sum(), (torch.where(x > 0, s.sin(), s),)), ("s",), (torch.ones(3),) * 2),
        (_shared_heavy, ("s",), (torch.ones(3),) * 2),
        (lambda s, x: (s.sum(), (torch.where(x.sum() > 0, x.sin(), s),)), ("s",), (torch.zeros(3), torch.ones(1))),
        (lambda s, x: (s.sum(), (torch.where(x.sum() > 0, x.half().sin(), s),)), ("s",), (torch.ones(3),) * 2),
        (_distinct_gates, ("a", "b", "c"), (torch.ones(3),) * 4),
    ],
    ids=["vector-gate", "shared-heavy-readout", "broadcast", "dtype-promotion", "distinct-gates"],
)
def test_nonextractable_gates_preserve_overwrites(step, fields, samples) -> None:
    result = analyze_pure_transition(step, samples, state_fields=fields)
    assert result.write_contract.fields == tuple((field, OVERWRITE) for field in fields)
    assert result.gated is None


def test_cuda_warmup_masks_stores_without_host_predicate_reads() -> None:
    def step(state: torch.Tensor, gate: torch.Tensor):
        return state.sum(), (torch.where(gate, state.sin(), state),)

    analysis = analyze_pure_transition(step, (torch.ones(2), torch.tensor(True)), state_fields=("state",))
    transition = analysis.gated
    assert transition is not None
    pool = torch.tensor([[1.0, 2.0], [float("nan"), -0.0], [-9.0, -9.0], [-9.0, -9.0]])
    before = pool.clone()
    calls: list[int] = []

    def heavy(*args: torch.Tensor):
        calls.append(1)
        return transition.heavy(*args)

    def simulated_cuda(tensor: torch.Tensor) -> bool:
        return True

    @contextmanager
    def warmup(predicate: torch.Tensor, *, share_stream: bool) -> Generator[None]:
        assert share_stream
        yield

    def cpu_copy(source: torch.Tensor, destination: torch.Tensor, sources: torch.Tensor, destinations: torch.Tensor):
        active = destinations >= 0
        destination.index_copy_(0, destinations[active], source.index_select(0, sources[active]))

    with (
        patch.object(torch.Tensor, "is_cuda", property(simulated_cuda)),
        patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host predicate read")),
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host transfer")),
        patch("pllm.execution.gated_transition.device_branch", warmup),
        patch("pllm.execution.gated_transition.copy_pages", cpu_copy),
    ):
        execute_gated_transition(
            replace(transition, heavy=heavy),
            {"state": pool},
            torch.tensor([[0, 1]]),
            torch.tensor([[2, 3]]),
            (torch.tensor([True, False]),),
            speculative=True,
        )
    assert len(calls) == 2  # Cold warmup runs both heavy bodies; replay uses device IFs.
    assert torch.equal(pool[2], before[0].sin())
    assert torch.equal(pool[3].view(torch.uint8), before[1].view(torch.uint8))
    assert torch.equal(pool[:2].view(torch.uint8), before[:2].view(torch.uint8))


def test_real_opaque_custom_op_without_fake_implementation_falls_back() -> None:
    @torch.library.custom_op("pllm_cross_step_test::opaque_update", mutates_args=())
    def opaque(state: torch.Tensor) -> torch.Tensor:
        return state.sin()

    def step(state: torch.Tensor):
        return state, (opaque(state),)

    result = analyze_pure_transition(step, (torch.ones(3),), state_fields=("state",))
    assert result.write_contract.mode("state") == IN_PLACE
    assert result.source is None
    assert torch.equal(step(torch.ones(3))[1][0], torch.ones(3).sin())


@pytest.mark.parametrize("literal", [False, True])
def test_meta_constants_decline_gated_graph_installation(literal: bool) -> None:
    def step(state: torch.Tensor, x: torch.Tensor):
        if literal:
            return x, (torch.where(x.sum() > 0, state + torch.tensor([2.0, 3.0, 4.0], device=x.device), state),)
        offset = torch.arange(3, device=state.device, dtype=state.dtype)
        return state + offset, (torch.where(x.sum() > 0, state + offset + x, state),)

    result = analyze_pure_transition(
        step, (torch.empty(3, device="meta"), torch.empty(3, device="meta")), state_fields=("state",)
    )
    assert result.source is not None
    assert result.write_contract.mode("state") == OVERWRITE
    assert result.gated is None


def test_gated_graph_rebinds_positional_and_keyword_factory_devices() -> None:
    from torch.fx import Graph

    graph = Graph()
    src = graph.placeholder("value")
    copied = graph.call_function(torch.ops.aten.to.device, (src, torch.device("cpu"), torch.float32))
    ones = graph.call_function(torch.ops.aten.ones_like.default, (copied,), {"device": torch.device("cpu")})
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (copied, ones)))
    module = GraphModule({}, graph)
    transition = GatedTransition(module, module, module, ("x",), ("x",))
    bound = transition.for_device(torch.device("meta"))
    assert bound.readout(torch.ones(2)).is_meta
    assert transition.readout(torch.ones(2)).device.type == "cpu"


def test_gated_schedule_declines_ad_operands() -> None:
    rewrite, _ = _rewrite()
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
    (rewrite,) = _GatedResidual().build(backend_facts(3, layer_count=1)).sites.rewrites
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
    heavy = Mock(wraps=gated.heavy)
    schedule._gated = replace(gated, heavy=heavy)
    actual = schedule(x, y, ())
    assert heavy.call_count == sum(gates)
    assert torch.equal(actual, expected)
    assert torch.equal(schedule.pools[0][:3] if single_slot else schedule.pools[0][3:], terminal)
    if not single_slot:
        assert torch.equal(schedule.pools[0][:3], initial)


@pytest.mark.parametrize("stale", [False, True])
def test_gated_bucket_skips_unissued_lane_with_stale_indices(stale: bool) -> None:
    schedule, _ = _schedule(torch.device("cpu"), False)
    active = torch.tensor([True, stale, True])
    if stale:
        schedule.table[-1, 1] = -1
        schedule.table[2, 1] = 99
        schedule.rows[1] = 99
    x = torch.ones((3, 3))
    written = torch.full_like(x, -77)
    schedule.bucket(schedule.table, active, 1, x, x, written, ())
    torch.testing.assert_close(written[0], torch.full((3,), -77.0))
    torch.testing.assert_close(written[1:], x[1:] * 2 + schedule.pools[0][[2, 0]])
    assert torch.equal(schedule.pools[0][4], torch.full((3,), -99.0))


@pytest.mark.gpu
def test_schedule_cuda_conditional_graph(monkeypatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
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


def test_gated_schedule_ptts_prepare_and_publication() -> None:
    from pllm.contracts.packed_rows import label_rows
    from pllm.contracts.request_identity import RequestIdentity
    from pllm.execution.step_input import StepInput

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
