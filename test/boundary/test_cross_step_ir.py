"""Generic nonlinear transitions, cyclic prefix liveness and per-lane carry ownership."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
from torch.fx import GraphModule

import pllm
from pllm.contracts.cross_step import GatedTransition, RecurrenceGraph, StateEdge
from pllm.contracts.write_contract import (
    IN_PLACE,
    OVERWRITE,
    DeferCopies,
    FieldKey,
    PrefixAppendWrite,
    WriteContract,
)
from pllm.execution.cross_step import analyze_cross_step_liveness, analyze_pure_transition, execute_gated_transition
from pllm.execution.ptts.page_bundle import DeferredCopies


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
    assert result.fallback_reason is None
    assert result.write_contract.fields == (("memory", OVERWRITE),)
    assert result.write_contract.copy_policy == DeferCopies()
    (transition,) = result.transitions
    assert transition.written_fields == ("memory",)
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
    assert len(result.recurrence.edges) == 3
    assert all(edge.delta_step == 1 for edge in result.recurrence.edges)


def test_unconditional_fresh_identity_and_alias_classification() -> None:
    def step(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
        return a.sum(), (a.sin(), b, c.view_as(c))

    result = analyze_pure_transition(step, (torch.ones(2),) * 3, state_fields=("a", "b", "c"))
    assert result.write_contract.fields == (("a", OVERWRITE), ("c", IN_PLACE))
    assert result.transitions == ()

    def identity(a: torch.Tensor):
        return a.sum(), (a,)

    untouched = analyze_pure_transition(identity, (torch.ones(2),), state_fields=("a",))
    assert untouched.write_contract.fields == ()


@pytest.mark.parametrize("negate", [False, True])
def test_per_lane_heavy_skip_inheritance_and_untouched_pools(negate: bool) -> None:
    step = _transition(negate=negate)
    result = analyze_pure_transition(step, _samples(), state_fields=_FIELDS)
    (transition,) = result.transitions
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
    assert len(predicates) == 3 and all(predicates)  # Two heavy branches, one carry branch.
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

    transition = GatedTransition(gate, readout, heavy, ("i",), WriteContract((("i", OVERWRITE),)))
    pool = torch.tensor([[0], [99], [-1]])
    outputs = execute_gated_transition(
        transition, {"i": pool}, torch.tensor([[0, 1]]), torch.tensor([[2, -1]]), (torch.ones(2, 1),), speculative=True
    )
    torch.testing.assert_close(outputs[0], torch.ones(1))
    assert outputs[1] is None
    assert pool.tolist() == [[0], [99], [1]]


def _cyclic(
    *, where_cursor: bool = False, scatter: bool = False, unsafe_read: bool = False, dtype: torch.dtype = torch.int64
):
    def step(buffer: torch.Tensor, length: torch.Tensor, x: torch.Tensor):
        capacity = buffer.shape[0]
        increment = length + 1
        complete = increment == capacity
        if scatter:
            appended = buffer.scatter(0, length.reshape(1, 1).expand(1, x.numel()), x.unsqueeze(0))
        else:
            appended = torch.index_put(buffer, (length.reshape(1),), x.unsqueeze(0))
        output = (
            buffer.sum(0)
            if unsafe_read
            else torch.where(torch.arange(capacity, dtype=dtype)[:, None] < length, buffer, 0).sum(0)
        )
        next_length = torch.where(complete, 0, increment) if where_cursor else increment % capacity
        return output, {"buffer": torch.where(complete, torch.zeros_like(buffer), appended), "length": next_length}

    return step


@pytest.mark.parametrize("where_cursor", [False, True])
@pytest.mark.parametrize("scatter", [False, True])
@pytest.mark.parametrize("capacity", [1, 4, 7])
def test_scev_and_prefix_liveness_without_special_update_type(where_cursor: bool, scatter: bool, capacity: int) -> None:
    step = _cyclic(where_cursor=where_cursor, scatter=scatter)
    samples = (torch.zeros(capacity, 3), torch.tensor(0), torch.ones(3))
    analysis = analyze_pure_transition(step, samples, state_fields=("buffer", "length"))
    graph = analyze_cross_step_liveness(analysis)
    assert analysis.fallback_reason is None
    assert graph == analysis.recurrence
    assert graph.write_contract.mode("buffer") == PrefixAppendWrite("length", capacity, zero_tail=True)
    assert graph.write_contract.mode("length") == OVERWRITE
    assert graph.write_contract.copy_policy == DeferCopies()
    assert graph.edges[0].region == "[0:length]"
    # Exercise the inductive invariant through several resets, from every cursor.
    for start in range(capacity):
        buffer = torch.zeros(capacity, 3)
        buffer[:start] = 2
        length = torch.tensor(start)
        for _ in range(2 * capacity + 1):
            _, state = step(buffer, length, torch.ones(3))
            buffer, length = state["buffer"], state["length"]
            assert 0 <= int(length) < capacity
            assert not bool(buffer[int(length) :].any())


def test_unconfined_tail_read_retains_in_place() -> None:
    result = analyze_pure_transition(
        _cyclic(unsafe_read=True),
        (torch.zeros(4, 3), torch.tensor(0), torch.ones(3)),
        state_fields=("buffer", "length"),
    )
    assert result.write_contract.mode("buffer") == IN_PLACE
    assert result.write_contract.prefix_appends == ()


@pytest.mark.parametrize("failure", ["opaque", "in_place", "autograd", "random", "shape"])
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
        return state, (state,)

    result = analyze_pure_transition(step, (sample,), state_fields=("state",))
    assert result.fallback_reason is not None
    assert result.write_contract == WriteContract((("state", IN_PLACE),))
    assert result.transitions == ()
    assert torch.equal(sample, torch.ones(3))


def test_expert_opaque_gating_uses_the_same_executor() -> None:
    calls: list[bool] = []

    @pllm.op_contract(writes="overwrite", when="gate")
    def opaque(state: torch.Tensor, x: torch.Tensor, gate: torch.Tensor):
        # This data-dependent host access cannot be fake-traced.
        calls.append(bool(gate))
        return state.sum(), (state.sin() + x.square(),)

    samples = (torch.ones(3), torch.ones(3), torch.tensor(True))
    no_readout = analyze_pure_transition(opaque, samples, state_fields=("state",))
    assert no_readout.write_contract.mode("state") == OVERWRITE
    assert not no_readout.transitions and not calls

    def readout(state: torch.Tensor, x: torch.Tensor, gate: torch.Tensor):
        return state.sum()

    analysis = analyze_pure_transition(opaque, samples, state_fields=("state",), readout=readout)
    assert not calls and analysis.source is None
    (transition,) = analysis.transitions
    pool = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [-99.0] * 3, [-99.0] * 3])
    before = pool.clone()
    x = torch.full((2, 3), 2.0)
    gates = torch.tensor([True, False])
    # Claim both destinations. The non-firing lane must complete its own carry
    # because DeferredCopies will no longer materialize the claimed destination.
    deferred = DeferredCopies({"state": 0}, {("state", 0): {2: 0, 3: 1}})
    pairs = [deferred.slots("state", 0, destination, True) for destination in (2, 3)]
    src = torch.tensor([[pair[0] for pair in pairs]])
    dst = torch.tensor([[pair[1] for pair in pairs]])
    with patch("pllm.execution.gated_transition.device_branch", wraps=_branch) as branch:
        output = execute_gated_transition(transition, {"state": pool}, src, dst, (x, gates))
    assert branch.call_count == 2
    assert calls == [True]
    assert torch.equal(pool[2], before[0].sin() + x[0].square())
    assert torch.equal(pool[3], before[1])
    assert torch.equal(pool[:2], before[:2])
    assert torch.equal(torch.stack(cast(tuple[torch.Tensor, ...], output)), before[:2].sum(1))
    pending: list[Any] = []
    deferred.materialize(pending.extend)
    assert not pending


@contextmanager
def _branch(predicate: torch.Tensor, *, share_stream: bool) -> Generator[None]:
    assert share_stream
    assert bool(predicate)
    yield


@pytest.mark.parametrize("delta", [1, 2, 7])
def test_prograde_layer_edges_and_immutable_ir(delta: int) -> None:
    graph = RecurrenceGraph((StateEdge("state"),), WriteContract((("state", OVERWRITE),)))
    graph = graph.with_layer_edge("state", 3, 3 + delta).with_layer_edge("aux", 1, 4)
    assert graph.lookahead_slacks == (delta, 3)
    assert graph.edges[1].delta_step == 0 and graph.edges[1].delta_layer == delta
    assert graph.edges[1].delta_pos == 0
    with pytest.raises(FrozenInstanceError):
        setattr(graph, "edges", ())
    with pytest.raises(FrozenInstanceError):
        setattr(graph.edges[0], "kill", True)


@pytest.mark.parametrize("delta", [0, -1, -5])
def test_nonprograde_layer_edges_are_rejected(delta: int) -> None:
    with pytest.raises(ValueError, match="prograde"):
        StateEdge("state", delta_step=0, delta_layer=delta)
    with pytest.raises(ValueError, match="prograde"):
        RecurrenceGraph((), WriteContract()).with_layer_edge("state", 3, 3 + delta)


def test_vector_gate_and_readout_dependent_heavy_are_not_split() -> None:
    def vector(state: torch.Tensor, x: torch.Tensor):
        return state.sum(), (torch.where(x > 0, state.sin(), state),)

    analysis = analyze_pure_transition(vector, (torch.ones(3), torch.ones(3)), state_fields=("state",))
    assert analysis.write_contract.mode("state") == OVERWRITE
    assert not analysis.transitions

    def coupled(state: torch.Tensor, x: torch.Tensor):
        heavy = state.sin()
        return heavy.sum(), (torch.where(x.sum() > 0, heavy, state),)

    analysis = analyze_pure_transition(coupled, (torch.ones(3), torch.ones(3)), state_fields=("state",))
    assert not analysis.transitions


def test_invalid_executor_shape_and_gate_fail_before_stores() -> None:
    contract = WriteContract((("state", OVERWRITE),))

    def gate(state: torch.Tensor):
        return torch.ones(2, dtype=torch.bool)

    def readout(state: torch.Tensor):
        return state

    def heavy(state: torch.Tensor) -> dict[str, torch.Tensor]:
        return {}

    transition = GatedTransition(
        gate,
        readout,
        heavy,
        ("state",),
        contract,
    )
    pool = torch.ones(2, 3)
    with pytest.raises(ValueError, match="shape"):
        execute_gated_transition(transition, {"state": pool}, torch.tensor([0]), torch.tensor([1]))
    with pytest.raises(ValueError, match="scalar boolean"):
        execute_gated_transition(transition, {"state": pool}, torch.tensor([[0]]), torch.tensor([[1]]))
    assert torch.equal(pool, torch.ones(2, 3))


@pytest.mark.parametrize("failure", ["reset", "clear", "accumulate", "index", "partial", "tail", "mask_axis", "cursor"])
def test_prefix_proof_rejects_near_matches(failure: str) -> None:
    def step(buffer: torch.Tensor, length: torch.Tensor, x: torch.Tensor):
        increment = length + (2 if failure == "cursor" else 1)
        reset = increment == (3 if failure == "reset" else 4)
        index = (length + 1) % 4 if failure == "index" else length
        if failure == "partial":
            appended = buffer.scatter(0, index.reshape(1, 1), x[:1].reshape(1, 1))
        else:
            appended = torch.index_put(buffer, (index.reshape(1),), x.unsqueeze(0), accumulate=failure == "accumulate")
        if failure == "tail":
            output = appended.sum()
        elif failure == "mask_axis":
            output = torch.where(torch.arange(4)[None, :] < length, buffer, 0).sum()
        else:
            output = x.sum()
        cleared = torch.ones_like(buffer) if failure == "clear" else torch.zeros_like(buffer)
        return output, (torch.where(reset, cleared, appended), increment % 4)

    result = analyze_pure_transition(
        step, (torch.zeros(4, 4), torch.tensor(0), torch.ones(4)), state_fields=("buffer", "length")
    )
    assert result.write_contract.prefix_appends == ()
    assert result.fallback_reason is None
    if failure != "cursor":
        assert result.write_contract.mode("buffer") == IN_PLACE


def test_masked_appended_read_and_layer_edges_survive_liveness() -> None:
    def step(buffer: torch.Tensor, length: torch.Tensor, x: torch.Tensor):
        increment = length + 1
        appended = torch.index_put(buffer, (length.reshape(1),), x.unsqueeze(0))
        output = torch.where(torch.arange(4)[:, None] < increment, appended, 0).sum(0)
        return output, (torch.where(increment == 4, torch.zeros_like(buffer), appended), increment % 4)

    result = analyze_pure_transition(
        step, (torch.zeros(4, 3), torch.tensor(0), torch.ones(3)), state_fields=("buffer", "length")
    )
    graph = result.recurrence.with_layer_edge("buffer", 2, 7)
    graph = analyze_cross_step_liveness(replace(result, recurrence=graph))
    assert graph.write_contract.mode("buffer") == PrefixAppendWrite("length", 4)
    assert graph.lookahead_slacks == (5,)
    assert graph.edges[-1].source_layer == 2 and graph.edges[-1].target_layer == 7


def test_shared_gate_groups_multiple_fields_and_distinct_gates_remain_separate() -> None:
    def step(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, x: torch.Tensor):
        gate = x.sum() > 0
        return x, (torch.where(gate, a.sin(), a), torch.where(gate, b.cos(), b), torch.where(x.sum() < -2, c.exp(), c))

    analysis = analyze_pure_transition(step, (torch.ones(3),) * 4, state_fields=("a", "b", "c"))
    first, second = analysis.transitions
    assert first.written_fields == ("a", "b") and second.written_fields == ("c",)
    assert analysis.recurrence.edges[0].gate == first.contract.gate
    assert analysis.recurrence.edges[1].gate == first.contract.gate
    assert analysis.recurrence.edges[2].gate == second.contract.gate
    assert all(edge.kill for edge in analysis.recurrence.edges)


def test_mutating_expert_does_not_change_readout_alias_or_source() -> None:
    @pllm.op_contract(writes="overwrite", when="gate")
    def opaque(state: torch.Tensor, gate: torch.Tensor):
        state.fill_(7)
        return state, (state,)

    def readout(state: torch.Tensor, gate: torch.Tensor):
        return state

    result = analyze_pure_transition(
        opaque, (torch.ones(3), torch.tensor(True)), state_fields=("state",), readout=readout
    )
    pool = torch.tensor([[1.0, 2.0, 3.0], [-9.0] * 3])
    output = execute_gated_transition(
        result.transitions[0], {"state": pool}, torch.tensor([[0]]), torch.tensor([[1]]), (torch.tensor([True]),)
    )
    assert torch.equal(cast(torch.Tensor, output[0]), torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(pool[0], cast(torch.Tensor, output[0]))
    assert torch.equal(pool[1], torch.full((3,), 7.0))


def test_cuda_warmup_masks_stores_without_host_predicate_reads() -> None:
    def step(state: torch.Tensor, gate: torch.Tensor):
        return state.sum(), (torch.where(gate, state.sin(), state),)

    analysis = analyze_pure_transition(step, (torch.ones(2), torch.tensor(True)), state_fields=("state",))
    (transition,) = analysis.transitions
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
        patch("pllm.execution.gated_transition.device_branch", warmup),
        patch("pllm.execution.gated_transition.copy_pages", cpu_copy),
    ):
        execute_gated_transition(
            replace(transition, heavy=heavy),
            {"state": pool},
            torch.tensor([[0, 1]]),
            torch.tensor([[2, 3]]),
            (torch.tensor([True, False]),),
        )
    assert len(calls) == 2  # Cold warmup runs both heavy bodies; replay uses device IFs.
    assert torch.equal(pool[2], before[0].sin())
    assert torch.equal(pool[3].view(torch.uint8), before[1].view(torch.uint8))
    assert torch.equal(pool[:2].view(torch.uint8), before[:2].view(torch.uint8))


@pytest.mark.parametrize("escape", ["readout", "other_state"])
def test_prefix_tail_cannot_escape_through_returned_buffer(escape: str) -> None:
    def step(buffer: torch.Tensor, length: torch.Tensor, other: torch.Tensor, x: torch.Tensor):
        increment = length + 1
        appended = torch.index_put(buffer, (length.reshape(1),), x.unsqueeze(0))
        updated = torch.where(increment == 4, torch.zeros_like(buffer), appended)
        output = updated if escape == "readout" else x
        return output, (updated, increment % 4, updated if escape == "other_state" else other)

    result = analyze_pure_transition(
        step,
        (torch.zeros(4, 3), torch.tensor(0), torch.zeros(4, 3), torch.ones(3)),
        state_fields=("buffer", "length", "other"),
    )
    assert result.write_contract.mode("buffer") == IN_PLACE


def test_real_opaque_custom_op_without_fake_implementation_falls_back() -> None:
    @torch.library.custom_op("pllm_cross_step_test::opaque_update", mutates_args=())
    def opaque(state: torch.Tensor) -> torch.Tensor:
        return state.sin()

    def step(state: torch.Tensor):
        return state, (opaque(state),)

    result = analyze_pure_transition(step, (torch.ones(3),), state_fields=("state",))
    assert result.write_contract.mode("state") == IN_PLACE
    assert result.fallback_reason is not None
    assert torch.equal(step(torch.ones(3))[1][0], torch.ones(3).sin())


def test_named_expert_predicate_is_resolved_without_tracing() -> None:
    class Opaque:
        @staticmethod
        def gate(state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x.sum() > 0

        @pllm.op_contract(writes="overwrite", when="gate")
        def __call__(self, state: torch.Tensor, x: torch.Tensor):
            return state.sum(), (state.sin() + x,)

    def readout(state: torch.Tensor, x: torch.Tensor):
        return state.sum()

    result = analyze_pure_transition(
        Opaque().__call__, (torch.ones(3), torch.ones(3)), state_fields=("state",), readout=readout
    )
    # Bound methods resolve named predicates on their owner.
    assert len(result.transitions) == 1
    assert bool(result.transitions[0].gate(torch.ones(3), torch.ones(3)))


def test_vector_matmul_readout_sharing_error_with_nonlinear_heavy_extracts_gate() -> None:
    def step(M: torch.Tensor, S: torch.Tensor, V: torch.Tensor, x: torch.Tensor):
        pred = x @ M
        err = pred - x
        gate = err.square().mean() > 0.5
        S_new = 0.9 * S - 0.1 * torch.nn.functional.silu(torch.outer(x, err))
        M_new = 0.99 * M + S_new
        return pred, {"M": torch.where(gate, M_new, M), "S": torch.where(gate, S_new, S), "V": V}

    d = 4
    result = analyze_pure_transition(
        step,
        (torch.zeros(d, d), torch.zeros(d, d), torch.zeros(8, d), torch.zeros(d)),
        state_fields=("M", "S", "V"),
    )
    assert result.write_contract.fields == (("M", OVERWRITE), ("S", OVERWRITE))
    assert len(result.transitions) == 1
    assert result.transitions[0].written_fields == ("M", "S")


def test_broadcast_and_dtype_promoting_where_branches_are_not_misextracted() -> None:
    def broadcast_step(state: torch.Tensor, x: torch.Tensor):
        return state.sum(), (torch.where(x.sum() > 0, x.sin(), state),)

    b_result = analyze_pure_transition(broadcast_step, (torch.zeros(3), torch.ones(1)), state_fields=("state",))
    assert b_result.write_contract.mode("state") == OVERWRITE
    assert b_result.transitions == ()

    def mixed_dtype_step(state: torch.Tensor, x: torch.Tensor):
        return state.sum(), (torch.where(x.sum() > 0, x.to(torch.float16).sin(), state),)

    d_result = analyze_pure_transition(
        mixed_dtype_step,
        (torch.zeros(3, dtype=torch.float32), torch.ones(3, dtype=torch.float32)),
        state_fields=("state",),
    )
    assert d_result.write_contract.mode("state") == OVERWRITE
    assert d_result.transitions == ()


def test_meta_device_factory_skips_gated_graph_installation() -> None:
    def step(state: torch.Tensor, x: torch.Tensor):
        offset = torch.arange(3, device=state.device, dtype=state.dtype)
        return state + offset, (torch.where(x.sum() > 0, state + offset + x, state),)

    result = analyze_pure_transition(
        step, (torch.empty(3, device="meta"), torch.empty(3, device="meta")), state_fields=("state",)
    )
    assert result.write_contract.mode("state") == OVERWRITE
    assert result.transitions == ()


@pytest.mark.parametrize("dtype,n", [(torch.int8, 130), (torch.uint8, 258), (torch.bfloat16, 300), (torch.int64, 300)])
def test_prefix_positions_require_nonwrapping_integer_dtype(dtype: torch.dtype, n: int) -> None:
    result = analyze_pure_transition(
        _cyclic(dtype=dtype), (torch.zeros(n, 3), torch.tensor(0), torch.ones(3)), state_fields=("buffer", "length")
    )
    assert isinstance(result.write_contract.mode("buffer"), PrefixAppendWrite) == (dtype == torch.int64)


def test_meta_literal_in_heavy_graph_is_declined() -> None:
    def step(s: torch.Tensor, x: torch.Tensor):
        return x, (torch.where(x.sum() > 0, s + torch.tensor([2.0, 3.0, 4.0], device=x.device), s),)

    result = analyze_pure_transition(step, (torch.empty(3, device="meta"),) * 2, state_fields=("s",))
    assert result.source is not None
    assert not result.transitions


def test_forward_ad_declines_extracted_transition() -> None:
    with torch.autograd.forward_ad.dual_level():
        sample = torch.autograd.forward_ad.make_dual(torch.ones(3), torch.ones(3))
        result = analyze_pure_transition(
            lambda s: (s, (torch.where(s.sum() > 0, s.sin(), s),)), (sample,), state_fields=("s",)
        )
        assert result.source is None
