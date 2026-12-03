"""Generic nonlinear transitions and per-lane carry ownership."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
from torch.fx import GraphModule

from pllm.contracts.write_contract import (
    IN_PLACE,
    OVERWRITE,
    DeferCopies,
    FieldKey,
    WriteContract,
)
from pllm.execution.cross_step import analyze_pure_transition
from pllm.execution.gated_transition import GatedTransition, execute_gated_transition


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
    assert result.source is None
    assert result.write_contract == WriteContract((("state", IN_PLACE),))
    assert result.gated is None
    assert torch.equal(sample, torch.ones(3))


def test_vector_gate_and_readout_dependent_heavy_are_not_split() -> None:
    def vector(state: torch.Tensor, x: torch.Tensor):
        return state.sum(), (torch.where(x > 0, state.sin(), state),)

    analysis = analyze_pure_transition(vector, (torch.ones(3), torch.ones(3)), state_fields=("state",))
    assert analysis.write_contract.mode("state") == OVERWRITE
    assert analysis.gated is None

    def coupled(state: torch.Tensor, x: torch.Tensor):
        heavy = state.sin()
        return heavy.sum(), (torch.where(x.sum() > 0, heavy, state),)

    analysis = analyze_pure_transition(coupled, (torch.ones(3), torch.ones(3)), state_fields=("state",))
    assert analysis.gated is None


def test_invalid_executor_shape_and_gate_fail_before_stores() -> None:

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
        ("state",),
    )
    pool = torch.ones(2, 3)
    with pytest.raises(AssertionError):
        execute_gated_transition(transition, {"state": pool}, torch.tensor([0]), torch.tensor([1]))
    with pytest.raises(AssertionError):
        execute_gated_transition(transition, {"state": pool}, torch.tensor([[0]]), torch.tensor([[1]]))
    assert torch.equal(pool, torch.ones(2, 3))


def test_distinct_gates_preserve_overwrites_without_extraction() -> None:
    def step(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, x: torch.Tensor):
        gate = x.sum() > 0
        return x, (torch.where(gate, a.sin(), a), torch.where(gate, b.cos(), b), torch.where(x.sum() < -2, c.exp(), c))

    analysis = analyze_pure_transition(step, (torch.ones(3),) * 4, state_fields=("a", "b", "c"))
    assert analysis.gated is None
    assert analysis.write_contract.fields == tuple((key, OVERWRITE) for key in ("a", "b", "c"))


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
    assert result.gated is not None
    assert result.gated.heavy_fields == ("M", "S")


def test_broadcast_and_dtype_promoting_where_branches_are_not_misextracted() -> None:
    def broadcast_step(state: torch.Tensor, x: torch.Tensor):
        return state.sum(), (torch.where(x.sum() > 0, x.sin(), state),)

    b_result = analyze_pure_transition(broadcast_step, (torch.zeros(3), torch.ones(1)), state_fields=("state",))
    assert b_result.write_contract.mode("state") == OVERWRITE
    assert b_result.gated is None

    def mixed_dtype_step(state: torch.Tensor, x: torch.Tensor):
        return state.sum(), (torch.where(x.sum() > 0, x.to(torch.float16).sin(), state),)

    d_result = analyze_pure_transition(
        mixed_dtype_step,
        (torch.zeros(3, dtype=torch.float32), torch.ones(3, dtype=torch.float32)),
        state_fields=("state",),
    )
    assert d_result.write_contract.mode("state") == OVERWRITE
    assert d_result.gated is None


def test_meta_device_factory_skips_gated_graph_installation() -> None:
    def step(state: torch.Tensor, x: torch.Tensor):
        offset = torch.arange(3, device=state.device, dtype=state.dtype)
        return state + offset, (torch.where(x.sum() > 0, state + offset + x, state),)

    result = analyze_pure_transition(
        step, (torch.empty(3, device="meta"), torch.empty(3, device="meta")), state_fields=("state",)
    )
    assert result.write_contract.mode("state") == OVERWRITE
    assert result.gated is None


def test_meta_literal_in_heavy_graph_is_declined() -> None:
    def step(s: torch.Tensor, x: torch.Tensor):
        return x, (torch.where(x.sum() > 0, s + torch.tensor([2.0, 3.0, 4.0], device=x.device), s),)

    result = analyze_pure_transition(step, (torch.empty(3, device="meta"),) * 2, state_fields=("s",))
    assert result.source is not None
    assert result.gated is None


def test_forward_ad_declines_extracted_transition() -> None:
    with torch.autograd.forward_ad.dual_level():
        sample = torch.autograd.forward_ad.make_dual(torch.ones(3), torch.ones(3))
        result = analyze_pure_transition(
            lambda s: (s, (torch.where(s.sum() > 0, s.sin(), s),)), (sample,), state_fields=("s",)
        )
        assert result.source is None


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
