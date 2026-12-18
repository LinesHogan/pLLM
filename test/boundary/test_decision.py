"""Fixed-width decisions from real row execution through worker staging and the completion wire."""

import json
from dataclasses import dataclass, replace

import pytest
import torch

import pllm
from pllm import testing
from pllm.backends.vllm.architecture import hidden_binding
from pllm.backends.vllm.control import (
    BackendDecisions,
    DecisionBatch,
    DecisionRequest,
    decision_outputs,
    reported_call,
)
from pllm.backends.vllm.decisions import DecisionCollector
from pllm.contracts.backend_attachment import DecisionSpec
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.contracts.feedback import DecisionOutput
from pllm.contracts.hidden_locator import HiddenPhase, HiddenSite
from pllm.contracts.tensor_layout import TensorDType
from pllm.execution.tensor_frame import DecisionRows, StepResult

FINAL = testing.final_hidden_binding(2)
RESIDUAL = hidden_binding(0, HiddenSite.RESIDUAL, 2)
IDS = (testing.RequestIdentity("z", 1, 0), testing.RequestIdentity("a", 0, 0))


def _initialize(fields, generator):
    fields["weight"].copy_(torch.arange(64).reshape(16, 4) - 31)


@dataclass(frozen=True)
class Probe(pllm.Workload):
    head = pllm.InstanceState({"weight": (16, 4)}, dtype=torch.float32, init=pllm.Computed(_initialize))

    @pllm.decision
    def classify(self, x=pllm.residual(0), h=pllm.final_hidden(), w=pllm.parameter("head", "weight")):
        return torch.cat((x, h), dim=1) @ w


@dataclass(frozen=True)
class Codes(pllm.Workload):
    @pllm.decision
    def route(self, h=pllm.final_hidden(tokens="prefill")):
        return h.argmax(dim=1).int()


@dataclass(frozen=True)
class Nested(pllm.Workload):
    probe: Probe = Probe()


@pytest.fixture
def config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                architectures=["Qwen2ForCausalLM"],
                model_type="qwen2",
                num_hidden_layers=2,
                hidden_size=8,
                intermediate_size=16,
                vocab_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
        )
    )
    return pllm.ModelConfig(str(tmp_path), max_num_seqs=3, max_num_batched_tokens=16, enable_prefix_caching=True)


def _facts():
    return testing.backend_facts(8, (RESIDUAL, FINAL), layer_count=2, memory_bytes=1 << 20)


def test_linear_probe_owns_exact_rows():
    execution = testing.compile_execution(Probe(), _facts())
    execution.admit(IDS)
    try:
        x = torch.arange(16).reshape(2, 8).float()
        h = x.flip(0) * -2
        expected = torch.nn.functional.linear(torch.cat([x, h], dim=-1), torch.arange(-31, 33).reshape(16, 4).T.float())
        step = testing.step_input(IDS, {RESIDUAL: x, FINAL: h}, token_offset=9, sampler_order=(1, 0))
        result = testing.run_step(execution, step)
        assert isinstance(result, StepResult) and result.decision is not None
        rows = result.decision
        assert rows.identities == IDS and rows.positions == (9, 9)
        x.zero_()
        h.zero_()
        testing.run_step(execution, step)
        torch.testing.assert_close(rows.values, expected, rtol=0, atol=0)
    finally:
        execution.close()


def test_codes_use_only_prompt_endings():
    execution = testing.compile_execution(Codes(), testing.backend_facts(8, (FINAL,), layer_count=2))
    execution.admit(IDS)
    try:
        h = torch.tensor([[1.0, 2.0, 8.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0]])
        step = testing.step_input(IDS, {FINAL: h}, token_offset=3, tokens=("decode", "prefill"))
        result = testing.run_step(execution, step)
        assert isinstance(result, StepResult) and result.decision is not None
        rows = result.decision
        assert rows.identities == (IDS[1],) and rows.positions == (3,)
        torch.testing.assert_close(rows.values, torch.tensor([5], dtype=torch.int32))
    finally:
        execution.close()


@pytest.mark.parametrize("workload", [Codes(), Probe(), Nested()])
def test_schedule_and_prefix_cache(config, workload):
    workload.backend_requirements().check_prefix_cache()
    report = pllm.explain(workload, config)
    spec = report.decision
    assert spec is not None
    if isinstance(workload, Codes):
        assert spec == DecisionSpec("route", TensorDType.INT32, 1, HiddenPhase.PREFILL, 3)
    else:
        name = "probe.classify" if isinstance(workload, Nested) else "classify"
        assert spec == DecisionSpec(name, TensorDType.FLOAT32, 4, HiddenPhase.DECODE, 3)
    assert spec.bytes == spec.width * 12
    assert f"decision {spec.name}" in str(report)
    checked = testing.check(workload, config)
    assert {"row permutation", "request isolation", "mixed prefill/decode", "chunking / tokens=", "preempted"} <= set(
        checked.passed
    )


@dataclass(frozen=True)
class Invalid(pllm.Workload):
    layout: str

    @pllm.decision
    def broken(self, h=pllm.final_hidden()):
        if self.layout == "empty":
            return h[:, :0]
        if self.layout == "wide":
            return h[:, :1].expand(-1, 17)
        if self.layout == "half":
            return h.half()
        if self.layout == "bf16":
            return h.bfloat16()
        if self.layout == "long":
            return h[:, 0].long()
        if self.layout == "rank":
            return h.unsqueeze(-1)
        if self.layout == "rows":
            return h[:1]
        if self.layout == "float_vector":
            return h[:, 0]
        return h.int()


@pytest.mark.parametrize(
    "layout", ["empty", "wide", "half", "bf16", "long", "rank", "rows", "float_vector", "int_matrix"]
)
def test_invalid_decision_layout(layout):
    with pytest.raises(ValueError, match="@pllm.decision"):
        testing.compile_execution(Invalid(layout), _facts())


class All(pllm.Workload):
    @pllm.decision
    def broken(self, h=pllm.final_hidden(tokens="all")):
        return h


@dataclass(frozen=True)
class Twice(pllm.Workload):
    one: Codes = Codes()
    two: Probe = Probe()


def test_invalid_declarations():
    with pytest.raises(ValueError, match='tokens="all"'):
        testing.compile_execution(All(), _facts())
    with pytest.raises(ValueError, match="at most one"):
        testing.compile_execution(Twice(), _facts())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_is_fatal(bad):
    with pytest.raises(ValueError, match="nonfinite"):
        DecisionOutput("probe", (1,), scores=((bad,),))
    execution = testing.compile_execution(Probe(), _facts())
    execution.admit(IDS)
    try:
        values = torch.full((2, 8), bad)
        with pytest.raises(ValueError, match="nonfinite"):
            testing.run_step(execution, testing.step_input(IDS, {FINAL: values, RESIDUAL: values}))
    finally:
        execution.close()


def test_decision_output_contract():
    assert DecisionOutput("route", ()).codes == ()
    for positions, codes, scores in [
        ((1,), (), ()),
        ((1,), (1,), ((1.0,),)),
        ((1, 2), (1,), ()),
        ((2, 1), (1, 2), ()),
        ((1, 1), (1, 2), ()),
    ]:
        with pytest.raises(ValueError):
            DecisionOutput("route", positions, codes, scores)


def test_worker_delivery_saturates_without_drops_and_round_trips():
    spec = DecisionSpec("vote", TensorDType.FLOAT32, 2, HiddenPhase.DECODE, 2)
    collector = DecisionCollector(spec, torch.device("cpu"), slots=1)
    for identity in IDS:
        collector.admit(identity, "gen")
    for offset in range(3, 7):
        identities = IDS if offset % 2 else IDS[::-1]
        expected = testing.step_input(identities, token_offset=offset).rows.latest_decode_rows
        values = torch.tensor([[offset, identity.prompt_index] for identity in identities], dtype=torch.float32)
        collector.record(expected, DecisionRows(identities, (offset, offset), values))
        values.fill_(float("nan"))
    command = BackendDecisions((DecisionRequest("a", "gen", 3, 4), DecisionRequest("z", "gen", 3, 5)))
    decoded = decode_boundary(encode_boundary(command), BackendDecisions)
    reply = reported_call(lambda: encode_boundary(collector.collect(decoded.requests)))
    outputs = decision_outputs([reply], command, spec)
    assert outputs["a"] == (DecisionOutput("vote", (3, 4, 5), scores=((3.0, 0.0), (4.0, 0.0), (5.0, 0.0))),)
    assert outputs["z"] == (
        DecisionOutput("vote", (3, 4, 5, 6), scores=((3.0, 1.0), (4.0, 1.0), (5.0, 1.0), (6.0, 1.0))),
    )
    with pytest.raises(ValueError, match="missing"):
        decision_outputs([reported_call(lambda: encode_boundary(DecisionBatch(())))], command, spec)
    stale = replace(command.requests[0], generation="older")
    with pytest.raises(ValueError, match="stale"):
        decision_outputs([reply], BackendDecisions((stale, command.requests[1])), spec)


def test_worker_rejects_missing_stale_and_retired_rows():
    spec = DecisionSpec("vote", TensorDType.INT32, 1, HiddenPhase.DECODE, 1)
    collector = DecisionCollector(spec, torch.device("cpu"))
    request = DecisionRequest("z", "new", 5, 2)
    old = IDS[0]
    current = replace(old)
    collector.admit(old, "old")
    expected = testing.step_input((old,), token_offset=5).rows.latest_decode_rows
    rows = DecisionRows((old,), (5,), torch.tensor([27], dtype=torch.int32))
    collector.record(expected, rows)
    collector.discard(("z",))
    collector.admit(current, "new")
    with pytest.raises(ValueError, match="missing"):
        collector.collect((request,))
    with pytest.raises(ValueError, match="stale"):
        collector.collect((replace(request, generation="old"),))
    with pytest.raises(ValueError, match="stale"):
        collector.record(expected, rows)
    expected = testing.step_input((current,), token_offset=5).rows.latest_decode_rows
    with pytest.raises(ValueError, match="missing"):
        collector.record(expected, None)
    with pytest.raises(ValueError, match="mismatched"):
        collector.record(expected, replace(rows, positions=(6,)))
    collector.record(expected, DecisionRows((current,), (5,), torch.tensor([41], dtype=torch.int32)))
    assert collector.collect((request,)).entries == (("z", "new", DecisionOutput("vote", (5,), codes=(41,))),)
    collector.discard(("z",))
    with pytest.raises(ValueError, match="missing"):
        collector.collect((request,))


def test_retirement_preserves_in_flight_copy_and_late_discard_is_generation_scoped():
    spec = DecisionSpec("vote", TensorDType.INT32, 1, HiddenPhase.PREFILL, 1)
    collector = DecisionCollector(spec, torch.device("cpu"))
    first = IDS[0]
    second = replace(first, sample_index=1)
    for identity, generation, code in ((first, "first", -4), (second, "second", 8)):
        collector.admit(identity, generation)
        expected = testing.step_input((identity,), token_offset=2, tokens=("prefill",)).rows.producer_rows(spec.phase)
        batch = DecisionRows((identity,), (2,), torch.tensor([code], dtype=torch.int32))
        collector.record(expected, batch)
        if identity is first:
            collector.retire(("z",))
            with pytest.raises(ValueError, match="stale"):
                collector.record(expected, batch)

    old = DecisionRequest("z", "first", 3, 1)
    new = replace(old, generation="second")
    assert collector.collect((old,)).entries[0][2] == DecisionOutput("vote", (2,), codes=(-4,))
    collector.discard(("z",), generation="first")
    with pytest.raises(ValueError, match="stale"):
        collector.collect((old,))
    assert collector.collect((new,)).entries[0][2] == DecisionOutput("vote", (2,), codes=(8,))


def test_worker_checks_capacity_finiteness_and_empty_decode():
    spec = DecisionSpec("score", TensorDType.FLOAT32, 1, HiddenPhase.DECODE, 1)
    collector = DecisionCollector(spec, torch.device("cpu"))
    collector.admit(IDS[0], "g")
    first = DecisionRequest("z", "g", 3, 1)
    assert collector.collect((first,)).entries[0][2] == DecisionOutput("score", ())
    expected = testing.step_input(IDS, token_offset=3).rows.latest_decode_rows
    with pytest.raises(ValueError, match="capacity"):
        collector.record(expected, DecisionRows(IDS, (3, 3), torch.ones(2, 1)))
    with pytest.raises(ValueError, match="nonfinite"):
        collector.record(expected[:1], DecisionRows(IDS[:1], (3,), torch.tensor([[float("inf")]])))
    with pytest.raises(ValueError, match="missing"):
        collector.collect((replace(first, generated=2),))


class _WithTelemetry(pllm.Workload):
    @pllm.export(name="debug", every=2, max_rows=1, max_cols=1)
    def observe(self, h=pllm.final_hidden()):
        return h

    @pllm.decision
    def code(self, h=pllm.final_hidden()):
        return h[:, 0].int()


def test_export_sampling_and_truncation_do_not_affect_decisions():
    execution = testing.compile_execution(_WithTelemetry(), testing.backend_facts(8, (FINAL,), layer_count=2))
    execution.admit(IDS)
    try:
        for step_id in range(2):
            values = torch.arange(16).reshape(2, 8).float() + step_id
            step = testing.step_input(IDS, {FINAL: values}, token_offset=4 + step_id, step_id=step_id)
            result = testing.run_step(execution, step)
            assert isinstance(result, StepResult) and result.decision is not None
            assert result.decision.positions == (4 + step_id,) * 2
            assert result.decision.identities == IDS
            torch.testing.assert_close(result.decision.values, torch.tensor([step_id, step_id + 8], dtype=torch.int32))
        events = [event for event in execution.trace.snapshot().events if event.tensor_name == "debug"]
        assert len(events) == 1 and events[0].positions == (4,)
    finally:
        execution.close()


def test_collector_clear_recovers_pending_bad_slots_and_generation_discard():
    spec = DecisionSpec("score", TensorDType.FLOAT32, 2, HiddenPhase.DECODE, 2)
    collector = DecisionCollector(spec, torch.device("cpu"), slots=2)
    collector.admit_batch(((IDS[0], "gen-a", True), (IDS[1], "gen-b", True)))
    # Transactional batch admission must reject conflicts without mutating collector state.
    with pytest.raises(ValueError, match="conflicting"):
        collector.admit_batch(((replace(IDS[0], request_id="fresh"), "gen-c", True), (IDS[0], "gen-a", True)))
    # Discard by generation alone cleans up requests aborted before add_requests rebinding.
    collector.discard((), generation="gen-b")
    with pytest.raises(ValueError, match="stale"):
        collector.collect((DecisionRequest("a", "gen-b", 3, 1),))
    # Leave duplicate pending positions across both slots and verify clear() recovers slots for clean re-admission.
    expected = testing.step_input((IDS[0],), token_offset=3).rows.latest_decode_rows
    collector.record(expected, DecisionRows((IDS[0],), (3,), torch.tensor([[0.1, 0.9]])))
    collector.record(expected, DecisionRows((IDS[0],), (3,), torch.tensor([[0.2, 0.8]])))
    collector.clear()
    collector.admit(IDS[0], "gen-a")
    collector.record(expected, DecisionRows((IDS[0],), (3,), torch.tensor([[0.25, 0.75]])))
    out = collector.collect((DecisionRequest("z", "gen-a", 3, 2),)).entries[0][2]
    assert out == DecisionOutput("score", (3,), scores=((0.25, 0.75),))


def test_collector_evicts_delivered_positions_and_preserves_lookahead():
    spec = DecisionSpec("score", TensorDType.FLOAT32, 2, HiddenPhase.DECODE, 1)
    collector = DecisionCollector(spec, torch.device("cpu"))
    collector.admit(IDS[0], "gen")
    for offset in range(3, 8):
        expected = testing.step_input((IDS[0],), token_offset=offset).rows.latest_decode_rows
        collector.record(expected, DecisionRows((IDS[0],), (offset,), torch.tensor([[float(offset), 1.0]])))
    # Failed collect (asking beyond recorded rows) must remain atomic and evict nothing.
    with pytest.raises(ValueError, match="missing"):
        collector.collect((DecisionRequest("z", "gen", 3, 10),))
    # Deliver positions [3, 4, 5]; lookahead [6, 7] stays, delivered positions are evicted.
    first = collector.collect((DecisionRequest("z", "gen", 3, 4),)).entries[0][2]
    assert first.positions == (3, 4, 5)
    # Re-collecting an already-evicted position fails; re-recording a past position is rejected as duplicate.
    with pytest.raises(ValueError, match="missing"):
        collector.collect((DecisionRequest("z", "gen", 3, 2),))
    stale_expected = testing.step_input((IDS[0],), token_offset=4).rows.latest_decode_rows
    collector.record(stale_expected, DecisionRows((IDS[0],), (4,), torch.tensor([[4.0, 1.0]])))
    with pytest.raises(ValueError, match="duplicate"):
        collector.drain()
    # Lookahead positions [6, 7] remain intact after eviction of [3, 4, 5].
    collector.clear()
    collector.admit(IDS[0], "gen2")
    for offset in range(3, 8):
        expected = testing.step_input((IDS[0],), token_offset=offset).rows.latest_decode_rows
        collector.record(expected, DecisionRows((IDS[0],), (offset,), torch.tensor([[float(offset), 2.0]])))
    collector.collect((DecisionRequest("z", "gen2", 3, 4),))
    second = collector.collect((DecisionRequest("z", "gen2", 6, 3),)).entries[0][2]
    assert second == DecisionOutput("score", (6, 7), scores=((6.0, 2.0), (7.0, 2.0)))


def test_decision_outputs_rejects_tp_rank_disagreement():
    code_spec = DecisionSpec("route", TensorDType.INT32, 1, HiddenPhase.DECODE, 1)
    cmd = BackendDecisions((DecisionRequest("z", "gen", 3, 3),))
    rank0 = reported_call(
        lambda: encode_boundary(DecisionBatch((("z", "gen", DecisionOutput("route", (3, 4), codes=(1, 2))),)))
    )
    rank1_bad = reported_call(
        lambda: encode_boundary(DecisionBatch((("z", "gen", DecisionOutput("route", (3, 4), codes=(1, 3))),)))
    )
    assert decision_outputs([rank0, rank0], cmd, code_spec)["z"][0].codes == (1, 2)
    with pytest.raises(ValueError, match="disagreed on decision codes"):
        decision_outputs([rank0, rank1_bad], cmd, code_spec)

    score_spec = DecisionSpec("score", TensorDType.FLOAT32, 2, HiddenPhase.DECODE, 1)
    s_rank0 = reported_call(
        lambda: encode_boundary(
            DecisionBatch((("z", "gen", DecisionOutput("score", (3, 4), scores=((1.0, 2.0), (3.0, 4.0)))),))
        )
    )
    s_rank1_close = reported_call(
        lambda: encode_boundary(
            DecisionBatch((("z", "gen", DecisionOutput("score", (3, 4), scores=((1.00001, 2.0), (3.0, 3.99999)))),))
        )
    )
    s_rank1_bad = reported_call(
        lambda: encode_boundary(
            DecisionBatch((("z", "gen", DecisionOutput("score", (3, 4), scores=((1.0, 2.5), (3.0, 4.0)))),))
        )
    )
    assert decision_outputs([s_rank0, s_rank1_close], cmd, score_spec)["z"][0].scores == ((1.0, 2.0), (3.0, 4.0))
    with pytest.raises(ValueError, match="disagreed on decision scores"):
        decision_outputs([s_rank0, s_rank1_bad], cmd, score_spec)
