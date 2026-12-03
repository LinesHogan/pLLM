"""Multi-field residuals, causal chunk duality and prograde auxiliary results on CPU."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest
import torch

import pllm
from pllm import testing

# Boundary tests inspect internal binding and runtime ownership.
# pyright: reportPrivateUsage=false
from pllm.contracts.packed_rows import label_rows
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType, TensorFieldSpec, TensorLayoutSpec
from pllm.contracts.write_contract import IN_PLACE, OVERWRITE, PREFIX_APPEND, FieldWriteMode
from pllm.execution.cuda_graph import conditional_graph_pool
from pllm.execution.declaration import Dimensions
from pllm.execution.model_sites import ResidualRewrite
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.residual_state import StepMemory
from pllm.execution.residual_state_schedule import StepMemorySchedule
from pllm.execution.step_input import StepInput
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.workload_lowering import lower_workload
from pllm.testing import backend_facts, compile_execution
from pllm.workload import read_workload


class CoupledFields(pllm.Workload):
    memory = pllm.RequestState(
        fields={"a": pllm.Field((3,), torch.float32), "b": pllm.Field((3,), torch.bfloat16), "c": (3,)},
        dtype=torch.float32,
    )


class CoupledState(CoupledFields):
    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor = pllm.parameter("memory", "a"),
        b: torch.Tensor = pllm.parameter("memory", "b"),
        c: torch.Tensor = pllm.parameter("memory", "c"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        next_a = (a + (x + y).squeeze(0) * 0.1 + b.float() * 0.2).tanh()
        next_b = (b.float() * 0.5 + next_a.square()).to(b.dtype)
        return x + y + next_a + c, {"a": next_a, "b": next_b}


class QuadraticCarry(CoupledState):
    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self: CoupledState,
        x: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor = pllm.parameter("memory", "a"),
        b: torch.Tensor = pllm.parameter("memory", "b"),
        c: torch.Tensor = pllm.parameter("memory", "c"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return CoupledState.step(self, x, y, a, b, c)

    @step.chunk_rule(chunk=4)
    def step_chunk(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor = pllm.parameter("memory", "a"),
        b: torch.Tensor = pllm.parameter("memory", "b"),
        c: torch.Tensor = pllm.parameter("memory", "c"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        outputs: list[torch.Tensor] = []
        for index in range(len(x)):
            output, update = super().step(x[index : index + 1], y[index : index + 1], a, b, c)
            a, b = update["a"], update["b"]
            outputs.append(output)
        return torch.cat(outputs), {"a": a, "b": b}


def _binding(workload: pllm.Workload) -> TensorDeclaration:
    binding = TensorDeclaration("generic", Dimensions(3, 16, layer_count=10))
    lower_workload(read_workload(workload), binding)
    return binding


def _memory(workload: pllm.Workload) -> tuple[ResidualRewrite, StepMemory]:
    (rewrite,) = _binding(workload).sites.rewrites
    assert isinstance(rewrite.memory, StepMemory)
    return rewrite, rewrite.memory


def _samples() -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(31)
    return (
        torch.randn(10, 3, generator=generator),
        torch.randn(10, 3, generator=generator),
        {"a": torch.zeros(3), "b": torch.zeros(3, dtype=torch.bfloat16), "c": torch.ones(3)},
    )


def test_multifield_partial_dictionary_and_sequential_prefill() -> None:
    rewrite, memory = _memory(CoupledState())
    assert memory.written_fields == {"a": OVERWRITE, "b": OVERWRITE}
    x, y, state = _samples()
    untouched = state["c"]
    actual, final = memory.run(rewrite, rewrite.places[0], state, x, y)
    expected: list[torch.Tensor] = []
    owner = CoupledState()
    for index in range(len(x)):
        output, updates = owner.step(x[index : index + 1], y[index : index + 1], **state)
        state = {**state, **updates}
        expected.append(output)
    torch.testing.assert_close(actual, torch.cat(expected))
    assert final["c"] is untouched and final["c"].data_ptr() == untouched.data_ptr()
    assert final["a"].dtype == torch.float32 and final["b"].dtype == torch.bfloat16


def _record_chunks(rewrite, memory):
    lengths = []

    def record(name, rule):
        def measured(x, *args, **kwargs):
            lengths.append((name, len(x)))
            return rule(x, *args, **kwargs)

        return measured

    assert memory.rule is not None
    return (
        replace(rewrite, write=record("step", rewrite.write)),
        replace(memory, rule=record("chunk", memory.rule)),
        lengths,
    )


def test_chunk_dispatch_tail_decode_and_equivalence() -> None:
    rewrite, memory = _memory(QuadraticCarry())
    rewrite, memory, calls = _record_chunks(rewrite, memory)
    x, y, state = _samples()
    actual, final = memory.run(rewrite, rewrite.places[0], state, x, y)
    assert calls == [("chunk", 4), ("chunk", 4), ("step", 1), ("step", 1)]
    calls.clear()
    memory.run(rewrite, rewrite.places[0], state, x[:1], y[:1])
    assert calls == [("step", 1)]
    sequential, terminal = memory.run(rewrite, rewrite.places[0], state, x, y, use_chunks=False)
    torch.testing.assert_close(actual, sequential)
    torch.testing.assert_close(final, terminal)
    owner = QuadraticCarry()
    testing.check_chunk_rule_equivalence(owner.step, owner.step_chunk, x[:4], y[:4], state=state)

    def buggy(x: torch.Tensor, y: torch.Tensor, **kwargs: Any) -> Any:
        output, updated = owner.step_chunk(x, y, **kwargs)
        return output, {**updated, "a": updated["a"] + 0.25}

    with pytest.raises(AssertionError, match="chunk_rule equivalence failed"):
        testing.check_chunk_rule_equivalence(owner.step, buggy, x[:4], y[:4], state=state)


def test_chunk_equivalence_owns_cross_field_replacements() -> None:
    def token(x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
        b.add_(1)
        return x + a, {"a": b}

    def chunk(x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
        return x + torch.stack((a, b + 1)), {"a": b + 2, "b": b + 2}

    def bad_chunk(x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
        return x + torch.stack((a, b + 2)), {"a": b + 2, "b": b + 2}

    x = torch.zeros(2, 1)
    state = {"a": torch.zeros(1), "b": torch.zeros(1)}
    testing.check_chunk_rule_equivalence(token, chunk, x, x, state=state)
    with pytest.raises(AssertionError, match="chunk_rule equivalence failed"):
        testing.check_chunk_rule_equivalence(token, bad_chunk, x, x, state=state)


class EarlyRouter(CoupledFields):
    memory_late = pllm.RequestState({"a": lambda d: (d.hidden_size,)})

    @pllm.on_layer(layers=(4, 8), offset=-2)
    def route(self, x: torch.Tensor = pllm.residual()) -> torch.Tensor:
        return x.sigmoid()

    @pllm.custom_residual(site="mlp", layers=(4,), state="memory")
    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor = pllm.parameter("memory", "a"),
        route: torch.Tensor = pllm.result("route"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        updated = a + route.squeeze(0)
        return x + y + updated, {"a": updated}

    @pllm.custom_residual(site="mlp", layers=(8,), state="memory_late")
    def step_late(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor = pllm.parameter("memory_late", "a"),
        route: torch.Tensor = pllm.result("route"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        updated = a + route.squeeze(0)
        return x + y + updated, {"a": updated}


def test_multi_layer_shared_step_memory_is_rejected() -> None:
    class SharedAcrossLayers(CoupledFields):
        @pllm.custom_residual(site="mlp", layers=(4, 8), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return x + y + a, {"a": a + 1}

    with pytest.raises(ValueError, match="one attention or MLP site of one layer"):
        _binding(SharedAcrossLayers())


@pytest.mark.parametrize("offset,layers", [(0, (4,)), (1, (4,)), (-5, (4,)), (-1, (0,))])
def test_invalid_lookahead(offset: int, layers: tuple[int, ...]) -> None:
    class Invalid(EarlyRouter):
        @pllm.on_layer(layers=layers, offset=offset)
        def route(self, x: torch.Tensor = pllm.residual()) -> torch.Tensor:
            return x

    with pytest.raises(ValueError, match="offset"):
        _binding(Invalid())


def test_omitted_in_place_field_is_written() -> None:
    class Mutating(CoupledFields):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x: torch.Tensor, y: torch.Tensor, c: torch.Tensor = pllm.parameter("memory", "c")) -> Any:
            c.add_(1)
            return x + y, {}

    _, memory = _memory(Mutating())
    assert memory.written_fields == dict.fromkeys(("a", "b", "c"), IN_PLACE)


def test_ptts_omitted_field_keeps_slot_and_runtime_dispatch() -> None:
    workload = QuadraticCarry()
    facts = backend_facts(3, layer_count=1, max_rows=16, pages=16, memory_bytes=1 << 20)
    with compile_execution(workload, facts) as execution:
        identity = RequestIdentity("request", 0, 0)
        execution.admit((identity,))
        (rewrite,) = execution.math.model_sites
        assert isinstance(rewrite.memory, StepMemory)
        schedule = StepMemorySchedule(rewrite, execution.arena, 2, 16)
        schedule.rewrite, schedule.memory, calls = _record_chunks(rewrite, rewrite.memory)
        x, y, state = _samples()
        state["c"].zero_()  # Declared initialization.
        for step_id, count in enumerate((10, 1, 3)):
            rows = label_rows((identity,), [count], [10], [0 if step_id == 0 else 9 + step_id], step_id)
            context = execution.start_step(StepInput(rows.row_batch, rows))
            execution.advance_to(context, "model.execute")
            write = context.pending_write(rewrite.memory.carry.resource)
            assert write is not None
            _, before = execution.arena.slot_matrix(context.pin, write.before_refs)
            _, after = execution.arena.slot_matrix(write, write.after_refs)
            assert before[0, 2] == after[0, 2]
            assert before[0, 0] != after[0, 0] and before[0, 1] != after[0, 1]
            schedule.prepare(rows.row_batch, context)
            calls.clear()
            actual = schedule(x[:count], y[:count], ())
            assert calls == [("chunk", 4)] * (count // 4) + [("step", 1)] * (count % 4)
            expected, state = rewrite.memory.run(rewrite, rewrite.places[0], state, x[:count], y[:count])
            torch.testing.assert_close(actual, expected)
            execution.advance_to(context, "next.prepare")
            execution.finish_step(context)
            (ref,) = execution.latest((identity,))
            snapshot = execution.snapshot(ref)
            for index, key in enumerate(("a", "b", "c")):
                torch.testing.assert_close(snapshot[index], state[key])


def _configured_size(owner: Any) -> int:
    return owner.size


@pytest.mark.parametrize("setting", [4, pllm.cfg("size"), _configured_size, 0, -1, True])
def test_chunk_setting_conventions(setting: Any) -> None:
    class Configured(CoupledFields):
        size = 4

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x: torch.Tensor, y: torch.Tensor, a: torch.Tensor = pllm.parameter("memory", "a")) -> Any:
            return x + y, {"a": a + y.sum(0)}

        @step.chunk_rule(chunk=setting)
        def block(self, x: torch.Tensor, y: torch.Tensor, a: torch.Tensor = pllm.parameter("memory", "a")) -> Any:
            return self.step(x, y, a)

    if isinstance(setting, int) and (setting < 1 or isinstance(setting, bool)):
        with pytest.raises((ValueError, TypeError), match="positive|int"):
            _binding(Configured())
    else:
        assert _memory(Configured())[1].chunk == 4


def test_layer_hooks_compute_and_consume_auxiliary_results() -> None:
    from typing import cast

    from pllm.backends.vllm.architecture import CausalLM, Decoder, sublayer_norms
    from pllm.backends.vllm.model_sites import ModelSites

    class Norm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> Any:
            return x if residual is None else (x + residual, x + residual)

    layers = torch.nn.ModuleList()
    for _ in range(10):
        layer = torch.nn.Module()
        layer.input_layernorm, layer.post_attention_layernorm = Norm(), Norm()
        layers.append(layer)
    body = SimpleNamespace(layers=layers, norm=Norm())
    model = SimpleNamespace(model=body)
    decoder = cast(
        Decoder,
        SimpleNamespace(model=model, norms=tuple(norm.forward for norm in sublayer_norms(cast(CausalLM, model)))),
    )
    facts = backend_facts(3, layer_count=10, max_rows=8, pages=16, memory_bytes=1 << 20)
    with compile_execution(EarlyRouter(), facts) as execution:
        identity = RequestIdentity("request", 0, 0)
        execution.admit((identity,))
        sites = ModelSites(decoder, execution.math.model_sites, None, None, 8, 2, execution.arena)
        rows = label_rows((identity,), [3], [3], [0], 0)
        context = execution.start_step(StepInput(rows.row_batch, rows))
        execution.advance_to(context, "model.execute")
        sites.prepare(rows.row_batch, context, execution.directory)
        for source, target in ((2, 4), (6, 8)):
            carry = torch.zeros(3)
            stream = torch.full((3, 3), source / 10)
            branch = torch.full((3, 3), 0.2)
            sites._ends[source](branch.clone(), stream.clone())
            expected_route = (stream + branch).sigmoid()
            result_source = next(
                s for s in sites.result_values if s.producer is not None and s.producer.target_layer == target
            )
            torch.testing.assert_close(sites.result_values[result_source][:3], expected_route)
            expected: list[torch.Tensor] = []
            for row in expected_route:
                carry = carry + row
                expected.append(stream[0] + branch[0] + carry)
            _, actual = sites._ends[target](branch.clone(), stream.clone())
            torch.testing.assert_close(actual, torch.stack(expected))
        execution.advance_to(context, "next.prepare")
        execution.finish_step(context)
        sites.close()


@pytest.mark.parametrize("error", ["unknown", "dtype", "shape"])
def test_bad_state_dictionary_is_rejected(error: str) -> None:
    class Invalid(CoupledFields):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x: torch.Tensor, y: torch.Tensor, a: torch.Tensor = pllm.parameter("memory", "a")) -> Any:
            if error == "unknown":
                return x + y, {"misspelled": a}
            return x + y, {"a": a.double() if error == "dtype" else a[:2]}

    with pytest.raises(ValueError, match="declared fields|shape and dtype"):
        _binding(Invalid())


def test_single_field_tensor_return_without_chunk() -> None:
    class ScalarCarry(pllm.Workload):
        memory = pllm.RequestState({"value": (3,)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, value: torch.Tensor = pllm.parameter("memory", "value")
        ) -> Any:
            return x + y + value, value + y.squeeze(0)

    rewrite, memory = _memory(ScalarCarry())
    x, y, _ = _samples()
    result, final = memory.run(rewrite, rewrite.places[0], {"value": torch.zeros(3)}, x, y)
    torch.testing.assert_close(final["value"], y.sum(0))
    torch.testing.assert_close(result, x + y + y.cumsum(0) - y)


def test_multifield_legacy_chunk_preserves_pending_rows() -> None:
    class BufferedCarry(CoupledFields):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory", chunk=4)
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
        ) -> Any:
            return x + y + a + b.float(), {"a": a + y.sum(0), "b": (b.float() + x.sum(0)).to(b.dtype)}

    rewrite, memory = _memory(BufferedCarry())
    x, y, state = _samples()
    state.update(_pending_rows_x=torch.zeros(3, 3), _pending_rows_y=torch.zeros(3, 3), _pending_length=torch.tensor(0))
    whole, terminal = memory.run(rewrite, rewrite.places[0], state, x, y)
    outputs: list[torch.Tensor] = []
    current = state
    for start, stop in ((0, 3), (3, 5), (5, 6), (6, 10)):
        output, current = memory.run(rewrite, rewrite.places[0], current, x[start:stop], y[start:stop])
        outputs.append(output)
    torch.testing.assert_close(torch.cat(outputs), whole)
    torch.testing.assert_close(current, terminal)
    assert current["c"] is state["c"]
    assert int(current["_pending_length"]) == 2


def test_mapped_counted_schedule_mixed_lengths() -> None:
    rewrite, memory = _memory(QuadraticCarry())
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    x, y, state = _samples()
    counts = torch.tensor([0, 1, 3, 4, 7, 10])
    batch = {name: value.repeat(len(counts), 1) for name, value in state.items()}
    terminal, actual = schedule.counted(
        batch,
        x.repeat(len(counts), 1, 1),
        y.repeat(len(counts), 1, 1),
        counts,
        {},
    )
    for lane, count in enumerate((0, 1, 3, 4, 7, 10)):
        expected, final = memory.run(rewrite, rewrite.places[0], state, x[:count], y[:count])
        torch.testing.assert_close(actual[lane, :count], expected)
        for name in state:
            torch.testing.assert_close(terminal[name][lane], final[name])


@pytest.mark.parametrize("kind", ["mutation", "future", "undeclared"])
def test_invalid_layer_auxiliary(kind: str) -> None:
    class InvalidRouter(EarlyRouter):
        @pllm.on_layer(layers=(5, 8) if kind == "undeclared" else (4, 8), offset=-2)
        def route(self, x: torch.Tensor = pllm.residual(3) if kind == "future" else pllm.residual()) -> torch.Tensor:
            return x.add_(1) if kind == "mutation" else x

    with pytest.raises(ValueError, match="pure|available|not declared"):
        _binding(InvalidRouter())


def test_legacy_single_field_dictionary_omission_is_read_only() -> None:
    from pllm.contracts.semantic_graph import TaskSymbol
    from pllm.execution.model_sites import SiteMemory

    class ReadOnlyCarry(pllm.Workload):
        memory = pllm.RequestState({"a": (3,)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory", chunk=4)
        def step(self, x: torch.Tensor, y: torch.Tensor, a: torch.Tensor = pllm.parameter("memory", "a")) -> Any:
            return x + y + a, {}

    binding = _binding(ReadOnlyCarry())
    (rewrite,) = binding.sites.rewrites
    memory = rewrite.memory
    assert isinstance(memory, SiteMemory) and not memory.carry_written
    contract = binding.operations[TaskSymbol("step.memory")].write_contract
    assert contract is not None and memory.carry.view.field not in dict(contract.fields)
    carry = torch.ones(3)
    values = {
        "carry": carry,
        "_pending_rows_x": torch.zeros(3, 3),
        "_pending_rows_y": torch.zeros(3, 3),
        "_pending_length": torch.tensor(0),
    }
    x, y, _ = _samples()
    output = memory.update(rewrite, rewrite.places[0])(**values, x=x[:5], y=y[:5])
    torch.testing.assert_close(output.output, x[:5] + y[:5] + carry)
    torch.testing.assert_close(carry, torch.ones(3))


def test_on_layer_rejects_value_input_and_skipped_custom_forward_segments() -> None:
    class ValueLookahead(pllm.Workload):
        @pllm.on_layer(layers=(4,), offset=-2)
        def route(self, v: torch.Tensor = pllm.value(2)) -> torch.Tensor:
            return v

        @pllm.custom_residual(site="mlp", layers=(4,))
        def use(self, x: torch.Tensor, y: torch.Tensor, route: torch.Tensor = pllm.result("route")) -> torch.Tensor:
            return x + y + route.mean()

    with pytest.raises(ValueError, match="residual streams only"):
        _binding(ValueLookahead())

    class AdaptiveSkipLookahead(pllm.Workload):
        @pllm.on_layer(layers=(4,), offset=-2)
        def route(self, x: torch.Tensor = pllm.residual()) -> torch.Tensor:
            return x.sigmoid()

        @pllm.custom_residual(site="mlp", layers=(4,))
        def use(self, x: torch.Tensor, y: torch.Tensor, route: torch.Tensor = pllm.result("route")) -> torch.Tensor:
            return x + y + 0.01 * route

        @pllm.custom_forward(tokens="decode")
        def skip(self, layers: pllm.model.Layers) -> torch.Tensor:
            hidden = layers(stop=2)[1]
            active = hidden[:, :1] > 0
            return layers(start=2, hidden=hidden, active=active)[-1]

    config = pllm.ModelConfig("Qwen/Qwen2.5-0.5B-Instruct", max_num_seqs=2)
    with pytest.raises(ValueError, match="layers tokens skip"):
        pllm.explain(AdaptiveSkipLookahead(), config)


def test_explain_handles_gated_residual_and_auxiliary_module() -> None:
    from pllm.backends.vllm.model_shape import ModelShape
    from pllm.explanation import explain_facts

    class GatedModuleRouter(EarlyRouter):
        projection = pllm.InstanceState(init=pllm.FromModule(lambda d: torch.nn.Linear(d.hidden_size, d.hidden_size)))
        memory = pllm.RequestState({"carry": (3,)})

        @pllm.on_layer(layers=(4, 8), offset=-2)
        def route(self, x: torch.Tensor = pllm.residual(), projection: Any = pllm.module("projection")) -> torch.Tensor:
            return projection(x).sigmoid()

        @pllm.custom_residual(site="mlp", layers=(4,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            carry: torch.Tensor = pllm.parameter("memory", "carry"),
            route: torch.Tensor = pllm.result("route"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            gate = x.sum() > 0
            return x + y + carry + 0.01 * route, {"carry": torch.where(gate, carry + y.squeeze(0), carry)}

    binding = _binding(GatedModuleRouter())
    assert "projection" in binding.graph.model_reads
    for rewrite in binding.sites.rewrites:
        (result,) = rewrite.results
        assert result.shape == (3,) and result.producer is not None
        assert result.producer.source_layer == rewrite.places[0][1] - 2
    facts = backend_facts(3, layer_count=10, vocab_size=16, max_rows=8, pages=16, memory_bytes=1 << 20)
    report = explain_facts(
        GatedModuleRouter(),
        pllm.ModelConfig("generic", dtype="float32", max_num_seqs=2),
        ModelShape("GenericDecoder", 3, 10, 16, 16, ()),
        facts,
        (),
    )
    assert report.peak_memory_bytes > 0
    for start, end in ((2, 4), (6, 8)):
        assert f"route: computed after layer {start}, consumed at layer {end}; 2 layers of scheduling slack" in str(
            report
        )


def test_step_memory_cuda_dispatch_path_accepts_structured_on_layer_results() -> None:
    owner = StructuredMemory(structured=True)
    rewrite, memory = _memory(owner)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    schedule.views = tuple(source.view for source in memory.carries)
    schedule.storage = None
    schedule.pools = (torch.zeros(2, 3),)
    schedule.table = torch.tensor([[0], [2], [0], [1]], dtype=torch.long)
    schedule.rows = torch.tensor([0, 1], dtype=torch.long)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y = torch.ones_like(x)
    aux = owner.route(x)
    schedule._counts = None  # Use the bucket dispatch selected during capture.
    actual = schedule(x, y, (aux,))
    expected_bank = (0.5 * x + x[:, :1]).cumsum(0)
    torch.testing.assert_close(actual, x + y + expected_bank)
    torch.testing.assert_close(schedule.pools[0][1], expected_bank[-1])


def test_mutating_carry_readouts_are_token_snapshots() -> None:
    class Readout(pllm.Workload):
        memory = pllm.RequestState({"carry": (3,)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, carry: torch.Tensor = pllm.parameter("memory", "carry")
        ) -> Any:
            carry.add_(1)
            return carry.unsqueeze(0), {}

    rewrite, memory = _memory(Readout())
    x = torch.zeros(3, 3)
    expected = torch.arange(1, 4, dtype=x.dtype)[:, None].expand_as(x)
    actual, _ = memory.run(rewrite, rewrite.places[0], {"carry": torch.zeros(3)}, x, x)
    torch.testing.assert_close(actual, expected)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    schedule.storage = None
    schedule.views = tuple(source.view for source in memory.carries)
    schedule.pools = (torch.zeros(2, 3),)
    schedule.table = torch.tensor([[0], [3], [0], [1]])
    schedule.rows = torch.arange(3)
    schedule._counts = (3,)
    torch.testing.assert_close(schedule(x, x, ()), expected)
    _, padded = schedule.counted({"carry": torch.zeros(1, 3)}, x[None], x[None], torch.tensor([3]), {})
    torch.testing.assert_close(padded[0], expected)


def test_padded_counted_skips_invalid_cursor_and_incomplete_chunk() -> None:
    class Cursor(pllm.Workload):
        memory = pllm.RequestState({"cursor": pllm.Field((), torch.int64)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, cursor: torch.Tensor = pllm.parameter("memory", "cursor")
        ) -> Any:
            return x.index_select(1, cursor.reshape(1)).expand_as(x), {"cursor": cursor + 1}

        @step.chunk_rule(chunk=4)
        def block(
            self, x: torch.Tensor, y: torch.Tensor, cursor: torch.Tensor = pllm.parameter("memory", "cursor")
        ) -> Any:
            return x + y, {"cursor": cursor + 4}

    rewrite, memory = _memory(Cursor())

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("incomplete chunk invoked")

    schedule = object.__new__(StepMemorySchedule)
    schedule.rewrite = rewrite
    x = torch.arange(24.0).reshape(2, 4, 3)
    for rule in (None, forbidden):
        schedule.memory = replace(memory, rule=rule)
        state, rows = schedule.counted({"cursor": torch.tensor([0, 99])}, x, x, torch.tensor([3, 0]), {})
        torch.testing.assert_close(rows[0, :3], torch.tensor([[0.0, 4.0, 8.0]]).T.expand(3, 3))
        assert state["cursor"].tolist() == [3, 99]


def test_sparse_schedule_replacement_cannot_mutate_omitted_dense_page() -> None:
    class Alias(pllm.Workload):
        memory = pllm.RequestState({"a": (3,), "b": (3,), "c": pllm.Field((3,), sparse_dim=0)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
        ) -> Any:
            a.add_(1)
            return x + y, {"a": b}

    binding = _binding(Alias())
    layout = binding.layouts.layouts[0].layout
    pools = SlotPools(layout, (2, 2, 2), torch.device("cpu"))
    old_b = pools.sparse_view(1, 0)
    arena: Any = SimpleNamespace(pools={"memory": pools})
    schedule = StepMemorySchedule(binding.sites.rewrites[0], arena, 1, 2)
    schedule._counts = (2,)
    schedule.table[:, 0] = torch.tensor([0, 2, 0, 0, 0, 1, -1, -1])
    schedule.rows.copy_(torch.arange(2))
    x = torch.zeros(2, 3)
    schedule(x, x, ())
    torch.testing.assert_close(old_b, torch.zeros(3))
    torch.testing.assert_close(pools.sparse_view(0, 0), torch.zeros(3))


def test_inference_mode_on_layer_and_legacy_lowering() -> None:
    from test.workloads.test_model_sites import FastWeightMemory

    with torch.inference_mode():
        assert _binding(EarlyRouter()).sites.rewrites
        assert _binding(FastWeightMemory()).sites.rewrites


class RoutedRows(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor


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
        ids, weights = route["rows"][0] if self.structured else route
        updates = (weights + ids).cumsum(0) + bank
        return x + y + updates, {"bank": updates[-1]}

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

    rewrite, memory = _memory(StructuredMemory(structured))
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
    ids, weights = result["rows"][0] if structured else result
    torch.testing.assert_close(ids, x[:, :1].long())
    torch.testing.assert_close(weights, 0.5 * x)
    output, terminal = memory.run(rewrite, rewrite.places[0], {"bank": torch.zeros(3)}, x, x, {source: result})
    expected_bank = (0.5 * x + x[:, :1]).cumsum(0)
    torch.testing.assert_close(output, 2 * x + expected_bank)
    torch.testing.assert_close(terminal["bank"], expected_bank[-1])
    if structured:
        assert isinstance(result["rows"][0], RoutedRows)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    from torch.utils._pytree import tree_map

    state, padded = schedule.counted(
        {"bank": torch.zeros(1, 3)},
        x[None],
        x[None],
        torch.tensor([7]),
        {source: tree_map(lambda t: t.unsqueeze(0), result)},
    )
    torch.testing.assert_close(padded[0, :7], 2 * x[:7] + expected_bank[:7])
    torch.testing.assert_close(state["bank"][0], expected_bank[6])


def test_step_memory_swaps_aliased_fields_simultaneously() -> None:
    class SwapMemory(pllm.Workload):
        memory = pllm.RequestState({"a": (4, 3), "b": (4, 3)}, dtype=torch.float32)

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return x + y, {"a": b, "b": a}

    with compile_execution(SwapMemory(), backend_facts(3, layer_count=1)) as execution:
        (rewrite,) = execution.math.model_sites
        schedule = StepMemorySchedule(rewrite, execution.arena, requests=1, rows=1)
        a, b = (pool[0] for pool in schedule.pools)
        a.fill_(1)
        b.fill_(2)
        schedule.table = torch.tensor([[0], [1], [0], [0], [0], [0]])
        schedule.rows = torch.tensor([0])
        schedule._counts = (1,)
        x = torch.zeros(1, 3)
        schedule(x, x, ())
        torch.testing.assert_close(a, torch.full_like(a, 2))
        torch.testing.assert_close(b, torch.ones_like(b))


class DenseCarry(pllm.Workload):
    memory = pllm.RequestState(fields={"value": (3,)})

    @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
    def step(
        self, x: torch.Tensor, y: torch.Tensor, value: torch.Tensor = pllm.parameter("memory", "value")
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return x + value, {"value": value + y.sum(0)}


@pytest.mark.parametrize("mode", [OVERWRITE, PREFIX_APPEND(0, 3)])
def test_step_memory_reads_source_and_writes_destination_without_precopy(mode: FieldWriteMode) -> None:
    identity = testing.RequestIdentity("write", 0, 0)
    facts = testing.backend_facts(3, layer_count=1, max_rows=8, pages=6, memory_bytes=1 << 20)
    with testing.compile_execution(DenseCarry(), facts) as execution:
        execution.admit((identity,))
        (rewrite,) = execution.math.model_sites
        memory = rewrite.memory
        assert isinstance(memory, StepMemory) and memory.write_contract is not None
        # Both modes use the same full-result schedule; test its split-slot transport independently.
        contract = replace(memory.write_contract, fields=(("value", mode),))
        rewrite = replace(rewrite, memory=replace(memory, write_contract=contract))
        schedule = StepMemorySchedule(rewrite, execution.arena, 1, 8)
        rows = label_rows((identity,), [1], [1], [0], 0)
        pool = execution.arena.pools[memory.carry.resource]
        with patch.object(pool, "copy_from", wraps=pool.copy_from) as copy:
            context = execution.start_step(StepInput(rows.row_batch, rows))
            execution.advance_to(context, "model.execute")
            assert copy.call_count == 0
            write = context.pending_write(memory.carry.resource)
            assert write is not None and write.deferred is not None
            schedule.prepare(rows.row_batch, context)
            src, dst = int(schedule.table[2, 0]), int(schedule.table[3, 0])
            assert src != dst
            pool.tensors[0][dst].fill_(123)
            output = schedule(torch.ones(1, 3), torch.ones(1, 3), ())
            torch.testing.assert_close(output, torch.ones(1, 3))
            torch.testing.assert_close(pool.tensors[0][src], torch.zeros(3))
            torch.testing.assert_close(pool.tensors[0][dst], torch.ones(3))
            execution.advance_to(context, "next.prepare")
            execution.finish_step(context)
            assert copy.call_count == 0


@pytest.mark.gpu
def test_step_memory_dense_bucket_cuda_graph_capture() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")

    class UngatedStepMemory(pllm.Workload):
        memory = pllm.RequestState({"carry": (3,)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, carry: torch.Tensor = pllm.parameter("memory", "carry")
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            next_carry = 0.5 * carry + y.squeeze(0)
            return x + y + next_carry, {"carry": next_carry}

    binding = TensorDeclaration("generic", Dimensions(3, 16, layer_count=1))
    lower_workload(read_workload(UngatedStepMemory()), binding)
    (rewrite,) = binding.sites.rewrites
    assert isinstance(rewrite.memory, StepMemory)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = rewrite.memory, rewrite
    schedule.views = tuple(source.view for source in rewrite.memory.carries)
    layout = TensorLayoutSpec("test", (TensorFieldSpec(LayoutFieldId(0), (3,), TensorDType.FLOAT32, 16),))
    schedule.storage = SlotPools(layout, (4,), device)
    schedule.pools = (schedule.storage.dense_pool(0),)
    schedule.pools[0][:2].zero_()
    schedule.table = torch.tensor([[0, 1], [1, 1], [0, 1], [2, 3]], device=device)
    schedule.rows = torch.tensor([0, 1], device=device)
    schedule._counts = (1, 1)
    x = torch.ones((2, 3), device=device)
    y = torch.full((2, 3), 2.0, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        schedule(x, y, ())
        schedule._counts = (2,)
        schedule.table[1].copy_(torch.tensor([2, 0], device=device))
        schedule(x, y, ())
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    graph_pool = torch.cuda.graph_pool_handle()
    with conditional_graph_pool(graph_pool), torch.cuda.graph(graph, stream=stream, pool=graph_pool):
        captured = schedule(x, y, ())

    for step, counts in enumerate(((0, 1), (1, 1), (1, 0)), start=1):
        schedule.table[1].copy_(torch.tensor(counts, device=device))
        schedule.pools[0][:2].fill_(2 * step)
        schedule.pools[0][2:].fill_(-99)
        captured.fill_(-88)
        x.fill_(step)
        y.fill_(step + 1)
        graph.replay()
        for lane, active in enumerate(counts):
            carry = 2 * step + 1
            torch.testing.assert_close(schedule.pools[0][2 + lane], torch.full_like(y[lane], carry if active else -99))
            torch.testing.assert_close(captured[lane], torch.full_like(x[lane], 4 * step + 2 if active else -88))
