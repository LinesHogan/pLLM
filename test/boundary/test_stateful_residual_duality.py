"""Multi-field residuals, causal chunk duality and prograde auxiliary results on CPU."""

from __future__ import annotations

# Boundary tests inspect internal binding and runtime ownership.
# pyright: reportPrivateUsage=false
import inspect
from dataclasses import replace
from typing import Any, assert_type

import pytest
import torch

import pllm
from pllm import testing
from pllm.contracts.write_contract import IN_PLACE, OVERWRITE
from pllm.execution.declaration import Dimensions
from pllm.execution.model_sites import ResidualRewrite
from pllm.execution.residual_state import StepMemory
from pllm.execution.residual_state_schedule import StepMemorySchedule
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.workload_lowering import lower_workload
from pllm.explain_advice import lookahead as _lookahead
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
    assert memory.recurrence is not None
    assert dict(memory.recurrence.write_contract.fields) == {"a": OVERWRITE, "b": OVERWRITE}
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


def test_chunk_dispatch_tail_decode_and_equivalence() -> None:
    rewrite, memory = _memory(QuadraticCarry())
    calls: list[tuple[str, int]] = []
    step, rule = rewrite.write, memory.rule
    assert rule is not None

    def token(*args: Any, **kwargs: Any) -> Any:
        calls.append(("step", len(args[0])))
        return step(*args, **kwargs)

    def chunk(*args: Any, **kwargs: Any) -> Any:
        calls.append(("chunk", len(args[0])))
        return rule(*args, **kwargs)

    rewrite = replace(rewrite, write=token)
    memory = replace(memory, rule=chunk)
    x, y, state = _samples()
    actual, final = memory.run(rewrite, rewrite.places[0], state, x, y)
    assert calls == [("chunk", 4), ("chunk", 4), ("step", 1), ("step", 1)]
    calls.clear()
    memory.run(rewrite, rewrite.places[0], state, x[:1], y[:1])
    assert calls == [("step", 1)]
    sequential, terminal = memory.run(rewrite, rewrite.places[0], state, x, y, use_chunks=False)
    torch.testing.assert_close(actual, sequential)
    for name in state:
        torch.testing.assert_close(final[name], terminal[name])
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


def test_prograde_edges_and_explanation() -> None:
    binding = _binding(EarlyRouter())
    edges = [
        edge
        for rewrite in binding.sites.rewrites
        if isinstance(rewrite.memory, StepMemory) and rewrite.memory.recurrence is not None
        for edge in rewrite.memory.recurrence.edges
        if edge.delta_step == 0
    ]
    assert [(edge.field, edge.source_layer, edge.target_layer, edge.delta_layer) for edge in edges] == [
        ("route", 2, 4, 2),
        ("route", 6, 8, 2),
    ]
    assert all(
        rewrite.memory.recurrence.lookahead_slacks == (2,)
        for rewrite in binding.sites.rewrites
        if isinstance(rewrite.memory, StepMemory) and rewrite.memory.recurrence is not None
    )
    assert all("2 layers of scheduling slack" in line for line in _lookahead(binding))
    assert all("route" in line for line in _lookahead(binding))
    assert len(binding.graph.tasks) == 4  # Two independent carried states; no pre-forward route task.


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
    assert memory.recurrence is not None
    assert dict(memory.recurrence.write_contract.fields) == dict.fromkeys(("a", "b", "c"), IN_PLACE)


def test_counted_schedule_matches_unpadded_recurrence() -> None:
    rewrite, memory = _memory(QuadraticCarry())
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    x, y, state = _samples()
    for count in (0, 1, 3, 4, 7, 10):
        terminal, actual = schedule.counted(
            {k: v.clone()[None] for k, v in state.items()}, x[None], y[None], torch.tensor([count]), {}
        )
        expected, final = memory.run(rewrite, rewrite.places[0], state, x[:count], y[:count])
        torch.testing.assert_close(actual[0, :count], expected)
        for name in state:
            torch.testing.assert_close(terminal[name][0], final[name])


def test_ptts_omitted_field_keeps_slot_and_runtime_dispatch() -> None:
    from pllm.contracts.packed_rows import label_rows
    from pllm.contracts.request_identity import RequestIdentity
    from pllm.execution.step_input import StepInput
    from pllm.testing import backend_facts, compile_execution

    workload = QuadraticCarry()
    facts = backend_facts(3, layer_count=1, max_rows=16, pages=16, memory_bytes=1 << 20)
    with compile_execution(workload, facts) as execution:
        identity = RequestIdentity("request", 0, 0)
        execution.admit((identity,))
        (rewrite,) = execution.math.model_sites
        assert isinstance(rewrite.memory, StepMemory)
        schedule = StepMemorySchedule(rewrite, execution.arena, 2, 16)
        calls: list[str] = []
        token, block = rewrite.write, rewrite.memory.rule
        assert block is not None

        def counted_token(*args: Any, **kwargs: Any) -> Any:
            calls.append("step")
            return token(*args, **kwargs)

        def counted_block(*args: Any, **kwargs: Any) -> Any:
            calls.append("chunk")
            return block(*args, **kwargs)

        schedule.rewrite = replace(rewrite, write=counted_token)
        schedule.memory = replace(rewrite.memory, rule=counted_block)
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
            assert calls == ["chunk"] * (count // 4) + ["step"] * (count % 4)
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


@pytest.mark.parametrize("setting", [4, pllm.cfg("size"), _configured_size])
def test_chunk_setting_conventions(setting: Any) -> None:
    class Configured(CoupledState):
        size = 4

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(
            self: CoupledState,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
            c: torch.Tensor = pllm.parameter("memory", "c"),
        ) -> Any:
            return CoupledState.step(self, x, y, a, b, c)

        @step.chunk_rule(chunk=setting)
        def block(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            a: torch.Tensor = pllm.parameter("memory", "a"),
            b: torch.Tensor = pllm.parameter("memory", "b"),
            c: torch.Tensor = pllm.parameter("memory", "c"),
        ) -> Any:
            return QuadraticCarry().step_chunk(x, y, a, b, c)

    _, memory = _memory(Configured())
    assert memory.chunk == 4


@pytest.mark.parametrize("setting", [0, -1, True])
def test_invalid_chunk_setting(setting: int) -> None:
    class Invalid(CoupledFields):
        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x: torch.Tensor, y: torch.Tensor, a: torch.Tensor = pllm.parameter("memory", "a")) -> Any:
            return x + y, {"a": a + y.sum(0)}

        @step.chunk_rule(chunk=setting)
        def block(self, x: torch.Tensor, y: torch.Tensor, a: torch.Tensor = pllm.parameter("memory", "a")) -> Any:
            return self.step(x, y, a)

    with pytest.raises((ValueError, TypeError), match="positive|int"):
        _binding(Invalid())


def test_layer_hooks_compute_and_consume_auxiliary_results() -> None:
    from types import SimpleNamespace
    from typing import cast

    from pllm.backends.vllm.architecture import CausalLM, Decoder, sublayer_norms
    from pllm.backends.vllm.model_sites import ModelSites
    from pllm.contracts.packed_rows import label_rows
    from pllm.contracts.request_identity import RequestIdentity
    from pllm.execution.step_input import StepInput
    from pllm.testing import backend_facts, compile_execution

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


def test_explain_renders_lookahead() -> None:
    from pllm.backends.vllm.model_shape import ModelShape
    from pllm.explanation import explain_facts
    from pllm.testing import backend_facts

    facts = backend_facts(3, layer_count=10, vocab_size=16, max_rows=8, pages=16, memory_bytes=1 << 20)
    report = explain_facts(
        EarlyRouter(),
        pllm.ModelConfig("generic", dtype="float32", max_num_seqs=2),
        ModelShape("GenericDecoder", 3, 10, 16, 16, ()),
        facts,
        (),
    )
    assert "route: computed after layer 2, consumed at layer 4; 2 layers of scheduling slack" in str(report)
    assert "route: computed after layer 6, consumed at layer 8; 2 layers of scheduling slack" in str(report)


def test_layer_auxiliary_reads_instance_module() -> None:
    class ModuleRouter(EarlyRouter):
        projection = pllm.InstanceState(init=pllm.FromModule(lambda d: torch.nn.Linear(d.hidden_size, d.hidden_size)))

        @pllm.on_layer(layers=(4, 8), offset=-2)
        def route(self, x: torch.Tensor = pllm.residual(), projection: Any = pllm.module("projection")) -> torch.Tensor:
            return projection(x).sigmoid()

    binding = _binding(ModuleRouter())
    assert "projection" in binding.graph.model_reads
    for rewrite in binding.sites.rewrites:
        (result,) = rewrite.results
        assert result.shape == (3,)
        assert result.producer is not None
        assert result.producer.source_layer == rewrite.places[0][1] - 2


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
    for name in terminal:
        torch.testing.assert_close(current[name], terminal[name])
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
    class MutatingRouter(EarlyRouter):
        @pllm.on_layer(layers=(4, 8), offset=-2)
        def route(self, x: torch.Tensor = pllm.residual()) -> torch.Tensor:
            return x.add_(1)

    class FutureRouter(EarlyRouter):
        @pllm.on_layer(layers=(4, 8), offset=-2)
        def route(self, x: torch.Tensor = pllm.residual(3)) -> torch.Tensor:
            return x

    class WrongTargetRouter(EarlyRouter):
        @pllm.on_layer(layers=(5, 8), offset=-2)
        def route(self, x: torch.Tensor = pllm.residual()) -> torch.Tensor:
            return x

    workload = {"mutation": MutatingRouter, "future": FutureRouter, "undeclared": WrongTargetRouter}[kind]()
    with pytest.raises(ValueError, match="pure|available|not declared"):
        _binding(workload)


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


def test_residual_decorator_preserves_method_signatures() -> None:
    class TypedResidual:
        @pllm.custom_residual(site="mlp")
        def stateless(self, x: torch.Tensor, y: torch.Tensor, *, scale: float = 1.0) -> torch.Tensor:
            return x + scale * y

        @pllm.custom_residual(site="mlp", state="memory")
        def step(
            self, x: torch.Tensor, y: torch.Tensor, *, scale: float = 1.0
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return x + scale * y, {"carry": x}

        @step.chunk_rule(chunk=2)
        def block(
            self, x: torch.Tensor, y: torch.Tensor, *, scale: float = 1.0
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return self.step(x, y, scale=scale)

    owner = TypedResidual()
    x = torch.ones(1, 3)
    assert_type(owner.stateless(x, x, scale=2.0), torch.Tensor)
    assert_type(owner.step(x, x, scale=2.0), tuple[torch.Tensor, dict[str, torch.Tensor]])
    assert_type(TypedResidual.step(owner, x, x), tuple[torch.Tensor, dict[str, torch.Tensor]])
    assert_type(owner.block(x, x), tuple[torch.Tensor, dict[str, torch.Tensor]])
    assert tuple(inspect.signature(owner.step).parameters) == ("x", "y", "scale")
    assert tuple(inspect.signature(TypedResidual.step).parameters) == ("self", "x", "y", "scale")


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
    from pllm.testing import backend_facts

    class GatedModuleRouter(pllm.Workload):
        projection = pllm.InstanceState(init=pllm.FromModule(lambda d: torch.nn.Linear(d.hidden_size, d.hidden_size)))
        memory = pllm.RequestState({"carry": (3,)})

        @pllm.on_layer(layers=(4,), offset=-2)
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

    facts = backend_facts(3, layer_count=6, vocab_size=16, max_rows=8, pages=16, memory_bytes=1 << 20)
    report = explain_facts(
        GatedModuleRouter(),
        pllm.ModelConfig("generic", dtype="float32", max_num_seqs=2),
        ModelShape("GenericDecoder", 3, 6, 16, 16, ()),
        facts,
        (),
    )
    assert report.peak_memory_bytes > 0
    assert "route: computed after layer 2, consumed at layer 4" in str(report)


def test_step_memory_cuda_dispatch_path_accepts_structured_on_layer_results() -> None:
    from pllm.execution.site_memory import SiteMemorySchedule

    class DictRouter(pllm.Workload):
        memory = pllm.RequestState({"carry": (3,)})

        @pllm.on_layer(layers=(2,), offset=-1)
        def route(self, x: torch.Tensor = pllm.residual()) -> dict[str, torch.Tensor]:
            return {"scale": x.sigmoid(), "bias": x * 0.1}

        @pllm.custom_residual(site="mlp", layers=(2,), state="memory")
        def step(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            carry: torch.Tensor = pllm.parameter("memory", "carry"),
            route: dict[str, torch.Tensor] = pllm.result("route"),
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            next_carry = carry + route["scale"].squeeze(0) + route["bias"].squeeze(0)
            return x + y + next_carry, {"carry": next_carry}

    binding = _binding(DictRouter())
    (rewrite,) = binding.sites.rewrites
    memory = rewrite.memory
    assert isinstance(memory, StepMemory)
    schedule = object.__new__(StepMemorySchedule)
    schedule.memory, schedule.rewrite = memory, rewrite
    schedule.views = tuple(source.view for source in memory.carries)
    schedule.storage = None
    schedule.pools = (torch.zeros(2, 3),)
    schedule.table = torch.tensor([[0], [2], [0], [1]], dtype=torch.long)
    schedule.rows = torch.tensor([0, 1], dtype=torch.long)
    schedule._counts = (2,)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y = torch.ones_like(x)
    aux = {"scale": x.sigmoid(), "bias": x * 0.1}
    # Invoke the shared SiteMemorySchedule.__call__ dispatch path used on CUDA.
    actual = SiteMemorySchedule.__call__(schedule, x, y, (aux,))
    expected, final = memory.run(rewrite, rewrite.places[0], {"carry": torch.zeros(3)}, x, y, {rewrite.results[0]: aux})
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(schedule.pools[0][1], final["carry"])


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
    from types import SimpleNamespace

    from pllm.execution.ptts.slot_pools import SlotPools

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
