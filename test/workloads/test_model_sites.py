"""Custom residual hooks on a small CPU decoder with vLLM's norm interface: a stateful memory sublayer against a
serial float64 oracle that walks each request token by token with the chunk rule."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import pllm
from pllm import testing
from pllm.backends.vllm.architecture import sublayer_norms
from pllm.backends.vllm.model_sites import ModelSites
from pllm.contracts.packed_rows import label_rows
from pllm.execution.step_input import StepInput
from pllm.execution.workload_lowering import reserve_resources

pytest.importorskip("vllm")
WIDTH, LAYERS = 8, 3


class Norm(nn.Module):
    """vLLM's norm interface: normalize, or add the sublayer output into the residual stream and return both."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.rand(WIDTH, dtype=torch.float64) + 0.5)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        stream = x if residual is None else x + residual
        normed = stream * torch.rsqrt(stream.square().mean(-1, keepdim=True) + 1e-6) * self.weight
        return normed if residual is None else (normed, stream)


class Layer(nn.Module):
    """A position-independent decoder layer calling its norms as every admitted vLLM family does."""

    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = Norm(), Norm()
        self.attention, self.mlp = nn.Linear(WIDTH, WIDTH).double(), nn.Linear(WIDTH, WIDTH).double()

    def forward(self, hidden: torch.Tensor, residual: torch.Tensor | None):
        if residual is None:
            residual, hidden = hidden, self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        hidden, residual = self.post_attention_layernorm(torch.tanh(self.attention(hidden)), residual)
        return torch.tanh(self.mlp(hidden)), residual


class Body(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers, self.norm = nn.ModuleList(Layer() for _ in range(LAYERS)), Norm()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = None
        for layer in self.layers:
            hidden, residual = layer(hidden, residual)
        return self.norm(hidden, residual)[0]


@dataclass(frozen=True)
class FastWeightMemory(pllm.Workload):
    """A fast-weight memory beside layer 1's MLP: rows read M k; M learns k -> y once a chunk completes."""

    chunk: int = 2
    lr: float = 0.3

    @property
    def memory(self) -> pllm.RequestState:
        return pllm.RequestState({"M": lambda m: (m.hidden_size, m.hidden_size)}, dtype=torch.float64)

    @pllm.custom_residual(site="mlp", layers=(1,), state="memory", chunk=lambda self: self.chunk)
    def remember(self, x, y, M=pllm.parameter("memory", "M")):
        k = torch.nn.functional.normalize(x, dim=-1)
        read = k @ M.T
        return x + y + 0.5 * read, M - self.lr / len(x) * (read - y).T @ k


class RetainedInputs(pllm.Workload):
    bias = pllm.RequestState({"b": (WIDTH,)}, dtype=torch.float32)
    scale = pllm.InstanceState({"s": ()}, dtype=torch.float64)

    @pllm.custom_residual(site="mlp", layers=(1, 2))
    def apply(self, x, y, earlier=pllm.residual(0), b=pllm.parameter("bias", "b"), s=pllm.parameter("scale", "s")):
        return x + y + earlier * s + b


@pytest.mark.parametrize("workload", [RetainedInputs(), FastWeightMemory()])
def test_planned_site_buffers_match_runtime_storage(workload) -> None:
    from pllm.backends.vllm.architecture import sublayer_norms
    from pllm.backends.vllm.model_sites import ModelSites

    requests, rows = 3, 11
    facts = testing.backend_facts(WIDTH, layer_count=LAYERS, dtype=torch.float64, max_lineages=requests, max_rows=rows)
    declaration = workload.build(facts)
    timeline = reserve_resources(declaration, facts, pllm.ExecutionOptions())
    execution = testing.compile_execution(workload, facts)
    model = SimpleNamespace(model=Body())
    decoder = SimpleNamespace(model=model, norms=tuple(norm.forward for norm in sublayer_norms(model)))
    sites = ModelSites(decoder, execution.math.model_sites, None, None, rows, requests, execution.arena)
    try:
        buffers = (sites._requests_of, sites.wave_inverse, *sites.state_values.values(), *sites.earlier_values.values())
        for schedule in sites._memories.values():
            buffers += (schedule.table, schedule.rows)
        resident = declaration.template_bytes + sum(value.nbytes for value in buffers)
        assert timeline.reserved_bytes == (resident,) * len(timeline.anchors)
    finally:
        sites.close()


def oracle(body: Body, workload: FastWeightMemory, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One request's outputs and final memory, token by token: a row reads the memory its chunk started with."""
    memory, start, pending, outputs = torch.zeros(WIDTH, WIDTH, dtype=torch.float64), None, [], []
    for token in tokens:
        start = memory if start is None else start
        hidden, residual = token[None], None
        for index, layer in enumerate(body.layers):
            if residual is None:
                residual, hidden = hidden, layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            hidden, residual = layer.post_attention_layernorm(torch.tanh(layer.attention(hidden)), residual)
            branch = torch.tanh(layer.mlp(hidden))
            if index == 1:
                key = torch.nn.functional.normalize(residual, dim=-1)
                residual, hidden = residual + branch + 0.5 * key @ start.T, torch.zeros_like(branch)
                pending.append((key[0], branch[0]))
            else:
                hidden = branch
        outputs.append(body.norm(hidden, residual)[0][0])
        if len(pending) == workload.chunk:
            keys, values = (torch.stack(column) for column in zip(*pending, strict=True))
            memory = start - workload.lr / workload.chunk * (keys @ start.T - values).T @ keys
            start, pending = None, []
    return torch.stack(outputs), memory


@pytest.mark.parametrize("chunk", (1, 2, 3))
def test_stateful_custom_residual_matches_serial_chunk_oracle(chunk: int) -> None:

    torch.manual_seed(0)
    body, workload = Body(), FastWeightMemory(chunk=chunk)
    model = SimpleNamespace(model=body)
    decoder = SimpleNamespace(model=model, norms=tuple(norm.forward for norm in sublayer_norms(model)))
    facts = testing.backend_facts(
        WIDTH,
        dtype=torch.float64,
        layer_count=LAYERS,
        memory_bytes=1 << 20,
    )
    execution = testing.compile_execution(workload, facts)
    (rewrite,) = execution.math.model_sites
    sites = ModelSites(decoder, (rewrite,), None, None, 16, 2, execution.arena)
    identities = (testing.RequestIdentity("a", 0, 0), testing.RequestIdentity("b", 1, 0))
    refs = execution.admit(identities)
    prompts = (torch.randn(5, WIDTH, dtype=torch.float64), torch.randn(3, WIDTH, dtype=torch.float64))
    decoded = torch.randn(4, 2, WIDTH, dtype=torch.float64)
    # Steps: the prompts split across two steps (chunked prefill), then four decode steps of one token each.
    steps = (
        ((0, 0, 3), (1, 0, 2)),
        ((0, 3, 5), (1, 2, 3)),
        *(((0, 5 + t, 6 + t), (1, 3 + t, 4 + t)) for t in range(4)),
    )
    outputs: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    for step_id, spans in enumerate(steps):
        inputs = [
            prompts[request][offset]
            if offset < len(prompts[request])
            else decoded[offset - len(prompts[request]), request]
            for request, begin, end in spans
            for offset in range(begin, end)
        ]
        sampler = label_rows(
            identities,
            [end - begin for _, begin, end in spans],
            [len(prompt) for prompt in prompts],
            [begin for _, begin, _ in spans],
            step_id,
        )
        batch = sampler.row_batch
        context = execution.start_step(StepInput(batch, sampler))
        execution.advance_to(context, "request.prepare")
        sites.prepare(batch, context, execution.directory)
        result = body(torch.stack(inputs))
        for anchor in execution.arena.plan.timeline.anchors[1:]:
            execution.advance_to(context, anchor.symbol)
            if anchor.ordinal == execution.sampler_anchor_id:
                execution.complete_sampler(context)
        execution.finish_step(context)
        for row, value in zip(batch.rows, result, strict=True):
            outputs[row.request_ordinal].append(value)
    sites.close()
    for request in (0, 1):
        tokens = torch.cat((prompts[request], decoded[:, request]))
        expected, memory = oracle(body, workload, tokens)
        torch.testing.assert_close(torch.stack(outputs[request]), expected, rtol=1e-12, atol=1e-12)
        latest = execution.arena.latest(refs[request].lineage_id)
        torch.testing.assert_close(execution.snapshot(latest)[0], memory, rtol=1e-12, atol=1e-12)


@dataclass(frozen=True)
class ObservedMemory(pllm.Workload):
    """An export declared before the stateful residual reads the carry the residual allocates."""

    init: pllm.Zeros | pllm.Imported = pllm.Zeros()

    @property
    def memory(self) -> pllm.RequestState:
        return pllm.RequestState({"M": (WIDTH, WIDTH)}, init=self.init)

    @pllm.export()
    def observe(self, h=pllm.hidden(0), M=pllm.parameter("memory", "M")):
        return h @ M

    @pllm.custom_residual(site="mlp", layers=(1,), state="memory", chunk=2)
    def remember(self, x, y, M=pllm.parameter("memory", "M")):
        return x + y, M


def test_stateful_residual_declares_independently_of_method_order_and_rejects_imports() -> None:
    facts = testing.backend_facts(WIDTH, (testing.hidden_binding(0, LAYERS),), layer_count=LAYERS)
    ObservedMemory().build(facts)
    with pytest.raises(ValueError, match="written inside the forward.*cannot apply pllm.Imported"):
        ObservedMemory(pllm.Imported()).build(facts)


def test_later_stateless_consumer_reads_staged_carry_field():

    class Consumer(pllm.Workload):
        memory = pllm.RequestState({"a": (WIDTH,), "b": (WIDTH,)}, dtype=torch.float64)

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory")
        def step(self, x, y, a=pllm.parameter("memory", "a"), b=pllm.parameter("memory", "b")):
            return x + y, {"a": a + 1, "b": b + 2}

        @pllm.custom_residual(site="mlp", layers=(1,))
        def consume(self, x, y, b=pllm.parameter("memory", "b")):
            return x + y + b

    body = Body()
    model = SimpleNamespace(model=body)
    decoder = SimpleNamespace(model=model, norms=tuple(norm.forward for norm in sublayer_norms(model)))
    facts = testing.backend_facts(WIDTH, dtype=torch.float64, layer_count=LAYERS, memory_bytes=1 << 20)
    with testing.compile_execution(Consumer(), facts) as execution:
        sites = ModelSites(decoder, execution.math.model_sites, None, None, 4, 1, execution.arena)
        identity = testing.RequestIdentity("reader", 0, 0)
        execution.admit((identity,))
        for step in range(2):
            rows = label_rows((identity,), [1], [1], [step], step)
            context = execution.start_step(StepInput(rows.row_batch, rows))
            execution.advance_to(context, "model.execute")
            sites.prepare(rows.row_batch, context, execution.directory)
            (source,) = sites.state_inputs
            torch.testing.assert_close(
                sites.state_values[source][0], torch.full((WIDTH,), 2.0 * step, dtype=torch.float64)
            )
            body(torch.ones(1, WIDTH, dtype=torch.float64))
            execution.advance_to(context, "next.prepare")
            execution.finish_step(context)
        sites.close()


def test_layer_results_have_distinct_arguments_and_writable_hook_operands(monkeypatch):
    from pllm.execution.task_memory import meta_site_arguments

    class Routed(pllm.Workload):
        @pllm.on_layer(layers=(1, 2), offset=-1)
        def route(self, x=pllm.residual()):
            return x + 1

        @pllm.custom_residual(site="mlp", layers=(1, 2))
        def consume(self, x, y, route=pllm.result("route"), depth=pllm.depth()):
            return x + y + depth * route

    facts = testing.backend_facts(WIDTH, dtype=torch.float64, layer_count=LAYERS, memory_bytes=1 << 20)
    owner = Routed()
    binding = owner.build(facts)
    arguments = meta_site_arguments(binding, facts)
    x = torch.ones(1, WIDTH, dtype=torch.float64)
    for layer in (1, 2):
        kwargs = {**arguments[("mlp", layer), "consume"], "route": 3 * x}
        torch.testing.assert_close(owner.consume(x, x, **kwargs), x * (2 + 3 * layer))
    body = Body()
    model = SimpleNamespace(model=body)
    decoder = SimpleNamespace(model=model, norms=tuple(norm.forward for norm in sublayer_norms(model)))
    with testing.compile_execution(owner, facts) as execution:
        sites = ModelSites(decoder, execution.math.model_sites, None, None, 4, 1, execution.arena)

        def check(inputs, outputs, reads, writes, hook):
            assert {id(t) for t in writes}.isdisjoint(id(t) for t in reads)
            assert all(any(v is t for t in writes) for v in sites.result_values.values())

        monkeypatch.setattr("pllm.backends.vllm.model_sites.model_site", check)
        sites.count = 1
        for rewrite in execution.math.model_sites:
            (source,) = rewrite.results
            sites.result_values[source][:1].fill_(3)
            (place,) = rewrite.places
            torch.testing.assert_close(rewrite.call_write(place, sites, x, x), x * (2 + 3 * place[1]))
        sites.run_hook(0, [], [])
        sites.close()


def test_sparse_memories_release_earlier_leases_when_later_prepare_fails(monkeypatch):

    class Pair(pllm.Workload):
        first = pllm.RequestState({"bank": pllm.Field((8, WIDTH), sparse_dim=0)}, dtype=torch.float64)
        second = pllm.RequestState({"bank": pllm.Field((8, WIDTH), sparse_dim=0)}, dtype=torch.float64)

        @pllm.custom_residual(site="mlp", layers=(0,), state="first")
        def one(self, x, y, bank=pllm.parameter("first", "bank")):
            return x + y, {"bank": bank.index_copy(0, x[0, :1].long().remainder(8), y)}

        @pllm.custom_residual(site="mlp", layers=(1,), state="second")
        def two(self, x, y, bank=pllm.parameter("second", "bank")):
            return x + y, {"bank": bank.index_copy(0, x[0, :1].long().remainder(8), y)}

    facts = testing.backend_facts(WIDTH, dtype=torch.float64, layer_count=LAYERS, memory_bytes=1 << 20)
    owner = Pair()
    body = Body()
    model = SimpleNamespace(model=body)
    decoder = SimpleNamespace(model=model, norms=tuple(norm.forward for norm in sublayer_norms(model)))
    with testing.compile_execution(owner, facts) as execution:
        with monkeypatch.context() as warmup:
            warmup.setattr(torch.nn.Parameter, "is_cuda", property(lambda _: True))
            sites = ModelSites(decoder, execution.math.model_sites, None, None, 4, 1, execution.arena)
        first, second = sites._memories.values()
        pool = execution.arena.pools[first.memory.carry.resource].sparse_entries[0]
        identity = testing.RequestIdentity("rollback", 0, 0)
        execution.admit((identity,))
        rows = label_rows((identity,), [1], [1], [0], 0)
        context = execution.start_step(StepInput(rows.row_batch, rows))
        execution.advance_to(context, "model.execute")
        free = pool.free_entries

        def fail(*args):
            assert pool.free_entries < free
            raise ValueError("later memory prepare failed")

        with monkeypatch.context() as fault:
            fault.setattr(second, "prepare", fail)
            with pytest.raises(ValueError, match="later memory"):
                sites.prepare(rows.row_batch, context, execution.directory)
        assert pool.free_entries == free
        sites.prepare(rows.row_batch, context, execution.directory)
        assert pool.free_entries < free
        sites.finish_step(abort=True)
        assert pool.free_entries == free
        execution.cancel_step(context)
        sites.close()
