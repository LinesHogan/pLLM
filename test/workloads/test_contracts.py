"""One CPU schedule contract table for the maintained model workloads."""

import json
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors.torch import save_file

import pllm
from pllm import testing, testing_contracts, testing_gpu
from pllm.backends.vllm import compat
from pllm.contracts.host_batch import HostBatchValidator
from pllm.contracts.sampler import PackedSamplerGuidanceBatch, SamplerStage
from pllm.execution.post_sample import PostSampleOverlap
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.trace import TraceEventKind, TraceSelection
from pllm.workloads import (
    DecodeFactorsWorkload,
    DummyWorkload,
    ESampConfig,
    ESampWorkload,
    FTTTWorkload,
    InPlaceTTTConfig,
    InPlaceTTTWorkload,
    JacobiRecirculationWorkload,
    OutputLoRAWorkload,
    OverRIDEConfig,
    OverRIDEWorkload,
    PrefillAdaptersWorkload,
    PromptFactorsWorkload,
    PromptMixtureWorkload,
    RecirculationWorkload,
    ReFTConfig,
    ReFTWorkload,
    RewardHeadWorkload,
    StepLoopWorkload,
    TLMConfig,
    TLMWorkload,
)
from pllm.workloads.dola import DoLaWorkload
from pllm.workloads.gated_delta import GatedDeltaConfig, GatedDeltaWorkload
from pllm.workloads.state_producers import FactorAdapterWorkload
from pllm.workloads.video import VideoWorkload
from test.workloads.attention_workloads import (
    CacheLayout,
    CoupledAttention,
    InstanceAttention,
    Monitor,
    Quest,
    SharedAttention,
    SharedWindowAttention,
    SinkAttention,
    WindowAttention,
)
from test.workloads.kernel_workloads import Forward, Residual


class PrefillTrainer(pllm.Workload):
    """A prompt-only update must not run a second time when request state is retained."""

    @property
    def learned(self) -> pllm.RequestState:
        return pllm.RequestState({"w": lambda m: (getattr(m, "hidden_size"),)}, optimizer=pllm.AdamW(lr=0.01))

    @pllm.train(state="learned")
    def learn(self, x=pllm.hidden(0, tokens="prefill"), w=pllm.parameter("learned", "w")):
        dtype = getattr(x, "dtype", torch.float32) if hasattr(x, "dtype") else torch.float32
        return (w - x.to(dtype)).square().mean(-1)


class Steering(pllm.Workload):
    """User tensor math independent of the other sampler stages."""

    @pllm.add_logits()
    def bias(self, logits=pllm.layer_logits((-1,))):
        return logits[:, -1].tanh() * 0.1


@dataclass(frozen=True)
class Guided(pllm.Workload):
    """Guidance alone: at beta=0 it declares nothing, so it is exactly the base model."""

    strength: float = 0.5

    def beta(self) -> float:
        return self.strength

    @pllm.guide_sampling(beta=beta)
    def push(self, h=pllm.final_hidden()):
        return h


@dataclass(frozen=True)
class SelectedSteering(pllm.Workload):
    """Row masks may stay enabled when additive logits have zero strength."""

    strength: float = 0.1

    def selected(self, samples=pllm.sample_index()):
        """Select some samples independently of their packed row positions."""
        return samples % 2 == 0

    @pllm.add_logits(rows="selected")
    def bias(self, logits=pllm.layer_logits((-1,))):
        """Return zero deltas when the author disables steering."""
        return logits[:, -1].tanh() * self.strength


@dataclass(frozen=True)
class Stack(pllm.Workload):
    esamp: ESampWorkload = ESampWorkload(ESampConfig(rank=2, intervention_beta=0.5))
    dola: DoLaWorkload = DoLaWorkload(layers=(0, 2, 4))
    steer: Steering = Steering()


@dataclass(frozen=True)
class PositionStack(pllm.Workload):
    loop: StepLoopWorkload = StepLoopWorkload()


class MeanTrainer(PrefillTrainer):
    """An explicit mean preserves independent request updates."""

    @pllm.train(state="learned", reduction="mean")
    def learn(self, x=pllm.hidden(0), w=pllm.parameter("learned", "w")):
        return (w - x).square().mean(-1)


@dataclass(frozen=True)
class BorrowedMutation(pllm.Workload):
    """A view write is invalid for either borrowed input kind."""

    parameter: bool
    head = pllm.InstanceState({"w": (8,)})

    @pllm.export(max_rows=3)
    def change(self, h=pllm.hidden(0), w=pllm.parameter("head", "w")):
        target = w if self.parameter else h
        target.view_as(target).add_(1)
        return h + w


class TokenHistory(pllm.Workload):
    """Consume every scheduled token before a neutral residual and export the sampled rows."""

    def lookup(self, ids=pllm.input_tokens(history=2)):
        return ids

    @pllm.custom_residual(site="attention", layers=(0,))
    def add(self, x, y, ids=pllm.result("lookup")):
        return x + y + (ids.sum(-1, keepdim=True) * 0).to(x.dtype)

    @pllm.export(max_rows=3, max_cols=3)
    def observe(self, ids=pllm.input_tokens(history=2)):
        return ids


class AllTokens(pllm.Workload):
    """Every prompt and decode token's residual, exported once per token across chunks and replay."""

    @pllm.export(max_rows=64, max_cols=8, overflow="block")
    def residual(self, h=pllm.residual(3, tokens="all"), w=pllm.parameter("scale", "w")):
        return h + w

    scale = pllm.InstanceState({"w": (8,)})


class BadLogits(pllm.Workload):
    """Hidden width is not vocabulary width."""

    @pllm.add_logits()
    def logits(self, h=pllm.hidden(0)):
        return h


def sampler_feedback(source):
    """Feedback is unavailable even when a sampler reads it through a helper."""

    class Feedback(pllm.Workload):
        @pllm.on(pllm.Phase.AFTER_SAMPLE)
        def feedback(self, value=source):
            return value

        @pllm.add_logits()
        def logits(self, h=pllm.hidden(0), value=pllm.result("feedback")):
            return h

    return Feedback()


class ResultCycle(pllm.Workload):
    """Two methods read each other's results, so neither can run first."""

    def first(self, value=pllm.result("second")):
        return value

    @pllm.add_logits()
    def second(self, h=pllm.hidden(0), value=pllm.result("first")):
        return h + value


class SelectedTrainer(PrefillTrainer):
    """Standalone request training cannot select updates."""

    def selected(self, h=pllm.hidden(0)):
        return h[:, 0] > 0

    @pllm.train(state="learned", rows="selected")
    def learn(self, x=pllm.hidden(0), w=pllm.parameter("learned", "w")):
        return (w - x).square().mean(-1)


class ObservedSelectedTrainer(SelectedTrainer):
    """An unrelated export does not make standalone training selectable."""

    @pllm.export()
    def observe(self, h=pllm.hidden(0)):
        return h


class PromptMask(pllm.Workload):
    """Adaptive masks must leave prompt layers unmasked."""

    @pllm.custom_forward(tokens="all")
    def forward(self, layers):
        return layers(active=layers.embeddings[:, :1] > 0)[-1]


@pytest.mark.parametrize(
    "workload, neutral, error",
    [
        (workload, None, "")
        for workload in (
            DummyWorkload(),
            Residual(),
            Monitor(),
            Quest(),
            InstanceAttention(),
            CacheLayout(),
            WindowAttention(),
            SinkAttention(),
            SharedAttention(),
            SharedWindowAttention(),
            Forward(),
            TokenHistory(),
            AllTokens(),
            Stack(),
            PositionStack(),
            PrefillTrainer(),
            MeanTrainer(),
            DoLaWorkload(layers=(0, 2, 4, 6, 8)),
            ESampWorkload(ESampConfig(rank=2, intervention_beta=0.5)),
            FactorAdapterWorkload(),
            PromptFactorsWorkload(),
            PromptMixtureWorkload(),
            DecodeFactorsWorkload(),
            OutputLoRAWorkload(),
            OverRIDEWorkload(OverRIDEConfig(rank=2, num_iterations=3)),
            PrefillAdaptersWorkload(rank=2, chunk_size=4),
            GatedDeltaWorkload(GatedDeltaConfig((pllm.model.Projection("down_proj", 0),), head_width=4, chunk_size=4)),
            InPlaceTTTWorkload(
                InPlaceTTTConfig((pllm.model.Projection("down_proj", 0),), 4, 0.01), dtype=torch.bfloat16
            ),
            InPlaceTTTWorkload(InPlaceTTTConfig((pllm.model.Projection("down_proj", 0),), 4, 0.3, track="T2")),
            ReFTWorkload(ReFTConfig((0,))),
            RecirculationWorkload(),
            JacobiRecirculationWorkload(),
            StepLoopWorkload(),
            FTTTWorkload(),
            RewardHeadWorkload(),
            TLMWorkload(TLMConfig()),
            VideoWorkload(),
        )
    ]
    + [
        (SelectedSteering(), SelectedSteering(0.0), ""),
        (Guided(), Guided(0.0), ""),
        (SelectedSteering(), SelectedSteering(), r"\[neutral\].*sampler bias.*exactly zero"),
    ]
    + [
        (workload, None, error)
        for workload, error in (
            (CoupledAttention(), r"\[isolation\]"),
            (BorrowedMutation(False), "method `change` mutates borrowed input `h`.*clone"),
            (BorrowedMutation(True), "method `change` mutates borrowed input `w`.*clone"),
            (BadLogits(), r"@pllm.add_logits.*\[rows, vocab_size\].*got \(3, 8\)"),
            (sampler_feedback(pllm.base_logits()), r"pllm.base_logits\(\).*Phase.AFTER_SAMPLE.*pllm.layer_logits"),
            (
                sampler_feedback(pllm.sampled_tokens()),
                r"pllm.sampled_tokens\(\).*Phase.AFTER_SAMPLE.*pllm.final_hidden",
            ),
            (ResultCycle(), r"(first|second) reads pllm.result\('(second|first)'\) and .*remove one of the reads"),
            (SelectedTrainer(), "rows=.*require a model effect without sampler guidance, or @pllm.add_logits"),
            (ObservedSelectedTrainer(), "rows=.*require a model effect without sampler guidance"),
            (
                PromptMask(),
                "Use @pllm.custom_forward.*decode.*active=.*approximate K/V.*every later token reads.*"
                'full model by default.*prefill.*only to change prompt computation.*over="span"',
            ),
        )
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, pllm.Workload) else "",
)
def test_schedule_contracts(workload, neutral, error, model_config):
    cuda_initialized = torch.cuda.is_initialized()
    if error:
        with pytest.raises(testing.ContractError, match=error) as caught:
            testing.check(workload, model_config, neutral=neutral)
        assert "framework bug" not in str(caught.value)
        assert torch.cuda.is_initialized() == cuda_initialized
        return
    result = testing.check(workload, model_config, neutral=neutral)
    assert torch.cuda.is_initialized() == cuda_initialized
    # Model-site and causal/host-feed workloads skip the CPU schedules with a reason; every other one runs them.
    unscheduled = (
        Residual,
        PositionStack,
        JacobiRecirculationWorkload,
        StepLoopWorkload,
        FTTTWorkload,
        RewardHeadWorkload,
        TLMWorkload,
        VideoWorkload,
    )
    assert ("row permutation" in result.passed) != isinstance(workload, unscheduled), result
    json.dumps(asdict(result))
    if neutral is not None:
        assert "neutral" in result.passed
    if isinstance(workload, Stack):
        assert "component independence" in result.passed
        report = pllm.explain(workload, model_config)
        assert {member.name for member in report.members} >= {
            "esamp.loss",
            "esamp.predict",
            "dola.contrast",
            "steer.bias",
        }
    if isinstance(workload, (ESampWorkload, PrefillTrainer, InPlaceTTTWorkload, PrefillAdaptersWorkload, ReFTWorkload)):
        assert "preempted" in result.passed
    if isinstance(workload, (InPlaceTTTWorkload, PrefillAdaptersWorkload)):
        assert "visibility=exact (chunking / replay)" in result.passed


@pytest.fixture
def model_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 8,
                "head_dim": 4,
                "num_hidden_layers": 10,
                "vocab_size": 32,
                "intermediate_size": 8,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
            }
        )
    )
    save_file(
        {
            "model.layers.0.mlp.ttt_conv.weight": torch.ones(8, 1, 5) / 5,
            "model.layers.0.mlp.ttt_proj.weight": torch.eye(8),
        },
        tmp_path / "model.safetensors",
    )
    return pllm.ModelConfig(str(tmp_path))


@pytest.mark.parametrize("workload", (PrefillTrainer(), ESampWorkload(ESampConfig(rank=2, intervention_beta=0.5))))
def test_check_detects_duplicate_updates_on_split_replay(workload, model_config):
    with patch("pllm.testing_contracts.retained_rows", side_effect=lambda labeler, value, counts, script: value):
        with pytest.raises(testing.ContractError, match=r"\[preempted\].*state"):
            testing.check(workload, model_config)


@pytest.mark.parametrize("lag", (0, 1, 2))
def test_check_versions_follow_lag_and_detect_wrong_history(lag, model_config):
    workload = ESampWorkload(ESampConfig(rank=2, intervention_beta=0.5))
    config = replace(model_config, execution=pllm.ExecutionOptions(publish_lag=lag))
    assert "publish_lag" in testing.check(workload, config).passed
    if lag == 1:
        # A deeper history than planned has no reserved pages; a shallower one reads the wrong version.
        initialize = PostSampleOverlap.__init__

        def wrong_history(self, arena, directory, lag, stream, anchor):
            initialize(self, arena, directory, 0, stream, anchor)

        with patch.object(PostSampleOverlap, "__init__", wrong_history):
            with pytest.raises(testing.ContractError, match=r"\[publish_lag / visibility\].*read version"):
                testing.check(workload, config)


def test_check_reports_unsupported_replay_with_actionable_visibility(model_config):
    workload = GatedDeltaWorkload(
        GatedDeltaConfig(
            (pllm.model.Projection("down_proj", 0),), head_width=4, chunk_size=4, visibility="forward_pinned"
        )
    )
    result = testing.check(workload, model_config)
    skipped = {item.property: item.reason for item in result.skipped}
    assert 'visibility="exact"' in skipped["preempted"]
    assert "GPU" in skipped["visibility=forward_pinned"]
    assert "preempted" not in result.passed


class LoopedDepth(pllm.Workload):
    """A learned scalar exit gate drives adaptive decoder slices."""

    steps = 2

    @property
    def gate(self) -> pllm.InstanceState:
        return pllm.InstanceState({"w": lambda m: (m.hidden_size,), "b": (1,)}, dtype=torch.float32)

    @pllm.custom_forward(tokens="decode")
    def forward(self, layers, w=pllm.parameter("gate", "w"), b=pllm.parameter("gate", "b")):
        hidden = layers(stop=1)[0]
        hidden = layers(hidden=hidden, active=layers.generated & (layers.position % 2 == 0))[-1]
        for step in range(self.steps):
            active = torch.sigmoid(hidden.float() @ w + b)[:, None] <= 0.6
            hidden = layers(hidden=hidden, active=active, kv="peek" if step == self.steps - 1 else "commit")[-1]
        return hidden


class MoR(pllm.Workload):
    """A module router selects each token's recursion depth."""

    @property
    def router(self) -> pllm.InstanceState:
        return pllm.InstanceState(
            init=pllm.FromModule(lambda m: torch.nn.Linear(m.hidden_size, 1)), dtype=torch.float32
        )

    @pllm.custom_forward(tokens="prefill")
    def prompt(self, layers, router=pllm.module("router")):
        hidden = layers()[-1]
        return (hidden.float() * (1 + router(hidden.float()).sigmoid() * 0.01)).to(hidden.dtype)

    @pllm.custom_forward(tokens="decode")
    def forward(self, layers, router=pllm.module("router")):
        hidden = layers()[-1]
        depth = 1 + (torch.sigmoid(router(hidden.float())) * 2).round()
        for step in range(3):
            hidden = layers(hidden=hidden, active=depth > step)[-1]
        return hidden


@pytest.mark.parametrize("workload,state", ((LoopedDepth(), "gate"), (MoR(), "router")))
@pytest.mark.parametrize("tp", (1, 2))
def test_custom_forward_state_check_and_explain(workload, state, model_config, tp):
    model_config = replace(model_config, tensor_parallel_size=tp)
    if tp > 1 and not compat.VLLM_TP_CAPABLE:
        with pytest.raises(testing.ContractError, match="vLLM 0.32.0"):
            testing.check(workload, model_config)
        return
    result = testing.check(workload, model_config)
    assert {
        "custom-forward instance reads / CPU decoder",
        "adaptive row permutation / isolation",
        "adaptive KV policy",
        "preempted",
        "never exit bitwise",
    } <= set(result.passed)
    report = pllm.explain(workload, model_config)
    assert report.recompute_rejection is None
    assert report.preemption == "reset"
    assert report.tensor_parallel_size == tp
    assert "CUDA conditional nodes" in str(report) and "0 blocking host syncs" in str(report)
    member = next(member for member in report.members if member.name == "forward")
    assert state in member.tasks[0].reads


@dataclass(frozen=True)
class ImportedRows(pllm.Workload):
    """Expose imported rows directly, so the checker can observe their routing."""

    request: bool = True

    @property
    def steer(self) -> pllm.InstanceState:
        fields = {"vector": pllm.Field(lambda width, _: (width,))}
        return (
            pllm.RequestState(fields, init=pllm.Imported())
            if self.request
            else pllm.InstanceState(fields, init=pllm.Imported())
        )

    @pllm.export(name="imported", every=1, max_rows=3, max_cols=8)
    def observe(self, hidden=pllm.hidden(0), vector=pllm.parameter("steer", "vector", per_row=True)):
        return vector + hidden * 0


class ImportedTrainer(ImportedRows):
    """Training one state must read another state's import on the same step."""

    @property
    def learned(self) -> pllm.RequestState:
        return pllm.RequestState({"w": (8,)}, optimizer=pllm.AdamW(lr=0.01))

    @pllm.train(state="learned")
    def learn(self, hidden=pllm.hidden(0), w=pllm.parameter("learned", "w"), vector=pllm.parameter("steer", "vector")):
        return (w - vector + hidden * 0).square().mean(-1)


@pytest.mark.parametrize("workload", (ImportedRows(), ImportedTrainer()))
def test_check_detects_imports_routed_by_sorted_request_id(workload, model_config):
    assert "imported rows / request isolation" in testing.check(workload, model_config).passed
    prepare = TensorDeclaration.prepare_import

    def sorted_requests(self, update, batch, data):
        # 499e3a26 class: request-id order is not packed-row order.
        rows = dict(zip(sorted(data.step.import_rows), data.step.import_rows.values(), strict=True))
        data.step = replace(data.step, import_rows=rows)
        prepare(self, update, batch, data)

    with patch.object(TensorDeclaration, "prepare_import", sorted_requests):
        with pytest.raises(testing.ContractError, match="misrouted rows"):
            testing.check(workload, model_config)


@pytest.mark.parametrize("per_request", (True, False))
def test_import_shape_boundary_and_first_export(per_request):
    workload = ImportedRows(per_request)
    tap = testing.hidden_binding(0, layer_count=1)
    facts = testing.backend_facts(8, (tap,), layer_count=1, memory_bytes=1 << 20)
    declaration = workload.build(facts)
    values = torch.arange(16 if per_request else 8, dtype=torch.float32).reshape((2, 8) if per_request else (8,))
    for tensor, error in (
        (values, None),
        (torch.zeros(3, 8), "one row per prompt" if per_request else "field tensors themselves"),
    ):

        def validate():
            HostBatchValidator(
                declaration.graph,
                declaration.layouts,
                facts.timeline,
                hidden_size=8,
                import_fields=declaration.effects.import_fields,
            ).validate(pllm.io.StateImport((tensor,)), prompt_count=2)

        if error is None:
            validate()
        else:
            with pytest.raises(ValueError, match=error):
                validate()
    execution = testing.compile_execution(workload, facts)
    identities = (testing.RequestIdentity("second", 91, 0), testing.RequestIdentity("first", 17, 0))
    execution.admit(identities)
    execution.trace.configure(TraceSelection(tensors=True, max_tensor_bytes=128))
    try:
        testing.run_step(
            execution, testing.step_input(identities, {tap: torch.zeros(2, 8)}, batch=pllm.io.StateImport((values,)))
        )
        event = next(
            event
            for event in execution.trace.snapshot().events
            if event.kind is TraceEventKind.TENSOR and event.tensor_name == "imported"
        )
        torch.testing.assert_close(event.tensor(), values if per_request else values.expand(2, -1))
    finally:
        execution.retire(identities, wait=True)
        execution.retire((), wait=True)
        execution.close()


def test_check_detects_chunk_local_token_history(model_config):
    step = testing_contracts.contract_step_input

    def shifted(*args, **kwargs):
        value = step(*args, **kwargs)
        if value.rows.total_rows > len(value.rows.request_rows) and any(
            row.token_offset > 0 for row in value.rows.rows
        ):
            value.input_tokens[:, 1:] = value.input_tokens[:, :-1].clone()
        return value

    with (
        patch.object(testing_contracts, "contract_step_input", shifted),
        pytest.raises(testing.ContractError, match="mixed"),
    ):
        testing.check(TokenHistory(), model_config)


@pytest.mark.parametrize(
    "field", ("targets", "input_ids", "base_logits"), ids=("weighted-row", "causal", "weighted-ce")
)
def test_host_batch_rejects_reduction_at_declaration(field) -> None:
    """Every host-batch input schema owns its reduction, before tracing or execution."""

    class HostTrainer(pllm.Workload):
        """A scalar host loss cannot delegate its reduction to the request-row framework."""

        learned = pllm.InstanceState(
            {"w": (4,)}, optimizer=pllm.SGD(0.01) if field == "base_logits" else pllm.AdamW(0.01)
        )

        @pllm.train(state="learned", reduction="sum")
        def learn(self, values=pllm.batch(field), w=pllm.parameter("learned", "w")):
            """Return a scalar loss owned by the batch method."""
            return values.sum() * w.sum()

    facts = testing.backend_facts(4)
    with pytest.raises(
        ValueError, match="host-batch training returns one scalar and owns its reduction; remove reduction="
    ):
        HostTrainer().build(facts)


class FeedbackTrainer(pllm.Workload):
    learned = pllm.RequestState({"w": (1,)}, optimizer=pllm.AdamW(0.1))

    @pllm.add_logits()
    def steer(self, logits=pllm.layer_logits((-1,))):
        return -2 * logits[:, -1]

    @pllm.train(state="learned")
    def learn(self, w=pllm.parameter("learned", "w"), tokens=pllm.sampled_tokens(), base=pllm.base_logits()):
        return (w[:, 0] - tokens).square() + base.mean(-1)


@dataclass(frozen=True)
class TrainedSteering(FeedbackTrainer):
    shared: bool

    @property
    def bias(self) -> pllm.InstanceState:
        state = pllm.InstanceState if self.shared else pllm.RequestState
        return state({"v": (32,)}, optimizer=pllm.AdamW(1.0))

    @pllm.train(state="bias")
    def fit(self, v=pllm.parameter("bias", "v", per_row=True), logits=pllm.layer_logits((-1,))):
        return (v - logits[:, -1]).square().mean(-1)

    def trained_bias(self, v=pllm.parameter("bias", "v", per_row=True), logits=pllm.layer_logits((-1,))):
        return v + logits[:, -1] * 0

    @pllm.add_logits()
    def steer(self, bias=pllm.result("trained_bias")):
        return bias


def test_training_observes_guided_tokens_and_original_logits(model_config):
    workload = FeedbackTrainer()
    shape, facts = testing_contracts.contract_facts(workload, model_config)
    facts, declaration = workload.specialize(facts, model_config.execution)
    run = testing_contracts._run(workload, facts, declaration, shape, (2, 0, 1), sample_limit=None)
    learned = {key[:2]: op.inputs for key, op in run.operations.items() if key[2] == "learn"}
    assert learned
    for point, inputs in learned.items():
        delta = run.values[*point, "sampler steer"]
        torch.testing.assert_close(delta, -2 * inputs["base"])
        assert inputs["tokens"].item() == (inputs["base"] + delta).argmax().item()
        assert inputs["tokens"].item() != inputs["base"].argmax().item()


@pytest.mark.parametrize("weighted", [False, True])
def test_exact_feedback_projects_selected_rows_after_additions(model_config, weighted):
    shape, _ = testing_contracts.contract_facts(Guided(), model_config)
    ids = tuple(testing.RequestIdentity(str(i), i, 0) for i in range(3))
    step = testing.step_input(ids, sampler_order=(2, 0, 1))
    rows = step.sampler_rows
    base = testing_contracts._feedback(step, shape, None, guidance=()).base_logits
    delta = -2 * base[[1, 2]]
    addition = PackedSamplerGuidanceBatch(rows, delta, (1, 2), stage=SamplerStage.PACKED_PRE_FILTER_ADD)
    hidden = torch.arange(2 * shape.hidden_size).reshape(2, -1).float()
    weights = torch.tensor([0.0, 0.75]) if weighted else None
    exact = PackedSamplerGuidanceBatch(rows, hidden, (2, 0), beta=4.0, row_weights=weights)
    empty = replace(exact, affected_row_ids=(), values=hidden[:0])
    disabled = replace(exact, beta=0.0)
    feedback = testing_contracts._feedback(step, shape, None, guidance=(addition, empty, disabled, exact))

    head = torch.randn(
        (shape.vocab_size, shape.hidden_size),
        generator=torch.Generator().manual_seed(testing_contracts._LM_HEAD_CHANNEL),
    )
    expected = base.clone()
    expected[[1, 2]] += delta
    for i, row in enumerate((2, 0)):
        beta = exact.beta * (weights[i].item() if weighted else 1.0)
        expected[row] = (1 + beta) * expected[row] - beta * (head @ hidden[i])
    torch.testing.assert_close(feedback.base_logits, base)
    torch.testing.assert_close(feedback.sampled_tokens, expected.argmax(-1))


@pytest.mark.parametrize("shared,lag", [(True, 0), (False, 1)])
def test_sampled_token_training_follows_sampler_provenance(shared, lag, model_config):
    config = replace(model_config, execution=pllm.ExecutionOptions(publish_lag=lag))
    assert "mixed prefill/decode" in testing.check(TrainedSteering(shared), config).passed


@pytest.mark.parametrize("variant", ["row permutation", "reversed", "mixed", "preempted", "isolation"])
def test_check_detects_export_disappearance(variant, model_config, monkeypatch):
    run = testing_contracts._run

    def omit(workload, facts, declaration, shape, order, **kwargs):
        observed = run(workload, facts, declaration, shape, order, **kwargs)
        if {
            "row permutation": order == (0, 1, 2),
            "reversed": order == (2, 1, 0),
            "mixed": kwargs.get("mixed"),
            "preempted": kwargs.get("preempted"),
            "isolation": kwargs.get("perturbed") is not None,
        }[variant]:
            observed.values = {key: value for key, value in observed.values.items() if key[2] != "export hidden_rows"}
        return observed

    monkeypatch.setattr(testing_contracts, "_run", omit)
    reason = "missing or unexpectedly executed output" if variant == "isolation" else "missing completely in one run"
    with pytest.raises(testing.ContractError, match=rf"\[{variant}\].*export hidden_rows.*{reason}"):
        testing.check(DummyWorkload(), model_config)


def test_export_overlap_depends_on_schedule():
    def observed(*rows):
        return testing_contracts._Run(values={("r", row, "export x"): torch.tensor(row) for row in rows})

    def compare(left, right, variant):
        return testing_contracts._compare(observed(*left), observed(*right), variant, exports=frozenset({"export x"}))

    assert not compare((1, 2), (2, 3), "mixed")
    assert "no overlapping export rows compared" in compare((1,), (2,), "mixed")[0]
    assert not compare((1,), (2,), "reversed")


def test_gpu_export_disappearance_and_sparse_cadence():
    def observed(*items):
        return testing_gpu._Run({}, {(0, 0, f"export {name} @{row}"): torch.tensor(row) for name, row in items})

    before = observed(("x", 1), ("xy", 2))
    after = observed(("xy", 3))
    failures = before.differences(after, "preempted", "cause")
    assert len(failures) == 1 and "x: missing completely in one run" in failures[0] and "cause" in failures[0]
    assert not before.differences(after, "preempted", "cause", allow_zero=frozenset({"x"}))
    assert not before.differences(observed(("x", 1), ("xy", 1)), "preempted", "cause")


def test_gpu_check_preserves_feed_probe_failures(model_config):
    with (
        patch.object(pllm, "make_llm"),
        patch.object(testing_gpu, "check_probe", side_effect=testing.ContractError(("probe mismatch",))),
        pytest.raises(testing.ContractError, match="probe mismatch"),
    ):
        testing_gpu._workload_checks(VideoWorkload(), model_config)


@pytest.mark.parametrize("shared", [True, False])
def test_gpu_control_and_preemption_engine_lifetime(shared, model_config):
    workload = TrainedSteering(shared)
    config = replace(model_config, execution=pllm.ExecutionOptions(publish_lag=0))
    _, facts = testing_contracts.contract_facts(workload, config)
    facts, declaration = workload.specialize(facts, config.execution)
    plan = workload.plan_backend(facts, declaration).plan
    trials = []
    engines = []
    active = None

    @contextmanager
    def engine(*args, **kwargs):
        nonlocal active
        assert active is None
        active = MagicMock()
        active.attachment.plan = plan
        active.runner.require_session().driver.steady_steps = 16
        engines.append(active)
        try:
            yield active
        finally:
            active = None

    def trial(handle, prompts, params):
        assert handle is active
        trials.append((engines.index(handle), prompts))
        return testing_gpu._Run({}, {})

    with (
        patch.object(pllm, "make_llm", engine),
        patch.object(testing_gpu, "check_probe"),
        patch.object(testing_gpu, "_run", trial),
        patch.object(testing_gpu, "_preemption", side_effect=lambda handle, params: trial(handle, "eviction", params)),
    ):
        result = testing_gpu._workload_checks(workload, config)
    assert trials == (
        [(0, (2, 1, 0))] if shared else [(0, (2, 1, 0)), (0, (0,)), (0, (1,)), (0, (2,)), (1, "eviction")]
    )
    assert ("preempted" in {skip.property for skip in result.skipped}) == shared
    for handle in engines:
        handle.select_trace.assert_called_once_with(testing_gpu._TRACE)


def test_public_testing_import_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import pllm.testing as testing
assert not any(name == "vllm" or name.startswith("vllm.") for name in sys.modules)
assert {"pllm.testing_gpu", "pllm.testing_distribution"}.isdisjoint(sys.modules)
assert set(testing.__all__).issubset(dir(testing))
for name in testing.__all__:
    assert getattr(testing, name) is not None
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("workload", "ran_schedules", "replay_skips"),
    [
        (DummyWorkload(), True, ()),
        (VideoWorkload(), False, ("requires a host feed",)),
        (RewardHeadWorkload(), False, ("host-batch-only workload; no request computation",)),
        (Residual(), False, ()),
        (PositionStack(), False, ("CPU decoder does not execute residual hooks, overlays, spans or PositionState",)),
    ],
)
def test_typed_contract_outcome(workload, ran_schedules, replay_skips, model_config):
    outcome = testing_contracts.check_contract_outcome(workload, model_config)
    assert outcome.ran_schedules is ran_schedules
    assert outcome.device_equivalence_skips == replay_skips


def test_custom_projection_requires_independent_rows(model_config):
    def coupled(h, weight):
        return (h - h.mean(0) if len(h) > 2 else h) + weight

    class CoupledProjection(pllm.Workload):
        scale = pllm.InstanceState({"w": pllm.Field(())})
        adapter = pllm.model.Adapter("scale", (pllm.model.Projection("q_proj", 0),), factors=("w",), operator=coupled)

    with pytest.raises(testing.ContractError, match=r"row locality.*q_proj"):
        testing.check(CoupledProjection(), model_config)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_request_projection_checks_distinct_slots_and_padding(model_config, dtype):
    def local(h, weight):
        return h * weight.sqrt() if weight.is_floating_point() else h + weight

    def initialize(fields, generator):
        fields["w_0"].fill_(4 if dtype.is_floating_point else 0)

    class RequestProjection(pllm.Workload):
        scale = pllm.RequestState({"w": pllm.Field((), dtype)}, key_fields=("route",), init=pllm.Computed(initialize))
        adapter = pllm.model.Adapter("scale", (pllm.model.Projection("q_proj", 0),), factors=("w",), operator=local)

    from pllm.execution.parameter_projection import projection_read

    def misrouted(hidden, slots, *args, **kwargs):
        return projection_read(hidden, slots.flip((0,)), *args, **kwargs)

    workload = RequestProjection()
    assert "custom projection operator math / CPU schedules" in testing.check(workload, model_config).passed
    with (
        patch("pllm.testing_contracts.projection_read", misrouted),
        pytest.raises(testing.ContractError, match="distinct state keys / padding"),
    ):
        testing.check(workload, model_config)


def test_request_projection_with_binary_integer_selector(model_config):
    def select(h, w):
        return torch.stack((h, -h)).index_select(0, w.reshape(1)).squeeze(0)

    class BinaryProjection(pllm.Workload):
        selector = pllm.RequestState({"w": pllm.Field((), torch.int64)}, key_fields=("route",))
        adapter = pllm.model.Adapter("selector", (pllm.model.Projection("q_proj", 0),), factors=("w",), operator=select)

    assert "custom projection operator math / CPU schedules" in testing.check(BinaryProjection(), model_config).passed


def test_immediate_chunk_readouts_require_prefix_causality(model_config):
    class NoncausalOverlay(pllm.Workload):
        fast = pllm.RequestState({"w": pllm.Field(lambda inputs, outputs: (outputs, inputs))})

        @pllm.train_in_forward(
            state="fast", weight="w", targets=(pllm.model.Projection("q_proj", 0),), visibility="exact", chunk=3
        )
        def update(self, w=pllm.parameter("fast", "w"), x=pllm.operand("input")):
            return w, x.sum().expand_as(x)

    class NoncausalResidual(pllm.Workload):
        fast = pllm.RequestState({"w": (8,)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="fast", chunk=4)
        def mix(self, x, y, w=pllm.parameter("fast", "w")):
            return torch.cat((x[:1], x[2:3], x[2:])), w + y.sum(0)

    for workload in (NoncausalOverlay(), NoncausalResidual()):
        with pytest.raises(testing.ContractError, match=r"prefix causality.*future rows"):
            testing.check(workload, model_config)
