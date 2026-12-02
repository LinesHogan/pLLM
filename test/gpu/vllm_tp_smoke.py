"""J1/J2 on two GPUs: TP token parity, transport, admission and replicated state determinism.

Run explicitly with pytest; all new multi-GPU evidence lives in this file. Worker
callbacks observe final state through vLLM's existing callable collective_rpc.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite

import pytest
import torch
from vllm import RequestOutput, SamplingParams

import pllm
from pllm.backends.vllm import compat
from pllm.config import ExecutionOptions, ModelConfig
from pllm.contracts.feedback import RetryAction
from pllm.execution.ptts.state_refs import StateRefs
from pllm.workloads.dummy import DummyConfig, DummyWorkload
from pllm.workloads.esamp import ESampConfig, ESampWorkload
from pllm.workloads.prefill_adapters import PrefillAdaptersWorkload
from pllm.workloads.reward_head import RewardHeadConfig, RewardHeadWorkload, majority_vote
from pllm.workloads.tlm import TLMConfig, TLMWorkload
from pllm.workloads.video import VideoWorkload

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not compat.VLLM_TP_CAPABLE, reason="needs two GPUs and vLLM >= 0.32"
)
PROMPTS = [
    "The sky is",
    "Water freezes at",
    "The sea is",
    "One plus two is",
    "Paris is",
    "A tree has",
    "The moon is",
    "Hello",
]
_FINAL = []
_EXPORTS = []


class ExportingDummy(DummyWorkload):
    def on_export(self, event):
        from test.gpu.vllm_tp_smoke import _EXPORTS

        _EXPORTS.append(event.invocation_id)


@dataclass(frozen=True)
class StatefulLookaheadResidual(pllm.Workload):
    """Multi-state custom residual with a prefill chunk rule and lookahead auxiliary producer."""

    scale: float = 1e-3
    memory = pllm.RequestState({"carry": lambda d: (d.hidden_size,)}, dtype=torch.float32)
    memory_late = pllm.RequestState({"carry": lambda d: (d.hidden_size,)}, dtype=torch.float32)

    @pllm.on_layer(layers=(4, 8), offset=-2)
    def route(self, x: torch.Tensor = pllm.residual()) -> torch.Tensor:
        return x.float().sigmoid()

    @pllm.custom_residual(site="mlp", layers=(4,), state="memory")
    def early(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        carry: torch.Tensor = pllm.parameter("memory", "carry"),
        route: torch.Tensor = pllm.result("route"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        next_carry = 0.9 * carry + 0.1 * route.squeeze(0)
        delta = (self.scale * next_carry).to(x.dtype)
        return x + y + delta, {"carry": next_carry}

    @early.chunk_rule(chunk=4)
    def early_chunk(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        carry: torch.Tensor = pllm.parameter("memory", "carry"),
        route: torch.Tensor = pllm.result("route"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        current = carry
        outputs = []
        for idx in range(len(x)):
            current = 0.9 * current + 0.1 * route[idx]
            outputs.append(x[idx : idx + 1] + y[idx : idx + 1] + (self.scale * current).to(x.dtype))
        return torch.cat(outputs), {"carry": current}

    @pllm.custom_residual(site="mlp", layers=(8,), state="memory_late")
    def late(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        carry: torch.Tensor = pllm.parameter("memory_late", "carry"),
        route: torch.Tensor = pllm.result("route"),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        next_carry = 0.95 * carry + 0.05 * route.squeeze(0)
        delta = (self.scale * next_carry).to(x.dtype)
        return x + y + delta, {"carry": next_carry}


def _exports(worker):
    from test.gpu.vllm_tp_smoke import _EXPORTS

    worker.workload_runner.require_session().trace.drain()
    return _EXPORTS


def config(graphs=True, lag=1):
    return ModelConfig(
        "Qwen/Qwen2.5-0.5B-Instruct",
        tensor_parallel_size=2,
        max_model_len=128,
        max_num_seqs=8,
        max_num_batched_tokens=128,
        gpu_memory_utilization=0.35,
        seed=7,
        cuda_graphs=graphs,
        execution=ExecutionOptions(publish_lag=lag, cuda_graph_pool_budget_bytes=32 << 20),
    )


def _digest(arena, refs):
    pin = arena.pin_exact(refs, torch.cuda.current_stream(arena.device))
    try:
        return [
            tuple(sha256(field.cpu().numpy().tobytes()).hexdigest() for field in arena.snapshot(pin, ref))
            for ref in refs
        ]
    finally:
        arena.wait_release(arena.release_pin(pin))


def _record_retirement(worker):
    from test.gpu.vllm_tp_smoke import _FINAL, _digest

    _FINAL.clear()
    arena = worker.workload_runner.require_session().deployment.execution.arena
    retire = arena.retire

    def record(refs):
        _FINAL.extend(_digest(arena, refs))
        return retire(refs)

    arena.retire = record


def _final(worker):
    from test.gpu.vllm_tp_smoke import _FINAL

    return _FINAL


def _head(worker):
    execution = worker.workload_runner.require_session().deployment.execution
    refs = execution.directory.latest_refs(())
    return _digest(execution.arena, StateRefs.of(refs))


def tokens(outputs):
    return tuple(tuple(output.outputs[0].token_ids) for output in outputs)


@pytest.mark.parametrize("graphs", [False, True])
def test_j1_tokens(graphs):
    settings = config(graphs)
    sampling = [SamplingParams(max_tokens=64, temperature=t, seed=7, ignore_eos=True) for t in (0.0, 0.8)]
    plain_handle = pllm.make_llm(replace(settings, execution=ExecutionOptions()))
    plain = plain_handle.require_llm()
    try:
        expected = []
        for params in sampling:
            # Match pllm's all-prompts admission barrier; MP EngineCore otherwise runs during enqueue.
            plain.sleep(level=0, mode="keep")
            plain.enqueue(PROMPTS, params, use_tqdm=False)
            plain.wake_up(tags=["scheduling"])
            expected.append(tokens(plain.wait_for_completion(RequestOutput, use_tqdm=False)))
    finally:
        plain_handle.close()
    for workload in (
        ExportingDummy(DummyConfig(export_every_n_steps=1)),
        ESampWorkload(ESampConfig(rank=4)),
    ):
        with pllm.make_llm(settings, workload=workload) as handle:
            actual = [tokens(handle.generate(PROMPTS, params)) for params in sampling]
            differences = [
                (arm, row, next((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b))
                for arm, (got_arm, want_arm) in enumerate(zip(actual, expected))
                for row, (got, want) in enumerate(zip(got_arm, want_arm))
                if got != want
            ]
            assert not differences, (type(workload).__name__, differences)
            counters = handle.diagnostics()
            assert counters.active_states == counters.inference_pins == 0
            assert len(handle.trace_snapshots()) == 2
            if isinstance(workload, ExportingDummy):
                exports = handle.require_llm().collective_rpc(_exports)
                assert len(exports[0]) == len(set(exports[0])) == 126  # Two runs of 63 decode steps.
                assert exports[1] == []
            print(
                f"J1 graphs={graphs} workload={type(workload).__name__}: greedy/seeded 8x64 bitwise parity; {counters}",
                flush=True,
            )


def test_j1_admission():
    for name in ("pipeline_parallel_size", "data_parallel_size"):
        with pytest.raises(ValueError, match=name + "=1"):
            pllm.make_llm(replace(config(), **{name: 2}), workload=DummyWorkload())
    with pytest.raises(ValueError, match="causal_model.*tensor_parallel_size=1"):
        pllm.make_llm(config(), workload=TLMWorkload(TLMConfig()))
    assert pllm.explain(VideoWorkload(), config()).model.hidden_size > 0
    with pytest.raises(ValueError, match="not shard-local.*other ranks"):
        pllm.explain(PrefillAdaptersWorkload(), config())


def test_j1_reward_head(monkeypatch):
    from pllm.host import WeightedRowBatch

    # Only the test digest callback crosses EngineCore via pickle; production commands remain JSON.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    settings = replace(
        config(), multiprocessing=True, execution=ExecutionOptions(max_host_training_rows=8, publish_lag=0)
    )
    with pllm.make_llm(settings, workload=RewardHeadWorkload(RewardHeadConfig(rank=4))) as handle:

        def feedback(completed):
            reward = majority_vote(completed, RewardHeadConfig(rank=4))
            # Known targets ensure the transport/training check does not depend on boxed-answer quality.
            batch = WeightedRowBatch(completed.hidden, torch.ones(8), torch.ones(8))
            handle.generate(PROMPTS, SamplingParams(max_tokens=2, temperature=0), batch=batch)
            return replace(
                reward,
                retry_controls=tuple(
                    replace(control, action=RetryAction.RETRY, retry_after_update=False)
                    for control in reward.retry_controls
                ),
            )

        rounds = list(
            handle.generate_feedback(
                PROMPTS,
                SamplingParams(max_tokens=4, temperature=0),
                feedback=feedback,
                group_id="tp",
                max_rounds=2,
            )
        )
        assert len(rounds) == 2
        assert all(torch.isfinite(batch.hidden).all() and batch.hidden.abs().sum() > 0 for batch, _ in rounds)
        assert handle.diagnostics().update_count == 2
        digests = handle.require_llm().collective_rpc(_head)
        assert digests[0] == digests[1]
        print(f"J1 reward head: two feedback rounds, two updates, equal head fields {digests[0]}", flush=True)


@pytest.mark.parametrize("lag", [0, 1])
def test_j2(lag):
    expected = None
    for run in range(2):
        with pllm.make_llm(
            config(lag=lag), workload=ESampWorkload(ESampConfig(rank=4, intervention_beta=0.2))
        ) as handle:
            llm = handle.require_llm()
            llm.collective_rpc(_record_retirement)
            output = handle.generate(PROMPTS, SamplingParams(max_tokens=64, temperature=0.8, seed=7, ignore_eos=True))
            counters = handle.diagnostics()
            digests = llm.collective_rpc(_final)
            assert len(digests[0]) == 8 and all(len(fields) > 1 for fields in digests[0])
            assert digests[0] == digests[1], ("rank divergence", lag, run, digests)
            observed = (tokens(output), digests[0], counters.loss_count, counters.update_count)
            if expected is not None:
                assert observed == expected, ("run divergence", lag, observed, expected)
            expected = observed
            print(
                f"J2 lag={lag} run={run}: rank-equal final fields {digests[0]}; updates={counters.update_count}",
                flush=True,
            )


class Steering(pllm.Workload):
    """Activation steering (CAA): add an imported vector to layer 12's MLP output on decode rows."""

    steer: pllm.InstanceState = pllm.InstanceState(
        {"vector": pllm.Field(lambda width, _: (width,))}, init=pllm.Imported()
    )
    patch: pllm.model.ActivationPatch = pllm.model.ActivationPatch("steer", layers=(12,), operator="add", decode=True)


class Observe(pllm.Workload):
    @pllm.export(max_cols=1)
    def mean(self, h: torch.Tensor = pllm.hidden(0)) -> torch.Tensor:
        return h.mean(-1, keepdim=True)


def _greedy(settings, workload, batch=None):
    sampling = SamplingParams(max_tokens=24, temperature=0.0, ignore_eos=True, logprobs=0)
    with pllm.make_llm(settings, workload=workload) as llm:
        outputs = llm.generate(PROMPTS, sampling, batch=batch, use_tqdm=False)
    return [
        (
            tuple(o.outputs[0].token_ids),
            tuple(s[t].logprob for t, s in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)),
        )
        for o in outputs
    ]


def test_activation_patch_steers_replicated_streams():
    """ActivationPatch runs in ModelSites' norm hooks after the MLP all-reduce: a zero vector is the model bitwise, and
    a steering vector moves TP=2 exactly as far as TP=1 (an edit applied per rank before the reduce would double)."""
    settings = config(graphs=False)
    vector = torch.randn(896, generator=torch.Generator().manual_seed(3)) * 4
    assert _greedy(settings, Steering(), pllm.io.StateImport((torch.zeros(896),))) == _greedy(settings, Observe())
    steered = _greedy(settings, Steering(), pllm.io.StateImport((vector,)))
    single = _greedy(replace(settings, tensor_parallel_size=1), Steering(), pllm.io.StateImport((vector,)))
    assert steered != _greedy(settings, Observe())
    agreeing, gap = 0, 0.0
    for (tokens, logprobs), (reference, expected) in zip(steered, single, strict=True):
        for token, other, value, target in zip(tokens, reference, logprobs, expected):
            if token != other:
                break
            agreeing, gap = agreeing + 1, max(gap, abs(value - target))
    print(f"TP=2 steering vs TP=1: {agreeing}/{24 * len(PROMPTS)} leading tokens agree, logprob gap {gap:.4f}")
    # TP=1 and TP=2 reduce in different orders (bf16 logprobs differ by ~0.2); a doubled edit diverges the tokens.
    assert agreeing >= 0.75 * 24 * len(PROMPTS) and gap < 0.5


class EarlyExit(pllm.Workload):
    """Exercise empty, full and compact active slices with replicated hidden decisions."""

    @pllm.custom_forward(tokens="decode")
    def forward(self, layers):
        middle = layers.layer_count // 2
        hidden = layers(stop=middle)[middle - 1]
        active = (hidden.float().square().mean(-1, keepdim=True) > 0) & (layers.position % 4 < 2)
        return layers(middle, hidden=hidden, active=active)[-1]

    @pllm.export(max_cols=1)
    def readout(self, hidden=pllm.residual(22)):
        return hidden.float().mean(-1, keepdim=True)


_ROUTE = []
_SAMPLES = []


def _record_routes(worker, forced=()):
    from vllm.forward_context import get_forward_context

    from test.gpu.vllm_tp_smoke import _ROUTE, _SAMPLES

    _ROUTE.clear()
    _SAMPLES.clear()
    runner = worker.workload_runner
    primitive = runner.require_session().custom_forward
    forward = primitive.model.forward
    sample = runner.sampler._sample_random

    def record(*args, **kwargs):
        output = forward(*args, **kwargs)
        context = get_forward_context()
        pages = tuple(
            layer.kv_cache.view(-1, output.shape[-1])[
                context.slot_mapping[layer.layer_name] // primitive.allocation
            ].cpu()
            for layer in primitive.position_layers
        )
        _ROUTE.append((output.cpu(), primitive.observations.cpu(), pages))
        return output

    def sampled(*args, **kwargs):
        result = sample(*args, **kwargs)
        natural, logits = result
        target = torch.tensor(forced[len(_SAMPLES)], device=natural.device, dtype=natural.dtype) if forced else natural
        maximum = logits.amax(-1)
        natural_score = logits.gather(1, natural.reshape(-1, 1)).flatten()
        assert torch.equal(natural_score, maximum)
        chosen = logits.gather(1, target.reshape(-1, 1)).flatten()
        regret = maximum - chosen
        _SAMPLES.append((natural.cpu().tolist(), chosen.cpu().tolist(), regret.cpu().tolist()))
        _ROUTE.append(natural.cpu())
        # A shared token history distinguishes TP rounding from an autoregressive cascade.
        natural.copy_(target)
        return result

    primitive.model.forward = record
    runner.sampler._sample_random = sampled


def _route_digest(worker):
    from test.gpu.vllm_tp_smoke import _ROUTE

    def digest(value):
        if isinstance(value, torch.Tensor):
            return sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
        return tuple(digest(item) for item in value)

    return digest(_ROUTE)


def _route_samples(worker):
    from test.gpu.vllm_tp_smoke import _SAMPLES

    return _SAMPLES


def _native_steps(worker, enabled):
    from test.gpu.native_replay import NativeSteps

    if enabled:
        NativeSteps.begin_native_steps(worker)
    else:
        NativeSteps.end_native_steps(worker)


_ROUTE_PROMPTS = ["Continue the alphabet: A, B, C,", "One plus one is", "Water is"]


def _route_generation(settings, workload, forced, native):
    with pllm.make_llm(settings, workload=workload) as handle:
        llm = handle.require_llm()
        if native:
            llm.collective_rpc(_native_steps, args=(True,))
        try:
            llm.collective_rpc(_record_routes, args=(forced,))
            output = handle.generate(
                _ROUTE_PROMPTS, SamplingParams(max_tokens=16, temperature=0, ignore_eos=True), use_tqdm=False
            )
            digests = llm.collective_rpc(_route_digest)
            assert len(digests) == settings.tensor_parallel_size and digests[0]
            assert all(item == digests[0] for item in digests)
            ranks = llm.collective_rpc(_route_samples)
            assert len(ranks) == settings.tensor_parallel_size
            samples = [_checked_route_samples(rank) for rank in ranks]
            assert len(output) == len(_ROUTE_PROMPTS) and all(len(row) == 16 for row in tokens(output))
            handle.diagnostics()
            return tokens(output), digests[0], samples
        finally:
            if native:
                llm.collective_rpc(_native_steps, args=(False,))


def _checked_route_samples(samples):
    assert len(samples) == 16
    steps = []
    for natural, chosen, regret in samples:
        ids = torch.tensor(natural, dtype=torch.int64)
        scores = torch.tensor(chosen, dtype=torch.float32)
        regrets = torch.tensor(regret, dtype=torch.float32)
        assert ids.shape == scores.shape == regrets.shape == (len(_ROUTE_PROMPTS),)
        assert torch.isfinite(scores).all() and torch.isfinite(regrets).all()
        steps.append((ids, scores, regrets))
    return tuple(torch.stack(field) for field in zip(*steps, strict=True))


@pytest.mark.parametrize("graphs", [False, "auto"])
@pytest.mark.parametrize("route", ["step_loop", "recirculation", "early_exit"])
def test_j5_routes(route, graphs, monkeypatch):
    """Compare TP choices on shared histories, with strict rank/run/native equality.

    BF16 GEMMs/reduction order change across TP sizes. Allow 0.5 logit for
    recirculation/exit and 1.0 for the repeatedly fed-back StepLoop carry over
    sixteen steps. Teacher forcing avoids changes to later token inputs. The
    independent native StepLoop oracle must match every carry, norm and KV bit.
    """
    from pllm.workloads.recirculation import RecirculationWorkload
    from pllm.workloads.step_loop import StepLoopWorkload

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    workloads = {"step_loop": StepLoopWorkload(), "recirculation": RecirculationWorkload(), "early_exit": EarlyExit()}
    settings = replace(config(graphs=graphs), execution=ExecutionOptions(cuda_graph_pool_budget_bytes=256 << 20))
    reference = repeated = None
    forced = reference_scores = ()
    tolerance = 1.0 if route == "step_loop" else 0.5
    for tp in (1, 2, 2):
        observed, digest, samples = _route_generation(
            replace(settings, tensor_parallel_size=tp), workloads[route], forced, route == "step_loop"
        )
        if tp == 1:
            reference = observed
            choices, reference_scores, regrets = samples[0]
            assert torch.count_nonzero(regrets) == 0
            forced = choices.tolist()
            continue
        assert observed == reference
        for natural, scores, regrets in samples:
            assert scores.shape == reference_scores.shape
            regret = regrets.max().item()
            score_error = (scores - reference_scores).abs().max().item()
            assert regret <= tolerance and score_error <= tolerance, (route, graphs, regret, score_error)
            for field, first_rank in zip((natural, scores, regrets), samples[0], strict=True):
                assert torch.equal(field, first_rank)
        natural, scores, regrets = samples[0]
        agreeing = (natural == choices).sum().item()
        if repeated is not None:
            assert (observed, digest) == repeated
        repeated = observed, digest
        print(
            f"J5 {route} graphs={graphs}: {agreeing}/{16 * len(_ROUTE_PROMPTS)} natural TP=1/2 tokens agree; "
            f"max greedy regret={regret:.6f}, selected-logit error={score_error:.6f} (bound {tolerance}); "
            "ranks/runs bitwise equal",
            flush=True,
        )


_M4_FIELDS = []
_M4_RETIRE = None


def _m4_instrument(worker):
    from test.gpu import vllm_tp_smoke as test

    runner = worker.workload_runner
    session = runner.require_session()
    execution = session.deployment.execution
    session.driver.check_host_syncs()
    test._M4_FIELDS.clear()
    retire = execution.arena.retire
    test._M4_RETIRE = retire

    def record(refs):
        if not test._M4_FIELDS:
            selected = refs[:1]
            pin = execution.arena.pin_exact(selected, torch.cuda.current_stream())
            try:
                test._M4_FIELDS.extend(
                    tuple(
                        field.cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
                        for field in execution.arena.snapshot(pin, ref)
                    )
                    for ref in selected
                )
            finally:
                execution.arena.wait_release(execution.arena.release_pin(pin))
        return retire(refs)

    execution.arena.retire = record


def _m4_fields(worker):
    from test.gpu.vllm_tp_smoke import _M4_FIELDS, _M4_RETIRE

    session = worker.workload_runner.require_session()
    assert session.driver.steady_steps >= 8
    session.deployment.execution.arena.retire = _M4_RETIRE
    return _M4_FIELDS


def _m4_rounding_unit(values):
    scale = values.abs().max().bfloat16()
    return (torch.nextafter(scale, torch.full_like(scale, float("inf"))).float() - scale.float()).item()


def _projection_reference(kind, fields, row):
    from pllm.contracts.parameter_overlay import ParameterOverlayOperator
    from pllm.execution.parameter_projection import parameter_correction

    operator = (
        ParameterOverlayOperator.LOW_RANK_ADD if kind.startswith("low_rank") else ParameterOverlayOperator.DENSE_ADD
    )
    inputs, outputs = fields[0].shape[-1], fields[-1].shape[0]
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn(8, inputs, generator=generator).bfloat16().cuda()
    weight = (0.02 * torch.randn(outputs, inputs, generator=generator)).bfloat16().cuda()
    fields = tuple(value.cuda() for value in fields)
    base_truth = hidden.double() @ weight.double().T
    truth = base_truth + parameter_correction(hidden.double(), tuple(value.double() for value in fields), operator)
    dtype = torch.float32 if kind.endswith("train") and kind != "dense_sgd_train" else torch.bfloat16
    partials, bases = [], []
    sharded_index = int(operator is ParameterOverlayOperator.LOW_RANK_ADD and not row)
    axis = -1 if row else 0
    for rank in range(2):
        x = hidden.chunk(2, -1)[rank].contiguous() if row else hidden
        w = weight.chunk(2, axis)[rank].contiguous()
        base = x @ w.T
        weights = [
            value.chunk(2, axis)[rank] if index == sharded_index else value for index, value in enumerate(fields)
        ]
        weights = tuple(value.to(dtype).unsqueeze(0).expand(len(x), *value.shape).contiguous() for value in weights)
        delta = parameter_correction(x.to(dtype)[:, None], weights, operator, batched=True)[:, 0]
        bases.append(base.float())
        partials.append(base.float() + delta.float())
    native = sum(bases) if row else torch.cat(bases, -1)
    adapted = sum(partials) if row else torch.cat(partials, -1)
    native_error = native.bfloat16().double() - base_truth
    error = adapted.bfloat16().double() - truth
    native_rms = native_error.square().mean().sqrt().item()
    # Column overlays retain TP1's base-output rounding before adding the delta.
    # Compare to that same reader, so TP2 cannot add error beyond its current arithmetic.
    weights = tuple(value.to(dtype).unsqueeze(0).expand(len(hidden), *value.shape).contiguous() for value in fields)
    delta = parameter_correction(hidden.to(dtype)[:, None], weights, operator, batched=True)[:, 0]
    tp1 = ((hidden @ weight.T).float() + delta.float()).bfloat16().double()
    reference_error = native_error if row else tp1 - truth
    reference_rms = reference_error.square().mean().sqrt().item()
    rms = error.square().mean().sqrt().item()
    assert rms <= 1.05 * reference_rms
    assert error.abs().max() <= reference_error.abs().max() + _m4_rounding_unit(truth)
    print(
        f"TP row={row} {kind} FP64 projection: native RMS={native_rms:.6g}, "
        f"reference RMS={reference_rms:.6g}, adapter RMS={rms:.6g}",
        flush=True,
    )


def _m4_scores(output):
    return torch.tensor(
        [
            [step[token].logprob for token, step in zip(row.outputs[0].token_ids, row.outputs[0].logprobs)]
            for row in output
        ]
    )


def _m4_params():
    # Raw logprobs precede this mask, retaining the unmodified model distribution.
    return SamplingParams(max_tokens=16, temperature=0, ignore_eos=True, logprobs=1, allowed_token_ids=[42])


@pytest.fixture(scope="module")
def m4_reference():
    scores = []
    for tp in (1, 2):
        settings = replace(config(), tensor_parallel_size=tp, multiprocessing=True)
        with pllm.make_llm(settings) as handle:
            plain = handle.require_llm()
            plain.sleep(level=0, mode="keep")
            plain.enqueue(PROMPTS, _m4_params(), use_tqdm=False)
            plain.wake_up(tags=["scheduling"])
            scores.append(_m4_scores(plain.wait_for_completion(RequestOutput, use_tqdm=False)))
    error = (scores[1] - scores[0]).abs()
    print(f"M4 plain vLLM TP logprob max_abs={error.max():.6g}, RMS={error.square().mean().sqrt():.6g}", flush=True)
    return error


@pytest.mark.parametrize(
    "kind", ["dense", "low_rank", "dense_train", "low_rank_train", "dense_chunk_train", "dense_sgd_train"]
)
@pytest.mark.parametrize("targets", [("down_proj",), ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")])
def test_tp_projection(kind, targets, monkeypatch, m4_reference):
    from time import perf_counter

    from test.tp_overlays import (
        DenseChunkTraining,
        DenseGradientTraining,
        DenseTraining,
        LowRankTraining,
        ProjectionAdapter,
    )

    if kind == "dense_sgd_train" and targets == ("down_proj",):
        pytest.skip("a down reconstruction gradient needs the global row output")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    workload = {
        "dense": ProjectionAdapter(),
        "low_rank": ProjectionAdapter("low_rank"),
        "dense_train": DenseTraining(),
        "low_rank_train": LowRankTraining(),
        "dense_chunk_train": DenseChunkTraining(),
        "dense_sgd_train": DenseGradientTraining(),
    }[kind]
    workload = replace(workload, targets=tuple(pllm.model.Projection(name, 0) for name in targets))
    row = targets == ("down_proj",)
    sharded_index = int(kind.startswith("low_rank") and not row)
    arity = 2 if kind.startswith("low_rank") else 1
    observed = []
    initials = []
    controls = []
    rates = []
    params = _m4_params()
    for tp in (1, 2):
        settings = replace(
            config(),
            tensor_parallel_size=tp,
            multiprocessing=True,
            execution=ExecutionOptions(cuda_graph_pool_budget_bytes=256 << 20),
        )
        if kind == "dense_sgd_train":
            # Decode-only training uses eager prefill and its native norm kernels.
            # A zero delta keeps that path in the unadapted TP rounding reference.
            with pllm.make_llm(settings, workload=replace(workload, scale=0.0)) as control:
                controls.append(_m4_scores(control.generate(PROMPTS, params)))
        report = pllm.explain(workload, settings)
        with pllm.make_llm(settings, workload=workload) as handle:
            llm = handle.require_llm()
            llm.collective_rpc(_m4_instrument)
            output = handle.generate(PROMPTS, params)
            fields = llm.collective_rpc(_m4_fields)
            # Field snapshots are explicit diagnostics, outside the measured generation.
            started = perf_counter()
            handle.generate(PROMPTS, SamplingParams(max_tokens=64, temperature=0, ignore_eos=True))
            rates.append(8 * 64 / (perf_counter() - started))
            diagnostics = handle.diagnostics()
            assert diagnostics.active_states == 0
            if kind.endswith("train"):
                assert diagnostics.update_count > 0
        roots = []
        initial_norms = []
        for snapshot in range(1):
            values = []
            stride = len(report.states[0].fields) // len(targets)
            for index, spec in enumerate(report.states[0].fields):
                if index % stride >= arity:
                    continue
                parts = [
                    torch.frombuffer(bytearray(rank[snapshot][index]), dtype=spec.dtype.torch)
                    .reshape(spec.shape)
                    .float()
                    for rank in fields
                ]
                sharded = index % stride == sharded_index
                value = torch.cat(parts, dim=-1 if row else 0) if sharded else parts[0]
                if not sharded:
                    assert all(torch.equal(parts[0], part) for part in parts[1:])
                if kind == "dense_sgd_train":
                    norms = [
                        torch.frombuffer(bytearray(rank[snapshot][index + 1]), dtype=torch.float64) for rank in fields
                    ]
                    assert all(torch.equal(norms[0], norm) for norm in norms[1:])
                    rows = torch.stack((value[0], value[len(value) // 2])).double()
                    assert ((rows.square().sum(-1) - norms[0]).abs() > 1e-14).all()
                    initial_norms.append(norms[0])
                values.append(value)
            roots.append(values)
        initials.append(initial_norms)
        observed.append((tokens(output), roots, _m4_scores(output)))
    assert observed[0][0] == observed[1][0]
    assert all(torch.equal(a, b) for a, b in zip(*initials))
    if controls:
        m4_reference = (controls[1] - controls[0]).abs()
        print(f"Decode-only native TP logprob max_abs={m4_reference.max():.6g}", flush=True)
    # Both model paths round their added deltas before later layers amplify them.
    # Bound RMS drift and allow one output ULP per path; the FP64 oracle checks each projection more tightly.
    rounding = max(_m4_rounding_unit(result[2]) for result in observed)
    error = (observed[1][2] - observed[0][2]).abs()
    assert error.square().mean().sqrt() <= m4_reference.square().mean().sqrt() + rounding
    torch.testing.assert_close(observed[1][2], observed[0][2], rtol=0, atol=m4_reference.max().item() + 2 * rounding)
    for index in range(len(targets)):
        _projection_reference(kind, observed[0][1][0][index * arity : (index + 1) * arity], row)
    for whole, sharded in zip(observed[0][1], observed[1][1]):
        for index, (value, reference) in enumerate(zip(sharded, whole)):
            torch.testing.assert_close(
                value, reference, rtol=0, atol=1e-6 if kind.endswith("train") and index % arity == sharded_index else 0
            )
    print(
        f"TP {targets} {kind}: TP1={rates[0]:.1f} TP2={rates[1]:.1f} tok/s; "
        f"logprob max_abs={(observed[1][2] - observed[0][2]).abs().max():.6g}; "
        f"field max_abs={max((a - b).abs().max().item() for x, y in zip(observed[1][1], observed[0][1]) for a, b in zip(x, y)):.6g}; "
        "zero host syncs",
        flush=True,
    )


def _record_all_carries(worker):
    from test.gpu.vllm_tp_smoke import _FINAL

    _FINAL.clear()
    session = worker.workload_runner.require_session()
    arena = session.deployment.execution.arena
    retire = arena.retire
    complete = session.complete_forward
    expected = {}
    producers = {source.producer.target_layer: buffer for source, buffer in session.model_sites.result_values.items()}
    assert producers.keys() == {4, 8}

    def capture_producers():
        step = session.driver.step
        if step is None or step.forward_done:
            return complete()
        # The stable producer buffers contain this forward's results after graph replay.
        rows = step.rows.row_batch.rows
        for layer, resource, retain, add in ((4, "memory", 0.9, 0.1), (8, "memory_late", 0.95, 0.05)):
            routes = producers[layer][: len(rows)].cpu()
            for row, route in zip(rows, routes, strict=True):
                ref = step.context.selection.ref_for(row.identity, resource)
                key = ref.layout_id, ref.lineage_id
                carry = expected.get(key)
                expected[key] = add * route if carry is None else retain * carry + add * route
        return complete()

    session.complete_forward = capture_producers

    def record(refs):
        pin = arena.pin_exact(refs, torch.cuda.current_stream(arena.device))
        try:
            for ref in sorted(refs, key=lambda item: (item.layout_id, item.lineage_id)):
                (carry,) = arena.snapshot(pin, ref)
                oracle = expected.pop((ref.layout_id, ref.lineage_id))
                assert oracle.abs().max() > 0
                carry = carry.cpu()
                torch.testing.assert_close(carry, oracle, atol=1e-6, rtol=1e-6)
                _FINAL.append((int(ref.layout_id), int(ref.lineage_id), carry.numpy().tobytes()))
        finally:
            arena.wait_release(arena.release_pin(pin))
        return retire(refs)

    arena.retire = record


def _greedy_margins(outputs):
    assert len(outputs) == len(PROMPTS)
    rows = []
    for output in outputs:
        (row,) = output.outputs
        assert len(row.token_ids) == len(row.logprobs) == 32
        steps = []
        for token, candidates in zip(row.token_ids, row.logprobs, strict=True):
            scores = sorted((item.logprob for item in candidates.values()), reverse=True)
            assert len(scores) >= 2 and all(isfinite(score) for score in scores)
            assert candidates[token].logprob == scores[0]
            steps.append((token, scores[0] - scores[1]))
        rows.append(steps)
    return rows


def test_tp_stateful_residual_and_lookahead(monkeypatch, m4_reference):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    workload = StatefulLookaheadResidual()
    params = _m4_params()
    greedy = SamplingParams(max_tokens=32, temperature=0.0, seed=7, ignore_eos=True, logprobs=2)
    observed = []
    for tp in (1, 2):
        settings = replace(
            config(),
            tensor_parallel_size=tp,
            multiprocessing=True,
            execution=ExecutionOptions(cuda_graph_pool_budget_bytes=256 << 20),
        )
        with pllm.make_llm(settings, workload=workload) as handle:
            llm = handle.require_llm()
            llm.collective_rpc(_record_all_carries)
            output = handle.generate(PROMPTS, params)
            carries = llm.collective_rpc(_final)
            greedy_out = handle.generate(PROMPTS, greedy)
            diagnostics = handle.diagnostics()
            assert diagnostics.active_states == diagnostics.inference_pins == 0
            assert len(carries) == tp
            assert all(rank == carries[0] for rank in carries[1:])
        by_layout: dict[int, dict[int, torch.Tensor]] = {}
        snapshots = carries[0]
        keys = {(layout_id, lineage_id) for layout_id, lineage_id, _ in snapshots}
        assert len(snapshots) == len(keys) == 2 * len(PROMPTS)
        for layout_id, lineage_id, carry in snapshots:
            by_layout.setdefault(layout_id, {})[lineage_id] = torch.frombuffer(bytearray(carry), dtype=torch.float32)
        # Both `memory` and `memory_late` resources must be captured for all prompts.
        assert len(by_layout) == 2 and all(len(items) == len(PROMPTS) for items in by_layout.values())
        observed.append((tokens(output), _m4_scores(output), _greedy_margins(greedy_out), by_layout))
    assert observed[0][0] == observed[1][0]
    rounding = max(_m4_rounding_unit(result[1]) for result in observed)
    error = (observed[1][1] - observed[0][1]).abs()
    assert error.square().mean().sqrt() <= m4_reference.square().mean().sqrt() + rounding
    allowance = m4_reference.max().item() + 2 * rounding
    torch.testing.assert_close(observed[1][1], observed[0][1], rtol=0, atol=allowance)
    stable = shared = 0
    for reference, parallel in zip(observed[0][2], observed[1][2], strict=True):
        for (token, margin), (other, _) in zip(reference, parallel, strict=True):
            shared += 1
            if margin > allowance:
                assert token == other, (token, other, margin, allowance)
                stable += 1
            if token != other:
                break
    assert stable > 0
    max_carry_diff = 0.0
    for layout_id in sorted(observed[0][3]):
        assert set(observed[0][3][layout_id]) == set(observed[1][3][layout_id])
        for lineage_id in sorted(observed[0][3][layout_id]):
            c1, c2 = observed[0][3][layout_id][lineage_id], observed[1][3][layout_id][lineage_id]
            max_carry_diff = max(max_carry_diff, (c1 - c2).abs().max().item())
            torch.testing.assert_close(c2, c1, rtol=0, atol=5e-2)
    print(
        f"TP stateful residual + lookahead: forced tokens agree, each greedy choice maximizes its own scores; "
        f"TP1/2 agree on all {stable} above-margin choices across {shared} shared-history steps; "
        f"logprob max_abs={error.max():.6g}, RMS={error.square().mean().sqrt():.6g}; "
        f"both carries match their producer recurrences ({len(PROMPTS)} requests), TP1/2 max_abs={max_carry_diff:.6g}; "
        "replicated state bitwise identical across TP ranks",
        flush=True,
    )
