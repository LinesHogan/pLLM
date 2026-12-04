"""CPU regressions at opaque op, graph admission, and verification boundaries."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import pllm
from pllm.backends.vllm import custom_forward
from pllm.backends.vllm.custom_forward_attention import FlashAttentionImpl, validate_attention_resources
from pllm.execution.causal_batch import CausalModel, LMHead
from pllm.execution.torch_private import measure
from pllm.testing_contracts import ContractError
from pllm.workloads.dola import DoLaWorkload
from tools.ai_eval.reference import DoLa


@pytest.mark.parametrize("workload", (DoLaWorkload(), DoLa()))
def test_dola_rejects_identical_candidate_with_underflowed_mass(workload):
    logits = torch.tensor(
        [[[2.0, 1.0, -1000.0, -torch.inf], [0.0, 3.0, -900.0, -torch.inf], [2.0, 1.0, -1000.0, -torch.inf]]]
    )
    delta = workload.contrast(logits)
    expected = logits[:, -1].log_softmax(-1) - logits[:, 1].log_softmax(-1)
    torch.testing.assert_close((logits[:, -1] + delta)[:, :2], expected[:, :2])
    assert torch.isneginf(delta[:, 2:]).all()


@pytest.mark.parametrize("soft_cap", (None, 2.0))
def test_single_token_and_ignored_label_gradients(soft_cap):
    features = torch.randn(2, 2, 3, requires_grad=True)
    head = LMHead(torch.randn(7, 3), 7, 1.0, soft_cap)
    model = CausalModel(SimpleNamespace(head=head, hidden=lambda ids, mask, factors: features[:, : ids.shape[1]]), None)
    tokens = torch.ones((2, 2), dtype=torch.long)
    empty = model.token_logprobs(tokens[:, :1], tokens[:, :1])
    assert empty.shape == (2, 0)
    empty.sum().backward()
    assert features.grad.count_nonzero() == 0
    tokens[0, 1] = 99
    probs = model.token_logprobs(tokens, tokens, ignore_index=99)
    probs.sum().backward()
    assert probs[0].item() == 0 and features.grad[0].count_nonzero() == 0
    assert features.grad[1].count_nonzero() > 0


def test_opaque_vocab_scratch_is_budgeted():
    h = torch.empty(512, 4, device="meta", requires_grad=True)
    head = LMHead(torch.empty(160000, 4, device="meta", dtype=torch.float32), 152000, 1.0)
    labels = torch.empty(512, dtype=torch.long, device="meta")

    def forward():
        return head.label_logprobs(h, labels, -100)

    assert measure(forward).workspace >= 256 * 152000 * 4
    assert measure(lambda: torch.autograd.grad(forward().sum(), h)).workspace >= 256 * 152000 * 4


@pytest.mark.parametrize("setting", ("logits_soft_cap", "alibi_slopes", "sinks"))
def test_peek_admission_rejects_unsupported_attention_math(setting):
    impl = object.__new__(FlashAttentionImpl)
    impl.vllm_flash_attn_version, impl.sliding_window = 2, (-1, -1)
    impl.logits_soft_cap, impl.alibi_slopes, impl.sinks = 0.0, None, None
    setattr(impl, setting, 1.0)
    attn = SimpleNamespace(
        impl=impl,
        layer_name="layer",
        kv_cache_dtype="auto",
        kv_sharing_target_layer_name=None,
        num_kv_heads=1,
        head_size=4,
    )
    with pytest.raises(ValueError, match="peek attention"):
        validate_attention_resources((attn,), hidden_size=4, peek_layers={0})
    validate_attention_resources((attn,), hidden_size=4, peek_layers=set())


def test_overbudget_graph_requires_new_capture_on_retry(monkeypatch):
    owner = object.__new__(custom_forward.VllmCustomForward)
    owner.captures, owner.attentions, owner.pool, owner.resident_bytes = {}, (), None, 10
    wave_type = custom_forward.ProgramWave

    def wave(*args):
        instance = object.__new__(wave_type)
        instance.custom_forward, instance.seed, instance.position = owner, torch.zeros(1), Mock()
        instance.attention, instance.adaptive, instance.stage = Mock(), None, Mock()
        return instance

    monkeypatch.setattr(custom_forward, "ProgramWave", wave)
    monkeypatch.setattr(custom_forward, "get_tp_group", lambda: Mock(graph_capture=lambda _: nullcontext()))
    monkeypatch.setattr(custom_forward, "override_forward_context", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: None)
    capture = Mock(return_value=(Mock(), torch.ones(1), 11))
    monkeypatch.setattr(custom_forward, "capture_graph", capture)
    for _ in range(2):
        with pytest.raises(ValueError, match="11 bytes"):
            owner._stage_wave((0,), (True, (), False))
        assert not owner.captures
    assert capture.call_count == 2


def test_feed_workload_propagates_probe_failure(monkeypatch):
    import pllm.testing_gpu as checks

    monkeypatch.setattr(checks, "explain", Mock())
    monkeypatch.setattr(pllm, "make_llm", lambda *args, **kwargs: nullcontext(None))
    monkeypatch.setattr(checks, "check_probe", Mock(side_effect=ContractError(("probe mismatch",))))
    workload = Mock()
    workload.backend_requirements.return_value = SimpleNamespace(sample_limit=None, feeds=True)
    with pytest.raises(ContractError, match="probe mismatch"):
        checks._workload_checks(workload, pllm.ModelConfig("unused"))


@pytest.mark.parametrize("fail", (True, False))
def test_dense_attention_releases_read_after_apply(fail):
    from pllm.backends.vllm.custom_attention import AttentionHook, FlashAttentionMetadata

    reads = []

    def apply(layer, query, kv, read, output):
        assert read.kv is kv
        reads.append(read)
        if fail:
            raise ValueError("failed read")

    owner = SimpleNamespace(program=SimpleNamespace(layouts=()), apply=apply)
    hook = AttentionHook(owner, 1.0, 0)
    meta = Mock(
        spec=FlashAttentionMetadata,
        use_cascade=False,
        causal=True,
        max_dcp_context_kv_len=None,
        num_actual_tokens=1,
        block_table=torch.zeros(1, 1),
        seq_lens=torch.ones(1),
        query_start_loc=torch.tensor([0, 1]),
    )
    q = torch.ones(1, 1, 2)
    with pytest.raises(ValueError, match="failed read") if fail else nullcontext():
        hook.forward(None, q, None, None, torch.ones(1, 1, 1, 4), meta, q.clone())
    assert reads[0].kv is None


def test_checker_timeout_has_isolated_child_environment(monkeypatch):
    import os
    import subprocess

    import pllm.testing_gpu as checks

    before = os.environ.copy()

    def timeout(command, *, env, timeout, **kwargs):
        assert env["VLLM_BATCH_INVARIANT"] == "1" and os.environ == before
        assert 0 < timeout <= 1800
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(checks.subprocess, "run", timeout)
    with pytest.raises(ContractError, match="timed out"):
        checks.check_on_gpu(
            pllm.Workload(), pllm.ModelConfig("unused", multiprocessing=False, kv_cache_memory_bytes=4096)
        )


@pytest.mark.parametrize("published,count", ((False, 1), (True, 0)))
def test_sequence_check_needs_real_update(published, count):
    import pllm.testing_gpu as checks

    handle = Mock()
    execution = handle.runner.require_session.return_value.deployment.execution
    execution.directory.select.return_value.refs = (SimpleNamespace(version_id=int(published)),)
    execution.diagnostics.return_value.update_count = count
    ids = torch.tensor([[1, 2]])
    with pytest.raises(ContractError, match="no optimizer update"):
        checks._sequence_update(handle, checks.CausalTrainBatch(ids, ids))


def test_empty_sequence_snapshots_fail(monkeypatch):
    import pllm.testing_gpu as checks

    monkeypatch.setattr(checks, "_sequence_trial", lambda *args: ())
    with pytest.raises(ContractError, match="no optimizer state"):
        checks._sequence_permutation(pllm.Workload(), pllm.ModelConfig("unused"))


def test_vanilla_comparison_loads_shared_layers(monkeypatch):
    import pllm.testing_gpu as checks
    from pllm.workloads.concertina import ConcertinaConfig, ConcertinaWorkload

    engine = Mock(return_value=(None, None))
    monkeypatch.setattr(checks, "vllm_engine", engine)
    monkeypatch.setattr(checks, "explain", lambda *args: SimpleNamespace(eager_reason="eager"))
    monkeypatch.setattr(checks, "VllmLlm", lambda *args, **kwargs: nullcontext(None))
    with checks.plain_model(ConcertinaWorkload(ConcertinaConfig(4)), pllm.ModelConfig("unused")):
        options = engine.call_args.args[1]
        assert options["model_loader_extra_config"]["shared_layer_groups"] == ((0, 1), (2, 3))
