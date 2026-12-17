"""Wrapper configuration, exact runtime binding, and the multimodal workload boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.minicpmo import MiniCPMO2_6, MiniCPMO4_5
from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniThinkerForConditionalGeneration
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

import pllm
from pllm import testing
from pllm.backends.vllm import compat, model_shape
from pllm.backends.vllm.admission import admit_architecture_requirements
from pllm.backends.vllm.architecture import Qwen2Backbone, admit_architecture, bind_model
from pllm.backends.vllm.model_shape import ModelShape
from pllm.backends.vllm.runtime import VllmLlm, common_engine_kwargs, validate_prompt
from pllm.contracts.kv_layout import KVLayout
from pllm.contracts.parameter_overlay import Projection
from pllm.execution.compile_facts import BackendRequirements

OMNI = Qwen2_5OmniThinkerForConditionalGeneration.__name__


def _module(cls):
    instance = nn.Module.__new__(cls)
    nn.Module.__init__(instance)
    return instance


def _config(monkeypatch, architecture, version):
    text = dict(
        hidden_size=8,
        num_hidden_layers=2,
        vocab_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
    )
    hf = SimpleNamespace(**text, to_dict=lambda: text)
    outer = {"hidden_size": 90} if version is None else {"version": version}
    config = SimpleNamespace(
        hf_text_config=hf,
        hf_config=SimpleNamespace(to_dict=lambda: outer),
        architectures=[architecture],
        dtype=torch.bfloat16,
        quantization=None,
        head_dtype=None,
    )
    monkeypatch.setattr(model_shape, "VllmModelConfig", lambda **kwargs: config)
    monkeypatch.setattr(
        model_shape.ModelRegistry,
        "inspect_model_cls",
        lambda *_: (SimpleNamespace(architecture=architecture), architecture),
    )
    monkeypatch.setattr(model_shape, "get_tensor_model_parallel_world_size", lambda: 1)
    return hf


@pytest.mark.parametrize(
    "cls,architecture,attr,inner_cls,version",
    [
        (Qwen2_5OmniThinkerForConditionalGeneration, OMNI, "language_model", Qwen2Backbone, None),
        (MiniCPMO2_6, "MiniCPMO", "llm", Qwen2Backbone, "2.6"),
        (MiniCPMO4_5, "MiniCPMO", "llm", Qwen3ForCausalLM, "4.5"),
        (MiniCPMO2_6, "MiniCPMO", "llm", Qwen2Backbone, (2, 6)),
        (MiniCPMO4_5, "MiniCPMO", "llm", Qwen3ForCausalLM, (4, 5)),
        *(
            [
                (Qwen2_5OmniThinkerForConditionalGeneration, OMNI, "language_model", Qwen3ForCausalLM, None),
                (MiniCPMO2_6, "MiniCPMO", "llm", Qwen3ForCausalLM, "2.6"),
            ]
            if compat.VLLM_035
            else []
        ),
    ],
)
def test_config_and_loaded_wrapper_match(monkeypatch, cls, architecture, attr, inner_cls, version):
    config = _config(monkeypatch, architecture, version)
    wrapper, inner = _module(cls), _module(inner_cls)
    inner.config = config
    inner.model = SimpleNamespace(
        layers=[
            SimpleNamespace(input_layernorm=nn.Identity(), post_attention_layernorm=nn.Identity()) for _ in range(2)
        ],
        norm=nn.Identity(),
    )
    with torch.device("meta"):
        inner.lm_head = ParallelLMHead(32, 8, params_dtype=torch.bfloat16, disable_tp=True)
    inner.logits_processor = Mock(
        spec=LogitsProcessor, logits_as_input=False, scale=1.0, head_dtype=None, soft_cap=None
    )
    wrapper.add_module(attr, inner)
    decoder = bind_model(wrapper)
    assert decoder.model is inner and decoder.compute_logits == inner.compute_logits
    assert decoder.is_multimodal_wrapper and decoder.wrapper_class is cls
    assert cls.__name__ in decoder.identity and inner_cls.__name__ in decoder.identity
    assert len(decoder.norms) == 5
    if architecture == OMNI:
        assert decoder.dense_attention_model("attention", (KVLayout(-1),)) is inner
    else:
        with pytest.raises(ValueError, match="read-only"):
            decoder.dense_attention_model("attention", (KVLayout(-1),))
    with pytest.raises(ValueError, match="read-only"):
        decoder.kv_writable("layout")
    with pytest.raises(ValueError, match="read-only"):
        decoder.dense_attention_model("attention", (KVLayout(0, sink=True),))
    assert decoder.read_only == admit_architecture(architecture) == admit_architecture(cls.__name__)
    planned = ModelShape.of_config(pllm.ModelConfig("fixture"))
    assert planned.hidden_size == 8 and planned.architecture == architecture
    assert ModelShape.of_model(decoder, (), torch.bfloat16) == planned
    wrapper.add_module(attr, _module(Qwen2Backbone) if cls is MiniCPMO4_5 else nn.Identity())
    with pytest.raises(ValueError, match=inner_cls.__name__):
        bind_model(wrapper)


@pytest.mark.parametrize("version", [None, 2.6, "2.6.1", "4", "4.6", [2, 6], (2, 6, 0)])
def test_minicpmo_requires_exact_version(monkeypatch, version):
    _config(monkeypatch, "MiniCPMO", version)
    with pytest.raises(ValueError, match="explicit version"):
        ModelShape.of_config(pllm.ModelConfig("fixture"))


class _RouteProbe(pllm.Workload):
    memory = pllm.RequestState({"bias": (4,)}, key_fields=("route",), optimizer=pllm.AdamW(lr=0.01))

    @pllm.decision
    def scores(self, x=pllm.residual(0, after="attention"), y=pllm.residual(0), h=pllm.final_hidden()):
        return (x + y + h)[:, :4].float()

    @pllm.train(state="memory")
    def train(self, h=pllm.final_hidden(), b=pllm.parameter("memory", "bias")):
        return (h[:, :4] - b).square().mean(1)


@pytest.mark.parametrize("architecture", [OMNI, "MiniCPMO"])
def test_allowed_taps_decision_and_post_forward_route_training(monkeypatch, architecture):
    _config(monkeypatch, architecture, "2.6")
    config = pllm.ModelConfig("fixture", max_model_len=16, max_num_seqs=2, max_num_batched_tokens=16)
    report = pllm.explain(_RouteProbe(), config)
    assert report.model.architecture == architecture and report.decision.name == "scores"
    assert len(report.taps) == 3
    assert testing.check(_RouteProbe(), config).passed


@pytest.mark.parametrize(
    "req,feature",
    [
        (BackendRequirements(parameter_targets=(Projection("q_proj", 0),)), "parameter overlays"),
        (BackendRequirements(activation_layers=(0,)), "ActivationPatch"),
        (BackendRequirements(custom_forward=True), "custom_forward"),
        (BackendRequirements(custom_residual=True), "custom_residual"),
        (BackendRequirements(kv_layouts=(KVLayout(0, keep="window", window=16),)), "KVLayout"),
        (BackendRequirements(position_states=(("position", 1.0),)), "PositionState"),
        (BackendRequirements(trains_in_forward=True), "train_in_forward"),
        (BackendRequirements(causal_training=True), "causal training"),
        (BackendRequirements(shared_layer_groups=((0, 1),)), "SharedLayers"),
    ],
)
def test_wrapper_rejects_model_rewrites(req, feature):
    combined = BackendRequirements.combine((BackendRequirements(), req))
    admit_architecture_requirements("Qwen3ForCausalLM", combined)
    for arch in (OMNI, "MiniCPMO", "MiniCPMO4_5", "MiniCPMO2_6"):
        with pytest.raises(ValueError, match=feature):
            admit_architecture_requirements(arch, combined)


def test_multimodal_engine_options():
    defaults = common_engine_kwargs(pllm.ModelConfig("fixture"), cuda_graphs=True)
    options = dict(limit_mm_per_prompt={"video": 0, "audio": 2}, mm_processor_kwargs={"use_audio_in_video": False})
    explicit = common_engine_kwargs(pllm.ModelConfig("fixture", **options), cuda_graphs=True)
    assert explicit == {**defaults, **options}
    assert defaults.keys().isdisjoint(options)
    for limits in ({"": 1}, {"image": True}, {"image": -1}, {1: 0}, {"audio": 2.5}):
        with pytest.raises(ValueError, match="limit_mm_per_prompt"):
            pllm.ModelConfig("fixture", limit_mm_per_prompt=limits)
    with pytest.raises(ValueError, match="limit_mm_per_prompt"):
        pllm.ModelConfig("fixture", limit_mm_per_prompt=[])
    with pytest.raises(ValueError, match="mm_processor_kwargs"):
        pllm.ModelConfig("fixture", mm_processor_kwargs={" ": 1})


@pytest.mark.parametrize("media", [np.arange(8), torch.arange(8)])
def test_prompt_indices_never_test_array_truth(media):
    handle = Mock(spec=VllmLlm, next_prompt_index=7)
    prompt = {"prompt": "image", "multi_modal_data": {"image": media}}
    other = {"prompt": "image", "multi_modal_data": {"image": media + 1}}
    assert VllmLlm.resolve_prompt_indices(handle, [prompt, other], None) == (7, 8)
    assert VllmLlm.resolve_prompt_indices(handle, [prompt, prompt], (2, 2)) == (2, 2)
    with pytest.raises(ValueError, match="one prompt identity"):
        VllmLlm.resolve_prompt_indices(handle, [prompt, other], (2, 2))
    for bad in ("", {}, {"prompt": ""}, {"prompt_token_ids": []}, {"prompt_embeds": torch.empty(0, 8)}):
        with pytest.raises(ValueError, match="non-empty"):
            validate_prompt(bad)
    validate_prompt({"prompt_embeds": torch.ones(2, 8)})


def test_reflected_forward_training_cannot_bypass_wrapper_admission():
    from test.workloads.test_composition import InForward

    requirements = InForward().backend_requirements()
    assert requirements.trains_in_forward
    with pytest.raises(ValueError, match="train_in_forward"):
        admit_architecture_requirements(OMNI, requirements)


def test_single_mapping_generation_is_one_prompt(monkeypatch):
    from vllm import SamplingParams

    prompt = {"prompt_token_ids": [7, 8], "multi_modal_data": {"audio": np.ones(16)}}
    engine = Mock()
    handle = VllmLlm(engine)
    params = SamplingParams()
    handle.generate(prompt, params)
    engine.generate.assert_called_once_with(prompt, params, use_tqdm=False)
    run = Mock(return_value=SimpleNamespace(outputs=[], n=1, completion_input=Mock()))
    monkeypatch.setattr(VllmLlm, "_generate", run)
    handle.generate_completions(prompt, params, group_id="group")
    (submitted,) = run.call_args.args[0]
    assert submitted is prompt
