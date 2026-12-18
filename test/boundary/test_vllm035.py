"""CPU contracts for vLLM's Transformers backend and manager-owned KV layouts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from pllm.backends.vllm import compat
from pllm.backends.vllm.architecture import bind_model
from pllm.backends.vllm.hidden_taps import HiddenTapAnnouncement, HiddenTaps
from pllm.backends.vllm.kv_layout import layout_capacity
from pllm.backends.vllm.model_shape import ModelShape
from pllm.backends.vllm.model_sites import ModelSites
from pllm.backends.vllm.parameter_overlay import _StaticProjectionGroup, inspect_parameter_targets
from pllm.config import ModelConfig
from pllm.contracts.hidden_locator import HiddenPhase, HiddenSite
from pllm.contracts.kv_layout import KVLayout
from pllm.contracts.parameter_overlay import ParameterOverlayOperator, Projection
from pllm.contracts.semantic_graph import HiddenInputSource
from pllm.execution.parameter_projection import ProjectionOp

pytestmark = pytest.mark.skipif(not compat.VLLM_035, reason="vLLM 0.35 backend")


def _wrapped(body, cls=None):
    from vllm.model_executor.models.transformers import TransformersForCausalLM

    model = nn.Module.__new__(cls or TransformersForCausalLM)
    nn.Module.__init__(model)
    model.model = body
    model.config = body.config
    model.lm_head = nn.Linear(8, 32)
    return model


def _qwen():
    from transformers import Qwen2Config, Qwen2Model

    config = Qwen2Config(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
        vocab_size=32,
    )
    return _wrapped(Qwen2Model(config).eval())


def test_transformers_taps_and_patch_capture_distinct_packed_rows():
    model = _qwen()
    decoder = bind_model(model)
    assert decoder.architecture == "Qwen2ForCausalLM"
    inputs = tuple(
        HiddenInputSource(-1, site, HiddenPhase.ALL)
        for site in (
            HiddenSite.ATTENTION_RESIDUAL,
            HiddenSite.BLOCK_OUTPUT,
            HiddenSite.RESIDUAL,
            HiddenSite.MODEL_OUTPUT,
        )
    )
    layouts = HiddenTapAnnouncement(inputs, max_num_batched_tokens=3).resolve_model(model)
    cpu = torch.device("cpu")
    pools = {layout.tap: layout.create_pool(cpu) for layout in layouts}
    taps = HiddenTaps(model, layouts, pools, cpu)
    for tap in taps.taps.values():
        tap.static[1].copy_(torch.tensor([[2, 0, 1], [0, 1, 2]]))
    ids = torch.tensor([[1, 2, 3]])
    expected = model.model(input_ids=ids, use_cache=False).last_hidden_state
    rows = {layout.site: pools[layout.tap].dense_pool(0)[:3] for layout in layouts}
    stream = rows[HiddenSite.ATTENTION_RESIDUAL] + rows[HiddenSite.BLOCK_OUTPUT]
    torch.testing.assert_close(rows[HiddenSite.RESIDUAL], stream)
    torch.testing.assert_close(rows[HiddenSite.MODEL_OUTPUT], expected[0, [2, 0, 1]])
    delta = torch.arange(3.0)[:, None]
    activation = Mock(bindings=(SimpleNamespace(layer=0, resource="direction"),))
    activation.patch.return_value = lambda value: value + delta
    arena = SimpleNamespace(pools={}, plan=SimpleNamespace(schedule=SimpleNamespace(tasks=())))
    sites = ModelSites(decoder, (), taps, activation, 3, 1, arena)
    model.model(input_ids=ids, use_cache=False)
    torch.testing.assert_close(rows[HiddenSite.RESIDUAL], stream + delta[[2, 0, 1]])
    sites.close()
    torch.testing.assert_close(model.model(input_ids=ids, use_cache=False).last_hidden_state, expected)


def test_transformers_fused_projection_slices_and_admission(monkeypatch):
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.linear import QKVParallelLinear

    model = _qwen()
    decoder = bind_model(model)
    attention = model.model.layers[0].self_attn
    with pytest.raises(ValueError, match="fused qkv_proj"):
        decoder.projection(Projection("q_proj", 0))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    attention.qkv_proj = QKVParallelLinear(8, 4, 2, 1, disable_tp=True, return_bias=False, params_dtype=torch.float32)
    targets = tuple(Projection(name, 0) for name in ("q_proj", "k_proj", "v_proj"))
    assert [decoder.projection(target)[1:3] for target in targets] == [(0, 8), (8, 4), (12, 4)]
    assert len(inspect_parameter_targets(decoder, targets, torch.float32)) == 3
    # Exercise a real tensor-only vLLM projection with one static V adapter.
    projection = attention.qkv_proj
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    reader = SimpleNamespace(
        pools=[torch.ones(1, 4, 8)],
        offset=12,
        width=4,
        binding=SimpleNamespace(scale=0.5),
        op=ProjectionOp(ParameterOverlayOperator.DENSE_ADD),
    )
    group = _StaticProjectionGroup(projection, (reader,), torch.device("cpu"))
    hidden = torch.arange(24.0).view(1, 3, 8)
    try:
        output = projection(hidden)
        assert output.shape == (1, 3, 16) and not output[..., :12].any()
        torch.testing.assert_close(output[..., 12:], hidden.sum(-1, keepdim=True).expand(-1, -1, 4) / 2)
    finally:
        group.close()
    assert not projection(hidden).any()
    with pytest.raises(ValueError, match="two-stream"):
        decoder.replay_model()
    model.model = nn.Identity()
    with pytest.raises(ValueError, match="Unsupported Transformers decoder"):
        bind_model(model)


def test_native_capacity_and_sink_policy():
    from vllm.v1.core.single_type_kv_cache_manager import RSWAManager

    from pllm.backends.vllm.kv_layout import sink_config

    shape = ModelShape("Qwen2ForCausalLM", 8, 3, 32, 64, (), kv_heads=1, head_dim=4)
    config = ModelConfig("test", max_model_len=513, max_num_seqs=1, max_num_batched_tokens=32, dtype="bfloat16")
    layouts = (KVLayout(1, "window", 65), KVLayout(2, "window", 65, sink=True))
    full, window, sink = layout_capacity(shape, config, layouts)
    assert full.block_size == window.block_size == sink.block_size == 64
    assert (full.blocks, window.blocks, sink.blocks) == (9, 3, 9)
    layer = sink_config(
        SimpleNamespace(num_kv_heads=1, head_size=4, kv_cache_torch_dtype=torch.bfloat16),
        65,
        SimpleNamespace(cache_config=SimpleNamespace(block_size=64)),
    )
    assert layer.manager_cls is RSWAManager and layer.manager_config.params.rswa_window == 65
    assert layer.spec.page_size_bytes == sink.block_bytes == 1024


def test_window_metadata_constructs_with_vllm_fields():
    from pllm.backends.vllm.flashinfer_attention import WindowMetadata

    kwargs = {field.name: None for field in WindowMetadata.__dataclass_fields__.values() if field.name != "flash"}
    flash = SimpleNamespace(tag="window")
    metadata = WindowMetadata(**kwargs, flash=flash)
    assert metadata.flash is flash


def test_transformers_causal_training_matches_hf_forward_and_gradient():
    from pllm.backends.vllm.training import _transformers_hidden

    model = _qwen()
    body = model.model
    tokens = torch.tensor([[2, 4, 8], [9, 3, 1]])
    expected = body(input_ids=tokens, use_cache=False).last_hidden_state
    embedding = body.embed_tokens.weight
    gradient = torch.autograd.grad(expected.sum(), embedding)[0]

    # Match vLLM's packed operands while keeping the original HF model as the oracle.
    layer = body.layers[0]
    attn, mlp = layer.self_attn, layer.mlp
    attn.attn = SimpleNamespace(num_heads=2, num_kv_heads=1, head_size=4, sliding_window=None)
    attn.qkv_proj = (attn.q_proj, attn.k_proj, attn.v_proj)
    mlp.gate_up_proj = (mlp.gate_proj, mlp.up_proj)
    for norm in (layer.input_layernorm, layer.post_attention_layernorm, body.norm):
        norm.variance_size_override = None

    def project(projection, hidden):
        if isinstance(projection, tuple):
            return torch.cat([part(hidden) for part in projection], -1)
        return projection(hidden)

    actual = _transformers_hidden(model, tokens, torch.arange(3).expand_as(tokens), None, project)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), embedding)[0], gradient, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "architecture", ("Qwen2ForCausalLM", "LlamaForCausalLM", "Phi3ForCausalLM", "Qwen2MoeForCausalLM")
)
def test_single_stream_admission(architecture):
    from pllm.backends.vllm.admission import admit_architecture_requirements
    from pllm.execution.compile_facts import BackendRequirements

    admit_architecture_requirements(
        architecture, BackendRequirements(activation_layers=(0,), parameter_targets=(Projection("q_proj", 0),))
    )
    for requirements in (
        BackendRequirements(custom_forward=True),
        BackendRequirements(custom_residual=True),
        BackendRequirements(position_states=(("counter", 1.0),)),
    ):
        with pytest.raises(ValueError, match="two-stream"):
            admit_architecture_requirements(architecture, requirements)


@pytest.mark.parametrize("family", ["qwen2", "llama", "phi3", "qwen2_moe"])
def test_registry_and_loaded_decoder_agree(tmp_path, family):
    from transformers import AutoConfig, AutoModel
    from vllm.model_executor.models.transformers import TransformersForCausalLM, TransformersMoEForCausalLM

    architecture = {
        "qwen2": "Qwen2ForCausalLM",
        "llama": "LlamaForCausalLM",
        "phi3": "Phi3ForCausalLM",
        "qwen2_moe": "Qwen2MoeForCausalLM",
    }[family]
    config = AutoConfig.for_model(
        family,
        architectures=[architecture],
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
        vocab_size=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config.save_pretrained(tmp_path)
    planned = ModelShape.of_config(ModelConfig(str(tmp_path), max_model_len=32))
    cls = TransformersMoEForCausalLM if family == "qwen2_moe" else TransformersForCausalLM
    with torch.device("meta"):
        model = _wrapped(AutoModel.from_config(config), cls)
    decoder = bind_model(model)
    assert decoder.architecture == planned.architecture == architecture
    with pytest.raises(ValueError, match="two-stream"):
        decoder.replay_model("a PositionState")
