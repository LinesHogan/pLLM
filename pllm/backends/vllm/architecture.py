"""Decoder structure, projection slices and residual boundaries shared by the vLLM runners."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeAlias, overload

import torch
from torch import Tensor, nn
from torch.nn import Parameter
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
from vllm.model_executor.kernels.linear.scaled_mm.marlin import MarlinFP8ScaledMMLinearKernel
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import LinearBase, QKVParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQLinearMethod, AutoAWQMarlinLinearMethod
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a16_fp8 import (
    CompressedTensorsW8A16Fp8,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (
    CompressedTensorsWNA16,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import get_and_maybe_dequant_weights
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod, VocabParallelEmbedding
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV3ForCausalLM,
)
from vllm.model_executor.models.gemma2 import Gemma2DecoderLayer, Gemma2ForCausalLM
from vllm.model_executor.models.gemma3 import Gemma3DecoderLayer, Gemma3ForCausalLM
from vllm.model_executor.models.glm4 import Glm4DecoderLayer, Glm4ForCausalLM
from vllm.model_executor.models.gpt_oss import GptOssForCausalLM
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.model_executor.models.mistral import MistralDecoderLayer, MistralForCausalLM
from vllm.model_executor.models.mixtral import MixtralDecoderLayer, MixtralForCausalLM
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
from vllm.model_executor.models.qwen3_moe import (
    Qwen3MoeForCausalLM,
    Qwen3MoeSparseMoeBlock,
)
from vllm.scalar_type import scalar_types

from pllm.backends.vllm import compat
from pllm.backends.vllm.marlin import dequantize
from pllm.contracts.hidden_locator import HiddenLayerKind, HiddenSite
from pllm.contracts.kv_layout import KVLayout, read_only_layouts
from pllm.contracts.packed_hidden import PackedHiddenResourceBinding
from pllm.contracts.parameter_overlay import Projection

# Importing vLLM's qwen3_next (and qwen3_5, which builds on it) initializes CUDA, which the frontend
# process of a multiprocess engine must not do; the worker-side methods below import them where used.
if TYPE_CHECKING:
    if compat.VLLM_035:
        from vllm.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
    else:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

_CommonDense = LlamaForCausalLM | Qwen3ForCausalLM | Glm4ForCausalLM | Gemma2ForCausalLM | Gemma3ForCausalLM
_CommonLayer = (
    LlamaDecoderLayer
    | MistralDecoderLayer
    | Qwen3DecoderLayer
    | Glm4DecoderLayer
    | Gemma2DecoderLayer
    | Gemma3DecoderLayer
)

if compat.VLLM_035:
    from vllm.model_executor.models.transformers import TransformersForCausalLM, TransformersMoEForCausalLM

    TransformersLM = TransformersForCausalLM | TransformersMoEForCausalLM
    Qwen2Backbone = TransformersForCausalLM
    DenseLayer = _CommonLayer
    NativeKvLM = _CommonDense | MixtralForCausalLM | Qwen3MoeForCausalLM
    KvLM = NativeKvLM | TransformersLM
else:
    from vllm.model_executor.models.phi3 import Phi3ForCausalLM
    from vllm.model_executor.models.qwen2 import Qwen2DecoderLayer, Qwen2ForCausalLM
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeForCausalLM, Qwen2MoeSparseMoeBlock

    Qwen2Backbone = Qwen2ForCausalLM
    DenseLayer = _CommonLayer | Qwen2DecoderLayer
    NativeKvLM = _CommonDense | Qwen2ForCausalLM | MixtralForCausalLM | Qwen2MoeForCausalLM | Qwen3MoeForCausalLM
    KvLM = NativeKvLM

WritableLM: TypeAlias = "KvLM | Qwen3_5ForCausalLM | Qwen3_5MoeForCausalLM"
CausalLM: TypeAlias = "WritableLM | DeepseekV2ForCausalLM | GptOssForCausalLM"
Logits = Callable[[Tensor], Tensor | None]
Norm: TypeAlias = "RMSNorm | GemmaRMSNorm"


class DecoderBody(Protocol):
    """vLLM's compilation control on the inner decoder, including HF PreTrainedModel."""

    do_not_compile: bool


class NormForward(Protocol):
    """A norm's forward: normalize, or with the previous sublayer's output add it into the residual stream first."""

    @overload
    def __call__(self, x: Tensor, residual: None = None) -> Tensor: ...
    @overload
    def __call__(self, x: Tensor, residual: Tensor) -> tuple[Tensor, Tensor]: ...


LinearOutput = Tensor | tuple[Tensor, Parameter | None]
MlpForward = Callable[[Tensor], Tensor]


def frozen_weight(projection: LinearBase) -> Tensor:
    """Borrow dense storage or dequantize one transient [output, input] operand.

    Marlin A16 weights have a direct tile inverse. Other layouts keep vLLM's
    dequantizer, including its native FP8 scale application and identity fallback.
    """
    method = projection.quant_method
    if isinstance(method, AutoAWQLinearMethod):
        return ops.awq_dequantize(
            projection.get_parameter("qweight"),
            projection.get_parameter("scales"),
            projection.get_parameter("qzeros"),
            0,
            0,
            0,
        ).T.to(projection.params_dtype)
    kernel = None
    if isinstance(method, (AutoGPTQLinearMethod, AutoAWQMarlinLinearMethod)):
        kernel = method.kernel
    elif isinstance(method, (Fp8LinearMethod, Fp8PerTensorOnlineLinearMethod)):
        kernel = method.fp8_linear
    elif isinstance(method, CompressedTensorsLinearMethod):
        scheme = projection.scheme
        if isinstance(scheme, CompressedTensorsWNA16):
            kernel = scheme.kernel
        elif isinstance(scheme, CompressedTensorsW8A16Fp8):
            kernel = scheme.linear_kernel
    shape = (projection.input_size_per_partition, projection.output_size_per_partition)
    if projection.params_dtype == torch.bfloat16:
        if isinstance(kernel, MarlinLinearKernel) and kernel.config.act_type == torch.bfloat16:
            # Older vLLM releases also admit activation-order GPTQ; their permuted K axis uses vLLM's inverse.
            if not compat.marlin_has_g_idx(kernel):
                assert kernel.w_zp_name is not None
                return dequantize(
                    projection.get_parameter(kernel.w_q_name),
                    projection.get_parameter(kernel.w_s_name),
                    projection.get_parameter(kernel.w_zp_name) if kernel.config.zero_points else None,
                    shape,
                    kernel.config.weight_type,
                    kernel.config.group_size,
                )
        elif isinstance(kernel, MarlinFP8ScaledMMLinearKernel):
            scales = projection.get_parameter("weight_scale_inv" if kernel.block_quant else "weight_scale")
            weight = projection.get_parameter("weight")
            return dequantize(
                weight,
                scales,
                None,
                shape,
                scalar_types.float8_e4m3fn,
                weight.shape[0] * 16 // scales.shape[0] if kernel.block_quant else -1,
            )
    return get_and_maybe_dequant_weights(projection, projection.params_dtype)


_GUIDANCE_TRANSFORM_REJECTION = "scaled or transformed LM head needs exact dense projection"


def guidance_head_rejection(
    head: VocabParallelEmbedding, scale: float, dtype: torch.dtype | None, soft_cap: float | None = None
) -> str | None:
    """Classify head arithmetic identically for meta-device and loaded-model probes."""
    if not isinstance(head.quant_method, UnquantizedEmbeddingMethod):
        return f"LM-head method {type(head.quant_method).__name__} needs exact dense projection"
    if soft_cap is not None or scale != 1.0 or dtype not in (None, head.weight.dtype):
        return _GUIDANCE_TRANSFORM_REJECTION
    return None


def guidance_rejection(head: VocabParallelEmbedding, processor: torch.nn.Module) -> str | None:
    """Why the loaded head and its processor need dense guidance."""
    if not isinstance(processor, LogitsProcessor) or processor.logits_as_input:
        return _GUIDANCE_TRANSFORM_REJECTION
    return guidance_head_rejection(head, processor.scale, processor.head_dtype, processor.soft_cap)


class Mlp(Protocol):
    """MLP call whose input supplies the down-projection training target."""

    forward: MlpForward


@dataclass(frozen=True, slots=True)
class Decoder:
    """Borrowed model and its logits callable, saved before runner hooks are installed."""

    model: CausalLM
    compute_logits: Logits
    # Why projection overlays and KV-only replay are unavailable on this decoder.
    read_only: str | None
    # The norms between sublayers (see `sublayer_norms`), as their own forwards saved before any tap wraps them.
    norms: tuple[NormForward, ...]
    # Registry family even when several checkpoints share a Transformers implementation.
    architecture: str
    wrapper_class: type[nn.Module] | None = None

    @property
    def is_multimodal_wrapper(self) -> bool:
        return self.wrapper_class is not None

    def writable(self, feature: str) -> WritableLM:
        """The model for `feature`, which rewrites weights or reruns layers; read-only models reject it."""
        if self.read_only is not None:
            raise ValueError(f"{feature} {self.read_only}")
        assert not isinstance(self.model, (DeepseekV2ForCausalLM, GptOssForCausalLM))
        return self.model

    def kv_writable(self, feature: str) -> KvLM:
        """The model for `feature`, which recomputes layer state from KV pages alone."""
        model = self.writable(feature)
        if reason := kv_rejection(type(model).__name__):
            raise ValueError(f"{feature} {reason}")
        assert isinstance(model, KvLM)
        return model

    def dense_attention_model(self, feature: str, layouts: tuple[KVLayout, ...]) -> KvLM:
        """Allow reads on the stock Thinker decoder without granting rewrite access."""
        if (
            self.is_multimodal_wrapper
            and supports_attention_reads(self.architecture, layouts)
            and isinstance(self.model, KvLM)
        ):
            return self.model
        return self.kv_writable(feature)

    def replay_model(self, feature: str = "@pllm.custom_forward") -> NativeKvLM:
        """Two-stream layer replay and PositionState need the native (positions, hidden, residual) interface."""
        model = self.kv_writable(feature)
        if compat.VLLM_035 and isinstance(model, TransformersLM):
            raise ValueError(f"{feature} requires native two-stream decoder layers. Choose Qwen3ForCausalLM")
        return model

    @property
    def identity(self) -> str:
        """Concrete implementation identity for the model probe."""
        cls = type(self.model)
        inner = f"{cls.__module__}.{cls.__qualname__}"
        if single_stream(self.model):
            body = type(self.model.model)
            inner += f":{body.__module__}.{body.__qualname__}"
        wrapper = self.wrapper_class
        return inner if wrapper is None else f"{wrapper.__module__}.{wrapper.__qualname__}:{inner}"

    def projection(self, target: Projection) -> tuple[LinearBase, int, int, Mlp | None]:
        """Resolve the supported projection and its disjoint output slice; reject layouts pLLM cannot slice."""
        from vllm.model_executor.models.qwen3_next import (
            Qwen3NextAttention,
            Qwen3NextDecoderLayer,
            Qwen3NextSparseMoeBlock,
        )

        assert target.layer is not None
        model = self.writable("a parameter overlay")
        layer = model.model.layers[target.layer]
        if target.name in ("gate_proj", "up_proj", "down_proj"):
            if isinstance(layer, MixtralDecoderLayer):
                raise moe_projection_error(target.layer, "MixtralDecoderLayer.block_sparse_moe")
            mlp = layer.mlp
            if not compat.VLLM_035 and isinstance(mlp, Qwen2MoeSparseMoeBlock):
                raise moe_projection_error(target.layer, type(mlp).__name__)
            if isinstance(mlp, (Qwen3MoeSparseMoeBlock, Qwen3NextSparseMoeBlock)):
                raise moe_projection_error(target.layer, type(mlp).__name__)
            if compat.VLLM_035 and isinstance(model, TransformersLM):
                children = dict(mlp.named_children())
                if "experts" in children:
                    raise moe_projection_error(target.layer, type(mlp).__name__)
                if "gate_up_proj" not in children:
                    raise ValueError("MLP overlays require vLLM's fused gate_up_proj. Choose an attention projection")
            if target.name == "down_proj":
                return mlp.down_proj, 0, mlp.down_proj.output_size_per_partition, mlp
            width = mlp.gate_up_proj.output_size_per_partition // 2
            return mlp.gate_up_proj, 0 if target.name == "gate_proj" else width, width, None
        if target.name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if isinstance(layer, Qwen3NextDecoderLayer) and layer.layer_type != "full_attention":
                raise ValueError(
                    f"layer {target.layer} is a Gated DeltaNet layer without q/k/v/o projections; choose a full-attention "
                    "layer (see layer_types in the model config)"
                )
            attention = layer.self_attn
            if target.name == "o_proj":
                return attention.o_proj, 0, attention.o_proj.output_size_per_partition, None
            if single_stream(model) and "qkv_proj" not in dict(attention.named_children()):
                raise ValueError("Attention overlays require vLLM's fused qkv_proj. Choose a model with QKV fusion")
            projection = attention.qkv_proj
            # Prepacked Phi3 projections borrow their local geometry from the attention kernel.
            heads = projection if isinstance(projection, QKVParallelLinear) else attention.attn
            query, kv = heads.num_heads * heads.head_size, heads.num_kv_heads * heads.head_size
            # Gated attention stores qkv_proj rows as [per-head (query, gate) pairs, key, value].
            gated = isinstance(attention, Qwen3NextAttention) and attention.attn_output_gate
            if target.name == "q_proj":
                if gated:
                    raise ValueError(
                        "gated attention interleaves each head's query rows with its output-gate rows; "
                        "overlay the value projection instead"
                    )
                return projection, 0, query, None
            start = query
            if target.name == "v_proj":
                start += kv
            return projection, start, kv, None
        raise ValueError("parameter overlay requires an attention q/k/v/o or dense MLP gate/up/down projection")

    def value_rows(self, layer: int) -> tuple[LinearBase, int, int, int]:
        """A full-attention layer's value slice of its qkv projection and the width of one head."""
        module, start, width, _ = self.projection(Projection("v_proj", layer))
        return module, start, width, self.writable("a value site").model.layers[layer].self_attn.head_dim


# Reviewed invariant for these exact vLLM classes: qkv_proj splits into
# [q_size, kv_size, kv_size], or [2 * q_size, kv_size, kv_size] with the Qwen3.5 output gate. The query
# slice flows only through per-head q_norm (Qwen3 and Qwen3-MoE, or Qwen2 when enabled), RoPE and the
# attention query; it cannot write same-layer K/V. Overlay corrections enter before that split.
# These families share the decoder structure; logits dispatch remains native to each model.
_NATIVE_DENSE = (
    LlamaForCausalLM,
    Qwen3ForCausalLM,
    MistralForCausalLM,
    Glm4ForCausalLM,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
)
_NATIVE_MOE = (MixtralForCausalLM, Qwen3MoeForCausalLM)
DENSE_NAMES = (*(cls.__name__ for cls in _NATIVE_DENSE), "Qwen2ForCausalLM", "Phi3ForCausalLM")
KV_MOE_NAMES = (*(cls.__name__ for cls in _NATIVE_MOE), "Qwen2MoeForCausalLM")


def uses_transformers(architecture: str) -> bool:
    """Registry families implemented by the single-stream Transformers backend."""
    return compat.VLLM_035 and architecture in (
        "Qwen2ForCausalLM",
        "LlamaForCausalLM",
        "Phi3ForCausalLM",
        "Qwen2MoeForCausalLM",
    )


if compat.VLLM_035:
    DENSE_ARCHITECTURES = (*_NATIVE_DENSE, TransformersForCausalLM)
    KV_MOE_ARCHITECTURES = _NATIVE_MOE

    def _transformers_architecture(model: TransformersLM) -> str:
        """The generic vLLM wrapper alone says nothing about residuals or projection layout."""
        from transformers import (
            LlamaModel as HFLlamaModel,
            Phi3Model,
            Qwen2Model as HFQwen2Model,
            Qwen2MoeModel as HFQwen2MoeModel,
        )

        architectures: dict[tuple[type[nn.Module], type[nn.Module]], str] = {
            (TransformersForCausalLM, HFQwen2Model): "Qwen2ForCausalLM",
            (TransformersForCausalLM, HFLlamaModel): "LlamaForCausalLM",
            (TransformersForCausalLM, Phi3Model): "Phi3ForCausalLM",
            (TransformersMoEForCausalLM, HFQwen2MoeModel): "Qwen2MoeForCausalLM",
        }
        architecture = architectures.get((type(model), type(model.model)))
        if architecture is None:
            raise ValueError(
                f"Unsupported Transformers decoder {type(model.model).__name__}. Choose Qwen2, Qwen2MoE, Llama or Phi3"
            )
        return architecture
else:
    DENSE_ARCHITECTURES = (*_NATIVE_DENSE, Qwen2ForCausalLM, Phi3ForCausalLM)
    KV_MOE_ARCHITECTURES = (*_NATIVE_MOE, Qwen2MoeForCausalLM)


def single_stream(model: nn.Module) -> bool:
    """Whether the decoder performs its residual adds outside the norms."""
    return compat.VLLM_035 and isinstance(model, TransformersLM)


_MLA_MOE = "has MLA attention (no separate V projection, a latent KV cache) and per-expert MoE projections"
# Their decoder layers return (fresh block output, residual) and end in model.norm like the dense
# families, so hidden sites and activation patches mean the same; their projections and KV do not.
READ_ONLY_ARCHITECTURES: dict[type[CausalLM], str] = {
    DeepseekV2ForCausalLM: _MLA_MOE,
    DeepseekV3ForCausalLM: _MLA_MOE,
    GptOssForCausalLM: "has sink attention with sliding windows and per-expert MXFP4 MoE projections",
}


_BASE_ARCHITECTURES = (*DENSE_ARCHITECTURES, *KV_MOE_ARCHITECTURES, *READ_ONLY_ARCHITECTURES)
HYBRID_NAMES = ("Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM")


def _architectures() -> tuple[type[CausalLM], ...]:
    # The hybrid imports initialize CUDA; only workers need the concrete classes.
    if compat.VLLM_035:
        from vllm.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
    else:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

    return (*_BASE_ARCHITECTURES, Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM)


@dataclass(frozen=True, slots=True)
class MultimodalWrapperSpec:
    registry_name: str
    inner_attr: str
    backbones: dict[str, tuple[type[Qwen2Backbone | Qwen3ForCausalLM], ...]]


_OMNI = "Qwen2_5OmniThinkerForConditionalGeneration"
_QWEN2_VL = "Qwen2VLForConditionalGeneration"
_QWEN2_5_VL = "Qwen2_5_VLForConditionalGeneration"
_QWEN3_VL = "Qwen3VLForConditionalGeneration"
# 0.35's init_vllm_registered_model also builds nested Qwen2 as native Qwen3 with Qwen2 attention.
_QWEN2_INNER = (Qwen2Backbone, Qwen3ForCausalLM) if compat.VLLM_035 else (Qwen2Backbone,)
MULTIMODAL_WRAPPERS = (
    MultimodalWrapperSpec(_OMNI, "language_model", {_OMNI: _QWEN2_INNER}),
    MultimodalWrapperSpec(_QWEN2_VL, "language_model", {_QWEN2_VL: _QWEN2_INNER}),
    MultimodalWrapperSpec(_QWEN2_5_VL, "language_model", {_QWEN2_5_VL: _QWEN2_INNER}),
    MultimodalWrapperSpec(_QWEN3_VL, "language_model", {_QWEN3_VL: (Qwen3ForCausalLM,)}),
    MultimodalWrapperSpec("MiniCPMO", "llm", {"MiniCPMO2_6": _QWEN2_INNER, "MiniCPMO4_5": (Qwen3ForCausalLM,)}),
)


def multimodal_wrapper(name: str) -> MultimodalWrapperSpec | None:
    return next((spec for spec in MULTIMODAL_WRAPPERS if name == spec.registry_name or name in spec.backbones), None)


def is_multimodal_wrapper(name: str) -> bool:
    return multimodal_wrapper(name) is not None


def supports_attention_reads(name: str, layouts: tuple[KVLayout, ...]) -> bool:
    return name == _OMNI and read_only_layouts(layouts)


def admit_architecture(name: str) -> str | None:
    """Admit a registry-inspected class name without importing CUDA-initializing hybrid modules."""
    if wrapper := multimodal_wrapper(name):
        return f"is unavailable on read-only multimodal wrapper {wrapper.registry_name}. Use decoder taps, sampler stages or post-forward dense state"
    names = (
        *HYBRID_NAMES,
        *DENSE_NAMES,
        *KV_MOE_NAMES,
        *(cls.__name__ for cls in READ_ONLY_ARCHITECTURES),
        *(spec.registry_name for spec in MULTIMODAL_WRAPPERS),
    )
    if name not in names:
        raise ValueError(f"{name}: choose one of the supported vLLM decoders: {', '.join(names)}")
    family = next((reason for cls, reason in READ_ONLY_ARCHITECTURES.items() if cls.__name__ == name), None)
    return (
        None
        if family is None
        else f"needs separate KV projections ({name} {family}); "
        "hidden taps, sampler stages, activation patches and sublayer residuals still run on this model"
    )


def kv_rejection(name: str) -> str | None:
    """Why a model cannot replay its layer state from KV pages alone."""
    return (
        f"recomputes layer state from KV pages, but {name} keeps "
        "Gated DeltaNet recurrent state outside them; choose a decoder with KV attention in every layer"
        if name in HYBRID_NAMES
        else None
    )


def bind_model(model: nn.Module) -> Decoder:
    """Admit a concrete vLLM architecture at model load, before any instance wrapping."""
    name = type(model).__name__
    if compat.VLLM_035 and isinstance(model, TransformersLM):
        name = _transformers_architecture(model)
        return Decoder(model, model.compute_logits, None, tuple(norm.forward for norm in sublayer_norms(model)), name)
    read_only = admit_architecture(name)
    if wrapper := multimodal_wrapper(name):
        inner: Qwen2Backbone | Qwen3ForCausalLM
        if name == _OMNI:
            from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniThinkerForConditionalGeneration

            if type(model) is not Qwen2_5OmniThinkerForConditionalGeneration:
                raise ValueError(f"expected the stock vLLM {name} wrapper")
            inner = model.language_model
        elif name == _QWEN2_VL:
            from vllm.model_executor.models.qwen2_vl import Qwen2VLForConditionalGeneration

            if type(model) is not Qwen2VLForConditionalGeneration:
                raise ValueError(f"expected the stock vLLM {name} wrapper")
            inner = model.language_model
        elif name == _QWEN2_5_VL:
            from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

            if type(model) is not Qwen2_5_VLForConditionalGeneration:
                raise ValueError(f"expected the stock vLLM {name} wrapper")
            inner = model.language_model
        elif name == _QWEN3_VL:
            from vllm.model_executor.models.qwen3_vl import Qwen3LLMForCausalLM, Qwen3VLForConditionalGeneration

            if type(model) is not Qwen3VLForConditionalGeneration:
                raise ValueError(f"expected the stock vLLM {name} wrapper")
            inner = model.language_model
            if type(inner) is not Qwen3LLMForCausalLM:
                raise ValueError(f"{name}.language_model must be the stock vLLM Qwen3LLMForCausalLM")
            return Decoder(
                inner,
                inner.compute_logits,
                read_only,
                tuple(norm.forward for norm in sublayer_norms(inner)),
                architecture=wrapper.registry_name,
                wrapper_class=type(model),
            )
        else:
            from vllm.model_executor.models.minicpmo import MiniCPMO2_6, MiniCPMO4_5

            if type(model) is not MiniCPMO2_6 and type(model) is not MiniCPMO4_5:
                raise ValueError("expected a stock vLLM MiniCPMO2_6 or MiniCPMO4_5 wrapper")
            inner = model.llm
        expected = wrapper.backbones[name]
        if type(inner) not in expected:
            names = " or ".join(cls.__name__ for cls in expected)
            raise ValueError(f"{name}.{wrapper.inner_attr} must be the stock vLLM {names}")
        return Decoder(
            inner,
            inner.compute_logits,
            read_only,
            tuple(norm.forward for norm in sublayer_norms(inner)),
            architecture=wrapper.registry_name,
            wrapper_class=type(model),
        )
    architectures = _architectures() if name in HYBRID_NAMES else _BASE_ARCHITECTURES
    if type(model) not in architectures:
        raise ValueError(
            f"pLLM runs vLLM's own model classes, not subclasses of them; got {type(model).__name__}. "
            "Load the checkpoint with its stock vLLM architecture"
        )
    assert isinstance(model, architectures)
    return Decoder(model, model.compute_logits, read_only, tuple(norm.forward for norm in sublayer_norms(model)), name)


def moe_projection_error(layer: int, module: str) -> ValueError:
    """Explain which routed MLP prevents a dense projection overlay."""
    return ValueError(f"layer {layer} uses {module}; MLP overlays need a dense MLP. Choose q_proj, k_proj or v_proj")


def lm_head_module(model: CausalLM) -> VocabParallelEmbedding:
    """Return the vocabulary projection borrowed by inference and training."""
    return model.model.embed_tokens if isinstance(model, Gemma2ForCausalLM) else model.lm_head


def post_attention_norm_name(architecture: str) -> str:
    """Name of the residual-add norm at the input to the MLP."""
    if architecture in ("Gemma2ForCausalLM", "Gemma3ForCausalLM"):
        return "pre_feedforward_layernorm"
    return "post_attention_layernorm"


def sublayer_norms(model: CausalLM) -> tuple[Norm, ...]:
    """Residual-add norms in forward order, including the final model norm."""
    body = model.model
    return (
        *(
            norm
            for layer in body.layers
            for norm in (
                layer.input_layernorm,
                layer.pre_feedforward_layernorm
                if isinstance(layer, (Gemma2DecoderLayer, Gemma3DecoderLayer))
                else layer.post_attention_layernorm,
            )
        ),
        body.norm,
    )


def hidden_binding(
    layer: int, site: HiddenSite, layer_count: int, post_attn_norm: str = "post_attention_layernorm"
) -> PackedHiddenResourceBinding:
    """Resolve a hidden site to its module and output index. Residual-add norms return the sum second."""
    if layer == -1 and site in (HiddenSite.MODEL_OUTPUT, HiddenSite.LAYER_LOGITS):
        return PackedHiddenResourceBinding(
            str(layer), HiddenLayerKind.INDEX, site, "model.norm" if site is HiddenSite.MODEL_OUTPUT else "lm_head"
        )
    index = layer if layer >= 0 else layer_count + layer
    if not 0 <= index < layer_count:
        raise ValueError(f"hidden layer {layer} at site {site.value} is outside 0..{layer_count - 1}")
    match site:
        case HiddenSite.BLOCK_OUTPUT:
            path, output = f"model.layers.{index}", 0
        case HiddenSite.RESIDUAL:
            path, output = "model.norm" if index == layer_count - 1 else f"model.layers.{index + 1}.input_layernorm", 1
        case HiddenSite.ATTENTION_RESIDUAL:
            path, output = f"model.layers.{index}.{post_attn_norm}", 1
        case _:
            raise ValueError(f"hidden site {site.value} reads layer -1 only")
    return PackedHiddenResourceBinding(str(layer), HiddenLayerKind.INDEX, site, path, output)
