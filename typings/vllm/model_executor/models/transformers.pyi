"""Surface of the reviewed Transformers decoders after vLLM fusion."""

from collections.abc import Callable, Sequence

from torch import Tensor
from torch.nn import Module
from transformers import LlamaConfig, Phi3Config, Qwen2Config, Qwen2MoeConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

class _Attention(Module):
    qkv_proj: LinearBase
    o_proj: LinearBase
    attn: Attention
    head_dim: int

class _MLP(Module):
    def forward(self, x: Tensor) -> Tensor: ...
    gate_up_proj: LinearBase
    down_proj: LinearBase

class _Layer(Module):
    input_layernorm: RMSNorm
    post_attention_layernorm: RMSNorm
    self_attn: _Attention
    mlp: _MLP

class TransformersBody(Module):
    embed_tokens: VocabParallelEmbedding
    layers: Sequence[_Layer]
    norm: RMSNorm
    rotary_emb: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]
    do_not_compile: bool

class _CausalLM(Module):
    model: TransformersBody
    logits_processor: LogitsProcessor
    lm_head: VocabParallelEmbedding
    def compute_logits(self, hidden_states: Tensor) -> Tensor | None: ...

class TransformersForCausalLM(_CausalLM):
    config: Qwen2Config | LlamaConfig | Phi3Config

class TransformersMoEForCausalLM(_CausalLM):
    config: Qwen2MoeConfig
