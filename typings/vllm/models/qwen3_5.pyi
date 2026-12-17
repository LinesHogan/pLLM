"""Hardware-specific Qwen3.5 classes share the hybrid layer layout with the legacy implementation."""

from torch import Tensor
from torch.nn import Module
from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model

class Qwen3_5ForCausalLMBase(Module):
    model: Qwen3_5Model
    logits_processor: LogitsProcessor
    lm_head: VocabParallelEmbedding

    def compute_logits(self, hidden_states: Tensor) -> Tensor | None: ...

class Qwen3_5ForCausalLM(Qwen3_5ForCausalLMBase):
    config: Qwen3_5TextConfig

class Qwen3_5MoeForCausalLM(Qwen3_5ForCausalLMBase):
    config: Qwen3_5MoeTextConfig
