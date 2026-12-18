from torch.nn import Module
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

class Qwen3LLMForCausalLM(Qwen3ForCausalLM): ...

class Qwen3VLForConditionalGeneration(Module):
    language_model: Qwen3LLMForCausalLM
