from torch.nn import Module
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

class Qwen2_5OmniThinkerForConditionalGeneration(Module):
    language_model: Qwen2ForCausalLM
