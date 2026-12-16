from torch.nn import Module
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

class MiniCPMO2_6(Module):
    llm: Qwen2ForCausalLM

class MiniCPMO4_5(Module):
    llm: Qwen3ForCausalLM

class MiniCPMO(Module): ...
