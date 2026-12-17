from torch.nn import Module
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from pllm.backends.vllm.compat import VLLM_035

if VLLM_035:
    from vllm.model_executor.models.transformers import TransformersForCausalLM
    _Qwen2 = TransformersForCausalLM | Qwen3ForCausalLM
else:
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM as _Qwen2

class Qwen2_5OmniThinkerForConditionalGeneration(Module):
    language_model: _Qwen2
