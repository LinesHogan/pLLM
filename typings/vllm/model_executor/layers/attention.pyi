import torch
from torch.nn import Module
from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionBackend

from pllm.backends.vllm.compat import VLLM_035

if VLLM_035:
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig
else:
    from vllm.v1.kv_cache_interface import KVCacheSpec

class Attention(Module):
    attn_backend: type[AttentionBackend]
    impl: object
    kv_cache: torch.Tensor
    kv_cache_dtype: str
    kv_cache_torch_dtype: torch.dtype
    sliding_window: int | None
    if VLLM_035:
        def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None: ...
    else:
        def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None: ...
    kv_sharing_target_layer_name: str | None
    num_heads: int
    calculate_kv_scales: bool
    query_quant: Module | None
    use_direct_call: bool
    num_kv_heads: int
    head_size: int
    layer_name: str
