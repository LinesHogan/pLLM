"""Register block-sized positional caches and stage their own group mappings for custom forwards."""

import torch
from vllm.config import VllmConfig
from vllm.forward_context import ForwardContext
from vllm.model_executor.models.extract_hidden_states import (
    CacheOnlyAttentionBackend,
    CacheOnlyAttentionLayer,
    CacheOnlyAttentionMetadata,
    CacheOnlyAttentionMetadataBuilder,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import HiddenStateCacheSpec

from pllm.backends.vllm import compat
from pllm.execution.position_state import PositionBuffers

if compat.VLLM_035:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig

POSITION_ENV = "PLLM_POSITION_STATES"


def _kernel_pages(cache: torch.Tensor) -> torch.Tensor:
    """The single-head cache as [kernel blocks, kernel block size, H / allocation].

    vLLM 0.32 places the head axis before the block axis and 0.27.1 after it; with one head both merge alike.
    """
    return cache.flatten(1, 2)


class PositionMetadata(CacheOnlyAttentionMetadata):
    """Keep the cache-only group's own predecessor table in the forward context."""

    def __init__(self, common: CommonAttentionMetadata) -> None:
        super().__init__(common.slot_mapping)
        self.block_table = common.block_table_tensor


class PositionMetadataBuilder(CacheOnlyAttentionMetadataBuilder):
    """Expose device mappings without introducing an attention computation."""

    def build(
        self, common_prefix_len: int, common_attn_metadata: CommonAttentionMetadata, fast_build: bool = False
    ) -> PositionMetadata:
        return PositionMetadata(common_attn_metadata)


class PositionBackend(CacheOnlyAttentionBackend):
    """Use vLLM's cache-only allocation shape with positional metadata."""

    @staticmethod
    def get_builder_cls() -> type[PositionMetadataBuilder]:
        return PositionMetadataBuilder


class PositionCacheLayer(CacheOnlyAttentionLayer):
    """One H-vector per allocation block, budgeted and transferred as a KV layer."""

    def get_attn_backend(self) -> type[PositionBackend]:
        return PositionBackend

    if compat.VLLM_035:

        def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
            return FullAttentionManager.layer_config(self._position_spec(vllm_config))
    else:

        def get_kv_cache_spec(self, vllm_config: VllmConfig) -> HiddenStateCacheSpec:
            return self._position_spec(vllm_config)

    def _position_spec(self, vllm_config: VllmConfig) -> HiddenStateCacheSpec:
        allocation = vllm_config.cache_config.block_size
        if self.head_size % allocation:
            raise ValueError("PositionState needs hidden_size divisible by the KV allocation block size")
        return HiddenStateCacheSpec(
            block_size=allocation,
            num_kv_heads=1,
            head_size=self.head_size // allocation,
            dtype=self.kv_cache_torch_dtype,
        )


class PositionCacheProvider(PositionBuffers):
    """Stage allocation-page predecessor indices, never reading page-table values on host."""

    def __init__(
        self, layers: tuple[PositionCacheLayer, ...], initial: tuple[float, ...], allocation: int, tensor: torch.Tensor
    ) -> None:
        self.layers, self.allocation = layers, allocation
        if any(
            not layer.kv_cache.is_contiguous()
            or allocation % pages.shape[1]
            or pages.shape[0] % (allocation // pages.shape[1])
            or layer.kv_cache.dtype != tensor.dtype
            or pages.shape[2] != tensor.shape[1] // allocation
            for layer, pages in ((layer, _kernel_pages(layer.kv_cache)) for layer in layers)
        ):
            raise ValueError(
                "PositionState requires contiguous unpadded model-dtype cache pages and integral allocation/kernel blocks"
            )
        super().__init__(tuple(layer.kv_cache.view(-1, tensor.shape[1]) for layer in layers), initial, tensor)

    def stage(
        self,
        context: ForwardContext,
        rows: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        generated: torch.Tensor,
    ) -> None:
        """Gather from each group's mapping using device indices for the complete wave."""
        assert isinstance(context.attn_metadata, dict) and isinstance(context.slot_mapping, dict)
        self.flags[0].copy_((positions == 0).reshape(-1, 1))
        self.flags[1].copy_(generated.reshape(-1, 1))
        for layer, indices in zip(self.layers, self.indices, strict=True):
            metadata = context.attn_metadata[layer.layer_name]
            assert isinstance(metadata, PositionMetadata)
            current = context.slot_mapping[layer.layer_name].index_select(0, rows) // self.allocation
            kernel = _kernel_pages(layer.kv_cache).shape[1]
            previous = metadata.block_table[requests, (positions - 1).clamp_min(0) // kernel] // (
                self.allocation // kernel
            )
            indices[0].copy_(current)
            indices[1].copy_(torch.where(positions % self.allocation != 0, current, previous))
