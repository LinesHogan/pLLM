"""Request cache identity and admission hashing for vLLM's scheduler process."""

import os
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal
from weakref import WeakSet

from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import BlockHash, generate_block_hash_extra_keys, hash_block_tokens
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from pllm.backends.vllm import compat
from pllm.backends.vllm.kv_layout import LAYOUT_ENV, streamline_allocation
from pllm.contracts.backend_attachment import BackendAttachment
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.contracts.kv_layout import KVLayout

if compat.VLLM_035:
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.request import RequestStatus

    from pllm.backends.vllm.kv_compact import (
        CompactRequest,
        PackedBlocks,
        PackRequest,
        compact_parked_request,
        kv_utility,
    )

POLICY_KEY = "pllm.prefix_cache"
IDENTITY_KEY = "pllm.online_identity"


@dataclass(frozen=True)
class OnlineRequest:
    """Per-request identity carried across async/OpenAI submission to the worker session."""

    route: str = ""
    sample_index: int = 0
    prompt_index: int = 0


def read_online(params: SamplingParams | None) -> OnlineRequest | None:
    """Read an online request's identity metadata when present."""
    value = None if params is None else (params.extra_args or {}).get(IDENTITY_KEY)
    return decode_boundary(value, OnlineRequest) if isinstance(value, str) else None


@dataclass(frozen=True)
class CachePolicy:
    """One install's cache identity, carried by its requests: blocks cached under another install never match."""

    namespace: int
    role_sensitive: bool
    generated_kv: Literal["reuse", "isolate"]

    @classmethod
    def for_attachment(
        cls, attachment: BackendAttachment, policy: Literal["reuse", "isolate"], install: int
    ) -> "CachePolicy":
        """Conservatively derive role dependence from the plan; `install` counts the engine's installs."""
        graph = attachment.plan.semantic_graph
        program = None if graph.custom_forward_task is None else graph.custom_forward_task.custom_forward
        sensitive = (
            bool(attachment.spec.activation_bindings or attachment.spec.overlay_bindings)
            # Reading `layers.generated` or PositionState adds the position resource to the program source.
            or (program is not None and (program.rows != "all" or program.role_sensitive))
        )
        return cls(install, sensitive, policy)

    def sampling(self, params: SamplingParams) -> SamplingParams:
        """Copy caller options and carry this identity through EngineCore serialization."""
        result = params.clone()
        result.extra_args = {**(params.extra_args or {}), POLICY_KEY: encode_boundary(self)}
        return result

    def online_sampling(self, params: SamplingParams | None, request: OnlineRequest) -> SamplingParams:
        """Copy caller options and stamp cache policy plus online request identity."""
        result = SamplingParams() if params is None else params.clone()
        extras = dict(result.extra_args or {})
        extras.pop("pllm_route", None)
        extras[POLICY_KEY] = encode_boundary(self)
        extras[IDENTITY_KEY] = encode_boundary(request)
        result.extra_args = extras
        return result

    @classmethod
    def read(cls, params: SamplingParams | None) -> "CachePolicy":
        """Read the identity at scheduler admission; raw engine calls carry none."""
        value = None if params is None else (params.extra_args or {}).get(POLICY_KEY)
        if not isinstance(value, str):
            raise ValueError("submit requests through the workload handle to supply the cache policy")
        return decode_boundary(value, cls)


@dataclass(frozen=True)
class RequestBlockHasher:
    """Incremental upstream hash chaining with a selective generated-boundary extra key."""

    block_size: int
    hash_function: Callable[[Hashable], bytes]
    policy: CachePolicy

    def __call__(self, request: Request) -> list[BlockHash]:
        start = len(request.block_hashes) * self.block_size
        if start and start + self.block_size > request.num_tokens:
            return []
        # vLLM stops at an unfinished span, so overlapping media can silently disappear from a block key.
        for left, right in pairwise(request.mm_features):
            if left.mm_position.offset + left.mm_position.length > right.mm_position.offset:
                raise ValueError(
                    "Overlapping multimodal placeholders produce incomplete cache keys. "
                    "Use separate, non-overlapping media spans or disable prefix caching."
                )
        # A resumed block can still cover an earlier image even when audio follows it.
        cursor = get_mm_features_in_window(request.mm_features, start, start + self.block_size)[0]
        parent = request.block_hashes[-1] if request.block_hashes else None
        # Streaming sessions append the next prompt chunk before refreshing num_prompt_tokens.
        prompt_len = (
            len(request.prompt_token_ids) if request.prompt_token_ids is not None else request.num_prompt_tokens
        )
        hashes: list[BlockHash] = []
        for start in range(start, request.num_tokens - self.block_size + 1, self.block_size):
            end = start + self.block_size
            extras, cursor = generate_block_hash_extra_keys(request, start, end, cursor)
            keys = extras or ()
            if start == 0:
                keys += (("pllm.workload", self.policy.namespace, self.policy.generated_kv),)
            if self.policy.role_sensitive and self.policy.generated_kv == "isolate" and end > prompt_len:
                keys += (("pllm.generated-boundary", prompt_len),)
            parent = hash_block_tokens(self.hash_function, parent, request.all_token_ids[start:end], keys or None)
            hashes.append(parent)
        return hashes


class WorkloadScheduler(AsyncScheduler):
    """vLLM's async scheduler, rehashing before stock admission and connector callbacks.

    The rehash also covers the initial hashes EngineCore computes before admission.
    """

    if compat.VLLM_035:

        def __init__(
            self,
            vllm_config: VllmConfig,
            kv_cache_config: KVCacheConfig,
            structured_output_manager: StructuredOutputManager,
            block_size: int,
            hash_block_size: int | None = None,
            mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
            include_finished_set: bool = False,
            collect_stats: bool = False,
        ) -> None:
            # AsyncScheduler forwards Scheduler's arguments through untyped *args.
            super().__init__(  # pyright: ignore[reportUnknownMemberType]
                vllm_config,
                kv_cache_config,
                structured_output_manager,
                block_size,
                hash_block_size,
                mm_registry,
                include_finished_set,
                collect_stats,
            )
            self._configure_layouts(vllm_config)
            self._compacted: WeakSet[Request] = WeakSet()
            # vLLM dispatches named utilities on EngineCoreProc. Register only in
            # the process that constructs this scheduler, without retaining an instance.
            EngineCoreProc.pllm_kv = kv_utility  # pyright: ignore[reportAttributeAccessIssue]

        def _request_blocks_can_be_freed(self, request: Request) -> bool:
            # Replaying the selected token IDs would recompute different K/V.
            if request.status == RequestStatus.RUNNING and request in self._compacted:
                return False
            return super()._request_blocks_can_be_freed(request)

        def compact(self, command: CompactRequest, pack: Callable[[PackRequest], None]) -> PackedBlocks:
            return compact_parked_request(self, command, pack)
    else:

        def __init__(
            self,
            vllm_config: VllmConfig,
            kv_cache_config: KVCacheConfig,
            structured_output_manager: StructuredOutputManager,
            block_size: int,
            hash_block_size: int | None = None,
            mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
            include_finished_set: bool = False,
            log_stats: bool = False,
        ) -> None:
            # AsyncScheduler forwards Scheduler's arguments through untyped *args.
            super().__init__(  # pyright: ignore[reportUnknownMemberType]
                vllm_config,
                kv_cache_config,
                structured_output_manager,
                block_size,
                hash_block_size,
                mm_registry,
                include_finished_set,
                log_stats,
            )
            self._configure_layouts(vllm_config)

    _has_workload = True

    def _configure_layouts(self, vllm_config: VllmConfig) -> None:
        self._has_workload = LAYOUT_ENV in os.environ
        layouts = decode_boundary(os.environ.get(LAYOUT_ENV, "[]"), tuple[KVLayout, ...])
        if layouts and self.connector is None and vllm_config.speculative_config is None:
            streamline_allocation(self.kv_cache_manager.coordinator)

    def add_request(self, request: Request) -> None:
        if not self._has_workload:
            super().add_request(request)
            return
        policy = CachePolicy.read(request.sampling_params)
        if self.cache_config.enable_prefix_caching or self.connector is not None:
            request._block_hasher = RequestBlockHasher(  # pyright: ignore[reportPrivateUsage]
                self.hash_block_size, get_hash_fn_by_name(self.cache_config.prefix_caching_hash_algo), policy
            )
            request.block_hashes.clear()
            request.update_block_hashes()
        super().add_request(request)
