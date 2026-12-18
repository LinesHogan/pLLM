"""Physical KV selection. Positions here exclude the unconsumed sample."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from pllm.backends.vllm import compat
from pllm.contracts.codec import decode_boundary, encode_boundary

if TYPE_CHECKING:
    from pllm.backends.vllm.prefix_cache import WorkloadScheduler

Spans = tuple[tuple[int, int], ...]


def validated_spans(old_len: int, spans: Sequence[tuple[int, int]]) -> Spans:
    """Freeze and merge adjacent ranges before any async handoff."""
    merged: list[tuple[int, int]] = []
    previous = 0
    for start, end in spans:
        if type(start) is not int or type(end) is not int or not previous <= start < end <= old_len:
            raise ValueError("keep_spans must be ordered, disjoint integer ranges within committed KV")
        if merged and start == previous:
            start = merged.pop()[0]
        merged.append((start, end))
        previous = end
    if not merged or merged == [(0, old_len)]:
        raise ValueError("keep_spans must retain and drop at least one committed token each")
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class CompactRequest:
    request_id: str
    old_len: int
    spans: Spans


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    """Block indices refer to the original table, before retiring any pages."""

    old_len: int
    spans: Spans
    block_size: int
    kept_tokens: int
    block_indices: tuple[int, ...]
    copied_tokens: int

    @classmethod
    def build(cls, old_len: int, keep_spans: Sequence[tuple[int, int]], block_size: int) -> CompactionPlan:
        spans = validated_spans(old_len, keep_spans)
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        kept = sum(end - start for start, end in spans)
        prefix = spans[0][1] if spans[0][0] == 0 else 0
        # Only the final retained page may be partial.
        if all(start % block_size == 0 and (end == spans[-1][1] or end % block_size == 0) for start, end in spans):
            indices = tuple(i // block_size for start, end in spans for i in range(start, end, block_size))
            return cls(old_len, spans, block_size, kept, indices, 0)
        indices = tuple(range((kept + block_size - 1) // block_size))
        return cls(old_len, spans, block_size, kept, indices, kept - prefix)

    @property
    def dropped_tokens(self) -> int:
        return self.old_len - self.kept_tokens


@dataclass(frozen=True, slots=True)
class PackRequest:
    request_id: str
    plan: CompactionPlan
    block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PackedBlocks:
    old_blocks: int
    new_blocks: int
    copied_tokens: int


def pack_pages(caches: Sequence[torch.Tensor], plan: CompactionPlan, block_ids: Sequence[int]) -> None:
    """Gather before scatter, with one layer of scratch and no writes to retired pages.

    MRv2 exposes [kernel blocks, heads, tokens, K+V]. A manager block can
    contain several consecutive kernel blocks. Index the original strided
    views directly, including when the layer dimension is interleaved.
    """
    if not caches or len(block_ids) * plan.block_size < plan.old_len or len(set(block_ids)) != len(block_ids):
        raise ValueError("expected a complete, exclusive KV block table")
    size = caches[0].shape[2] if caches[0].ndim == 4 else 0
    needed = (max(block_ids) + 1) * plan.block_size
    if (
        not size
        or plan.block_size % size
        or min(block_ids) < 0
        or any(cache.ndim != 4 or cache.shape[2] != size or cache.shape[0] * size < needed for cache in caches)
    ):
        raise ValueError("expected uniform dense [blocks, heads, tokens, K+V] KV pages")
    if not plan.copied_tokens:
        return
    device = caches[0].device
    prefix = plan.kept_tokens - plan.copied_tokens
    table = torch.tensor(block_ids, device=device)
    sources = torch.cat([torch.arange(start, end, device=device) for start, end in plan.spans if start >= prefix])
    targets = torch.arange(prefix, plan.kept_tokens, device=device)

    def slots(indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        physical = table[indices // plan.block_size] * plan.block_size + indices % plan.block_size
        return physical // size, physical % size

    src, dst = slots(sources), slots(targets)
    for cache in caches:
        pages = cache.transpose(1, 2)
        pages[dst] = pages[src]


if compat.VLLM_035:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.token_buffer import TokenBuffer, extend_from_slice

    from pllm.backends.vllm.control import reported_result

    def _shorten_request(request: Request, plan: CompactionPlan) -> None:
        """Keep the trailing sample for vLLM to discard on the next streaming update."""
        assert request.prompt_token_ids is not None
        kept = TokenBuffer()
        tokens = request._all_token_ids  # pyright: ignore[reportPrivateUsage]
        for start, end in plan.spans:
            extend_from_slice(kept, tokens, start, end)
        request.prompt_token_ids = kept
        request.num_computed_tokens = request.num_prompt_tokens = len(kept)
        tokens[:-1] = kept
        del request._output_token_ids[:-1]  # pyright: ignore[reportPrivateUsage]
        # Covered media are already encoded in the retained KV, even for partial spans.
        request.mm_features.clear()

    def _compact_manager(scheduler: WorkloadScheduler) -> FullAttentionManager:
        managers = scheduler.kv_cache_manager.coordinator.single_type_managers
        if (
            scheduler.cache_config.enable_prefix_caching
            or scheduler.connector is not None
            or scheduler.vllm_config.kv_transfer_config is not None
        ):
            raise ValueError("disable prefix caching and KV offload before compacting")
        if scheduler.cache_config.cache_dtype != "auto":
            raise ValueError("KV compaction requires kv_cache_dtype=auto")
        if (
            len(scheduler.kv_cache_config.kv_cache_groups) != 1
            or len(managers) != 1
            or type(managers[0]) is not FullAttentionManager
        ):
            raise ValueError("KV compaction requires a single full attention group")
        return managers[0]

    def compact_parked_request(
        scheduler: WorkloadScheduler, command: CompactRequest, pack: Callable[[PackRequest], None]
    ) -> PackedBlocks:
        """Commit a parked request only after all ranks finish reading the old table."""
        manager = _compact_manager(scheduler)
        key = command.request_id
        request = scheduler.requests.get(key)
        if request is None or request.status != RequestStatus.WAITING_FOR_STREAMING_REQ or request.streaming_queue:
            raise RuntimeError("compact requires a parked streaming request")
        if (
            request.prompt_token_ids is None
            or request.num_computed_tokens != command.old_len
            or request.num_tokens != command.old_len + 1
        ):
            raise RuntimeError("KV frontier and pending tail disagree with the parked request")
        plan = CompactionPlan.build(command.old_len, command.spans, manager.block_size)
        blocks = manager.req_to_blocks.get(key)
        pool = scheduler.kv_cache_manager.block_pool
        if (
            not blocks
            or len(blocks) * manager.block_size < command.old_len
            or not all(pool.is_block_writable(block) for block in blocks)
        ):
            raise ValueError("KV compaction requires exclusive writable blocks")
        kept = [blocks[i] for i in plan.block_indices]
        indices = set(plan.block_indices)
        retired = [block for i, block in enumerate(blocks) if i not in indices]
        result = PackedBlocks(len(blocks), len(kept), plan.copied_tokens)
        pack(PackRequest(key, plan, tuple(block.block_id for block in blocks)))
        scheduler._compacted.add(request)  # pyright: ignore[reportPrivateUsage]
        scheduler.encoder_cache_manager.free(request)
        scheduler._pending_encoder_input_ids.pop(key, None)  # pyright: ignore[reportPrivateUsage]
        _shorten_request(request, plan)
        scheduler._refresh_queued_workload(request)  # pyright: ignore[reportPrivateUsage]
        blocks[:] = kept
        pool.free_blocks(retired)
        return result

    def kv_utility(core: EngineCoreProc, payload: str) -> str:
        """EngineCore dispatches utility calls between scheduler steps on its main thread."""
        from pllm.backends.vllm.prefix_cache import WorkloadScheduler

        scheduler = core.scheduler
        if not isinstance(scheduler, WorkloadScheduler):
            raise RuntimeError("KV compaction requires WorkloadScheduler")
        if not payload:
            return encode_boundary(scheduler.kv_cache_manager.block_pool.get_num_free_blocks())

        def pack(command: PackRequest) -> None:
            replies: list[str] = core.collective_rpc(  # pyright: ignore[reportUnknownMemberType]
                "pack_kv", args=(encode_boundary(command),)
            )
            if len(replies) != scheduler.parallel_config.tensor_parallel_size:
                raise RuntimeError("missing KV compaction worker acknowledgement")
            for reply in replies:
                reported_result(reply, type(None))

        return encode_boundary(scheduler.compact(decode_boundary(payload, CompactRequest), pack))
