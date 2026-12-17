"""Physical KV selection. Positions here exclude the unconsumed sample."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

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
