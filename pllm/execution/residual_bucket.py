"""Gather authored inputs and scatter live rows for residual execution buckets."""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.utils._pytree import tree_leaves, tree_map

from pllm.contracts.packed_rows import PackedPhaseRowBatch
from pllm.contracts.state_ref import StateRef
from pllm.execution.cuda_graph import device_branch
from pllm.execution.model_sites import ResultInput, SiteInput, TensorTree
from pllm.execution.ptts.request_state import RequestStateSelection
from pllm.execution.ptts.state_refs import StateRefs
from pllm.kernels.page_copy import copy_pages


def request_spans(rows: PackedPhaseRowBatch) -> tuple[tuple[int, int], ...]:
    if not rows.total_rows:
        return ()
    identities = rows.identity_indices
    starts = np.append(0, np.flatnonzero(identities[1:] != identities[:-1]) + 1)
    stops = np.append(starts[1:], rows.total_rows)
    first: list[int] = starts.tolist()
    last: list[int] = stops.tolist()
    return tuple(zip(first, last, strict=True))


def pack_request_spans(
    rows: PackedPhaseRowBatch,
    selection: RequestStateSelection,
    table: npt.NDArray[np.int64],
    row_indices: npt.NDArray[np.int64],
) -> tuple[StateRefs, tuple[int, ...]]:
    """Pack rows by state reference and fill the offset and length of each group."""
    packed: dict[StateRef, list[int]] = {}
    for start, end in request_spans(rows):
        ref = selection.refs[selection.row_states[rows.identity(start)]]
        packed.setdefault(ref, []).extend(range(start, end))
    offset = 0
    for lane, group in enumerate(packed.values()):
        table[0, lane], table[1, lane] = offset, len(group)
        row_indices[offset : offset + len(group)] = group
        offset += len(group)
    return StateRefs.of(tuple(packed)), tuple(map(len, packed.values()))


def dispatch_buckets(
    table: Tensor,
    counts: tuple[int, ...] | None,
    bucket: Callable[[Tensor, Tensor, int, Tensor, Tensor, Tensor, tuple[TensorTree, ...]], None],
    stream: Tensor,
    branch: Tensor,
    invariants: tuple[TensorTree, ...],
) -> Tensor:
    """Compact bounded request spans, skipping wider buckets on decode."""
    written = torch.empty_like(stream)
    table = table[:, : min(len(stream), table.shape[1])]

    def run(widths: tuple[int, ...], lower: int) -> None:
        lengths = table[1]
        capturing = stream.is_cuda and torch.cuda.is_current_stream_capturing()
        # A bucket of width w has at most capacity / (previous width + 1)
        # requests. Thus padding stays bounded even for a large prefill graph.
        for width in widths:
            if not capturing and counts is not None and not any(lower < count <= width for count in counts):
                lower = width
                continue
            active = (lengths > lower) & (lengths <= width)
            order = torch.argsort(~active, stable=True)[: min(len(lengths), len(stream) // (lower + 1))]
            bucket(
                table.index_select(1, order),
                active.index_select(0, order),
                width,
                stream,
                branch,
                written,
                invariants,
            )
            lower = width

    run((1,), 0)
    if len(stream) > 1:
        with device_branch((table[1] > 1).any(), share_stream=True):
            widths = (*tuple(2**p for p in range(1, (len(stream) - 1).bit_length())), len(stream))
            run(widths, 1)
    return written


def gather_site_inputs(
    sources: tuple[SiteInput, ...], values: tuple[TensorTree, ...], indices: Tensor, *, expand_invariants: bool = False
) -> Iterator[tuple[SiteInput, TensorTree]]:
    """Gather result leaves into the token grid; shared invariants optionally acquire a lane axis."""
    rows = indices.flatten()

    def gather(value: Tensor) -> Tensor:
        return value.index_select(0, rows).reshape(*indices.shape, *value.shape[1:])

    def expand(value: Tensor) -> Tensor:
        return value.unsqueeze(0).expand(len(indices), *value.shape)

    for source, value in zip(sources, values, strict=True):
        if isinstance(source, ResultInput):
            value = tree_map(gather, value)
        elif expand_invariants:
            value = tree_map(expand, value)
        yield source, value


def token_arguments(
    x: Tensor, y: Tensor, sources: tuple[SiteInput, ...], values: tuple[TensorTree, ...], indices: Tensor
) -> list[Tensor]:
    """Pack width-one stream, branch and site leaves in authored argument order."""
    args = [value.index_select(0, indices).unsqueeze(1) for value in (x, y)]
    for _, value in gather_site_inputs(sources, values, indices[:, None], expand_invariants=True):
        for leaf in tree_leaves(value):
            assert isinstance(leaf, Tensor)
            args.append(leaf)
    return args


def scatter_rows(value: Tensor, pool: Tensor, destinations: Tensor, live: Tensor, lanes: Tensor) -> None:
    """Copy only live output or state rows to their assigned destinations."""
    copy_pages(value.contiguous(), pool, lanes, destinations.masked_fill(~live, -1))


def scatter_dense_fields(
    values: Mapping[str, Tensor],
    changed: Collection[str | int],
    pools: Iterable[tuple[str, Tensor]],
    destinations: Iterable[Tensor],
    live: Tensor,
    lanes: Tensor,
) -> None:
    """Write changed dense fields in layout order, skipping sparse fields handled separately."""
    for (name, pool), dst in zip(pools, destinations, strict=True):
        if name in changed and name in values:
            scatter_rows(values[name], pool, dst, live, lanes)
