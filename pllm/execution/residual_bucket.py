"""Gather authored inputs and scatter live rows for residual execution buckets."""

from collections.abc import Collection, Iterable, Iterator, Mapping

from torch import Tensor
from torch.utils._pytree import tree_leaves, tree_map

from pllm.execution.model_sites import ResultInput, SiteInput, TensorTree
from pllm.kernels.page_copy import copy_pages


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
    destinations: Tensor,
    live: Tensor,
    lanes: Tensor,
) -> None:
    """Write changed dense fields in layout order, skipping sparse fields handled separately."""
    for (name, pool), dst in zip(pools, destinations, strict=True):
        if name in changed and name in values:
            scatter_rows(values[name], pool, dst, live, lanes)
