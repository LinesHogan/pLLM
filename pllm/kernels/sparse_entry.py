"""Gather and replace contiguous entries through a two-level slot map.

CUDA launches have fixed grids and int64 offsets. Host ownership and entry
allocation belong to PTTS; these operations only read or mutate device storage.
"""

from math import prod

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_entry_read(
    entries: torch.Tensor,
    entry_map: torch.Tensor,
    slots: torch.Tensor,
    ids: torch.Tensor,
    output: torch.Tensor,
    num_slots: int,
    entry_capacity: int,
    count: tl.constexpr,
    k_max: tl.constexpr,
    width: tl.constexpr,
    stride: tl.constexpr,
    materialize: tl.constexpr,
    check_bounds: tl.constexpr,
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row // k_max)
    if materialize:
        index = row % k_max
    else:
        index = tl.load(ids + row)
    if check_bounds:
        tl.device_assert((slot < 0) | ((index >= 0) & (index < count)), "sparse read index out of bounds")
    valid_map = (slot >= 0) & (slot < num_slots) & (index >= 0) & (index < count)
    eid = tl.load(entry_map + slot * count + index, valid_map, -1)
    valid_eid = (eid >= 0) & (eid < entry_capacity)
    for tile in tl.range(tl.program_id(1), tl.cdiv(width, block), tl.num_programs(1)):
        column = tile.to(tl.int64) * block + tl.arange(0, block).to(tl.int64)
        value = tl.load(entries + eid * stride + column, valid_eid & (column < width), 0)
        tl.store(output + row * width + column, value, column < width)


@triton.jit
def _sparse_entry_write_payload(
    entries: torch.Tensor,
    dst_slots: torch.Tensor,
    ids: torch.Tensor,
    values: torch.Tensor,
    new_eids: torch.Tensor,
    num_slots: int,
    entry_capacity: int,
    count: tl.constexpr,
    k_max: tl.constexpr,
    width: tl.constexpr,
    stride: tl.constexpr,
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    dst = tl.load(dst_slots + row // k_max)
    index = tl.load(ids + row)
    eid = tl.load(new_eids + row)
    valid_row = (dst >= 0) & (dst < num_slots) & (index >= 0) & (index < count) & (eid >= 0) & (eid < entry_capacity)
    if valid_row:
        for tile in tl.range(tl.program_id(1), tl.cdiv(width, block), tl.num_programs(1)):
            column = tile.to(tl.int64) * block + tl.arange(0, block).to(tl.int64)
            valid = column < width
            value = tl.load(values + row * width + column, valid, 0)
            tl.store(entries + eid * stride + column, value, valid)


@triton.jit
def _sparse_entry_copy_map(
    entry_map: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    num_slots: int,
    count: tl.constexpr,
    block: tl.constexpr,
) -> None:
    lane = tl.program_id(0).to(tl.int64)
    src, dst = tl.load(src_slots + lane), tl.load(dst_slots + lane)
    if (dst >= 0) & (dst < num_slots) & (src >= 0) & (src < num_slots) & (src != dst):
        for tile in tl.range(tl.program_id(1), tl.cdiv(count, block), tl.num_programs(1)):
            column = tile.to(tl.int64) * block + tl.arange(0, block).to(tl.int64)
            valid = column < count
            value = tl.load(entry_map + src * count + column, valid, -1)
            tl.store(entry_map + dst * count + column, value, valid)


@triton.jit
def _sparse_entry_update_map(
    entry_map: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ids: torch.Tensor,
    new_eids: torch.Tensor,
    out_replaced: torch.Tensor,
    num_slots: int,
    entry_capacity: int,
    count: tl.constexpr,
    k_max: tl.constexpr,
    check_bounds: tl.constexpr,
) -> None:
    lane = tl.program_id(0).to(tl.int64)
    dst = tl.load(dst_slots + lane)
    for k in range(k_max):
        offset = lane * k_max + k
        index, eid = tl.load(ids + offset), tl.load(new_eids + offset)
        if check_bounds:
            tl.device_assert(
                (tl.load(src_slots + lane) < 0) | ((index >= 0) & (index < count)), "sparse write index out of bounds"
            )
        old = tl.full((), -1, tl.int64)
        if (dst >= 0) & (dst < num_slots) & (index >= 0) & (index < count) & (eid >= 0) & (eid < entry_capacity):
            old = tl.atomic_xchg(entry_map + dst * count + index, eid)
        tl.store(out_replaced + offset, old)


def _check_storage(entries: torch.Tensor, entry_map: torch.Tensor) -> None:
    assert entries.ndim >= 1 and (entries.ndim == 1 or entries[:1].is_contiguous())
    assert entry_map.ndim == 2 and entry_map.dtype == torch.int64 and entry_map.is_contiguous()
    assert entry_map.device == entries.device


def _check_indices(entries: torch.Tensor, *indices: torch.Tensor) -> None:
    assert all(index.dtype == torch.int64 and index.device == entries.device for index in indices)


def _cpu_gather(entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    output = entries.new_zeros((*ids.shape, *entries.shape[1:]))
    valid = ((slots >= 0) & (slots < len(entry_map)))[:, None] & (ids >= 0) & (ids < entry_map.shape[1])
    lanes, columns = valid.nonzero(as_tuple=True)
    eids = entry_map[slots[lanes], ids[lanes, columns]]
    mapped = (eids >= 0) & (eids < len(entries))
    output[lanes[mapped], columns[mapped]] = entries[eids[mapped]]
    return output


def _read(
    entries: torch.Tensor,
    entry_map: torch.Tensor,
    slots: torch.Tensor,
    ids: torch.Tensor | None,
    check_bounds: bool = False,
) -> torch.Tensor:
    _check_storage(entries, entry_map)
    _check_indices(entries, slots)
    assert slots.ndim == 1
    count = entry_map.shape[1]
    k = count if ids is None else ids.shape[1]
    if not entries.is_cuda:
        if ids is None:
            ids = torch.arange(count).expand(len(slots), count)
        if check_bounds and (((ids < 0) | (ids >= count)) & (slots >= 0)[:, None]).any():
            raise IndexError("sparse read index out of bounds")
        return _cpu_gather(entries, entry_map, slots, ids)
    output = entries.new_empty((len(slots), k, *entries.shape[1:]))
    if output.numel():
        width = prod(entries.shape[1:])
        grid = (len(slots) * k, min(triton.cdiv(width, 256), 65535))
        indices = slots if ids is None else ids.contiguous()
        shape = (len(entry_map), len(entries), count, k)
        _sparse_entry_read[grid](
            entries,
            entry_map,
            slots.contiguous(),
            indices,
            output,
            *shape,
            width,
            entries.stride(0),
            ids is None,
            check_bounds,
            256,
            debug=check_bounds,  # pyright: ignore[reportCallIssue]
        )
    return output


@torch.library.custom_op("pllm::sparse_entry_gather", mutates_args=())
def sparse_entry_gather(
    entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor, ids: torch.Tensor, check_bounds: bool = False
) -> torch.Tensor:
    """Read selected entries, writing exact zero for missing slots, IDs or mappings."""
    _check_indices(entries, ids)
    assert ids.ndim == 2 and ids.shape[0] == len(slots)
    return _read(entries, entry_map, slots, ids, check_bounds)


@torch.library.custom_op("pllm::sparse_entry_scatter", mutates_args={"entries", "entry_map", "out_replaced"})
def sparse_entry_scatter(
    entries: torch.Tensor,
    entry_map: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ids: torch.Tensor,
    values: torch.Tensor,
    new_eids: torch.Tensor,
    out_replaced: torch.Tensor,
    check_bounds: bool = False,
) -> None:
    """Write private payloads, then inherit maps and replace IDs in lane-local order.

    Destinations must be distinct and must not alias another lane's source.
    New entry IDs must be private and distinct, including for duplicate logical IDs.
    """
    _check_storage(entries, entry_map)
    _check_indices(entries, src_slots, dst_slots, ids, new_eids, out_replaced)
    assert src_slots.ndim == 1 and dst_slots.shape == src_slots.shape
    assert ids.ndim == 2 and len(ids) == len(src_slots) and ids.shape == new_eids.shape == out_replaced.shape
    assert values.shape == (*ids.shape, *entries.shape[1:]) and out_replaced.is_contiguous()
    assert values.dtype == entries.dtype and values.device == entries.device
    num_slots, count = entry_map.shape
    entry_capacity = entries.shape[0]
    if not entries.is_cuda:
        if check_bounds and (((ids < 0) | (ids >= count)) & (src_slots >= 0)[:, None]).any():
            raise IndexError("sparse write index out of bounds")
        active = (dst_slots >= 0) & (dst_slots < num_slots)
        valid = active[:, None] & (ids >= 0) & (ids < count) & (new_eids >= 0) & (new_eids < entry_capacity)
        entries[new_eids[valid]] = values[valid]
        inherit = active & (src_slots >= 0) & (src_slots < num_slots) & (src_slots != dst_slots)
        entry_map[dst_slots[inherit]] = entry_map[src_slots[inherit]]
        out_replaced.fill_(-1)
        # Distinct lanes can exchange entries together. Each column sees prior duplicate writes.
        for k, lanes in enumerate(valid.unbind(1)):
            dst, index = dst_slots[lanes], ids[lanes, k]
            out_replaced[lanes, k] = entry_map[dst, index]
            entry_map[dst, index] = new_eids[lanes, k]
        return
    width = prod(entries.shape[1:])
    src_slots, dst_slots = src_slots.contiguous(), dst_slots.contiguous()
    ids, new_eids = ids.contiguous(), new_eids.contiguous()
    shape = (num_slots, entry_capacity, count, ids.shape[1])
    if ids.numel() and width:
        grid = (ids.numel(), min(triton.cdiv(width, 256), 65535))
        _sparse_entry_write_payload[grid](
            entries, dst_slots, ids, values.contiguous(), new_eids, *shape, width, entries.stride(0), 256
        )
    if len(dst_slots) and count:
        grid = (len(dst_slots), min(triton.cdiv(count, 256), 65535))
        _sparse_entry_copy_map[grid](entry_map, src_slots, dst_slots, num_slots, count, 256)
    if ids.numel():
        _sparse_entry_update_map[(len(dst_slots),)](
            entry_map,
            src_slots,
            dst_slots,
            ids,
            new_eids,
            out_replaced,
            *shape,
            check_bounds,
            debug=check_bounds,  # pyright: ignore[reportCallIssue]
            num_warps=1,  # pyright: ignore[reportCallIssue]
        )


@torch.library.custom_op("pllm::sparse_entry_materialize", mutates_args=())
def sparse_entry_materialize(entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Read complete logical maps with zero-filled inactive lanes and missing entries."""
    return _read(entries, entry_map, slots, None)


@sparse_entry_gather.register_fake  # pyright: ignore[reportUnknownMemberType]
def sparse_entry_gather_meta(
    entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor, ids: torch.Tensor, check_bounds: bool = False
) -> torch.Tensor:
    return entries.new_empty((*ids.shape, *entries.shape[1:]))


@sparse_entry_scatter.register_fake  # pyright: ignore[reportUnknownMemberType]
def no_allocation(*args: torch.Tensor, **kwargs: torch.Tensor) -> None:
    return None


@sparse_entry_materialize.register_fake  # pyright: ignore[reportUnknownMemberType]
def sparse_entry_materialize_meta(entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    return entries.new_empty((len(slots), entry_map.shape[1], *entries.shape[1:]))
