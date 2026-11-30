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
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row // k_max)
    if materialize:
        index = row % k_max
    else:
        index = tl.load(ids + row)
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
    dst_slots: torch.Tensor,
    ids: torch.Tensor,
    new_eids: torch.Tensor,
    out_replaced: torch.Tensor,
    num_slots: int,
    entry_capacity: int,
    count: tl.constexpr,
    k_max: tl.constexpr,
) -> None:
    lane = tl.program_id(0).to(tl.int64)
    dst = tl.load(dst_slots + lane)
    for k in range(k_max):
        offset = lane * k_max + k
        index, eid = tl.load(ids + offset), tl.load(new_eids + offset)
        old = tl.full((), -1, tl.int64)
        if (dst >= 0) & (dst < num_slots) & (index >= 0) & (index < count) & (eid >= 0) & (eid < entry_capacity):
            old = tl.atomic_xchg(entry_map + dst * count + index, eid)
        tl.store(out_replaced + offset, old)


def _check_storage(entries: torch.Tensor, entry_map: torch.Tensor) -> None:
    if entries.ndim < 1 or entry_map.ndim != 2 or entry_map.dtype != torch.int64:
        raise ValueError("expected entries [capacity, ...] and int64 entry_map [slots, entries]")
    contiguous_entries = all(
        size <= 1 or entries.stride(axis) == prod(entries.shape[axis + 1 :])
        for axis, size in enumerate(entries.shape)
        if axis > 0
    )
    if not entry_map.is_contiguous() or not contiguous_entries:
        raise ValueError("entry payloads and entry_map must be contiguous")
    if entry_map.device != entries.device:
        raise ValueError("entry storage and entry_map must share a device")


def _check_indices(entries: torch.Tensor, *indices: torch.Tensor) -> None:
    if any(index.dtype != torch.int64 or index.device != entries.device for index in indices):
        raise ValueError("indices must be int64 tensors on the entries device")


@torch.library.custom_op("pllm::sparse_entry_gather", mutates_args=())
def sparse_entry_gather(
    entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    """Read selected entries, writing exact zero for negative slots, IDs or mappings."""
    _check_storage(entries, entry_map)
    _check_indices(entries, slots, ids)
    if slots.ndim != 1 or ids.ndim != 2 or ids.shape[0] != len(slots):
        raise ValueError("expected slots [lanes] and ids [lanes, k_max]")
    output = entries.new_zeros((*ids.shape, *entries.shape[1:]))
    num_slots, count = entry_map.shape
    entry_capacity = entries.shape[0]
    if not entries.is_cuda:
        for lane in range(len(slots)):
            for k in range(ids.shape[1]):
                slot, index = int(slots[lane]), int(ids[lane, k])
                if 0 <= slot < num_slots and 0 <= index < count:
                    eid = int(entry_map[slot, index])
                    if 0 <= eid < entry_capacity:
                        output[lane, k].copy_(entries[eid])
    elif output.numel():
        width = prod(entries.shape[1:])
        grid_y = min(triton.cdiv(width, 256), 65535)
        _sparse_entry_read[(ids.numel(), grid_y)](
            entries,
            entry_map,
            slots.contiguous(),
            ids.contiguous(),
            output,
            num_slots,
            entry_capacity,
            count,
            ids.shape[1],
            width,
            entries.stride(0),
            False,
            256,
        )
    return output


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
) -> None:
    """Write private payloads, then inherit maps and replace IDs in lane-local order.

    Destinations must be distinct and must not alias another lane's source.
    New entry IDs must be private and distinct, including for duplicate logical IDs.
    """
    _check_storage(entries, entry_map)
    _check_indices(entries, src_slots, dst_slots, ids, new_eids, out_replaced)
    if (
        src_slots.ndim != 1
        or dst_slots.shape != src_slots.shape
        or ids.ndim != 2
        or ids.shape[0] != len(src_slots)
        or new_eids.shape != ids.shape
        or out_replaced.shape != ids.shape
        or values.shape != (*ids.shape, *entries.shape[1:])
        or values.device != entries.device
        or values.dtype != entries.dtype
        or not out_replaced.is_contiguous()
    ):
        raise ValueError("incompatible sparse scatter shapes, values or output layout")
    num_slots, count = entry_map.shape
    entry_capacity = entries.shape[0]
    if not entries.is_cuda:
        for lane in range(len(dst_slots)):
            dst = int(dst_slots[lane])
            if not (0 <= dst < num_slots):
                continue
            for k in range(ids.shape[1]):
                index, eid = int(ids[lane, k]), int(new_eids[lane, k])
                if 0 <= index < count and 0 <= eid < entry_capacity:
                    entries[eid].copy_(values[lane, k])
        out_replaced.fill_(-1)
        for lane in range(len(dst_slots)):
            src, dst = int(src_slots[lane]), int(dst_slots[lane])
            if not (0 <= dst < num_slots):
                continue
            if 0 <= src < num_slots and src != dst:
                entry_map[dst].copy_(entry_map[src])
            for k in range(ids.shape[1]):
                index, eid = int(ids[lane, k]), int(new_eids[lane, k])
                if 0 <= index < count and 0 <= eid < entry_capacity:
                    out_replaced[lane, k] = entry_map[dst, index]
                    entry_map[dst, index] = eid
        return
    width = prod(entries.shape[1:])
    src_slots, dst_slots = src_slots.contiguous(), dst_slots.contiguous()
    ids, new_eids = ids.contiguous(), new_eids.contiguous()
    if ids.numel() and width:
        grid_y = min(triton.cdiv(width, 256), 65535)
        _sparse_entry_write_payload[(ids.numel(), grid_y)](
            entries,
            dst_slots,
            ids,
            values.contiguous(),
            new_eids,
            num_slots,
            entry_capacity,
            count,
            ids.shape[1],
            width,
            entries.stride(0),
            256,
        )
    if len(dst_slots):
        if count:
            grid_y = min(triton.cdiv(count, 256), 65535)
            _sparse_entry_copy_map[(len(dst_slots), grid_y)](
                entry_map,
                src_slots,
                dst_slots,
                num_slots,
                count,
                256,
            )
        if ids.shape[1]:
            _sparse_entry_update_map[(len(dst_slots),)](
                entry_map,
                dst_slots,
                ids,
                new_eids,
                out_replaced,
                num_slots,
                entry_capacity,
                count,
                ids.shape[1],
                num_warps=1,  # pyright: ignore[reportCallIssue]
            )


@torch.library.custom_op("pllm::sparse_entry_materialize", mutates_args=())
def sparse_entry_materialize(entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Read complete logical maps with zero-filled inactive lanes and missing entries."""
    _check_storage(entries, entry_map)
    _check_indices(entries, slots)
    if slots.ndim != 1:
        raise ValueError("slots must have shape [lanes]")
    num_slots, count = entry_map.shape
    entry_capacity = entries.shape[0]
    width = prod(entries.shape[1:])
    output = entries.new_zeros((len(slots), count, *entries.shape[1:]))
    if not entries.is_cuda:
        for lane in range(len(slots)):
            slot = int(slots[lane])
            if 0 <= slot < num_slots:
                for index in range(count):
                    eid = int(entry_map[slot, index])
                    if 0 <= eid < entry_capacity:
                        output[lane, index].copy_(entries[eid])
    elif output.numel():
        grid_y = min(triton.cdiv(width, 256), 65535)
        _sparse_entry_read[(len(slots) * count, grid_y)](
            entries,
            entry_map,
            slots.contiguous(),
            slots,
            output,
            num_slots,
            entry_capacity,
            count,
            count,
            width,
            entries.stride(0),
            True,
            256,
        )
    return output


@sparse_entry_gather.register_fake  # pyright: ignore[reportUnknownMemberType]
def sparse_entry_gather_meta(
    entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    return entries.new_empty((*ids.shape, *entries.shape[1:]))


@sparse_entry_scatter.register_fake  # pyright: ignore[reportUnknownMemberType]
def no_allocation(
    entries: torch.Tensor,
    entry_map: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ids: torch.Tensor,
    values: torch.Tensor,
    new_eids: torch.Tensor,
    out_replaced: torch.Tensor,
) -> None:
    return None


@sparse_entry_materialize.register_fake  # pyright: ignore[reportUnknownMemberType]
def sparse_entry_materialize_meta(entries: torch.Tensor, entry_map: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    return entries.new_empty((len(slots), entry_map.shape[1], *entries.shape[1:]))
