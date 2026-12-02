"""Execute gated transitions against PTTS split-slot pools.

See contracts.cross_step for transition inputs and execution.cross_step for
compile-time extraction; this module only gathers, branches and stores at runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import torch

from pllm.contracts.cross_step import GatedTransition
from pllm.contracts.write_contract import OVERWRITE, FieldKey
from pllm.execution.cuda_graph import device_branch
from pllm.kernels.page_copy import copy_pages


def execute_gated_transition(
    transition: GatedTransition,
    pools: Mapping[FieldKey, torch.Tensor],
    src: torch.Tensor,
    dst: torch.Tensor,
    inputs: tuple[torch.Tensor, ...] = (),
    *,
    speculative: bool = False,
) -> tuple[Any, ...]:
    """Execute one transition on PTTS-issued split slots; return readouts by lane.

    Slot tables have shape [state_fields, lanes]; inputs have a leading lane axis.
    Destinations are private, distinct across lanes, or -1 for an unissued write.
    The caller claims issued destinations from DeferredCopies before calling: this
    executor completes each claim with either an overwrite or complementary carry.
    It never stores untouched fields. Source gathers precede every destination write.

    Unissued lanes return None in eager execution and have no usable readout on replay.
    CPU execution checks predicates explicitly. CUDA capture records IF nodes;
    uncaptured CUDA warmup runs both bodies with masked stores, as device_branch
    requires. Black boxes must be safe for warmup and must not mutate pooled state.
    """
    fields = transition.state_fields
    if src.ndim != 2 or src.shape != dst.shape or src.shape[0] != len(fields):
        raise ValueError("src and dst must have shape [state_fields, lanes]")
    lanes = src.shape[1]
    if any(t.ndim == 0 or t.shape[0] != lanes for t in inputs):
        raise ValueError("inputs must have a leading lane axis")
    if any(mode != OVERWRITE for _, mode in transition.contract.fields):
        raise ValueError("gated execution requires whole-field overwrite contracts")
    active = (dst >= 0).any(dim=0)
    capturing = dst.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    issued = None if capturing or dst.is_meta else active.cpu()
    sources = src.masked_fill(~active, 0)
    snapshots = tuple(pools[key].index_select(0, sources[i]) for i, key in enumerate(fields))
    positions = {key: i for i, key in enumerate(fields)}
    outputs: list[Any] = []
    for lane in range(lanes):
        if issued is not None and not issued[lane].item():
            outputs.append(None)
            continue
        args = tuple(t[lane] for t in (*snapshots, *inputs))
        with device_branch(active[lane], share_stream=True) if capturing else nullcontext():
            outputs.append(transition.readout(*args))
            gate = transition.gate(*args)
            if (
                not isinstance(gate, torch.Tensor)  # pyright: ignore[reportUnnecessaryIsInstance]
                or gate.dtype != torch.bool
                or gate.numel() != 1
            ):
                raise ValueError("each lane gate must be a scalar boolean tensor")
        gate = gate & active[lane]
        if speculative or gate.is_cuda or gate.is_meta or bool(gate):
            with device_branch(gate, share_stream=True):
                values = _heavy_values(transition.heavy(*args))
                if set(values) != set(transition.written_fields):
                    raise ValueError("heavy must return exactly the written fields")
                for key in transition.written_fields:
                    index = positions[key]
                    destination = dst[index, lane : lane + 1].masked_fill(~gate.reshape(1), -1)
                    value = values[key].unsqueeze(0).contiguous()
                    copy_pages(value, pools[key], torch.zeros_like(destination), destination)
        for key in transition.written_fields:
            index = positions[key]
            source, destination = src[index, lane : lane + 1], dst[index, lane : lane + 1]
            inherit = ~gate.reshape(1) & (destination >= 0) & (source != destination)
            if speculative or inherit.is_cuda or inherit.is_meta or bool(inherit):
                with device_branch(inherit, share_stream=True):
                    # Read from the snapshot, including when another lane writes
                    # its own source in place. Never copy stale private destinations.
                    copy_pages(
                        snapshots[index],
                        pools[key],
                        torch.full_like(destination, lane),
                        destination.masked_fill(~inherit, -1),
                    )
    return tuple(outputs)


def _heavy_values(value: Mapping[FieldKey, torch.Tensor]) -> dict[FieldKey, torch.Tensor]:
    """Validate opaque heavy results at the runtime boundary."""
    if not isinstance(value, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError("heavy must return a mapping of fields to tensors")
    result: dict[FieldKey, torch.Tensor] = {}
    for key, tensor in value.items():
        if not isinstance(key, (str, int)) or not isinstance(tensor, torch.Tensor):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("heavy must return a mapping of fields to tensors")
        result[key] = tensor
    return result
