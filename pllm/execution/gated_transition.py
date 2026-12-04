"""Execute gated transitions against PTTS split-slot pools."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch.fx import GraphModule

from pllm.contracts.write_contract import FieldKey
from pllm.execution.cuda_graph import device_branch
from pllm.execution.fx_utils import rebind_graph_device
from pllm.kernels.page_copy import copy_pages


@dataclass(frozen=True, slots=True)
class GatedTransition:
    """Single-lane graphs taking state fields followed by inputs. Heavy returns the written fields."""

    gate: Callable[..., torch.Tensor]
    readout: Callable[..., Any]
    heavy: Callable[..., Mapping[FieldKey, torch.Tensor]]
    state_fields: tuple[FieldKey, ...]
    heavy_fields: tuple[FieldKey, ...]

    def for_device(self, device: torch.device) -> GatedTransition:
        return replace(
            self,
            gate=rebind_graph_device(self.gate, device) if isinstance(self.gate, GraphModule) else self.gate,
            readout=rebind_graph_device(self.readout, device)
            if isinstance(self.readout, GraphModule)
            else self.readout,
            heavy=rebind_graph_device(self.heavy, device) if isinstance(self.heavy, GraphModule) else self.heavy,
        )


def execute_gated_transition(
    transition: GatedTransition,
    pools: Mapping[FieldKey, torch.Tensor],
    src: torch.Tensor,
    dst: torch.Tensor,
    inputs: tuple[torch.Tensor, ...] = (),
    *,
    speculative: bool = False,
    result_template: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    """Execute one transition on PTTS-issued split slots; return readouts by lane.

    Slot tables have shape [state_fields, lanes]; inputs have a leading lane axis.
    Callers can pass the precomputed active mask, (dst >= 0).any(dim=0).
    Destinations are private, distinct across lanes, or -1 for an unissued write.
    The caller claims issued destinations from DeferredCopies before calling: this
    executor completes each claim with either an overwrite or complementary carry.
    It never stores untouched fields. Source gathers precede every destination write.

    Unissued lanes return None in eager execution and have no usable readout on replay.
    Eager execution selects branches from batched predicates. CUDA capture records IF nodes.
    Speculative warmup runs both bodies with masked stores. Black boxes must be safe for warmup and must not mutate pooled state.
    """
    fields = transition.state_fields
    assert src.ndim == 2 and src.shape == dst.shape and src.shape[0] == len(fields)
    lanes = src.shape[1]
    assert all(t.ndim and t.shape[0] == lanes for t in inputs)
    if active is None:
        active = (dst >= 0).any(dim=0)
    capturing = dst.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    eager = not (capturing or dst.is_meta or speculative)
    issued = active.cpu().numpy().tolist() if eager else None
    sources = src.masked_fill(~active, 0)
    positions = {key: i for i, key in enumerate(fields)}
    outputs: list[Any] = [None] * lanes
    pending: list[tuple[int, tuple[torch.Tensor, ...], torch.Tensor]] = []
    for lane in range(lanes):
        if issued is not None and not issued[lane]:
            continue
        args = tuple(
            pools[key].index_select(0, sources[i, lane : lane + 1])[0] for i, key in enumerate(fields)
        ) + tuple(t[lane] for t in inputs)
        if capturing:
            # Zero the gate and readout outside device_branch so skipped lanes have initialized values on replay.
            gate = torch.zeros_like(active[lane])
            output = None if result_template is None else torch.zeros_like(result_template)
            with device_branch(active[lane], share_stream=True):
                value = transition.readout(*args)
                if output is not None:
                    output.copy_(value)
                gate.copy_(transition.gate(*args).reshape(()))
            if output is None:
                # Direct callers may provide a readout of arbitrary shape. Its metadata is static.
                output = torch.zeros_like(value)
                with device_branch(active[lane], share_stream=True):
                    output.copy_(value)
            outputs[lane] = output
        else:
            outputs[lane] = transition.readout(*args)
            gate = transition.gate(*args)
            assert gate.dtype == torch.bool and gate.numel() == 1
        pending.append((lane, args, gate.reshape(()) & active[lane]))
    decisions = torch.stack([gate for _, _, gate in pending]).cpu().numpy().tolist() if eager and pending else None
    for i, (lane, args, gate) in enumerate(pending):
        if decisions is None or decisions[i]:
            with device_branch(gate, share_stream=True):
                values = transition.heavy(*args)
                for key in transition.heavy_fields:
                    index = positions[key]
                    destination = dst[index, lane : lane + 1].masked_fill(~gate.reshape(1), -1)
                    copy_pages(
                        values[key].unsqueeze(0).contiguous(), pools[key], torch.zeros_like(destination), destination
                    )
        if decisions is None or not decisions[i]:
            for key in transition.heavy_fields:
                index = positions[key]
                source, destination = src[index, lane : lane + 1], dst[index, lane : lane + 1]
                inherit = active[lane] & ~gate.reshape(1) & (destination >= 0) & (source != destination)
                with device_branch(inherit, share_stream=True):
                    copy_pages(
                        args[index].unsqueeze(0),
                        pools[key],
                        torch.zeros_like(destination),
                        destination.masked_fill(~inherit, -1),
                    )
    return tuple(outputs)
