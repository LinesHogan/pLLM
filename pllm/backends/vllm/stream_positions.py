"""Keep physical slot addressing separate from rotary and workload coordinates."""

from dataclasses import replace

import numpy as np
import torch
from vllm.multimodal.inputs import MultiModalFeatureSpec

from pllm.backends.vllm import compat


def suffix_features(features: list[MultiModalFeatureSpec], prefix: int) -> list[MultiModalFeatureSpec]:
    """Give M-RoPE only new media, with offsets relative to the pending tail."""
    return [
        replace(feature, mm_position=replace(feature.mm_position, offset=feature.mm_position.offset - prefix))
        for feature in features
        if feature.mm_position.offset >= prefix
    ]


def resume_positions(relative: torch.Tensor, prefix: int, delta: int) -> tuple[torch.Tensor, int]:
    """The old rotary cursor is invariant under shortening KV and increasing delta equally."""
    positions = relative + (prefix + delta)
    return positions, int(positions.max()) + 1 - (prefix + relative.shape[1])


def shifted_positions(
    physical: torch.Tensor, slots: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    rows = torch.arange(len(physical), device=physical.device, dtype=starts.dtype)
    requests = torch.searchsorted(starts[1:], rows, right=True)
    return physical + offsets[slots[requests]]


if compat.VLLM_035:
    from vllm.model_executor.models.interfaces import SupportsMRoPE
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu.states import RequestState

    class StreamPositions:
        """Transfer coordinates across MRv2's remove/re-add on each streaming turn."""

        def __init__(self, state: DefaultModelState) -> None:
            self.state = state
            self.stream_shift = np.zeros(state.max_num_reqs, dtype=np.int32)
            self.resuming: dict[str, tuple[int, int]] = {}
            self.native_add = state.add_request
            state.add_request = self.add_request
            if state.rope_state is None:
                self.positions = torch.zeros(state.max_num_tokens, device=state.device, dtype=torch.long)
                self.offsets = torch.zeros(state.max_num_reqs, device=state.device, dtype=torch.long)
                state.prepare_inputs = self.prepare_inputs
                state.prepare_dummy_inputs = self.prepare_dummy_inputs

        def compact(self, slot: int, dropped: int) -> None:
            self.stream_shift[slot] += dropped
            rope = self.state.rope_state
            if rope is not None:
                # old_len + old_delta == new_len + new_delta, even if compacted twice.
                rope.prefill_delta.np[slot] += dropped

        def before_add(self, requests: list[NewRequestData], slots: dict[str, int]) -> None:
            for req in requests:
                slot = slots.get(req.req_id)
                if slot is not None and (shift := int(self.stream_shift[slot])):
                    delta = self.state.get_mrope_position_delta(slot)
                    self.resuming[req.req_id] = shift, delta or 0

        def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
            shift, delta = self.resuming.pop(new_req_data.req_id, (0, 0))
            self.stream_shift[req_index] = shift
            rope = self.state.rope_state
            if rope is None:
                self.offsets[req_index] = shift
            if not shift or rope is None:
                self.native_add(req_index, new_req_data)
                return
            # DefaultModelState's only add operation for this configuration is
            # M-RoPE initialization. Never parse partially retained placeholders.
            prefix = new_req_data.num_computed_tokens
            model = self.state.model
            assert isinstance(model, SupportsMRoPE)
            relative, _ = model.get_mrope_input_positions(
                new_req_data.prefill_token_ids[prefix:], suffix_features(new_req_data.mm_features, prefix)
            )
            positions, next_delta = resume_positions(relative, prefix, delta)
            rope.prefill_delta.np[req_index] = next_delta
            for dim, row in enumerate(positions):
                rope.prefill_positions.stage_write(rope.num_dims * req_index + dim, prefix, row.numpy())

        def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, torch.Tensor | None]:
            count = input_batch.num_tokens
            physical = input_batch.positions[:count]
            if self.stream_shift[input_batch.idx_mapping_np].any():
                physical = shifted_positions(
                    physical,
                    input_batch.idx_mapping,
                    input_batch.query_start_loc[: input_batch.num_reqs + 1],
                    self.offsets,
                )
            self.positions[:count].copy_(physical)
            return {"positions": self.positions[: input_batch.num_tokens_after_padding]}

        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, torch.Tensor]:
            return {"positions": self.positions[:num_tokens]}
