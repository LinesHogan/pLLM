"""The vLLM model runner that hosts one pLLM workload session.

WorkloadModelRunner installs hidden taps and attaches a VllmSession; pllm.worker instantiates it and
runtime.py drives it in process.
"""

from __future__ import annotations

import os
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import torch
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from pllm.backends.vllm import compat
from pllm.backends.vllm.checkpoint import CheckpointLoader as CheckpointLoader
from pllm.backends.vllm.control import BackendCompletions, CompletionRows, control_key
from pllm.backends.vllm.hidden_taps import (
    TAPS_ENV,
    HiddenTapAnnouncement,
    HiddenTapLayout,
    HiddenTaps,
)
from pllm.backends.vllm.kv_layout import LAYOUT_ENV, install_layouts
from pllm.backends.vllm.model_shape import minicpmo_version
from pllm.backends.vllm.overlay_graph import (
    OverlayGraphRunner,
)
from pllm.backends.vllm.packed_rows import encode_mrv2_rows
from pllm.backends.vllm.position_state import POSITION_ENV, PositionCacheLayer
from pllm.backends.vllm.prefix_cache import CachePolicy
from pllm.backends.vllm.sampler import GuidedSampler
from pllm.backends.vllm.session import VllmSession
from pllm.backends.vllm.training import CausalTraining
from pllm.config import ExecutionOptions
from pllm.contracts.backend_attachment import BackendAttachment
from pllm.contracts.codec import decode_boundary
from pllm.contracts.kv_layout import KVLayout
from pllm.contracts.packed_rows import RowLabeler
from pllm.contracts.request_identity import RequestIdentity
from pllm.execution.compile_facts import BackendCompileFacts
from pllm.execution.position_state import PositionAnnouncement
from pllm.execution.ptts.slot_pools import SlotPools
from pllm.execution.state_execution import StateDiagnostics

if compat.VLLM_035:
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from pllm.backends.vllm.kv_compact import PackRequest, pack_pages
    from pllm.backends.vllm.stream_positions import StreamPositions
else:
    from vllm.v1.kv_cache_interface import KVCacheSpec

    from pllm.backends.vllm.kv_layout import sink_first

if TYPE_CHECKING:
    from pllm.execution.workload_lowering import WorkloadContext
    from pllm.workload import BackendDeployment, Workload


class WorkloadModelRunner(OverlayGraphRunner):
    """vLLM's MRv2 runner with the workload attachment slot, hidden taps and the guided sampler."""

    _guided_sampler: GuidedSampler
    hidden_taps: HiddenTaps | None = None
    hidden_layouts: tuple[HiddenTapLayout, ...] = ()
    hidden_pools: dict[tuple[str, int], SlotPools]
    position_states: tuple[tuple[str, float], ...] = ()
    position_layers: tuple[PositionCacheLayer, ...] = ()
    workload_session: VllmSession | None = None
    # Workloads installed so far; each install caches prefixes under its own index.
    installs: int = 0

    def load_model(self, load_dummy_weights: bool = False) -> None:
        if TAPS_ENV in os.environ and "MiniCPMO" in self.model_config.architectures:
            # The stock factory only parses dotted strings and defaults a missing version to 2.6.
            version = minicpmo_version(self.model_config)
            self.model_config.hf_config.update({"version": version})
        super().load_model(load_dummy_weights)
        if compat.VLLM_035:
            state = self.model_state
            self.stream_positions = (
                StreamPositions(state)
                if type(state) is DefaultModelState
                and state.mm_prefix_ranges is None
                and state.mm_pruner is None
                and state.prompt_embeds_state is None
                and not self.cache_config.enable_prefix_caching
                and self.vllm_config.kv_transfer_config is None
                else None
            )
        self.completion_targets: dict[str, CompletionRows] = {}
        self._completion_rows: dict[str, CompletionRows] = {}
        if TAPS_ENV not in os.environ:
            return
        assert self.sampler is not None
        self.sampler = self._guided_sampler = GuidedSampler(self.sampler)
        self.install_model_hooks()
        self.position_states = decode_boundary(
            os.environ.get(POSITION_ENV, '{"states": []}'), PositionAnnouncement
        ).states
        if self.position_states:
            self.decoder.replay_model("a PositionState")
            if self.cache_config.cache_dtype != "auto":
                raise ValueError("PositionState requires cache_dtype=auto in the model dtype")
        self.position_layers = tuple(
            PositionCacheLayer(1, self.model_config.get_hidden_size(), prefix=f"pllm.position.{index}.state")
            for index, _ in enumerate(
                self.position_states, self.model_config.get_num_layers(self.vllm_config.parallel_config)
            )
        )

    def install_model_hooks(self) -> None:
        """Install the logits hook and announced hidden taps before vLLM compiles the model."""
        model = self.decoder.model
        model.compute_logits = self._compute_logits
        install_layouts(self.decoder, decode_boundary(os.environ.get(LAYOUT_ENV, "[]"), tuple[KVLayout, ...]))
        announcement = decode_boundary(os.environ.get(TAPS_ENV, "{}"), HiddenTapAnnouncement)
        self.hidden_layouts = announcement.resolve_model(model)
        self.hidden_pools = {layout.tap: layout.create_pool(self.device) for layout in self.hidden_layouts}
        if not self.hidden_layouts:
            return
        self.hidden_taps = HiddenTaps(model, self.hidden_layouts, self.hidden_pools, self.device)

    def install_workload(
        self,
        workload: Workload,
        facts: BackendCompileFacts,
        options: ExecutionOptions,
        generated_kv: Literal["reuse", "isolate"],
        rank: int = 0,
        *,
        context: WorkloadContext | None = None,
    ) -> BackendInstalled:
        """Specialize, plan and bind the workload in this process and attach it: the one install path, in process
        or in each EngineCore worker."""
        facts, declaration = workload.specialize(
            facts,
            options,
            context=context,
            causal=partial(CausalTraining, self.decoder),
            # KV transfer reuses offloaded blocks by token prefix hash, so state- or position-dependent K/V
            # needs the same check as prefix caching.
            prefix_caching=bool(
                self.vllm_config.cache_config.enable_prefix_caching or self.vllm_config.kv_transfer_config
            ),
        )
        attachment = workload.plan_backend(facts, declaration)
        policy = CachePolicy.for_attachment(attachment, generated_kv, self.installs)
        self.installs += 1
        declaration.tensor_parallel_rank = rank
        self.attach_workload(
            workload.bind_backend(
                facts,
                attachment,
                declaration,
                is_output_rank=rank == 0,
                map_host=get_accelerator_view_from_cpu_tensor,
            ),
            policy,
        )
        return BackendInstalled(facts, attachment, policy)

    def attach_workload(
        self,
        deployment: BackendDeployment,
        cache_policy: CachePolicy,
    ) -> None:
        spec = deployment.attachment.spec
        if deployment.attachment.probe.position_states != self.position_states:
            raise ValueError("PositionState schema changed; create a new engine with this workload")
        sampler = self._guided_sampler if spec.sampler else None
        session = VllmSession(
            deployment,
            self.decoder,
            sampler,
            self.max_num_reqs,
            self.hidden_taps,
            self.position_layers,
            self.cache_config.block_size,
            cache_policy=cache_policy,
        )
        self.workload_session = session
        try:
            self.finish_overlay_graphs(session.attachment)
        except Exception:
            session.close()
            self.workload_session = None
            raise

    def detach_workload(self, *, closing: bool = False) -> None:
        """Drain the session at engine shutdown. Replacing it requires an idle driver."""
        session = self.require_session()
        if not closing:
            session.driver.require_idle()
        session.close()
        self.workload_session = None

    def require_session(self) -> VllmSession:
        session = self.workload_session
        assert session is not None
        return session

    def stage_completions(self, command: BackendCompletions) -> None:
        """Start collecting each request's final sampled hidden row."""
        _ = self.decoder
        for request_id, _ in command.requests:
            if request_id in self.completion_targets:
                raise ValueError(f"completion request {request_id} is already staged")
        for key, length in command.requests:
            target = self.completion_targets[key] = CompletionRows(length, key)
            if length:
                self._completion_rows[key] = target

    def finish_completions(self, command: BackendCompletions, rank: int) -> bytes:
        """Release this caller's targets and encode the output rank's sampled rows."""
        rows: list[CompletionRows] = []
        for key, _ in command.requests:
            target = self.completion_targets.pop(key, None)
            if target is not None:
                self._completion_rows.pop(target.request_id, None)
                if self.workload_session is not None:
                    request_ids = () if target.request_id == key else (target.request_id,)
                    self.workload_session.discard_decisions(request_ids, generation=key)
                rows.append(target)
            elif not command.discard:
                raise ValueError(f"completion request {key} was not staged")
        return CompletionRows.encode(rows) if rank == 0 and not command.discard else b""

    def _capture_completions(self, hidden: torch.Tensor, batch: InputBatch, sampled: SamplerOutput) -> None:
        if not self._completion_rows.keys() & batch.req_ids:
            return
        labeler = RowLabeler()
        for key, slot in zip(batch.req_ids, batch.idx_mapping_np, strict=True):
            labeler.admit(RequestIdentity(key, 0, 0))
            labeler.bind(key, int(slot), self.max_num_reqs)
        rows = encode_mrv2_rows(
            batch, self.req_states.prompt_len.np[batch.idx_mapping_np], labeler, step_id=0, keep=False
        )
        for index, offset in enumerate(rows.row_batch.token_offsets[rows.packed_indices]):
            target = self._completion_rows.get(batch.req_ids[index])
            if target is not None:
                packed = int(rows.packed_indices[index])
                target.record(int(offset), hidden[packed], sampled.sampled_token_ids[index])

    def _compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        session = self.workload_session
        if session is None:
            return self.decoder.compute_logits(hidden_states)
        return session.compute_logits(hidden_states)

    if not compat.VLLM_035:

        def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
            """Keep prompt-sink groups separate so full-attention blocks cannot be reclaimed."""
            return sink_first(super().get_kv_cache_spec())

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager[Any, bool | None] | None = None,
        extensible: bool = False,
    ) -> None:
        """Validate the admitted allocation layout once before binding route state."""
        if self.position_states:
            transfer = self.vllm_config.kv_transfer_config
            if transfer is not None and transfer.kv_connector not in (
                "OffloadingConnector",
                "SimpleCPUOffloadConnector",
            ):
                raise ValueError(
                    "PositionState cannot use LMCache or remote transfer; use OffloadingConnector or SimpleCPUOffloadConnector in batched mode"
                )
            if len(kv_cache_config.kv_cache_groups) != 1 or self.cache_config.prefix_match_unit not in (
                None,
                self.cache_config.block_size,
            ):
                raise ValueError("PositionState requires one KV group with whole allocation-block prefix hits")
        super().initialize_kv_cache(kv_cache_config, is_profiling, kv_cache_allocation_context, extensible)

    def capture_model(self, *, profile_only: bool = False) -> int:
        """Capture and warm up with no hidden-slot or decode-overlay destinations, including deferred capture."""
        if self.hidden_taps is not None:
            self.hidden_taps.clear()
        if self.workload_session is not None and self.workload_session.parameter_overlay is not None:
            self.workload_session.parameter_overlay.deactivate_decode()
        return super().capture_model(profile_only=profile_only)

    if compat.VLLM_035:

        @torch.inference_mode()
        def pack_kv(self, command: PackRequest) -> None:
            positions = self.stream_positions
            (group,) = self.kv_cache_config.kv_cache_groups
            if positions is None or not all(
                type(spec) is AttentionSpec and spec.tokens_per_state == 1 and spec.dtype == self.dtype
                for spec in group.kv_cache_specs.values()
            ):
                raise ValueError("KV compaction requires dense MRv2 attention without pruning or prefix reuse")
            slot = self.req_states.req_id_to_index[command.request_id]
            # A stopped async turn can still have stale decode work on the GPU.
            torch.cuda.synchronize(self.device)
            try:
                # KV sharing can expose the same pages under multiple layer names.
                caches = {cache.data_ptr(): cache for cache in self.kv_caches}
                pack_pages(tuple(caches.values()), command.plan, command.block_ids)
            finally:
                torch.cuda.synchronize(self.device)
            positions.compact(slot, command.plan.dropped_tokens)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        """Bind interned identities to vLLM slots only when requests enter its persistent state."""
        if compat.VLLM_035 and self.stream_positions is not None:
            self.stream_positions.before_add(scheduler_output.scheduled_new_reqs, self.req_states.req_id_to_index)
        super().add_requests(scheduler_output)
        if self.completion_targets:
            for request in scheduler_output.scheduled_new_reqs:
                target = self.completion_targets.get(control_key(request.sampling_params))
                if target is not None:
                    target.request_id = request.req_id
                    slot = self.req_states.req_id_to_index[request.req_id]
                    target.prompt_length = int(self.req_states.prompt_len.np[slot])
                    self._completion_rows[request.req_id] = target
        session = self.workload_session
        if session is not None:
            for request in scheduler_output.scheduled_new_reqs:
                session.driver.labeler.bind(
                    request.req_id, self.req_states.req_id_to_index[request.req_id], self.req_states.max_num_reqs
                )

    def prepare_attn(self, input_batch: InputBatch) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Publish the step's rows to the session.

        vLLM calls this once per real step, right after prepare_inputs built the InputBatch; unlike
        prepare_inputs its signature is the same on every supported vLLM release.
        """
        session = self.workload_session
        if session is not None:
            driver = session.driver
            rows = encode_mrv2_rows(
                input_batch,
                self.req_states.prompt_len.np[input_batch.idx_mapping_np],
                driver.labeler,
                step_id=driver.next_step_id,
                keep=driver.preemption == "keep",
                stream_shift=self.stream_positions.stream_shift[input_batch.idx_mapping_np]
                if compat.VLLM_035 and self.stream_positions is not None
                else None,
            )
            with driver.step_scope(rows.row_batch):
                if session.input_tokens is not None:
                    session.prepare_tokens(
                        self.req_states.all_token_ids.gpu,
                        tuple(int(index) for index in input_batch.idx_mapping_np),
                        input_batch.query_start_loc,
                        input_batch.positions,
                        input_batch.num_tokens,
                    )
                session.prepare_input(rows)
        return super().prepare_attn(input_batch)

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        arguments = (
            scheduler_output,
            intermediate_tensors,
            dummy_run,
            skip_attn_for_dummy_run,
            is_profile,
            context_len,
            valid_dummy_state_slots,
            randomize_inputs,
        )
        session = self.workload_session
        if session is None or dummy_run or is_profile:
            if self.hidden_taps is not None:
                self.hidden_taps.clear()
            if session is not None and session.parameter_overlay is not None:
                session.parameter_overlay.deactivate_decode()
            return super().execute_model(*arguments)
        try:
            session.before_execute(scheduler_output, self.completion_targets.keys())
            return super().execute_model(*arguments)
        except Exception:
            session.abort_active()
            raise

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        session = self.workload_session
        try:
            sampled = super().sample(hidden_states, input_batch, grammar_output)
            if self.completion_targets:
                self._capture_completions(hidden_states, input_batch, sampled[0])
            if session is not None:
                session.complete_sampler()
        except Exception:
            if session is not None:
                session.abort_active()
            raise
        return sampled

    def sample_tokens(
        self,
        grammar_output: GrammarOutput | None,
    ) -> AsyncOutput | ModelRunnerOutput | None:
        session = self.workload_session
        if session is None:
            return super().sample_tokens(grammar_output)
        try:
            output = super().sample_tokens(grammar_output)
            session.commit_token()
        except Exception:
            session.abort_active()
            raise
        return output

    def shutdown(self) -> None:
        if self.workload_session is not None:
            self.detach_workload(closing=True)
        super().shutdown()


@dataclass(frozen=True, slots=True)
class BackendWorkerState:
    process_id: int
    diagnostics: StateDiagnostics


@dataclass(frozen=True, slots=True)
class BackendInstall:
    """The probed facts, options and pickled workload a worker installs from."""

    facts: BackendCompileFacts
    options: ExecutionOptions
    definition: str
    generated_kv: Literal["reuse", "isolate"]


@dataclass(frozen=True, slots=True)
class BackendInstalled:
    """What an install planned, for the driver's handle; tensor-parallel ranks must agree on it."""

    facts: BackendCompileFacts
    attachment: BackendAttachment
    cache_policy: CachePolicy
