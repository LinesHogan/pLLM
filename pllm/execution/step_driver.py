"""The order of one engine step over a StateExecution: what runs before, inside and after the model forward.

StepDriver is the one place that sequences requests and steps on the model timeline. VllmSession translates vLLM's
runner callbacks into its calls, pllm.testing.check drives its CPU decoder through the same calls and the
reservation oracle replays schedules through it. Model-free steps (host training, unit tests) run every anchor of
their own timeline with StateExecution.step instead.
"""

from __future__ import annotations

from collections.abc import Collection, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
from traceback import extract_tb
from typing import TYPE_CHECKING, Literal

import torch

from pllm.contracts.backend_attachment import BackendAttachment
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.host_batch import HostBatch, HostBatchValidator, StateImport, WeightedCEBatch, map_host_batch
from pllm.contracts.packed_rows import PackedPhaseRowBatch, PackedSamplerRowBatch, RowLabeler
from pllm.contracts.request_identity import RequestIdentity, RequestKeyField, prompt_rows
from pllm.contracts.sampler import SamplerFeedback
from pllm.contracts.semantic_graph import HostServiceInputSource, StateEffectKind, StateScope, TaskId
from pllm.execution.cuda_stream import CudaStreamReadiness
from pllm.execution.model_sites import state_inputs
from pllm.execution.preemption import preemption_policy
from pllm.execution.ptts.request_state import RequestStateKey, RouteBranch
from pllm.execution.ptts.slot_pools import SlotPools, Slots
from pllm.execution.state_execution import (
    HeldInput,
    ProjectionResiduals,
    StateExecution,
    StateTaskContext,
)
from pllm.execution.state_feed import Feed, FeedReceiver, ReadonlyStepAbsent, ReadonlyStepEnd
from pllm.execution.step_input import StepInput

if TYPE_CHECKING:
    from pllm.contracts.semantic_graph import AnchorId
    from pllm.execution.tensor_frame import TensorOutput
    from pllm.execution.tensor_program import FunctionMath


class StepOpen(Enum):
    """When a step's state invocation opens, decided once from what the model forward reads."""

    # Nothing in the forward reads the step's state: open once the forward produced the step's inputs, on steps
    # with rows a hidden tap keeps.
    AFTER_FORWARD = "after_forward"
    # As AFTER_FORWARD, on every step: a sampler method without hidden inputs reads rows no hidden tap keeps.
    AFTER_EVERY_FORWARD = "after_every_forward"
    # Model effects, token history, a custom forward or host-batch training read the step before the forward.
    BEFORE_FORWARD = "before_forward"
    # An exact overlay trains inside the forward: open before it, with inputs arriving in projection parts.
    IN_FORWARD = "in_forward"

    @staticmethod
    def of(attachment: BackendAttachment, math: FunctionMath) -> StepOpen:
        graph, spec = attachment.plan.semantic_graph, attachment.spec
        custom_forward = graph.custom_forward_task is not None
        if graph.updates_in_forward and not (spec.in_forward is not None and custom_forward):
            return StepOpen.IN_FORWARD
        rewrites, attention = math.model_sites, math.attention
        reads = (
            spec.overlay_bindings
            or spec.activation_bindings
            or spec.route_bounds
            or custom_forward
            or graph.trains_on_batch
            or graph.input_token_history >= 0
            or attention is not None
            and attention.facts
            or state_inputs(rewrites, attention)
            or any(rewrite.results or rewrite.memory is not None for rewrite in rewrites)
        )
        if reads:
            return StepOpen.BEFORE_FORWARD
        tasks = {task.symbol: task for task in graph.tasks}
        untapped = any(
            not any(graph.hidden_phases(port.source) for port in tasks[sampler.task].inputs) for sampler in spec.sampler
        )
        return StepOpen.AFTER_EVERY_FORWARD if untapped else StepOpen.AFTER_FORWARD


@dataclass(slots=True)
class ActiveStep:
    """The step between `begin` and `commit`: its rows, its invocation once open and whether the forward is over."""

    rows: PackedSamplerRowBatch
    context: StateTaskContext | None = None
    forward_done: bool = False


@dataclass(frozen=True, slots=True)
class TrainStep:
    """Loss and owned parameter snapshots from a host batch update on an attached engine."""

    loss: torch.Tensor | None
    parameters: Mapping[str, torch.Tensor]


@dataclass(slots=True)
class _Trial:
    control_key: str
    committed_prefix: int
    routes: tuple[str, str]
    branch: RouteBranch | None
    child: RequestIdentity | None = None


def _trial_isolation_error(execution: StateExecution, attachment: BackendAttachment) -> str | None:
    """Check static state-scope isolatability once at driver creation rather than per trial."""
    graph = attachment.plan.semantic_graph
    written = {
        effect.resource
        for task in graph.tasks
        if not any(isinstance(port.source, HostServiceInputSource) for port in task.inputs)
        for effect in task.effects
        if effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH)
    }
    # Only route-keyed RequestState is CoW-forked; non-route mutable or step-written instance state cannot roll back.
    for state in execution.directory.states:
        if state.scope is StateScope.REQUEST:
            if RequestKeyField.ROUTE not in state.key_fields and (not state.immutable or state.resource in written):
                return (
                    f"speculative trials only support route-keyed mutable RequestState; add 'route' to {state.resource}"
                )
        elif state.resource in written:
            return f"speculative trials cannot isolate step-written InstanceState {state.resource}; use route-keyed RequestState"
    return None


class StepDriver:
    """Requests and steps of one attached workload, in the order the engine runs them.

    Per generate call: `stage`, then per engine step `schedule`, `begin`, the forward (whose effects call `anchor`
    and `part`), `after_forward`, `sample`, `commit`; `finish_call` retires the call's requests.
    """

    def __init__(
        self,
        execution: StateExecution,
        attachment: BackendAttachment,
    ) -> None:
        self.execution = execution
        self.attachment = attachment
        self._batch_validator = HostBatchValidator.for_attachment(attachment)
        self.open = StepOpen.of(attachment, execution.math)
        self.preemption: Literal["keep", "reset"] = preemption_policy(attachment, execution.math.model_sites)
        self._recompute_rejection = attachment.plan.schedule.recompute_rejection
        graph = attachment.plan.semantic_graph
        self._tapped_phases = frozenset(resource.phase for resource in attachment.probe.hidden_resources)
        if attachment.spec.decision is not None:
            self._tapped_phases |= {attachment.spec.decision.phase}
        imported = graph.host_state(StateImport.schema)
        self._request_import = imported is not None and imported.scope is StateScope.REQUEST
        self.receiver: FeedReceiver | None = None
        if execution.feeds:
            (binding,) = execution.feeds
            self.receiver = FeedReceiver(execution.arena, binding)
        self.labeler = RowLabeler()
        self.admitted: dict[str, RequestIdentity] = {}
        self._pending: dict[str, RequestIdentity] = {}
        self._pending_frontiers: dict[str, int] = {}
        self._trials: dict[str, _Trial] = {}
        self._trial_keys: dict[str, str] = {}
        self._trial_error = _trial_isolation_error(execution, attachment)
        self._has_route_state = any(
            RequestKeyField.ROUTE in state.key_fields for state in execution.directory.request_states
        )
        self._online_imports: dict[str, StateImport[torch.Tensor]] = {}
        self._host_batch: HostBatch[torch.Tensor] | None = None
        self._import_rows: dict[str, int] = {}
        self.step: ActiveStep | None = None
        self.next_step_id = 0
        self._failed = False
        self._sync_widths: dict[int, int] | None = None
        self._steady = False
        self.steady_steps = 0

    # Requests.

    def stage(
        self,
        identities: tuple[RequestIdentity, ...],
        batch: HostBatch[torch.Tensor] | None,
        samples_per_prompt: int = 1,
    ) -> None:
        """Stage one generate call's requests and the host batch its first step trains on."""
        self._require_live()
        assert not self.admitted, "generate stages a call's inputs after the previous call retired"
        self._host_batch = batch
        self._import_rows = prompt_rows(identities, samples_per_prompt)
        self._pending = {identity.request_id: identity for identity in identities}

    def is_staged(self, request_id: str) -> bool:
        """Whether `request_id` is staged and awaiting its first scheduled step."""
        return request_id in self._pending

    def has_trial_key(self, control_key: str) -> bool:
        return control_key in self._trial_keys

    def trial_control_key(self, trial_id: str) -> str | None:
        trial = self._trials.get(trial_id)
        return None if trial is None else trial.control_key

    def begin_trial(
        self, trial_id: str, parent_route: str, child_route: str, committed_prefix: int, control_key: str
    ) -> int:
        """Reserve private route roots before the engine assigns the child request ID."""
        self._require_live()
        if self.step is not None:
            raise RuntimeError("begin a trial between model steps")
        if not trial_id or trial_id in self._trials or not control_key or control_key in self._trial_keys:
            raise ValueError("trial ID and control key must be non-empty and unique")
        if not parent_route or not child_route or parent_route == child_route:
            raise ValueError("trial needs distinct non-empty parent and child routes")
        # Promoting any trial restarts the parent at a non-zero frontier, which only preemption='keep' masks.
        if type(committed_prefix) is not int or committed_prefix < 0 or self.preemption != "keep":
            raise ValueError("trial needs a non-negative prefix and preemption='keep' for replay")
        if self._trial_error is not None:
            raise ValueError(self._trial_error)
        branch = None
        if self._has_route_state:
            parent = RequestIdentity(f"__parent__:{trial_id}", 0, 0, parent_route)
            child = RequestIdentity(f"__child__:{trial_id}", 0, 0, child_route)
            branch = self.execution.directory.fork_route(parent, child)
        self._trials[trial_id] = _Trial(control_key, committed_prefix, (parent_route, child_route), branch)
        self._trial_keys[control_key] = trial_id
        return 0 if branch is None else len(branch.child_refs)

    def promote_trial(self, trial_id: str) -> int:
        """Commit every private route resource, returning the number of roots moved."""
        self._require_live()
        return self._finish_trial(trial_id, promote=True)

    def discard_trial(self, trial_id: str) -> None:
        self._finish_trial(trial_id, promote=False)

    def _finish_trial(self, trial_id: str, *, promote: bool) -> int:
        if self.step is not None:
            raise RuntimeError("finish a trial between model steps")
        trial = self._trials.get(trial_id)
        if trial is None:
            raise ValueError("trial is not live")
        if trial.child is not None:
            self.retire_online(trial.child.request_id)
        branch = trial.branch
        if branch is not None:
            directory = self.execution.directory
            if promote:
                directory.promote(branch)
            else:
                directory.discard(branch)
        del self._trials[trial_id]
        del self._trial_keys[trial.control_key]
        self.execution.arena.collect_completed()
        return 0 if branch is None else len(branch.child_refs)

    def release_route(self, route: str) -> int:
        """Release a dormant route without draining unrelated requests."""
        self._require_live()
        if self.step is not None:
            raise RuntimeError("release a route between model steps")
        if not route:
            raise ValueError("provide a non-empty route")
        if any(route in trial.routes for trial in self._trials.values()):
            raise RuntimeError(f"finish the active trial before releasing route {route!r}")
        if any(
            identity.route == route for requests in (self._pending, self.admitted) for identity in requests.values()
        ):
            raise RuntimeError(f"finish pending or admitted requests before releasing route {route!r}")
        count = self.execution.directory.release_route(route)
        self.execution.arena.collect_completed()
        return count

    def retire_online(self, request_id: str) -> None:
        """An idle engine may defer finished_req_ids until its next scheduled batch."""
        if self.step is not None:
            raise RuntimeError("retire a request between model steps")
        if identity := self.admitted.get(request_id):
            self._retire((identity,))
        self._pending.pop(request_id, None)
        self._pending_frontiers.pop(request_id, None)
        self.discard_online_import(request_id)
        if not self.admitted and not self._pending:
            self.execution.release_history()
            self.execution.arena.collect_completed()

    def stage_online(self, identity: RequestIdentity, *, import_key: str = "", frontier: int = 0) -> None:
        """Stage one newly arriving online request without disturbing already running requests."""
        self._require_live()
        if identity.request_id in self._pending or identity.request_id in self.admitted:
            raise ValueError(f"duplicate online request {identity.request_id}")
        if type(frontier) is not int or frontier < 0 or (frontier > 0 and self.preemption != "keep"):
            raise ValueError("replay frontier needs a non-negative integer and preemption='keep'")
        for state in self.execution.directory.request_states:
            RequestStateKey.project(identity, state.key_fields)
        trial_id = self._trial_keys.get(import_key)
        if trial_id is not None:
            trial = self._trials[trial_id]
            if trial.child is not None:
                raise ValueError("trial child already bound")
            if trial.branch is not None:
                trial.branch = self.execution.directory.bind_branch(trial.branch, identity)
            trial.child = identity
            frontier = trial.committed_prefix
        if frontier or trial_id:
            self._pending_frontiers[identity.request_id] = frontier
        if import_key and (update := self._online_imports.pop(import_key, None)) is not None:
            self._online_imports[identity.request_id] = update
        self._pending[identity.request_id] = identity

    def stage_online_import(self, request_id: str, update: StateImport[torch.Tensor]) -> None:
        """Stage one request's import before the scheduler sees its internal id."""
        self._require_live()
        self._validate_batch(update, prompt_count=1)
        if request_id in self._online_imports or request_id in self.admitted:
            raise ValueError(f"duplicate online import for {request_id}")
        self._online_imports[request_id] = update

    def discard_online_import(self, request_id: str) -> None:
        """Drop an import when submission is cancelled before admission."""
        self._online_imports.pop(request_id, None)

    def _stream(self) -> torch.cuda.Stream | None:
        device = self.execution.device
        return torch.cuda.current_stream(device) if device.type == "cuda" else None

    def _validate_batch(self, batch: HostBatch[torch.Tensor], *, prompt_count: int = 0) -> None:
        self._batch_validator.validate(batch, prompt_count=prompt_count)

    def _run_import(self, update: StateImport[torch.Tensor], identities: tuple[RequestIdentity, ...]) -> None:
        value = StateImport(tuple(tensor.to(self.execution.device) for tensor in update.values))
        self.execution.run_batch(
            StepInput.of_batch(
                value,
                identities=identities,
                import_rows={identity.request_id: 0 for identity in identities},
                force_import=True,
            ),
            self._stream(),
        )

    def import_state(self, update: StateImport[torch.Tensor], *, route: str = "") -> int:
        """Publish an instance or route update and return the published version."""
        self._require_live()
        if self.step is not None:
            raise RuntimeError("submit state imports between model steps")
        self._validate_batch(update, prompt_count=1)
        state = self.attachment.plan.semantic_graph.host_state(StateImport.schema)
        assert state is not None
        identities: tuple[RequestIdentity, ...] = ()
        if state.scope is StateScope.REQUEST:
            if state.key_fields != (RequestKeyField.ROUTE,) or not route:
                raise ValueError("import_state needs a nonempty route and RequestState keyed only by route")
            identities = (RequestIdentity(f"__route__:{route}", 0, 0, route=route),)
        elif route:
            raise ValueError("omit route when importing InstanceState")
        directory = self.execution.directory
        temporary = bool(identities) and not directory.has_address(identities)
        if temporary:
            self.execution.admit(identities, self._stream())
        try:
            self._run_import(update, identities)
            states = directory.states if identities else directory.instance_states
            return self.execution.latest(identities)[states.index(state)].version_id
        finally:
            if temporary:
                self.execution.retire(identities)

    def train_batch(self, batch: HostBatch[torch.Tensor]) -> TrainStep:
        """Train between model steps and snapshot the instance fields the batch updates."""
        self._require_live()
        if self.step is not None:
            raise RuntimeError("submit training batches between model steps")
        if isinstance(batch, StateImport) or self.attachment.plan.semantic_graph.training_mode not in (
            "batch",
            "weighted_batch",
        ):
            raise ValueError("train_batch needs a workload with a host batch training method")
        if isinstance(batch, WeightedCEBatch) and batch.keys:
            raise ValueError("use generate(batch=...) for training keyed request state")
        self._validate_batch(batch)
        value = map_host_batch(batch, lambda tensor: tensor.to(self.execution.device))
        assert value is not None
        stream = self._stream()
        result = self.execution.run_batch(StepInput.of_batch(value), stream)
        fields = self.attachment.spec.batch_fields
        parameters: dict[str, torch.Tensor] = {}
        for state, ref in zip(self.execution.directory.instance_states, self.execution.latest(()), strict=True):
            views = [(name, view) for resource, name, view in fields if resource == state.resource]
            if views:
                tensors = self.execution.snapshot(ref, stream)
                parameters.update((name, view.read(tensors[view.field]).clone()) for name, view in views)
        return TrainStep(result.loss, parameters)

    def schedule(self, finished: Collection[str], preempted: Collection[str], new: Iterable[str]) -> None:
        """Before a step: retire finished requests, apply the preemption policy and admit newly scheduled ones."""
        self._require_live()
        execution = self.execution
        execution.arena.collect_completed()
        retired = tuple(self.admitted[request] for request in sorted(self.admitted.keys() & finished))
        self._retire(retired)
        for request in finished:
            self._pending.pop(request, None)
            self._pending_frontiers.pop(request, None)
            self.discard_online_import(request)
        if self.preemption == "reset":
            self._preempt(preempted)
        admitted = tuple(self._pending[request] for request in new if request not in self.admitted)
        if not admitted:
            if (retired or finished) and not self.admitted and not self._pending:
                execution.release_history()
                execution.arena.collect_completed()
            return
        if execution.directory.request_states:
            execution.admit(admitted, self._stream(), pin_instances=False)
        for identity in admitted:
            self.labeler.admit(identity, frontier=self._pending_frontiers.pop(identity.request_id, 0))
            self.admitted[identity.request_id] = identity
            self._pending.pop(identity.request_id)
        for identity in admitted:
            if (update := self._online_imports.pop(identity.request_id, None)) is not None:
                self._run_import(update, (identity,) if self._request_import else ())

    def _preempt(self, requests: Collection[str]) -> None:
        identities = tuple(self.admitted[request] for request in sorted(self.admitted.keys() & requests))
        if not identities:
            return
        if self._recompute_rejection is not None:
            self._failed = True
            raise RuntimeError(
                "vLLM preempted a request and would recompute its history; "
                f"{self._recompute_rejection}. To avoid preemption, give vLLM more KV cache "
                "(gpu_memory_utilization) or fewer concurrent sequences (max_num_seqs)"
            )
        self._retire(identities)
        self._pending.update((identity.request_id, identity) for identity in identities)

    def _retire(self, identities: tuple[RequestIdentity, ...]) -> None:
        execution = self.execution
        held = (
            identities
            if execution.directory.request_states
            else tuple(identity for identity in identities if execution.directory.has_inference_pin(identity))
        )
        if held:
            # Released pages remain fenced in the arena. Finishing a subset of the
            # requests must not make the host wait for unrelated side-stream work.
            execution.retire(held)
        for identity in identities:
            self.admitted.pop(identity.request_id)
            self.labeler.retire(identity)

    def finish_call(self, *, wait: bool = False) -> None:
        """Retire every request of the generate call."""
        self.execution.release_history()
        self._retire(tuple(self.admitted[request] for request in sorted(self.admitted)))
        self._pending.clear()
        self._pending_frontiers.clear()
        self._online_imports.clear()
        self.execution.arena.collect_completed(wait=wait)

    def require_idle(self) -> None:
        """Workload replacement cannot discard admitted or staged requests."""
        if self.step is not None or self.admitted or self._pending or self._trials:
            raise RuntimeError("finish or abort active requests before replacing the workload")

    def feed(self, name: str) -> Feed:
        """The declared writer of a fed state, obtained while the consumer is idle."""
        if self.receiver is None or self.next_step_id or self.step is not None:
            raise RuntimeError("declare a fed state and obtain its writer before generate")
        return self.receiver.take(name)

    def release(self) -> None:
        """After the last call's `finish_call`: retire the instance and dormant states too."""
        execution = self.execution
        for trial_id in tuple(self._trials):
            self.discard_trial(trial_id)
        if execution.directory.instance_states:
            execution.retire((), wait=True)
        if execution.directory.request_states:
            execution.retire_dormant(wait=True)

    def close(self) -> None:
        try:
            self.execution.close()
        finally:
            if self.receiver is not None:
                self._failed = True
                self.execution.discard_borrows()
                self.receiver.close()

    def _require_live(self) -> None:
        if self._failed:
            raise RuntimeError("this engine stopped after an earlier error; create a new one with pllm.make_llm")

    # One step.

    def begin(self, value: StepInput, stream: torch.cuda.Stream | None) -> StateTaskContext | None:
        """Start a step on `value`'s rows; open its invocation now when the forward reads it."""
        self._require_live()
        self.next_step_id += 1
        rows = value.sampler_rows
        step = self.step = ActiveStep(rows)
        execution = self.execution
        if self.open in (StepOpen.AFTER_FORWARD, StepOpen.AFTER_EVERY_FORWARD):
            return None
        held_input = self._receive_feed(rows, stream)
        step.context = execution.start_step(self._staged(value), stream, held_input=held_input, retain_gradients=False)
        self._consume_host_batch()
        execution.advance_to(step.context, "request.prepare")
        self._pin_pending_instances(rows, stream)
        return step.context

    def _pin_pending_instances(self, rows: PackedSamplerRowBatch, stream: torch.cuda.Stream | None) -> None:
        # Offline publication precedes admission; existing request pins remain unchanged.
        execution = self.execution
        pending = tuple(
            identity
            for identity in sorted(
                rows.identities, key=lambda item: (item.request_id, item.prompt_index, item.sample_index)
            )
            if execution.directory.pinned_states and not execution.directory.has_inference_pin(identity)
        )
        if pending:
            execution.pin_admitted(pending, stream)

    def _receive_feed(self, rows: PackedSamplerRowBatch, stream: torch.cuda.Stream | None) -> HeldInput | None:
        if self.receiver is None:
            return None
        try:
            received = self.receiver(rows, stream)
            assert received.step_id == rows.step_id
            if isinstance(received, (ReadonlyStepAbsent, ReadonlyStepEnd)):
                reason = "end" if isinstance(received, ReadonlyStepEnd) else "absent"
                return self.execution.stage_hold(tuple(rows.identities), reason, step_id=rows.step_id)
            # Ownership becomes the execution's pending borrow.
            self.execution.stage_readonly(received.roots)
            return None
        except BaseException:
            self._failed = True
            raise

    def anchor(self, context: StateTaskContext, anchor: AnchorId) -> None:
        """Run an anchor the model forward reaches (a custom forward's)."""
        with self._checked():
            self.execution.execute_anchor(context, anchor)

    def part(self, context: StateTaskContext, value: StepInput, task: TaskId, *, complete: bool) -> ProjectionResiduals:
        """Run one projection segment of an in-forward update."""
        with self._checked():
            return self.execution.execute_part(context, value, task, complete=complete)

    def after_forward(
        self,
        value: StepInput,
        stream: torch.cuda.Stream | None,
        holds: tuple[tuple[SlotPools, Slots], ...] = (),
    ) -> None:
        """Hand the forward's outputs to the step and run it up to the sampler; `holds` keep producer slots alive
        for the step's readers. A step whose forward produced nothing the workload reads ends here."""
        step = self.step
        if step is None or step.forward_done:
            return
        step.forward_done = True
        execution = self.execution
        value = self._staged(value)
        with self._checked():
            if step.context is None:
                if self.open is StepOpen.AFTER_FORWARD and not self._tapped(step.rows.row_batch):
                    self.step = None
                    return
                overlap = execution.post_sample
                if overlap is not None and not overlap.lag:
                    stream = overlap.stream
                history = () if overlap is None else overlap.history
                step.context = execution.start_step(value, stream, history=history, retain_gradients=False)
                self._consume_host_batch()
            elif step.context.value is None or value.hidden is not None or value.operands:
                readiness = None if stream is None else CudaStreamReadiness(stream)
                execution.submit_input(step.context, value, readiness)
            if holds:
                step.context.hold_slots(holds)
            execution.advance_to(step.context, "sampler.pre_draw")

    def _consume_host_batch(self) -> None:
        """Instance states train on a host batch once per generate call; request imports reach each request's
        first step, so their batch stays until every staged request was admitted."""
        if not self._pending or self.execution.directory.instance_states and not self._request_import:
            self._host_batch = None

    def _tapped(self, rows: PackedPhaseRowBatch) -> bool:
        """Whether the forward produced rows a hidden tap keeps; a step without them has nothing to run."""
        return HiddenPhase.ALL in self._tapped_phases or any(
            (rows.phases == int(phase is HiddenPhase.PREFILL)).any() for phase in self._tapped_phases
        )

    def sample(self, feedback: SamplerFeedback | None, stream: torch.cuda.Stream | None) -> None:
        """Complete the sampler anchor with what the sampler drew."""
        if self.step is None:
            return
        context = self.context()
        with self._checked():
            self.execution.execute_anchor(context, self.execution.sampler_anchor_id)
            self.execution.complete_sampler(context, stream, feedback=feedback)

    def commit(self, stream: torch.cuda.Stream | None = None) -> TensorOutput:
        """Run the step's remaining anchors and publish it; pass the stream that reads its result, if any."""
        if self.step is None:
            return None
        context = self.context()
        with self._checked():
            self.execution.advance_to(context, "next.prepare")
            output = self.execution.finish_step(context, stream)
        self.step = None
        self.execution.arena.collect_completed()
        return output

    def abort(self) -> None:
        """Cancel the active step and drop the staged host batch."""
        self.execution.cancel_active()
        self._host_batch = None
        self.step = None

    def context(self) -> StateTaskContext:
        assert self.step is not None and self.step.context is not None
        return self.step.context

    def _staged(self, value: StepInput) -> StepInput:
        return replace(value, batch=self._host_batch, import_rows=self._import_rows)

    # Host-sync check (pllm.testing.check_on_gpu).

    def check_host_syncs(self) -> None:
        """From now on, raise on host synchronization inside pLLM's per-step calls of steady decode steps: every
        row decoding, at a width two earlier steps had. `steady_steps` counts the checked steps."""
        self._sync_widths = {}

    @contextmanager
    def step_scope(self, rows: PackedPhaseRowBatch) -> Generator[None]:
        """Scope a step's preparation, counting it towards the host-sync check."""
        self._steady = False
        if self._sync_widths is not None and rows.rows and all(row.role is HiddenPhase.DECODE for row in rows.rows):
            seen = self._sync_widths[len(rows.rows)] = self._sync_widths.get(len(rows.rows), 0) + 1
            self._steady = seen > 2
            self.steady_steps += self._steady
        with self._checked():
            yield

    @contextmanager
    def _checked(self) -> Generator[None]:
        if not self._steady:
            yield
            return
        mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        except RuntimeError as error:
            frames = "; ".join(f"{f.filename}:{f.lineno} ({f.name})" for f in extract_tb(error.__traceback__)[-5:])
            raise RuntimeError(f"{error}; {frames}") from error
        finally:
            torch.cuda.set_sync_debug_mode(mode)
