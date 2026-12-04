"""Device-side PTTS route-field gathering and kernel re-exports for pllm.model.LayerRoute.

Owned by the execution layer and used by vLLM's HiddenTaps, VllmActivationPatch and ParameterOverlay. Slot indices are
resolved from host PTTS metadata and uploaded through pinned memory; the int64 layer indices themselves stay on the
device so @pllm.write updates require zero host synchronization.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np
import torch

from pllm.contracts.compilation import PlanBundle
from pllm.contracts.host_batch import StateImport
from pllm.contracts.packed_rows import PackedPhaseRowBatch
from pllm.contracts.parameter_overlay import FieldView
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.semantic_graph import HostServiceInputSource, StateEffectKind, StateResource
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.ptts.request_state import RequestStateDirectory
from pllm.execution.ptts.slot_pools import Slots
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.state_execution import StateTaskContext
from pllm.kernels.layer_route import (
    affine_patch_delta,
    gate_owners_by_layer,
    gated_dense_add,
    gated_low_rank_add,
    masked_patch_add,
    masked_patch_add_into,
    masked_patch_affine,
    masked_patch_affine_into,
    routed_tap_copy,
)


def requires_step_publish(plan: PlanBundle, resource: StateResource, *, allow_import_persist: bool = True) -> bool:
    """Whether `resource` has a transition before `model.execute` that must publish on every decode step."""
    forward_ordinal = next((a.ordinal for a in plan.timeline.anchors if a.symbol == "model.execute"), None)
    if forward_ordinal is None:
        return False
    return any(
        plan.scheduled(task.symbol).anchor_id < forward_ordinal
        and (
            not allow_import_persist
            or not any(
                isinstance(port.source, HostServiceInputSource) and port.source.schema == StateImport.schema
                for port in task.inputs
            )
        )
        and any(
            effect.resource == resource and effect.kind not in (StateEffectKind.READ, StateEffectKind.PUBLISH)
            for effect in task.effects
        )
        for task in plan.semantic_graph.tasks
    )


def resolve_read_slots(
    identities: Sequence[RequestIdentity],
    resource: StateResource,
    context: StateTaskContext,
    directory: RequestStateDirectory,
    *,
    latest: bool,
    pin_exact: bool = True,
    require_publish: bool = False,
    allow_import_persist: bool = True,
) -> tuple[StateRefs, Slots]:
    """Resolve each reader's version and field slots, retaining exact reads through model replay."""
    versions = context.read_versions(identities, resource, directory, latest=latest)
    pins, refs = zip(*versions, strict=True)
    state_refs = StateRefs.of(refs)
    held = context.held_input
    if (
        latest
        and require_publish
        and held is None
        and requires_step_publish(context.arena.plan, resource, allow_import_persist=allow_import_persist)
        and (context.selection.for_resource(resource).refs.positions(state_refs) >= 0).any()
    ):
        raise RuntimeError(
            f'ActivationPatch(refresh="step") found no new version of {resource!r} at this decode step: the '
            "method that writes it before the forward did not publish one. Publish every decode step or use "
            'refresh="admission"'
        )
    if pin_exact:
        pin = context.pin_for(state_refs)
        for identity, ref in zip(identities, refs, strict=True):
            assert held is None or any(
                identity == held_identity and ref in held_refs for held_identity, held_refs, _ in held.successful
            )
            context.injected_refs.setdefault(identity, set()).add(ref)
        _, slots = context.arena.slot_matrix(pin, state_refs)
    else:
        _, slots = context.arena.slots(pins, np.arange(len(pins), dtype=np.int64), state_refs)
    return state_refs, slots


_RouteKey = tuple[StateResource, FieldView, bool]


class RouteSlotGather:
    """Persistent slot upload and route buffers shared across invocations of a model reader."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity, self.device = capacity, device
        self.staging = PinnedStaging()
        self._buffers: dict[_RouteKey, torch.Tensor] = {}

    @cached_property
    def slots(self) -> torch.Tensor:
        """Shared slot indices for full-row gathers. Tap gathers stage indices in their own target."""
        return torch.empty(self.capacity, dtype=torch.long, device=self.device)

    def buffer(self, key: _RouteKey) -> torch.Tensor:
        """The persistent full-row layer table for one route."""
        if key not in self._buffers:
            self._buffers[key] = torch.empty_like(self.slots)
        return self._buffers[key]

    def for_step(
        self,
        rows: PackedPhaseRowBatch,
        context: StateTaskContext,
        directory: RequestStateDirectory,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> StepRouteCache:
        """Resolve routes against the current invocation's versions and selected rows."""
        return StepRouteCache(self, rows, context, directory, stream)


class StepRouteCache:
    """Reuse routes within one invocation while preserving each consumer's stable output storage."""

    def __init__(
        self,
        gather: RouteSlotGather,
        rows: PackedPhaseRowBatch,
        context: StateTaskContext,
        directory: RequestStateDirectory,
        stream: torch.cuda.Stream | None,
    ) -> None:
        self.gather = gather
        self.rows, self.context, self.directory, self.stream = rows, context, directory, stream
        self._full: dict[_RouteKey, bool] = {}
        self._selected: dict[tuple[_RouteKey, tuple[int, ...]], tuple[torch.Tensor, bool]] = {}

    def layers_for(
        self,
        selected_rows: Slots,
        resource: StateResource,
        view: FieldView,
        *,
        latest: bool,
        require_publish: bool = False,
    ) -> torch.Tensor:
        """Gather the step's packed rows once for every reader of the same route field."""
        key = resource, view, latest
        buf = self.gather.buffer(key)
        if key not in self._full or (require_publish and not self._full[key]):
            count = len(selected_rows)
            buf[count:].fill_(-1)
            if count:
                slots = self.gather.slots[:count]
                pool = self._stage_slots(selected_rows, resource, view, latest, slots, require_publish)
                torch.index_select(pool, 0, slots, out=buf[:count])
            if self.stream is not None:
                buf.record_stream(self.stream)
            self._full[key] = require_publish
        return buf

    def gather_into(
        self,
        selected_rows: Slots,
        resource: StateResource,
        view: FieldView,
        *,
        latest: bool,
        out: torch.Tensor,
        allowed_layers: tuple[int, ...] = (),
        require_publish: bool = False,
    ) -> None:
        """Fill a tap's stable route table, reusing a matching selection from another tap."""
        count = len(selected_rows)
        out[count:].fill_(-1)
        if not count:
            return
        key = (resource, view, latest), tuple(selected_rows.tolist())
        active = out[:count]
        cached = self._selected.get(key)
        if cached is None or (require_publish and not cached[1]):
            # Stage indices in the tap target itself. Only the unmasked IDs are shared across taps.
            pool = self._stage_slots(selected_rows, resource, view, latest, active, require_publish)
            cached = pool.index_select(0, active), require_publish
            self._selected[key] = cached
        active.copy_(cached[0])
        if allowed_layers:
            matched = active == allowed_layers[0]
            for layer in allowed_layers[1:]:
                matched.logical_or_(active == layer)
            active.masked_fill_(~matched, -1)

    def _stage_slots(
        self,
        selected_rows: Slots,
        resource: StateResource,
        view: FieldView,
        latest: bool,
        slots: torch.Tensor,
        require_publish: bool,
    ) -> torch.Tensor:
        ids, inverse = np.unique(self.rows.identity_indices[selected_rows], return_inverse=True)
        identities = tuple(self.rows.request_identities[int(i)] for i in ids)
        _, matrix = resolve_read_slots(
            identities, resource, self.context, self.directory, latest=latest, require_publish=require_publish
        )
        with self.gather.staging.fill(slots) as host:
            host[:] = matrix[inverse, view.field]
        return view.read(self.context.arena.field_pool(str(resource), view.field), pooled=True).reshape(-1)


__all__ = [
    "RouteSlotGather",
    "StepRouteCache",
    "affine_patch_delta",
    "gate_owners_by_layer",
    "gated_dense_add",
    "gated_low_rank_add",
    "masked_patch_add",
    "masked_patch_add_into",
    "masked_patch_affine",
    "masked_patch_affine_into",
    "requires_step_publish",
    "resolve_read_slots",
    "routed_tap_copy",
]
