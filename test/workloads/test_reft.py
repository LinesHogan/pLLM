"""Evidence 26: independent LoReFT math, explicit publication and no-update path."""

from dataclasses import dataclass, replace
from importlib.util import find_spec

import numpy as np
import pytest
import torch

import pllm
from pllm.backends.vllm.activation import activation_delta
from pllm.contracts.backend_attachment import (
    DecodeRefresh,
    DecodeWindow,
)
from pllm.contracts.packed_rows import PackedSamplerRowBatch, label_rows
from pllm.contracts.semantic_graph import AnchorId
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.step_input import StepInput
from pllm.io import StateImport
from pllm.testing import RequestIdentity, backend_facts, step_input
from pllm.workloads.reft import ReFTConfig, ReFTWorkload, load_loreft_interventions


def test_reft_matches_loreft_math_and_publish_skip_semantics(tmp_path) -> None:
    device = torch.device("cpu")
    facts = backend_facts(4, pages=4, memory_bytes=65536, max_rows=8, dtype=torch.float64)
    workload = ReFTWorkload(ReFTConfig((0,), 2, first_tokens=1, last_tokens=1))
    deployment = workload.compile_backend(facts)
    execution = deployment.execution
    _decode_declarations_are_checked(facts)
    value = step_input(())
    (initial,) = execution.admit(())
    assert execution.step(value).publication is None
    identity = RequestIdentity("old", 0, 0)
    execution.admit((identity,))
    old = execution.directory.inference_pin(identity)
    generator = torch.Generator().manual_seed(23)
    fields = tuple(torch.randn(shape, dtype=torch.float64, generator=generator) for shape in ((2, 4), (2,), (4, 2)))
    checkpoint = tmp_path / "intkey_layer.0.comp.block_output.unit.pos.nunit.1#0.bin"
    torch.save(dict(weight=fields[0], bias=fields[1], rotate_layer=fields[2]), checkpoint)
    update = load_loreft_interventions(tmp_path, (0,), device, torch.float64)
    publication = execution.step(replace(value, batch=update)).publication
    assert publication is not None and publication.after_refs[0].version_id == 1
    for actual, expected in zip(execution.snapshot(publication.after_refs[0]), fields, strict=True):
        torch.testing.assert_close(actual, expected)
    assert all(torch.count_nonzero(field) == 0 for field in execution.arena.snapshot(old, initial))
    assert execution.step(value).publication is None
    with pytest.raises(ValueError):  # A missing field does not match the declared layout.
        execution.step(replace(value, batch=StateImport(fields[:2])))
    assert execution.arena.latest(initial.lineage_id) == publication.after_refs[0]
    hidden = torch.randn((5, 4), dtype=torch.float64, generator=generator)
    weight, bias, rotation = fields
    expected = torch.stack(
        tuple(
            sum(
                (
                    sum(row[j] * weight[k, j] for j in range(4))
                    + bias[k]
                    - sum(row[j] * rotation[j, k] for j in range(4))
                )
                * rotation[:, k]
                for k in range(2)
            )
            for row in hidden
        )
    )
    torch.testing.assert_close(activation_delta(hidden, fields), expected)
    if find_spec("vllm") is not None:
        _decode_low_rank_keeps_parameters_and_recomputes_delta(
            deployment, value, update, identity, hidden, expected, bias, rotation
        )
    execution.retire((identity,))
    execution.retire(())
    assert execution.diagnostics().active_states == execution.diagnostics().inference_pins == 0
    if find_spec("vllm") is not None:
        _request_edits_share_publication_and_exact_prefill_rows(facts)


def _decode_low_rank_keeps_parameters_and_recomputes_delta(
    deployment, value, update, identity, hidden, expected, bias, rotation
):
    from pllm.backends.vllm.activation import VllmActivationPatch

    execution = deployment.execution
    (binding,) = deployment.attachment.spec.activation_bindings
    adapter = VllmActivationPatch(
        (replace(binding, decode=DecodeWindow.ALL, decode_refresh=DecodeRefresh.STEP),), len(hidden), execution.arena
    )
    rows = label_rows((identity,), [len(hidden)], [0], [0], 0).row_batch
    invocation = execution.start_step(replace(value, batch=update))
    execution.execute_anchor(invocation, AnchorId(0))
    try:
        adapter.prepare(rows, invocation, execution.directory)
        actual = adapter.patch(binding.resource, binding.layer, None)(hidden.clone())
        torch.testing.assert_close(actual, hidden + expected)
        # The same exact parameters must operate on each forward's current hidden.
        actual = adapter.patch(binding.resource, binding.layer, None)(hidden * 2)
        constant = sum(bias[k] * rotation[:, k] for k in range(len(bias)))
        torch.testing.assert_close(actual, 2 * hidden + 2 * expected - constant)
        adapter.clear()
        for anchor in execution.arena.plan.timeline.anchors[1:]:
            execution.execute_anchor(invocation, AnchorId(anchor.ordinal))
            if anchor.ordinal == execution.sampler_anchor_id:
                execution.complete_sampler(invocation)
        execution.finish_step(invocation)
        missing = execution.start_step(value)
        execution.execute_anchor(missing, AnchorId(0))
        with pytest.raises(RuntimeError):  # Decode refresh needs a publication in this step.
            adapter.prepare(rows, missing, execution.directory)
        execution.cancel_step(missing)
    finally:
        adapter.clear()


def _decode_declarations_are_checked(facts):
    legacy = pllm.model.ActivationPatch("intervention", (0,), 1, 1, "add")
    assert (legacy.decode, legacy.refresh, legacy.on_missing) == (False, "admission", "stop")
    with pytest.raises(ValueError):  # Refresh is meaningless while the decode window is off.
        replace(legacy, refresh="step")

    @dataclass(frozen=True)
    class DeclaredActivation(pllm.Workload):
        patch: pllm.model.ActivationPatch

        @property
        def intervention(self) -> pllm.InstanceState:
            return pllm.InstanceState({"delta": pllm.Field((4,), dtype=torch.float32)}, init=pllm.Imported())

    workload = DeclaredActivation(replace(legacy, decode=True, on_missing="hold"))
    workload.plan_backend(*workload.specialize(facts, pllm.ExecutionOptions()))


def _request_edits_share_publication_and_exact_prefill_rows(facts) -> None:
    from pllm.backends.vllm.activation import VllmActivationPatch

    config = ReFTConfig((0,), first_tokens=0, last_tokens=1, operator="add", scope="request")
    deployment = ReFTWorkload(config).compile_backend(facts)
    execution = deployment.execution
    identities = (RequestIdentity("a", 7, 1), RequestIdentity("b", 9, 1))
    initial = execution.admit(identities)
    old_pin = execution.arena.pin_exact(StateRefs.of(initial))
    # Both prompts complete in this step: two tokens of a, one of b.
    rows = label_rows(identities, [2, 1], [2, 1], [0, 0], 0).row_batch
    delta = torch.tensor([[-0.25, 0.5, -1.0, 0.75], [1.0, -2.0, 3.0, -4.0]])
    value = StepInput(
        rows,
        PackedSamplerRowBatch(rows, np.empty(0, dtype=np.int64)),
        batch=StateImport((delta,)),
        import_rows={"b": 0, "a": 1},
    )
    invocation = execution.start_step(value)
    execution.execute_anchor(invocation, AnchorId(0))
    context = invocation

    (binding,) = deployment.attachment.spec.activation_bindings
    adapter = VllmActivationPatch(deployment.attachment.spec.activation_bindings, 3, execution.arena)
    try:
        adapter.prepare(rows, context, execution.directory)
        hidden = torch.arange(12, dtype=torch.float64).reshape(3, 4)
        expected = hidden.clone()
        expected[1] += delta[1].double()
        expected[2] += delta[0].double()
        # The patch edits the MLP output it is handed, before the residual add.
        branch = hidden.clone()
        patched = adapter.patch(binding.resource, binding.layer, None)(branch)
        torch.testing.assert_close(patched, expected, rtol=0, atol=0)
        for ref in initial:
            assert torch.count_nonzero(execution.arena.snapshot(old_pin, ref)[0]) == 0
        adapter.clear()
        for anchor in range(1, 8):
            execution.execute_anchor(invocation, AnchorId(anchor))
            if anchor == execution.sampler_anchor_id:
                execution.complete_sampler(invocation)
        assert execution.finish_step(invocation).publication is not None
        assert execution.step(value).publication is None, (
            "a request imports its edit once, even if the input batch remains staged"
        )
    finally:
        adapter.clear()
        execution.arena.wait_release(execution.arena.release_pin(old_pin))
        execution.retire(identities)
    assert execution.diagnostics().active_states == 0


@pytest.mark.parametrize("chunk", (4, 8))
def test_patch_prompt_endpoints_across_chunks(chunk):
    from pllm.backends.vllm.activation import VllmActivationPatch

    workload = ReFTWorkload(ReFTConfig((0,), first_tokens=1, last_tokens=1, operator="add"))
    dep = workload.compile_backend(backend_facts(4, pages=4, memory_bytes=65536, max_rows=8))
    execution = dep.execution
    ids = (RequestIdentity("chunked", 0, 0),)
    execution.admit(())
    execution.admit(ids)
    patches = VllmActivationPatch(dep.attachment.spec.activation_bindings, 8, execution.arena)
    observed = []
    try:
        for start in range(0, 8, chunk):
            rows = label_rows(ids, [chunk], [8], [start], start)
            value = StepInput(rows.row_batch, rows)
            ctx = execution.start_step(value)
            patches.prepare(rows.row_batch, ctx, execution.directory)
            observed.extend(start + row for row in range(chunk) if patches.presence(row) == (True,))
            for anchor in range(8):
                execution.execute_anchor(ctx, AnchorId(anchor))
                if anchor == execution.sampler_anchor_id:
                    execution.complete_sampler(ctx)
            execution.finish_step(ctx)
    finally:
        execution.retire(ids)
        execution.retire(())
    assert observed == [0, 7]


@pytest.mark.parametrize("decode_published", (True, False))
def test_mixed_route_requires_publication_only_for_selected_decode(decode_published, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from pllm.backends.vllm import activation
    from pllm.contracts.backend_attachment import ActivationPatchBinding
    from pllm.contracts.parameter_overlay import FieldView
    from pllm.contracts.state_ref import StateRef
    from pllm.execution import layer_route
    from pllm.execution.ptts.state_refs import StateRefs

    ids = (RequestIdentity("prefill", 0, 0), RequestIdentity("decode", 1, 0))
    rows = label_rows(ids, [1, 1], [4, 4], [0, 4], 0).row_batch
    base = ActivationPatchBinding(
        "edit", 0, (FieldView(0, 0, (2,)),), 1, 0, route_resource="route", route_field=FieldView(0, 0, ())
    )
    arena = Mock(device=torch.device("cpu"))
    arena.field_pool.side_effect = lambda resource, _: (
        torch.ones(2, dtype=torch.long) if resource == "route" else torch.ones(2, 2)
    )
    arena.slot_matrix.side_effect = lambda pin, refs: (None, np.zeros((len(refs), 1), dtype=np.int64))
    ctx = Mock(arena=arena, held_input=None, injected_refs={})
    old = StateRef(1, 1, 0)
    ctx.selection.for_resource.return_value.refs = StateRefs.of((old,))

    def read_versions(identities, resource, directory, *, latest):
        return tuple(
            (None, StateRef(1, 1, 1) if decode_published and identity == ids[1] else old) for identity in identities
        )

    ctx.read_versions.side_effect = read_versions
    monkeypatch.setattr(layer_route, "requires_step_publish", lambda *args, **kwargs: True)
    patches = activation.VllmActivationPatch((base, replace(base, layer=1, decode=DecodeWindow.ALL)), 2, arena)
    if decode_published:
        patches.prepare(rows, ctx, SimpleNamespace())
        assert patches.patches["edit", 1].table[0].tolist() == [1, 1]
    else:
        with pytest.raises(RuntimeError, match="no new version of 'route'"):
            patches.prepare(rows, ctx, SimpleNamespace())


@pytest.mark.parametrize("batched", (False, True))
def test_affine_patch_uses_hidden_precision(batched):
    hidden = torch.randn(3, 4, dtype=torch.float64)
    fields = tuple(torch.randn((3, *shape) if batched else shape) for shape in ((2, 4), (2,), (4, 2)))
    expected = []
    for index, row in enumerate(hidden):
        w, b, r = ((field[index] if batched else field).double() for field in fields)
        expected.append(r @ (w @ row + b - r.T @ row))
    torch.testing.assert_close(activation_delta(hidden, fields), torch.stack(expected))
