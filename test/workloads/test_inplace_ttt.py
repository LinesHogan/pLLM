"""In-Place TTT and ordinary overlay workloads against independent outer-product oracles.

Multi-target chunk updates publish one version per request, other requests keep
their entry state, and retirement releases every version.
"""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import pllm
from pllm import UpdateOutput, testing
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.parameter_overlay import (
    Projection,
    ProjectionOperands,
)
from pllm.execution.overlay_task import ChunkUpdate
from pllm.execution.step_driver import StepDriver
from pllm.execution.step_input import StepInput
from pllm.io import StateImport
from pllm.testing import RequestIdentity, backend_facts
from test.backend_facts import assert_finite_resources
from test.dense_update import DenseUpdate, DenseUpdateConfig


def projection_input(operands: tuple[ProjectionOperands, ...]) -> StepInput:
    """Build step rows for the requests and phases named by projection operands."""
    selected = tuple(dict.fromkeys((operand.identity, operand.phase) for operand in operands))
    identities, phases = zip(*selected, strict=True) if selected else ((), ())
    value = testing.step_input(identities, tokens=phases, sampler_order=(), operands=operands)
    # One row stands for an operand of several tokens, so its prompt length (training frontier) is unknown.
    value.rows.prompt_lengths[:] = 0
    return value


def _overlay_facts(targets):
    return backend_facts(
        3,
        pages=4,
        memory_bytes=4096,
        max_rows=8,
        dtype=torch.float64,
        targets={target: (3, 2) for target in targets},
    )


def _overlay_inputs():
    bases = torch.tensor(
        [[[0.2, -0.3, 0.5], [0.4, 0.1, -0.2]], [[-0.1, 0.6, 0.2], [0.3, -0.4, 0.7]]], dtype=torch.float64
    )
    hidden = torch.tensor([[1.0, -0.5, 0.25], [0.2, 0.4, -0.3]], dtype=torch.float64)
    desired = torch.tensor([[[0.5, -0.25], [0.1, 0.75]], [[0.2, 0.75], [-0.5, 0.4]]], dtype=torch.float64)
    return bases, hidden, desired


def _operand(identity, target, phase, hidden, desired, base, *, prompt_end=False):
    return ProjectionOperands(
        identity,
        target,
        phase,
        hidden,
        desired,
        base,
        hidden.new_full((), prompt_end, dtype=torch.bool),
        embedding=hidden.new_empty((0, 0)),
    )


def test_inplace_ttt_matches_multitarget_oracle_and_cleans_versions() -> None:
    targets = tuple(Projection("down_proj", layer) for layer in (0, 1))
    config = DenseUpdateConfig(targets, chunk_size=2, learning_rate=0.3)
    workload = DenseUpdate(config, dtype=torch.float64)
    facts = _overlay_facts(targets)
    execution = assert_finite_resources(workload, facts).execution
    visibility = next(
        task.visibility for task in execution.arena.plan.semantic_graph.tasks if task.visibility is not None
    )
    assert visibility.policy == "forward_pinned"
    assert visibility.tail == "transition" and visibility.chunk_size == 0
    pllm.train_in_forward(state="dense_fast_weights", targets=targets, visibility="exact")
    declaration = workload.build(facts).graph
    assert next(task.visibility for task in declaration.tasks if task.visibility is not None) == visibility
    identities = (RequestIdentity("same", 0, 0), RequestIdentity("same", 0, 1))
    refs = execution.admit(identities)
    bases, hidden, desired = _overlay_inputs()
    latest = refs[0]
    # Prefill rows fill a chunk of two; the update publishes once the chunk is complete.
    for row in range(2):
        step = tuple(
            _operand(
                identities[0],
                target,
                HiddenPhase.PREFILL,
                hidden[row : row + 1],
                desired[index, row : row + 1],
                bases[index],
            )
            for index, target in enumerate(targets)
        )
        (result,) = execution.step(projection_input(step)).entries
        assert result.before_ref == latest
        latest = result.after_ref
        assert latest.version_id == row + 1 and result.changed == (row == 1)
        for index, target in enumerate(result.targets):
            torch.testing.assert_close(target.update.output, torch.zeros_like(desired[index, row : row + 1]))
            assert (target.update.update_count, target.update.trained_rows) == ((0, 0) if row == 0 else (1, 2))

    # The independent outer-product oracle must be visible only to the trained request.
    deltas = 0.3 * desired.transpose(1, 2) @ hidden
    for request_index, identity in enumerate(identities):
        value = projection_input(
            tuple(
                _operand(
                    identity,
                    target,
                    HiddenPhase.DECODE,
                    hidden[:1],
                    desired[index, :1],
                    bases[index],
                )
                for index, target in enumerate(targets)
            )
        )
        with patch.object(
            execution.arena, "borrow_roots", side_effect=AssertionError("inactive transition read roots")
        ):
            result = execution.step(replace(value, operands=()))
        assert not result.entries
        ref = latest if request_index == 0 else refs[1]
        assert execution.arena.latest(ref.lineage_id) == ref
        fields = execution.snapshot(ref)
        for index in range(len(targets)):
            weight = deltas[index] if request_index == 0 else torch.zeros_like(bases[index])
            torch.testing.assert_close(fields[4 * index], weight)
    assert execution.retire(identities, wait=True) == (latest, refs[1])
    diagnostics = execution.diagnostics()
    assert diagnostics.active_states == diagnostics.pending_state_releases == 0
    assert (diagnostics.update_count, diagnostics.trained_rows) == (2, 4)


def test_low_rank_overlay_isolates_updates_and_keeps_ineligible_phases():
    target = Projection("down_proj", 0)
    bases, hidden, targets = _overlay_inputs()
    base, desired = bases[0], targets[0]

    # A request-scope low-rank overlay shares the same signed binding, pin and isolation rules.
    class LowRankOverlay(pllm.Workload):
        factors = pllm.RequestState(
            {
                "a": pllm.Field(lambda in_features, out_features: (2, in_features), dtype=torch.float64),
                "b": pllm.Field(lambda in_features, out_features: (out_features, 2), dtype=torch.float64),
            },
            dtype=torch.float64,
        )

        @pllm.train_in_forward(
            visibility="forward_pinned",
            state="factors",
            targets=(target,),
            operator="low_rank",
            factors=("a", "b"),
            scale=0.5,
        )
        def update(
            self,
            x: torch.Tensor = pllm.operand("input"),
            y: torch.Tensor = pllm.operand("target"),
            a: torch.Tensor = pllm.parameter("factors", "a"),
            b: torch.Tensor = pllm.parameter("factors", "b"),
        ) -> UpdateOutput:
            output = x @ (b @ a).T
            a.add_(0.1 * y.T @ x)
            b.add_(0.2 * y.T @ y)
            return UpdateOutput(
                output,
                output.new_ones((), dtype=torch.bool),
                output.new_ones((), dtype=torch.int64),
                output.new_full((), x.shape[0], dtype=torch.int64),
            )

    low_rank = LowRankOverlay().compile_backend(_overlay_facts((target,))).execution
    requests = (RequestIdentity("first", 0, 0), RequestIdentity("second", 0, 0))
    initial = low_rank.admit(requests)
    result = low_rank.step(
        projection_input(
            (
                _operand(
                    requests[0],
                    target,
                    HiddenPhase.PREFILL,
                    hidden,
                    desired,
                    base,
                ),
            )
        )
    )
    (updated,) = result.entries
    torch.testing.assert_close(updated.targets[0].update.output, torch.zeros_like(desired))
    down, up = low_rank.snapshot(updated.after_ref)
    torch.testing.assert_close(down, 0.1 * desired.T @ hidden)
    torch.testing.assert_close(up, 0.2 * desired.T @ desired)
    assert all(not tensor.any() for tensor in low_rank.snapshot(initial[1]))
    # A phase outside update eligibility leaves its pinned factors unchanged.
    for request_index, identity in enumerate(requests):
        ref = updated.after_ref if request_index == 0 else initial[1]
        before = low_rank.snapshot(ref)
        value = projection_input(
            (
                _operand(
                    identity,
                    target,
                    HiddenPhase.DECODE,
                    hidden,
                    desired,
                    base,
                ),
            )
        )
        result = low_rank.step(replace(value, operands=()))
        assert not result.entries and low_rank.arena.latest(ref.lineage_id) == ref
        torch.testing.assert_close(low_rank.snapshot(ref), before, rtol=0, atol=0)
    low_rank.retire(requests)


def test_imported_overlay_publishes_once_per_request_and_retires_versions():
    target = Projection("down_proj", 0)

    # External factors share the optimizer's publication, isolation and retirement rules.
    # Import validation and publication costs are derived by the framework.
    class ImportedOverlay(pllm.Workload):
        factors = pllm.RequestState(
            {
                "a": pllm.Field(lambda in_features, out_features: (2, in_features), dtype=torch.float64),
                "b": pllm.Field(lambda in_features, out_features: (out_features, 2), dtype=torch.float64),
            },
            init=pllm.Imported(),
            dtype=torch.float64,
        )

        @property
        def adapter(self) -> pllm.model.Adapter:
            return pllm.model.Adapter(
                "factors",
                (target,),
                operator="low_rank",
                factors=("a", "b"),
                scale=0.5,
            )

    generated = (
        torch.tensor([[0.3, -0.1, 0.2], [0.05, 0.4, -0.6]], dtype=torch.float64),
        torch.tensor([[0.7, -0.2], [0.1, 0.5]], dtype=torch.float64),
    )
    imported = assert_finite_resources(ImportedOverlay(), _overlay_facts((target,))).execution
    prompts = (RequestIdentity("first", 0, 0), RequestIdentity("second", 1, 0))
    initial = imported.admit(prompts)
    # Each prompt imports its externally produced factors on its own, at its own version.
    published = []
    for index, identity in enumerate(prompts):
        update = StateImport(tuple(tensor.unsqueeze(0) for tensor in generated))
        publication = imported.step(
            testing.step_input((identity,), tokens=(HiddenPhase.PREFILL,), sampler_order=(), batch=update)
        ).publication
        (ref,) = publication.after_refs
        assert ref.lineage_id == initial[index].lineage_id and ref.version_id == 1
        for actual, expected in zip(imported.snapshot(ref), generated, strict=True):
            torch.testing.assert_close(actual, expected)
        if index == 0:
            assert imported.arena.latest(initial[1].lineage_id) == initial[1]
            assert all(not tensor.any() for tensor in imported.snapshot(initial[1]))
            # A staged batch does not import twice: the published version no longer matches.
            again = imported.step(
                testing.step_input((identity,), tokens=(HiddenPhase.PREFILL,), sampler_order=(), batch=update)
            )
            assert again.publication is None
        published.append(ref)
    assert imported.retire(prompts, wait=True) == tuple(published)
    diagnostics = imported.diagnostics()
    assert diagnostics.update_count == 2
    assert diagnostics.active_states == diagnostics.pending_state_releases == 0


def test_headwise_math_and_tail():
    """Head residuals, reconstruction and retained tails match independent FP64 math."""
    from pllm.kernels.head_overlay import head_correction
    from pllm.workloads.gated_delta import GatedDeltaConfig, GatedDeltaWorkload

    target = Projection("q_proj", 0)
    workload = GatedDeltaWorkload(GatedDeltaConfig((target,), head_width=3, chunk_size=2, alpha=0.9, beta=0.2))
    generator = torch.Generator().manual_seed(123)
    rows = torch.randn(5, 6, generator=generator)
    weights = torch.randn(2, 3, 3, generator=generator) * 0.05
    tail, length = torch.zeros(1, 6), torch.zeros((), dtype=torch.int64)
    state, pending = weights.double(), rows[:0].double()
    for hidden in (rows[:1], rows[1:]):
        joined = torch.cat((pending, hidden.double()))
        trained = len(joined) // 2 * 2
        outputs = []
        for start in range(0, len(joined), 2):
            x = joined[start : start + 2].reshape(-1, 2, 3)
            outputs.append(torch.stack([x[:, h] @ state[h].T for h in range(2)], dim=1).reshape(-1, 6))
            if start < trained:
                decayed = 0.9 * state
                gradient = torch.zeros_like(state)
                for row in x:
                    for head in range(2):
                        key = row[head] / row[head].norm().clamp_min(1e-12)
                        gradient[head] += torch.outer(decayed[head] @ key - row[head], key)
                state = decayed - 0.2 / 2 * gradient
        pending = joined[trained:]
        expected = torch.cat(outputs)[-len(hidden) :]
        actual = ChunkUpdate(workload.step, 2, ("state", "hidden"))(
            state=weights,
            hidden=hidden,
            _pending_rows_hidden=tail,
            _pending_length=length,
        )
        torch.testing.assert_close(actual.output.double(), expected, rtol=2e-6, atol=5e-7)
        torch.testing.assert_close(weights.double(), state, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(tail[: len(pending)].double(), pending)
        assert (actual.update_count, actual.trained_rows, int(length)) == (trained // 2, trained, len(pending))
    correction = torch.stack([rows.reshape(-1, 2, 3)[:, h] @ weights[h].T for h in range(2)], dim=1).reshape(-1, 6)
    torch.testing.assert_close(head_correction(rows, weights), correction, rtol=0, atol=0)


def test_exact_projection_lifecycle():
    """Projection segments isolate requests/targets, retain tails and abort before publication."""
    from pllm.workloads.gated_delta import GatedDeltaConfig, GatedDeltaWorkload

    targets = tuple(Projection("q_proj", layer) for layer in (0, 2))
    workload = GatedDeltaWorkload(GatedDeltaConfig(targets, head_width=1, chunk_size=2, alpha=1, beta=0.1))
    facts = backend_facts(
        1,
        pages=4,
        memory_bytes=4096,
        max_rows=16,
        targets={target: (1, 1) for target in targets},
    )
    deployment = workload.compile_backend(facts, pllm.ExecutionOptions())
    execution = deployment.execution
    requests = (RequestIdentity("exact-a", 0, 0), RequestIdentity("exact-b", 0, 1))
    refs = execution.admit(requests)
    states = {(identity, target): (0.0, []) for identity in requests for target in targets}
    # First C=0, then one complete chunk, then a non-power-of-two count with a tail.
    for count in (1, 1, 7):
        operands = tuple(
            _operand(
                identity,
                target,
                HiddenPhase.PREFILL,
                torch.full((count, 1), float(i + 1)),
                torch.full((count, 1), float(i + 1)),
                torch.zeros(1, 1),
            )
            for i, identity in enumerate(requests)
            for target in targets
        )
        value = projection_input(operands)
        invocation, task = _begin_projection_task(deployment, value, targets)
        _check_projection_reads(task, operands, states, refs, count)
        _publish_projection(execution, invocation)
        result = execution.finish_step(invocation)
        refs = result.publication.after_refs
        for identity, ref in zip(requests, refs, strict=True):
            fields = execution.snapshot(ref)
            for index, target in enumerate(targets):
                state, tail = states[identity, target]
                torch.testing.assert_close(fields[index * 3], torch.tensor([[[state]]]))
                assert fields[index * 3 + 2].item() == len(tail)
    _check_projection_abort(deployment, value, targets, refs, operands, requests)
    _check_causality_witness(workload, facts, requests, targets)


def _check_projection_reads(task, operands, states, refs, count):
    """Independent scalar recurrence identifies each exclusive chunk read."""
    invocation = task.context
    targets = tuple(dict.fromkeys(operand.target for operand in operands))
    for target in targets:
        selected = tuple(operand for operand in operands if operand.target == target)
        outputs = task.run(selected)
        for operand in selected:
            state, tail = states[operand.identity, target]
            rows = tail + operand.hidden[:, 0].tolist()
            expected = []
            for start in range(0, len(rows), 2):
                chunk = rows[start : start + 2]
                expected.extend(x * state for x in chunk)
                if len(chunk) == 2:
                    state -= 0.1 * sum(state - x for x in chunk) / 2
            states[operand.identity, target] = state, rows[len(rows) // 2 * 2 :]
            torch.testing.assert_close(outputs[operand.identity, target], torch.tensor(expected[-count:]).view(-1, 1))
        assert invocation.publication is None
        assert all(ref.version_id == before.version_id for ref, before in zip(invocation.pin.refs, refs, strict=True))


def _begin_projection_task(deployment, value, targets, *, submit=False, stream=None):
    from pllm.contracts.semantic_graph import AnchorId
    from pllm.execution.overlay_task import ProjectionTask

    execution = deployment.execution
    if submit:
        context = execution.start_step(value, stream)
        execution.advance_to(context, "request.prepare")
    else:
        context = execution.begin(value.rows.request_rows)
        execution.execute_anchor(context, AnchorId(0))
    task_id = deployment.attachment.plan.scheduled(deployment.attachment.spec.in_forward).task_id
    return context, ProjectionTask(
        StepDriver(execution, deployment.attachment), context, value.sampler_rows, task_id, targets
    )


def _publish_projection(execution, invocation, stream=None):
    """Advance the normal completion anchors after all target segments have issued."""
    from pllm.contracts.semantic_graph import AnchorId

    for anchor in execution.arena.plan.timeline.anchors[2:]:
        execution.execute_anchor(invocation, AnchorId(anchor.ordinal))
        if anchor.ordinal == execution.sampler_anchor_id:
            execution.complete_sampler(invocation, stream)


def _check_projection_abort(deployment, value, targets, refs, operands, requests):
    """Discard a partial forward without publishing either target's private state."""

    execution = deployment.execution

    # A completed projection is still private until the forward's publish anchor.
    before = tuple(execution.snapshot(ref) for ref in refs)
    invocation, task = _begin_projection_task(deployment, value, targets)
    task.run(tuple(operand for operand in operands if operand.target == targets[0]))
    assert invocation.writing
    execution.cancel_step(invocation)
    for ref, expected in zip(refs, before, strict=True):
        torch.testing.assert_close(execution.snapshot(ref), expected)
    execution.retire(requests)
    assert execution.diagnostics().active_states == 0


def _check_causality_witness(workload, facts, requests, targets):
    """The bound A3 model read observes zero, then the first chunk's update."""

    witness = replace(workload, config=replace(workload.config, chunk_size=1))
    deployment = witness.compile_backend(facts)
    execution = deployment.execution
    execution.admit(requests[:1])
    operands = tuple(
        _operand(
            requests[0],
            target,
            HiddenPhase.PREFILL,
            torch.ones(2, 1),
            torch.ones(2, 1),
            torch.zeros(1, 1),
        )
        for target in targets
    )
    value = projection_input(operands)
    invocation, task = _begin_projection_task(deployment, value, targets)
    for output in task.run(operands).values():
        torch.testing.assert_close(output[:, 0], torch.tensor([0.0, 0.1]))
    execution.cancel_step(invocation)
    execution.retire(requests[:1])


def test_exact_additive_projection():
    """Dense Exact uses residual arithmetic with distinct target updates and an unfinished chunk."""

    targets = tuple(Projection("down_proj", layer) for layer in (0, 1))
    workload = DenseUpdate(DenseUpdateConfig(targets, chunk_size=2, learning_rate=0.01, visibility="exact"))
    facts = backend_facts(
        1,
        pages=4,
        memory_bytes=4096,
        max_rows=8,
        targets={target: (1, 1) for target in targets},
    )
    deployment = workload.compile_backend(facts)
    execution = deployment.execution
    identity = RequestIdentity("additive-exact", 0, 0)
    execution.admit((identity,))
    hidden = torch.arange(1.0, 8).view(-1, 1)
    operands = tuple(
        _operand(
            identity,
            target,
            HiddenPhase.PREFILL,
            hidden,
            hidden * (index + 1),
            torch.full((1, 1), 17.0),
        )
        for index, target in enumerate(targets)
    )
    value = projection_input(operands)
    invocation, task = _begin_projection_task(deployment, value, targets)
    expected_states = []
    for operand in operands:
        delta, outputs = torch.zeros(1, 1), []
        for start in range(0, len(hidden), 2):
            x, y = hidden[start : start + 2], operand.desired[start : start + 2]
            outputs.append(x @ delta.T)
            if len(x) == 2:
                delta = delta + 0.01 * y.T @ x
        expected_states.append(delta)
        torch.testing.assert_close(task.run((operand,))[identity, operand.target], torch.cat(outputs))
    _publish_projection(execution, invocation)
    result = execution.finish_step(invocation)
    assert len(result.entries) == 2
    fields = execution.snapshot(result.publication.after_refs[0])
    for index, expected in enumerate(expected_states):
        torch.testing.assert_close(fields[4 * index], expected)
        assert fields[4 * index + 3].item() == 1
    # Exact still needs decode residuals at the projection even when it does not train.
    decode = tuple(
        replace(operand, phase=HiddenPhase.DECODE, hidden=hidden[:1], desired=operand.desired[:1])
        for operand in operands
    )
    value = projection_input(decode)
    invocation, task = _begin_projection_task(deployment, value, targets)
    for operand, state in zip(decode, expected_states, strict=True):
        torch.testing.assert_close(task.run((operand,))[identity, operand.target], hidden[:1] @ state.T)
    assert not invocation.writing
    _publish_projection(execution, invocation)
    assert execution.finish_step(invocation).publication is None
    execution.retire((identity,))


@pytest.mark.parametrize("span", [1, 4, 7])
def test_prefill_adapters_keep_prompt_chunks_across_scheduler_spans(span):
    from pllm.workloads.prefill_adapters import TARGETS, PrefillAdaptersWorkload

    workload = PrefillAdaptersWorkload(chunk_size=3, rank=2, dtype=torch.float64)
    facts = backend_facts(
        3,
        pages=4,
        memory_bytes=1 << 20,
        max_rows=32,
        dtype=torch.float64,
        layer_count=10,
        targets={target: (3, 2) for target in TARGETS},
    )
    deployed = assert_finite_resources(workload, facts)
    execution = deployed.execution
    ids = (RequestIdentity("prompt", 0, 0), RequestIdentity("decode", 1, 0))
    refs = execution.admit(ids)
    initial, frozen = (execution.snapshot(ref) for ref in refs)
    generator = torch.Generator().manual_seed(19)
    x, desired, base = (
        torch.randn(shape, generator=generator, dtype=torch.float64) for shape in ((11, 3), (11, 2), (2, 3))
    )
    expected, factors = [], []
    for target_index in range(len(TARGETS)):
        a, b = (v.clone().requires_grad_() for v in initial[target_index * 5 : target_index * 5 + 2])
        output = []
        for start in range(0, len(x), workload.chunk_size):
            rows, wanted = x[start : start + 3], desired[start : start + 3]
            delta = rows @ a.T @ b.T
            output.append(delta.detach())
            loss = (rows @ base.T + delta - wanted).square().mean()
            gradients = torch.autograd.grad(loss, (a, b))
            with torch.no_grad():
                a.sub_(workload.learning_rate * gradients[0])
                b.sub_(workload.learning_rate * gradients[1])
        expected.append(torch.cat(output))
        factors.append((a.detach(), b.detach()))
    for start in range(0, len(x), span):
        end = min(start + span, len(x))
        operands = tuple(
            _operand(
                identity,
                target,
                phase,
                x[start:end],
                desired[start:end],
                base,
                prompt_end=end == len(x),
            )
            for identity, phase in zip(ids, (HiddenPhase.PREFILL, HiddenPhase.DECODE), strict=True)
            for target in TARGETS
        )
        value = projection_input(operands)
        invocation, task = _begin_projection_task(deployed, value, TARGETS)
        outputs = task.run(operands)
        for index, target in enumerate(TARGETS):
            torch.testing.assert_close(outputs[ids[0], target], expected[index][start:end], rtol=1e-12, atol=1e-12)
        _publish_projection(execution, invocation)
        execution.finish_step(invocation)
        fields = execution.snapshot(execution.arena.latest(refs[0].lineage_id))
        for index in range(len(TARGETS)):
            tail = 0 if end == len(x) else end % workload.chunk_size
            assert fields[index * 5 + 4].item() == tail
    for index, pair in enumerate(factors):
        torch.testing.assert_close(fields[index * 5 : index * 5 + 2], pair, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(execution.snapshot(execution.arena.latest(refs[1].lineage_id)), frozen)
    assert execution.diagnostics().update_count == 4 * len(TARGETS)
    assert execution.diagnostics().trained_rows == len(x) * len(TARGETS)
    execution.retire(ids, wait=True)
    assert execution.diagnostics().active_states == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph operand lifetime")
@pytest.mark.gpu
def test_prompt_end_operand_stays_live_during_replay():
    from pllm.workloads.prefill_adapters import TARGETS, PrefillAdaptersWorkload

    workload = PrefillAdaptersWorkload(chunk_size=3, rank=2, dtype=torch.float32)
    math = workload.build(
        backend_facts(
            3,
            targets={target: (3, 2) for target in TARGETS},
        )
    ).overlay_math
    x, base = torch.ones(1, 3, device="cuda"), torch.zeros(2, 3, device="cuda")
    values = dict(
        a=torch.ones(2, 3, device="cuda"),
        b=torch.zeros(2, 2, device="cuda"),
        _pending_grad_a=torch.zeros(2, 3, device="cuda"),
        _pending_grad_b=torch.zeros(2, 2, device="cuda"),
        _pending_length=torch.zeros((), dtype=torch.int64, device="cuda"),
    )
    operand = _operand(
        RequestIdentity("graph", 0, 0),
        TARGETS[0],
        HiddenPhase.PREFILL,
        x,
        x[:, :2],
        base,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        math.result(operand, values)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), torch.no_grad():
        result = math.result(operand, values)
    for name, value in values.items():
        value.fill_(1 if name == "a" else 0)
    graph.replay()
    assert values["_pending_length"].item() == 1 and result.update_count.item() == 0
    operand.prompt_end.fill_(True)
    graph.replay()
    assert values["_pending_length"].item() == 0 and result.update_count.item() == 1
    assert result.trained_rows.item() == 2
    torch.testing.assert_close(values["b"], torch.full_like(values["b"], 0.003))


class PaperLinear(torch.nn.Linear):
    """Return (output, bias) like vLLM's linear layers."""

    def forward(self, input):
        return super().forward(input), None


class PaperMlp(torch.nn.Module):
    """Small gated MLP; the fake decoder uses the same projection interface as vLLM."""

    def __init__(self):
        super().__init__()
        self.gate, self.up = torch.nn.Linear(3, 5, bias=False), torch.nn.Linear(3, 5, bias=False)
        self.down_proj = PaperLinear(5, 3, bias=False)
        self.down_proj.params_dtype = torch.float32
        self.down_proj.input_size_per_partition = 5

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate(x)) * self.up(x))[0]


class PaperDecoder(torch.nn.Module):
    """Pointwise two-layer CPU decoder whose embedding stream differs from every MLP input."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.ModuleDict({"input_layernorm": torch.nn.LayerNorm(3), "mlp": PaperMlp()}) for _ in range(2)
        )

    def forward(self, x):
        for layer in self.layers:
            x = x + layer["mlp"](layer["input_layernorm"](x))
        return x

    def projection(self, target):
        mlp = self.layers[target.layer]["mlp"]
        return mlp.down_proj, 0, 3, mlp


def paper_oracle(body, x0, convs, projs, track, eta):
    """Paper equations with an explicit kernel sum and autograd of the negative inner product."""
    x, states, local_norms = x0, [], []
    for layer, conv, proj in zip(body.layers, convs, projs, strict=True):
        h = layer["input_layernorm"](x)
        mlp = layer["mlp"]
        z = torch.nn.functional.silu(mlp.gate(h)) * mlp.up(h)
        source = x0 if track == "T2" else h
        delta, outputs = torch.zeros(3, 5), []
        prefixes = [delta]
        for start in range(0, len(x), 4):
            end = min(start + 4, len(x))
            outputs.append(z[start:end] @ (mlp.down_proj.weight.T + delta.T))
            if end - start == 4:
                padded = torch.nn.functional.pad(source[start:end], (0, 0, 2, 2))
                v = sum(padded[k : k + 4] * conv[:, 0, k] for k in range(5)) @ proj
                weight = torch.zeros(3, 5, requires_grad=True)
                (gradient,) = torch.autograd.grad(-((z[start:end] @ weight.T) * v).sum(), (weight,))
                update = -gradient
                norm = float(update.norm())
                local_norms.append(norm)
                if track == "T2" and norm > 1e-5:
                    update *= 1e-5 / norm
                delta = delta + eta * update
                prefixes.append(delta)
        x = x + torch.cat(outputs)
        states.append(prefixes)
    return x, states, local_norms


def run_paper_schedule(deployed, body, overlay, ids, prompts, expected, track):
    """Check every completed chunk's state and each token's exclusive read across mixed scheduling."""
    from pllm.testing_contracts import scheduled_step

    execution = deployed.execution
    refs = tuple(ref for ref in execution.admit(ids) if execution.arena.root(ref).resource == "dense_fast_weights")
    targets = tuple(binding.target for binding in deployed.attachment.spec.overlay_bindings)
    done = [0, 0]
    output_error = state_error = 0.0
    # Request b starts with a longer prompt; request a's first chunk completes in decode.
    for counts in ((3, 5), (2, 1), (1, 1), (1, 1), (1, 1), (1, 0)):
        value = scheduled_step(ids, list(counts), [3, 5], done, {})
        context, task = _begin_projection_task(deployed, value, targets, submit=True)
        overlay.prepare(value.rows, context, execution.directory, task)
        result = body(torch.cat(tuple(x[start : start + n] for x, start, n in zip(prompts, done, counts, strict=True))))
        overlay.take_operands()
        overlay.clear()
        _publish_projection(execution, context)
        execution.finish_step(context)
        for i, (ref, actual) in enumerate(zip(refs, torch.split(result, counts), strict=True)):
            end = done[i] + counts[i]
            wanted = expected[i][0][done[i] : end]
            torch.testing.assert_close(actual, wanted, rtol=2e-6, atol=2e-7)
            if actual.numel():
                output_error = max(output_error, (actual - wanted).abs().max().item())
            fields = execution.snapshot(execution.arena.latest(ref.lineage_id))
            for layer in range(2):
                state = expected[i][1][layer][end // 4]
                torch.testing.assert_close(fields[4 * layer], state, rtol=1e-5, atol=1e-6 if track == "T1" else 2e-11)
                state_error = max(state_error, (fields[4 * layer] - state).abs().max().item())
                assert fields[4 * layer + 3] == end % 4
            done[i] = end
    execution.retire(ids, wait=True)
    print(f"{track}: output max_abs={output_error:.9g}, state max_abs={state_error:.9g}")


def _paper_ttt_fixture(
    tmp_path,
    track,
    scale,
    *,
    device,
    seed,
    prompt_length,
    allow_in_place_overwrite: bool = False,
    max_lineages: int | None = None,
):
    from safetensors.torch import save_file

    from pllm.config import ExecutionOptions
    from pllm.contracts.backend_attachment import AttachmentGraphMode
    from pllm.workloads import InPlaceTTTConfig, InPlaceTTTWorkload

    torch.manual_seed(seed)
    body = PaperDecoder()
    convs = tuple(torch.randn(3, 1, 5) * scale for _ in range(2))
    projs = tuple(torch.randn(3, 3) for _ in range(2))
    save_file(
        {
            f"model.layers.{i}.mlp.ttt_{name}.weight": tensor
            for i, pair in enumerate(zip(convs, projs, strict=True))
            for name, tensor in zip(("conv", "proj"), pair, strict=True)
        },
        tmp_path / "model.safetensors",
    )
    targets = tuple(Projection("down_proj", i) for i in range(2))
    workload = InPlaceTTTWorkload(InPlaceTTTConfig(targets, 4, 3.0, track=track))
    facts = replace(
        backend_facts(
            3,
            device=device,
            memory_bytes=1 << 20,
            max_rows=16,
            layer_count=2,
            targets={t: (5, 3) for t in targets},
        ),
        checkpoint=str(tmp_path),
    )
    if max_lineages is not None:
        facts = replace(facts, max_admitted_lineages=max_lineages)
    if allow_in_place_overwrite:
        facts = replace(facts, provider=replace(facts.provider, minimum_pages=0))
    if device == "cuda":
        facts = replace(facts, probe=replace(facts.probe, graph_mode=AttachmentGraphMode.CUDA_GRAPH))
    prompts = tuple(torch.randn(prompt_length, 3) for _ in range(2))
    expected = tuple(paper_oracle(body, x, convs, projs, track, 3.0) for x in prompts)
    options = ExecutionOptions(allow_in_place_overwrite=allow_in_place_overwrite)
    return (
        workload.compile_backend(facts, options=options),
        body.to(device),
        tuple(x.to(device) for x in prompts),
        expected,
    )


@pytest.mark.parametrize("track,scale", (("T1", 1.0), ("T2", 1.0), ("T2", 1e-8), ("T2", 0.0)))
def test_paper_ttt_matches_fake_decoder_oracle(tmp_path, track, scale):
    """A paper-formula oracle checks X0 routing, local clipping, tails, visibility and fresh requests."""
    from types import SimpleNamespace

    from pllm.backends.vllm.parameter_overlay import ParameterOverlay

    deployed, body, prompts, expected = _paper_ttt_fixture(
        tmp_path, track, scale, device="cpu", seed=19, prompt_length=9
    )
    execution = deployed.execution
    execution.admit_instances()
    ids = (RequestIdentity("a", 0, 0), RequestIdentity("b", 1, 0))
    decoder = SimpleNamespace(model=SimpleNamespace(model=body), projection=body.projection)
    bindings = deployed.attachment.spec.overlay_bindings
    overlay = ParameterOverlay(decoder, bindings, execution.arena, 16, 2, 0, (), in_forward=True, graphs=False)
    try:
        # A partial prefill chunk completes in decode; the completing token reads old state.
        with (
            patch("pllm.backends.vllm.parameter_overlay.frozen_weight", side_effect=lambda m: m.weight.detach()),
            torch.no_grad(),
        ):
            for _ in range(2):
                run_paper_schedule(deployed, body, overlay, ids, prompts, expected, track)
    finally:
        overlay.close()
    if track == "T2":
        assert all((norm > 1e-5) == (scale == 1.0) for _, _, norms in expected for norm in norms)
    assert not body.layers[0]["input_layernorm"]._forward_pre_hooks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DecodeOverlay pinned staging uses CUDA")
@pytest.mark.gpu
def test_decode_overlay_shares_incomplete_carries_and_borrows_checkpoint_invariants(tmp_path):
    """Pinned decode shares unchanged dense carries, borrows checkpoint invariants and updates on completion."""
    from types import SimpleNamespace

    from pllm.backends.vllm.parameter_overlay import ParameterOverlay
    from pllm.testing_contracts import scheduled_step

    deployed, body, prompts, expected = _paper_ttt_fixture(tmp_path, "T1", 1.0, device="cuda", seed=23, prompt_length=6)
    targets = tuple(binding.target for binding in deployed.attachment.spec.overlay_bindings)
    execution = deployed.execution
    stream = torch.cuda.current_stream()
    execution.admit_instances(stream)
    ids = (RequestIdentity("a", 0, 0), RequestIdentity("b", 1, 0))
    decoder = SimpleNamespace(model=SimpleNamespace(model=body), projection=body.projection)
    overlay = ParameterOverlay(
        decoder,
        deployed.attachment.spec.overlay_bindings,
        execution.arena,
        16,
        2,
        1 << 20,
        deployed.attachment.spec.overlay_phases,
        in_forward=True,
        graphs=True,
        math=execution.math.parameter_overlay,
    )
    try:
        for reader in overlay.readers:
            assert reader.decode is not None
            assert not reader.decode.mutable_invariants
        refs = tuple(
            ref for ref in execution.admit(ids, stream) if execution.arena.root(ref).resource == "dense_fast_weights"
        )
        done = [0, 0]
        with (
            patch("pllm.backends.vllm.parameter_overlay.frozen_weight", side_effect=lambda m: m.weight.detach()),
            torch.no_grad(),
        ):
            # Step 1: 2-token prefill (done=[2, 2], incomplete chunk).
            # Step 2: uniform decode (done=[3, 3], incomplete chunk -> delta slots stay shared).
            # Step 3: uniform decode (done=[4, 4], completes chunk -> delta slots allocate private pages).
            # Step 4: uniform decode (done=[5, 5], incomplete chunk -> updated delta stays shared).
            for counts, completes in (((2, 2), False), ((1, 1), False), ((1, 1), True), ((1, 1), False)):
                value = scheduled_step(ids, list(counts), [2, 2], done, {})
                overlay.reserve()
                context, task = _begin_projection_task(deployed, value, targets, submit=True, stream=stream)
                free_delta_before = execution.arena.pools["dense_fast_weights"].free_count(0)
                overlay.prepare(value.rows, context, execution.directory, task)
                if counts == (1, 1) and not completes:
                    assert execution.arena.pools["dense_fast_weights"].free_count(0) == free_delta_before
                elif counts == (1, 1) and completes:
                    assert execution.arena.pools["dense_fast_weights"].free_count(0) == free_delta_before - 2
                result = body(
                    torch.cat(tuple(x[start : start + n] for x, start, n in zip(prompts, done, counts, strict=True)))
                )
                overlay.take_operands()
                overlay.clear()
                _publish_projection(execution, context, stream)
                execution.finish_step(context, stream)
                for i, (ref, actual) in enumerate(zip(refs, torch.split(result, counts), strict=True)):
                    end = done[i] + counts[i]
                    torch.testing.assert_close(actual.cpu(), expected[i][0][done[i] : end], rtol=1e-4, atol=1e-5)
                    fields = execution.snapshot(execution.arena.latest(ref.lineage_id), stream)
                    for layer in range(2):
                        torch.testing.assert_close(
                            fields[4 * layer].cpu(), expected[i][1][layer][end // 4], rtol=1e-4, atol=1e-5
                        )
                    done[i] = end
        execution.retire(ids, wait=True)
    finally:
        overlay.close()


def test_destructive_in_place_overwrite_uses_single_page_and_poisons_on_abort(tmp_path):
    """Opt-in destructive overwrite cuts delta pools to N pages, runs full-capacity chunk crossings,
    rejects concurrent external pins, poisons aborted lineages, and cleanly reclaims all N seats."""
    from types import SimpleNamespace

    from pllm.backends.vllm.parameter_overlay import ParameterOverlay
    from pllm.execution.ptts.state_refs import StateRefs
    from pllm.testing_contracts import scheduled_step

    deployed, body, prompts, expected = _paper_ttt_fixture(
        tmp_path,
        "T1",
        1.0,
        device="cpu",
        seed=29,
        prompt_length=9,
        allow_in_place_overwrite=True,
        max_lineages=2,
    )
    plan = next(p for p in deployed.attachment.plan.states.plans if p.resource == "dense_fast_weights")
    assert plan.in_place_fields == (0, 1, 2, 3, 4, 5, 6, 7)
    assert plan.page_capacities == (2,) * 8

    execution = deployed.execution
    execution.admit_instances()
    ids = (RequestIdentity("a", 0, 0), RequestIdentity("b", 1, 0))
    decoder = SimpleNamespace(model=SimpleNamespace(model=body), projection=body.projection)
    bindings = deployed.attachment.spec.overlay_bindings
    targets = tuple(binding.target for binding in bindings)
    overlay = ParameterOverlay(decoder, bindings, execution.arena, 16, 2, 0, (), in_forward=True, graphs=False)
    try:
        with (
            patch("pllm.backends.vllm.parameter_overlay.frozen_weight", side_effect=lambda m: m.weight.detach()),
            torch.no_grad(),
        ):
            # Full-capacity (N=2, 0 free delta pages) prefill + decode across chunk boundaries matches oracle.
            run_paper_schedule(deployed, body, overlay, ids, prompts, expected, "T1")
            assert execution.arena.pools["dense_fast_weights"].free_count(0) == 2

            # Admitting both seats leaves 0 free delta pages; external pin blocks overwrite cleanly.
            refs = tuple(
                ref for ref in execution.admit(ids) if execution.arena.root(ref).resource == "dense_fast_weights"
            )
            assert execution.arena.pools["dense_fast_weights"].free_count(0) == 0
            external_pin = execution.arena.pin_exact(StateRefs.of((refs[0],)))
            try:
                value = scheduled_step(ids, [4, 4], [4, 4], [0, 0], {})
                context, task = _begin_projection_task(deployed, value, targets)
                overlay.prepare(value.rows, context, execution.directory, task)
                with pytest.raises(RuntimeError, match="another reader holds its page"):
                    body(torch.cat((prompts[0][:4], prompts[1][:4])))
                overlay.clear()
                # Failure inside the projection already cancelled the step; lineage stays unpoisoned.
                assert not execution.arena.is_poisoned(refs[0].lineage_id)
            finally:
                execution.arena.release_pin(external_pin)

            # A partial mid-step cancel after target 0 runs poisons the written lineages instead of rolling back.
            value = scheduled_step(ids, [4, 4], [4, 4], [0, 0], {})
            context, task = _begin_projection_task(deployed, value, targets)
            operands = tuple(
                _operand(
                    identity,
                    targets[0],
                    HiddenPhase.PREFILL,
                    torch.zeros(4, 5),
                    prompts[i][:4],
                    torch.zeros(3, 5),
                )
                for i, identity in enumerate(ids)
            )
            task.run(operands)
            execution.cancel_step(context)
            assert all(execution.arena.is_poisoned(ref.lineage_id) for ref in refs)
            with pytest.raises(RuntimeError, match="poisoned"):
                execution.snapshot(refs[0])
            with pytest.raises(RuntimeError, match="poisoned"):
                execution.arena.root(refs[0])
            # Poisoned lineages still own their physical pages until retirement.
            usage_while_poisoned = execution.arena.usage()
            assert usage_while_poisoned.live_field_pages >= 16
            assert usage_while_poisoned.allocated_payload_bytes > 0
            # Retirement reclaims all poisoned pages cleanly (even when state tracing is enabled).
            from pllm.execution.trace import TraceSelection

            execution.trace.configure(TraceSelection(states=True))
            execution.retire(ids)
            assert execution.arena.pools["dense_fast_weights"].free_count(0) == 2
            assert not execution.arena.poisoned_lineages()
            # Fresh N=2 admissions succeed with full accuracy.
            run_paper_schedule(deployed, body, overlay, ids, prompts, expected, "T1")
    finally:
        overlay.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DecodeOverlay pinned staging uses CUDA")
@pytest.mark.gpu
def test_decode_overlay_destructive_in_place_overwrite_at_full_capacity(tmp_path):
    """CUDA pinned decode runs all N admitted seats with 0 free delta pages and safe dummy deactivation."""
    from types import SimpleNamespace

    from pllm.backends.vllm.parameter_overlay import ParameterOverlay
    from pllm.testing_contracts import scheduled_step

    deployed, body, prompts, expected = _paper_ttt_fixture(
        tmp_path,
        "T1",
        1.0,
        device="cuda",
        seed=31,
        prompt_length=6,
        allow_in_place_overwrite=True,
        max_lineages=2,
    )
    plan = next(p for p in deployed.attachment.plan.states.plans if p.resource == "dense_fast_weights")
    assert plan.in_place_fields == (0, 1, 2, 3, 4, 5, 6, 7)
    assert plan.page_capacities == (2,) * 8

    targets = tuple(binding.target for binding in deployed.attachment.spec.overlay_bindings)
    execution = deployed.execution
    stream = torch.cuda.current_stream()
    execution.admit_instances(stream)
    ids = (RequestIdentity("a", 0, 0), RequestIdentity("b", 1, 0))
    decoder = SimpleNamespace(model=SimpleNamespace(model=body), projection=body.projection)
    overlay = ParameterOverlay(
        decoder,
        deployed.attachment.spec.overlay_bindings,
        execution.arena,
        16,
        2,
        1 << 20,
        deployed.attachment.spec.overlay_phases,
        in_forward=True,
        graphs=True,
        math=execution.math.parameter_overlay,
    )
    try:
        refs = tuple(
            ref for ref in execution.admit(ids, stream) if execution.arena.root(ref).resource == "dense_fast_weights"
        )
        assert execution.arena.pools["dense_fast_weights"].free_count(0) == 0
        done = [0, 0]
        with (
            patch("pllm.backends.vllm.parameter_overlay.frozen_weight", side_effect=lambda m: m.weight.detach()),
            torch.no_grad(),
        ):
            for counts in ((2, 2), (1, 1), (1, 1), (1, 1)):
                value = scheduled_step(ids, list(counts), [2, 2], done, {})
                overlay.reserve()
                context, task = _begin_projection_task(deployed, value, targets, submit=True, stream=stream)
                overlay.prepare(value.rows, context, execution.directory, task)
                assert execution.arena.pools["dense_fast_weights"].free_count(0) == 0
                result = body(
                    torch.cat(tuple(x[start : start + n] for x, start, n in zip(prompts, done, counts, strict=True)))
                )
                overlay.take_operands()
                overlay.clear()
                _publish_projection(execution, context, stream)
                execution.finish_step(context, stream)
                for i, (ref, actual) in enumerate(zip(refs, torch.split(result, counts), strict=True)):
                    end = done[i] + counts[i]
                    torch.testing.assert_close(actual.cpu(), expected[i][0][done[i] : end], rtol=1e-4, atol=1e-5)
                    fields = execution.snapshot(execution.arena.latest(ref.lineage_id), stream)
                    for layer in range(2):
                        torch.testing.assert_close(
                            fields[4 * layer].cpu(), expected[i][1][layer][end // 4], rtol=1e-4, atol=1e-5
                        )
                    done[i] = end
            # Post-live dummy/capture deactivation on another stream must wait on replay readiness
            # and execute a real dummy forward without mutating any live single-page deltas.
            before = tuple(execution.snapshot(execution.arena.latest(ref.lineage_id), stream) for ref in refs)
            dummy_stream = torch.cuda.Stream()
            with torch.cuda.stream(dummy_stream):
                overlay.deactivate_decode()
                for reader in overlay.readers:
                    assert reader.decode is not None
                    assert int(reader.decode.table[-1].sum().item()) == 0
                    assert bool(
                        (reader.decode.table[len(reader.decode.pools) : 2 * len(reader.decode.pools)] == -1).all()
                    )
                _ = body(torch.cat((prompts[0][:1], prompts[1][:1])))
            stream.wait_stream(dummy_stream)
            for ref, snap in zip(refs, before, strict=True):
                after = execution.snapshot(execution.arena.latest(ref.lineage_id), stream)
                for a, b in zip(after, snap, strict=True):
                    torch.testing.assert_close(a.cpu(), b.cpu())
        execution.retire(ids, wait=True)
        assert execution.arena.pools["dense_fast_weights"].free_count(0) == 2
    finally:
        overlay.close()


def test_gated_delta_rejects_invalid_chunk_and_projection_shapes():
    from pllm.workloads.gated_delta import GatedDeltaConfig, GatedDeltaWorkload

    target = Projection("q_proj", 0)
    with pytest.raises(ValueError, match="chunk_size"):
        GatedDeltaConfig((target,), chunk_size=0)
    workload = GatedDeltaWorkload(GatedDeltaConfig((target,), head_width=2))
    weights = workload.fast_weights.fields["weights"]
    assert weights.size(4, 4) == (2, 2, 2)
    for shape in [(4, 6), (3, 3)]:
        with pytest.raises(ValueError, match="square projection divisible"):
            weights.size(*shape)
    state, hidden = torch.ones(2, 2, 2), torch.empty(0, 4)
    updated, output = workload.step(state, hidden)
    torch.testing.assert_close(updated, state * workload.config.alpha)
    assert output.shape == hidden.shape
    with pytest.raises(RuntimeError, match="shape"):
        workload.step(state, torch.ones(2, 2))
