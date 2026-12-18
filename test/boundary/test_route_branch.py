"""Route promotion and disposal exercise real tensor writers and native row projections."""

from dataclasses import replace

import pytest
import torch

import pllm
from pllm import testing
from pllm.contracts.request_identity import RequestIdentity, RequestKeyField
from pllm.execution.ptts.page_bundle import PageBundleArena
from pllm.execution.ptts.request_state import RequestStateDirectory
from test.state_fixtures import multistate_arena, step_for

PARENT = RequestIdentity("parent", 0, 0, "tenant")
CHILD = RequestIdentity("child", 1, 0, "private")
PEER = RequestIdentity("peer", 2, 0, "tenant")


class RouteTraining(pllm.Workload):
    session = pllm.RequestState({"bias": (4,)}, key_fields=("route",), optimizer=pllm.AdamW(lr=0.05))

    @pllm.guide_sampling(beta=0.2)
    def progress(self, hidden=pllm.final_hidden(), versions=pllm.version("session")):
        return versions[:, None].expand_as(hidden).float()

    @pllm.train(state="session")
    def train(self, hidden=pllm.final_hidden(), bias=pllm.parameter("session", "bias")):
        return (bias - hidden).square().mean(1)


def test_pllm_version_and_optimizer_state_follow_the_promoted_branch():
    binding = testing.final_hidden_binding(2)
    facts = testing.backend_facts(4, (binding,), layer_count=2, memory_bytes=1 << 20)
    execution = RouteTraining().compile_backend(facts, pllm.ExecutionOptions(publish_lag=0)).execution
    arena, directory = execution.arena, execution.directory
    execution.admit((PARENT,))

    def step(identity, step_id, target):
        batch = testing.step_input((identity,), {binding: torch.full((1, 4), target)}, step_id=step_id)
        result = execution.step(batch)
        assert result.guidance[0].values.tolist() == [[float(step_id)] * 4]

    step(PARENT, 0, 1.0)
    (base,) = execution.latest((PARENT,))
    before = execution.snapshot(base)
    branch = directory.fork_route(PARENT, CHILD)
    (forked,) = execution.latest((CHILD,))
    assert base.version_id == forked.version_id == 1
    assert arena.root(base).pages == arena.root(forked).pages
    step(CHILD, 1, -2.0)
    (updated,) = execution.latest((CHILD,))
    assert updated.version_id == 2
    assert execution.latest((PARENT,)) == (base,)
    torch.testing.assert_close(execution.snapshot(base), before)
    writer_fields = arena.pools["session"].writer_fields
    assert writer_fields
    for field in writer_fields:
        assert arena.root(base).pages[field] != arena.root(updated).pages[field]
    directory.promote(branch)
    assert execution.latest((PARENT,)) == (updated,)
    step(PARENT, 2, 1.0)
    execution.retire((PARENT,))
    execution.retire_dormant()
    assert arena.active_states == 0


def route_directory(*, seats=2, lag=0):
    plan = multistate_arena(route=True, instance=False).plan
    dense, stats = plan.semantic_graph.states
    states = (replace(dense, key_fields=(RequestKeyField.ROUTE,), writer_fields=(1,)), stats)
    graph = replace(plan.semantic_graph, states=states)
    plans = tuple(replace(provider, max_admitted_lineages=seats) for provider in plan.states.plans)
    first, *rest = plan.schedule.tasks
    schedule = replace(plan.schedule, tasks=(replace(first, read_distance=lag), *rest))
    plan = replace(plan, schedule=schedule, semantic_graph=graph, states=replace(plan.states, plans=plans))
    return RequestStateDirectory(PageBundleArena(plan), states)


def admit(directory, *identities):
    def initialize(roots, addresses):
        for i, fields in enumerate(roots):
            for field in fields:
                field.fill_(i + 1)

    directory.admit(identities, None, initialize)


def selected(directory, identity):
    return directory.select(step_for(identity).rows.rows)


def update(directory, identity, index=None):
    refs = selected(directory, identity).refs
    write = directory.arena.prepare_transition(refs if index is None else refs.take([index]))
    for fields in directory.arena.writable_roots(write):
        for field in fields:
            field.add_(10)
    return directory.arena.publish(write).after_refs


def assert_bindings(directory, expected):
    lineages, holds = {}, {}
    keys = [{} for _ in directory.states]
    for identity, refs in expected.items():
        selection = selected(directory, identity)
        assert selection.refs == refs
        assert directory.latest_refs((identity,)) == tuple(refs)
        for i, (address, ref) in enumerate(zip(selection.addresses, refs, strict=True)):
            assert address.key.route == identity.route
            assert directory.arena.latest(ref.lineage_id) == ref
            lineages[address] = ref.lineage_id
            holds[address.resource, identity] = address
            keys[i][ref.lineage_id] = address.key
    assert directory._lineages == lineages
    assert directory._identity_holds == holds
    assert directory._keys == keys
    assert directory.active_count == directory.arena.active_states == len(lineages)
    if CHILD not in expected:
        with pytest.raises(KeyError):
            selected(directory, CHILD)


@pytest.mark.parametrize("promote", [False, True])
def test_branch_moves_all_resources_and_preserves_other_route_holders(promote):
    directory = route_directory()
    empty = directory.arena.usage()
    admit(directory, PARENT, PEER)
    update(directory, PARENT, 1)
    original = selected(directory, PARENT).refs
    before = directory.arena.usage()
    branch = directory.fork_route(PARENT, CHILD)
    child = selected(directory, CHILD)
    assert branch.base_refs == original
    assert child.refs.versions.tolist() == [0, 1]
    assert set(child.refs.lineages).isdisjoint(original.lineages)
    assert directory.arena.usage().free_field_pages == before.free_field_pages
    assert_bindings(directory, {PARENT: original, PEER: original, CHILD: child.refs})
    updated = update(directory, CHILD)
    assert updated.versions.tolist() == [1, 2]
    assert directory.arena.usage().free_field_pages < before.free_field_pages
    if promote:
        directory.promote(branch)
        expected, released = updated, original
    else:
        directory.discard(branch)
        expected, released = original, updated
    assert_bindings(directory, {PARENT: expected, PEER: expected})
    assert directory.arena.usage() == before
    assert all(address.key.route == CHILD.route for address in child.addresses)
    for ref in released:
        with pytest.raises(KeyError):
            directory.arena.latest(ref.lineage_id)
    for finish in (directory.promote, directory.discard):
        with pytest.raises(ValueError, match="not live"):
            finish(branch)
    directory.retire((PARENT, PEER))
    directory.retire_dormant()
    assert_bindings(directory, {})
    assert directory.arena.usage() == empty


def test_stale_second_resource_rejects_promotion_without_partial_changes():
    directory = route_directory()
    admit(directory, PARENT)
    branch = directory.fork_route(PARENT, CHILD)
    child = update(directory, CHILD)
    update(directory, PARENT, 1)
    parent = selected(directory, PARENT).refs
    assert parent[0] == branch.base_refs[0] and parent[1] != branch.base_refs[1]
    before = directory.arena.usage()
    with pytest.raises(ValueError, match="stale"):
        directory.promote(branch)
    assert directory.arena.usage() == before
    assert_bindings(directory, {PARENT: parent, CHILD: child})
    directory.discard(branch)
    assert_bindings(directory, {PARENT: parent})


def test_sibling_promotion_invalidates_generation_even_at_equal_versions():
    directory = route_directory(seats=3)
    admit(directory, PARENT)
    first = directory.fork_route(PARENT, CHILD)
    sibling = directory.fork_route(PARENT, replace(CHILD, request_id="sibling", route="second"))
    directory.promote(first)
    with pytest.raises(ValueError, match="stale"):
        directory.promote(sibling)
    directory.discard(sibling)
    again = directory.fork_route(PARENT, CHILD)
    assert again.base_generation > first.base_generation
    with pytest.raises(ValueError, match="not live"):
        directory.discard(first)
    directory.discard(again)
    assert_bindings(directory, {PARENT: first.child_refs})


@pytest.mark.parametrize("writer", [PARENT, CHILD])
def test_active_writer_blocks_route_replacement(writer):
    directory = route_directory()
    admit(directory, PARENT)
    branch = directory.fork_route(PARENT, CHILD)
    write = directory.arena.prepare_transition(selected(directory, writer).refs[1:])
    before = directory.arena.usage()
    with pytest.raises(ValueError, match="idle"):
        directory.promote(branch)
    if writer == CHILD:
        with pytest.raises(ValueError, match="idle"):
            directory.discard(branch)
    assert directory.arena.usage() == before
    assert_bindings(directory, {PARENT: branch.base_refs, CHILD: branch.child_refs})
    directory.arena.abort(write)
    directory.promote(branch)
    assert_bindings(directory, {PARENT: branch.child_refs})


def test_exhaustion_and_private_route_collisions_leave_no_partial_bindings():
    directory = route_directory()
    admit(directory, PARENT)
    branch = directory.fork_route(PARENT, CHILD)
    before = directory.arena.usage()
    extra = replace(CHILD, request_id="extra", route="extra")
    with pytest.raises(RuntimeError, match="capacity"):
        directory.fork_route(PARENT, extra)
    with pytest.raises(KeyError):
        selected(directory, extra)
    with pytest.raises(ValueError, match="private"):
        admit(directory, replace(extra, route=CHILD.route))
    with pytest.raises(ValueError, match="already exists"):
        directory.fork_route(PARENT, CHILD)
    assert directory.arena.usage() == before
    assert_bindings(directory, {PARENT: branch.base_refs, CHILD: branch.child_refs})
    directory.retire((CHILD,))
    assert not directory.retire_dormant()
    directory.discard(branch)
    assert_bindings(directory, {PARENT: branch.base_refs})


def test_fork_rejects_missing_aliased_busy_and_lagged_routes():
    directory = route_directory()
    with pytest.raises(ValueError, match="committed"):
        directory.fork_route(PARENT, CHILD)
    admit(directory, PARENT)
    for alias in (PEER, replace(CHILD, request_id=PARENT.request_id)):
        with pytest.raises(ValueError, match="distinct"):
            directory.fork_route(PARENT, alias)
    base = selected(directory, PARENT).refs
    write = directory.arena.prepare_transition(base)
    with pytest.raises(ValueError, match="idle"):
        directory.fork_route(PARENT, CHILD)
    directory.arena.abort(write)
    assert_bindings(directory, {PARENT: base})
    lagged = route_directory(lag=1)
    admit(lagged, PARENT)
    with pytest.raises(ValueError, match="lag"):
        lagged.fork_route(PARENT, CHILD)


def test_mixed_scope_promotion_only_replaces_route_state_and_honors_existing_pins():
    arena = multistate_arena(route=True)
    directory = RequestStateDirectory(arena, arena.plan.semantic_graph.states)
    admit(directory)
    admit(directory, PARENT)
    local, route, instance = directory.latest_refs((PARENT,))
    original_pin = directory.inference_pin(PARENT)
    branch = directory.fork_route(PARENT, CHILD)
    assert tuple(branch.base_refs) == (route,)
    pin = arena.pin_exact(branch.base_refs)
    write = arena.prepare_transition(branch.child_refs)
    arena.writable_roots(write)[0][0].add_(3)
    (updated,) = arena.publish(write).after_refs
    directory.promote(branch)
    assert directory.inference_pin(PARENT) is original_pin
    assert tuple(selected(directory, PARENT).refs) == (local, updated, instance)
    assert torch.all(arena.snapshot(pin, route)[0] == 2)
    arena.wait_release(arena.release_pin(pin))
    directory.retire((PARENT,))
    directory.retire(())
    directory.retire_dormant()
    assert arena.active_states == directory.active_count == 0


def test_dormant_route_recreated_at_version_zero_rejects_old_branch():
    directory = route_directory(seats=3)
    admit(directory, PARENT)
    directory.retire((PARENT,))
    branch = directory.fork_route(PARENT, CHILD)
    directory.retire_dormant()
    admit(directory, PARENT)
    replacement = selected(directory, PARENT).refs
    with pytest.raises(ValueError, match="stale"):
        directory.promote(branch)
    directory.discard(branch)
    assert_bindings(directory, {PARENT: replacement})


def test_mixed_scope_branch_requires_child_retire_before_promote_or_discard():
    arena = multistate_arena(route=True)
    directory = RequestStateDirectory(arena, arena.plan.semantic_graph.states)
    admit(directory)
    admit(directory, PARENT)
    local, _, instance = directory.latest_refs((PARENT,))
    branch = directory.fork_route(PARENT, CHILD)
    admit(directory, CHILD)
    write = arena.prepare_transition(branch.child_refs)
    arena.writable_roots(write)[0][0].add_(5)
    (updated,) = arena.publish(write).after_refs
    before = arena.usage()
    for action in (directory.promote, directory.discard):
        with pytest.raises(ValueError, match="retire the child request"):
            action(branch)
    assert arena.usage() == before
    assert directory.inference_pin(CHILD) is not None
    directory.retire((CHILD,))
    with pytest.raises(KeyError):
        directory.inference_pin(CHILD)
    directory.promote(branch)
    assert tuple(selected(directory, PARENT).refs) == (local, updated, instance)
    directory.retire((PARENT,))
    directory.retire(())
    directory.retire_dormant()
    assert arena.active_states == directory.active_count == 0


def test_scoped_release_guards_holders_and_branches_and_removes_only_its_bindings():
    directory = route_directory(seats=3)
    free = directory.arena.usage().free_field_pages
    other = replace(PEER, route="other")
    admit(directory, PARENT, other)
    unchanged = selected(directory, other).refs
    with pytest.raises(ValueError, match="non-empty"):
        directory.release_route("")
    with pytest.raises(RuntimeError, match="retire active"):
        directory.release_route(PARENT.route)
    branch = directory.fork_route(PARENT, CHILD)
    update(directory, CHILD)
    directory.retire((PARENT, CHILD))
    for route in (PARENT.route, CHILD.route):
        with pytest.raises(RuntimeError, match="live branch"):
            directory.release_route(route)
    directory.promote(branch)
    assert directory._route_generations[PARENT.route] == 1
    assert directory.release_route(PARENT.route) == 2
    assert not directory._route_generations
    assert directory.release_route(PARENT.route) == 0
    with pytest.raises(KeyError):
        selected(directory, PARENT)
    assert_bindings(directory, {other: unchanged})
    admit(directory, PEER)
    assert selected(directory, PEER).refs.versions.tolist() == [0, 0]
    directory.retire((PEER, other))
    for route in (PEER.route, other.route):
        assert directory.release_route(route) == 2
    assert_bindings(directory, {})
    assert directory.arena.usage().free_field_pages == free


def test_driver_release_checks_pending_admitted_and_trial_routes():
    from pllm.execution.step_driver import StepDriver

    binding = testing.final_hidden_binding(2)
    facts = testing.backend_facts(4, (binding,), layer_count=2, max_lineages=4, memory_bytes=1 << 20)
    deployment = RouteTraining().compile_backend(facts, pllm.ExecutionOptions(publish_lag=0))
    driver = StepDriver(deployment.execution, deployment.attachment)
    arena = driver.execution.arena
    free = arena.usage().free_field_pages
    try:
        with pytest.raises(ValueError, match="non-empty"):
            driver.release_route("")
        driver.stage_online(PARENT)
        with pytest.raises(RuntimeError, match="pending"):
            driver.release_route(PARENT.route)
        driver.schedule((), (), (PARENT.request_id,))
        with pytest.raises(RuntimeError, match="admitted"):
            driver.release_route(PARENT.route)
        driver.execution.step(testing.step_input((PARENT,), {binding: torch.ones(1, 4)}))
        assert driver.execution.latest((PARENT,))[0].version_id == 1
        driver.retire_online(PARENT.request_id)
        driver.begin_trial("t", PARENT.route, CHILD.route, 1, "control")
        for route in (PARENT.route, CHILD.route):
            with pytest.raises(RuntimeError, match="active trial"):
                driver.release_route(route)
        driver.discard_trial("t")
        assert driver.release_route(PARENT.route) == 1
        assert driver.release_route(PARENT.route) == 0
        assert arena.usage().free_field_pages == free
        driver.stage_online(PEER)
        driver.schedule((), (), (PEER.request_id,))
        assert driver.execution.latest((PEER,))[0].version_id == 0
    finally:
        driver.finish_call()
        driver.release()
        driver.close()
