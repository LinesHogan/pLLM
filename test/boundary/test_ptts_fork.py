"""Physical ownership and capacity boundaries for dense PageBundle forks."""

import multiprocessing as mp
from dataclasses import replace

import pytest
import torch

from pllm.contracts.tensor_layout import LayoutFieldId
from pllm.execution.admission import WindowBackpressure
from pllm.execution.ptts.page_bundle import PageBundleArena
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.shared_tensor import RemoteCompletion
from test.state_fixtures import DENSE, inplace_plan, page_arena

FIELD = LayoutFieldId(0)


def test_writer_only_page_forks_until_the_last_other_root_retires():
    plan = inplace_plan("cpu")
    (state,) = plan.semantic_graph.states
    graph = replace(plan.semantic_graph, states=(replace(state, writer_fields=(FIELD,)),))
    arena = PageBundleArena(replace(plan, semantic_graph=graph))
    empty = arena.usage()
    admission = arena.prepare_admission((DENSE,))
    arena.write_field(admission, 0, FIELD).fill_(7)
    parent = arena.publish(admission).after_refs
    pin = arena.pin_exact(parent)
    before = arena.usage()
    child = arena.fork(parent)
    shared = arena.root(parent[0]).pages
    assert arena.root(child[0]).pages == shared
    assert arena.usage().allocated_payload_bytes == before.allocated_payload_bytes
    write = arena.prepare_transition(child, fields=((FIELD,),), in_place_fields=(FIELD,))
    arena.write_field(write, 0, FIELD).add_(4)
    updated = arena.publish(write).after_refs
    pages = arena.root(updated[0]).pages
    assert pages[0] != shared[0] and pages[1:] == shared[1:]
    assert torch.all(arena.snapshot(pin, parent[0])[0] == 7)
    child_pin = arena.pin_exact(updated)
    assert torch.all(arena.snapshot(child_pin, updated[0])[0] == 11)
    arena.retire(updated)
    arena.wait_release(arena.release_pin(child_pin))
    # The original reader pin still excludes writer-only fields, so sole ownership is restored.
    write = arena.prepare_transition(parent, fields=((FIELD,),), in_place_fields=(FIELD,))
    assert int(arena.slot_matrix(write, write.after_refs)[1][0, 0]) == shared[0].slot_id
    arena.abort(write)
    arena.wait_release(arena.release_pin(pin))
    arena.retire(parent)
    assert arena.usage() == empty


def test_pinned_history_blocks_fork_until_both_writers_have_headroom():
    arena = page_arena()
    empty = arena.usage()
    parent = arena.publish(arena.prepare_admission((DENSE,))).after_refs
    pins = []
    while arena.free_pages > 1:
        pins.append(arena.pin_exact(parent))
        parent = arena.publish(arena.prepare_transition(parent, fields=((FIELD,),))).after_refs
    before = arena.usage()
    with pytest.raises(WindowBackpressure, match="capacity"):
        arena.fork(parent)
    assert arena.usage() == before and arena.active_states == 1
    arena.wait_release(arena.release_pin(pins.pop()))
    child = arena.fork(parent)
    assert arena.free_pages == 2
    both = StateRefs.join((parent, child))
    write = arena.prepare_transition(both, fields=((FIELD,), (FIELD,)))
    assert arena.free_pages == 0
    arena.retire(arena.publish(write).after_refs)
    for pin in pins:
        arena.wait_release(arena.release_pin(pin))
    assert arena.usage() == empty and arena.active_states == 0


@pytest.mark.parametrize("unsupported", ["sparse", "destructive"])
def test_unsupported_storage_fails_before_creating_roots(unsupported):
    plan = inplace_plan("cpu")
    if unsupported == "sparse":
        (entry,) = plan.tensor_layout_request.layouts
        first, *rest = entry.layout.fields
        layout = replace(entry.layout, fields=(replace(first, sparse_dim=0), *rest))
        plan = replace(
            plan, tensor_layout_request=replace(plan.tensor_layout_request, layouts=(replace(entry, layout=layout),))
        )
    else:
        (provider,) = plan.states.plans
        plan = replace(plan, states=replace(plan.states, plans=(replace(provider, in_place_fields=(0,)),)))
    arena = PageBundleArena(plan)
    refs = arena.publish(arena.prepare_admission((DENSE,))).after_refs
    before = arena.usage()
    with pytest.raises(ValueError, match="dense|destructive"):
        arena.fork(refs)
    assert arena.usage() == before and arena.active_states == 1
    arena.retire(refs)


def test_fork_reclaims_completed_pending_releases_before_checking_headroom():
    arena = page_arena()
    empty = arena.usage()
    parent = arena.publish(arena.prepare_admission((DENSE,))).after_refs
    pins = []
    while arena.free_pages > 1:
        pins.append(arena.pin_exact(parent))
        parent = arena.publish(arena.prepare_transition(parent, fields=((FIELD,),))).after_refs
    receiver, sender = mp.Pipe(duplex=False)
    try:
        released_pin = pins.pop()
        arena._remote_reads[released_pin.pin_id] = [RemoteCompletion(receiver, b"ack")]
        receipt = arena.release_pin(released_pin)
        assert receipt in arena.pending_releases
        sender.send_bytes(b"ack")
        child = arena.fork(parent)
        assert receipt not in arena.pending_releases
        arena.retire(child)
    finally:
        receiver.close()
        sender.close()
    for pin in pins:
        arena.wait_release(arena.release_pin(pin))
    arena.retire(parent)
    assert arena.usage() == empty and arena.active_states == 0
