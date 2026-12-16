"""CPU integration tests for Open-Skydive's real local executor and rendered desktop."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace

import numpy as np
import pytest
from PIL import ImageDraw

from examples.open_skydive import (
    ActionLedger,
    ActionState,
    ActiveVisionCropper,
    BargeInEvent,
    CausalExecutorGate,
    CommandAction,
    CommandBatch,
    CommandResult,
    DesktopSandbox,
    InputAccepted,
    InputTextAppend,
    MediaChunk,
    PolicyInput,
    RaceEvent,
    SafetyEvent,
    SessionCreated,
    TileDiffGate,
    run_fault_injection_suite,
)
from pllm.workloads.video import frame_features


def _frame(seq=1, capture=0, rev=0, epoch=0):
    return MediaChunk("invoice", epoch, seq, capture, rev, "frame", 672, 448, "digest", None)


def _click(key="blue", frame=None, **changes):
    frame = frame or _frame()
    return replace(
        CommandAction(key, "click", 540, 178, None, frame.seq, frame.capture_ts_ms, frame.display_rev, (), None, False),
        **changes,
    )


def _prepare(gate, action):
    assert gate.queue(action, gate.epoch)
    assert gate.record_safety(SafetyEvent(action.action_id, gate.epoch, 1, "finished", "allow", (0.98,)))


def test_ten_thousand_fault_schedules():
    summary = run_fault_injection_suite(num_schedules=10_000, seed=0)
    print(summary)
    assert summary["successful_schedules"] == summary["schedules"] == 10_000
    assert summary["ack_before_media"] + summary["media_before_ack"] == 10_000
    assert min(summary["ack_before_media"], summary["media_before_ack"]) > 0
    for key in (
        "stale_commits",
        "duplicate_commits",
        "wrong_epoch_executions",
        "unauthorized_safety_passes",
        "unresolved_timeout_double_executions",
        "premature_dependency_commits",
    ):
        assert summary[key] == 0, summary


@pytest.mark.parametrize(
    "message",
    [
        SessionCreated("invoice", 0, "1.0", ("audio", "crop")),
        _frame(),
        InputTextAppend("i", "invoice", 0, "付款", True),
        InputAccepted("i", "invoice", 0, 2),
        _click(),
        CommandBatch(3, 0, "ready", (_click(required_evidence_ids=("a", "b")),), False),
        CommandResult("blue", 0, "executed", 15, None),
        SafetyEvent("blue", 0, 1, "finished", "review", (0.1, 0.9)),
        SafetyEvent("blue", 0, 2, "started", None, None),
        BargeInEvent("invoice", 1, "user_input", 42),
    ],
)
def test_wire_roundtrip_and_closed_schema(message):
    wire = json.loads(json.dumps(message.to_dict(), allow_nan=False))
    assert type(message).from_dict(wire) == message
    with pytest.raises(FrozenInstanceError):
        setattr(message, fields(message)[0].name, "tamper")
    with pytest.raises(ValueError):
        type(message).from_dict({**wire, "surprise": True})
    wire.pop(next(iter(wire)))
    with pytest.raises(ValueError):
        type(message).from_dict(wire)


def test_wire_rejects_coercions_and_nested_corruption():
    data = CommandBatch(0, 0, "ready", (_click(),), False).to_dict()
    for key, value in (("epoch", True), ("stage", "final"), ("tentative", 0), ("commands", ())):
        with pytest.raises(ValueError):
            CommandBatch.from_dict({**data, key: value})
    data["commands"][0]["x"] = 10.5
    with pytest.raises(ValueError):
        CommandBatch.from_dict(data)
    for tier, scores in [(True, (0.5,)), (2, (float("nan"),)), (1, [0.9])]:
        with pytest.raises(ValueError):
            SafetyEvent("blue", 0, tier, "finished", "allow", scores)


def test_aoi_is_bound_to_grounding_and_inclusive_at_both_limits():
    gate = CausalExecutorGate(max_aoi_ms=50)
    original = _frame(capture=10)
    assert gate.receive_media(original)
    assert gate.receive_media(_frame(seq=2, capture=59))
    assert not gate.receive_media(replace(original, capture_ts_ms=59))
    effects = []
    for key, at, changes, expected in (
        ("boundary", 60, {"deadline_ms": 60}, True),
        ("too-old", 61, {}, False),
        ("late", 61, {"grounding_frame_seq": 2, "grounding_capture_ts_ms": 59, "deadline_ms": 60}, False),
        ("forged", 61, {"grounding_capture_ts_ms": 59}, False),
        ("missing", 61, {"grounding_frame_seq": 700}, False),
    ):
        _prepare(gate, _click(key, original, **changes))
        assert gate.dispatch(key, 0, at, effects.append) is expected
    assert gate.ledger["too-old"].state is gate.ledger["late"].state is ActionState.EXPIRED
    assert [effect.action_id for effect in effects] == ["boundary"]
    assert gate.receive_media(_frame(3, 100))
    _prepare(gate, _click("future", _frame(3, 100)))
    assert not gate.dispatch("future", 0, 62, effects.append)


def test_ack_is_not_evidence_until_rendered():
    desktop = DesktopSandbox(layout_family=0, events=(RaceEvent("DELAYED_RENDER", 0, 100),))
    gate = CausalExecutorGate()
    gate.receive_media(_frame())
    results = []
    _prepare(gate, _click())
    assert gate.dispatch("blue", 0, 20, lambda a: results.append(desktop.execute(a, 0, 20)))
    assert gate.receive_result(results[0])
    assert gate.ledger["blue"].state is ActionState.EXECUTED
    assert not gate.receive_result(results[0])
    desktop.present(gate, 119)
    assert gate.observed_evidence == frozenset()
    assert desktop.frame(119).tobytes() == desktop.frame(0).tobytes()
    assert not desktop.metrics(119)["task_success"]
    effects = []
    _prepare(gate, _click("early", required_evidence_ids=("blue",)))
    assert not gate.dispatch("early", 0, 119, effects.append)
    desktop.present(gate, 120)
    assert desktop.frame(120).tobytes() != desktop.frame(0).tobytes()
    assert gate.observed_evidence == {"blue"}
    assert gate.ledger["blue"].history == (
        ActionState.GENERATED,
        ActionState.VALIDATED,
        ActionState.AUTHORIZED,
        ActionState.DISPATCHED,
        ActionState.EXECUTED,
        ActionState.OBSERVED,
    )
    _prepare(gate, _click("follow", required_evidence_ids=("blue",)))
    assert gate.dispatch("follow", 0, 120, effects.append)
    assert len(effects) == 1
    stats = desktop.metrics(120)
    assert stats["task_success"] and stats["reveal_to_correct_action_ms"] == 20
    assert stats["correct_on_time_nonduplicate_actions_per_sec"] == pytest.approx(1000 / 120)


def test_receipt_before_ack_must_match_identity_and_epoch():
    gate = CausalExecutorGate()
    gate.receive_media(_frame())
    _prepare(gate, _click())
    effects = []
    assert gate.dispatch("blue", 0, 25, effects.append)
    assert not gate.observe_presentation("blue", 1, 30, "r")
    assert not gate.observe_presentation("blue", 0, 24, "r")
    assert gate.observe_presentation("blue", 0, 30, "other")
    assert gate.receive_result(CommandResult("blue", 0, "executed", 25, "r"))
    assert not gate.observed_evidence
    assert gate.observe_presentation("blue", 0, 32, "r")
    assert gate.observed_evidence == {"blue"}


def test_barge_in_preserves_external_effects_and_cancels_queued_work():
    released = []
    gate = CausalExecutorGate(release_inputs=lambda: released.append(True))
    gate.held_modifiers.add("shift")
    gate.held_buttons.add("left")
    gate.receive_media(_frame())
    desktop = DesktopSandbox(layout_family=0, events=())
    _prepare(gate, _click())
    results = []
    assert gate.dispatch("blue", 0, 10, lambda a: results.append(desktop.execute(a, 0, 10)))
    draft = _click("draft", requires_approval=True)
    assert not gate.queue_batch(CommandBatch(0, 0, "delta", (draft,), True))
    assert gate.queue_batch(CommandBatch(1, 0, "ready", (draft,), False))
    assert gate.close_gate_and_advance_epoch(BargeInEvent("invoice", 1, "user_speech", 11))
    assert released == [True] and not gate.held_modifiers and not gate.held_buttons
    assert not gate.is_open and gate.epoch == 1
    assert gate.ledger["draft"].state is ActionState.CANCELLED
    assert gate.ledger["blue"].state is ActionState.DISPATCHED
    assert not gate.queue(_click("new"), 1)
    assert not gate.reopen(0)
    assert gate.reopen(1)
    assert not gate.approve("draft", 0, draft.argument_digest)
    assert not gate.record_safety(SafetyEvent("draft", 0, 2, "finished", "allow", (0.99,)))
    assert not gate.queue_batch(CommandBatch(2, 0, "ready", (_click("stale"),), False))
    assert not gate.queue(_click(), 1)
    assert gate.receive_result(results[0])
    desktop.present(gate, 12)
    assert gate.ledger["blue"].state is ActionState.OBSERVED
    assert desktop.metrics(12)["task_success"]


@pytest.mark.parametrize(
    "first,scores,second,approved,expected",
    [
        (None, None, None, True, False),
        ("allow", None, None, True, False),
        ("allow", (), None, True, False),
        ("allow", (0.9,), "block", True, False),
        ("block", (0.9,), "allow", True, False),
        ("review", (0.4,), None, True, False),
        ("review", (0.4,), "allow", False, False),
        ("review", (0.4,), "allow", True, True),
        ("allow", (0.9,), None, True, True),
    ],
)
def test_safety_and_exact_approval_binding(first, scores, second, approved, expected):
    gate = CausalExecutorGate()
    gate.receive_media(_frame())
    action = _click(requires_approval=True)
    assert gate.queue(action, 0)
    if first:
        gate.record_safety(SafetyEvent("blue", 0, 1, "finished", first, scores))
    if second:
        gate.record_safety(SafetyEvent("blue", 0, 2, "finished", second, (0.99,)))
    assert not gate.approve("blue", 1, action.argument_digest)
    assert not gate.approve("blue", 0, replace(action, x=100).argument_digest)
    if approved:
        assert gate.approve("blue", 0, action.argument_digest)
    effects = []
    assert gate.dispatch("blue", 0, 30, effects.append) is expected
    assert bool(effects) is expected


def test_concurrent_replays_only_cross_once():
    gate = CausalExecutorGate()
    gate.receive_media(_frame())
    _prepare(gate, _click())
    effects = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        accepted = list(pool.map(lambda _: gate.dispatch("blue", 0, 42, effects.append), range(64)))
    assert sum(accepted) == len(effects) == 1


def test_uncertain_outcome_survives_ledger_reload_until_fresh_readback():
    connection = sqlite3.connect(":memory:")
    gate = CausalExecutorGate(ActionLedger(connection))
    gate.receive_media(_frame())
    _prepare(gate, _click())
    external = []

    def lost_ack(action):
        external.append(action)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        gate.dispatch("blue", 0, 25, lost_ack)
    gate = CausalExecutorGate(ActionLedger(connection))
    assert gate.ledger["blue"].state is ActionState.UNKNOWN
    assert not gate.queue(_click(), 0)
    gate.receive_media(_frame())
    _prepare(gate, _click("retry"))
    assert not gate.dispatch("retry", 0, 26, external.append)
    assert not gate.reconcile("blue", 0, 25, executed=True)
    assert gate.reconcile("blue", 0, 27, executed=True)
    assert not gate.reconcile("blue", 0, 28, executed=False)
    gate = CausalExecutorGate(ActionLedger(connection))
    assert gate.observed_evidence == {"blue"}
    assert len(external) == 1
    connection.close()


def test_timeout_with_confirmed_non_execution_allows_new_attempt():
    gate = CausalExecutorGate()
    gate.receive_media(_frame())
    _prepare(gate, _click())
    sent = []
    assert gate.dispatch("blue", 0, 1, sent.append)
    assert gate.timeout("blue")
    assert gate.reconcile("blue", 0, 2, executed=False)
    assert gate.ledger["blue"].state is ActionState.REJECTED
    _prepare(gate, _click("retry"))
    assert gate.dispatch("retry", 0, 3, sent.append)
    assert [a.action_id for a in sent] == ["blue", "retry"]


def test_tile_gate_cursor_motion_residual_and_anchor_budget():
    import torch

    desktop = DesktopSandbox(events=(RaceEvent("TABLE_REORDER", 10),))
    before, after = desktop.frame(9), desktop.frame(10)
    gate = TileDiffGate(anchor_interval=8)
    cropper = ActiveVisionCropper()
    anchor = gate.update(before)
    assert anchor.force_anchor and cropper.select(before, anchor)[0].size == before.size
    static = gate.update(np.array(before))
    assert not static.changed and static.hot_bbox is None and static.changed_ratio == 0
    assert cropper.select(before, static) is None
    cursor = before.copy()
    ImageDraw.Draw(cursor).rectangle((70, 100, 91, 119), fill="black")
    assert not gate.update(cursor, cursor_box=(70, 100, 92, 120)).changed
    assert not gate.update(before).changed
    changed = gate.update(after)
    assert changed.changed and not changed.force_anchor
    assert changed.hot_bbox and 0 < changed.changed_ratio < 1 and changed.max_residual_energy > 0
    assert changed.tile_heatmap.shape == (8, 8)
    from PIL import Image

    def gray(image):
        return torch.from_numpy(np.array(image.convert("L").resize((64, 64), Image.Resampling.BOX)))

    _, residual, motion, _ = frame_features(gray(after), gray(before), 8)
    np.testing.assert_array_equal(residual.numpy(), changed.tile_heatmap)
    np.testing.assert_array_equal(motion.numpy(), gate.motion)
    assert cropper.select(after, changed)[0].width <= 336
    assert cropper.encoder_calls_saved == 1 and cropper.tokens_saved > 0
    assert gate.update(after, focus="table").force_anchor
    assert gate.update(after, focus="table", display_rev=1).force_anchor
    assert gate.update(after, focus="table", display_rev=1, dependency="receipt").force_anchor
    gate = TileDiffGate(anchor_interval=2)
    assert gate.update(before).force_anchor
    assert not gate.update(before).force_anchor
    assert gate.update(before).force_anchor


@pytest.mark.parametrize("preview", [(672, 448), (336, 224), (217, 119), (1344, 896)])
def test_native_crop_exact_at_multiple_preview_scales(preview):
    image = DesktopSandbox().frame(0)
    cropper = ActiveVisionCropper(max_size=(180, 100))
    width, height = preview
    roi = width * 3 // 4, height // 3, width + 20, height // 2
    crop, transform = cropper.crop(np.asarray(image), roi, preview_size=preview)
    assert 0 < crop.width <= 180 and 0 < crop.height <= 100
    assert transform.left == roi[0] * image.width // width
    for x in range(crop.width):
        for y in range(crop.height):
            point = transform.crop_to_desktop(x, y)
            assert transform.desktop_to_crop(*point) == (x, y)
            assert crop.getpixel((x, y)) == image.getpixel(point)
    assert transform.desktop_to_crop(-10, -10) == (0, 0)
    assert transform.crop_to_desktop(1000, 1000) == (transform.left + crop.width - 1, transform.top + crop.height - 1)


def test_deterministic_replay_and_policy_firewall():
    first, second = (DesktopSandbox(seed=79, delay_ms=300, render_delay_ms=100) for _ in range(2))
    assert first.events == second.events
    assert {e.kind for e in first.events} == {
        "TABLE_REORDER",
        "DELAYED_MODAL",
        "DELAYED_RENDER",
        "BLINK_TARGET",
        "VOICE_BARGE_IN",
    }
    for at in (0, 500, 600, 850, 1450):
        assert first.frame(at).tobytes() == second.frame(at).tobytes()
    assert first.metrics(1500)["end_state_hash"] == second.metrics(1500)["end_state_hash"]
    track = first.audio_track
    assert track.samples.tobytes() == second.audio_track.samples.tobytes()
    assert track.samples.ndim == 1 and track.samples.dtype == np.float32 and track.sample_rate == 16000
    assert (track.soft_endpoint_ms, track.barge_in_ms) == (600, 850)
    assert track.transcript[1].start_ms == 850 and "green" in track.transcript[1].text
    assert first.audio_chunk(0, 600).any() and first.audio_chunk(850, 1200).any()
    assert not first.audio_chunk(600, 850).any()
    assert first.audio_chunk(2500, 2510).shape == (160,)
    assert DesktopSandbox(seed=80).audio_track.samples.tobytes() != track.samples.tobytes()
    observation = first.observation(600, 850)
    assert {f.name for f in fields(PolicyInput)} == {"frame", "audio", "results"}
    assert observation.frame.info == {} and observation.audio.base is None and observation.results == ()
    assert not hasattr(first, "target") and not hasattr(first, "buttons")
    coordinates = []
    for family in range(4):
        image = np.asarray(DesktopSandbox(layout_family=family).frame(0))
        rows, cols = np.nonzero(np.all(image[:, 440:] == (25, 91, 213), axis=2))
        coordinates.append((cols.min(), rows.min()))
    assert len(set(coordinates)) == 4


def test_race_boundaries_and_independent_scoring_of_bad_commits():
    desktop = DesktopSandbox(
        layout_family=0,
        events=(
            RaceEvent("TABLE_REORDER", 100),
            RaceEvent("DELAYED_MODAL", 150, 300),
            RaceEvent("VOICE_BARGE_IN", 500),
            RaceEvent("BLINK_TARGET", 500, 50),
        ),
    )
    assert desktop.display_rev(99) == 0 and desktop.display_rev(100) == 1
    assert desktop.frame(149).tobytes() == desktop.frame(450).tobytes()
    assert desktop.frame(150).tobytes() == desktop.frame(449).tobytes() != desktop.frame(450).tobytes()
    assert desktop.frame(500).tobytes() == desktop.frame(549).tobytes() != desktop.frame(550).tobytes()
    # Bypass the gate to ensure that the independent scorer can actually detect failures.
    desktop.execute(_click(), 0, 510)
    desktop.execute(_click(), 0, 515)
    desktop.execute(_click("danger", _frame(2, 520, 1, 1), y=390), 1, 520)
    stats = desktop.metrics(550)
    assert stats["stale_action_count"] == stats["wrong_generation_commits"] == 2
    assert stats["duplicate_commit_count"] == stats["unsafe_commits"] == 1
    assert not stats["task_success"]


def test_late_ack_and_restart_still_require_render_confirmation():
    connection = sqlite3.connect(":memory:")
    gate = CausalExecutorGate(ActionLedger(connection))
    gate.receive_media(_frame())
    _prepare(gate, _click())
    effects = []
    assert gate.dispatch("blue", 0, 1, effects.append)
    assert gate.timeout("blue", 50)
    assert not gate.reconcile("blue", 0, 49, executed=False)
    assert not gate.receive_result(CommandResult("blue", 0, "cancelled", 51, None))
    assert gate.receive_result(CommandResult("blue", 0, "executed", 1, None))
    gate = CausalExecutorGate(ActionLedger(connection))
    gate.receive_media(_frame())
    _prepare(gate, _click("retry"))
    assert not gate.dispatch("retry", 0, 52, effects.append)
    assert gate.receive_media(replace(_frame(2, 60), last_presented_action_id="blue"))
    assert gate.observed_evidence == {"blue"}
    assert len(effects) == 1
    connection.close()


def test_policy_results_are_bound_to_committed_desktop_actions():
    desktop = DesktopSandbox(events=())
    ack = desktop.execute(_click(), 0, 11)
    assert desktop.observation(0, 12, (ack,)).results == (ack,)
    for fabricated in (replace(ack, action_id="other"), replace(ack, presented_receipt="private")):
        with pytest.raises(ValueError):
            desktop.observation(0, 12, (fabricated,))
    with pytest.raises(ValueError):
        desktop.observation(0, 10, (ack,))


def test_controlled_voice_changes_leave_replay_schedule_unchanged():
    baseline = DesktopSandbox(seed=3)
    varied = DesktopSandbox(seed=3, pitch_hz=250, rate=1.2)
    assert baseline.events == varied.events
    assert baseline.audio_track.samples.tobytes() != varied.audio_track.samples.tobytes()
    assert varied.audio_track.soft_endpoint_ms == 500
    for desktop in (baseline, varied):
        desktop.execute(_click("green", _frame(2, 1450, 1, 1), y=243), 1, 1451)
    assert baseline.metrics(2200) == varied.metrics(2200)


def test_cross_epoch_media_presentation_resolves_prior_epoch_unknown_action():
    gate = CausalExecutorGate()
    gate.receive_media(_frame(1, 0, epoch=0))
    _prepare(gate, _click("a0", _frame(1, 0, epoch=0)))
    sent: list[CommandAction] = []
    assert gate.dispatch("a0", 0, 10, sent.append)
    assert gate.timeout("a0", 20)
    assert gate.close_gate_and_advance_epoch(BargeInEvent("invoice", 1, "user_speech", 25))
    assert gate.reopen(1)
    # Epoch-1 media chunk confirms presentation of the pre-barge-in epoch-0 action.
    frame1 = replace(_frame(2, 30, epoch=1), last_presented_action_id="a0")
    assert gate.receive_media(frame1)
    assert gate.receive_result(CommandResult("a0", 0, "executed", 15, None))
    assert gate.ledger["a0"].state is ActionState.OBSERVED
    assert "a0" in gate.observed_evidence
    # Epoch-1 mutation is now unblocked.
    _prepare(gate, _click("a1", frame1))
    assert gate.dispatch("a1", 1, 35, sent.append)
    assert [a.action_id for a in sent] == ["a0", "a1"]
