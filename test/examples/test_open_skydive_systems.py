"""Controlled stimuli for visual state, probe leakage, scheduling and reporting."""

import asyncio
import json
import sys
from dataclasses import replace
from subprocess import CompletedProcess

import pytest
import torch
from PIL import Image

from examples.open_skydive import PROBE_CLASSES, DeltaVisionEncoder, telemetry
from examples.open_skydive.backends import open_backend
from examples.open_skydive.benchmark import main
from examples.open_skydive.calibration import ProbeSplit, fit_and_evaluate_probe
from examples.open_skydive.cpu import _CpuTrial
from examples.open_skydive.effects import Egress
from examples.open_skydive.runtime import OpenSkydiveSession, StreamOptions
from examples.open_skydive.sandbox import DesktopSandbox
from examples.open_skydive.scheduler import Arbiter
from examples.open_skydive.sensors import Observation
from examples.open_skydive.speculation import invoice
from examples.open_skydive.telemetry import Ledger


def test_deltas_use_last_confirmed_model_view():
    encoder = DeltaVisionEncoder()
    original = Image.new("RGB", (448, 224))
    first = encoder.encode(original, 10)
    assert first.full and first.tiles[0].header == "[screen=448x224 rev=0 anchor=10]"
    encoder.confirm(10)
    changed = original.copy()
    changed.paste("red", (10, 10, 20, 20))
    discarded = encoder.encode(changed, 11)
    assert discarded.changed_ratio == 1 / 64
    changed.paste("blue", (410, 200, 420, 210))
    delta = encoder.encode(changed, 12)
    assert delta.anchor_id == 10 and not delta.full
    assert delta.changed_ratio == delta.pixel_ratio == 2 / 64
    assert [t.box for t in delta.tiles] == [(0, 0, 56, 28), (392, 196, 448, 224)]
    assert delta.tiles[0].header == "[screen=448x224 rev=0 anchor=10] [replace x=0 y=0 w=56 h=28]"
    for tile in delta.tiles:
        assert tile.image.tobytes() == changed.crop(tile.box).tobytes()
        assert all(x % 28 == 0 for x in tile.box)
    encoder.drop(11)
    encoder.confirm(12)
    same = encoder.encode(changed, 13)
    assert same.anchor_id == 12 and not same.tiles and same.pixel_ratio == 0
    assert encoder.encode(original, 14).changed_ratio == 2 / 64


def test_mask_both_cursor_boxes_and_fallbacks():
    encoder = DeltaVisionEncoder(anchor_interval=2)
    base = Image.new("RGB", (224, 224))
    old, new = (25, 25, 33, 33), (50, 52, 62, 67)
    first = base.copy()
    first.paste("white", old)
    encoder.encode(first, 1, cursor_box=old)
    encoder.confirm(1)
    moved = base.copy()
    moved.paste("white", new)
    assert encoder.encode(moved, 2, cursor_box=new).changed_ratio == 0
    encoder.confirm(2)
    assert encoder.encode(moved, 3, cursor_box=new).full
    encoder.confirm(3)
    assert encoder.encode(moved, 4, display_rev=1).full
    assert encoder.encode(moved.resize((112, 112)), 5).full
    assert encoder.encode(Image.new("RGB", base.size, "red"), 6).pixel_ratio == 1


def test_alignment_merges_overlapping_components_and_accumulates_drift():
    encoder = DeltaVisionEncoder(energy_threshold=0.01)
    image = Image.new("RGB", (112, 112))
    encoder.encode(image, 0)
    encoder.confirm(0)
    for i in (1, 2):
        delta = encoder.encode(Image.new("RGB", image.size, (i, i, i)), i)
        assert not delta.tiles
        encoder.confirm(i)
    assert encoder.encode(Image.new("RGB", image.size, (3, 3, 3)), 3).full
    image.paste("red", (0, 0, 8, 8))
    image.paste("blue", (15, 15, 21, 21))
    delta = encoder.encode(image, 4)
    assert delta.changed_ratio == 2 / 64 and len(delta.tiles) == 1
    assert delta.pixel_ratio == 4 / 64


@pytest.mark.parametrize("classes", [3, 6, 8])
def test_calibration_split_isolation(classes):
    assert PROBE_CLASSES == ("LISTEN", "SPEAK", "ACT", "INTERRUPT", "ZOOM", "REVIEW")

    def split(name):
        return ProbeSplit(torch.eye(classes), torch.arange(classes), (name,) * classes)

    train, cal, test = split("train"), split("cal"), split("test")
    result = fit_and_evaluate_probe(train, cal, test, num_classes=classes)
    assert result.accuracy == result.macro_f1 == 1
    bad = replace(test, labels=test.labels.roll(1))
    changed = fit_and_evaluate_probe(train, cal, bad, num_classes=classes)
    torch.testing.assert_close(changed.weight, result.weight)
    assert result.temperature == changed.temperature
    assert changed.accuracy == changed.macro_f1 == 0
    assert changed.false_act_rate == pytest.approx(1 / (classes - 1))
    if classes >= 4:
        assert changed.false_interrupt_rate == pytest.approx(1 / (classes - 1))
    assert changed.ece > result.ece
    miscal = replace(cal, labels=cal.labels.roll(1))
    assert fit_and_evaluate_probe(train, miscal, test, num_classes=classes).temperature > result.temperature
    with pytest.raises(ValueError, match="disjoint"):
        fit_and_evaluate_probe(train, cal, cal, num_classes=classes)


def test_scheduler_fairness_and_slack():
    assert Arbiter("non_yielding", 4).grant(64, -100, 10) == ("A", 64)
    rr = Arbiter("round_robin", 4)
    assert [rr.grant(64, 0, 10) for _ in range(4)] == [("B", 1), ("A", 4)] * 2
    scheduler = Arbiter("slack_deadline", 8)
    assert scheduler.grant(64, 100, 10) == ("A", 8)
    assert [scheduler.grant(64, -100, 10)[0] for _ in range(12)] == list("BBBA" * 3)
    assert scheduler.max_consecutive == 3
    assert scheduler.grant(0, 100, 10) == ("B", 1)
    assert scheduler.grant(5, None, 10) == ("A", 5)


def test_gpu_zero_process_tree_peak_and_strict_limit(monkeypatch):
    values = iter([1024, 0, 1025])

    def sample(cmd, **kwargs):
        assert cmd[1:3] == ["-i", "0"]
        return CompletedProcess(cmd, 0, f"1, 12288\n2, {next(values)}\n3, 20000\n")

    monkeypatch.setattr(telemetry.subprocess, "run", sample)
    monkeypatch.setattr(telemetry, "_descendants", lambda root: {1, 2})
    monitor = telemetry.VramMonitor()
    assert monitor.check_vram_budget() == 13 * 1024
    assert monitor.check_vram_budget() == 13 * 1024
    with pytest.raises(MemoryError):
        monitor.check_vram_budget()
    assert monitor.peak_mib == 13 * 1024 + 1


def test_two_seed_cli_all_experiments(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--backend", "cpu", "--experiment", "all", "--seeds", "2", "--output-dir", str(tmp_path)],
    )
    main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(summary["runs"]) == 10 and summary["peak_mib"] == 0
    assert summary["faults"]["successful_schedules"] == 10000
    assert summary["faults"]["unauthorized_safety_passes"] == 0
    assert "Fault injection" in (tmp_path / "summary.md").read_text()
    for run in summary["runs"]:
        raw = json.loads((tmp_path / run["trace"]).read_text())
        assert raw["execution_mode"] == run["execution_mode"] == "assisted"
        spans = raw["spans"]
        assert all(s["execution_mode"] == "assisted" and 0 <= s["start_ms"] <= s["end_ms"] for s in spans)
        rows = raw["rows"]
        match run["experiment"]:
            case 1:
                full, delta, fresh, video = rows
                assert video["duration_s"] == 15 and full["duration_s"] == 30
                assert all(r["rebases"] >= 2 and r["peak_prefix"] <= 1536 for r in rows)
                assert delta["continuous"] and not fresh["continuous"]
                assert delta["visual_tokens_per_step"] < full["visual_tokens_per_step"]
                assert delta["kv_positions_per_s"] < full["kv_positions_per_s"]
                for arm in rows:
                    starts = [
                        s["metadata"]["audio_start_ms"]
                        for s in spans
                        if s["metadata"]["arm"] == arm["arm"] and "audio_samples" in s["metadata"]
                    ]
                    assert starts == list(range(0, arm["steps"] * 500, 500))
            case 2:
                assert len(rows) == 4 and all(r["matched_payloads"] for r in rows)
                assert all((r["intersection_ms"] > 0) == (r["policy"] != "serial") for r in rows)
            case 3:
                assert len(rows) == 12 and {r["delay_ms"] for r in rows} == {0, 150, 300, 500}
                assert all(r["generated_tokens"] == 16 and r["success"] for r in rows)
                for row in rows:
                    arm = f"{row['arm']}/{row['delay_ms']}"
                    selected = [s for s in spans if s["metadata"]["arm"] == arm]
                    render = next(s for s in selected if s["kind"] == "render")
                    plan = next(s for s in selected if s["kind"] == "prefill_decode")
                    if row["arm"] != "independent_overlap":
                        assert plan["start_ms"] >= render["end_ms"]
                    elif row["delay_ms"]:
                        assert plan["start_ms"] < render["end_ms"]
            case 4:
                assert len(rows) == 12 and any(r["pareto"] for r in rows)
                assert all(r["fairness_satisfied"] and r["urgent_aoi_p50_ms"] <= r["urgent_aoi_p95_ms"] for r in rows)
            case 5:
                assert rows[0]["parent_steps"] == 2 and rows[0]["in_flight"]
                assert rows[1]["macro_f1"] >= 0.9
                assert [r["p"] for r in rows[2:]] == [0.1, 0.3, 0.5, 0.7, 0.9]
                for r in rows[2:]:
                    if r["threshold"] is not None:
                        assert r["threshold"] == pytest.approx((r["L_ms"] + r["H_ms"]) / (r["B_ms"] + r["L_ms"]))


def test_zero_memory_when_no_gpu_process_is_active(monkeypatch):
    monkeypatch.setattr(telemetry.subprocess, "run", lambda cmd, **kw: CompletedProcess(cmd, 0, ""))
    assert telemetry.check_vram_budget() == 0


def test_inactive_cursor_does_not_resurface_two_moves_later():
    encoder = DeltaVisionEncoder()
    for i, x in enumerate((0, 27, 58, 91)):
        image = Image.new("RGB", (224, 224))
        box = x, 27, x + 10, 41
        image.paste("white", box)
        delta = encoder.encode(image, i, cursor_box=box)
        if i:
            assert not delta.tiles
        encoder.confirm(i)


def test_barge_in_during_trial_setup_does_not_deadlock_ingress(monkeypatch):
    async def run():
        trace = Ledger("assisted")
        async with open_backend("cpu") as backend:
            session = OpenSkydiveSession(backend, trace, StreamOptions(interrupt_ms=100), seed=0)
            real_append = _CpuTrial.append_prepared

            async def interrupt_during_setup(self, prepared):
                await real_append(self, prepared)
                session.barge_in()

            monkeypatch.setattr(_CpuTrial, "append_prepared", interrupt_during_setup)
            await asyncio.wait_for(session.run(invoice(session, follow_up=True)), timeout=5)
            assert any(s.kind == "trial_cancel" and s.metadata["in_flight"] is False for s in trace.spans)

    asyncio.run(run())


def test_egress_dispatch_enforces_deadline_on_real_queue_delay(monkeypatch):
    trace = Ledger("assisted")
    desktop = DesktopSandbox(seed=0)
    egress = Egress(trace, desktop)
    egress.open()
    obs = Observation(desktop.frame(1950), desktop.audio_chunk(850, 1950), 2, desktop.display_rev(1950), start_ms=850)
    clock = [100.0]
    monkeypatch.setattr(trace, "now", lambda: clock[0])
    egress.propose(obs, egress.gate.epoch, (0.0,) * 6, "BLUE")
    intent = egress.queue.get_nowait()
    assert intent is not None and intent.action is not None
    # Simulate 300 ms host queue delay exceeding the 250 ms action deadline.
    clock[0] = 400.0
    egress._dispatch(intent.action, intent.epoch, intent.enqueued_ms)
    dispatch = next(s for s in trace.spans if s.kind == "dispatch")
    assert dispatch.metadata["committed"] is False
    assert dispatch.metadata["age_ms"] == 300
