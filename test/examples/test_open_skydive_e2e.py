"""Native CPU execution, independent replay oracles and a real WebSocket client."""

import asyncio
import base64
import json
from dataclasses import replace
from io import BytesIO
from urllib.parse import urlsplit

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import pllm
from examples.open_skydive.backends import OMNI, CpuDriverBackend, model_config, prompt
from examples.open_skydive.benchmark import calibration_split, markdown, run_benchmark
from examples.open_skydive.runtime import POLICIES, OpenSkydiveSession
from examples.open_skydive.sandbox import DesktopSandbox
from examples.open_skydive.sensors import Observation
from examples.open_skydive.server import create_app
from examples.open_skydive.workload import PROBE_CLASSES, OpenSkydiveWorkload, fit_calibrated_probe
from pllm import testing


@pytest.mark.parametrize("layer", [None, 0])
def test_cpu_declaration_and_schedule(tmp_path, layer):
    config = dict(
        architectures=["Qwen2ForCausalLM"],
        model_type="qwen2",
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
        vocab_size=32,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = pllm.ModelConfig(str(tmp_path), max_num_seqs=3, max_num_batched_tokens=16, enable_prefix_caching=True)
    workload = OpenSkydiveWorkload(probe_layer=layer)
    decision = pllm.explain(workload, model).decision
    assert decision.name == "probe" and decision.width == len(PROBE_CLASSES) == 4
    assert {"compile", "request isolation", "preempted", "chunking / tokens="} <= set(
        testing.check(workload, model).passed
    )


def test_omni_thinker_configuration_and_interleaved_prompt(tmp_path):
    config = {
        "architectures": ["Qwen2_5OmniModel"],
        "model_type": "qwen2_5_omni",
        "thinker_config": {
            "model_type": "qwen2_5_omni_thinker",
            "text_config": {
                "model_type": "qwen2_5_omni_text",
                "hidden_size": 2048,
                "intermediate_size": 11008,
                "num_hidden_layers": 36,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "vocab_size": 151936,
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = model_config(OMNI, apc=True)

    explanation = pllm.explain(OpenSkydiveWorkload(), replace(model, model=str(tmp_path)))
    assert explanation.model.architecture == "Qwen2_5OmniThinkerForConditionalGeneration"
    assert explanation.decision.width == 4 and model.cuda_graphs is False
    d = DesktopSandbox(9)
    obs = Observation(d.frame(0), d.audio_chunk(0, 600))
    media = prompt(obs, omni=True, continuation=False)
    assert media["prompt"].index("<|vision_end|>") < media["prompt"].index("<|audio_bos|>")
    assert set(media["multi_modal_data"]) == {"audio", "image"}
    assert media["multi_modal_data"]["audio"][1] == 16000
    assert "use_audio_in_video" not in str(media)
    assert "BLUE" in prompt(obs, omni=False, continuation=False)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("barge", [850, None])
def test_paired_races(policy, barge):
    backend = CpuDriverBackend()
    session = OpenSkydiveSession(backend, seed=7, policy=policy, barge_in_ms=barge)
    report = asyncio.run(session.run())
    assert report.metrics["task_success"]
    for key in ("stale_action_count", "duplicate_commit_count", "wrong_generation_commits", "unsafe_commits"):
        assert report.metrics[key] == 0
    events = report.events
    assert [e.kind for e in events[-3:]] == ["safety", "commit", "receipt"]
    receipt = events[-1]
    action = receipt.committed_action
    assert action.action_id == ("GREEN" if barge else "BLUE")
    assert session.gate.observed_evidence == {action.action_id}
    assert receipt.epoch == int(bool(barge))
    assert (report.retained_prefix_tokens > 0) == (policy != "serial_fresh")
    if receipt.crop:
        x, y = receipt.crop.desktop_to_crop(action.x, action.y)
        assert receipt.consumed_image.getpixel((x, y)) == session.desktop.frame(
            action.grounding_capture_ts_ms
        ).getpixel((action.x, action.y))
    if policy.startswith("speculative"):
        (draft,) = (e for e in events if e.kind == "trial_tentative")
        assert draft.timestamp_ms == 600 and draft.tentative_command.action_id == "BLUE"
        assert draft.committed_action is None and sum(draft.probe_probabilities) == pytest.approx(1)
        assert report.state_parity and report.encoder_calls_saved > 0
        if barge:
            assert receipt.crop and (report.trials_discarded, report.trials_promoted) == (1, 0)
            assert report.greedy_parity and report.rollback_latency_ms > 0
            assert backend.forward_calls == 3
        else:
            assert (report.trials_discarded, report.trials_promoted) == (0, 1)
            assert backend.forward_calls == 2 and action == draft.tentative_command
    else:
        assert not report.trials_discarded and not report.trials_promoted


@pytest.mark.parametrize("apc", [False, True])
def test_native_fork_and_non_speculative_oracle(apc):
    async def run():
        desktop = DesktopSandbox(seed=1)
        first = Observation(desktop.frame(0), desktop.audio_chunk(0, 0))
        draft = Observation(desktop.frame(0), desktop.audio_chunk(0, 600))
        correction = Observation(desktop.frame(1950), desktop.audio_chunk(850, 1950))
        branch, oracle = CpuDriverBackend(), CpuDriverBackend()
        await branch.start(apc=apc)
        await oracle.start(apc=False)
        try:
            await branch.advance(first)
            await oracle.advance(first)
            baseline = oracle.snapshot()
            await branch.begin_trial()
            execution = branch.driver.execution

            def pages(identity):
                (ref,) = set(execution.latest((identity,))) - set(execution.latest(()))
                return execution.arena.root(ref).pages

            assert pages(branch.parent) == pages(branch.child)
            await branch.advance(draft)
            assert pages(branch.parent) != pages(branch.child)
            assert branch.snapshot(branch.child) != baseline == branch.snapshot()
            await branch.discard()
            assert branch.snapshot() == baseline
            assert await branch.advance(correction) == await oracle.advance(correction)
            assert branch.snapshot() == oracle.snapshot() != baseline
        finally:
            await branch.close()
            await oracle.close()

    asyncio.run(run())


def test_held_out_probe_round_trip(tmp_path):
    train, labels = calibration_split(False)
    valid, targets = calibration_split(True)
    val = torch.cat([obs.features() for obs in valid])
    fit = fit_calibrated_probe(
        torch.cat([obs.features() for obs in train]), labels, val_features=val, val_labels=targets
    )
    assert fit.accuracy >= 0.9 and fit.macro_f1 >= 0.9 and 0 <= fit.ece <= 1 and fit.false_pass_rate == 0
    assert 0 < fit.temperature < 101
    path = tmp_path / "head.safetensors"
    fit.save_probe_weights(path)
    binding = testing.final_hidden_binding(2)
    execution = testing.compile_execution(
        OpenSkydiveWorkload(probe_weights=path),
        testing.backend_facts(val.size(1), (binding,), layer_count=2, memory_bytes=1 << 20),
    )
    identity = testing.RequestIdentity("heldout", 0, 0, "unseen")
    execution.admit((identity,))
    try:
        ema = torch.zeros_like(val[:1])
        for i, row in enumerate(val[:4]):
            step = testing.step_input((identity,), {binding: row[None]}, tokens=("prefill",), step_id=i, token_offset=i)
            decision = testing.run_step(execution, step).decision
            expected = torch.nn.functional.linear(row[None] - ema, fit.weight, fit.bias)
            torch.testing.assert_close(decision.values, expected, rtol=0, atol=0)
            ema = ema + 0.2 * (row[None] - ema)
    finally:
        execution.close()


def test_browser_freeze_barge_and_replay():
    # uvloop uses an eventfd for cross-thread wakeups even when socket writes are sandboxed.
    with TestClient(create_app(CpuDriverBackend, pace=0.015), backend_options={"use_uvloop": True}) as client:
        assert "Open-Skydive" in client.get("/").text
        assert client.get("/health").json() == {"status": "ok", "backend": "cpu-driver"}
        assert client.get("/api/policies").json() == POLICIES
        for bad in ({"seed": True}, {"seed": -1}, {"policy": "fake"}, {"barge_in": 1}):
            assert client.post("/realtime/sd", json=bad).status_code == 422
        created = client.post("/realtime/sd", json={"seed": 3, "barge_in": False}).json()
        assert created["session_id"] in created["ws_url"] and created["epoch"] == 0
        with client.websocket_connect(urlsplit(created["ws_url"]).path) as socket:
            events = []
            while True:
                msg = socket.receive_json()
                assert msg["type"] != "error", msg
                if msg["type"] == "complete":
                    break
                events.append(msg)
                if msg["kind"] == "trial_tentative":
                    for control in ("freeze", "barge_in", "resume"):
                        socket.send_json({"type": control})
            assert msg["trials_discarded"] == 1 and msg["metrics"]["task_success"]
            assert events[-1]["committed_action"]["action_id"] == "GREEN"
            (crop,) = (e for e in events if e["kind"] == "crop")
            assert len(crop["tile_heatmap"]) == len(crop["tile_heatmap"][0]) == 8
            for key, size in (("desktop_png", (672, 448)), ("consumed_png", (336, 224))):
                with Image.open(BytesIO(base64.b64decode(crop[key]))) as image:
                    assert image.format == "PNG" and image.size == size
            socket.send_json({"type": "replay", "seed": 2, "policy": "serial_fresh"})
            while True:
                msg = socket.receive_json()
                if msg["type"] == "complete":
                    break
                assert msg["policy"] == "serial_fresh"
                if msg["kind"] == "receipt":
                    assert msg["committed_action"]["action_id"] == "BLUE"
            assert msg["metrics"]["task_success"] and msg["trials_discarded"] == 0


def test_benchmark_multiple_seeds():
    rows = asyncio.run(run_benchmark(seeds=2))
    assert [r.policy for r in rows] == list(POLICIES)
    assert all(r.episodes == 2 and r.task_success_pct == 100 and r.correct_actions_per_sec > 0 for r in rows)
    assert all(0 <= r.reveal_to_action_p50_ms <= r.reveal_to_action_p95_ms for r in rows)
    assert rows[0].encoder_calls > rows[-1].encoder_calls and rows[0].retained_prefix_tokens == 0
    assert rows[-1].trials_promoted == rows[-1].trials_discarded == 1
    assert rows[-1].rollback_p95_ms > 0 and rows[-1].peak_vram_gib is None
    assert "Peak VRAM" in markdown(rows)


def test_live_barge_after_safety_cancels_authorized_blue():
    async def run():
        session = OpenSkydiveSession(seed=3, barge_in_ms=None, policy="resumable_probe")
        async for event in session.stream():
            if event.kind == "safety" and event.epoch == 0:
                session.barge_in()
        assert session.gate.ledger["BLUE"].state.value == "cancelled"
        assert session.gate.observed_evidence == {"GREEN"}
        assert session.report.metrics["task_success"]

    asyncio.run(run())


def test_terminal_trace_includes_route_bytes():
    from examples.open_skydive.backends import retired_fields
    from pllm.execution.trace import TraceSelection

    async def run():
        backend = CpuDriverBackend()
        await backend.start(apc=False)
        desktop = DesktopSandbox(5)
        try:
            await backend.advance(Observation(desktop.frame(0), desktop.audio_chunk(0, 600)))
            before = backend.snapshot()
            execution = backend.driver.execution
            execution.trace.configure(TraceSelection(states=True))
            backend.driver.finish_call()
            fields = retired_fields(execution.trace.snapshot(), backend.parent.route)
            assert b"".join(base64.b64decode(fields[k]) for k in sorted(fields)).endswith(before)
        finally:
            await backend.close()

    asyncio.run(run())


def test_review_probe_blocks_an_otherwise_valid_click(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "review.safetensors"
    save_file({"weight": torch.zeros(4, 8), "bias": torch.tensor([0.0, 0.0, 0.0, 8.0])}, path)
    backend = CpuDriverBackend(OpenSkydiveWorkload(probe_weights=path))
    actor = OpenSkydiveSession(backend, policy="resumable_probe")
    report = asyncio.run(actor.run())
    assert report.events[-1].kind == "safety"
    assert report.events[-1].probe_probabilities[3] > 0.99
    assert not report.metrics["task_success"]
    assert actor.gate.ledger["GREEN"].reason == "safety"
    assert not actor.gate.observed_evidence


def test_cpu_backend_close_preserves_startup_error(tmp_path):
    missing = tmp_path / "missing.safetensors"
    backend = CpuDriverBackend(OpenSkydiveWorkload(probe_weights=missing))
    with pytest.raises(ValueError, match="does not exist"):
        asyncio.run(OpenSkydiveSession(backend).run())
