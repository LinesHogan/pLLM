"""Native CPU execution, independent replay oracles and a real WebSocket client."""

import asyncio
import json
from dataclasses import replace
from urllib.parse import urlsplit

import pytest
import torch
from fastapi.testclient import TestClient

import pllm
from examples.open_skydive.backends import OMNI, model_config, open_backend, prompt
from examples.open_skydive.runtime import OpenSkydiveSession, StreamOptions
from examples.open_skydive.sandbox import DesktopSandbox
from examples.open_skydive.sensors import Observation, window
from examples.open_skydive.server import create_app
from examples.open_skydive.speculation import barge_run, calibrate, invoice
from examples.open_skydive.telemetry import Ledger
from examples.open_skydive.workload import PROBE_CLASSES, OpenSkydiveWorkload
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
    assert decision.name == "probe" and decision.width == len(PROBE_CLASSES) == 6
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
    assert explanation.decision.width == 6 and model.cuda_graphs is False
    d = DesktopSandbox(9)
    obs = Observation(d.frame(0), d.audio_chunk(0, 600))
    media = prompt(obs)
    assert media["prompt"].index("<|vision_eos|>") < media["prompt"].index("<|audio_bos|>")
    assert set(media["multi_modal_data"]) == {"audio", "image"}
    assert media["multi_modal_data"]["audio"][1] == 16000
    assert "use_audio_in_video" not in str(media)
    assert model.kv_cache_memory_bytes == 256 << 20
    assert model.limit_mm_per_prompt == {"image": 8, "audio": 8, "video": 2}
    assert model.mm_processor_kwargs == {"use_audio_in_video": False}
    assert model.max_num_seqs >= 4
    assert "<|vision_bos|><|IMAGE|><|vision_eos|>" in media["prompt"]
    assert "BLUE" not in media["prompt"]
    clip = prompt(window(0, 0, video=True))
    assert "<|vision_bos|><|VIDEO|><|vision_eos|>" in clip["prompt"]
    payload = clip["multi_modal_data"]
    assert payload["video"].shape == (2, 280, 448, 3) and payload["video"].dtype.name == "uint8"
    assert payload["audio"][0].dtype.name == "float32"


@pytest.mark.parametrize("promote", [False, True])
def test_native_fork_matches_non_speculative_oracle(promote):
    async def run():
        async with open_backend("cpu") as backend:
            async with (
                backend.sequence("parent", release_route_on_exit=False) as seq,
                backend.sequence("oracle") as oracle,
            ):
                first, draft, next_turn = [await backend.prepare_media(window(2, i)) for i in range(3)]
                for writer in (seq, oracle):
                    await writer.append_prepared(first)
                    await writer.advance(max_new_tokens=2)
                before = seq.capacity
                async with seq.begin_trial(max_tokens=2) as trial:
                    await trial.append_prepared(draft)
                    unit = await trial.advance(max_new_tokens=2)
                    assert (await trial.trajectory())[0] == 1
                    assert seq.capacity == before
                    if promote:
                        await trial.promote()
                        await oracle.append_prepared(draft)
                        assert unit.logits == (await oracle.advance(max_new_tokens=2)).logits
                    else:
                        await trial.cancel()
                assert seq.capacity == oracle.capacity
                for writer in (seq, oracle):
                    await writer.append_prepared(next_turn)
                    await writer.advance(max_new_tokens=2)
                torch.testing.assert_close(await seq.trajectory(), await oracle.trajectory(), atol=0, rtol=0)
                assert int((await seq.trajectory())[0]) == 1 + promote
            assert await backend.release_route("parent") == 1
            assert await backend.release_route("parent") == 0

    asyncio.run(run())


def test_held_out_probe_round_trip(tmp_path):
    async def run():
        async with open_backend("cpu") as backend:
            result = await calibrate(backend, Ledger(backend.execution_mode), 1)
        assert result.accuracy >= 0.9 and result.macro_f1 >= 0.9 and 0 <= result.ece <= 1
        assert result.false_act_rate == result.false_interrupt_rate == 0
        path = tmp_path / "head.safetensors"
        result.save_probe_weights(path)
        async with open_backend("cpu", OpenSkydiveWorkload(probe_weights=path)) as backend:
            async with backend.sequence("heldout") as seq:
                ema = torch.zeros((1, 8))
                for i in range(4):
                    obs = window(81, i)
                    await seq.append_prepared(await backend.prepare_media(obs))
                    unit = await seq.advance(max_new_tokens=1)
                    feature = obs.features() - ema
                    row = await seq.trajectory()
                    assert int(row[0]) == i
                    torch.testing.assert_close(row[1:], feature[0])
                    expected = torch.nn.functional.linear(feature, result.weight, result.bias)
                    torch.testing.assert_close(torch.tensor(unit.logits), expected[0])
                    ema += 0.2 * feature

    asyncio.run(run())


def test_immediate_barge_in_during_slow_trial_cancellation(monkeypatch):
    from examples.open_skydive.cpu import _CpuTrial

    async def run():
        settling = asyncio.Event()
        finish = asyncio.Event()
        cancel = _CpuTrial.cancel

        async def delayed(trial):
            settling.set()
            await finish.wait()
            await cancel(trial)

        monkeypatch.setattr(_CpuTrial, "cancel", delayed)
        async with open_backend("cpu") as backend:
            trace = Ledger(backend.execution_mode)
            actor = OpenSkydiveSession(backend, trace, StreamOptions(observe_state=True, interrupt_ms=5000))
            task = asyncio.create_task(actor.run(invoice(actor)))
            await asyncio.wait_for(actor.trial_started.wait(), 2)
            assert actor.output.playing and actor.output.played_samples > 0
            actor.barge_in()
            assert actor.output.local_stop_ms < 5
            assert not actor.output.playing
            assert not actor.output.gate.is_open and actor.output.gate.epoch == 1
            await asyncio.wait_for(settling.wait(), 2)
            assert not task.done() and actor.cancel_ms is None
            finish.set()
            await asyncio.wait_for(task, 2)
            assert actor.steps == [1, 2] and actor.output.gate.observed_evidence == {"GREEN"}
            assert actor.output.desktop.metrics(3000)["task_success"]
            kinds = [s.kind for s in trace.spans]
            assert kinds.index("barge_in") < kinds.index("trial_cancel") < kinds.index("dispatch")
            assert all(s.epoch == 1 for s in trace.spans if s.kind == "dispatch")

    asyncio.run(run())


def test_review_probe_blocks_an_otherwise_valid_click(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "review.safetensors"
    save_file({"weight": torch.zeros(6, 8), "bias": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 8.0])}, path)

    async def run():
        async with open_backend("cpu", OpenSkydiveWorkload(probe_weights=path)) as backend:
            trace = Ledger(backend.execution_mode)
            result = await barge_run(backend, trace, 0)
            assert not result["task_success"]
            assert not any(s.kind == "dispatch" for s in trace.spans)
            assert any("review" in s.metadata for s in trace.spans)

    asyncio.run(run())


def test_profiler_traces_and_live_websocket():
    with TestClient(create_app(), backend_options={"use_uvloop": True}) as client:
        page = client.get("/").text
        assert "Open-Skydive" in page and "Serial Reference" in page and "<script src" not in page
        assert client.get("/health").json()["execution_mode"] == "assisted"
        assert len(client.get("/api/scenarios").json()) == 5
        for i in range(1, 6):
            response = client.get(f"/api/traces/{i}?delay_ms=0&quantum=2")
            assert response.status_code == 200
            profile = response.json()
            assert profile["experiment"] == i and profile["execution_mode"] == "assisted"
            arms = {s["metadata"]["arm"] for s in profile["spans"]}
            assert {profile["selected_arm"], profile["serial_reference"]} <= arms
        profile = client.get("/api/traces/3?overlap=false&delay_ms=150").json()
        assert profile["selected_arm"] == "serial/150"
        for url in ("6", "1?quantum=3", "2?delay_ms=1"):
            assert client.get("/api/traces/" + url).status_code == 422
        assert client.post("/realtime/sd", json={"seed": True}).status_code == 422
        created = client.post("/realtime/sd", json={"seed": 3}).json()
        with client.websocket_connect(urlsplit(created["ws_url"]).path) as socket:
            sent = False
            while True:
                msg = socket.receive_json()
                if msg["type"] == "complete":
                    break
                if not sent and any(s["kind"] == "trial_fork" for s in msg["spans"]):
                    socket.send_json({"type": "barge_in"})
                    sent = True
            assert sent and msg["rows"][0]["local_stop_ms"] < 5
            assert {"trial_cancel", "barge_in", "dispatch"} <= {s["kind"] for s in msg["spans"]}
