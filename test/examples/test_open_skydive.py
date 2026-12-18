"""CPU contract, action parser, visual delta, and FastAPI UI tests for examples/open_skydive."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import pllm
from examples.open_skydive.server import create_app
from examples.open_skydive.session import build_config, is_multimodal_model, model_family
from examples.open_skydive.vision import (
    DeltaFrameCompressor,
    decode_image_b64,
    encode_jpeg_b64,
    extract_target_color,
    parse_grounding_action,
)
from examples.open_skydive.workload import PROBE_LABELS, SkydiveWorkload
from pllm import testing


def test_skydive_workload_passes_cpu_contracts_and_emits_nonzero_probe() -> None:
    workload = SkydiveWorkload()
    config = build_config("Qwen/Qwen2.5-0.5B-Instruct")
    report = pllm.explain(workload, config)
    assert report.decision is not None
    assert report.decision.name == "probe"
    assert report.preemption == "keep"
    assert not report.eager_reason
    result = testing.check(workload, config)
    assert result.passed
    assert len(PROBE_LABELS) == 4


def test_grounding_action_parser_handles_uitars_maiui_and_color_directives() -> None:
    # UI-TARS normalized 0..1000 click
    a1 = parse_grounding_action("Thought: Click red.\nAction: click(start_box='(500,250)')", width=560, height=420)
    assert a1.kind == "click" and a1.x == 280.0 and a1.y == 105.0

    # MAI-UI JSON tool-call click
    a2 = parse_grounding_action(
        '<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[250,500]}}</tool_call>',
        width=560,
        height=420,
    )
    assert a2.kind == "click" and a2.x == 140.0 and a2.y == 210.0

    # Scroll/pan direction
    a3 = parse_grounding_action("Action: scroll(start_box='(500,500)', direction='right')", width=560, height=420)
    assert a3.kind == "pan" and a3.dx > 0 and a3.dy == 0

    # Bilingual target color extraction
    assert extract_target_color("Switch to blue targets!", "red") == "blue"
    assert extract_target_color("改点绿点", "red") == "green"
    assert extract_target_color("Keep shooting", "yellow") == "yellow"


def test_delta_frame_analyzer_classifies_keyframe_skip_and_delta() -> None:
    analyzer = DeltaFrameCompressor()
    base = np.full((420, 560, 3), 16, dtype=np.uint8)
    frame0 = Image.fromarray(base)

    first = analyzer.analyze(frame0)
    assert first.mode == "keyframe" and first.pixel_ratio == 1.0

    static = analyzer.analyze(frame0.copy())
    assert static.mode == "skip" and static.image is None

    moved = base.copy()
    moved[40:90, 50:100] = (242, 54, 68)
    delta = analyzer.analyze(Image.fromarray(moved))
    assert delta.mode == "delta_crop" and 0.0 < delta.pixel_ratio < 0.3

    decoded = decode_image_b64(encode_jpeg_b64(frame0), width=560, height=420)
    assert decoded.size == (560, 420)


def test_skydive_http_server_serves_aim_lab_html_and_health() -> None:
    app = create_app(model="ByteDance-Seed/UI-TARS-2B-SFT", start_engine=False)
    assert is_multimodal_model("ByteDance-Seed/UI-TARS-2B-SFT")
    assert model_family("ByteDance-Seed/UI-TARS-2B-SFT") == "ui-tars"
    assert model_family("Tongyi-MAI/MAI-UI-2B") == "mai-ui"
    assert not is_multimodal_model("Qwen/Qwen2.5-0.5B-Instruct")
    with TestClient(app) as client:
        html = client.get("/")
        assert html.status_code == 200
        assert "Open-Skydive Aim-Lab" in html.text
        assert "Stale Blocked" in html.text
        health = client.get("/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["status"] == "ok"
        assert payload["family"] == "ui-tars"
