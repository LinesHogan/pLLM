"""Viewport frame decoding, visual delta measurement, and GUI grounding action parsing."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from io import BytesIO
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ValidationError

CompressionMode = Literal["keyframe", "delta_crop", "skip"]
ActionKind = Literal["click", "pan", "wait"]

VALID_COLORS = ("red", "blue", "green", "yellow")


@dataclass(frozen=True)
class FrameCompression:
    """Result of comparing an incoming viewport frame against the previous reference frame."""

    mode: CompressionMode
    image: Image.Image | None
    change_ratio: float
    pixel_ratio: float
    bbox: tuple[int, int, int, int] | None
    preview_jpeg_b64: str


@dataclass(frozen=True)
class ParsedAction:
    """Normalized GUI action parsed from UI-TARS, MAI-UI, or Qwen-VL output."""

    kind: ActionKind
    x: float | None = None
    y: float | None = None
    dx: float = 0.0
    dy: float = 0.0
    thought: str = ""
    raw: str = ""


def decode_image_b64(data_url_or_b64: str, *, width: int = 560, height: int = 420) -> Image.Image:
    """Decode a browser data URL or raw base64 image into exact ViT-aligned viewport dimensions."""
    payload = data_url_or_b64.split(",", 1)[-1]
    image = Image.open(BytesIO(base64.b64decode(payload))).convert("RGB")
    target_w = max(56, (width // 28) * 28)
    target_h = max(56, (height // 28) * 28)
    if image.size != (target_w, target_h):
        image = image.resize((target_w, target_h), Image.Resampling.BILINEAR)
    return image


def encode_jpeg_b64(image: Image.Image, *, quality: int = 80) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def extract_target_color(text: str, current: str) -> str:
    """Infer target color from natural-language user instructions (English or Chinese)."""
    lowered = text.lower()
    aliases = (
        ("red", ("red", "红", "红色", "红点")),
        ("blue", ("blue", "蓝", "蓝色", "蓝点")),
        ("green", ("green", "绿", "绿色", "绿点")),
        ("yellow", ("yellow", "黄", "黄色", "黄点", "金")),
    )
    for color, tokens in aliases:
        if any(tok in lowered for tok in tokens):
            return color
    return current


class _JsonActionFields(BaseModel):
    action: str = ""
    direction: str = "right"
    coordinate: tuple[float, float] | None = None
    point: tuple[float, float] | None = None
    point_2d: tuple[float, float] | None = None
    bbox_2d: tuple[float, float, float, float] | None = None


class _JsonActionEnvelope(_JsonActionFields):
    arguments: _JsonActionFields | None = None


def parse_grounding_action(raw: str, *, width: int = 560, height: int = 420) -> ParsedAction:
    """Parse click/pan/wait actions across UI-TARS, MAI-UI, and Qwen-VL coordinate formats."""
    thought_match = re.search(r"(?:Thought|<thinking>)\s*:?\s*(.*?)(?:Action:|<tool_call>|\{|$)", raw, re.DOTALL)
    thought = (
        thought_match.group(1).strip().splitlines()[0][:120] if thought_match and thought_match.group(1).strip() else ""
    )

    # 1. JSON tool-call style (MAI-UI / Qwen3-VL / Qwen2.5-VL): {"coordinate": [x, y]} or {"bbox_2d": [...]}
    json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, re.DOTALL)
    if json_match:
        try:
            env = _JsonActionEnvelope.model_validate_json(json_match.group(0))
            fields = env.arguments or env
            action_name = (fields.action or env.action).lower()
            if action_name in ("wait", "terminate", "finished"):
                return ParsedAction("wait", thought=thought, raw=raw)
            if action_name in ("swipe", "scroll", "pan"):
                return _pan_from_direction(fields.direction.lower(), thought=thought, raw=raw)
            coord = fields.coordinate or fields.point or fields.point_2d
            if coord is not None:
                return _click_from_norm(coord[0], coord[1], width, height, thought=thought, raw=raw)
            if fields.bbox_2d is not None:
                x1, y1, x2, y2 = fields.bbox_2d
                return _click_from_norm((x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height, thought=thought, raw=raw)
        except ValidationError:
            pass

    # 2. UI-TARS action syntax: click(start_box='(x,y)') / scroll(..., direction='right') / drag(...)
    action_section = raw.split("Action:", 1)[-1] if "Action:" in raw else raw
    m_scroll = re.search(r"scroll\(.*?direction\s*=\s*['\"](\w+)['\"]", action_section, re.IGNORECASE | re.DOTALL)
    if m_scroll:
        return _pan_from_direction(m_scroll.group(1).lower(), thought=thought, raw=raw)
    m_drag = re.search(r"drag\([^)]*?\((\d+)\s*,\s*(\d+)\)[^)]*?\((\d+)\s*,\s*(\d+)\)", action_section)
    if m_drag:
        x1, y1, x2, y2 = (int(m_drag.group(i)) for i in range(1, 5))
        return ParsedAction(
            "pan",
            dx=float(x1 - x2) * width / 1000.0,
            dy=float(y1 - y2) * height / 1000.0,
            thought=thought,
            raw=raw,
        )
    m_click = re.search(r"\((\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\)", action_section)
    if m_click:
        return _click_from_norm(
            float(m_click.group(1)), float(m_click.group(2)), width, height, thought=thought, raw=raw
        )
    if "wait" in action_section.lower():
        return ParsedAction("wait", thought=thought, raw=raw)
    return ParsedAction("wait", thought=thought, raw=raw)


def _click_from_norm(nx: float, ny: float, width: int, height: int, *, thought: str, raw: str) -> ParsedAction:
    # Both UI-TARS and MAI-UI emit normalized 0..1000 coordinates.
    if nx <= 1.0 and ny <= 1.0:
        px, py = nx * width, ny * height
    else:
        px, py = nx * width / 1000.0, ny * height / 1000.0
    px = max(0.0, min(float(width), px))
    py = max(0.0, min(float(height), py))
    return ParsedAction("click", x=round(px, 1), y=round(py, 1), thought=thought, raw=raw)


def _pan_from_direction(direction: str, *, thought: str, raw: str) -> ParsedAction:
    vectors = {
        "right": (220.0, 0.0),
        "left": (-220.0, 0.0),
        "down": (0.0, 170.0),
        "up": (0.0, -170.0),
    }
    dx, dy = vectors.get(direction, (220.0, 0.0))
    return ParsedAction("pan", dx=dx, dy=dy, thought=thought, raw=raw)


class DeltaFrameCompressor:
    """Measure frame-to-frame visual change for telemetry and static-frame skipping."""

    def __init__(self, *, pixel_diff_threshold: int = 18, skip_ratio: float = 0.004) -> None:
        self._pixel_diff_threshold = pixel_diff_threshold
        self._skip_ratio = skip_ratio
        self._previous: np.ndarray | None = None

    def reset(self) -> None:
        self._previous = None

    def analyze(self, frame: Image.Image, *, force_keyframe: bool = False) -> FrameCompression:
        current = np.asarray(frame, dtype=np.int16)
        height, width = current.shape[:2]
        if force_keyframe or self._previous is None or self._previous.shape != current.shape:
            self._previous = current
            return FrameCompression("keyframe", frame, 1.0, 1.0, (0, 0, width, height), encode_jpeg_b64(frame))
        diff = np.abs(current - self._previous).max(axis=-1)
        changed = diff >= self._pixel_diff_threshold
        change_ratio = float(changed.mean())
        if change_ratio < self._skip_ratio:
            return FrameCompression("skip", None, change_ratio, 0.0, None, "")
        self._previous = current
        ys, xs = np.nonzero(changed)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pixel_ratio = float((bw * bh) / max(1, width * height))
        mode: CompressionMode = "delta_crop" if pixel_ratio < 0.55 else "keyframe"
        return FrameCompression(mode, frame, change_ratio, pixel_ratio, bbox, encode_jpeg_b64(frame.crop(bbox)))
