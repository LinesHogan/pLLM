"""CPU frame selection and native-pixel active vision for Open-Skydive."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import torch
from PIL import Image

from pllm.workloads.video import frame_features

Box = tuple[int, int, int, int]  # Half-open, in the source image's pixel coordinates.


def _rgb(frame: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(frame, np.ndarray):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("expected HWC uint8 RGB")
        return Image.fromarray(frame)
    return frame.convert("RGB") if frame.mode != "RGB" else frame


def _clamp(value: int, limit: int) -> int:
    return min(max(value, 0), limit - 1)


@dataclass(frozen=True)
class FrameDelta:
    """Tile-difference summary emitted by TileDiffGate for active-vision routing."""

    changed: bool
    changed_ratio: float
    hot_bbox: Box | None
    force_anchor: bool
    tile_heatmap: np.ndarray

    @property
    def max_residual_energy(self) -> float:
        return float(self.tile_heatmap.max())


class TileDiffGate:
    """Compare consecutive captures, forcing anchors on a context or geometry change."""

    def __init__(self, *, anchor_interval: int = 30, energy_threshold: float = 0.0001, grid_size: int = 8):
        if anchor_interval < 1 or energy_threshold < 0 or grid_size < 1:
            raise ValueError("invalid anchor interval, residual threshold or grid")
        self.anchor_interval = anchor_interval
        self.energy_threshold = energy_threshold
        self.grid_size = grid_size
        self._previous: Image.Image | None = None
        self._cursor: Box | None = None
        self._context = None
        self._since_anchor = 0
        self.motion = np.zeros((grid_size, grid_size), dtype=np.float32)

    def update(
        self,
        frame: Image.Image | np.ndarray,
        *,
        cursor_box: Box | None = None,
        display_rev: int = 0,
        focus: str | None = None,
        dependency: str | None = None,
    ) -> FrameDelta:
        gray = _rgb(frame).convert("L")
        width, height = gray.size
        context = (gray.size, display_rev, focus, dependency)
        force = self._context != context or self._since_anchor + 1 >= self.anchor_interval
        self._since_anchor = 0 if force else self._since_anchor + 1
        self._context = context
        prior = self._previous
        self._previous = gray
        old_cursor, self._cursor = self._cursor, cursor_box
        grid = self.grid_size
        if prior is None or prior.size != gray.size:
            self.motion.fill(0)
            return FrameDelta(True, 1.0, (0, 0, width, height), True, np.ones_like(self.motion))

        # Mask both ends of a cursor move before filtering to avoid edge bleed.
        if cursor_box or old_cursor:
            gray = gray.copy()
            for box in (old_cursor, cursor_box):
                if box:
                    left, top, right, bottom = box
                    clipped = max(0, left), max(0, top), min(width, right), min(height, bottom)
                    if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                        gray.paste(prior.crop(clipped), clipped)

        def downsample(image: Image.Image) -> torch.Tensor:
            return torch.as_tensor(np.array(image.resize((8 * grid, 8 * grid), Image.Resampling.BOX)))

        _, residual, motion, _ = frame_features(downsample(gray), downsample(prior), grid)
        heat = residual.numpy()
        self.motion = motion.numpy()
        active = (heat > self.energy_threshold) | (self.motion > 0)
        rows, cols = np.nonzero(active)
        bbox = None
        if rows.size:
            bbox = (
                int(cols.min()) * width // grid,
                int(rows.min()) * height // grid,
                ceil((int(cols.max()) + 1) * width / grid),
                ceil((int(rows.max()) + 1) * height / grid),
            )
        return FrameDelta(force or bool(rows.size), float(active.mean()), bbox, force, heat)


@dataclass(frozen=True)
class CropTransform:
    """Integer translation between native pixels. Clamp to the visible ROI."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self):
        if min(self.left, self.top) < 0 or min(self.width, self.height) < 1:
            raise ValueError("invalid crop bounds")

    def crop_to_desktop(self, cx: int, cy: int) -> tuple[int, int]:
        return self.left + _clamp(cx, self.width), self.top + _clamp(cy, self.height)

    def desktop_to_crop(self, dx: int, dy: int) -> tuple[int, int]:
        return _clamp(dx - self.left, self.width), _clamp(dy - self.top, self.height)


class ActiveVisionCropper:
    """Estimate one visual token per (possibly partial) patch, and one call per emitted image."""

    def __init__(self, *, max_size: tuple[int, int] = (336, 224), patch_size: int = 28):
        if min(*max_size, patch_size) < 1:
            raise ValueError("invalid crop or patch size")
        self.max_size = max_size
        self.patch_size = patch_size
        self.full_frame_tokens = 0
        self.visual_tokens = 0
        self.frames_seen = 0
        self.encoder_calls = 0

    @property
    def tokens_saved(self) -> int:
        return self.full_frame_tokens - self.visual_tokens

    @property
    def encoder_calls_saved(self) -> int:
        return self.frames_seen - self.encoder_calls

    def _tokens(self, image: Image.Image) -> int:
        return ceil(image.width / self.patch_size) * ceil(image.height / self.patch_size)

    def _record(self, frame: Image.Image, selected: Image.Image | None) -> None:
        self.frames_seen += 1
        self.full_frame_tokens += self._tokens(frame)
        if selected is not None:
            self.encoder_calls += 1
            self.visual_tokens += self._tokens(selected)

    def crop(
        self,
        frame: Image.Image | np.ndarray,
        roi: Box,
        *,
        preview_size: tuple[int, int] | None = None,
    ) -> tuple[Image.Image, CropTransform]:
        """Scale preview edges outward once. Never resample the selected pixels."""
        image = _rgb(frame)
        pw, ph = preview_size or image.size
        x0, y0, x1, y1 = roi
        if min(pw, ph) < 1 or x0 >= x1 or y0 >= y1:
            raise ValueError("expected a nonempty ROI and preview")

        def axis(lo: int, hi: int, extent: int, preview: int, limit: int) -> tuple[int, int]:
            start = _clamp(lo * extent // preview, extent)
            stop = 1 + _clamp((hi * extent - 1) // preview, extent)
            size = min(stop - start, limit)
            origin = (start + stop - size) // 2
            return origin, origin + size

        left, right = axis(x0, x1, image.width, pw, self.max_size[0])
        top, bottom = axis(y0, y1, image.height, ph, self.max_size[1])
        selected = image.crop((left, top, right, bottom))
        self._record(image, selected)
        return selected, CropTransform(left, top, *selected.size)

    def select(
        self, frame: Image.Image | np.ndarray, delta: FrameDelta, *, preview_size: tuple[int, int] | None = None
    ) -> tuple[Image.Image, CropTransform] | None:
        image = _rgb(frame)
        if delta.force_anchor:
            self._record(image, image)
            return image, CropTransform(0, 0, *image.size)
        if delta.changed and delta.hot_bbox:
            return self.crop(image, delta.hot_bbox, preview_size=preview_size)
        self._record(image, None)
        return None


@dataclass(frozen=True)
class Tile:
    header: str
    image: Image.Image
    box: Box


@dataclass(frozen=True)
class EncodedFrame:
    frame_id: int
    anchor_id: int
    full: bool
    tiles: tuple[Tile, ...]
    pixel_ratio: float
    changed_ratio: float


@dataclass(frozen=True)
class _Reference:
    frame_id: int
    image: Image.Image
    display_rev: int
    cursor: Box | None
    age: int


def _components(active: np.ndarray) -> list[Box]:
    cells = {(int(y), int(x)) for y, x in zip(*np.nonzero(active), strict=True)}
    boxes: list[Box] = []
    while cells:
        stack = [cells.pop()]
        top, left = stack[0]
        bottom, right = top, left
        while stack:
            y, x = stack.pop()
            left, top, right, bottom = min(left, x), min(top, y), max(right, x), max(bottom, y)
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in cells:
                    cells.remove(neighbor)
                    stack.append(neighbor)
        boxes.append((left, top, right + 1, bottom + 1))
    return sorted(boxes)


def _merge(boxes: list[Box]) -> list[Box]:
    merged: list[Box] = []
    while boxes:
        x, y, r, b = boxes.pop()
        for other in merged:
            left, top, right, bottom = other
            if x < right and left < r and y < bottom and top < b:
                merged.remove(other)
                boxes.append((min(x, left), min(y, top), max(r, right), max(b, bottom)))
                break
        else:
            merged.append((x, y, r, b))
    return sorted(merged)


class DeltaVisionEncoder:
    """Only confirm delivered media. Canceled and superseded captures have no effect."""

    def __init__(
        self,
        *,
        patch_align: int = 28,
        grid_size: int = 8,
        anchor_interval: int = 30,
        anchor_ratio_threshold: float = 0.45,
        energy_threshold: float = 0.0001,
    ):
        if (
            min(patch_align, grid_size, anchor_interval) < 1
            or not 0 <= anchor_ratio_threshold <= 1
            or energy_threshold < 0
        ):
            raise ValueError("invalid delta vision geometry or threshold")
        self.patch = patch_align
        self.grid = grid_size
        self.interval = anchor_interval
        self.threshold = anchor_ratio_threshold
        self.energy = energy_threshold
        self._confirmed: _Reference | None = None
        self._pending: dict[int, _Reference] = {}

    def confirm(self, frame_id: int) -> None:
        ref = self._pending.pop(frame_id)
        if self._confirmed and frame_id <= self._confirmed.frame_id:
            raise ValueError("out-of-order visual confirmation")
        self._confirmed = ref
        self._pending.clear()

    def drop(self, frame_id: int) -> None:
        self._pending.pop(frame_id, None)

    def _diff(self, prior: _Reference, image: Image.Image, cursor: Box | None) -> np.ndarray:
        # Evaluate RGB residuals before any resize, including isoluminant changes.
        delta = np.abs(np.asarray(image, dtype=np.int16) - np.asarray(prior.image))
        for box in (prior.cursor, cursor):
            if box:
                x, y, r, b = box
                delta[max(y, 0) : max(b, 0), max(x, 0) : max(r, 0)] = 0
        g = min(self.grid, *image.size)
        rows = np.arange(g + 1) * image.height // g
        cols = np.arange(g + 1) * image.width // g
        totals = np.add.reduceat(np.add.reduceat(delta.sum(axis=2), rows[:-1]), cols[:-1], axis=1)
        return totals > np.outer(np.diff(rows), np.diff(cols)) * 765 * self.energy

    def _boxes(self, active: np.ndarray, image: Image.Image) -> list[Box]:
        g = len(active)
        p = self.patch
        w, h = image.size

        def align(box: Box) -> Box:
            x, y, r, b = box
            return (
                x * w // g // p * p,
                y * h // g // p * p,
                min(w, ceil((r * w // g) / p) * p),
                min(h, ceil((b * h // g) / p) * p),
            )

        return _merge([align(box) for box in _components(active)])

    def encode(
        self,
        frame: Image.Image | np.ndarray,
        frame_id: int,
        *,
        display_rev: int = 0,
        cursor_box: Box | None = None,
        force_anchor: bool = False,
    ) -> EncodedFrame:
        image = _rgb(frame)
        w, h = image.size
        ref = self._confirmed
        if ref and frame_id <= ref.frame_id:
            raise ValueError("expected a newer capture")
        full = True
        ratio = 1.0
        boxes: list[Box] = []
        if ref and ref.image.size == image.size and ref.display_rev == display_rev:
            active = self._diff(ref, image, cursor_box)
            ratio = float(active.mean())
            boxes = self._boxes(active, image)
            area = sum((r - x) * (b - y) for x, y, r, b in boxes)
            full = (
                force_anchor
                or ref.age + 1 >= self.interval
                or ratio > self.threshold
                or len(boxes) > 8
                or area >= w * h
            )
        anchor = frame_id if full or ref is None else ref.frame_id
        header = f"[screen={w}x{h} rev={display_rev} anchor={anchor}]"
        if full or ref is None:
            tiles = (Tile(header, image.copy(), (0, 0, w, h)),)
            reference = image.copy()
            age = 0
        else:
            tiles = tuple(
                Tile(f"{header} [replace x={x} y={y} w={r - x} h={b - y}]", image.crop((x, y, r, b)), (x, y, r, b))
                for x, y, r, b in boxes
            )
            reference = ref.image.copy()
            for tile in tiles:
                reference.paste(tile.image, tile.box)
            # A masked pixel must not reappear as a residual two cursor moves later.
            for box in (ref.cursor, cursor_box):
                if box:
                    left, top, right, bottom = box
                    clipped = max(0, left), max(0, top), min(w, right), min(h, bottom)
                    if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                        reference.paste(image.crop(clipped), clipped)
            age = ref.age + 1
        self._pending[frame_id] = _Reference(frame_id, reference, display_rev, cursor_box, age)
        pixels = sum(t.image.width * t.image.height for t in tiles)
        return EncodedFrame(frame_id, anchor, full, tiles, pixels / (w * h), ratio)
