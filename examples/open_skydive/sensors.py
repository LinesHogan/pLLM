"""Public sensory inputs only. The sandbox's synthesized vowels encode two distinct formants."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from .sandbox import SAMPLE_RATE
from .vision import Box, EncodedFrame

Color = Literal["BLUE", "GREEN"]
Point = tuple[int, int]
Audio = npt.NDArray[np.float32]
WIDTH = 8


def voice_cue(samples: Audio) -> Color | None:
    """Separate the 1.15 and 1.98 kHz resonances, independently of speaker pitch."""
    if samples.size < 160 or np.abs(samples).max() < 0.01:
        return None
    power = abs(np.fft.rfft(samples)) ** 2
    hz = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)
    low = power[(hz > 1000) & (hz < 1300)].sum()
    high = power[(hz > 1830) & (hz < 2130)].sum()
    return "GREEN" if high > low else "BLUE"


def _locate(frame: Image.Image, color: Color) -> tuple[Point | None, int]:
    """Locate the large solid fill, rejecting small legend dots and obscured buttons."""
    rgb = (25, 91, 213) if color == "BLUE" else (4, 121, 84)
    y, x = np.nonzero((np.asarray(frame) == rgb).all(axis=2))
    if len(x) < 150:
        return None, len(x)
    return (int(np.median(x)), int(np.median(y))), len(x)


def button(frame: Image.Image, color: Color) -> Point | None:
    return _locate(frame, color)[0]


@dataclass(frozen=True)
class Observation:
    frame: Image.Image
    audio: Audio
    frame_id: int = 0
    display_rev: int = 0
    video: npt.NDArray[np.uint8] | None = None
    cursor_box: Box | None = None
    instruction: str = "Identify the active region. Reply with its number."
    view: EncodedFrame | None = None
    start_ms: int = 0
    speaking: bool = False

    def features(self) -> torch.Tensor:
        """One simulated hidden row from measurable audio, geometry and pixel statistics."""
        cue = voice_cue(self.audio)
        _, pixels = _locate(self.frame, cue) if cue else (None, 0)
        # Downsampling preserves hue but removes most solid pixels around the lettering.
        volume = min(1.0, 7 * float(np.sqrt(np.mean(self.audio**2)))) if self.audio.size else 0.0
        coverage = min(1.0, pixels / 200)
        detail = min(1.0, pixels / 3000)
        return torch.tensor(
            [
                [
                    32 * (1 - volume) * (not self.speaking),
                    32 * (1 - volume) * self.speaking,
                    32 * detail * (not self.speaking),
                    32 * volume * self.speaking,
                    32 * (coverage - detail),
                    32 * volume * (1 - coverage),
                    float(cue == "GREEN"),
                    float(np.asarray(self.frame).mean()) / 255,
                ]
            ]
        )


def window(seed: int, index: int, *, video: bool = False) -> Observation:
    """Synchronized, non-overlapping half-second 16 kHz windows and a moving marker."""
    from PIL import ImageDraw

    def frame(tick: int) -> Image.Image:
        image = Image.new("RGB", (448, 280), (30, 35, 46))
        x = 28 + ((seed + tick // 2) % 4) * 112 + 6 * (tick % 2)
        y = 32 + ((seed + tick // 8) % 3) * 84
        draw = ImageDraw.Draw(image)
        draw.rectangle((x, y, x + 33, y + 33), fill=(25, 91, 213) if tick % 4 < 2 else (4, 121, 84))
        draw.text((x + 9, y + 9), str(1 + tick // 2 % 4))
        return image

    start = index * 8000
    t = np.arange(start, start + 8000) / SAMPLE_RATE
    waveform = (0.2 * np.sin(2 * np.pi * (440 + seed % 50 + index % 3 * 100) * t)).astype(np.float32)
    first = frame(2 * index)
    clip = np.stack([np.asarray(first), np.asarray(frame(2 * index + 1))]) if video else None
    return Observation(first, waveform, index, video=clip, start_ms=index * 500)
