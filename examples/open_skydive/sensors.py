"""Public sensory inputs only. The sandbox's synthesized vowels encode two distinct formants."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from .sandbox import SAMPLE_RATE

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
    send_image: bool = True

    def features(self) -> torch.Tensor:
        """One simulated hidden row from measurable audio, geometry and pixel statistics."""
        cue = voice_cue(self.audio)
        point, pixels = _locate(self.frame, cue) if cue else (None, 0)
        x, y = point or (0, 0)
        # Downsampling preserves hue but removes most solid pixels around the lettering.
        volume = min(1.0, 7 * float(np.sqrt(np.mean(self.audio**2)))) if self.audio.size else 0.0
        coverage = min(1.0, pixels / 200)
        detail = min(1.0, pixels / 3000)
        return torch.tensor(
            [
                [
                    32 * (1 - volume),
                    32 * detail,
                    32 * (coverage - detail),
                    32 * volume * (1 - coverage),
                    x / self.frame.width,
                    y / self.frame.height,
                    float(cue == "GREEN"),
                    float(np.asarray(self.frame).mean()) / 255,
                ]
            ]
        )
