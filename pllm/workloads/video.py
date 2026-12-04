"""Video declarations and Fourier encoding used by the feed example.

Features arrive from a producer; the model consumes a local activation state.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, pi

import torch
from torch.nn import functional as F

import pllm

_rfft: Callable[[torch.Tensor], torch.Tensor] = torch.fft.rfft  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

FEATURES = ("qp", "residual_energy", "motion_magnitude", "segmentation")


def injection_shape(inputs: int, outputs: int) -> tuple[int, ...]:
    """Use the model's hidden width for its additive activation field."""
    return (inputs,)


@dataclass(frozen=True)
class VideoWorkload(pllm.Workload):
    """Encode fed feature maps into one local injection on each supplied step."""

    grid_size: int = 8
    layer: int = 0
    gain: float = 0.1

    def __post_init__(self) -> None:
        if self.grid_size < 1 or self.layer < 0 or not isfinite(self.gain) or self.gain <= 0:
            raise ValueError("VideoWorkload needs a positive grid/gain and a nonnegative layer")

    @property
    def features(self) -> pllm.InstanceState:
        """Declare the four read-only feature fields supplied by the producer."""
        return pllm.InstanceState(
            {name: (self.grid_size, self.grid_size) for name in FEATURES},
            dtype=torch.float32,
            init=pllm.Fed("ordered"),
        )

    @property
    def inject(self) -> pllm.InstanceState:
        """Declare the local state written by the encoder and read by the ActivationPatch."""
        return pllm.InstanceState(
            {"delta": pllm.Field(injection_shape)},
        )

    @property
    def activation(self) -> pllm.model.ActivationPatch:
        """Apply the latest published injection to the selected prefill/decode rows."""
        return pllm.model.ActivationPatch(
            "inject",
            (self.layer,),
            first_tokens=1,
            last_tokens=1,
            operator="add",
            decode=True,
            refresh="step",
            on_missing="hold",
        )

    @pllm.write(state="inject", fields=("delta",))
    def encode(
        self,
        qp: torch.Tensor = pllm.parameter("features", "qp"),
        residual: torch.Tensor = pllm.parameter("features", "residual_energy"),
        motion: torch.Tensor = pllm.parameter("features", "motion_magnitude"),
        segmentation: torch.Tensor = pllm.parameter("features", "segmentation"),
        template: torch.Tensor = pllm.parameter("inject", "delta"),
    ) -> tuple[torch.Tensor, ...]:
        """Project block statistics onto a fixed Fourier basis at model hidden width."""
        signal = torch.cat(
            (qp.flatten() / 63, residual.flatten().sqrt(), motion.flatten() / (2**0.5), segmentation.flatten() / 3)
        )
        n = signal.numel()
        # A mirrored 2N-point real FFT and half-sample phase shift compute the type-II DCT in O(N log N)
        # without allocating a dense (hidden, N) cosine matrix.
        spectrum = _rfft(torch.cat((signal, signal.flip(0))))
        phase = torch.arange(n + 1, dtype=signal.dtype, device=signal.device) * (pi / (2 * n))
        coefficients = (spectrum.real * phase.cos() + spectrum.imag * phase.sin()) * 0.5
        # The half-sample cosine changes sign every 2N and under reflection about N.
        k = torch.arange(1, template.numel() + 1, device=signal.device)
        r = k % (2 * n)
        folded = torch.minimum(r, 2 * n - r)
        negative = ((k // (2 * n)) % 2 == 1) ^ (r > n)
        projection = coefficients.index_select(0, folded)
        return (self.gain * torch.tanh(torch.where(negative, -projection, projection) / n**0.5),)


def frame_features(frame: torch.Tensor, previous: torch.Tensor, grid_size: int) -> tuple[torch.Tensor, ...]:
    """Four FP32 block maps from aligned 8x8-pixel grayscale blocks.

    QP proxy: 63 times normalized local contrast. Residual: minimum prediction
    MSE over a one-pixel motion search. Motion: winning displacement in pixels.
    Segments: texture/activity bits (0..3). Center wins motion-search ties.
    """
    shape = (8 * grid_size, 8 * grid_size)
    if (
        grid_size < 1
        or tuple(frame.shape) != shape
        or previous.shape != frame.shape
        or frame.dtype != torch.uint8
        or previous.dtype != frame.dtype
        or frame.device != previous.device
    ):
        raise ValueError("video features require aligned uint8 grayscale frames at the declared block grid")
    current, prior = frame.float() / 255, previous.float() / 255
    blocks = current.unfold(0, 8, 8).unfold(1, 8, 8)
    variance = blocks.var(dim=(-1, -2), correction=0)
    padded = F.pad(prior[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    shifts = ((0, 0), *((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0)))
    errors = torch.stack(
        tuple(
            (blocks - padded[1 + y : 1 + y + shape[0], 1 + x : 1 + x + shape[1]].unfold(0, 8, 8).unfold(1, 8, 8))
            .square()
            .mean(dim=(-1, -2))
            for y, x in shifts
        )
    )
    energy, choice = errors.min(dim=0)
    magnitudes = current.new_tensor(tuple((x * x + y * y) ** 0.5 for y, x in shifts))
    return (
        torch.round(126 * variance.sqrt()).clamp(0, 63),
        energy,
        magnitudes[choice],
        (variance > 0.02).float() + 2 * (energy > 0.01).float(),
    )
