"""Own tagged equivalence results and numerical mismatch diagnostics.
Read _equivalence.py next for projection-based gradient comparisons.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class EquivalencePass:
    checks: tuple[str, ...]


@dataclass(frozen=True)
class EquivalenceFailure:
    diagnostics: tuple[str, ...]


@dataclass(frozen=True)
class Tolerance:
    rtol: float
    atol: float
    bf16_cosine: float | None
    bf16_relative_l2: float | None

    def compare(self, label: str, expected: Tensor, actual: Tensor) -> list[str]:
        if expected.shape != actual.shape:
            return [f"{label}: shape mismatch {tuple(expected.shape)} != {tuple(actual.shape)}"]
        if expected.dtype != actual.dtype:
            return [f"{label}: dtype mismatch {expected.dtype} != {actual.dtype}"]
        if expected.device != actual.device:
            return [f"{label}: device mismatch {expected.device} != {actual.device}"]
        if not (expected.is_floating_point() or expected.is_complex()):
            return [] if torch.equal(expected, actual) else [f"{label}: discrete values differ"]
        if not bool(torch.isfinite(expected).all() & torch.isfinite(actual).all()):
            return [f"{label}: nonfinite values"]
        if torch.allclose(expected, actual, rtol=self.rtol, atol=self.atol):
            return []
        if expected.is_complex():
            return [f"{label}: max_abs={float((expected - actual).abs().max()):.6g}"]
        a, b = expected.detach().double().flatten(), actual.detach().double().flatten()
        difference = float((a - b).square().sum().sqrt())
        norm_a, norm_b = float(a.square().sum().sqrt()), float(b.square().sum().sqrt())
        relative = difference / max(norm_a, norm_b, 1e-30)
        cosine = float(torch.dot(a, b)) / max(norm_a * norm_b, 1e-30)
        relaxed: list[bool] = []
        if expected.dtype == torch.bfloat16:
            if self.bf16_cosine is not None:
                relaxed.append(cosine >= self.bf16_cosine)
            if self.bf16_relative_l2 is not None:
                relaxed.append(relative <= self.bf16_relative_l2)
        if relaxed and all(relaxed):
            return []
        maximum = float((a - b).abs().max())
        return [f"{label}: max_abs={maximum:.6g}, relative_l2={relative:.6g}, cosine={cosine:.6g}"]
