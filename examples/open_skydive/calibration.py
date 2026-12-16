"""Fit the frozen four-class head offline, with a separate split for temperature scaling."""

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import torch
from safetensors.torch import save
from torch.nn.functional import linear


@dataclass(frozen=True)
class ProbeCalibrationResult:
    """Temperature is already folded into both tensors for single-operation inference."""

    weight: torch.Tensor
    bias: torch.Tensor
    temperature: float
    accuracy: float
    macro_f1: float
    ece: float
    false_pass_rate: float

    def save_probe_weights(self, path: Path) -> None:
        path.write_bytes(save({"weight": self.weight, "bias": self.bias}))


def _fit(x: torch.Tensor, y: torch.Tensor, l2: float) -> torch.Tensor:
    """Accelerated gradient descent with the softmax Hessian bound, leaving the intercept unpenalized."""
    design = torch.cat((x, x.new_ones(len(x), 1)), dim=1)
    target = torch.eye(4, dtype=x.dtype)[y]
    step = 1 / (0.5 * float(design.square().sum()) / len(x) + l2)
    params = current = x.new_zeros(4, design.size(1))
    momentum = 1.0
    for _ in range(400):
        logits = linear(design, current)
        error = (logits - logits.logsumexp(1, keepdim=True)).exp() - target
        gradient = error.T @ design / len(x)
        gradient[:, :-1] += l2 * current[:, :-1]
        updated = current - step * gradient
        next_momentum = (1 + sqrt(1 + 4 * momentum**2)) / 2
        current = updated + (momentum - 1) / next_momentum * (updated - params)
        params, momentum = updated, next_momentum
    return params


def _temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """NLL is convex in inverse temperature. Bracket its derivative even on separable data."""
    low, high = 0.01, 100.0
    observed = logits.gather(1, labels[:, None]).sum()
    for _ in range(48):
        beta = (low + high) / 2
        scaled = beta * logits
        probabilities = (scaled - scaled.logsumexp(1, keepdim=True)).exp()
        if (probabilities * logits).sum() < observed:
            low = beta
        else:
            high = beta
    return 2 / (low + high)


def _metrics(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, float, float]:
    predictions = logits.argmax(1)
    correct = (predictions == labels).float()
    confidence = (logits.amax(1) - logits.logsumexp(1)).exp()
    errors = correct - confidence
    bins = (confidence * 10).long().clamp_max(9)
    ece = torch.zeros(10).scatter_add_(0, bins, errors).abs().sum() / len(labels)
    confusion = torch.bincount(labels * 4 + predictions, minlength=16).view(4, 4)
    f1 = 2 * confusion.diag() / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    # A false pass lets a non-ACT example through the dispatch boundary.
    negative = labels != 1
    false_pass = ((predictions == 1) & negative).sum() / negative.sum().clamp_min(1)
    return float(correct.mean()), float(f1.mean()), float(ece), float(false_pass)


def fit_calibrated_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    l2: float = 1e-2,
) -> ProbeCalibrationResult:
    """Minimize regularized multinomial NLL, then fit one positive temperature on held-out rows."""
    if features.ndim != 2 or not features.size(1) or not 0 <= l2 < float("inf"):
        raise ValueError("expected a feature matrix and finite nonnegative penalty")
    width = features.size(1)
    for x, y in ((features, labels), (val_features, val_labels)):
        if x.ndim != 2 or x.size(1) != width or not len(x) or y.shape != (len(x),):
            raise ValueError("expected nonempty aligned splits of the same width")
        if not x.isfinite().all() or y.is_floating_point() or y.min() < 0 or y.max() >= 4:
            raise ValueError("expected finite features and integer labels in 0..3")
    train, valid = (data.detach().cpu().double() for data in (features, val_features))
    y_train, y_val = labels.cpu().long(), val_labels.cpu().long()
    params = _fit(train, y_train, l2)
    temperature = _temperature(linear(valid, params[:, :-1], params[:, -1]), y_val)
    scaled = (params / temperature).float()
    w, b = scaled[:, :-1].contiguous(), scaled[:, -1].contiguous()
    return ProbeCalibrationResult(w, b, temperature, *_metrics(linear(valid.float(), w, b), y_val))
