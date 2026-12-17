"""Fit the frozen multiclass head offline, with a separate split for temperature scaling."""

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
    false_act_rate: float
    false_interrupt_rate: float

    def evaluate(self, test: "ProbeSplit") -> "ProbeCalibrationResult":
        test.validate(self.weight.size(1), self.weight.size(0))
        scores = linear(test.features.detach().cpu().float(), self.weight, self.bias)
        return ProbeCalibrationResult(
            self.weight, self.bias, self.temperature, *_metrics(scores, test.labels.cpu().long())
        )

    def save_probe_weights(self, path: Path) -> None:
        path.write_bytes(save({"weight": self.weight, "bias": self.bias}))


def _fit(x: torch.Tensor, y: torch.Tensor, l2: float, classes: int) -> torch.Tensor:
    """Accelerated gradient descent with the softmax Hessian bound, leaving the intercept unpenalized."""
    design = torch.cat((x, x.new_ones(len(x), 1)), dim=1)
    target = torch.eye(classes, dtype=x.dtype)[y]
    step = 1 / (0.5 * float(design.square().sum()) / len(x) + l2)
    params = current = x.new_zeros(classes, design.size(1))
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


def _metrics(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, float, float, float]:
    classes = logits.size(1)
    predictions = logits.argmax(1)
    correct = (predictions == labels).float()
    confidence = (logits.amax(1) - logits.logsumexp(1)).exp()
    bins = (confidence * 10).long().clamp_max(9)
    errors = torch.zeros(10).scatter_add_(0, bins, correct - confidence)
    confusion = torch.bincount(labels * classes + predictions, minlength=classes**2).view(classes, classes)
    f1 = 2 * confusion.diag() / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)

    def false_positive(index: int) -> float:
        negatives = labels != index
        return float(((predictions == index) & negatives).sum() / negatives.sum().clamp_min(1))

    return (
        float(correct.mean()),
        float(f1.mean()),
        float(errors.abs().sum() / len(labels)),
        false_positive(2),
        false_positive(3),
    )


@dataclass(frozen=True)
class ProbeSplit:
    features: torch.Tensor
    labels: torch.Tensor
    trajectories: tuple[str, ...]

    def validate(self, width: int, classes: int) -> None:
        x, y = self.features, self.labels
        if x.ndim != 2 or x.size(1) != width or not len(x) or y.shape != (len(x),) or len(self.trajectories) != len(x):
            raise ValueError("expected nonempty aligned splits of the same width")
        if not x.isfinite().all() or y.dtype not in (torch.int32, torch.int64) or y.min() < 0 or y.max() >= classes:
            raise ValueError("expected finite features and integer labels in class range")


def fit_and_evaluate_probe(
    train: ProbeSplit, calibration: ProbeSplit, test: ProbeSplit, *, num_classes: int = 6, l2: float = 1e-2
) -> ProbeCalibrationResult:
    """Split by whole trajectory. Neither fitting step accesses the held-out test features."""
    if train.features.ndim != 2 or not train.features.size(1) or not 0 <= l2 < float("inf") or num_classes < 2:
        raise ValueError("invalid feature matrix, class count or penalty")
    seen: set[str] = set()
    for split in (train, calibration, test):
        if seen.intersection(split.trajectories):
            raise ValueError("trajectories must be disjoint across splits")
        seen.update(split.trajectories)
        split.validate(train.features.size(1), num_classes)
    params = _fit(train.features.detach().cpu().double(), train.labels.cpu().long(), l2, num_classes)
    logits = linear(calibration.features.detach().cpu().double(), params[:, :-1], params[:, -1])
    temperature = _temperature(logits, calibration.labels.cpu().long())
    scaled = (params / temperature).float()
    w, b = scaled[:, :-1].contiguous(), scaled[:, -1].contiguous()
    scores = linear(test.features.detach().cpu().float(), w, b)
    return ProbeCalibrationResult(w, b, temperature, *_metrics(scores, test.labels.cpu().long()))
