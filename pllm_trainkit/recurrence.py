"""Run checkpointed chunk rules and verify them against sequential steps."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import Tensor
from torch.utils import checkpoint as checkpoint_utils

from pllm_trainkit._gradients import projected_gradients

__all__ = ["EquivalenceFailure", "EquivalencePass", "Rule", "run_chunked", "sequential", "verify_chunk_equivalence"]


class Rule(Protocol):
    def __call__(self, x: Tensor, state: Mapping[str, Tensor], /) -> tuple[Tensor, Mapping[str, Tensor]]: ...


def sequential(step: Rule, x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
    current = dict(state)
    outputs: list[Tensor] = []
    for token in x.unbind(1):
        y, update = step(token, current)
        outputs.append(y)
        current = {**current, **update}
    return torch.stack(outputs, dim=1), current


def _checkpoint_rule(rule: Rule, x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
    keys = tuple(state)

    def call(value: Tensor, *values: Tensor) -> tuple[Tensor, Mapping[str, Tensor]]:
        return rule(value, dict(zip(keys, values, strict=True)))

    checkpoint_call = cast(Callable[..., tuple[Tensor, Mapping[str, Tensor]]], getattr(checkpoint_utils, "checkpoint"))
    return checkpoint_call(call, x, *state.values(), use_reentrant=False)


def run_chunked(
    step: Rule,
    chunk_rule: Rule,
    x: Tensor,
    state: Mapping[str, Tensor],
    *,
    chunk: int,
    checkpoint: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Run (batch, time, ...) input; step consumes (batch, ...) and emits likewise.

    chunk_rule consumes/emits (batch, chunk, ...). Returned state entries replace
    existing keys, while omitted entries persist. Callbacks must not mutate state.
    Empty sequences are rejected because output feature shape cannot be inferred.
    """
    if chunk < 1:
        raise ValueError("chunk must be positive")
    if x.ndim < 2 or x.shape[1] == 0:
        raise ValueError("x must have batch and nonempty time dimensions")
    current = dict(state)
    outputs: list[Tensor] = []
    boundary = x.shape[1] // chunk * chunk if x.shape[1] > 1 else 0
    for start in range(0, boundary, chunk):
        value = x[:, start : start + chunk]
        y, update = _checkpoint_rule(chunk_rule, value, current) if checkpoint else chunk_rule(value, current)
        if y.ndim < 2 or y.shape[:2] != value.shape[:2]:
            raise ValueError("chunk_rule output must preserve batch and time dimensions")
        outputs.append(y)
        current = {**current, **update}
    for index in range(boundary, x.shape[1]):
        y, update = step(x[:, index], current)
        outputs.append(y.unsqueeze(1))
        current = {**current, **update}
    return torch.cat(outputs, dim=1), current


@dataclass(frozen=True)
class EquivalencePass:
    checks: tuple[str, ...]


@dataclass(frozen=True)
class EquivalenceFailure:
    diagnostics: tuple[str, ...]


@dataclass(frozen=True)
class _Tolerance:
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


def _leaf(value: Tensor) -> Tensor:
    result = value.detach().clone()
    return result.requires_grad_(value.is_floating_point() or value.is_complex())


def _weights(value: Tensor, generator: torch.Generator) -> Tensor:
    dtype = torch.complex128 if value.is_complex() else torch.float64
    return torch.randn(value.shape, generator=generator, device=generator.device, dtype=dtype).to(value)


def verify_chunk_equivalence(
    step: Rule,
    chunk_rule: Rule,
    x: Tensor,
    state: Mapping[str, Tensor],
    *,
    params: Sequence[Tensor] = (),
    rtol: float = 1e-5,
    atol: float = 1e-6,
    check_grads: bool = True,
    seed: int = 0,
    bf16_cosine: float | None = None,
    bf16_relative_l2: float | None = None,
) -> EquivalencePass | EquivalenceFailure:
    """Compare one whole chunk against repeated steps, including terminal state.

    Rules must be pure and deterministic. Pass captured trainable tensors in params;
    their .grad fields are untouched. BF16 metrics optionally relax elementwise
    comparison; all supplied metrics must pass. Seeds affect projections only.
    """
    if x.ndim < 2 or x.shape[1] == 0:
        raise ValueError("Verification requires a nonempty (batch, time, ...) input")
    if rtol < 0 or atol < 0:
        raise ValueError("Tolerances must be nonnegative")
    if bf16_cosine is not None and not -1 <= bf16_cosine <= 1:
        raise ValueError("bf16_cosine must lie in [-1, 1]")
    if bf16_relative_l2 is not None and bf16_relative_l2 < 0:
        raise ValueError("bf16_relative_l2 must be nonnegative")
    if check_grads and any(param.is_inference() for param in params):
        raise ValueError("Exit torch.inference_mode() before verifying gradients with trainable params")
    tolerance = _Tolerance(rtol, atol, bf16_cosine, bf16_relative_l2)
    grad_scope: AbstractContextManager[object] = torch.enable_grad() if check_grads else nullcontext()
    inference_scope: AbstractContextManager[object] = torch.inference_mode(False) if check_grads else nullcontext()
    with inference_scope, grad_scope:
        x_ref, x_test = _leaf(x), _leaf(x)
        s_ref = {key: _leaf(value) for key, value in state.items()}
        s_test = {key: _leaf(value) for key, value in state.items()}
        y_ref, end_ref = sequential(step, x_ref, s_ref)
        y_test, update = chunk_rule(x_test, s_test)
        end_test = {**s_test, **update}
        if end_ref.keys() != end_test.keys():
            return EquivalenceFailure((f"state keys differ: {sorted(end_ref)} != {sorted(end_test)}",))
        keys = sorted(end_ref)
        labels = ["output", *(f"state[{key}]" for key in keys)]
        expected = [y_ref, *(end_ref[key] for key in keys)]
        actual = [y_test, *(end_test[key] for key in keys)]
        failures: list[str] = []
        checks: list[str] = []
        for label, a, b in zip(labels, expected, actual, strict=True):
            failures.extend(tolerance.compare(label, a, b))
            checks.append(label)
        if failures:
            return EquivalenceFailure(tuple(failures))
        if not check_grads:
            return EquivalencePass(tuple(checks))
        generator = torch.Generator().manual_seed(seed)
        projections = [_weights(value, generator) for value in expected]
        input_labels = [
            "grad_x",
            *(f"grad_state[{key}]" for key in state),
            *(f"grad_params[{i}]" for i in range(len(params))),
        ]
        ref_inputs = [x_ref, *s_ref.values(), *params]
        test_inputs = [x_test, *s_test.values(), *params]
        for mode, selected in (("joint", slice(None)), ("output_only", slice(1)), ("state_only", slice(1, None))):
            weights = projections[selected]
            try:
                grad_ref = projected_gradients(expected[selected], ref_inputs, weights, retain_graph=True)
                grad_test = projected_gradients(actual[selected], test_inputs, weights, retain_graph=True)
            except RuntimeError as error:
                return EquivalenceFailure((f"{mode}/backward failed: {error}",))
            for label, a, b in zip(input_labels, grad_ref, grad_test, strict=True):
                name = f"{mode}/{label}"
                if a is None or b is None:
                    if a is not b:
                        failures.append(f"{name}: gradient connected in only one rule")
                else:
                    failures.extend(tolerance.compare(name, a, b))
                checks.append(name)
    return EquivalenceFailure(tuple(failures)) if failures else EquivalencePass(tuple(checks))
