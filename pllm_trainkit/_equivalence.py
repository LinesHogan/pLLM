"""Own seeded forward/backward equivalence verification with loss ablations.
Read _comparison.py next for tagged results and optional BF16 tolerance metrics.
"""

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext

import torch
from torch import Tensor

from pllm_trainkit._comparison import EquivalenceFailure, EquivalencePass, Tolerance
from pllm_trainkit._rules import Rule, sequential


def _leaf(value: Tensor) -> Tensor:
    result = value.detach().clone()
    return result.requires_grad_(value.is_floating_point())


def _weights(value: Tensor, generator: torch.Generator) -> Tensor:
    return torch.randn(value.shape, generator=generator, dtype=torch.float64).to(value)


def _gradients(outputs: list[Tensor], weights: list[Tensor], inputs: list[Tensor]) -> list[Tensor]:
    active = [(value, weight) for value, weight in zip(outputs, weights, strict=True) if value.requires_grad]
    targets = [value for value in inputs if value.requires_grad]
    if not active or not targets:
        return [torch.zeros_like(value) for value in inputs]
    values, projections = zip(*active, strict=True)
    gradients = iter(
        torch.autograd.grad(values, targets, grad_outputs=projections, allow_unused=True, retain_graph=True)
    )
    result: list[Tensor] = []
    for value in inputs:
        gradient = next(gradients) if value.requires_grad else None
        result.append(torch.zeros_like(value) if gradient is None else gradient)
    return result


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
    tolerance = Tolerance(rtol, atol, bf16_cosine, bf16_relative_l2)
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
        for mode in ("joint", "output_only", "state_only"):
            weights = [
                torch.zeros_like(weight)
                if (mode == "output_only" and i > 0) or (mode == "state_only" and i == 0)
                else weight
                for i, weight in enumerate(projections)
            ]
            try:
                grad_ref = _gradients(expected, weights, ref_inputs)
                grad_test = _gradients(actual, weights, test_inputs)
            except RuntimeError as error:
                return EquivalenceFailure((f"{mode}/backward failed: {error}",))
            for label, a, b in zip(input_labels, grad_ref, grad_test, strict=True):
                name = f"{mode}/{label}"
                failures.extend(tolerance.compare(name, a, b))
                checks.append(name)
    return EquivalenceFailure(tuple(failures)) if failures else EquivalencePass(tuple(checks))
