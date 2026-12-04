"""Chunk routing, coupled recurrences and derivative equivalence."""

from collections.abc import Mapping
from typing import cast

import pytest
import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx

from pllm_trainkit import EquivalenceFailure, EquivalencePass, associative_scan, run_chunked, verify_chunk_equivalence
from pllm_trainkit.recurrence import Rule, sequential
from test.trainkit.helpers import addition


@pytest.mark.parametrize(
    "length,chunk,checkpoint", [(6, 3, False), (7, 3, True), (2, 4, True), (1, 1, False), (5, 1, True)]
)
def test_run_routing_and_sparse_state(length: int, chunk: int, checkpoint: bool) -> None:
    calls: list[int] = []

    def step(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        h = addition(x, state["h"])
        return h.sin(), {"h": h}

    def chunk_rule(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        calls.append(x.shape[1])
        h = associative_scan(addition, x) + state["h"].unsqueeze(1)
        return h.sin(), {"h": h[:, -1]}

    x = torch.randn(2, length, 3, dtype=torch.float64, requires_grad=True)
    state = {"h": torch.randn(2, 3, dtype=torch.float64, requires_grad=True), "fixed": torch.ones(1)}
    y, end = run_chunked(step, chunk_rule, x, state, chunk=chunk, checkpoint=checkpoint)
    expected, reference = sequential(step, x, state)
    assert calls == [chunk] * (length // chunk if length > 1 else 0)
    assert end["fixed"] is state["fixed"]
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(end["h"], reference["h"])
    weight = torch.randn_like(y)
    grads = torch.autograd.grad((y * weight).sum() + end["h"].square().sum(), (x, state["h"]))
    ref_grads = torch.autograd.grad((expected * weight).sum() + reference["h"].square().sum(), (x, state["h"]))
    torch.testing.assert_close(grads, ref_grads)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_nonlinear_coupled_parity(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(17)
    parameter = (torch.randn(3, 3, generator=generator, dtype=dtype) * 0.1).requires_grad_()
    x = torch.randn(2, 5, 3, generator=generator, dtype=dtype)
    state = {
        "h": torch.randn(2, 3, generator=generator, dtype=dtype) * 0.1,
        "s": torch.randn(2, 3, 3, generator=generator, dtype=dtype) * 0.1,
        "fixed": torch.ones(1, dtype=dtype),
    }
    step, chunk = coupled(parameter)
    rng = torch.random.get_rng_state().clone()
    result = verify_chunk_equivalence(
        step, chunk, x, state, params=(parameter,), bf16_cosine=0.99, bf16_relative_l2=0.05
    )
    assert isinstance(result, EquivalencePass), result
    assert "state_only/grad_params[0]" in result.checks
    assert "output_only/grad_state[h]" in result.checks
    assert parameter.grad is None
    assert torch.equal(rng, torch.random.get_rng_state())


class WrongGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, value: Tensor) -> Tensor:
        return value.clone()

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> Tensor:
        return grad_outputs[0].flip(-1)


@pytest.mark.parametrize("bug", ["forward", "transpose", "output_grad", "state_grad", "param_grad", "invalid_backward"])
def test_verifier_catches_bugs(bug: str) -> None:
    parameter = torch.tensor([[0.2, 0.3], [-0.1, 0.4]], dtype=torch.float64, requires_grad=True)
    step, chunk = coupled(parameter)
    x = torch.randn(2, 4, 2, dtype=torch.float64)
    state = {"h": torch.zeros(2, 2, dtype=torch.float64), "s": torch.eye(2, dtype=torch.float64).repeat(2, 1, 1)}

    def broken(value: Tensor, carry: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        if bug == "transpose":
            _, transposed = coupled(parameter.T)
            return transposed(value, carry)
        if bug == "param_grad":
            _, detached = coupled(parameter.detach())
            return detached(value, carry)
        y, updates = chunk(value, carry)
        match bug:
            case "forward":
                return y + 0.1, updates
            case "invalid_backward":
                return cast(Tensor, InvalidBackward.apply(y)), updates
            case "output_grad":
                return cast(Tensor, WrongGradient.apply(y)), updates
            case "state_grad":
                return y, {key: tensor.detach() for key, tensor in updates.items()}
            case _:
                raise AssertionError(bug)

    result = verify_chunk_equivalence(step, broken, x, state, params=(parameter,))
    assert isinstance(result, EquivalenceFailure)
    assert result.diagnostics
    if bug == "invalid_backward":
        assert "backward failed" in result.diagnostics[0]
    if bug.endswith("grad"):
        assert all("grad_" in message for message in result.diagnostics)
    if bug == "output_grad":
        assert any("output_only/" in message for message in result.diagnostics)
    if bug == "state_grad":
        assert any("state_only/" in message for message in result.diagnostics)
    if bug == "param_grad":
        assert any("grad_params[0]" in message for message in result.diagnostics)


def test_invalid_inputs_forward_only_and_state_keys() -> None:
    step, chunk = coupled(torch.eye(2))
    state = {"h": torch.zeros(1, 2), "s": torch.eye(2).unsqueeze(0)}
    x = torch.ones(1, 3, 2)
    for length, size in [(0, 2), (3, 0), (3, -1)]:
        with pytest.raises(ValueError):
            run_chunked(step, chunk, x[:, :length], state, chunk=size)
    assert isinstance(verify_chunk_equivalence(step, chunk, x, state, check_grads=False), EquivalencePass)

    def extra(value: Tensor, carry: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        y, update = chunk(value, carry)
        return y, {**update, "extra": value[:, -1]}

    result = verify_chunk_equivalence(step, extra, x, state)
    assert isinstance(result, EquivalenceFailure) and "state keys" in result.diagnostics[0]
    x.requires_grad_()
    y, _ = run_chunked(step, chunk, x, state, chunk=2, checkpoint=True)
    torch.autograd.backward(y.square().sum())
    assert x.grad is not None


class InvalidBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, value: Tensor) -> Tensor:
        return value.clone()

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> Tensor:
        return grad_outputs[0][..., :1]


def test_equivalence_catches_detached_gradients_inside_no_grad() -> None:
    def step(value: Tensor, carry: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        return 2.0 * value, {}

    def detached_chunk(value: Tensor, carry: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        return (2.0 * value).detach(), {}

    x = torch.ones(1, 3, 2)
    with torch.no_grad():
        result = verify_chunk_equivalence(step, detached_chunk, x, {}, check_grads=True)
    assert isinstance(result, EquivalenceFailure)
    assert any("grad_x" in line for line in result.diagnostics)


@pytest.mark.parametrize("lost", ["output_only", "state_only"])
def test_equivalence_detects_disconnected_zero_in_one_loss(lost: str) -> None:
    p = torch.tensor(2.0, requires_grad=True)
    x = torch.ones(1, 3)
    shared = torch.ones(1)

    def step(value: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        return value + 0 * p, {"a": state["b"] + 0 * p}

    def chunk(value: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        if lost == "output_only":
            return value, {"a": state["b"] + 0 * p}
        return value + 0 * p, {"a": state["b"]}

    result = verify_chunk_equivalence(step, chunk, x, {"a": shared, "b": shared}, params=(p,))
    assert isinstance(result, EquivalenceFailure)
    assert len(result.diagnostics) == 1
    assert f"{lost}/grad_params[0]" in result.diagnostics[0]


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
def test_discrete_outputs_require_exact_equality(dtype: torch.dtype) -> None:
    x = torch.full((1, 3), 1_000_000, dtype=dtype)

    def changed(value: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        return (value.logical_not() if dtype == torch.bool else value + 1), {}

    result = verify_chunk_equivalence(lambda value, state: (value, {}), changed, x, {}, atol=2)
    assert isinstance(result, EquivalenceFailure)


def test_complex_gradients_with_meta_default_device() -> None:
    x = torch.randn(2, 3, dtype=torch.complex128)

    def rule(value: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        return value.conj() * (1 + 2j), {}

    def detached(value: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        y, _ = rule(value, state)
        return y.detach(), {}

    with torch.device("meta"):
        assert isinstance(verify_chunk_equivalence(rule, rule, x, {}), EquivalencePass)
        result = verify_chunk_equivalence(rule, detached, x, {})
    assert isinstance(result, EquivalenceFailure)
    assert any("grad_x" in message for message in result.diagnostics)


def test_aliased_state_keys_have_independent_gradients() -> None:
    shared = torch.tensor(2.0)
    state = {"left": shared, "right": shared}
    x = torch.ones(1, 3)

    def step(value: Tensor, carry: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        return value * carry["left"], {}

    def swapped(value: Tensor, carry: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        return value * carry["right"], {}

    assert isinstance(verify_chunk_equivalence(step, step, x, state), EquivalencePass)
    result = verify_chunk_equivalence(step, swapped, x, state)
    assert isinstance(result, EquivalenceFailure)
    assert any("output_only/grad_state[left]" in message for message in result.diagnostics)


def coupled(parameter: Tensor) -> tuple[Rule, Rule]:
    def step(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        h = (x @ parameter + (state["h"].unsqueeze(-2) @ state["s"]).squeeze(-2)).tanh()
        s = 0.8 * state["s"] + 0.02 * h.unsqueeze(-1) * h.unsqueeze(-2)
        return h.sin() + (x * h).cos(), {"h": h, "s": s}

    def chunk(x: Tensor, state: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        h, s = state["h"], state["s"]
        outputs: list[Tensor] = []
        for token in x.unbind(1):
            h = torch.tanh(torch.matmul(token, parameter) + torch.matmul(h.unsqueeze(-2), s).squeeze(-2))
            s = s * 0.8 + h.unsqueeze(-1) * h.unsqueeze(-2) * 0.02
            outputs.append(torch.sin(h) + torch.cos(token * h))
        return torch.stack(outputs, 1), {"h": h, "s": s}

    return step, chunk
