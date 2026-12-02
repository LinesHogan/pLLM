"""Test scan forward values, backward values, custom combines, and gradcheck.
Read test_step1_trainkit.py next for package isolation and executable examples.
"""

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch import Tensor

from pllm_trainkit import affine_scan, associative_scan
from test.trainkit.helpers import backward, custom_add


@pytest.mark.parametrize("length", [0, 1, 2, 5, 9])
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_affine_forward_backward(length: int, dim: int) -> None:
    shape = [2, 3, 4]
    axis = dim % 3
    shape[axis] = length
    carry_shape = shape[:axis] + shape[axis + 1 :]
    gates = torch.rand(shape, dtype=torch.float64, requires_grad=True)
    updates = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    carry = torch.randn(carry_shape, dtype=torch.float64, requires_grad=True)
    y = affine_scan(gates, updates, carry=carry, dim=dim)
    h = carry
    states: list[Tensor] = []
    for g, u in zip(gates.unbind(axis), updates.unbind(axis), strict=True):
        h = g * h + u
        states.append(h)
    reference = torch.stack(states, axis) if states else updates + gates * carry.unsqueeze(axis)
    torch.testing.assert_close(y, reference)
    projection = torch.randn_like(y)
    actual_grad = torch.autograd.grad(y, (gates, updates, carry), projection)
    expected_grad = torch.autograd.grad(reference, (gates, updates, carry), projection)
    for a, b in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, b)


def test_bf16_accumulation_and_gradcheck() -> None:
    gates = torch.full((2, 7, 3), 0.5, dtype=torch.bfloat16, requires_grad=True)
    updates = torch.randn(2, 7, 3, dtype=torch.bfloat16, requires_grad=True)
    y = affine_scan(gates, updates, acc_dtype=torch.float32)
    assert y.dtype == torch.float32
    backward(y.square().sum())
    assert gates.grad is not None and gates.grad.dtype == torch.bfloat16
    assert updates.grad is not None
    h = torch.zeros(2, 3)
    states: list[Tensor] = []
    for g, u in zip(gates.float().unbind(1), updates.float().unbind(1), strict=True):
        h = g * h + u
        states.append(h)
    ref = torch.stack(states, 1)
    torch.testing.assert_close(y, ref)
    backward(ref.square().sum())
    assert updates.grad is not None
    # Reset accumulation is unnecessary: compare the additional reference gradient.
    grad_y = torch.autograd.grad(affine_scan(gates, updates, acc_dtype=torch.float32).square().sum(), updates)[0]
    torch.testing.assert_close(updates.grad, grad_y * 2)
    gradcheck = cast(Callable[..., bool], torch.autograd.gradcheck)
    g = torch.rand(1, 5, 2, dtype=torch.float64, requires_grad=True)
    u = torch.randn_like(g, requires_grad=True)
    c = torch.randn(1, 2, dtype=torch.float64, requires_grad=True)

    def affine(a: Tensor, b: Tensor, initial: Tensor) -> Tensor:
        return affine_scan(a, b, carry=initial)

    def additive(value: Tensor) -> Tensor:
        return associative_scan(custom_add, value)

    assert gradcheck(affine, (g, u, c))
    assert gradcheck(additive, (u,))


def test_custom_function_and_nested_pytree() -> None:
    x = torch.randn(2, 7, 3, dtype=torch.float64, requires_grad=True)
    z = torch.randn(2, 7, 1, dtype=torch.float64, requires_grad=True)
    tree = {"x": (x, [z])}

    def combine(
        left: dict[str, tuple[Tensor, list[Tensor]]], right: dict[str, tuple[Tensor, list[Tensor]]]
    ) -> dict[str, tuple[Tensor, list[Tensor]]]:
        return {"x": (custom_add(left["x"][0], right["x"][0]), [left["x"][1][0] + right["x"][1][0]])}

    result = associative_scan(combine, tree)
    torch.testing.assert_close(result["x"][0], x.cumsum(1))
    torch.testing.assert_close(result["x"][1][0], z.cumsum(1))
    weights = torch.randn_like(x)
    backward((result["x"][0] * weights).sum() + result["x"][1][0].square().sum())
    assert x.grad is not None
    torch.testing.assert_close(x.grad, weights.flip(1).cumsum(1).flip(1))


def test_noncommutative_matrix_scan() -> None:
    values = torch.randn(2, 5, 2, 2, dtype=torch.float64, requires_grad=True) * 0.2
    y = associative_scan(lambda left, right: left @ right, values)
    prefix = values[:, 0]
    states = [prefix]
    for token in values.unbind(1)[1:]:
        prefix = prefix @ token
        states.append(prefix)
    reference = torch.stack(states, 1)
    torch.testing.assert_close(y, reference)
    weights = torch.randn_like(y)
    a = torch.autograd.grad(y, values, weights, retain_graph=True)[0]
    b = torch.autograd.grad(reference, values, weights)[0]
    torch.testing.assert_close(a, b)


def test_scan_validation() -> None:
    x = torch.zeros(2, 3, 4)
    with pytest.raises(ValueError, match="same scan length"):
        associative_scan(lambda a, b: a, (x, x[:, :2]))

    def malformed(a: tuple[Tensor, ...], b: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return (a[0],)

    with pytest.raises(ValueError, match="structure"):
        associative_scan(malformed, (x, x))
    with pytest.raises(ValueError, match="shapes"):
        associative_scan(lambda a, b: a[:, :1], x)
    with pytest.raises(TypeError, match="Tensor leaves"):
        associative_scan(lambda a, b: a, (x, 1))
    with pytest.raises(ValueError, match="dimension"):
        associative_scan(custom_add, x, dim=3)
    with pytest.raises(ValueError, match="identical shapes"):
        affine_scan(x, x[:, :1])
    with pytest.raises(ValueError, match="carry shape"):
        affine_scan(x, x, carry=torch.zeros(2, 2))
