"""Test explicit projection bindings, reversible attachment, and meta-gradients.
Read test_recurrence.py next for checkpointed training with sparse states.
"""

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from typing import cast

import pytest
import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx
from torch.utils import checkpoint as checkpoint_utils

from pllm_trainkit import (
    CustomOverlay,
    DenseDelta,
    LowRankAdapter,
    OverlayContext,
    ProjectionOverlay,
    ResidualWrapper,
    attach_overlay,
    attach_residual,
)
from test.trainkit.helpers import backward, custom_add


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("sequence", [False, True])
def test_dense_and_second_order(batched: bool, sequence: bool) -> None:
    base = nn.Linear(3, 2, dtype=torch.float64)
    x = torch.randn((2, 4, 3) if sequence else (2, 3), dtype=torch.float64, requires_grad=True)
    delta = torch.randn((2, 2, 3) if batched else (2, 3), dtype=torch.float64, requires_grad=True)
    wrapped = ProjectionOverlay(base, DenseDelta(delta))
    expected = base.forward(x) + (torch.stack([x[b] @ delta[b].T for b in range(2)]) if batched else x @ delta.T)
    torch.testing.assert_close(wrapped.forward(x), expected)
    (gradient,) = torch.autograd.grad(wrapped.forward(x).square().sum(), delta, create_graph=True)
    adapted = delta - 0.03 * gradient
    outer = ProjectionOverlay(base, DenseDelta(adapted)).forward(x + 0.1).square().sum()
    backward(outer)
    assert delta.grad is not None and bool(delta.grad.abs().sum() > 0)
    assert base.weight.grad is not None
    assert x.grad is not None
    check = cast(Callable[..., bool], torch.autograd.gradgradcheck)

    def loss(d: Tensor) -> Tensor:
        return ProjectionOverlay(base, DenseDelta(d)).forward(x).square().sum()

    assert check(loss, (delta,))


@pytest.mark.parametrize("a_batch,b_batch", [(False, False), (True, True), (True, False), (False, True)])
def test_low_rank(a_batch: bool, b_batch: bool) -> None:
    base = nn.Linear(3, 4, bias=False, dtype=torch.float64)
    x = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
    a = torch.randn((2, 2, 3) if a_batch else (2, 3), dtype=torch.float64, requires_grad=True)
    b = torch.randn((2, 4, 2) if b_batch else (4, 2), dtype=torch.float64, requires_grad=True)
    result = ProjectionOverlay(base, LowRankAdapter(a, b, 0.2)).forward(x)
    expected = base.forward(x) + 0.2 * torch.stack(
        [x[i] @ (a[i] if a_batch else a).T @ (b[i] if b_batch else b).T for i in range(2)]
    )
    torch.testing.assert_close(result, expected)
    weights = torch.randn_like(result)
    actual_grad = torch.autograd.grad(result, (x, a, b), weights, retain_graph=True)
    expected_grad = torch.autograd.grad(expected, (x, a, b), weights)
    for actual, reference in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, reference)


def test_custom_binding_and_restore() -> None:
    base = nn.Linear(3, 3)
    model = nn.Sequential(base)
    fast = torch.randn(2, 3, requires_grad=True)

    def custom(x: Tensor, weight: Tensor, bias: Tensor | None, state: Mapping[str, Tensor]) -> Tensor:
        y = x @ weight.T
        return custom_add(y if bias is None else y + bias, state["fast"])

    context = OverlayContext(CustomOverlay(custom), {"fast": fast})
    x = torch.randn(2, 3)
    with pytest.raises(RuntimeError, match="deliberate"):
        with attach_overlay(model, context, predicate=lambda name, layer: name == "0"):
            wrapper = cast(ProjectionOverlay, model[0])
            torch.testing.assert_close(wrapper.forward(x), base.forward(x) + fast)
            backward(wrapper.forward(x).square().sum())
            raise RuntimeError("deliberate")
    assert model[0] is base
    assert fast.grad is not None


def test_checkpoint_replay_of_explicit_wrapper_after_detach() -> None:
    model = nn.Sequential(nn.Linear(3, 3))
    x = torch.randn(2, 3, requires_grad=True)
    delta = torch.randn(2, 3, 3, requires_grad=True)
    checkpoint = cast(Callable[..., Tensor], getattr(checkpoint_utils, "checkpoint"))
    with attach_overlay(model, DenseDelta(delta), names=("0",)):
        wrapper = cast(ProjectionOverlay, model[0])
        y = checkpoint(wrapper.forward, x, use_reentrant=False)
    backward(y.square().sum())
    assert delta.grad is not None
    assert x.grad is not None


def test_independent_thread_bindings_and_compile() -> None:
    base = nn.Linear(3, 2)
    x = torch.randn(2, 3)
    wrappers = [ProjectionOverlay(base, DenseDelta(torch.full((2, 3), float(i)))) for i in range(2)]

    def run(wrapper: ProjectionOverlay) -> Tensor:
        return wrapper.forward(x)

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, wrappers))
    for i, value in enumerate(results):
        torch.testing.assert_close(value, base.forward(x) + i * x.sum(-1, keepdim=True).expand(2, 2))
    compiled = torch.compile(wrappers[1], backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), wrappers[1].forward(x))


def test_selection_and_invalid_shapes() -> None:
    model = nn.Sequential(nn.Sequential(nn.Linear(3, 2)), nn.Linear(2, 2))
    original = model.get_submodule("0.0")
    with attach_overlay(model, DenseDelta(torch.zeros(2, 3)), names=("0.0",)):
        assert isinstance(model.get_submodule("0.0"), ProjectionOverlay)
        assert isinstance(model[1], nn.Linear)
    assert model.get_submodule("0.0") is original
    with pytest.raises(ValueError, match="Specify"):
        with attach_overlay(model, DenseDelta(torch.zeros(2, 3))):
            pass
    with pytest.raises(ValueError, match="No linear"):
        with attach_overlay(model, DenseDelta(torch.zeros(2, 3)), names=("missing",)):
            pass
    for delta in (torch.zeros(3), torch.zeros(4, 2, 3)):
        with pytest.raises(ValueError):
            ProjectionOverlay(nn.Linear(3, 2), DenseDelta(delta)).forward(torch.zeros(2, 3))


def test_direct_autograd_function_rejects_trainable_dict_state() -> None:
    class DirectFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: FunctionCtx, x: Tensor, weight: Tensor, bias: Tensor | None, state: Mapping[str, Tensor]
        ) -> Tensor:
            ctx.save_for_backward(x, weight)
            return x @ weight.T + state["offset"]

        @staticmethod
        def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None, None]:
            x, weight = cast(tuple[Tensor, Tensor], getattr(ctx, "saved_tensors"))
            grad = grad_outputs[0]
            return grad @ weight, grad.T @ x, None, None

    base = nn.Linear(2, 2, bias=False)
    offset = torch.ones(1, 2, requires_grad=True)
    wrapper = ProjectionOverlay(base, OverlayContext(CustomOverlay(DirectFn), {"offset": offset}))
    with pytest.raises(ValueError, match="OverlayContext.state"):
        wrapper.forward(torch.ones(1, 2, requires_grad=True))


@pytest.mark.parametrize("wrapper", ["overlay", "residual"])
def test_attachment_selects_all_paths_to_shared_slot(wrapper: str) -> None:
    model = nn.Module()
    branch = nn.Module()
    base = nn.Linear(3, 2)
    branch.p = base
    model.a = model.b = branch

    def attach(names: tuple[str, ...]) -> AbstractContextManager[nn.Module]:
        if wrapper == "overlay":
            return attach_overlay(model, DenseDelta(torch.ones_like(base.weight)), names=names)
        return attach_residual(model, torch.add, names=names)

    with pytest.raises(ValueError, match=r"alias paths.*a\.p.*b\.p"):
        with attach(("a.p",)):
            pass
    assert branch.p is base
    with attach(("a.p", "b.p")):
        wrapped = model.get_submodule("a.p")
        assert model.get_submodule("b.p") is wrapped
        if wrapper == "overlay":
            assert isinstance(wrapped, ProjectionOverlay) and wrapped.base is base
        else:
            assert isinstance(wrapped, ResidualWrapper) and wrapped.base_sublayer is base
    assert branch.p is base


def test_module_overlay_owns_parameters_but_fast_state_is_external() -> None:
    class Projection(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(2.0))

        def forward(self, x: Tensor, weight: Tensor, bias: Tensor | None, state: Mapping[str, Tensor]) -> Tensor:
            return self.scale * (x @ weight.T) + state["fast"]

    projection = Projection()
    fast = nn.Parameter(torch.ones(1))
    wrapper = ProjectionOverlay(nn.Linear(2, 1, bias=False), OverlayContext(CustomOverlay(projection), {"fast": fast}))
    assert dict(wrapper.named_parameters())["custom_projection.scale"] is projection.scale
    assert set(wrapper.state_dict()) == {"base.weight", "custom_projection.scale"}
    wrapper.eval()
    assert not projection.training
    wrapper.train()
    assert projection.training
    wrapper.to(dtype=torch.float64)
    assert projection.scale.dtype == torch.float64 and fast.dtype == torch.float32
    x = torch.ones(1, 2, dtype=torch.float64)
    backward(wrapper(x).sum())
    assert projection.scale.grad is not None and fast.grad is not None


@pytest.mark.parametrize("shapes", [((3, 2), (2, 4)), ((2, 3), (4, 1))])
def test_rejects_misaligned_low_rank_factors(shapes: tuple[tuple[int, ...], tuple[int, ...]]) -> None:
    a, b = (torch.zeros(shape) for shape in shapes)
    wrapper = ProjectionOverlay(nn.Linear(3, 4), LowRankAdapter(a, b))
    with pytest.raises(ValueError, match="Adapter"):
        wrapper(torch.ones(1, 3))
