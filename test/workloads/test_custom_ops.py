"""Custom projection identities carried by workload declarations and worker-process cache keys."""

from dataclasses import dataclass
from functools import partial

import pytest
import torch

import pllm
from pllm.execution.method_dependencies import check_dependencies
from pllm.execution.parameter_projection import custom_operator_id
from pllm.testing import backend_facts


def make_scale(scale):
    def apply(hidden, weight):
        return scale * hidden @ weight.T

    return apply


def test_closure_operators_share_a_workload_without_overwriting():
    q, v = (pllm.model.Projection(name, 0) for name in ("q_proj", "v_proj"))
    first, second = make_scale(1), make_scale(2)

    class TwoProjections(pllm.Workload):
        q_weight = pllm.InstanceState({"w": pllm.Field(lambda inputs, outputs: (outputs, inputs))})
        v_weight = pllm.InstanceState({"w": pllm.Field(lambda inputs, outputs: (outputs, inputs))})
        q_delta = pllm.model.Adapter("q_weight", (q,), factors=("w",), operator=first)
        v_delta = pllm.model.Adapter("v_weight", (v,), factors=("w",), operator=second)

    facts = backend_facts(2, targets={q: (2, 2), v: (2, 2)})
    operators = TwoProjections().build(facts).overlay_operators
    assert len(operators) == 2
    for scale, fn in enumerate((first, second), 1):
        output = operators[custom_operator_id(fn)](torch.ones(2, 2), torch.eye(2))
        torch.testing.assert_close(output, torch.full_like(output, scale))

    class Collision(TwoProjections):
        v_delta = pllm.model.Adapter("v_weight", (v,), factors=("w",), operator=make_scale(1))

    with pytest.raises(ValueError, match="distinct custom projection operators share operator ID"):
        Collision().build(facts)


def test_operator_defaults_and_code_have_structural_ids():
    def operator(source):
        namespace = {"__name__": "projection"}
        exec(source, namespace)
        return namespace["apply"]

    code = "def apply(h, weight=1, *, scale=1): return (lambda x: x.sin())(h) * scale * weight"
    first = operator(code)
    identity = custom_operator_id(first)
    assert identity == custom_operator_id(operator(code))
    for before, after in (("weight=1", "weight=2"), ("scale=1", "scale=2"), ("x.sin()", "x.cos()")):
        assert identity != custom_operator_id(operator(code.replace(before, after)))
    assert custom_operator_id(operator("def apply(h): return h.sin()")) != custom_operator_id(
        operator("def apply(h): return h.cos()")
    )


def test_operator_receiver_identity_uses_configuration():
    class Scale:
        def __init__(self, scale):
            self.scale = scale

        def apply(self, hidden):
            return hidden * self.scale

        __call__ = apply

    @dataclass(slots=True)
    class ConfiguredScale:
        factors: dict[str, int]

        def __call__(self, hidden):
            return hidden * sum(self.factors.values())

    class Opaque:
        __slots__ = ()

        def __call__(self, hidden):
            return hidden

        def __repr__(self):
            return f"Op({id(self):#x})"

    for operator in (lambda scale: Scale(scale).apply, Scale, lambda scale: torch.nn.LeakyReLU(scale).forward):
        assert custom_operator_id(operator(1)) == custom_operator_id(operator(1))
        assert custom_operator_id(operator(1)) != custom_operator_id(operator(2))
    assert custom_operator_id(ConfiguredScale({"a": 1, "b": 2})) == custom_operator_id(
        ConfiguredScale({"b": 2, "a": 1})
    )
    first, second = Opaque(), Opaque()
    assert custom_operator_id(first) == custom_operator_id(second)


def test_callable_class_closure_and_function_global_constants():
    def make(scale):
        class Scale:
            def __call__(self, h):
                return h * scale

        return Scale()

    def global_scale(k):
        namespace = {"__name__": "projection", "K": k}
        exec("def apply(h): return h * K", namespace)
        return namespace["apply"]

    for factory in (make, global_scale):
        assert custom_operator_id(factory(2)) == custom_operator_id(factory(2))
        assert custom_operator_id(factory(2)) != custom_operator_id(factory(3))


def test_global_configuration_changes_operator_id():
    def operator(scale):
        namespace = {"__name__": "projection", "CFG": {"scale": scale}}
        exec('def op(h, w): return h * CFG["scale"] + w', namespace)
        return namespace["op"]

    assert custom_operator_id(operator(2)) == custom_operator_id(operator(2))
    assert custom_operator_id(operator(2)) != custom_operator_id(operator(3))


@pytest.mark.parametrize("wrap", (lambda op: op, partial))
def test_callable_instance_rejects_module_dependency(wrap):
    mod = torch.nn.Identity()

    class Op:
        def __call__(self, h, w):
            return mod(h) + w

    q = pllm.model.Projection("q_proj", 0)

    class Captured(pllm.Workload):
        weights = pllm.InstanceState({"w": ()})
        adapter = pllm.model.Adapter("weights", (q,), factors=("w",), operator=wrap(Op()))

    with pytest.raises(ValueError, match="cannot hold a module or tensor"):
        Captured().build(backend_facts(2, targets={q: (2, 2)}))


@pytest.mark.parametrize("wrap", (lambda op: op, partial))
def test_callable_instance_rejects_bound_module_method(wrap):
    class Op:
        def __init__(self):
            self.apply = torch.nn.Identity().forward

        def __call__(self, h, w):
            return self.apply(h) + w

    with pytest.raises(ValueError, match="Identity: a workload cannot hold a module or tensor"):
        check_dependencies(wrap(Op()))


def test_bound_methods_reject_tensor_dependencies():
    class Op:
        __slots__ = ("weight",)

        def apply(self, h):
            return h + self.weight

    op = Op()
    op.weight = torch.ones(1)
    for method in (op.apply, op.weight.add):
        with pytest.raises(ValueError, match="Tensor: a workload cannot hold a module or tensor"):
            check_dependencies(method)


def test_partial_rejects_module_dependency():
    def proj(h, w, *, owner):
        return owner(h) + w

    q = pllm.model.Projection("q_proj", 0)

    class Captured(pllm.Workload):
        weights = pllm.InstanceState({"w": ()})
        adapter = pllm.model.Adapter(
            "weights", (q,), factors=("w",), operator=partial(proj, owner=torch.nn.Linear(2, 2))
        )

    with pytest.raises(ValueError, match="cannot hold a module or tensor"):
        Captured().build(backend_facts(2, targets={q: (2, 2)}))


def test_reuse_bound_method_across_adapters():
    class Offset:
        def apply(self, h, w):
            return h + w

    op = Offset()
    q, v = (pllm.model.Projection(name, 0) for name in ("q_proj", "v_proj"))

    class SharedOperator(pllm.Workload):
        q_weight = pllm.InstanceState({"w": ()})
        v_weight = pllm.InstanceState({"w": ()})
        q_delta = pllm.model.Adapter("q_weight", (q,), factors=("w",), operator=op.apply)
        v_delta = pllm.model.Adapter("v_weight", (v,), factors=("w",), operator=op.apply)

    operators = SharedOperator().build(backend_facts(2, targets={q: (2, 2), v: (2, 2)})).overlay_operators
    assert list(operators.values()) == [op.apply]
