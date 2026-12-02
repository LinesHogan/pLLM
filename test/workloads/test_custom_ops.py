"""Custom projection identities carried by workload declarations and worker-process cache keys."""

from dataclasses import dataclass

import pytest
import torch

import pllm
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

    for operator in (lambda scale: Scale(scale).apply, Scale, lambda scale: torch.nn.LeakyReLU(scale).forward):
        assert custom_operator_id(operator(1)) == custom_operator_id(operator(1))
        assert custom_operator_id(operator(1)) != custom_operator_id(operator(2))
    assert custom_operator_id(ConfiguredScale({"a": 1, "b": 2})) == custom_operator_id(
        ConfiguredScale({"b": 2, "a": 1})
    )
    with pytest.raises(ValueError, match="dataclass.*function.*__repr__"):
        custom_operator_id(Opaque())
