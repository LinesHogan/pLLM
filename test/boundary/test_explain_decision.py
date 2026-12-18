"""Decision budgets follow the capture table even in a mixed workload."""

from dataclasses import dataclass, replace

import torch

import pllm
from pllm import testing
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.execution.compile_facts import BackendCompileFacts
from test.boundary.test_decision import Probe, config as config


@dataclass(frozen=True)
class _Training(pllm.Workload):
    fit = pllm.InstanceState({"w": (8,)}, optimizer=pllm.AdamW(lr=0.01))

    @pllm.train(state="fit")
    def loss(
        self,
        h=pllm.batch("hidden"),
        targets=pllm.batch("targets"),
        weights=pllm.batch("weights"),
        w=pllm.parameter("fit", "w"),
    ):
        return ((h.float() @ w - targets.float()).square() * weights.float()).mean()

    @pllm.decision
    def vote(self, h=pllm.final_hidden()):
        return (h[:, 0] > 0).int()


def test_decision_capture_budget_and_batch_composition(config):
    for workload in (Probe(), _Training()):
        report = pllm.explain(workload, config)
        spec = report.decision
        assert spec is not None and not report.eager_reason
        (task,) = (task for member in report.members for task in member.tasks if task.name == spec.name)
        assert task.captured and task.capture_resident_bytes >= spec.bytes
        assert not report.exports
        small = replace(config, execution=pllm.ExecutionOptions(cuda_graph_pool_budget_bytes=1))
        assert pllm.explain(workload, small).budget_errors


def test_decision_facts_survive_worker_codec():
    workload = _Training()
    facts = testing.backend_facts(8, (testing.final_hidden_binding(2),), layer_count=2)
    facts, binding = workload.specialize(facts, pllm.ExecutionOptions())
    assert facts.decision is not None and facts.decision.dtype.torch == torch.int32
    decoded = decode_boundary(encode_boundary(facts), BackendCompileFacts)
    assert decoded.decision == binding.effects.decision
