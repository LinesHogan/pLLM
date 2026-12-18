"""Schedule diagnostics exercise decisions independently of sampled exports."""

import numpy as np
import pytest
import torch

import pllm
from pllm import testing
from pllm.contracts.packed_rows import RowLabeler
from pllm.execution.step_input import StepInput
from pllm.execution.tensor_frame import StepResult
from test.boundary.test_decision import FINAL, IDS, Codes, config as config


class _Coupled(pllm.Workload):
    @pllm.decision
    def leak(self, h=pllm.final_hidden()):
        return h[:, :2] + h[:, :2].mean(0)


def test_check_detects_cross_request_decision(config):
    with pytest.raises(testing.ContractError, match="isolation"):
        testing.check(_Coupled(), config)


def test_kept_prompt_replay_produces_no_second_decision():
    labeler = RowLabeler()
    labeler.admit(IDS[0], frontier=4)
    sampler = labeler.prepare(
        np.array([4], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int64),
        1,
        keep=True,
    )
    execution = testing.compile_execution(Codes(), testing.backend_facts(8, (FINAL,), layer_count=2))
    execution.admit(IDS[:1])
    try:
        result = testing.run_step(execution, StepInput(sampler.row_batch, sampler))
        assert isinstance(result, StepResult) and result.decision is None
    finally:
        execution.close()


class _StateOnly(pllm.Workload):
    routing = pllm.RequestState({"code": (1,)}, dtype=torch.int32)

    @pllm.decision
    def route(self, code=pllm.parameter("routing", "code")):
        return code[:, 0].int()


def test_read_only_request_state_uses_fresh_decode_rows(config):
    _StateOnly().backend_requirements().check_prefix_cache()
    assert "preempted" in testing.check(_StateOnly(), config).passed
