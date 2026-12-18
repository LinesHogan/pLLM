"""Schedule diagnostics exercise decisions independently of sampled exports."""

import pytest
import torch

import pllm
from pllm import testing
from test.boundary.test_decision import config as config


class _Coupled(pllm.Workload):
    @pllm.decision
    def leak(self, h=pllm.final_hidden()):
        return h[:, :2] + h[:, :2].mean(0)


def test_check_detects_cross_request_decision(config):
    with pytest.raises(testing.ContractError, match="isolation"):
        testing.check(_Coupled(), config)


class _StateOnly(pllm.Workload):
    routing = pllm.RequestState({"code": (1,)}, dtype=torch.int32)

    @pllm.decision
    def route(self, code=pllm.parameter("routing", "code")):
        return code[:, 0].int()


def test_read_only_request_state_uses_fresh_decode_rows(config):
    _StateOnly().backend_requirements().check_prefix_cache()
    assert "preempted" in testing.check(_StateOnly(), config).passed
