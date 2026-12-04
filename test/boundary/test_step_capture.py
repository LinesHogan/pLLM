"""A failed capture cannot become the replay graph for a previous input key."""

from unittest.mock import Mock

import pytest
import torch

from pllm.contracts.semantic_graph import TaskResourceFact, TaskSymbol
from pllm.execution import step_capture


@pytest.mark.parametrize("failure", ("budget", "refill"))
def test_failed_recapture_invalidates_replay(monkeypatch, failure):
    capture = step_capture.StepCapture(TaskResourceFact(TaskSymbol("update"), 0, 12), 1)
    table = torch.zeros(2, dtype=torch.int32)
    destinations = table[:1]
    graphs = [Mock() for _ in range(3)]
    pools = (4, 5 if failure == "budget" else 4, 4)
    captures = iter(zip(graphs, pools, strict=True))

    def capture_graph(device, body):
        assert (capture.graph, capture.key, capture.resident_bytes) == (None, (), 0)
        graph, pool = next(captures)
        return graph, None, pool

    monkeypatch.setattr(step_capture, "capture_graph", capture_graph)
    refill = Mock()
    body = Mock()
    capture.run(body, table, destinations, (1,), refill)
    if failure == "budget":
        error = pytest.raises(ValueError, match="13 resident bytes.*budget of 12 bytes.*cuda_graph_pool_budget_bytes")
    else:
        refill.side_effect = RuntimeError("refill failed")
        error = pytest.raises(RuntimeError, match="refill failed")
    with error:
        capture.run(body, table, destinations, (2,), refill)
    assert (capture.graph, capture.key, capture.resident_bytes) == (None, (), 0)
    assert refill.call_count == (1 if failure == "budget" else 2)

    refill.side_effect = None
    capture.run(body, table, destinations, (1,), refill)
    capture.run(body, table, destinations, (1,), refill)
    assert (capture.graph, capture.key, capture.resident_bytes) == (graphs[2], (1,), 12)
    assert [graph.replay.call_count for graph in graphs] == [1, 0, 2]
