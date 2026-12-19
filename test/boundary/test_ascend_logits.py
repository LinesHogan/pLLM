"""CPU checks for the Ascend sampler. See integrations.ascend.smoke for the NPU check."""

import pytest
import torch

import pllm
from integrations.ascend.logits_program import LogitsProgram
from pllm.workload import read_workload


class Recent(pllm.Workload):
    @pllm.add_logits
    def penalize(
        self, scores: torch.Tensor = pllm.layer_logits((-1,)), ids: torch.Tensor = pllm.input_tokens(history=2)
    ) -> torch.Tensor:
        # A deliberately history-sensitive penalty, including the -1 padding at the left boundary.
        mask = torch.arange(scores.shape[-1], device=scores.device) == ids.unsqueeze(-1)
        return -mask.float().sum(1)


def test_history_tracks_live_output_and_selects_only_active_rows() -> None:
    program = LogitsProgram(read_workload(Recent()))
    base = torch.zeros((3, 5))
    output: list[int] = []
    active: dict[int, tuple[list[int], list[int]]] = {2: ([2, 4, 3, 4], output), 0: ([1], [])}
    assert program.apply(base, {}) is base
    expected = torch.tensor([[0.0, -1, 0, 0, 0], [0.0] * 5, [0.0, 0, 0, -1, -2]])
    torch.testing.assert_close(program.apply(base, active), expected)
    output.append(0)
    expected[2] = torch.tensor([-1.0, 0, 0, -1, -1])
    torch.testing.assert_close(program.apply(base, active), expected)
    output.extend([1, 2, 3])
    torch.testing.assert_close(program.apply(base[:1], {0: active[2]}), torch.tensor([[0.0, -1, -1, -1, 0]]))
    assert not base.count_nonzero()


def test_each_addition_reads_clean_last_layer_logits_and_own_history_width() -> None:
    class TwoAdds(pllm.Workload):
        @pllm.add_logits
        def first(
            self, scores: torch.Tensor = pllm.layer_logits((-1,)), ids: torch.Tensor = pllm.input_tokens(history=1)
        ) -> torch.Tensor:
            assert scores.shape == (2, 1, 3) and ids.shape == (2, 2)
            ids.zero_()
            return scores[:, 0].mul_(2)

        @pllm.add_logits
        def second(
            self, scores: torch.Tensor = pllm.layer_logits((-1,)), ids: torch.Tensor = pllm.input_tokens()
        ) -> torch.Tensor:
            assert ids.shape == (2, 1)
            return scores[:, 0] + ids

    program = LogitsProgram(read_workload(TwoAdds()))
    base = torch.arange(6.0).reshape(2, 3)
    expected = 4 * base + torch.tensor([[2], [1]])
    torch.testing.assert_close(program.apply(base, {1: ([1], []), 0: ([2], [])}), expected)
    torch.testing.assert_close(base, torch.arange(6.0).reshape(2, 3))


def test_rejects_unavailable_effects_and_inputs_before_sampling() -> None:
    class Static(Recent):
        @staticmethod
        @pllm.add_logits
        def ignored(scores: torch.Tensor = pllm.layer_logits((-1,))) -> torch.Tensor:
            return scores[:, 0]

    class Stateful(Recent):
        memory = pllm.RequestState({"table": (1,)})

    class Hidden(pllm.Workload):
        @pllm.add_logits
        def foo(self, h: torch.Tensor = pllm.hidden(0)):
            return h

    class Intermediate(pllm.Workload):
        @pllm.add_logits
        def foo(self, h: torch.Tensor = pllm.layer_logits((0, -1))):
            return h[:, 0]

    class AfterDraw(pllm.Workload):
        @pllm.add_logits
        def foo(self, h: torch.Tensor = pllm.base_logits()):
            return h

    class Masked(pllm.Workload):
        @pllm.add_logits(rows="select")
        def foo(self, h: torch.Tensor = pllm.layer_logits((-1,))):
            return h[:, 0]

        def select(self, ids: torch.Tensor = pllm.input_tokens()) -> torch.Tensor:
            return ids[:, 0] == 1

    for workload, reason in (
        (Static(), "instance methods"),
        (Stateful(), "stateless"),
        (Hidden(), "layer_logits"),
        (Intermediate(), "layer_logits"),
        (AfterDraw(), "layer_logits"),
        (Masked(), "unmasked"),
        (pllm.Workload(), "at least one"),
    ):
        with pytest.raises(ValueError, match=reason):
            LogitsProgram(read_workload(workload))


def test_invalid_rows_and_shapes_cannot_broadcast_or_modify_the_batch() -> None:
    class Broadcast(pllm.Workload):
        @pllm.add_logits
        def bad(self, scores: torch.Tensor = pllm.layer_logits((-1,))) -> torch.Tensor:
            return scores[:, 0, :1]

    program = LogitsProgram(read_workload(Recent()))
    logits = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="outside"):
        program.apply(logits, {2: ([1], [])})
    with pytest.raises(ValueError, match="placeholder"):
        program.apply(logits, {0: ([1], [-1])})
    with pytest.raises(ValueError, match="FP32"):
        program.apply(logits.half(), {0: ([1], [])})
    with pytest.raises(ValueError, match="rows, vocab"):
        LogitsProgram(read_workload(Broadcast())).apply(logits, {1: ([1], [])})
    assert not logits.count_nonzero()


def test_raw_logits_survive_npu_index_copy_side_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reproduce the observed torch_npu 2.10 behavior without requiring a card in CI.
    def mutating_copy(x: torch.Tensor, dim: int, index: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return x.index_copy_(dim, index, values).clone()

    monkeypatch.setattr(torch.Tensor, "index_copy", mutating_copy)
    base = torch.arange(12.0).view(3, 4)
    before = base.clone()
    result = LogitsProgram(read_workload(Recent())).apply(base, {1: ([2], [])})
    torch.testing.assert_close(base, before, rtol=0, atol=0)
    before[1, 2] -= 1
    torch.testing.assert_close(result, before, rtol=0, atol=0)
