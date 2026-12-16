"""Binding checks for the vLLM 0.22.1 environment. No model or NPU allocation required."""

from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

try:
    if version("vllm").partition("+")[0] != "0.22.1":
        pytest.skip("Ascend V1 integration requires vLLM 0.22.1", allow_module_level=True)
except PackageNotFoundError:
    pytest.skip("vLLM not installed", allow_module_level=True)

from vllm import SamplingParams
from vllm.v1.sample.logits_processor.interface import MoveDirectionality
from vllm.v1.sample.logits_processor.state import BatchUpdateBuilder

import pllm
from integrations.ascend.processor import AscendLogitsProcessor


class Penalize(pllm.Workload):
    @pllm.add_logits
    def bias(self, ids: torch.Tensor = pllm.input_tokens()) -> torch.Tensor:
        return torch.zeros(len(ids), 4).scatter(1, ids, -1.0)


class Processor(AscendLogitsProcessor):
    workload = Penalize()


def _config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
        model_config=SimpleNamespace(logits_processors=[Processor], max_model_len=8, get_vocab_size=lambda: 4),
        scheduler_config=SimpleNamespace(
            async_scheduling=False,
            max_num_scheduled_tokens=None,
            max_num_batched_tokens=16,
            max_num_seqs=2,
            long_prefill_token_threshold=0,
            enable_chunked_prefill=True,
        ),
        speculative_config=None,
    )


def test_live_batch_reuse_swap_compaction_and_retirement() -> None:
    with patch("integrations.ascend.processor.entry_points", return_value=()):
        processor = Processor(_config(), SimpleNamespace(type="npu", index=0), False)
    # Only substitute the device for tensor math; use the real V1 builder and processor lifecycle.
    processor._device = torch.device("cpu")
    batch = BatchUpdateBuilder()
    on = SamplingParams()
    off = SamplingParams(extra_args={"pllm_enabled": False})
    output: list[int] = []
    batch.added.extend([(0, on, [1], output), (1, off, [3], [])])
    processor.update_state(batch.get_and_reset(2))
    logits = torch.zeros(2, 4)
    expected = torch.zeros_like(logits)
    expected[0, 1] = -1
    torch.testing.assert_close(processor.apply(logits), expected)
    output.append(2)
    processor.update_state(None)
    assert processor.apply(logits)[0, 2] == -1
    batch.moved.append((0, 1, MoveDirectionality.SWAP))
    processor.update_state(batch.get_and_reset(2))
    assert processor.apply(logits)[1, 2] == -1
    batch.removed_append(0)
    batch.moved.append((1, 0, MoveDirectionality.UNIDIRECTIONAL))
    processor.update_state(batch.get_and_reset(1))
    assert processor.apply(logits[:1])[0, 2] == -1
    batch.removed_append(0)
    assert batch.pop_removed() == 0
    batch.added.append((0, off, [3], []))
    processor.update_state(batch.get_and_reset(1))
    assert processor.apply(logits) is logits
    batch.added.append((0, on, [3], []))
    processor.update_state(batch.get_and_reset(1))
    assert processor.apply(logits[:1])[0, 3] == -1
    batch.removed_append(0)
    processor.update_state(batch.get_and_reset(0))
    assert not processor._active and not logits.count_nonzero()


def test_rejects_plugins_split_prefill_and_preprocessed_logits() -> None:
    device = SimpleNamespace(type="npu", index=0)
    with patch("integrations.ascend.processor.entry_points", return_value=("another_processor",)) as plugins:
        with pytest.raises(ValueError, match="installed plugins"):
            Processor(_config(), device, False)
        plugins.assert_called_once_with(group="vllm.logits_processors")
    config = _config()
    config.scheduler_config.max_num_scheduled_tokens = 15
    with pytest.raises(ValueError, match="chunked prefill"):
        Processor(config, device, False)
    with pytest.raises(ValueError, match="boolean"):
        Processor.validate_params(SamplingParams(extra_args={"pllm_enabled": 1}))
    with pytest.raises(ValueError, match="raw logits"):
        Processor.validate_params(SamplingParams(logprobs=1))
    Processor.validate_params(SamplingParams(logprobs=1, extra_args={"pllm_enabled": False}))
