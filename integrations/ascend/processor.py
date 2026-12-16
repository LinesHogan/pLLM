"""Opt-in Ascend V1 bridge for vLLM 0.22.1. Not part of the CUDA runner or pllm.make_llm.

Run from a source checkout with this integration on PYTHONPATH. Subclass
AscendLogitsProcessor, set workload, and register the subclass by import path.
Methods must be row-local. Set extra_args={"pllm_enabled": False} to bypass.
"""

from __future__ import annotations

from importlib.metadata import entry_points, version
from typing import TYPE_CHECKING, ClassVar

import torch

from pllm.backends.ascend import LogitsProgram, TokenHistory
from pllm.workload import Workload, read_workload

if version("vllm").partition("+")[0] != "0.22.1":
    raise ImportError("the experimental Ascend processor targets vLLM 0.22.1 (V1), not the CUDA runner")

from vllm.v1.sample.logits_processor import LogitsProcessor  # noqa: E402
from vllm.v1.sample.logits_processor.builtin import process_dict_updates  # noqa: E402

if TYPE_CHECKING:
    from vllm import SamplingParams
    from vllm.config import VllmConfig
    from vllm.v1.sample.logits_processor import BatchUpdate


def _enabled(params: SamplingParams) -> bool:
    enabled = (params.extra_args or {}).get("pllm_enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("pllm_enabled must be a boolean")
    return enabled


class AscendLogitsProcessor(LogitsProcessor):
    """Apply pLLM additions before the stock penalties, temperature and sampling."""

    workload: ClassVar[Workload]

    def __init__(self, vllm_config: VllmConfig, device: torch.device, is_pin_memory: bool) -> None:
        # PyTorch's stub says int, but an unindexed torch.device has index=None.
        if device.type != "npu" or device.index is None:  # pyright: ignore[reportUnnecessaryComparison]
            raise ValueError("pLLM Ascend requires an indexed NPU worker device")
        parallel = vllm_config.parallel_config
        if (
            parallel.tensor_parallel_size not in (1, 2)
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
        ):
            raise ValueError("Ascend requires TP=1 or 2 and PP=DP=1")
        model = vllm_config.model_config
        scheduler = vllm_config.scheduler_config
        if scheduler.async_scheduling or vllm_config.speculative_config:
            raise ValueError("use synchronous scheduling without speculative decoding")
        # A prompt's last token is not the current input on an intermediate prefill chunk.
        budget = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
        if scheduler.long_prefill_token_threshold or (
            scheduler.enable_chunked_prefill and budget < scheduler.max_num_seqs * model.max_model_len
        ):
            raise ValueError("disable chunked prefill or budget enough tokens for a full batch of complete prompts")
        # V1 prepends installed plugins even when only one explicit class was configured.
        if len(model.logits_processors or ()) != 1 or entry_points(group="vllm.logits_processors"):
            raise ValueError("pLLM Ascend must be the only custom logits processor, including installed plugins")
        self._device = device
        self._vocab_size = model.get_vocab_size()
        self._program = LogitsProgram(read_workload(self.workload))
        self._active: dict[int, TokenHistory] = {}

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        if not _enabled(sampling_params):
            return
        # Raw logprobs and some masks/biases run before custom processors in this V1 release.
        if (
            sampling_params.logprobs is not None
            or sampling_params.logprob_token_ids is not None
            or sampling_params.allowed_token_ids is not None
            or sampling_params.structured_outputs is not None
            or sampling_params.bad_words
            or sampling_params.logit_bias
            or sampling_params.min_tokens
            or sampling_params.thinking_token_budget is not None
        ):
            raise ValueError("Ascend additions require raw logits without logprobs, masks, biases or token budgets")

    def is_argmax_invariant(self) -> bool:
        return False

    @classmethod
    def _request(cls, params: SamplingParams, prompt: list[int] | None, output: list[int]) -> TokenHistory | None:
        if not _enabled(params):
            return None
        cls.validate_params(params)
        if not prompt:
            raise ValueError("pLLM Ascend needs text requests with prompt token ids")
        return prompt, output

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        process_dict_updates(self._active, batch_update, self._request)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.device != self._device or logits.ndim != 2 or logits.shape[1] != self._vocab_size:
            raise ValueError("expected full-vocabulary sampler logits on the configured NPU")
        return self._program.apply(logits, self._active)
