"""Run `python -m integrations.ascend.smoke /path/to/Qwen2.5-0.5B-Instruct` on one allocated NPU.

Use a separate Ascend environment with vLLM 0.22.1, vllm-ascend 0.22.1rc1 and
matching torch/torch_npu 2.10.0. This is an experimental source integration,
not a supported dependency combination for the CUDA wheel. Put a local build
of pLLM and the checkout on PYTHONPATH (build first). Run once with --native
and again without it; compare the baseline token IDs across processes.
The predictable workload tests row routing, not decoding quality.
"""

import argparse
import json

import torch
from vllm import LLM, SamplingParams
from vllm.outputs import RequestOutput

import pllm
from integrations.ascend.processor import AscendLogitsProcessor


class Alternate(pllm.Workload):
    """Raise the penultimate token to exactly one logit above the model's best choice."""

    @pllm.add_logits
    def bias(
        self,
        scores: torch.Tensor = pllm.layer_logits((-1,)),
        tokens: torch.Tensor = pllm.input_tokens(history=1),
    ) -> torch.Tensor:
        logits = scores[:, 0]
        previous = torch.where(tokens[:, 1:2] >= 0, tokens[:, 1:2], tokens[:, :1])
        margin = logits.amax(dim=1, keepdim=True) + 1.0 - logits.gather(1, previous)
        return torch.zeros_like(logits).scatter(1, previous, margin)


class AlternateProcessor(AscendLogitsProcessor):
    workload = Alternate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--native", action="store_true", help="run the same prompts without a processor")
    args = parser.parse_args()
    llm = LLM(
        model=args.model,
        logits_processors=None if args.native else ["integrations.ascend.smoke:AlternateProcessor"],
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_model_len=128,
        max_num_seqs=3,
        max_num_batched_tokens=384,
        gpu_memory_utilization=0.2,
        seed=123,
    )
    prompts = ["The capital of France is", "Count from one to ten:", "The capital of France is"]
    lengths = [2, 5, 5]

    def generate(enabled: tuple[bool, bool, bool]) -> list[RequestOutput]:
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=length,
                ignore_eos=True,
                extra_args=None if args.native else {"pllm_enabled": active},
            )
            for length, active in zip(lengths, enabled, strict=True)
        ]
        return llm.generate(prompts, params, use_tqdm=False)

    def tokens(outputs: list[RequestOutput]) -> list[list[int]]:
        return [list(output.outputs[0].token_ids) for output in outputs]

    off = (False, False, False)
    baseline = tokens(generate(off))
    if [len(row) for row in baseline] != lengths:
        raise RuntimeError("incomplete baseline generation")
    result: dict[str, object] = {"model": args.model, "native": args.native, "baseline": baseline}
    if not args.native:
        # Row 0 retires early. The remaining enabled row must follow any compaction.
        mixed = generate((True, True, False))
        actual = tokens(mixed)
        expected: list[list[int]] = []
        for row in (0, 1):
            prompt = mixed[row].prompt_token_ids
            if not prompt or len(prompt) < 2 or prompt[-2] == prompt[-1]:
                raise RuntimeError("the probe needs two distinct final prompt tokens")
            expected.append([prompt[-2 + (step % 2)] for step in range(lengths[row])])
        if actual[:2] != expected or actual[2] != baseline[2] or actual[:2] == baseline[:2]:
            raise RuntimeError(f"unexpected steering: {actual=}, {expected=}, {baseline=}")
        if tokens(generate(off)) != baseline:
            raise RuntimeError("request state leaked into a later batch")
        result.update(mixed=actual, expected=expected, restored=True)
    print("PLLM_ASCEND_RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
