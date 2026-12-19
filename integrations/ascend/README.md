# Experimental vLLM-Ascend V1 integration

The experimental bridge, including the sampler math in `logits_program.py`, runs from this source checkout and is not part of the pLLM wheel. The opt-in V1 processor and smoke test are independent of `pllm.make_llm`. The target environment is

- Python 3.11, PyTorch and `torch_npu` 2.10.0
- CANN 9.0.0
- vLLM 0.22.1 V1 and `vllm-ascend` 0.22.1rc1
- Ascend 910B3

The runtime above is **outside pLLM's declared PyTorch and vLLM support ranges**. Use a dedicated Ascend environment. Do not install or upgrade its dependencies in a CUDA environment.

## Build and smoke check

Start in the repository root with CANN initialized and the above stack, Rust, maturin, cattrs and cloudpickle installed. Use a fresh target directory to keep the existing runtime intact. Run from outside the checkout so Python finds the compiled `_core` extension in the wheel.

```bash
set -e
checkout=$PWD
run=$(mktemp -d)
export TMPDIR="$run"
maturin build --release --locked --interpreter "$(command -v python)" --out "$run/wheels"
python -m pip install --no-deps --target "$run/runtime" "$run"/wheels/pllm-*.whl
cd "$run"
export PYTHONPATH="$run/runtime:$checkout${PYTHONPATH:+:$PYTHONPATH}"
# Set these to one allocated, idle NPU and an existing local model directory.
export ASCEND_RT_VISIBLE_DEVICES="${CARD_ID:?set CARD_ID}"
python -m integrations.ascend.smoke "${MODEL_DIR:?set MODEL_DIR}" --native
python -m integrations.ascend.smoke "$MODEL_DIR"
```

The smoke test uses Qwen2.5-0.5B-Instruct prompts. Compare `baseline` in both `PLLM_ASCEND_RESULT` records. The first process runs without the processor. The second checks two enabled requests against an exact token sequence, a third bypassed request against its baseline, and a later batch with all additions disabled.

`extra_args={"pllm_enabled": False}` bypasses the addition for a request. The integration rejects installed `vllm.logits_processors` plugins and user-configured additional processors because they may change the logits seen by pLLM.

## Deliberate limits

- Synchronous V1 scheduling; no speculative decoding, pipeline or data parallelism.
- TP=1 or 2 for stateless sampler workloads only; gathered full-vocabulary logits required.
- This bridge supports only unmasked `@pllm.add_logits` using `pllm.layer_logits((-1,))` and/or `pllm.input_tokens(...)`.
- Text prompts must fit in one prefill step. Enabled requests reject logprobs, masks, logit biases, minimum token counts and thinking budgets.
- This PR does not add model hooks, intermediate-layer reads, request state, online training, TTT, graph capture, or multi-device state.
- A successful smoke run establishes basic execution on the tested configuration only; it does not establish throughput gains, task-quality gains, full pLLM parity or support for other model families and runtime versions.

The sampler implementation has no runtime vLLM or `torch_npu` import; the vLLM adapter and smoke test live in this same integration directory.
