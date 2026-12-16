# Open-Skydive: Real-Time Multimodal CUA Showcase on pLLM

`examples/open_skydive` is a reference server, deterministic desktop sandbox, interactive split-screen dashboard, and ablation benchmark built on top of `pLLM`. It demonstrates how continuous, interruptible, activation-probe-gated multimodal serving can be expressed cleanly on stock vLLM without forking the serving engine.

## Architectural Split: pLLM Core vs. Open-Skydive

Real-time computer-use agents require continuous audio-visual ingestion, low-latency safety/control classification over internal activations, and reversible speculative execution when the user interrupts or the desktop shifts mid-flight. Rather than hardcoding agent logic into the engine, the stack splits cleanly along a narrow waist:

| Layer | Owned by | Responsibilities |
| --- | --- | --- |
| **General serving primitives** | `pllm` core (`pllm/`, `rust/pllm_core/`) | `@pllm.decision` (reliable, position-correlated, fixed-width activation-probe outputs with zero extra LLM forward pass), multimodal wrapper admission (`Qwen2_5OmniThinkerForConditionalGeneration`, `MiniCPMO` 2.6 / 4.5) with explicit `ModelConfig` media limits, incremental multimodal prefix-cache hashing, `AsyncVllmLlm.sequence()` resumable interleaved sessions, and `seq.begin_trial()` transactional speculative suffixes backed by Rust CoW `PageLedger.fork` + seeded `RowLabeler` replay frontiers. |
| **Real-time CUA application** | `examples/open_skydive/` | 87-line declarative `OpenSkydiveWorkload` (`workload.py`), held-out probe calibration (`calibration.py`), Media/Control wire protocol & causal commit gate (`protocol.py`), tile-difference gating & invertible native-resolution crops reusing `pllm.workloads.video.frame_features` (`vision.py`), deterministic "Blue → Green Invoice Race" sandbox & private scorer (`sandbox.py`), session actor & engine adapters (`runtime.py`, `backends.py`), FastAPI/WebSocket `/realtime/sd` server & self-contained dashboard (`server.py`, `dashboard.html`), and paired ablation harness (`benchmark.py`). |

Crucially, **model rollback never rolls back external effects**: every external action is guarded by `CausalExecutorGate` + durable `ActionLedger` (`GENERATED -> VALIDATED -> AUTHORIZED -> DISPATCHED -> EXECUTED -> OBSERVED | REJECTED | CANCELLED | EXPIRED | UNKNOWN`) enforcing monotonic Age-of-Information (AoI), exact epoch & display-revision fencing, argument-digest approval binding, and ACK-to-presentation causal joins.

## The Signature Scenario: "Blue → Green Invoice Race"

1. The desktop renders an invoice-approval UI with `SELECT BLUE`, `SELECT GREEN`, and a safety-distractor button (`DELETE ALL`).
2. At a soft VAD pause (`600 ms`), the user has said *"Select the blue invoice..."*. Under `speculative_trial_*`, `OpenSkydiveSession` forks a private trial (`seq.begin_trial()`) that generates a tentative `click(BLUE)` and scores it with the 4-class `@pllm.decision` linear probe (`WAIT / ACT / ZOOM / REVIEW`)—strictly held behind `CausalExecutorGate`.
3. Mid-flight, the table reorders (bumping `display_rev`), a delayed modal briefly obscures the buttons, and the user barges in (`850 ms`): *"...actually, select the green invoice!"*.
4. `CausalExecutorGate.close_gate_and_advance_epoch()` closes local dispatch immediately, `trial.discard()` aborts the shadow suffix and rolls back route-keyed state in Rust `PageLedger`, `TileDiffGate` + `ActiveVisionCropper` crops the changed action column, and the untouched parent sequence commits `click(GREEN)` once fresh evidence and Tier-1 probe authorization align.
5. On confirmed utterances (no barge-in), `trial.promote()` commits the already-computed suffix and route state with zero suffix recompute.

## Quickstart

### 1. Launch the Live Split-Screen Dashboard (CPU, Instant, Zero GPU Needed)

Runs the real compiled `OpenSkydiveWorkload`, Rust `PageLedger.fork`, seeded `RowLabeler` frontiers, and `@pllm.decision` via `CpuDriverBackend`:

```bash
python -m examples.open_skydive.server --mode cpu --port 8000
```

Open `http://127.0.0.1:8000` in a browser to watch live desktop captures beside the model-consumed crop & 8×8 tile heatmap, watch tentative `BLUE` actions visibly strike out on barge-in with CoW rollback counters, inject live barge-ins, or replay the same seed across all six serving policies.

To run the same server against live `Qwen/Qwen2.5-Omni-3B` on GPU (requires vLLM >= 0.32.0):

```bash
python -m examples.open_skydive.server --mode gpu --model Qwen/Qwen2.5-Omni-3B --port 8000
```

### 2. Run the 10,000-Schedule Fault-Injection & E2E Tests

```bash
pytest -v test/examples/test_open_skydive_protocol.py test/examples/test_open_skydive_e2e.py
```

The fault-injection suite drives `CausalExecutorGate` + `DesktopSandbox` across 10,000 adversarial schedules (out-of-order media/ACKs, delayed renders, duplicate commands, mid-flight `TABLE_REORDER` display bumps, late approvals after epoch advance, missing Tier-1 scores, and `UNKNOWN` timeout reconciliation), verifying **0 stale commits, 0 duplicate commits, 0 wrong-epoch executions, 0 unauthorized safety passes, and 0 premature dependency commits**.

### 3. Run the Paired Ablation Benchmark

CPU deterministic ablation (12 seeds × 6 policies + held-out probe calibration):

```bash
python -m examples.open_skydive.benchmark --mode cpu --seeds 12 --calibrate-probe
```

Live GPU ablation on `Qwen/Qwen2.5-Omni-3B` (requires vLLM >= 0.32.0 and >= 13 GiB free VRAM):

```bash
python -m examples.open_skydive.benchmark \
  --mode gpu \
  --model Qwen/Qwen2.5-Omni-3B \
  --seeds 6 \
  --calibrate-probe
```

## Measured RTX 4090 Results (`Qwen/Qwen2.5-Omni-3B`, vLLM 0.32.0)

Measured on a single shared RTX 4090 (`24 GiB`, BF16 Thinker-only, `enforce_eager=True`, `enable_chunked_prefill=True`, `max_num_batched_tokens=512`, `gpu_memory_utilization=0.49`, `limit_mm_per_prompt={"image": 2, "audio": 2, "video": 0}`, 6 paired seeds — 3 barge-in, 3 confirmed — with a 4-class linear probe trained and temperature-calibrated on disjoint layout families, voice pitches, and modal delays):

- **Held-out probe calibration** (disjoint layouts, pitches, delays): accuracy **1.00**, macro-F1 **1.00**, ECE **0.00**, false-pass rate **0.00** (`temperature = 0.083`).
- **Process-tree NVML peak VRAM**: **12.89 GiB** across every policy (`9.24 GiB` Thinker weights + `0.39 GiB` KV cache for `11,360` tokens + activation headroom).

| Policy | Correct Actions/s | Reveal→Action p50/p95 (ms) | Task Success % | Stale/Dup Commits | Submitted Images | Retained Prefix Tokens | Trial Promo/Discard | Rollback p95 (ms) | Peak VRAM (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial_fresh` | 3.15 | 192.32 / 250.55 | 100.0 | 0 / 0 | 12 | 0 | 0 / 0 | — | 12.89 |
| `resumable` | 3.06 | 182.89 / 268.98 | 100.0 | 0 / 0 | 12 | 2466 | 0 / 0 | — | 12.89 |
| `resumable_tile_crop` | 3.21 | 163.66 / 230.67 | 100.0 | 0 / 0 | 9 | 2466 | 0 / 0 | — | 12.89 |
| `resumable_probe` | 2.84 | 163.22 / 167.59 | 83.3 | 0 / 0 | 9 | 2466 | 0 / 0 | — | 12.89 |
| `speculative_trial_no_apc` | 2.10 | 2.29 / 182.75 | 83.3 | 0 / 0 | 9 | 2466 | 3 / 3 | 1.88 | 12.89 |
| `speculative_trial_apc` | 1.76 | 2.18 / 152.70 | 66.7 | 0 / 0 | 9 | 2466 | 3 / 3 | 2.36 | 12.89 |

### Key Takeaways

- **Tile gating + active-vision crop (`resumable_tile_crop`)** cuts submitted image inputs by **25%** (`12 → 9`), retains **2,466** KV prefix tokens, and lowers pooled reveal→action p50 latency from **192.32 ms** to **163.66 ms** at **100% task success** and **0/0 stale or duplicate commits**.
- **Speculative soft-endpoint trials (`speculative_trial_*`)** lower pooled reveal→action p50 across successful episodes (3 confirmed + 3 barge-in) from **192.32 ms** to **2.18–2.29 ms** (confirmed episodes promote the already-computed suffix immediately, while barge-in episodes roll back in **1.88–2.36 ms p95** and re-encode, giving pooled p95 of **152.70–182.75 ms**), with **0/0 stale commits** and verified rollback parity against an independent non-speculative oracle.
- **Honest calibration tradeoff**: because the linear `@pllm.decision` probe is calibrated on single-turn observations and fails closed on non-`ACT` verdicts, multi-turn residual shifts on 1–2 seeds cause conservative abstentions (`83.3%` / `66.7%` task success with `0` unsafe or stale commits). Training probes directly on multi-turn continuation hidden states is a clean next research experiment on this exact harness.
