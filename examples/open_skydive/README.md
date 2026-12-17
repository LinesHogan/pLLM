# Open-Skydive

Open-Skydive runs five controlled serving experiments with a shared monotonic trace format. The CPU backend uses synthesized observations, a simulated decoder, and the compiled pLLM workload and route ledger. The vLLM backend sends images, audio, and video to Qwen2.5-Omni-3B. Every trace identifies its mode as `assisted` or `native-media`.

## Run the experiments

From the repository root, run a short CPU check with the project environment active.

```bash
python -m examples.open_skydive.benchmark --backend cpu --experiment all --seeds 2 --output-dir /tmp/skydive
python -m examples.open_skydive.server --backend cpu --probe-weights /tmp/skydive/probe.safetensors
```

Open <http://127.0.0.1:8000>. Select an experiment and hover over the bars to inspect measured timings. The time axis fits short traces and shows up to ten seconds. Select **10 s window** for a fixed scale. In Exp 5, select **Barge-In** during the live trial to stop audio and revoke queued effects. The server injects an interruption after five seconds if the client remains idle. **Download Trace JSON** saves both the active arm and its reference.

For native execution, use the vLLM 0.35 environment and an available NVIDIA GPU 0.

```bash
python -m test.gpu.vllm_open_skydive_smoke
python -m examples.open_skydive.benchmark --backend vllm --experiment all --output-dir /tmp/skydive-native
python -m examples.open_skydive.server --backend vllm --probe-weights /tmp/skydive-native/probe.safetensors
```

The CLI accepts `--experiment 1` through `5` or `all`. It defaults to four CPU seeds or twelve vLLM seeds. Use `--seeds 100` for longer paired runs. Each run produces a JSON trace per seed and experiment, plus `summary.json` and `summary.md`. Exp 5 also writes a calibration trace and the frozen head. Use a separate output directory per backend because the hidden widths differ.

## What to inspect

| Experiment | Comparison | Evidence |
| --- | --- | --- |
| 1 | Full images, confirmed deltas, fresh-route control and native two-frame clips | KV sawtooth, observed route steps, visual positions and KV positions per media second |
| 2 | Full or delta input with serial or pipelined preparation | Payload hashes, step times, measured preparation and advance intersections |
| 3 | Serial, independent and dependent planning during 0, 150, 300 or 500 ms of rendering | Plan validity, verification success, hiding efficiency and the predicted knee at the measured planning time |
| 4 | Non-yielding, round-robin and slack scheduling with quanta of 2, 4, 8 or 16 tokens | Urgent observation age, background throughput, fairness and Pareto points |
| 5 | Held-out six-way control, interrupted trial and paired speculation costs | Local stop versus cancellation drain, parent continuation, break-even sweep and 10,000 fault schedules |

## Reading the results

- Exp 1 consumes consecutive half-second 16 kHz windows spanning 30 seconds of images and 15 seconds of video. Native CLI runs pace these windows on the wall clock. CPU and profiler runs replay the same media at processing speed. The actor rebases before crossing 75% of the context budget. A reset always carries a full visual anchor.
- CPU visual positions are patch estimates. Native visual positions come from the rendered image and video placeholders. Audio is a separate waveform. The native prompt contains no interpreted voice answer. Color grounding and authorization still use the sandbox's independent checks.
- Timings measure host wall time around engine operations, including scheduling and transport. CPU timings cannot establish GPU speedups. The VRAM gate samples NVIDIA process records for the current PID and descendants on GPU 0. Samples above 13 GiB fail the run. Sampling can miss peaks between readings.
- Exp 3 uses the generated region order to search the revealed panel. Missing regions are inspected last and invalid plans remain visible. Hiding efficiency divides paired savings by the smaller of the requested delay and measured generation time. It is undefined at zero delay.
- Exp 5 exports the pre-write `h - ema` and route counter, splits whole trajectories, fits temperature only on calibration rows and loads the frozen weights before evaluation. The browser plays synthetic 16 kHz PCM in chunks. The local stop metric covers the server's epoch fence, gate and playback queue. Network and physical speaker latency are separate.
- The speculation sweep measures ten paired hits and ten paired misses per seed, with sufficient lead for a complete draft. It mixes the observed costs at each hit fraction and includes two common follow-up units. A positive denominator gives a threshold of `(L + H) / (B + L)`. Negative observed savings and thresholds outside the probability range are retained.
