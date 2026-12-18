# Open-Skydive Aim-Lab · Real-Time Multimodal Hero App on pLLM

An interactive, browser-based CS / Aim-Lab target-tracking arena driven by a real Computer-Use Vision-Language Model running inside pLLM — no mock backend, no ground-truth coordinate cheating.

## What Happens When You Open It

1. **Real-Time Target Tracking & Camera Panning**: colored targets (**RED**, **BLUE**, **GREEN**, **YELLOW**) spawn and drift across a 1400×840 panoramic world viewed through a 560×420 camera viewport. The VLM receives only raw viewport pixels, outputs exact `(x, y)` click coordinates to snipe the active color, and pans the camera when the requested color is off-screen.
2. **Interrupt Mid-Shot (CoW Speculative Trial + Sub-ms Gate)**: drag the arena with your mouse (or press `WASD`) to pan the camera away, or hit keys `1–4` / type *"Switch to blue"* / *"改点绿点"* **while the AI is mid-aiming**. The local action epoch gate blocks the stale shot in **< 0.01 ms** (`Stale Blocked` increments) and `trial.cancel()` discards the in-flight CoW branch without polluting parent KV or route state.
3. **Endless Play via Hole-Free KV Compaction & Rebase**: as frames stream continuously, `seq.compact()` automatically drops expired hit frames and reclaims physical KV blocks live (`free_kv_blocks` rises, `kv_pos < stream_pos`), followed by seamless `seq.rebase(preserve_route_state=True)` preserving per-route `RequestState`.
4. **Zero-Extra-Forward `@pllm.decision` Control Probe**: per-route EMA baseline + linear probe head streaming 4-channel control scores (`acquire`, `fire`, `pan`, `recenter`) on every frame prefill alongside a live SVG CPU∥GPU execution waterfall.

## Quickstart

Verify the declarative workload on CPU (no GPU required):

```bash
python -m examples.open_skydive.server --check-only --model Qwen/Qwen2.5-0.5B-Instruct
```

Launch with a 2026 compact Computer-Use grounding model (`Tongyi-MAI/MAI-UI-2B`, 4.27 GB, default; also supports `ByteDance-Seed/UI-TARS-2B-SFT`, vLLM 0.35 recommended):

```bash
# If your host CUDA toolkit is older than 12.8 and FlashInfer sampler JIT fails, add VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_USE_FLASHINFER_SAMPLER=0 python -m examples.open_skydive.server \
  --model Tongyi-MAI/MAI-UI-2B \
  --port 8765
```

Open **http://127.0.0.1:8765** in your browser — AI aiming starts immediately. Drag the arena, press `1–4` to switch target colors, click **Hunt Off-Screen**, or `Shift+Click` to spawn new targets.
