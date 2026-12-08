# Why 32 Thread Blocks Beat 9,600—and Skipping 23% of Tokens Saves Zero Time: Bandwidth and SM Quotas in Continuous Batching

> **TL;DR**: Two optimization habits learned from single-kernel micro-benchmarks both invert inside a dual-stream continuous batching engine: "launch thousands of CTAs to hide memory latency" and "let easy tokens exit early to save proportional runtime." Because CUDA's top-level block scheduler assigns SM residency non-preemptively, flooding a side stream with slow-PCIe gather blocks monopolizes every SM slot and starves main-stream GEMMs. Inside the chip, short-context decode is pinned by whole-layer VRAM weight streaming, so skipping layers on a subset of a batch saves zero weight reads while adding compaction overhead. Co-scheduled inference optimizations must budget global hardware quotas rather than per-token FLOPs: cap external-I/O persistent grids at the minimum SM quota needed to saturate link bandwidth (`SMs // 4`), and reserve per-token layer skipping for compute-bound large batches or ultra-long-context regimes where KV reads exceed layer weights.

Tuning single-request (`Batch Size = 1`) research scripts builds two reflexes so ingrained that most engineers—and almost any Coding Agent—reach for them automatically. When memory latency is high, launch a massive grid of thread blocks (CTAs) so warp switching hides the stall. When easy tokens like `.` or `the` stabilize their hidden representation by layer 16, skip the next few layers (Early Exit) to pocket a proportional speedup.

Move both unmodified implementations into a continuous batching engine serving dozens or hundreds of concurrent sequences, however, and the timers invert:

1. Prefetching rows from a host lookup table on a side `CUDA Stream` with **9,600 thread blocks** degrades dual-stream overlap into near-serial execution (**`6.19 ms`** concurrent vs. `6.26 ms` serial sum, hiding just `0.07 ms`). Cutting the launch grid down to **32 persistent thread blocks** drops concurrent runtime to **`4.00 ms`**, hiding over **93%** of the cross-bus transfer.
2. Running zero-sync on-device early exit so **23% of decode tokens skip four layers** saves zero milliseconds. End-to-end throughput dips slightly from **99%** to **98%** of the native `CUDA Graph` baseline.

One reversal happens off-chip across a `~24 GB/s` `PCIe 4.0 x16` link, and the other happens on-chip across a `~1,000 GB/s` local VRAM weight bus. Yet both expose the same modeling blind spot: **on a shared continuous batching pipeline, step latency is not governed by how much arithmetic a single row skips.** What actually locks down runtime is which kernel holds the GPU's 128 non-preemptive SM residency slots, and whether 466 MB per-layer weight reads can truly be eliminated.

![Shared hardware quotas in one concurrent decode step: 24 GB/s PCIe 4.0 link, 128 non-preemptive GPU SMs, and 1,000 GB/s VRAM weight bus](../assets/03-quota-map.svg)

---

## 1. Cross-PCIe Side-Stream Prefetch: Why Do 32 Thread Blocks Beat 9,600?

External memory modules such as N-gram priors or Engram carry static lookup tables hundreds of megabytes wide—around **594 MiB** for a vocabulary-width BF16 table. Keeping that read-only table in pinned host RAM preserves GPU VRAM for `KV Cache`. Because row indices depend only on token IDs sampled at the end of the previous decode step rather than current-step hidden states, a side `CUDA Stream` only needs to pull 128 rows at step start. That transfer is roughly **37 MiB** (about `1.6 ms` at `24 GB/s`), which ought to hide behind a multi-millisecond backbone forward pass.

### 1.1 Why can't we use zero-SM hardware DMA (`cudaMemcpyAsync`)?

When the goal is moving data across PCIe without disturbing Tensor Core math on the main stream, the natural first choice is the GPU's dedicated DMA copy engine (`cudaMemcpyAsync`). It consumes zero SMs and handles deterministic whole-layer weight offloading cleanly.

Every `cudaMemcpyAsync` variant, however, enforces one hard prerequisite: **source host memory addresses must be computed on the CPU and passed to the driver as host arguments.** Inside an autoregressive decode loop, the newly sampled token IDs and hashed 128 row indices reside in GPU VRAM. Copying 128 indices back to the CPU (`D2H`) just to assemble host DMA pointers inserts a blocking host synchronization at the start of every step. That stalls asynchronous CPU-ahead-of-GPU launch pipelining and breaks static `CUDA Graph` capture.

With hardware DMA ruled out, the zero-sync path is **Unified Virtual Addressing (UVA) zero-copy loads** over pinned host memory. We lock the `594 MiB` host table in physical RAM, map it into unified virtual address space, and let a Triton kernel running on GPU SMs read row indices straight from VRAM and issue fine-grained loads across PCIe.

### 1.2 What happens when 9,600 thread blocks flood the SMs?

Once a Triton kernel issues those cross-PCIe loads, we have to choose its launch grid. Standard single-kernel GPU practice (`naive_rows`) slices each row into `75` coalesced `4 KiB` column tiles across `128` rows. That launches `128 × 75 = 9,600` CTAs so warp switching hides long PCIe latency.

In the comparison kernel (`bounded_rows`), every pointer offset and load instruction stays unchanged. Only the launch grid is capped at **32 persistent CTAs** (`SMs // 4` on a 128-SM GPU) that stride across tiles in a loop:

```python
@triton.jit
def bounded_rows(src, rows, out, count: int, width: tl.constexpr, block: tl.constexpr):
    tiles = tl.cdiv(width, block)
    # Pin grid at SMs // 4; 32 persistent CTAs saturate PCIe while leaving 96 SMs for GEMMs
    for tile in tl.range(tl.program_id(0), count * tiles, tl.num_programs(0)):
        row, col = tile // tiles, tile % tiles * block + tl.arange(0, block)
        idx = tl.load(rows + row).to(tl.int64)
        tl.store(out + row * width + col, tl.load(src + idx * width + col, col < width, 0), col < width)
```

Benchmarking each side-stream gather kernel concurrently against four `4096³` BF16 GEMMs on the main stream (**`3.88 ms`** solo) shows a sharp reversal:

- **`naive_rows` (9,600 CTAs)**: `2.38 ms` solo gather, **`6.19 ms` concurrent**. That is virtually identical to `2.38 + 3.88 = 6.26 ms` serial execution, hiding only `0.07 ms`.
- **`bounded_rows` (32 persistent CTAs)**: `1.64 ms` solo gather, **`4.00 ms` concurrent**. It adds only `0.12 ms` above solo GEMM runtime, hiding over **93%** of the cross-PCIe transfer behind the forward pass.

Why did launching 300× more blocks ruin concurrency? Because a GPU has two scheduling layers with opposite preemption behavior:

1. **Per-SM warp schedulers** switch ready warps every cycle at zero overhead—but only among thread blocks that already hold a **residency slot** on that SM.
2. **CUDA's chip-wide CTA (block) scheduler is non-preemptive**: once a CTA is placed on an SM, it occupies its residency slot until every warp in that block finishes and exits.

Submitting `9,600` gather CTAs on the side stream causes the block scheduler to pack all `128` SMs with UVA load blocks waiting on a `24 GB/s` PCIe link. Tensor Cores on every SM sit idle, while main-stream `4096³` GEMM blocks wait in the launch queue until gather blocks drain. Capping the sidecar grid at `32` persistent CTAs (`SMs // 4`) keeps enough outstanding read transactions in flight to saturate `24 GB/s` PCIe. That leaves **96 SMs** (`75%` of the chip) open from `t = 0` for main-stream Tensor Core GEMMs, allowing two complementary hardware bottlenecks to overlap genuinely.

![Non-preemptive 128-SM residency and dual-stream overlap: 9,600 CTAs fill all 128 SMs and stall GEMMs to 6.19 ms, whereas 32 persistent CTAs leave 96 SMs free to finish concurrently in 4.00 ms](../assets/03-sm-quota.gif)

### 1.3 When does host-pinned prefetching stop hiding behind the forward pass?

Enforcing an `SMs // 4` quota stops the side stream from starving main-stream compute, yet it cannot compress the physical wire time of a `24 GB/s` PCIe bus. Host-pinned prefetching stays off the critical path only when two workload bounds hold together:

1. **Upfront dependency decoupling**: The table lookup must depend strictly on previous-step token IDs—never on mid-layer `hidden` states—so the side stream can launch at `t = 0` alongside layer 0.
2. **Forward-pass time budget**:
   $$\frac{\text{Bytes}_{\text{step}}}{B_{\text{PCIe}}} < T_{\text{forward}}$$

At `37 MiB / 24 GB/s ≈ 1.6 ms`, a 7B or 13B forward pass (`4–20 ms`) covers the transfer easily. Drop down to a **`0.5B`** model whose full forward pass finishes in roughly **`3 ms`**, or scale concurrent `Batch Size` until per-step gather bytes exceed $B_{\text{PCIe}} \times T_{\text{forward}}$, and the unhidden PCIe milliseconds surface directly on end-to-end step latency. At that point, you have to make an explicit choice between GPU VRAM capacity and decode throughput.

---

## 2. In-Chip Early Exit: Why Does Skipping 4 Layers on 23% of Tokens Save Zero Milliseconds?

Once off-chip I/O is confined to its SM quota, the natural next target is on-chip compute. If easy tokens settle their hidden representations early, shouldn't letting them skip intermediate Transformer layers trim the main stream itself?

### 2.1 Zero-sync in-graph early exit: 23% skip dips to 98%, 100% skip jumps to 112%

To rule out Python dispatch or `D2H` sync overhead as confounding factors, we wired a purely on-device early-exit branch after layer 15 of a **28-layer 7B BF16 model** (`Batch Size = 32` concurrent decode sequences). Tokens whose hidden-state cosine similarity has stabilized bypass **layers 16–19** (four layers). The branch runs completely inside static `CUDA Graph` conditional `IF` nodes backed by power-of-two compaction buckets. On-device `argsort` packs remaining active rows into a contiguous mini-batch for the GEMMs, while skipped rows compute only K/V projections (~**7%** of a layer's FLOPs) so later decode steps never attend to uninitialized `KV Cache` holes.

With zero host synchronizations throughout, measured throughput across three cosine thresholds relative to an unbranched native `CUDA Graph` baseline is stark:

- **Never skip (`0%` of tokens skip)**: **99%** of native throughput (~1% similarity-check overhead).
- **Threshold `0.85` (~`23%` of tokens, or ~8 of 32 rows, skip layers 16–19)**: throughput dips to **98%**.
- **Extreme threshold (`100%` of the batch, all 32 rows, skip together)**: throughput jumps to **112%**.

### 2.2 The 466 MB weight-streaming roofline: when does per-token skipping actually pay off?

Compaction shrank the active matrix entering layers 16–19 by nearly a quarter (`32 → 24` rows) without a single CPU sync. Why did throughput lose a percentage point at 23% skip and only speed up when all 32 rows skipped together?

Counting VRAM weight traffic per layer answers the puzzle directly. A BF16 7B checkpoint totals roughly **15 GiB**; excluding input/output embeddings, **each of the 28 Transformer layers holds ~466 MB of weight matrices** (**`1.86 GB`** across four layers). During `Batch Size = 32` autoregressive decode, each request feeds 1 token, turning every linear projection into a skinny GEMM ($M = 32$ rows by multi-thousand columns). Its arithmetic intensity sits around `32 FLOPs/Byte`—far below the `150–300 FLOPs/Byte` compute ridge point of modern GPU Tensor Cores. Short-context decode runtime is therefore pinned by **streaming 466 MB of weights per layer from local VRAM (`~1,000 GB/s`) into registers**:

- **Partial early exit (24/32 active rows)**: As long as even **1 row** in the batch enters layers 16–19, SMs must still stream **100% of all four layers' weights** (`4 × 466 MB ≈ 1.86 GB`). VRAM weight traffic stays unchanged while the step pays extra `argsort` gather/scatter and `7%` KV-projection overhead, nudging throughput from `99%` down to `98%`.
- **Full-batch skip (0/32 active rows)**: Only when active row count hits `0` across the entire batch can the `CUDA Graph` conditional `IF` node short-circuit layers 16–19 altogether. That eliminates **`1.86 GB`** of VRAM weight reads (`14.3%` of the 28-layer stack) and delivers the **`112%`** throughput jump.

![Layers 16 to 19 weight reads across a 32-token batch: 0% skip streams 1.86 GB at 99% throughput, 23% skip still streams 1.86 GB plus argsort overhead at 98%, and 100% skip short-circuits 1.86 GB to reach 112%](../assets/03-weight-roofline.svg)

From this roofline balance, we can predict the exact two regimes where partial per-token skipping turns into a genuine wall-clock win without running blind parameter sweeps:

1. **Compute-bound large batches**: Once concurrent `Batch Size` scales into the hundreds and crosses the GPU's arithmetic-intensity ridge point, Tensor Core math overtakes weight streaming. Shrinking active row count $M$ then cuts GEMM execution cycles directly.
2. **Ultra-long context decode**: Once sequence lengths reach tens of thousands of tokens so per-batch `KV Cache` scans exceed the fixed `466 MB` layer weights, skipping attention over 23% of rows trims the dominant VRAM traffic term.

### 2.3 Why fluent prose is not an accuracy check: distribution drift under Teacher Forcing

Benchmarking early exit also surfaced an evaluation trap common in approximate-inference work: **eyeballing generated sentences for fluency can completely miss severe output-distribution degradation.**

We ran layer 16–19 skipping on an off-the-shelf 7B checkpoint that had never been trained with layer dropout. Even when **100% of tokens skipped all four layers**, free-running autoregressive generations remained grammatical, coherent English paragraphs. High-frequency function words and local syntax constraints often remain near the top of the logits after moderate hidden-state perturbations. Once autoregressive sampling picks a safe word, self-conditioning steers subsequent steps along high-probability phrasing that hides the underlying drift.

Switching to **Teacher Forcing**—feeding identical ground-truth prefixes into both the layer-skipping model and the unmodified reference model to compare full next-token probability distributions position by position—exposes the silent divergence immediately:

- At threshold `0.85` (**~23% token skip** across layers 16–19), mean KL divergence has already drifted to **`0.131`**.
- At **100% token skip**, mean KL divergence climbs to **`0.868`** with a Total Variation Distance of **`0.25`**. Behind fluent surface text, a full quarter of the probability mass has shifted onto different tokens.

---

## 3. Quota Summary and Payoff Boundaries

Putting off-chip PCIe prefetching beside on-chip early exit reduces both counter-intuitive inversions to one shared-quota checklist:

| Optimization | Single-Request Reflex | Continuous Batching Result | Governing Shared Quota | When It Actually Wins |
| --- | --- | --- | --- | --- |
| **Cross-PCIe UVA Gather** (`37 MiB/step`) | Launch `9,600` CTAs so warp switching hides latency | `6.19 ms` concurrent (near-serial `6.26 ms`) | **128 non-preemptive SM residency slots** | Cap persistent grid at `SMs // 4` (`32` CTAs → **`4.00 ms`**) with $\text{Bytes}_{\text{step}} / B_{\text{PCIe}} < T_{\text{forward}}$ |
| **Per-Token Early Exit** (skip layers `16–19`) | Skipping `23%` of tokens saves ~1/4 of layer time | `23%` skip runs at **`98%`** speed (`99%` at `0%` skip; `112%` at `100%` skip) | **`466 MB/layer` whole-layer VRAM weight bus** | Full-batch skip (`active == 0`), compute-bound large `Batch Size`, or ultra-long-context KV dominance |

Before porting a solo-script kernel trick into a continuous batching engine, taking two minutes to check global hardware quotas beats jumping straight into kernel code. Whenever an optimization trims surplus FLOPs while monopolizing non-preemptive SM slots or streaming the exact same layer weights, the extra scheduling and compaction bookkeeping rarely pays for itself.

---

### Codebase Map

Both quota mechanisms and the teacher-forced distribution checker ship inside [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`pllm`):

- **Bounded `SMs // 4` persistent UVA zero-copy gathers & static per-step PCIe byte diagnostics**: `pllm.explain`
- **In-graph conditional `IF` power-of-two compaction buckets & Teacher Forcing KL/TVD verification**: `pllm.testing.check_distribution`
