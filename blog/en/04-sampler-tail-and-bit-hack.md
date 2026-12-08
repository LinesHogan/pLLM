# Bandwidth Accounting at the Decode Tail—and a 5-Line IEEE 754 Order-Preserving Bit Trick

> **TL;DR**: Autoregressive decoding ends in an HBM-bandwidth bottleneck over the vocabulary projection. Rescoring logits or running multi-pass radix sorts across all 152,064 columns re-streams 1.1 GB of weights and sweeps a 78 MB workspace repeatedly—spending over 99.99% of that traffic on candidates already killed by `top-p` / `min-p` filtering. Because filtered rows average just 4.83 surviving tokens, compacting survivors in one scan and gathering only their `lm_head` rows (~35 KB) eliminates full-vocabulary passes. Pairing that gather with a 5-line branchless IEEE 754 `float32`-to-`uint32` bijection packs `(logit_desc, token_id_asc)` into a single `uint64` register or atomic reduction with zero extra HBM round-trips. This holds whenever an unsharded, non-block-quantized `lm_head` sits on the local GPU and filtering keeps $K \ll V$—with `K = 4096` scratchpad sizing and single-winner short-circuiting to clear `continuous batching` tail spikes—while `TP > 1` or block-packed quantized weights fall back to a single batch-concatenated GEMM.

Adding custom sampling guidance to the end of an LLM decode loop takes only one line of math. Suppose an online-trained predictor $g$ suppresses bland candidates in the trunk hidden state $h$. After `top-k` / `top-p` / `min-p` filtering trims the vocabulary, we rescore surviving candidates as $(1 + \beta) s_i - \beta g_i$ and draw the next token.

In a single-request research script, the "definition-style" PyTorch code writes itself. Project both $h$ and $g$ through `lm_head`, let the filter mask rejected columns to `-inf`, and call `torch.where`:

```python
scores = torch.where(torch.isfinite(s), (1.0 + beta) * s - beta * pred, s)
```

Drop those lines unchanged into a `continuous batching` serving engine, though, and the profiler trace flips expectations upside down. Twenty-plus Transformer layers have already finished, yet these last few vocabulary-level lines take more GPU time than `lm_head` itself.

---

## 1. Why Do Four Lines of Rescoring Run Slower Than `lm_head`?

Before touching any kernel code, count the bytes crossing the HBM bus at the end of a decode step. The slowdown becomes obvious immediately.

Take a 7B model serving `batch = 128` concurrent decode requests, with vocabulary size $V = 152{,}064$ and hidden width $H = 3{,}584$. Entering the vocabulary projection, hidden state `h` (`[128, 3584]`, `bfloat16`) takes less than `0.92 MB`. Computing `[128, 3584] × [3584, 152064]` barely exercises modern GPU Tensor Cores at `128` rows. Execution time is dominated by streaming **`1.1 GB`** of `bfloat16` `lm_head` weights out of HBM. Right after `lm_head`, the sampler's `float32` `[128, 152064]` workspace occupies another **`~78 MB`**.

![Decode-tail HBM traffic comparison between naive eager rescoring and fused survivor gather](../assets/04-decode-tail-funnel.svg)

Measured against that byte budget, the naive snippet pays two heavy tolls on the most congested stretch of the step. First, it streams the `1.1 GB` `lm_head` weight matrix a second time just for $g$. Second, eager PyTorch breaks `torch.where` into 7 unfused elementwise kernels (`isfinite`, cast, multiply, subtract, select, and companions). Those 7 kernels read and write the `78 MB` workspace 7 times, burning another `~1.1 GB` of HBM traffic.

That sharpens the optimization goal cleanly. At the bandwidth-bound decode tail, **trimming arithmetic FLOPs buys almost nothing—the goal is driving extra full-vocabulary HBM round-trips to zero**. Any arithmetic folded into registers during a mandatory memory pass is effectively free.

---

## 2. How Many Tokens Actually Survive Filtering? Inverting the Pipeline

Once a second `1.1 GB` weight stream and multi-pass full-vocabulary scans are off the table, flip the question around. **After `top-p = 0.95` (at temperature `0.8`) or `min-p` thresholding masks the vocabulary, how many of those `152,064` columns are still alive?**

Rather than guessing, we instrumented a live generation stream and counted finite columns across `652,000` decode rows. The distribution is starkly heavy-tailed: a typical decode row leaves an average of just **`4.83`** surviving tokens, with `99.997%` of all `152,064` columns already set to `-inf`. Even the highest-entropy row across all `652,000` steps peaks at **`2,785`** survivors—less than `1.84%` of the vocabulary.

![To-scale surviving candidate share across 152,064 vocabulary columns after top-p = 0.95 filtering](../assets/04-survivor-tail.svg)

Seeing `4.83` turns the execution order upside down. Only four or five candidates survive a typical decode step. Multiplying $g$ against all `152,064` columns just to throw away `99.997%` of the dot products is pure wasted bandwidth.

Inverting the pipeline eliminates that waste. Wait for upstream filtering to finish, then compact finite survivor scores and indices into a small fixed scratchpad during a single scan. Next, gather only those four or five rows from `lm_head`. Five rows of `bfloat16` weights total **`~35 KB`**—more than three orders of magnitude smaller than `1.1 GB`. Evaluate five dot products with $g$ in registers, and draw the Gumbel sample inside the same Triton kernel.

---

## 3. Packing Descending Floats and Ascending IDs into One Integer Comparison

Turning "compact survivors first, gather sparse rows second" into a single-pass Triton kernel immediately hits a low-level comparison constraint.

Whether the kernel tracks row maxima via register/atomic reductions or calls `tl.sort` to cap a high-entropy row at top-$K$, deterministic tie-breaking demands a two-field order. The rule is straightforward: **sort by `float32` `logit` descending first; when two tokens tie, break ties by `uint32` `token_id` ascending.**

The catch is that GPU register and atomic primitives (`tl.maximum`, `tl.sort`, integer `atomicMax`) accept only a **single scalar tensor**. There is no two-field comparator lambda like C++ `std::sort`. Splitting comparisons into multi-pass masks doubles register pressure and branch instructions. The cleanest escape hatch is packing `(float32 logit, uint32 token_id)` into one `uint64` unsigned integer, so hardware resolves both fields in a single `key_a > key_b` instruction.

### 3.1 What Breaks If We Reinterpret `float32` Bits Directly as `uint32`?

To place a 32-bit float into the upper half of an integer key, the simplest zero-cost attempt is reinterpreting its raw bits as `uint32` (`bitcast`). Does raw bitcasting preserve numerical order? Writing a few concrete numbers in hexadecimal answers the question immediately.

Start with `+1.0f` and `+2.0f`. An IEEE 754 `float32` packs three fields: a 1-bit sign `S` at bit 31, an 8-bit biased exponent (bias `127`) at bits `[30:23]`, and a 23-bit mantissa at bits `[22:0]`:

- `+1.0f` ($S = 0$, exponent `127`, mantissa `0`) has hex bits `0x3F800000`;
- `+2.0f` ($S = 0$, exponent `128`, mantissa `0`) has hex bits `0x40000000`.

Compared as unsigned integers, `0x3F800000 < 0x40000000`. **Wait: positive `float32` values already compare in the exact right order as `uint32`.** That is no accident. IEEE 754 placed the biased exponent above the mantissa specifically so non-negative floats from `+0.0f` (`0x00000000`) to `+inf` (`0x7F800000`) increase monotonically as unsigned integers.

The trouble starts with negative numbers—where unnormalized vocabulary logits routinely live. Test `-1.0f` and `-2.0f`. Because IEEE 754 uses **sign-magnitude** rather than two's complement, negating a float only sets bit 31 (`S = 1`) and leaves the lower 31 bits untouched:

- `-1.0f` has hex bits `0xBF800000`;
- `-2.0f` has hex bits `0xC0000000`.

Feed those two hex values to an unsigned `uint32` comparator, and two things break at once:

1. **Every negative float sits above every positive float**: because bit 31 is `1`, `-1.0f` (`0xBF800000`) compares larger than `+2.0f` (`0x40000000`).
2. **Negative floats compare backwards**: larger negative magnitude means a larger exponent in bits `[30:23]`. As a result, `-2.0f` (`0xC0000000`) looks *larger* than `-1.0f` (`0xBF800000`), pushing `-inf` all the way up to `0xFF800000` while `-0.0f` sits at `0x80000000`.

### 3.2 Unfolding the Real Line: The 5-Line Branchless Bit Bijection

Once you see both inversions on `-1.0f` and `-2.0f`, the fix reads straight off the bits. We need to lift non-negative floats into the upper half of `uint32`, drop negative floats into the lower half, and reverse the negative magnitude bits.

Splitting on the sign bit handles both halves in one bitwise op each:

1. **Canonicalize signed zero first**: `-0.0f` (`0x80000000`) and `+0.0f` (`0x00000000`) are equal in value but differ in bits. Merge them up front with `logits = tl.where(logits == 0, 0.0, logits)` so tied zero scores never split.
2. **Non-negative floats (`S = 0`) — set bit 31**: their internal order is already ascending, so `bits | 0x80000000` shifts `[+0.0f .. +inf]` into `[0x80000000 .. 0xFF800000]`. Under this shift, `+1.0f` maps to `0xBF800000` and `+2.0f` maps to `0xC0000000`.
3. **Negative floats (`S = 1`) — invert all 32 bits**: a single bitwise NOT **`~bits`** flips bit 31 from `1` to `0` (dropping negatives into the lower half) while reversing the lower 31 bits at the same time. Checking our test values: `-inf` (`0xFF800000`) becomes `0x007FFFFF`, `-2.0f` (`0xC0000000`) becomes `0x3FFFFFFF`, and `-1.0f` (`0xBF800000`) becomes `0x407FFFFF`. An unmerged `-0.0f` would land at `0x7FFFFFFF`, right below `+0.0f`.

Line up the transformed hex outputs and verify:

```text
0x007FFFFF (-inf) < 0x3FFFFFFF (-2.0f) < 0x407FFFFF (-1.0f) < 0x80000000 (+0.0f) < 0xBF800000 (+1.0f) < 0xC0000000 (+2.0f) < 0xFF800000 (+inf)
```

The entire real line from `-inf` to `+inf` now maps monotonically onto `[0x00000000 .. 0xFFFFFFFF]`. This branchless formula—`sign ? ~bits : (bits | 0x80000000)`—has deep roots in systems engineering. It powers floating-point radix sort (Michael Herf's 2001 `FloatFlip` and NVIDIA CUB's `RadixSort`) as well as memcomparable index keys in RocksDB and MySQL.

![IEEE 754 float32 sign, exponent, and mantissa bit flip mapping negative infinity through positive infinity monotonically onto uint32](../assets/04-ieee754-bitflip.gif)

### 3.3 Packing the `uint64` Key: Resolving Tie-Breaks and Masked Slots in One Instruction

A monotonic 32-bit `ordered` float settles primary descending score order. Resolving ascending `token_id` ties and rejected `-inf` columns in the same instruction only takes the lower 32 bits of a `uint64`.

Shift `ordered` into bits `[63:32]`, and pack `0xFFFFFFFF - token_id` into bits `[31:0]`. That flips "smaller token ID wins" into "larger unsigned difference wins." Map non-finite `-inf` slots directly to `0`. Since even the most negative finite float maps above `0x007FFFFF`, `0` always sorts dead last.

Decoding is equally symmetric. Bit 31 of `ordered` is `1` if and only if the original float was non-negative (`ordered ^ 0x80000000` restores it), and `0` if negative (`~ordered` restores it).

![Composite uint64 sort key upper and lower 32-bit register layout](../assets/04-uint64-key.svg)

Written as inline Triton helpers, encoding and decoding take 10 branchless lines total:

```python
@triton.jit
def _keys(logits: tl.tensor, tokens: tl.tensor, finite: tl.tensor) -> tl.tensor:
    logits = tl.where(logits == 0, 0.0, logits)
    bits = logits.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    return tl.where(finite, (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - tokens.to(tl.uint32)), 0)

@triton.jit
def _decode(keys: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    ordered = (keys >> 32).to(tl.uint32)
    bits = tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ~ordered)
    return bits.to(tl.float32, bitcast=True), (0xFFFFFFFF - keys.to(tl.uint32)).to(tl.int32)
```

---

## 4. After the Kernel Runs: Two Subtle Production Traps

Getting single-pass survivor compaction and `uint64` bit-key reductions running fast in a microbenchmark is only half the job. Across hundreds of thousands of `continuous batching` steps, two subtle issues hide completely from casual prompt checks and mean-latency averages.

### 4.1 Why Did Thousands of Identical Tokens Suddenly Diverge Mid-Sentence?

Checking a custom sampler kernel by reading a few generated paragraphs lets subtle numerical drift slip right past. Instead, lock the random seed and run the fused kernel side by side against the naive full-vocabulary reference across hundreds of thousands of tokens. Compare token by token, and stop on the first mismatch.

On our first parity run, several thousand tokens matched identically before an entire sentence suddenly branched off. Inspecting the candidate distribution on that diverging step explained why. Our fused kernel accumulated dot products in `float32` registers (as did the companion logit-bias kernel), whereas upstream's unquantized `lm_head` rounded its projection through `bfloat16` on the way to HBM.

Almost everywhere, that `1 ULP` difference is harmless. On that one step, however, a borderline candidate sat right on the `top-p = 0.95` cumulative probability cutoff. Skipping intermediate `bfloat16` rounding kept one extra token alive in the survivor pool, shifting the downstream Gumbel draw and rewriting every token that followed.

The fix is straightforward: add an explicit `.to(bf16).to(fp32)` at the end of the register dot product to match upstream's rounding staircase, and inline upstream's `gumbel_block_argmax` draw. Re-running parity across `300,000` generated tokens brought mismatches down to zero.

### 4.2 Why Did Growing the Scratchpad from `256` to `4096` Run Faster?

Section 2 measured an average of `4.83` survivors per row. Sizing the static per-row scratchpad `K` to `256` therefore looks fifty times larger than needed. Yet under realistic load, profiler traces showed periodic latency spikes every few dozen steps—and raising `K` to `4096` ran *faster* than `256`.

Inspecting the specific rows behind those spikes uncovered two phenomena that `batch` averages hide:

- **Batch straggler coupling**: All 128 requests in a `batch` execute concurrently in one kernel launch, so step time equals `max(row_0, ..., row_127)` rather than the mean. Even when 127 rows finish 5 dot products in microseconds, a single high-entropy row exceeding `256` survivors drops into the multi-pass `tl.sort` overflow path while 127 thread blocks wait. Spending `4 MiB` of scratch memory to set `K = 4096` (above the empirical `2,785` ceiling) buys out the multi-pass overflow branch completely.
- **The `0.12%` unmasked single-winner rows**: Another group of slow-path rows was not uncertain at all—the model was overwhelmingly confident. Its top-1 token had probability above `0.9999999`, clearing `top_p = 0.95` on its own. Upstream's filter took an early-exit shortcut and returned all `152,064` raw logits unmodified without writing a single `-inf`. Accumulating the softmax denominator `mass` during the scan and short-circuiting directly to one argmax dot product whenever zero `-inf` appear and `1.0 / mass >= top_p` removed those spikes completely.

Monitoring steady-state memory watermarks the same way also caught a PyTorch dispatcher trap. Wrapping a variable-batch Triton kernel with `torch.library.wrap_triton` and passing `tuple[Tensor, ...]` causes the dispatcher to cache the tensor tuple as a compile-time specialization key, pinning temporary tensors on every step. Registering `@torch.library.custom_op` with `list[Tensor]` treats them as normal runtime operands instead.

---

## 5. Applicability Boundaries and 20-Line Verification Script

Whether sparse survivor gather applies depends jointly on the post-filter candidate distribution and how `lm_head` weights are laid out in memory:

| Regime | Execution Path | HBM `lm_head` Weight Traffic | Boundary & Reason |
| --- | --- | --- | --- |
| Local unsharded `lm_head` (`TP = 1`, non-block-quantized) with `top-p` / `min-p` / `top-k` filtering ($K \ll V$) | **Fused survivor compaction + `uint64` bit-key + sparse row dot products** | `1.1 GB + ~35 KB` (`~1.00×`) | Thread blocks address individual `token_id` weight rows directly; sustains `96%+` of baseline throughput on 7B 128-way online training + guided sampling |
| Vocabulary-sharded tensor parallelism (`TP > 1`), block-packed quantized weights, or unfiltered full-vocab sampling ($K \approx V$) | **Batch-concatenated dense fallback** `lm_head(cat([h, g]))` | `1.1 GB` (single pass) | Local thread blocks cannot evaluate arbitrary vocabulary rows independently; concatenating `[h; g]` streams the `1.1 GB` matrix once |

Run these 20 standalone Python lines (no GPU required) to verify both halves of the trick. You can watch `-1.0f` vs `-2.0f` invert under raw `uint32` bitcasting, then check that the 5-line bit bijection packed into `uint64` matches reference `(-logit, token_id)` ordering across negatives, signed zeros, ties, and infinities:

```python
import struct

f2u = lambda x: struct.unpack("<I", struct.pack("<f", 0.0 if x == 0.0 else x))[0]
u2f = lambda u: struct.unpack("<f", struct.pack("<I", u))[0]

def pack_key(logit: float, token_id: int, finite: bool = True) -> int:
    if not finite:
        return 0
    b = f2u(logit)
    ordered = (~b & 0xFFFFFFFF) if (b & 0x80000000) else (b | 0x80000000)
    return (ordered << 32) | (0xFFFFFFFF - token_id)

samples = [(-2.0, 9), (-1.0, 3), (-0.0, 8), (0.0, 2), (1.5, 42), (1.5, 7), (float("inf"), 1)]
print("raw uint32 (-2.0 > -1.0?):", hex(f2u(-2.0)), ">", hex(f2u(-1.0)), f2u(-2.0) > f2u(-1.0))

by_u64 = [s for s in sorted(samples, key=lambda s: pack_key(s[0], s[1]), reverse=True)]
by_ref = [s for s in sorted(samples, key=lambda s: (-s[0], s[1]))]
assert by_u64 == by_ref, f"mismatch: {by_u64} != {by_ref}"
print("uint64 composite order :", by_u64)
```

At the bandwidth-bound decode tail, casual full-vocabulary broadcasts often cost more than the trunk projection itself. Measure how few candidates survive thresholding, then lean on the bit-level structure of IEEE 754 to pack multi-field comparisons into a single machine word. Most full-table passes never needed to touch HBM in the first place.

---

### Codebase Map

The decode-tail bandwidth fusion and `uint64` order-preserving key implementation live in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Guided sampling and vocabulary logit-bias decorator entry points**: `@pllm.guide_sampling`, `@pllm.add_logits`
