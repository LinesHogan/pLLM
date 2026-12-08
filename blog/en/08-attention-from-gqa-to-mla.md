# Why Reading 98% Less History Ran 5x Slower—and Broke on DeepSeek: Rethinking Custom Attention from Memory Layouts

> **TL;DR**: Custom attention breaks in production engines whenever it assumes unfolded `[B, H, L, D]` `Key`/`Value` tensors in VRAM. On GQA models, naive sliding-window calls break 7:1 KV-head packing and run 5.5× slower; permissive base-class `isinstance` checks also swallow sliding-window page eviction. On DeepSeek MLA models, `K` and `V` tables do not exist in paged cache at all, and decompressing them inflates decode HBM traffic by 64×. Hiding physical storage behind a unified attention capability fixes both sides. GQA keeps KV-head-packed grids and isolates evicting pools via exact variant `match`. MLA uses matrix associativity to absorb per-head projections into the length-`1` query and output, so `K` and `V` never materialize. Because absorption widens dot products from $d$ to $d_c$, it wins during bandwidth-bound decode ($Q \ll L$), while compute-bound prefill ($Q = L$) still belongs on the unfolded path.

Prototyping custom attention in a standalone script feels effortless. Need a local window or block-sparse `topk` filter? Slice the `[B, H, L, D]` `K` and `V` tensors, or pass a `window_size` argument to the kernel.

Bring that habit into a `continuous batching` serving engine, and two counter-intuitive failures show up back to back.

The first hits standard Qwen or Llama models. Pass a sliding window so the kernel reads only the 4 most recent tokens (98.4% less history), and single-layer decode runs **5.5× slower** than reading all 256 tokens. Worse, configuring a subset of layers as sliding-window reclaims **zero** physical pages at runtime.

The second hits when you switch to DeepSeek V2 or V3. Custom attention stops working altogether because neither `Key` nor `Value` tables physically exist in the paged cache.

Viewed separately, one looks like a kernel quirk and the other like a missing model integration. Traced from physical HBM layout, both share one root cause: **coupling custom attention to unfolded per-head `K`/`V` tensors breaks as soon as the engine packs GQA heads into shared thread blocks or compresses history into a shared latent vector.**

---

## 1. Why Did Reading 98% Less History Make Single-Layer Decode 5.5× Slower?

### 1.1 Intuition First, Then the Bandwidth Math: 7 Query Heads Share 1 KV Head

Start with the plain intuition of Grouped-Query Attention (GQA). Multiple Query heads share a single KV head. In the compact GQA model we used for profiling, each layer has **14 Query heads** but only **2 KV heads**—every **7 Query heads share 1 KV head**.

What does that mean for GPU memory? If the kernel packs those 7 Query heads into one thread block (`CTA`), it loads the shared KV cache from HBM into on-chip SRAM **once** and reuses it 7 times. If it splits those 7 Query heads across 7 separate thread blocks, the GPU loads the exact same KV pages **7 times**, dropping memory efficiency to 1/7th.

With that intuition in mind, look at the benchmark. Dense linear layers on a 7B or 70B model take tens of milliseconds and easily hide a 70 µs attention slowdown. So we picked a high-magnification microscope: a compact GQA model whose full step takes ~3 ms (14 Q heads / 2 KV heads, head dim `64`, `bf16`, `batch = 128`, history `L = 256`). Replaying that single-layer decode shape 1,000 times gave an upside-down pair of numbers:

- FlashAttention-2 (FA2) reading all `256` history tokens: **`16.6 µs`**;
- The same FA2 call with `window_size=(3, 0)` reading only `4` tokens: **`91.5 µs`**.

Before opening thousands of lines of CUDA templates, spend thirty seconds checking the **hardware bandwidth floor (Roofline)** on that `16.6 µs` baseline.

Single-token decode feeds `Q = 1` query token per request. Compute sits mostly idle, so latency is pure HBM byte traffic. In the optimal case, each historical `K` and `V` page is read from HBM into SRAM **once**:

$$\text{Minimum HBM Traffic} = 128 \times 256 \times 2\text{ (KV heads)} \times 2\text{ (K, V)} \times 64\text{ (dim)} \times 2\text{ B} = 16\text{ MiB}$$

Dividing `16 MiB` by the GPU's `~1,000 GB/s` effective bandwidth puts the physical floor at **`16.0 µs`**.

That one division solves most of the mystery. Running 256-token attention in `16.6 µs`—right on the `16.0 µs` floor—proves the baseline kernel **must** be packing all 7 Query heads per KV head into one CTA.

Conversely, regressing to `91.5 µs` (**5.5× slower**) sits right in the ballpark of the **7:1 head-sharing ratio**. The profiler confirmed it immediately. Enabling `window_size` dropped FA2 out of its **2-KV-head packed grid** into a **14-Query-head unpacked grid**. Seven independent CTAs re-fetched the exact same KV pages, wiping out the bandwidth saved by the shorter window.

![GQA decode grid dispatch and latency comparison: 2-KV-head CTA packing runs in 16.6 microseconds with 1x HBM load, whereas 14-Q-head window fallback reloads 7x and takes 91.5 microseconds](../assets/08-gqa-grid-packing.svg)

Once the cause is clear, the fix is direct. Route windowed GQA decode to a kernel that preserves KV-head packing when `window_left` is set, such as FlashInfer.

Inside a CUDA-Graph serving engine, there is one systems detail to respect. FlashInfer uses a stateful two-phase pipeline: before graph replay, a CPU `plan` step writes tile schedules into fixed-address workspace buffers (`~394 MiB` shared across layers). Calling stateless wrappers breaks those static addresses. Reusing the host engine's persistent workspace builder with the native block table brings 4-token windowed decode back down to **`18.0 µs`**, recovering over 97% of full throughput.

### 1.2 Once the Kernel Is Fast Again, Why Did Sliding-Window Layers Reclaim Zero Pages?

Getting back to `18.0 µs` only delivers half the value of sliding windows. In long-context `continuous batching`, configuring selected layers as "prompt prefix + recent sliding window" is also meant to recycle evicted middle pages back to the free pool for larger concurrent `batch` sizes.

Yet when we kept Layer 0 on full attention and set upper layers to sliding-window attention, the engine reclaimed **zero** physical pages at runtime.

Tracing the engine's startup KV-cache grouper exposed a classic OOP inheritance trap in ten lines of Python. The framework subclassed its sliding-window cache spec from its full-attention base spec. When grouping layers that could share a page table, it checked `isinstance(layer_spec, leader_type)`:

- Layer 0 used the full-attention base class, so the grouper tested every later layer against it;
- Because the sliding-window spec inherited from `FullSpec`, `isinstance(window_spec, FullSpec)` always returned `True`;
- Every sliding-window layer was silently merged into the non-evicting full-attention cache pool.

![Base-class isinstance grouping trap versus exact variant matching: subclassed window specs get swallowed into a non-evicting pool under isinstance, whereas exact variant matching splits a dedicated evicting pool](../assets/08-isinstance-dispatch.svg)

"Retain all history" and "evict pages outside the window" are mutually exclusive lifecycle policies, not Liskov-substitutable subtypes. The clean fix is modeling cache specs as a tagged union (ADT) and dispatching via exact variant `match` (or `type(a) is type(b)`).

When working with an unmodified upstream grouper, there is still a clean path. Tighten equality on a thin subclass and sort sliding-window specs ahead of full-attention specs before registration. The sliding-window group claims its own evicting pool first, and evicted middle pages return to the free list as expected.

---

## 2. When `Key` and `Value` Do Not Exist in VRAM: Computing Attention Directly in Latent Space

### 2.1 First Check the Memory Bill: 256 MiB vs. 4 MiB (64× Difference)

Section 1 still relied on one physical assumption: explicit `K` and `V` vectors actually live in paged VRAM. Switch to DeepSeek V2 or V3 with Multi-head Latent Attention (MLA), and that assumption disappears.

A quick per-token calculation explains why MLA redesigned the cache. With $H = 128$ heads, $d_{\text{nope}} = d_v = 128$, and `bf16` (`2 B`), storing per-head `K` and `V` costs:

$$2 \times 128\text{ (heads)} \times 128\text{ (dim)} \times 2\text{ B} = 64\text{ KiB per token per layer}$$

To shrink long-context memory, MLA stops storing per-head `K` and `V`. All 128 heads **share a single** 512-dim compressed latent vector $c_{KV}$ ($d_c = 512$) at each token, plus one shared 64-dim RoPE key $k_{\text{rope}}$ ($d_r = 64$). Physical storage drops to $(512 + 64) \times 2\text{ B} = 1{,}152\text{ B}$ (`~1.1 KiB`) per token—**1/57** the unfolded size.

![Per-token physical cache layout comparing explicit per-head GQA K and V slices against DeepSeek MLA shared 512-d latent vector plus 64-d RoPE key](../assets/08-cache-layout-gqa-mla.svg)

Where do the 128 per-head `K` and `V` tensors live? Only as logical definitions. Each head $h$ multiplies the shared $c_{KV}$ by its own `512 × 128` up-projection matrices $W_{UK}^{(h)}$ and $W_{UV}^{(h)}$:

$$K_h^{\text{nope}} = c_{KV} W_{UK}^{(h)}, \qquad V_h = c_{KV} W_{UV}^{(h)}$$

*(Positional scores are computed separately by dotting each head's 64-dim positional query $q_h^{\text{pe}}$ against the shared $k_{\text{rope}}$.)*

Now check the real decode memory bill for a single request (`B = 1`) at history length `L = 4,096`:

- The compressed cache $c_{KV}$ (`[1, 4096, 512]`) occupies just **`4.0 MiB`** (`4.5 MiB` with `k_rope`);
- Decompressing 128 heads of `K` and `V` (two `[1, 128, 4096, 128]` tensors) balloons VRAM to **`256.0 MiB`**.

That is a **64×** blow-up. It also burns roughly **`68.7 G`** extra multiply-adds ($2 \times 4096 \times 128 \times 512 \times 128$) per layer just to generate one token, handing back every byte of bandwidth MLA was built to save.

### 2.2 Shifting the Parentheses Left: How One Pair of Parentheses Saves 64× HBM

If decompressing `K` and `V` at decode time is a losing trade, can we compute exact multi-head attention directly over the `4.0 MiB` compressed cache—**without ever materializing `K` or `V`**?

No approximation is needed. All it takes is high-school matrix associativity: **$(A \times B) \times C = A \times (B \times C)$.** Both orders give the exact same answer, but the intermediate size depends completely on whether the parentheses wrap the length-`1` side or the length-`4096` side.

Start with **Stage 1: Scoring**. At decode time, the current query has length **`1`**. Head $h$ holds a query $q_h^{\text{nope}}$ of shape `[1, 128]` and dots it against $K_h^{\text{nope}} = c_{KV} W_{UK}^{(h)}$:

$$S_h^{\text{nope}} = q_h^{\text{nope}} \big(c_{KV} W_{UK}^{(h)}\big)^\top = q_h^{\text{nope}} \Big(\big(W_{UK}^{(h)}\big)^\top c_{KV}^\top\Big)$$

Line up the three concrete shapes for `B = 1`, `L = 4096`:

$$[1,\; 128] \;\times\; \Big([128,\; 512] \;\times\; [512,\; 4096]\Big)$$

Look closely at that **`1`** on the far left. Evaluating the right pair first (`[128, 512] × [512, 4096]`) sweeps along all `4096` history tokens for every one of the 128 heads, materializing `128 MiB` of `K`.

Now shift the parentheses one step left onto the length-**`1`** query:

$$S_h^{\text{nope}} = \underbrace{\Big(q_h^{\text{nope}} \big(W_{UK}^{(h)}\big)^\top\Big)}_{\tilde{q}_h:\;[1,\;512]} c_{KV}^\top$$

Now `[1, 128] × [128, 512] -> [1, 512]` runs first. Each head performs one tiny vector-matrix multiply on length `1`, turning its 128-dim query into a 512-dim "absorbed query" $\tilde{q}_h$. Stack all 128 heads into `[B, H, 512]` and dot them directly against the **single shared** `4.0 MiB` cache $c_{KV}^\top$. The `128 MiB` `K` table never exists.

Next is **Stage 2: Weighted Aggregation**. After adding positional scores and taking Softmax, head $h$ has attention weights $\alpha_h$ of shape `[1, 4096]` and multiplies them by $V_h = c_{KV} W_{UV}^{(h)}$:

$$O_h = \alpha_h \big(c_{KV} W_{UV}^{(h)}\big)$$

Line up the three shapes again: `[1, 4096] × ([4096, 512] × [512, 128])`. The right pair again sweeps the `4096` history axis and materializes `128 MiB` of `V`. Shift the parentheses left one more time:

$$O_h = \underbrace{\big(\alpha_h c_{KV}\big)}_{u_h:\;[1,\;512]} W_{UV}^{(h)}$$

Evaluating `[1, 4096] × [4096, 512] -> [1, 512]` first averages all history tokens directly in 512-dim latent space into **one** summary vector $u_h$. At the exit, multiply by $W_{UV}^{(h)}$ (`[1, 512] -> [1, 128]`) once to recover the head output.

Together, those two left shifts are DeepSeek-V2's **Weight Absorption**. They replace $O(L \cdot H)$ history decompression with two tiny $O(1 \cdot H)$ endpoint projections, cutting HBM history reads from `256.0 MiB` back down to `4.0 MiB` (`~4.1 MiB` total with query/output vectors).

![Animated comparison of MLA weight absorption: naive unpacking materializes 256.0 MiB of per-head K and V tensors, whereas reassociating projections onto the length-1 query streams directly over the 4.0 MiB shared latent cache](../assets/08-mla-absorption.gif)

### 2.3 Streaming Over Non-Contiguous Pages: 15-Line PyTorch Latent Attention

Moving that algebra into a paged engine adds two practical constraints. First, the $L$ slots of $c_{KV}$ are scattered across non-contiguous physical pages (or sparse `topk` indices). Second, at tens of thousands of tokens, we do not want to materialize a full `[B, H, L]` score matrix.

Pairing entry/exit absorption with FlashAttention-style **tiled online `logaddexp` rescaling** handles both. Stream `tile = 128` compressed slots `c_tile` and `r_tile` at a time, update each head's running log-partition `lse` and 512-dim accumulator `acc` on chip, and apply $W_{UV}$ once after the loop:

```python
def paged_latent_attention(q_nope, q_pe, latent_pages, rope_pages, w_uk, w_uv, scale, tile=128):
    # 1. Entry absorption: [B, H, 128] x [H, 512, 128] -> [B, H, 512], projected once at length 1
    q_abs = torch.einsum("bhd,hcd->bhc", q_nope.float(), w_uk.float())
    acc = torch.zeros_like(q_abs)
    lse = q_abs.new_full(q_abs.shape[:2], -float("inf"))

    # 2. Stream directly over compressed latent page tiles (or sparse topk slots), zero K/V materialization
    for c_tile, r_tile, valid_mask in iter_compressed_tiles(latent_pages, rope_pages, tile):
        scores = (torch.einsum("bhc,bkc->bhk", q_abs, c_tile)
                  + torch.einsum("bhr,bkr->bhk", q_pe.float(), r_tile)) * scale
        scores = scores.masked_fill(~valid_mask, -float("inf"))
        tile_lse = torch.logsumexp(scores, dim=-1)
        merged = torch.logaddexp(lse, tile_lse)
        finite = torch.where(merged.isneginf(), 0.0, merged)
        weights = (scores - tile_lse[..., None]).exp().masked_fill(~valid_mask, 0.0)
        acc = (acc * (lse - finite).exp()[..., None]
               + torch.einsum("bhk,bkc->bhc", weights, c_tile) * (tile_lse - finite).exp()[..., None])
        lse = merged

    # 3. Exit absorption: [B, H, 512] x [H, 512, 128] -> [B, H, 128], projected once after reduction
    return torch.einsum("bhc,hcd->bhd", acc, w_uv.float()).to(q_nope.dtype), lse
```

---

## 3. When Does Weight Absorption Lose? FLOP Crossover, Unified Capability, and 20-Line Reproduction

If one parenthesis shift cuts decode HBM reads by 64×, a natural question follows: **why not run weight absorption everywhere—including Prefill—and delete the unfolded path?**

Check the plain trade-off first. Unfolded attention computes dot products in head width $d = 128$. Absorbed attention computes them in latent width $d_c = 512$—**making every `(query, history)` interaction 4× wider**.

- **Decode ($Q = 1, L = 4096$)**: absorbing 1 query skips decompressing 4,096 history tokens. Huge win.
- **Prefill ($Q = L = 4096$)**: queries are just as long as history, so widening the $Q \times L$ attention loop by 4× burns far more FLOPs than decompressing `K` and `V` once and calling standard FlashAttention.

Write out non-positional multiply-adds (MACs) for query length $Q$ and history length $L$ ($d_{\text{nope}} = d_v = d$) to locate the exact crossover:

- **Unfolded path** (up-project $L$ tokens, then run $Q \times L$ attention in width $d$):
  $$\text{MACs}_{\text{unfold}} = 2 H L d_c d + 2 H Q L d = 2 H d L (d_c + Q)$$
- **Absorbed path** (absorb $Q$ queries/outputs, then run $Q \times L$ attention in width $d_c$):
  $$\text{MACs}_{\text{absorb}} = 2 H Q d_c d + 2 H Q L d_c = 2 H d_c Q (d + L)$$

Set $\text{MACs}_{\text{absorb}} < \text{MACs}_{\text{unfold}}$ and divide both sides by $2 H d d_c Q L$. Head count $H$ cancels out, leaving a clean reciprocal inequality:

$$\frac{1}{Q} - \frac{1}{L} > \frac{1}{d} - \frac{1}{d_c}$$

Plugging in DeepSeek's $d = 128, d_c = 512$ gives a right-hand side of $\frac{3}{512} \approx \frac{1}{170.7}$, separating every serving regime up front:

![FLOP ratio curve comparing weight-absorbed latent attention against unfolded attention across query lengths Q from 1 to 4096](../assets/08-mla-crossover.svg)

| Serving Regime | Query $Q$ | History $L$ | Unfolded MACs | Absorbed MACs | FLOP Ratio (Absorb / Unfold) | Bottleneck & Optimal Path |
| --- | --- | --- | --- | --- | --- | --- |
| Single-token decode | `1` | `4,096` | `68.85 G` | **`0.55 G`** | **`0.008×` (124× fewer)** | Bandwidth-bound; absorb (64× less HBM) |
| Speculative tree verify | `32` | `4,096` | `73.01 G` | **`17.72 G`** | **`0.24×` (4.1× fewer)** | Transitional; weight absorption still wins |
| FLOP crossover point | `164` | `4,096` | `90.73 G` | `90.80 G` | `1.00×` | Compute parity ($L \to \infty$ asymptote at `171`) |
| Single-slot sparse `topk` | `1` | `1` | **`16.81 M`** | `16.91 M` | `1.006×` | Fixed absorption slightly loses at $L=1$, wins for $L \ge 2$ |
| Long-prompt prefill | `4,096` | `4,096` | **`618.5 G`** | `2,267.7 G` | `3.67×` (approaches `4×`) | Compute-bound; unfold to `d=128` FlashAttention |

Stepping back, every detail—GQA's 7:1 CTA packing, exact cache-pool variant matching, and MLA's prefill-vs-decode crossover—revolves around physical HBM layout.

That gives a clear design rule for custom attention: **never expose raw physical KV arrays to algorithm authors; expose a storage-agnostic attention capability.** When user code writes `out, lse = kv.attend(q, window=64)`, the same probe routes to KV-head-packed kernels on Qwen and Llama and switches to tiled latent absorption on DeepSeek V2 and V3—capturing cleanly into CUDA Graphs on both.

Run these 20 standalone lines of PyTorch to verify numerical equivalence (`~2e-7` max `float32` error) between unfolded `K/V` materialization and tiled latent absorption:

```python
import math, torch

torch.manual_seed(42)
B, H, L, dc, d, dr, tile = 1, 128, 512, 512, 128, 64, 128
q_nope, q_pe = torch.randn(B, H, d), torch.randn(B, H, dr)
c_kv, k_rope = torch.randn(B, L, dc), torch.randn(B, L, dr)
w_uk, w_uv = torch.randn(H, dc, d) / dc**0.5, torch.randn(H, dc, d) / dc**0.5
scale = 1.0 / math.sqrt(d + dr)

k_nope, v_full = torch.einsum("blc,hcd->bhld", c_kv, w_uk), torch.einsum("blc,hcd->bhld", c_kv, w_uv)
ref_scores = (torch.einsum("bhd,bhld->bhl", q_nope, k_nope) + torch.einsum("bhr,blr->bhl", q_pe, k_rope)) * scale
ref_out = torch.einsum("bhl,bhld->bhd", ref_scores.softmax(dim=-1), v_full)

q_abs = torch.einsum("bhd,hcd->bhc", q_nope, w_uk)
acc, lse = torch.zeros_like(q_abs), torch.full((B, H), -float("inf"))
for s in range(0, L, tile):
    c_t, r_t = c_kv[:, s : s + tile], k_rope[:, s : s + tile]
    sc = (torch.einsum("bhc,bkc->bhk", q_abs, c_t) + torch.einsum("bhr,bkr->bhk", q_pe, r_t)) * scale
    t_lse = torch.logsumexp(sc, dim=-1)
    m = torch.logaddexp(lse, t_lse)
    acc = acc * (lse - m).exp()[..., None] + torch.einsum("bhk,bkc->bhc", (sc - t_lse[..., None]).exp(), c_t) * (t_lse - m).exp()[..., None]
    lse = m
abs_out = torch.einsum("bhc,hcd->bhd", acc, w_uv)
print("max abs err:", (ref_out - abs_out).abs().max().item())
```

---

### Codebase Map

Full implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Storage-agnostic attention capability**: `@pllm.custom_attention` and `pllm.PagedKV`. `kv.attend(q, window=...)` spans both GQA paged KV caches and MLA compressed latent caches.
- **GQA windowed planning**: reuses the host's `FlashInferMetadataBuilder` persistent CUDA Graph workspace buffers.
- **GQA cache-pool isolation**: pairs strict subclass equality with `sink_first` ordering so `FullAttentionSpec` `isinstance` checks do not swallow `RSWASpec` eviction back to `null_block`.
- **MLA tiled latent absorption**: `paged_latent_attention` (entry $W_{UK}^\top$ absorption, paged online `logaddexp` reduction, and exit $W_{UV}$ projection).
