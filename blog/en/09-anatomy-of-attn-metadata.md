# Reconstructing Token Coordinates Under Continuous Batching: Probing vLLM's `attn_metadata` and Sync-Free In-Graph Inversion

> **TL;DR**: Under `continuous batching`, the engine flattens all active requests into one 1D tensor `[N_pad, H]`. Inside a model layer, every token row loses its request ID and sequence position. Calling `.item()` or `.tolist()` to recover them triggers a D2H sync and breaks CUDA Graph capture. Treating `query_start_loc` as a CSR offset array, `torch.searchsorted` plus right-boundary clamping inverts every row back to `(req_idx, token_pos)` purely on GPU, while `slot_mapping = -1` masks trailing padding. Cross-step semantics like prompt completion and preemption replay do not exist in GPU metadata; leave them to three CPU integers `(scheduled, prompt, computed)` before lowering.

In statically padded scripts, activations have a regular 3D shape `[Batch Size, seq_len, hidden_size]`. Axis 0 indexes the request, axis 1 indexes the token position, and every coordinate is explicit.

Inside a production vLLM engine, that regularity disappears. Under `continuous batching` and `chunked prefill`, padding every request to the longest prompt wastes memory bandwidth and compute. Instead, the scheduler assigns each active request a variable slice per step and packs them end to end into a flat 1D tensor `[N_pad, hidden_size]`. When `FULL` CUDA Graph capture is active, extra padding rows trail at the end to match a captured graph bucket.

![Ragged per-request token slices packed end to end into a 1D token strip with trailing CUDA Graph padding](../assets/09-attn-meta-fig1.svg)

Linear projections and RMSNorm run row-independently, so losing 2D coordinates does not affect them. Context-aware custom operators—sparse KV selection, adaptive layer skipping, or per-request state updates—hit an immediate wall. Inside a model layer, every token row has coordinate amnesia: it does not know which request it belongs to, where it sits in the sequence, or whether it is a real token or CUDA Graph padding.

The only struct inside a layer that carries batch boundaries is `attn_metadata`. You cannot call `.item()` or `.tolist()` to ask Python on the CPU, because D2H (Device-to-Host) synchronization aborts CUDA Graph capture and forces `torch.compile` graph breaks. Nor can you guess field semantics from comments, since FlashAttention, FlashInfer, and MLA diverge on padding and counters.

The entire engineering problem boils down to one clean abstraction: **how do we invert a flattened 1D token stream back into `(req_idx, token_pos, is_valid)` purely on GPU, using only static offset arrays?**

We break this down in three steps: measure what the engine actually hands us with a 5-step minimal probe, invert 1D rows back into 2D coordinates and cache controls without a single D2H sync, and draw the exact boundary between GPU metadata and CPU scheduling.

---

## 1. What the Engine Actually Hands Us: A Five-Step Minimal Probe

`attn_metadata` spans multiple attention backends with minimal public contracts. Reading tens of thousands of lines of static backend code is slow and easily misses runtime padding rules. A direct alternative is attaching a 15-line runtime probe at `prepare_attn` and driving every state transition in as few steps as possible.

We cap the per-step budget at `max_num_batched_tokens = 64` to force `chunked prefill`, enable `FULL` CUDA Graphs, and submit three complementary requests concurrently:

- **`Req 0`**: 5 prompt tokens with parallel sampling `n = 2` (forked into sub-requests `0_0` and `1_0`).
- **`Req 1`**: a short 2-token prompt.
- **`Req 2`**: a 150-token prompt (split across three chunked-prefill steps of `52 + 61 + 37` tokens under the 64-token budget).

In just 5 steps, the probe captures prefill, multi-sample fan-out, chunked prefill, decode transitions, and `FULL` CUDA Graph tail padding:

| Step | Graph Mode | Batch Order | `scheduled` | `computed` | `query_start_loc` | `seq_lens` | `logits_indices` | `is_prefilling` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | `NONE` | `[1, 0_0, 1_0, 2]` | `[2, 5, 5, 52]` | `[0, 0, 0, 0]` | `[0, 2, 7, 12, 64]` | `[2, 5, 5, 52]` | `[1, 6, 11, 63]` | `[T, T, T, T]` |
| `2` | `NONE` | `[0_0, 1_0, 1, 2]` | `[1, 1, 1, 61]` | `[5, 5, 2, 52]` | `[0, 1, 2, 3, 64]` | `[6, 6, 3, 113]` | `[0, 1, 2, 63]` | `[F, F, F, T]` |
| `3` | `NONE` | `[0_0, 1_0, 1, 2]` | `[1, 1, 1, 37]` | `[6, 6, 3, 113]` | `[0, 1, 2, 3, 40]` | `[7, 7, 4, 150]` | `[0, 1, 2, 39]` | `[F, F, F, T]` |
| `4` | `FULL` | `[0_0, 1_0, 1, 2]` | `[1, 1, 1, 1]` | `[7, 7, 4, 150]` | `[0, 1, 2, 3, 4]` | `[8, 8, 5, 151]` | `[0, 1, 2, 3]` | `[F, F, F, F]` |
| `5` | `FULL` | `[0_0, 1_0, 1, pad]` | `[1, 1, 1]` | `[8, 8, 5]` | `[0, 1, 2, 3, 3]` | `[9, 9, 6, 0]` | `[0, 1, 2]` | `[F, F, F]` |

Reading this table starts with one mental shift: **`attn_metadata` is not a request-lifecycle record, but a kernel launch packet for GPU grids and static graph buckets**. Every field exists to partition CUDA blocks or align bucket sizes. Three cross-phase invariants fall out immediately:

- **`seq_lens` always equals `computed + scheduled`**. Between Steps 1 and 2, `sort_batch_req_ids` reorders active requests ascending by query length so 1-token decode rows sit ahead of multi-token prefill chunks. Backend phase counters serve local kernel dispatch and cannot be trusted across backends: `FlashInferMetadata` counts a 1-token final prefill chunk under `num_decodes`, while `FlashAttentionMetadata` leaves `num_decode_reqs` and `num_prefill_tokens` at `0`. Only `seq_lens` stays consistent everywhere, always equal to the post-step valid KV length.
- **`FULL` CUDA Graph padding uses zero-length intervals and `-1` sentinels**. On Step 5, `Req 2` has exited, leaving 3 real decode tokens. To fit the 4-row graph bucket, one padding row is appended: `query_start_loc` repeats `3` at the end (`[0, 1, 2, 3, 3]`, encoding an empty interval `[3, 3)` for virtual slot 3), `seq_lens` appends `0`, and `slot_mapping` writes `-1`. Notably, `num_actual_tokens` reports the padded bucket height `4`, not the 3 real tokens.
- **`logits_indices` marks `lm_head` projection rows, not prompt completion**. On Steps 1 and 2, `Req 2`'s 150-token prompt is still incomplete, yet its chunk tail (`Row 63`) still appears in `logits_indices` and is discarded after sampling. Only `Row 39` on Step 3 (`seq_lens = 150`) produces the first generated token. Re-running under `TP = 2` confirms every tensor-parallel rank receives byte-identical `InputBatch` and `attn_metadata` tensors, halving only local KV heads.

![Step 2 mixed chunked prefill versus Step 5 FULL CUDA Graph padded bucket layout and query_start_loc offsets](../assets/09-attn-meta-fig2.svg)

Any row-extraction logic built on these invariants can be verified via single-request MSE parity. Run each prompt alone at `Batch Size = 1` (greedy) to record unambiguous Layer-0 decode hidden states, then run the mixed batch and compare extracted rows against the single-stream baseline. Even a 1-row shift across a chunk or padding boundary surfaces immediately in the MSE.

---

## 2. Sync-Free In-Graph Inversion: Recovering 2D Coordinates Purely on GPU

With the runtime layout measured, in-layer operators face two hard constraints from `torch.compile` and CUDA Graphs: zero `.cpu()`, `.tolist()`, or `.item()` calls, and complete safety on trailing padding rows. We decompose the GPU path into coordinate inversion, paged sparse gather, and sentinel-based cache control.

### 2.1 Inverting `(req_idx, token_pos)` via CSR Offsets and Parallel Binary Search

Mapping flat row `row` back to `(req_idx, token_pos)` without loops relies on the structure of `query_start_loc`. On Step 2, `[0, 1, 2, 3, 64]` is isomorphic to the `row_ptr` array of a Compressed Sparse Row (CSR) matrix: request `i` owns the half-open interval `[query_start_loc[i], query_start_loc[i + 1])`.

Running `torch.searchsorted(query_start_loc[1:], rows, right=True)` against the right endpoints finds the first boundary strictly greater than `row`. Each GPU thread resolves its owning request slot in $O(\log B)$ parallel steps.

Under `FULL` CUDA Graph padding, trailing zero-length intervals require a boundary clamp. On Step 5, `query_start_loc[1:]` is `[1, 2, 3, 3]`, so padding row `row = 3` satisfies `3 >= 3` against every endpoint and returns out-of-range index `4`. Chaining `.clamp(max=len(seq_lens) - 1)` folds trailing padding rows onto virtual slot `3` without branching.

Once `requests` is known, the `seq_lens` invariant (post-step valid length equals final logical position plus 1) recovers every row's sequence position in one vectorized subtraction:

```python
rows = torch.arange(query_count, device=pages.device)
# 1. Invert CSR offsets in O(log B) parallel work; clamp absorbs trailing 0-length graph padding
requests = torch.searchsorted(query_start_loc[1:], rows, right=True).clamp(
    max=len(seq_lens) - 1
)
# 2. Recover logical sequence position directly from post-step seq_lens without host sync
positions = seq_lens[requests] - query_start_loc[requests + 1] + rows
```

Checking `Req 2` on Step 2 (`Rows 3..63`, `seq_lens = 113`, `query_start_loc[4] = 64`) gives `113 - 64 + 3 = 52` for `Row 3` and `113 - 64 + 63 = 112` for `Row 63`, matching the true logical slice `52..112`.

One backend note applies to DeepSeek V2/V3 MLA: `MLACommonMetadata` splits `decode` and `prefill` into separate sub-structs. When stitching a unified `seq_lens` on device, add `prefill.chunked_context.context_lens` onto the chunk diff whenever prior cached chunks exist.

![On-GPU CSR parallel searchsorted and boundary clamp coordinate reconstruction across padded slots](../assets/09-attn-meta-fig3.svg)

### 2.2 Paged Sparse Gather: Clamp Addresses First, Mask Values Second

With `requests` and `positions` on device, sparse attention looks up selected historical indices `chosen` in the 2D page table `block_table` and gathers the corresponding Key/Value vectors.

Inside fixed-shape static graphs, unselected slots and padding rows carry `-1` sentinels, while sliding-window eviction layers can hold out-of-range indices. Indexing `block_table` directly triggers device-side out-of-bounds faults. The branchless fix decouples address safety from value masking: clamp indices into legal bounds before gathering, then zero out invalid lanes afterward.

```python
valid = (chosen >= 0) & (chosen <= positions[:, None])
safe = torch.where(valid, chosen.clamp(0, block_table.shape[1] * 16 - 1), 0).long()
blocks = torch.where(valid, block_table[requests[:, None], safe // 16], 0).long()
keys = key_cache[blocks, safe % 16].masked_fill(~valid[..., None, None], 0.0)
```

### 2.3 Reusing Upstream Sentinels: Cache Control Without Custom CUDA

Beyond coordinate lookup, adaptive routing and mid-network probing need per-row control over KV cache writes and visible spans. Reusing upstream C++ sentinel contracts avoids maintaining custom CUDA kernels across model families:

- **Suppressing per-row cache writes via `slot_mapping = -1`**. vLLM's cache-write kernels skip any row with a negative physical slot. In adaptive-depth skipping (such as CALM early exit), rows that skip Layer 16 still need Layer-16 K/V cached for future tokens, while non-skipped rows have already written theirs. Masking non-skipped rows' `slot_mapping` to `-1` and binding a 5-line `do_kv_cache_update` wrapper onto `self_attn.attn.forward` reuses native `QKV + QK-norm + RoPE` code across 15+ model families. When compacting active rows into power-of-two CUDA Graph buckets, unused lanes must also set `seq_lens = 1` rather than `0` so softmax normalization never hits `0 / 0` (`NaN`).
- **Read-only attention probing via `seqused_k = seq_lens - 1`**. To evaluate exploratory attention mid-network without mutating physical KV pages, set visible cache length to `(metadata.seq_lens - 1).clamp_min(0)`. The kernel reads strictly prior cached tokens, and upstream `merge_attn_states` folds in the uncached current token's diagonal score online without modifying a single byte of physical cache.

---

## 3. The Abstraction Boundary: Where GPU Metadata Stops and CPU Scheduling Begins

If CSR binary search and metadata sentinels work this cleanly on GPU, should every stateful runtime feature parse `attn_metadata` inside model layers? No. Checking what `InputBatch` drops when lowering into `attn_metadata` draws the exact boundary.

As a single-step launch packet, `attn_metadata` answers only one question: **where does this row sit in the current step?** It stores neither the original prompt length (`prompt`) nor historical KV eviction watermarks.

From GPU metadata alone, a layer cannot tell two things apart. First, it cannot distinguish a chunked-prefill tail in `logits_indices` (`Row 63`) from true prompt completion (`Row 39`). Second, it cannot distinguish fresh prefill tokens from a preemption replay recomputing evicted history from scratch.

Therefore, Layer-0 activation capture, side-stream prefetching, per-request state routing, and preemption filtering belong one frame upstream on the CPU—inside `GPUModelRunner.prepare_attn`, right before `InputBatch` lowers into `attn_metadata`. There, three scalar integers govern every request: `scheduled`, `prompt`, and `computed`.

Pairing those three integers with a monotonic per-request progress watermark `frontier`, iterate `0 <= k < scheduled` with `offset = computed + k`. A ~30-line GIL-free Rust integer loop (`~122 µs` per step) resolves every cross-step lifecycle event deterministically:

- **Prompt completion**: `offset == prompt - 1` fires once at the true final prompt token (`offset = 149` on `Req 2`), ignoring intermediate chunk tails.
- **Latest decode token**: `offset >= prompt` and `k == scheduled - 1` isolates the newest generated token for per-step state updates.
- **Preemption replay filtering**: When KV eviction restarts prefill from `0` (replaying `0..63`), `offset < frontier` (`0..63 < 113`) flags those rows as recomputed history so stateful layers never double-apply updates.

![Upstream CPU lifecycle labeling from scheduled, prompt, and computed integers with monotonic frontier watermark](../assets/09-attn-meta-fig4.svg)

This gives the pLLM runtime a clean two-layer split. **Cross-step lifecycle and state routing stay upstream on three CPU integers, isolating backend metadata differences. Intra-layer custom attention and sparse cache access stay on GPU with CSR `searchsorted` and metadata sentinels, preserving sync-free CUDA Graph execution.** Entry-point validation asserts `num_draft_tokens == 0` to uphold the single-sample-slot invariant. Keeping cross-step semantics on the CPU and single-step addressing on the GPU keeps both paths minimal.

---

### Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **5-step `attn_metadata` runtime probe and `bs=1` MSE parity script**: `tools/probe_attention_metadata.py`
- **On-GPU CSR `searchsorted` coordinate inversion and safe paged KV gather**: `pllm/execution/attention.py`
