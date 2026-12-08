# Bringing Compiler Register Coloring to GPU VRAM Pools: Opening Up FX Graphs, O(2N) → O(N+1), and Triton-Native Sparse IO

> **TL;DR**: When a multi-tenant serving engine hosts stateful models, guarding against mid-step preemption and concurrent readers naturally calls for Copy-on-Write (CoW), keeping a shadow page per active request; yet applying whole-page CoW blindly across an opaque Python step function cuts single-GPU batch concurrency in half. By piercing that black-box abstraction at startup with PyTorch's `FakeTensor` and `torch.fx` to extract each state tensor's actual write footprint and lifetime, GPU state management reduces to two classic systems techniques: compiler register coloring to drop double-buffered shadow pages on contiguous buffers, and a static two-level pointer pool to execute incremental sparse updates inside frozen CUDA Graphs.

In standard LLM serving, model weights are read-only and shared: a 4B model occupies roughly 8 GiB of VRAM, hundreds of concurrent requests read that same copy, and only the KV cache grows with sequence length.

Inference-time adaptation algorithms break that assumption—including **Test-Time Training (TTT)**, online episodic memory tables, and per-request **fast weights** that evolve with incoming context. In these workloads, every active request holds its own mutable parameters and updates them continuously during decoding.

To serve these requests concurrently under continuous batching, pLLM manages per-request mutable parameters inside a shared **state pool**. In a multi-tenant runtime, user code cannot simply overwrite GPU buffers in place: a decode step can abort or get preempted mid-way when KV cache fills up (corrupting historical state if partially overwritten), and session snapshots, shared prefixes, or background streams may still reference the previous step's version. For transactional safety, the state pool defaults to **Copy-on-Write (CoW)**: keep the prior physical page untouched, write the new step into a freshly allocated shadow page, and switch the version pointer upon commit.

Running 4B In-Place TTT (4,096 context) on a single 24 GiB RTX 4090 leaves `5.65 GiB` for the state pool after reserving `8.0 GiB` for base weights and `10.35 GiB` for KV cache. Each request's active FP32 fast weights take roughly `0.7 GiB`; reserving an equal CoW shadow page doubles the per-request footprint to `1.4 GiB`, capping concurrency at `bs = 4`.

At first glance, doubling state memory looks like an inherent cost of safe concurrency. Tracing In-Place TTT's actual update semantics, however, shows that whole-page CoW is unnecessary here:

- Fast weights are strictly private to each request, never shared across requests;
- On ordinary decode steps between chunk boundaries, the fast-weight matrix is read-only and never modified;
- Even at chunk boundaries where a gradient step updates `W` (`W_new = W - lr * grad`), once the operator finishes reading the old weights, no lagged step or background stream ever accesses that old version again, and KV eviction recomputes from scratch anyway.

Keeping full shadow pages on standby every step therefore over-insures against conflicts that never arise. Under default CoW at `bs = 4`, `2.83 GiB` of active state plus `2.82 GiB` of shadow pages fill the entire `5.65 GiB` budget (`185.11 tok/s`); eliminating redundant shadow pages drops `bs = 4` state memory to `2.86 GiB` (−49.4%), and reinvesting that freed budget fits `bs = 8` active requests within the same `5.65 GiB` ceiling, raising throughput to **`234.38 tok/s` (4.28× official single-stream)**.

![24 GiB RTX 4090 VRAM breakdown: under CoW bs=4, 4 active plus 4 shadow pages fill 5.65 GiB; removing redundant shadows cuts bs=4 to 2.86 GiB and fits 8 active requests in the same 5.65 GiB](../assets/13-regcolor-fig0.svg)

---

## 1. The Cost of Black-Box Abstraction vs. Piercing the Layer

Generalizing that observation shows that the `2×` memory overhead comes not from safety itself, but from the **opaque boundary between the runtime and the user's time-varying step function**.

Consider a representative example combining three common mutable state patterns: a chunk-updated dense matrix `W`, an append buffer `tail` adding one row per step at valid offset `tail_len` (labeled `len` in diagrams), and a 16,384-row sparse memory table `tbl` updating 2 indexed rows per step:

```python
def step(W: torch.Tensor, tail: torch.Tensor, tail_len: torch.Tensor,
         tbl: torch.Tensor, x: torch.Tensor, idx: torch.Tensor):
    row = tbl.index_select(0, idx)
    out = x @ W + row

    new_row = (row + 0.1 * x).tanh()
    new_tbl = tbl.index_put((idx,), new_row)

    new_tail = tail.clone()
    new_tail[tail_len : tail_len + 1] = x
    return out, (W, new_tail, tail_len + 1, new_tbl)
```

When the runtime treats `step()` as a black box, it has no visibility into per-tensor read/write boundaries—unable to tell that `W` was never written on this step, that `tail` only wrote past `len`, or that `tbl` modified 2 rows rather than all 16,384. Without dataflow visibility, the only sound policy is worst-case whole-page CoW across all three tensors ($2N$ memory). Once we pierce that abstraction layer and expose each field's true write footprint, the runtime can route the three tensors automatically to zero-copy reuse, in-place tail append, and sparse incremental updates ($O(N + \Delta)$) without asking model authors to write manual in-place mutations like `add_()`.

![Opaque step function forces full 2N CoW clones of all fields, whereas piercing the abstraction routes each field by its exact write footprint](../assets/13-regcolor-fig1.svg)

How do we pierce a user-defined time-varying function cleanly? We do not need to build a custom compiler from scratch—we can pair PyTorch's `FakeTensor` with `torch.fx` to trace the dataflow inside `step()`.

---

## 2. Tracing State Dataflow with `FakeTensor` and `torch.fx`

Standard `register_forward_hook` callbacks only observe `nn.Module` boundaries and miss bare tensor operations such as `x @ W`, `tbl.index_put`, and slice assignments. To capture every primitive tensor operator, startup dispatches `FakeTensor` inputs through `make_fx` via `__torch_dispatch__`:

1. **Symbolic metadata propagation (`FakeTensor`)**: `FakeTensor` carries tensor metadata (`shape`, `dtype`, `device`) without physical storage, running `step()` symbolically on CPU to record the full operator chain via shape inference.
2. **Static Single Assignment (`SSA`) graph**: Everyday Python reuses variable names across mutations (`x = x + 1; x = x * 2`); `make_fx` emits a `torch.fx.Graph` in SSA form where every intermediate result receives a unique node name assigned once (`x1 = x0 + 1; x2 = x1 * 2`), allowing static analysis of how each state input flows to the outputs.

### 2.1 Automatic classification across three state patterns

Tracing `step()` once classifies all three state fields directly from their operator paths without user annotations:

- **`W` (read-only zero-copy)**: Input `%W` is read by `x @ W` and returned directly as an output node without passing through any mutating op, qualifying for zero-copy reuse.
- **`tail` (prefix-preserving append)**: Although the source calls `tail.clone()` before slice-assigning to stay functional, the SSA graph shows writes confined past offset `len` while `[0 : len]` remains untouched, qualifying as tail append.
- **`tbl` (single-axis sparse IO)**: Input `%tbl` flows solely through single-axis `index_select` and bounded `index_put` without touching dense whole-table ops, qualifying for sparse storage.

![FakeTensor symbolic trace building the SSA graph and classifying W as 0-copy, tail as append, and tbl as sparse](../assets/13-fx-1-trace.gif)

### 2.2 Distinguishing sparse-eligible vs. non-sparse implementations

FX Graph analysis cleanly distinguishes sparse-eligible implementations from non-sparse ones and falls back per field when constraints are violated. For example, adding a whole-table reduction `s = tbl.sum()` inside `step()` attaches an `aten.sum` node reading every row of `%tbl`, invalidating the single-axis sparse contract; the verifier downgrades `tbl` alone to conservative CoW while preserving zero-copy on `W` and tail-append on `tail`. Likewise, any whole-tensor dense op (`mm`, `view/reshape`) or unbounded write triggers fallback on that single field without affecting sibling state tensors.

![Adding s = tbl.sum attaches aten.sum to tbl and falls back to CoW on tbl alone while keeping W and tail optimized](../assets/13-fx-2-failclosed.gif)

---

## 3. Materializing Contiguous-Memory Optimizations: Liveness Analysis and Register Coloring

Next, consider how to materialize the optimization cues extracted from the FX graph in the VRAM pool—starting with contiguous buffers (`W` and `tail`) here, followed by indexed sparse tables (`tbl`) in Section 4.

In chunked TTT, even though ordinary decode steps leave `W` read-only, periodic chunk-boundary steps still run a gradient update that rewrites the entire matrix; as long as those update steps require a shadow page, a fixed-capacity state pool must still reserve $2N$ memory per active request. Eliminating that shadow reservation is fundamentally a tensor **liveness analysis** problem, which we solve by borrowing **register graph coloring** from compilers:

- **Live range**: the execution interval from when a tensor version is written until its final read completes.
- **Interference graph**: draw an edge between two versions whose live ranges overlap; interfering versions require separate physical slots, whereas non-overlapping versions reuse the same physical slot.

### 3.1 Live-range interference and physical slot reuse

When a workload retains lagged readers or background streams that continue reading `v0` while the main step writes `v1`, the two live ranges overlap, creating an interference edge that requires 2 physical slots. Conversely, in workloads like In-Place TTT—private per-request state, no asynchronous lagged readers, and recompute-on-preemption—`v0`'s live range ends as soon as the forward/gradient op finishes reading it, so `v1` has a disjoint live range and writes directly back into the same physical slot.

![Liveness comparison: overlapping version lifetimes require two physical slots, whereas disjoint lifetimes reuse the same physical slot](../assets/13-color-0-liverange.gif)

Inside a fixed-capacity pool, slot reuse translates directly into batch concurrency. In a 4-slot pool, CoW consumes all 4 slots on just 2 active requests and their shadow pages, blocking additional requests; folding `v1` back onto the existing physical slots frees 2 slots immediately, doubling batch size from `bs = 2` to `bs = 4` in the same VRAM footprint.

![Reclaiming shadow slots in a fixed 4-slot pool doubles concurrency from bs=2 to bs=4](../assets/13-color-1-batch.gif)

With shadow pages removed, mid-step aborts and external snapshots are handled differently for append buffers (`tail`) versus full-matrix overwrites (`W`).

### 3.2 Append buffer `tail`: `.clone()` elision, offset rollback, and shared-page forking

In Section 1's functional code (`new_tail = tail.clone(); new_tail[tail_len : tail_len + 1] = x`), once FX identifies tail-append semantics and the page ledger confirms sole ownership (`ref = 1`), the compiled execution path elides `.clone()` and writes the new slice directly past `committed_len` on the existing page.

Rolling back an aborted append requires zero page copies because visibility is governed solely by the `committed_len` offset: a successful step advances `committed_len` from `3` to `4`, whereas a mid-step abort after writing index `4` leaves `committed_len = 4` unchanged. Downstream readers slice `[0 : committed_len]`, leaving uncommitted tail bytes unread until overwritten on retry.

![Sole-owner append page advances committed_len on commit and leaves committed_len unchanged on abort for zero-copy rollback](../assets/13-color-2-abort.gif)

When external references share the physical page (for instance, a session snapshot or branched conversation prefix raises `ref > 1`), in-place append would mutate shared state; the reference-count guard intercepts the write and forks a private page for the new element while preserving the shared page intact.

![When reference count rises above 1, the sole-owner guard forks a private page automatically](../assets/13-color-3-fork.gif)

### 3.3 Full matrix `W`: single-page overwrite and `Poison-on-Abort`

Full-matrix updates on `W` have no append offset boundary; enabling single-page overwrite (`ExecutionOptions(allow_in_place_overwrite=True)`) overwrites the matrix directly on its physical page. Standard KV preemption already recomputes from scratch; the remaining edge case is a mid-step operator or hardware fault—where absence of a shadow page prevents restoring partially overwritten weights. Here pLLM applies **`Poison-on-Abort`**, marking only the faulted request's slot invalid and reclaiming it in isolation without disturbing healthy requests in the batch.

Measured on a single 24 GiB RTX 4090 (vLLM 0.32.0, CUDA graphs ON, 4B In-Place TTT, prompt 4096, 256 greedy tokens, 2026-12-04):

| Configuration | Batch Size | State Pool VRAM | Throughput (tok/s) | vs. Official `bs=1` |
| --- | --- | --- | --- | --- |
| Official Hugging Face (single stream) | `bs = 1` | — | `54.79` | `1.00×` |
| pLLM v0.6.0 single-request (FP32) | `bs = 1` | — | `79.45` | `1.45×` |
| pLLM v0.6.0 default CoW | `bs = 4` | `5.65 GiB` | `185.11` | `3.38×` |
| pLLM v0.6.0 in-place overwrite | `bs = 4` | **`2.86 GiB` (−49.4%)** | `178.00` | `3.25×` |
| pLLM v0.6.0 in-place overwrite | `bs = 6` | **`4.26 GiB`** | `206.65` | `3.77×` |
| pLLM v0.6.0 in-place overwrite | **`bs = 8`** | **`5.65 GiB`** | **`234.38`** | **`4.28×`** |

With contiguous buffers settled, we turn to the third pattern identified in the FX graph: the 16,384-row sparse table `tbl` updating a handful of indexed rows per step.

---

## 4. Updating Sparse Tables Inside Frozen CUDA Graphs: Triton-Native Sparse IO

Updating 2 rows of a table is trivial in eager scripts using dictionaries or dynamic allocations; the systems challenge comes from running inside **CUDA Graphs**, which production serving engines enable to eliminate per-kernel CPU launch overhead during decoding.

During warmup capture, a CUDA Graph freezes the entire kernel sequence alongside every tensor's virtual base address and fixed batch launch grid, imposing two replay invariants:

1. **Fixed virtual base addresses**: kernels cannot call `cudaMalloc` during replay because newly allocated addresses are absent from the captured graph;
2. **Zero in-graph host synchronization**: the GPU cannot pause mid-replay to query a CPU allocator for free row slots.

### 4.1 Deriving the static two-level pointer pool

Evaluating candidate designs against those two invariants narrows the solution immediately: whole-table CoW preserves fixed addresses at the cost of copying thousands of untouched rows (hundreds-fold bandwidth amplification), while dynamic `cudaMalloc` touches only 2 rows at the cost of changing virtual addresses and invalidating the captured CUDA Graph. Borrowing virtual-memory page-table indirection satisfies both constraints simultaneously: startup allocates two persistent tensors with **fixed base addresses**—an L1 `entry_map` storing 8-byte integer entry IDs and an L2 `slab` storing row payloads. Updating a row writes the new payload into a pre-leased L2 slot and updates one integer ID in `entry_map`, leaving both base addresses untouched (enabled automatically when a sparse table is at least `64 KiB` and updates at most 25% of its rows per step).

![Whole-table CoW amplifies bandwidth and dynamic cudaMalloc breaks fixed CUDA Graph addresses, whereas a static two-level pointer pool satisfies both](../assets/13-sparse-0-why.gif)

### 4.2 Single-step execution and `CUDA Event` asynchronous reclamation

Because the CUDA Graph launch grid is fixed across the batch, host-device coordination splits cleanly around graph replay:

- **Pre-replay leasing & in-graph scatter**: Before replay, the host pre-leases spare entry IDs per batch slot from a FIFO free queue up to the static per-step write bound. Inside the captured graph, a Triton `scatter` kernel writes new row payloads into the leased L2 entries and updates the corresponding L1 IDs, leaving shared unmodified rows (such as prefix-branched history entries) untouched; batch slots with no write on the current step pass sentinel `idx = -1` and are masked out in-kernel.
- **Post-replay `16B D2H` & `CUDA Event` reclamation**: After replay, multi-megabyte row payloads remain stationary in VRAM; only the displaced old IDs and unused pre-leased IDs (`16B` for two 8-byte integers) copy back asynchronously via `D2H` alongside a recorded `CUDA Event`. Once that `CUDA Event` semaphore completes and reclaims, the host Rust manager returns those IDs to the FIFO free pool without stalling the GPU stream.

![Single-step sparse write: in-graph Triton scatter updates L2 entries and L1 IDs while skipping -1 sentinels, followed by 16B D2H and CUDA Event async reclamation](../assets/13-sparse-1-step.gif)

### 4.3 Duplicate same-step writes and mid-step `abort` rollback

Sustained online serving must also close two lifecycle edge cases:

- **Multiple writes to the same logical row within one step**: If `step()` invokes `index_put` twice on the same index (`#31 → #35 → #38`), logging only the pre-step ID `#31` would leak intermediate entry `#35`. Recording every displaced ID sequentially into `displaced_eids` (`[#31, #35]`) ensures intermediate entries are reclaimed alongside the initial entry.
- **Mid-step `abort`**: If execution aborts prior to commit, the host manager discards the uncommitted L1 map update, restores the pre-step committed ID `#31`, and returns all newly leased entries (`#35`, `#38`) directly to the free pool.

![Logging all displaced IDs across duplicate same-step writes prevents leaks, while mid-step abort restores the prior committed ID and reclaims newly leased slots](../assets/13-sparse-2-edge.gif)

All two-level indirection and reclamation code is lowered automatically—any state tensor classified as sparse in Section 2 executes standard PyTorch `index_select / index_put` calls against this pool without source changes.

---

## 5. Static Analysis Boundaries and Checking with `pllm.explain`

Static dataflow tracing has explicit boundaries: Python `if` branches conditioned on runtime GPU tensor values cannot be resolved at startup and fall back safely to conservative CoW; likewise, workloads configured with lagged version retention or cross-request shared mutable state retain shadow pages to preserve correctness.

Running `pllm.explain(workload, cfg)` on a local CPU prints the resolved storage policy for every state tensor (auto-sparse pool, single-page in-place overwrite, or conservative CoW) and pinpoints the exact operator or configuration constraint responsible for any fallback.

Copy-on-Write itself was never a flawed design—outside an opaque function boundary, it remains the necessary default for multi-tenant safety. Piercing that boundary at startup with `torch.fx` exposes the time-varying algorithm's own dataflow and liveness invariants, letting compiler register coloring and two-level page tables reclaim the half of state memory previously spent insuring against the unknown.

---

### Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`v0.6.0`):

- **FX write contract & auto-sparse policy**: `pllm/execution/cross_step.py`, `pllm/execution/storage_policy.py`, `pllm/contracts/write_contract.py`
- **Single-page overwrite planner & Rust page ledger**: `pllm/execution/ptts/page_bundle_planning.py`, `pllm/execution/ptts/page_bundle.py`, `pllm/execution/preemption.py`, `rust/pllm_core/src/page_ledger.rs`
- **Triton native sparse kernels & async entry pool**: `pllm/kernels/sparse_entry.py`, `pllm/execution/ptts/sparse_entry_pool.py`
- **Benchmarks**: `doc/reference/measurements.toml`, `doc/examples/08_inplace_ttt.ipynb`
