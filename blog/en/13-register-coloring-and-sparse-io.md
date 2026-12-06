# Bringing Compiler Register Coloring to GPU VRAM Pools: Opening Up FX Graphs, O(2N) → O(N+1), and Triton-Native Sparse IO

> **TL;DR**: VRAM walls in stateful serving engines are often not a hardware shortage. They happen when the runtime treats user code as an opaque black box and reserves worst-case shadow memory for every request. Once startup `torch.fx` tracing exposes each state field's live range and write footprint, GPU memory allocation reduces to a familiar compiler problem: register graph coloring. Dead pages no longer need double-buffered shadows, and sparse tables that touch two rows per step no longer pay for full-tensor copies.

In standard LLM serving, model weights are frozen and read-only; Test-Time Training (TTT) instead attaches private parameters (**fast weights**) to each request and updates them on the fly as context arrives. After wiring a single-stream (`bs = 1`) TTT algorithm into a continuous-batching engine and seeing throughput triple, the next step seems straightforward: keep increasing `batch_size` and let throughput scale with it.

Unfortunately, once you run 4B In-Place TTT at 4,096- or 16,384-token contexts on a single GPU, the first bottleneck is not compute. It is the extra set of shadow pages reserved for **Copy-on-Write (CoW—cloning a fresh page before writing so the old page stays untouched)**.

Below is the to-scale HBM breakdown on a single 24 GiB RTX 4090 across three configurations:

![24 GiB RTX 4090 VRAM breakdown: 4 live plus 4 CoW shadow requests take 5.65 GiB, dropping shadows cuts bs=4 to 2.86 GiB and fits bs=8 in the same 5.65 GiB](../assets/13-regcolor-fig0.svg)

Follow the vertical `+5.65G` dashed line down the three rows:

- **Row 1 (Default CoW, `bs = 4`)**: The 4B base weights use 8.0 GiB. The live FP32 fast weights for 4 concurrent requests (`R0..R3`, blue) use `2.83 GiB`. Default Copy-on-Write keeps an additional red shadow page (`R0'..R3'`) for each request, doubling the state pool to `5.65 GiB`.
- **Row 2 (In-Place Reuse, `bs = 4`)**: Removing those 4 shadow pages frees `2.8G` on the right and brings the state pool down to `2.86 GiB` (49.4% less).
- **Row 3 (Reclaiming that budget for concurrency, `bs = 8`)**: Within the same `5.65 GiB` budget that previously held 4 live requests plus 4 shadow pages, the pool now holds 8 active requests (`R0..R7`). Throughput reaches **`234.38 tok/s`**, or **4.28×** the official single-stream baseline.

The algorithm author does not change any model math to get this. The question is why the engine had to reserve that extra copy of memory in the first place. Answering that starts with what the runtime sees at the boundary of `step()`.

---

## 1. Why an Opaque Step Function Costs $O(2N)$ Memory

Consider a common stateful step function. It combines two patterns: chunked fast weights (ordinary decode steps leave the large matrix `W` untouched and append one row to a buffer `tail`), and a sparse memory table (`tbl`) where each step updates only a few rows:

```python
def step(W: torch.Tensor, tail: torch.Tensor, pending: torch.Tensor,
         tbl: torch.Tensor, x: torch.Tensor, idx: torch.Tensor):
    row = tbl.index_select(0, idx)
    out = x @ W + row

    new_row = (row + 0.1 * x).tanh()
    new_tbl = tbl.index_put((idx,), new_row)

    new_tail = tail.clone()
    new_tail[pending : pending + 1] = x
    return out, (W, new_tail, pending + 1, new_tbl)
```

When a multi-tenant serving engine receives this pure function, why does it avoid writing in place? Comparing the two panels below shows the gap:

![Opaque step function forces full 2N CoW clones of every field versus X-rayed FX contract revealing exact per-field write footprints](../assets/13-regcolor-fig1.svg)

In **Panel A (Opaque Runtime)**, the engine sits outside `step()` and cannot see which fields actually mutate. At the same time, KV cache pressure can preempt a request at any step, and a side stream or snapshot may still read an earlier version. To stay safe, the engine assumes the worst case and reserves a full red shadow page for `W`, `tail`, and `tbl`, paying $2N$ memory on every step.

In **Panel B (FX View)**, the real write footprints are very different. `W` is read-only (0 copies). `tail` appends `+1` slice at `len`. The 16,384-row `tbl` modifies only 2 rows.

The issue is not that CoW is overly cautious. The issue is that the runtime lacks static information about what changes inside `step()`. How can the engine inspect that dataflow at startup without allocating real GPU memory? That is what `torch.fx.Graph` does.

---

## 2. Flattening Python into a Dataflow Graph: Two Steps Through `torch.fx.Graph`

`torch.fx.Graph` works in a direct way. At startup, it constructs zero-byte `FakeTensor` objects on CPU (shape and dtype metadata only, no GPU allocation), executes `step()` once, and records every operator and data edge.

Standard PyTorch hooks observe only module boundaries. `make_fx` unrolls Python loops and helper wrappers into a flat **Static Single Assignment (SSA)** graph. "Single assignment" simply means never reusing a variable name for a new value (rewriting `x = x + 1; x = x * 2` as `x1 = x0 + 1; x2 = x1 * 2`): because every node is assigned once, its inputs (`args`) and downstream readers (`users`) are unambiguous.

### 2.1 Clean code: building the graph and classifying fields

The short animation below shows the first pass. The right panel starts empty; as the highlight steps down the Python code on the left, `FakeTensor` builds SSA nodes in execution order and assigns each field an independent classification:

![FakeTensor tracing clean code: builds SSA nodes line by line and classifies W as 0-copy, tail as append, and tbl as sparse](../assets/13-fx-1-trace.gif)

Walking each input's downstream `users` to `output` yields three static facts:

- **`W: 0-COPY ✓`**: A green edge bypasses `x @ W` and connects `%W` directly to `output`, proving `W` is unchanged and can share its existing page.
- **`tail: APPEND ✓`**: `%tail` only appends past `len` (`PREFIX_APPEND`), leaving the committed prefix `[0 : len]` untouched.
- **`tbl: SPARSE ✓`**: `%tbl` is accessed only through single-axis `index_select` and `index_put`. When entry count $\ge 8$, payload $\ge 64\text{ KiB}$, and write ratio $\le 25\%$, it promotes automatically to the native sparse pool.

### 2.2 When a rule breaks: falling back on one field only

Clean code is easy to verify, but real code changes all the time. Suppose someone inserts a single whole-table sum `+ s = tbl.sum()` into `step()`. Watch how the verifier responds:

![Adding s = tbl.sum attaches red aten.sum to tbl and falls back to CoW on tbl only while W and tail stay intact](../assets/13-fx-2-failclosed.gif)

A red `aten.sum!` node immediately branches off `%tbl`. Because summing the full table breaks the sparse-index contract, **only `tbl` falls back to conservative `tbl: CoW ✕`, while `W: 0-COPY ✓` and `tail: APPEND ✓` stay intact**. Whenever any field hits a dense read (`mm`, `view`, `sum`, `reshape`) or an unbounded write count, fallback is isolated to that field alone.

The engine now knows exactly how every field is written. The next question is how the runtime turns those facts into half the state-pool VRAM—going from $O(2N)$ to $O(N+1)$—without breaking abort safety or concurrent snapshots.

---

## 3. Register Graph Coloring in the State Pool

Compilers settled the underlying allocation rule forty years ago (Chaitin, 1981): hundreds of variables do not require hundreds of physical registers. The span from when a value is written to the last moment anyone reads it is its **live range**. Connect any two variables whose live ranges overlap in time (an **interference graph**), and only connected variables need separate slots; if the old value dies before the new one is written, they can share one physical slot.

Compare the negative and positive cases side by side:

![Live-range positive vs negative comparison: overlapping lifetimes under lag > 0 require 2 physical slots, whereas disjoint lifetimes fold v1 directly into v0's slot](../assets/13-color-0-liverange.gif)

- **Left (Negative example — overlapping lifetimes)**: When a lagged reader (`lag > 0`) or side stream still reads `v0` while the main step writes `v1`, both versions are alive simultaneously and must occupy 2 slots (`2N`).
- **Right (Positive example — disjoint lifetimes)**: Once the forward op finishes reading `v0` and no other reader holds it, `v0` dies immediately, allowing `v1` to reuse `Slot 0` (`1×N`).

Compressing a state pool from $O(2N)$ to $O(N+1)$ removes the blanket assumption that old and new versions always overlap. Moving this into a multi-tenant serving engine breaks down into three concrete questions.

### 3.1 How dropping shadow pages doubles batch size

Start with the memory budget. Picture a fixed 4-slot pool (`Slot 0..3`). Under default CoW, `R0` and `R1` occupy `Slot 0, 1`, while their red shadow pages `R0'` and `R1'` fill `Slot 2, 3`, leaving `R2` and `R3` stuck in `BLOCKED (OOM)`.

For workloads like In-Place TTT that satisfy four static conditions—request-local state, `history == 0`, no side streams, and `reset` KV preemption—`v0` is dead once the forward pass reads it. With `ExecutionOptions(allow_in_place_overwrite=True)`, watch what happens to those 4 slots:

![In a 4-slot pool, CoW blocks R2 and R3; enabling in-place reuse folds v1 onto Slots 0 and 1 and admits R2 and R3 into Slots 2 and 3](../assets/13-color-1-batch.gif)

The shadow pages disappear, `v1` overwrites `Slot 0, 1` in place, and the freed `Slot 2, 3` immediately admit `R2` and `R3`—doubling concurrency from `bs = 2` to `bs = 4` in the same 4 slots.

### 3.2 What happens if an in-place append aborts mid-step

Reusing a slot raises an immediate safety question: for an append buffer like `tail`, what happens if an in-place write aborts halfway through?

Look at a single `tail` page carrying the green `ref = 1 (SOLE)` badge (no external reader holds a reference). The short animation below runs a commit followed by an abort:

![Sole-owner ref=1 tail page: writing t3 and committing moves len from 3 to 4; writing t4 and aborting freezes len at 4 and keeps the tail invisible](../assets/13-color-2-abort.gif)

First, `t3` writes at `[3]` and `COMMIT ✓` advances `committed len` from `3` to `4`. Next, `t4` writes at `[4]` and hits `ABORT ✕`: the red pointer stays at `committed len = 4` and `[4..7]` is masked off. Uncommitted data stays invisible to readers with no copy rollback.

### 3.3 What happens if an external snapshot pins the page

Writing in place is safe while `ref = 1`. What if an external snapshot reader (or prefix-shared request) pins the page right before the write?

Before every write, the runtime checks the page's reference count in the Rust ledger:

![External Snapshot Reader pins Page A raising ref to 2; the sole-owner guard automatically forks private Page B for t4 while keeping Page A intact](../assets/13-color-3-fork.gif)

When the purple `Snapshot Reader` pins `Page A`, the reference count switches to `ref = 2 (SHARED)`. When the writer tries to append `t4`, the guard detects `ref > 1` and forks a private `Page B (ref = 1)` for `t4 ✓`. `Page A` stays intact for the snapshot reader.

One trade-off applies to full-matrix cross-chunk overwrites (`W_fast`, $2N \to N$). Without a shadow copy, normal decoding and `reset` KV preemption stay 100% token-identical to CoW, but a rare mid-step CUDA fault cannot roll back in place. pLLM handles that with **poison-on-abort**: it marks and reclaims only the failed request without affecting healthy requests in the same batch.

Measured on a single 24 GiB RTX 4090 (vLLM 0.32.0, CUDA graphs ON, 4B In-Place TTT, prompt 4096, 256 greedy tokens, 2026-12-04):

| Configuration | Batch Size | State Pool VRAM | Throughput (tok/s) | vs. Official `bs=1` |
| --- | --- | --- | --- | --- |
| Official Hugging Face (single stream) | `bs = 1` | — | `54.79` | `1.00×` |
| pLLM v0.6.0 single-request (FP32) | `bs = 1` | — | `79.45` | `1.45×` |
| pLLM v0.6.0 default CoW | `bs = 4` | `5.65 GiB` | `185.11` | `3.38×` |
| pLLM v0.6.0 in-place overwrite | `bs = 4` | **`2.86 GiB` (−49.4%)** | `178.00` | `3.25×` |
| pLLM v0.6.0 in-place overwrite | `bs = 6` | **`4.26 GiB`** | `206.65` | `3.77×` |
| pLLM v0.6.0 in-place overwrite | **`bs = 8`** | **`5.65 GiB`** | **`234.38`** | **`4.28×`** |

In the same run, `Qwen2.5-7B-Instruct` at 128 concurrent online-training streams (ESamp, native baseline `6,034 tok/s`) holds `5,882 tok/s` (`97.5%`, train-only) and `5,811 tok/s` (`96.4%`, train plus guided sampling).

That covers dense fast weights (`W_fast`) and append buffers (`tail`). Returning to the step function from Section 1, one field remains: the 16,384-row sparse memory table `tbl`, which updates only 2 rows per step and still has to run inside a frozen CUDA Graph. That leads directly to Section 4.

---

## 4. Triton-Native Sparse IO: A Two-Level Pool Inside a Frozen CUDA Graph

You cannot put a dynamic hash table or `cudaMalloc` inside the decode loop because a frozen CUDA Graph requires static base addresses, static launch grids, and zero host synchronization or dynamic allocation inside the graph.

Instead, pLLM splits the sparse table into two fixed-base tensors paired with pre-step leasing and off-graph async reclamation. Again, we look at the normal path and the edge cases separately.

### 4.1 The normal step: static scatter, shared entries, and `16B` reclamation

The L1 `entry_map` stores 8-byte `int64` entry IDs, with unwritten cells pointing to `#0`. The L2 `entries[eid]` slab holds actual payloads, allowing multiple slots to share one physical entry (`S0[1]` and `S1[1]` both point to purple `#14`).

Before the step starts, the host pre-leases `#31` (for `S1`) and `#32` (for `S2`). Watch the graph step and commit complete together:

![Step 1 normal sparse write: Triton scatter writes #31 and swings S1 pointer while keeping shared #14 intact, skipping S2 sentinel -1, and reclaiming #29 and #32 via 16B D2H](../assets/13-sparse-1-step.gif)

1. **Static-grid scatter inside the graph**: The Triton `scatter` kernel writes the new payload into `#31` and swings `S1[2]` from `#29` to `#31`. Shared `#14` stays untouched; `S2` skips cleanly on sentinel `idx = -1`, leaving `#32` unused.
2. **`16B` async reclamation at commit**: No payload crosses PCIe. Only the `16B D2H + Event` channel copies displaced `#29` and unused lease `#32` to the CPU Rust `SlotLedger`. When the CUDA Event completes, the non-blocking FIFO returns `#29` and `#32` side by side to `free pool`.

### 4.2 Two real edge cases: duplicate writes and mid-step aborts

Once the happy path works, two edge cases are where static-graph sparse pools usually break:

- **Writing the same slot twice in one step**: If `S1[2]` updates `#31 → #35 → #38` within a single step, logging only the pre-step `#31` would leak `#35` permanently.
- **Aborting before commit**: If the step fails after writing, old pointers must be restored and unused leases returned.

The animation below walks through both cases back to back:

![Step 2 edge cases: duplicate write #31->#35->#38 logs both #31 and #35 to avoid leaks, then ABORT restores #31 and returns #35 and #38 to free pool](../assets/13-sparse-2-edge.gif)

In the first half, `write #1` logs `#31` and `write #2` appends intermediate `#35` into `displaced_eids` (`[#31, #35]`), leaking nothing. In the second half, `ABORT ✕` restores `S1[2]` back to committed blue `#31 (RESTORED ✓)`, and both private leases `#35` and `#38` return side by side to `free pool`.

Users never hand-write this pool. Any field classified as `INDEXED_SPARSE` in Section 2 lowers to it automatically.

With FX inspection, register coloring, and sparse IO all in place, one practical question remains: when you bring your own algorithm, how do you verify which tier each field actually landed on?

---

## 5. Boundaries and Inspectability

Static analysis has clear limits. Python `if` branches that depend on GPU tensor values fall back to the conservative path. Workloads that need `publish_lag > 0` multi-version overlap, side streams, or cross-turn shared `ROUTE` state automatically disable single-page overwrite.

To check your own workload before touching a GPU, run `pllm.explain(workload, cfg)` on a laptop CPU. It reports whether each field landed on auto-sparse, single-page overwrite, or conservative CoW, along with the exact operator or constraint behind any fallback.

Bringing register coloring to GPU state pools does not rely on new hardware. It simply stops a blind runtime boundary from discarding lifetime facts that were already known at startup.

---

### Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) (`v0.6.0`):

- **FX write contract & auto-sparse policy**: `pllm/execution/cross_step.py`, `pllm/execution/storage_policy.py`, `pllm/contracts/write_contract.py`
- **Single-page overwrite planner & Rust page ledger**: `pllm/execution/ptts/page_bundle_planning.py`, `pllm/execution/ptts/page_bundle.py`, `pllm/execution/preemption.py`, `rust/pllm_core/src/page_ledger.rs`
- **Triton native sparse kernels & async entry pool**: `pllm/kernels/sparse_entry.py`, `pllm/execution/ptts/sparse_entry_pool.py`
- **Benchmarks**: `doc/reference/measurements.toml`, `doc/examples/08_inplace_ttt.ipynb`
