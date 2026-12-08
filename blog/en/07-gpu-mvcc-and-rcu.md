# Lock-Free MVCC and Asynchronous RCU in GPU Memory: Fixed-Base Field Pools, Redirect-on-Write, and Event Grace-Period Reclamation

> **TL;DR**: Companion post [#11](11-ptts-beyond-paged-attention.md) distilled stateful inference workloads into PTTS's three abstract primitives; turning that abstraction into a production GPU runtime is a concurrency engineering problem. Carrying in-place mutations (`param.add_()`) into continuous batching collapses historical snapshots, active reads, and in-flight writes onto one physical address, whereas host mutexes or `event.synchronize()` serialize asynchronous GPU streams. Bringing database MVCC and kernel RCU into fixed-base field pools—publishing immutable version roots via fused Redirect-on-Write, backed by a lock-free generation ledger and two-tier `CUDA Event` grace-period reclamation—isolates concurrent readers with zero host synchronization and zero extra slack pages. On `Qwen2.5-7B` at 128-way concurrency, rank-4 online updates consume `110 MiB` of state-pool VRAM while sustaining `97.4%` of stateless throughput.

In companion post [#11](11-ptts-beyond-paged-attention.md), we distilled activation probes, live steering, and test-time adaptation into PTTS's three orthogonal primitives. Turning that abstraction into a real GPU runtime under continuous batching—without host synchronization, without breaking frozen CUDA Graphs, and without corrupting state across KV preemption—is where the concurrency engineering begins.

In a single-request research script, online parameter updates are not a concurrency problem. You keep mutable tensors in `states[req_id]`, run `param.add_(delta)` in place after each step, and delete the entry when decoding ends.

Move that pattern into a production continuous batching engine, and in-place mutation breaks four runtime invariants at once:

1. **Frozen CUDA Graph virtual base addresses**: CUDA Graph warmup freezes the raw virtual addresses accessed by captured kernels. Dynamically allocated per-request dictionary tensors cannot enter captured decode loops.
2. **Main/side CUDA Stream torn reads**: Overlapping backward passes and `AdamW` updates with the next decode step requires running training on a `side` stream concurrently with the `main` forward stream. Mutating a shared slot in place exposes half-written weights to the forward kernel; adding a mutex serializes both streams.
3. **Mid-stream hot-reload drift**: If an operator overwrites a shared steering vector in place while an SSE request is mid-response, the output distribution shifts abruptly mid-sentence.
4. **Corrupted KV preemption replays**: Under KV pressure, the scheduler may evict a request at step 50 and later re-prefill it from token 0. In-place updates have already overwritten step 0's initial weights, so recomputing token 0 under step-50 weights diverges from the pre-eviction trajectory.

Patching these four failures separately—static buffers for graphs, ping-pong buffers for dual streams, blocking queues for hot reloads, and backup clones for preemption—yields coupled ad-hoc state machines that conflict under load.

Beneath the surface, all four stem from one root conflict: **at any instant along an asynchronous timeline, concurrent readers need distinct point-in-time snapshots of the same logical state**. In-place mutation erases the time dimension, collapsing historical baselines, committed reads, and in-flight writes onto one physical address.

CPU systems software solved this decades ago with database **Multi-Version Concurrency Control (MVCC)** and OS kernel **RCU (Read-Copy-Update)**. Published versions are immutable; writers allocate fresh slots and atomically swing a version root; retired slots wait out a **Grace Period** until all concurrent readers finish. Porting MVCC and RCU onto an asynchronous GPU with frozen CUDA Graphs and cross-process IPC requires solving five concrete engineering problems.

---

## 1. Fixed-Base Field Pools: Redirect-on-Write and Selective Historical Pinning

As introduced in [#11](11-ptts-beyond-paged-attention.md), PTTS allocates one persistent contiguous tensor `pool[capacity, *field_shape]` per state field at startup, keeping virtual base addresses constant for CUDA Graphs. Each axis-0 index `slot_id` is one whole-field page, and a **`VersionRoot`** is physically just a tuple of integer slot IDs across fields.

### 1.1 Zero-copy field sharing and fused Redirect-on-Write

With whole-field slots in place, the naive MVCC update is Copy-on-Write (CoW): copy the old slot into a fresh slot, then mutate the fresh slot in place. That pays an extra full-page HBM read/write round-trip on every single update.

Factoring version roots per field removes redundant copies in two ways. First, untouched fields (such as `bias` during a `weight`-only update) keep their existing `slot_id` in the new `VersionRoot` and increment their holder count, sharing storage zero-copy. Second, for full-tensor writers like `AdamW`, a fused paged `AdamW` kernel loads old weights and moments directly from `sources[#0]` into registers and writes updated values straight to leased `dest[#3]`. This **Redirect-on-Write** eliminates the pre-copy HBM round-trip; only partial-row writers opt into explicit pre-copy.

![Fixed-base field pools sharing untouched bias zero-copy while paged AdamW redirects updates from source slot 0 straight to destination slot 3](../assets/07-mvcc-cow.gif)

### 1.2 Selective historical pinning: cutting 30% of optimizer momentum VRAM

Memory pressure appears immediately if every field retains multi-step history uniformly. One `AdamW`-trained parameter carries four fields: `weight`, `step`, `exp_avg`, and `exp_avg_sq`. Pinning all four across the lag window wastes substantial VRAM on optimizer state.

Inspecting actual readers reveals a sharp asymmetry. Main-stream forward inference only reads `weight`, and KV preemption rollback only restores initial version `v0`'s `weight`. No external reader ever inspects historical optimizer moments; the side-stream trainer consumes them strictly at zero lag (`lag = 0`) from the latest version.

The ledger therefore tracks a per-field boolean mask `pinned`. Historical snapshot pins retain only parameter fields, releasing old optimizer slots immediately after each update. Regardless of how wide the cross-step lag window grows, all three `AdamW` auxiliary fields stay capped at **2 slots** per request lineage (1 read + 1 write), cutting state-pool VRAM by roughly **30%**.

![Selective historical pinning retains parameter versions across the lag window while capping unpinned optimizer momentum fields at 2 physical slots](../assets/07-mvcc-pin-mask.svg)

---

## 2. Control/Data Plane Split: Lock-Free Generation Ledger and ABA Detection

With physical pools fixed, host-side bookkeeping becomes the next bottleneck. Small-model decode steps finish in a few milliseconds; tracking hundreds of slot reference counts through Python objects and thread mutexes quickly caps batch throughput.

The runtime therefore enforces a strict **control-plane / data-plane split**. Python holds only heavyweight GPU handles (field pool tensors and a `torch.cuda.Event` pool). All ownership and lifecycle metadata live in a single-threaded, lock-free Rust flat-array ledger—marked unsendable across threads to eliminate mutexes altogether while releasing Python's GIL during batch scans:

```rust
pub(crate) struct Pool {
    pub width: usize,
    pub capacities: Vec<usize>,
    offsets: Vec<usize>,
    holders: Vec<i64>,            // Logical refcount (historical pins + latest root + active write)
    generations: Vec<i64>,        // Allocation generation: increments whenever holders drops to 0
    fences: Vec<(i64, Vec<bool>)> // Hardware grace periods: (uncompleted Event ID, guarded slot bitmap)
}
```

Reference counts alone are not enough. The ledger maintains a parallel `generations` array to catch **ABA stale-slot aliasing** at the pool boundary. Suppose a lifetime bug leaves upper-layer code holding an expired handle `PageSlot(slot=3, gen=12)` after release; meanwhile slot `3` reaches `holders == 0` and gets reassigned to active tenant request B.

Without generation tags, dereferencing `slot=3` succeeds without any bounds error, silently reading or corrupting request B's private weights. By incrementing `generations[index] += 1` whenever `holders` drops to zero and asserting `holders >= 1 && generations == gen` at every tensor-view entry, stale handles fail fast before touching another tenant's data.

Paired with lazy receipt sweeping—leaving completed release receipts queued instead of polling events every step, and sweeping only when free slots run low—128-way concurrent bookkeeping takes **`181 µs`** for `prepare_transition`, **`82 µs`** for `publish`, and **`58 µs`** for `release`.

---

## 3. RCU Grace Periods on Asynchronous GPUs: Two-Tier Reclamation and Boundary Fences

In CPU memory, `holders == 0` means the slot can be overwritten immediately. On an asynchronous GPU, dropping `holders` to `0` on the host only means the CPU finished enqueuing stream commands; device kernels may still be touching that physical slot. Calling `event.synchronize()` on the host before every reuse stalls the CPU launch pipeline.

### 3.1 Two-tier non-blocking allocation (`ready` vs. `reuse`)

To reclaim slots safely without stalling the host, the allocator scans logically free slots (`holders == 0`) against active `fences` bitmaps in **two non-blocking tiers**:

- **Tier 1 (`ready` slots)**: `holders == 0` and absent from every uncompleted `CUDA Event` bitmap in `fences`. Prior GPU kernels have finished; the allocator returns the slot immediately with zero CPU or GPU wait.
- **Tier 2 (`reuse` slots)**: `holders == 0`, but still guarded by an uncompleted `CUDA Event` (such as `Event #42` on an earlier stream). The allocator still returns the slot immediately without host blocking, attaching `waits = [Event #42]`. The writer stream simply enqueues a device-side `writer_stream.wait_event(event_42)` ahead of its write kernel.

This handoff yields a tight capacity invariant: **the state-pool budget reserves zero extra slack pages for in-flight GPU kernels**. Slots become reallocatable the instant logical ownership ends, while hardware event fences enforce cross-stream ordering on device.

![Two-tier non-blocking reclamation handing out idle ready slots directly and ordering in-flight reuse slots via device-side wait_event with zero host synchronization](../assets/07-rcu-grace.gif)

### 3.2 Mid-step `abort` fences and cross-process `CUDA IPC` reclamation

Zero-slack reuse stays sound across failure and process boundaries only if every asynchronous path closes its hardware grace-period fence before releasing logical ownership.

The first subtle hazard is **mid-step `abort(token)`**. A state transition may abort due to an operator error or a false runtime predicate. Even then, `abort(token)` must record a `CUDA Event` on `token.stream` and register it in `fences`, differing from `publish(token)` solely in setting `aborted = True` so the new version root stays unpublished. Microseconds before the host aborts, write kernels may already sit in `token.stream`'s hardware queue; returning the slot unfenced would race still-running aborted writes against the next tenant. Likewise, every newly bound CUDA Stream invokes `tensor.record_stream(stream)` on backing pool tensors so asynchronous teardown never lets PyTorch's caching allocator free HBM prematurely.

The second boundary is **cross-process `CUDA IPC` zero-copy borrowing**. In multi-process ingestion pipelines, an upstream process exports read-only pinned pages over `CudaIpcStorage` to an inference worker. Local stream completion gives no guarantee that the remote OS process has finished reading. `release_pin` therefore parks the receipt in `pending_releases` until both the local `CUDA Event` and stream-synchronized pipe `ACK`s from all remote borrowers arrive. If a remote peer crashes or disconnects without returning an `ACK`, the ledger permanently quarantines those slots and fail-stops rather than overwriting live IPC-mapped HBM.

---

## 4. Dual-Stream Lagged Pipelining (`publish_lag`) and Deadlock-Free Capacity Bounds

With non-blocking reclamation solved, pipeline scheduling must decouple main-stream decoding from side-stream updates and establish an exact deadlock-free capacity bound.

Online loss computation on the side stream cannot start until step $n$ commits its sampled token (`token.commit`), right as the main stream enters step $n+1$'s forward pass. Enforcing zero visibility lag (`publish_lag = 0`) forces step $n+1$ forward to wait for step $n$'s backward and optimizer kernels, serializing both streams.

Allowing a one-step visibility lag (default `publish_lag = 1`) decouples both streams lock-free. Step $n+1$ forward reads `v1` committed at the step boundary, and step $n+2$ forward reads `v2`. Meanwhile, the side-stream trainer reads `(latest, 0)` to chain `v1 → v2 → v3` back-to-back without dropping a single gradient step.

![Dual-stream publish_lag=1 timeline running main-stream forward steps back-to-back while overlapping side-stream chained parameter updates](../assets/07-mvcc-dual-stream.svg)

At peak concurrency, the exact physical slot budget guaranteeing zero deadlocks or exhaustion is:

$$\text{Per-request parameter slots} = (1 + H + W) \times N_{\text{max\_seqs}}$$

Each term maps to one lifecycle role:

- **`1`**: The version pinned by the active forward step.
- **`H`**: The lagged retention window (`H = publish_lag`). Because the newest slot among these `H` versions is already the latest published root, the published root needs no extra `+1`; retiring requests also share lag quota with newly admitted requests that have no prior history yet.
- **`W`** (`0` or `1`): The private in-flight write slot on the side stream.

For live-updatable shared `InstanceState` pinned at request admission, the worst case has every active request holding a distinct historical `import_state` snapshot, bounding total slots at $1 + H + 1 + N_{\text{max\_seqs}}$.

---

## 5. Causal KV Preemption Boundaries and Scaling Limits

When KV pressure forces the scheduler to evict a request at step 50 and later re-prefill from token 0, the state manager must decide statically whether to preserve evolved parameters (`keep`) or rewind to admission snapshot `v0` (`reset`).

### 5.1 Preemption rollback resolution via set intersection (`keep` vs. `reset`)

Five lines of static set intersection between model-applied state bindings and graph-rewritten resources define the exact rule:

```python
applied = {b.resource for b in (*spec.overlay_bindings, *spec.activation_bindings)}
custom = any(not rewrite.patch for rewrite in sites)
return "reset" if (applied & _rewritten(graph)) or custom or probe.custom_attention or adaptive else "keep"
```

The criterion tracks one causal boundary: **whether the state alters trunk K/V activations**.

- **Never alters trunk K/V (`keep`)**: Workloads like side-stream online distillation read hidden states and steer only final logits. Re-prefilling the first 50 tokens reproduces the exact same trunk K/V activations, so 50 steps of learned weights remain valid while a token-position frontier filters replayed tokens to avoid duplicate training.
- **Mutated online and applied inside trunk layers (`applied & _rewritten(graph)` non-empty → `reset`)**: Token 10's K/V activations were computed under `v10`; replaying tokens 0..50 under `v50` would shift historical K/V. The runtime pins `v0` at admission and rewinds the version root to `v0` upon eviction so state re-evolves deterministically.
- **In-model static imported state (`in applied`, `not in _rewritten` → `keep`)**: An adapter imported via `StateImport` before admission and never rewritten during decoding yields an empty intersection, resolving to `keep` without unnecessary rollback.

### 5.2 Precision rules, measured throughput, and boundaries of whole-field pools

For numerical stability across long contexts, cross-chunk recurrence accumulators and optimizer-updated parameters promote automatically to `float32`. On a 32k-token, 64-token-chunk recurrence benchmark, `float32` holds relative error at $3.7 \times 10^{-4}$ versus $1.4 \times 10^{-1}$ in `bfloat16`—nearly three orders of magnitude lower drift.

On `Qwen2.5-7B` at 128-way concurrency running rank-4 per-request online `AdamW` updates (`publish_lag = 1`: 384 parameter slots and 256 optimizer slots), the entire state pool takes **`110 MiB`** of VRAM and sustains **`97.4%`** of stateless baseline throughput.

Upfront whole-field reservation still has clear physical limits. Hosting 6-layer full-rank `[2560, 9728]` fast weights per request on a 4B model consumes **`5.6 GiB`** across 4 concurrent requests (8 version roots). Updating 2 rows of a multi-thousand-row memory table triggers whole-field write amplification. External `import_state` updates outpacing slow-client snapshot drain raise non-blocking `WindowBackpressure` rather than overwriting pinned history.

In `v0.6.0`, the compiler addresses the first two scaling limits with specialized lowering paths. Request-private dense chunk updates under `reset` preemption (such as 4B In-Place TTT) can opt into `ExecutionOptions(allow_in_place_overwrite=True)` with `Poison-on-Abort` to halve reservations from $2N$ to $N$ slots: `bs = 4` state memory drops from `5.65 GiB` to `2.86 GiB`, fitting `bs = 8` at `234.38 tok/s` within `5.65 GiB`. Single-axis sparse row updates lower automatically to a GPU-native static two-level `SparseEntryPool`, eliminating whole-field write amplification at the source.

---

## Codebase Map

Corresponding implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Lock-free Rust generation slot ledger & versioned page tracking**: `rust/pllm_core/src/slot_ledger.rs`, `rust/pllm_core/src/page_ledger.rs`
- **Fixed-base field pools, Redirect-on-Write & async `CUDA Event` / `CUDA IPC` transitions**: `pllm/execution/ptts/page_bundle.py`, `pllm/execution/ptts/page_bundle_planning.py`
- **Causal KV preemption `keep` / `reset` resolution**: `pllm/execution/preemption.py`
- **`v0.6.0` static two-level sparse entry pool & single-page overwrite extensions**: `pllm/execution/ptts/sparse_entry_pool.py`, `pllm/kernels/sparse_entry.py`
