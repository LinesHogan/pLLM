# pLLM Internal Primitives & CUDA Graph Compatibility Inventory

> **Audience**: Internal contributors and coding agents extending `pLLM` (`pllm/kernels`, `pllm/execution`, `pllm/contracts`, `rust/pllm_core`).  
> **Purpose**: Single source of truth for what atomic capabilities already exist, their physical invariants, CUDA Graph compatibility, applicability scope, anti-patterns, and **implemented-but-under-wired hooks**—so new features reuse existing machinery instead of reinventing or colliding with it.

---

## 0. The Four Laws of CUDA Graph Compatibility in pLLM

Grounded in `pllm/execution/step_capture.py` and `pllm/execution/cuda_graph.py`, any GPU execution primitive that must run inside vLLM's captured forward graph or `StepCapture` must satisfy:

1. **Zero D2H sync & zero host dynamic control flow**: Never call `.item()`, `.tolist()`, `bool(tensor.any())`, or Python `if/for` branches driven by GPU tensor values.
2. **Static base pointers, static shapes, static launch grids**: Pool base addresses (`pool.data_ptr()`), tensor shapes, and kernel launch grids are baked at capture time. Per-step variation travels strictly as fixed-size integer/pointer entries staged by host `PinnedStaging` into a fixed device `step_table` before replay (or indirect pointer descriptors via `pllm::gather_rows`).
3. **Sentinel masking (`slot < 0`) + static upper bounds instead of dynamic allocation**: Inactive lanes/destinations use sentinel `-1`; kernels guard stores with `if dst >= 0:` (or `masked_fill(~active, -1)`). Never dynamically allocate/free GPU storage inside capture; host PTTS pre-allocates slots/entries from bounded pools before replay.
4. **Device-side dynamic skipping has two tiers**:
   - *Fine-grained (per-row / per-entry)*: predicate inside Triton kernels or `torch.where`.
   - *Coarse-grained (skip whole heavy subgraphs)*: wrap in `device_branch(predicate)` (`pllm/execution/cuda_graph.py:34`, CUDA 12.4+ Conditional IF node). Because uncaptured warmup runs bodies unconditionally, **every write inside `device_branch` must also be device-masked** (e.g. `dst.masked_fill(~pred, -1)`).

**Compatibility Levels Used Below**:
- **Native**: Capturable directly inside `CUDAGraph` with fixed grid and zero host sync.
- **Conditional-Node**: Capturable inside `CUDAGraph` wrapped in `conditional_graph_pool(pool)`; uses CUDA Graph IF nodes (`device_branch`).
- **Eager-Only**: Requires host branching, dynamic shapes, `.item()`/`.tolist()`, or stream sync; runs only outside CUDA Graph replay.
- **CPU-Only**: Host bookkeeping, Rust ledger calls, planning, or CPU-only storage.

---

## Lowering: logical declarations, whole-program analysis, physical synthesis

`lower_workload()` uses the same three stages for model build, specialization,
explanation and host compilation:

1. **Logical declaration.** `TensorDeclaration.state()` registers immutable
   `LogicalStateSchema` / `LogicalFieldSpec` records from `logical_state.py`.
   Effects and operations declare their inputs and writes; residuals retain
   skeleton `StepMemory` values. Shapes and dtypes are available immediately.
   Reading `declaration.layouts` raises until physical synthesis finishes.
2. **Whole-program analysis.** `analyze_step_memories()` traces functional
   transitions over logical tensors. `storage_policy.analyze_field_accesses()`
   combines residual, overlay and authored task writers and readers into
   `FieldAccessSummary`. Unknown reads remain conservative. Functional entry
   reads accept `index_select` and single-axis indexing; dense consumers such as
   `sum`, `mm`, `view` and `reshape` block automatic sparse storage.
3. **Physical synthesis and binding.** The pure `synthesize_physical_layouts()`
   returns `TensorLayoutRequest` and per-field `FieldStorageDecision` records.
   `finalize_layouts()` installs them, then `finalize_step_memories()` attaches
   recurrence, sparse axes and copy policy. Pretrained validation and composition
   signing finish before funding, backend planning or resource reservation.
   Composition finalization binds batch fields and feed routes; `finish()` only
   reads the completed declaration and has no mutation side effects.

`Field(shape)` means automatic storage; `Field(shape, dense=True)` forces dense
storage. `sparse_dim=d` explicitly chooses entry storage and retains fallback
warnings. Automatic promotion requires every writer to use bounded indexed writes
on the same axis, no dense reader, at least 8 entries and 64 KiB, a maximum write
ratio of 25%, no packed optimizer and no tensor-parallel sharding on that axis.
Decisions retain `explicit`, `inferred`, `dense_default`, `dense_forced` or
`blocked_fallback` provenance. `pllm.explain` reads those decisions directly.
Sparse storage still retains dense fallback backing; promotion is not a promise
that reserved dense bytes disappear.

`contracts/write_contract.py` defines two closed frozen dataclass unions:

- `FieldWriteMode`: `InPlaceWrite`, `OverwriteWrite`,
  `PrefixAppendWrite(length_field, capacity, zero_tail)` and
  `IndexedSparseWrite(dim, max_writes)`. Only the variants that need a payload
  contain that payload. `IN_PLACE`, `OVERWRITE`, `PREFIX_APPEND` and
  `INDEXED_SPARSE` keep call sites concise.
- `CopyPolicy`: `CopyAll`, `CopyOnly(fields)` and `DeferCopies`.
  `WriteContract.copy_policy` derives preservation requirements;
  `TensorOperation.copy_policy` holds the resolved policy without inheritance
  through `None`. The arena compatibility bridge alone translates to legacy
  tuples, `"defer"` or `None` (where `None` means copy all).

The contracts layer does not import execution or kernels. Logical declarations
contain no physical pool decisions; policy synthesis constructs no runtime pools.

## 1. Triton Kernels & Custom Ops (`pllm/kernels/`)

| Primitive | Entry (`file:line`) | Physical Contract & Invariants | CUDA Graph | Scope (When to Use) | Anti-Patterns (When NOT to Use) |
| --- | --- | --- | --- | --- | --- |
| `pllm::copy_pages` | `pllm/kernels/page_copy.py:29` | `mutates_args={"destination"}`; copies `source[sources[r]] -> destination[destinations[r]]` for `dst >= 0`; `block=2048` CUDA, `index_copy_` CPU | **Native** | Masked scatter-copy into/between PTTS pools | Non-contiguous inner width (`stride(0)` only) |
| `pllm::append_tail` | `pllm/kernels/page_copy.py:112` | `mutates_args={"pool","bounds"}`; `pool[slots, cap, width]`, `bounds[slots, 2] = [gen, dirty]`; skips `dst < 0`; tracks `prev_gen == gen - 1 \| prev_gen == gen`; **already skips `[0, length)` copy when `src == dst`** (`L72`, CPU `L105`); appends row at `length`, zeroes `(length, max(length+1, dirty))`, commits bounds | **Native** | Append 1 decode row into fixed-capacity contiguous tail buffer without full-page zeroing | Non-3D or non-contiguous inner pages |
| `pllm::clear_tail` | `pllm/kernels/page_copy.py:174` | `mutates_args={"pool","bounds"}`; zeroes `pool[dst]` and resets `bounds[dst, 1] = 0` for `dst >= 0` | **Native** | Clear completed chunk tail inside `device_branch(complete)` | CUDA and CPU both handle every destination lane |
| `pllm::sparse_entry_gather`, `pllm::sparse_entry_scatter`, `pllm::sparse_entry_materialize` | `pllm/kernels/sparse_entry.py` | Stable two-level `[slot, logical ID] -> physical entry` maps; int64 address arithmetic; exact zeros for negative read slots/IDs; scatter mutates entries, map and replaced IDs in two launches; sequential per-lane replacements retain every displaced ID, including duplicate writes | **Native**; CPU references + fake registrations | Private distinct new IDs and destinations; no cross-lane destination/source aliasing; IDs must be negative or in range. Only payloads within each entry must be contiguous |
| `pllm::gather_rows` | `pllm/kernels/page_copy.py:206` | `descriptor = [data_ptr, stride0, stride1]` packed in step table; dereferences raw GPU pointer inside Triton | **Native** | Read per-step changing row buffers (`input_tokens`, `base_logits`, `sampled_tokens`) without invalidating CUDA graph | Caller must keep backing tensor alive through replay; 2D-strided only |
| `pllm::host_rows` | `pllm/kernels/page_copy.py:240` | Reads 2D UVA pinned-host table `[height, width]` using GPU `int64` indices (handles `< 0`); persistent grid capped at `max(1, sms // 4)` | **Native** | Zero-copy UVA host table gather without starving model SMs (`HostGather` rewrites indexing to this) | **No CPU guard**: unconditionally calls `torch.cuda.get_device_properties` |
| `prepend_rows` / `chunk_capacity` | `pllm/kernels/page_copy.py:294-314` | Device-indexed `[tail, value, zero]` gather of static `chunk_capacity(rows, chunk)` rows | **Native** | Fixed-shape chunk prefix assembly without host read of `length` | Dynamic output lengths |
| `pllm::paged_dense_mv` | `pllm/kernels/paged_projection.py:75` | Projects `inputs[rows, features]` against `pool[slots[r]]` (`[pages, outputs, features]`); writes exact `0` when `counts[r] <= 0 \| slots[r] < 0`; `int64` pool offsets | **Native** (CUDA non-fp64) / **Eager-Only** (CPU or CUDA fp64) | Decode-batch per-request dense carry readout without gathering weight matrices | **Hazard**: CUDA `float64` falls back to `_eager_paged_dense_mv` which calls `.item()` in a loop (breaks graph capture) |
| `pllm::paged_adamw` / `apply_adamw` | `pllm/kernels/adamw.py:163,53` | 2-launch Triton FP32 paged AdamW (`_advance_steps` FP64 bias correction + `_paged_adamw`) with `slots`/`sources` `[4, count]`; `apply_adamw` uses `torch.optim.adamw` | **Native** (CUDA) | Captured FP32 PTTS AdamW with split `sources != slots` and `< 0` masking | `paged_adamw` has no CPU fallback, FP32-only, guards all stores solely on `p >= 0` (`L144`), allocates `corrections` per call (`L175`) |
| `pllm::additive_prefix` / `launch_prefix` | `pllm/kernels/additive_scan.py:112,153` | Exclusive additive prefix scan (`ORDERED` or power-of-2 `HILLIS_STEELE`, `int64` offsets, `register_fake` + `register_vmap`) | **Native** | Additive chunk carry scans (`S_{t+1} = S_t + scale * inc_t`) on CUDA fp32/bf16 | No CPU fallback; `HILLIS_STEELE` requires power-of-2 `capacity`; inner `[cap, rows, cols]` must be contiguous |
| `MatrixPrefixBuffers` / `launch_prefix` | `pllm/kernels/right_matrix_scan.py:8,42` | Zero-alloc `bmm(..., out=...)` affine matrix prefix `S_{t+1} = S_t A_t + B_t` (`ORDERED` or power-of-2 `HILLIS_STEELE`) | **Native** | Left/right matrix-affine chunk scans | Power-of-2 window for `HILLIS_STEELE`; caller must pre-fill inactive `(I, 0)` |
| `head_correction` | `pllm/kernels/head_overlay.py:6` | Pure ATen head-wise `bmm` in `>= fp32` | **Native** | `ParameterOverlayOperator.HEAD_ADD` | Square per-head matrices only; promotes return dtype to `>= fp32` |
| `input_token_rows` | `pllm/kernels/input_tokens.py:8` | Raw Triton JIT gathering MRv2 token history windows from packed `requests` device vector (`-1` out-of-range) | **Native** | Captured device-side token-history gather (`step_input.py:88`) | Not a `@custom_op`; no CPU fallback; leaves rows `>= requests[1]` untouched |
| `pllm::label_logprobs` (+ backward) | `pllm/kernels/label_logprobs.py:26,50` | Opaque 256-row chunked frozen-LM-head NLL + hidden grad (`~150 MiB` peak at 152k vocab) | **Native** | Memory-bounded CE loss/grad w.r.t. hidden | Returns `None` grad for `weight`; no `register_vmap` |
| `pllm::routed_tap_copy`, `masked_patch_add_into`, `masked_patch_affine_into` | `pllm/kernels/layer_route.py:45,127,248` | Device-routed per-layer activation taps & additive/low-rank affine residual steering; inactive layers exit in L2 | **Native** (CUDA) | Captured per-layer hidden taps & activation patching | Inactive `table` slot indices must still be valid in-bounds (e.g. `0`, not `-1`) for ATen fallback paths (`rank > 256` or non-unit stride) |
| `gate_owners_by_layer`, `gated_low_rank_add`, `gated_dense_add` | `pllm/kernels/layer_route.py:352,486,542` | Raw Triton launchers for routed LoRA / dense projection additions (`owners[r] >= 0`) | **Native** (inside `pllm::pinned_projection`) | Routed projection overlays on CUDA non-fp64 | Not `@custom_op`s; no CPU fallback; `gated_dense_add` uses 1 program per scalar element `(rows, width)` |

---

## 2. CUDA Graph Capture, Streams, Scans & Gated Transitions (`pllm/execution/`)

| Primitive | Entry (`file:line`) | Physical Contract & Invariants | CUDA Graph | Scope / Anti-Patterns |
| --- | --- | --- | --- | --- |
| `conditional_graph_pool` + `device_branch` | `pllm/execution/cuda_graph.py:14-49` | `ContextVar` pool refcount balancer (`release_graph_pool_scope`) + `begin_capture_to_if_node(predicate)` / `end_capture_to_conditional_node()`; uncaptured warmup runs body **unconditionally without reading `predicate`** | **Conditional-Node** | Wrap coarse heavy subgraphs skipped on GPU predicate; **must** pair with `conditional_graph_pool(pool)` (or pool leaks) and device-mask all writes inside body; call `clear_blas_workspaces()` on teardown |
| `capture_graph` & `StepCapture` | `pllm/execution/step_capture.py:27,67` | 3x warmup with `destinations.fill_(-1)` (read-only on arena), `gc.disable()`, `conditional_graph_pool`, budget assert `resident_bytes <= budget`; `order(stream)` fences refill against prior replay | **Native + Conditional-Node** | Standard host capture wrapper for `TensorExecutor`, `FieldWriteExecutor`, `OverlayTile`; always call `order(stream)` *before* refilling buffers; avoid unstable `data_ptr`s in `key` |
| `PinnedStaging`, `upload`, `CudaStreamReadiness`, `DeviceCounters` | `pllm/execution/cuda_stream.py:20-144` | Event-fenced pinned `int64` staging buffers (unbounded or `slots=K` raising `WindowBackpressure`), non-blocking inter-stream `wait_event`, and async D2H 2-element counters | **Eager-Only** (host feeder) | Use `PinnedStaging` for per-step tables instead of per-call `upload()`; `DeviceCounters.read(wait=False)` never stalls host |
| `torch_private` (`compile_math`, `HostGather`, `MemoryTrace`, `KernelCountMode`, `CustomOp`/`TritonKernel` transport) | `pllm/execution/torch_private.py` | Centralized private Torch/Triton boundary (`triton.cudagraphs=False` so pLLM owns capture; `HostGather` rewrites host-table indexing to `pllm::host_rows`; `MemoryTrace` computes conservative native-allocator capture bytes) | **Eager-Only** (compile/plan) / **Native** (compiled outputs) | All private Torch hooks must live here; workload math `@custom_op`s must have `mutates_args=()` and `register_fake` |
| `ScanAnalysis`, `PreparedScan`, `ScanTemplate`, `prepare_scan`/`execute_scan` | `pllm/execution/scan_analysis.py`, `scan_execution.py`, `scan.py` | Static FX affine extraction (`additive`, `diagonal`, `left`, `right`) + readout cutters (`dense_readout` -> `paged_dense_mv`, `row_readout`); `ScanTemplate` autotunes windows under memory budget | `prepare_scan`: **Eager-Only**; `execute_scan`: **Native** | Always `prepare_scan` outside capture/vmap; `execute_scan` inside capture. Note: `ScanTemplate.latency` (`scan.py:241`) captures bare `CUDAGraph` without `gc.disable()`/`conditional_graph_pool` |
| `execute_gated_transition` | `pllm/execution/gated_transition.py:20-81` | Snapshots `src` upfront, evaluates `readout` + scalar `gate`, runs `heavy` inside `device_branch(gate)` and complementary COW inherit inside `device_branch(~gate & dst >= 0 & src != dst)`, masking `copy_pages` destinations | **Conditional-Node** (CUDA) / **Eager-Only** (CPU) | Split-slot `OVERWRITE` gated updates where `heavy` is pure/idempotent under speculative warmup. Called by `StepMemorySchedule` for non-buffered, dense width-one decode. Legacy single-slot tables use `(dst, dst)`; split tables preserve `(src, dst)`. Inactive state and output destinations are masked to `-1` |

---

## 3. PTTS Storage, Ownership, COW & Sparse Pools (`pllm/execution/ptts/`, `sparse_field.py`)

| Primitive | Entry (`file:line`) | Physical Contract & Invariants | CUDA Graph | Scope / Anti-Patterns |
| --- | --- | --- | --- | --- |
| `SlotPools` & `PageEvents` | `pllm/execution/ptts/slot_pools.py`, `page_events.py` | Pre-allocated aligned contiguous backing `[capacity, *shape]` per field (or UVA `host=True` mapped memory); backed by Rust `SlotLedger` + non-blocking `cuda.Event` fences | Storage: **Native**; Ledger: **CPU-Only**; `self.sparse`: **CPU-Only**; `self.sparse_entries`: **Native** device body | Backing pool for PTTS & hidden taps. **Anti-pattern**: calling `dense_pool(field)` permanently materializes and removes the field from `sparse` or `sparse_entries`; `record_stream` retains dense storage, entry maps and entry payloads |
| `SparseEntryPool` & `SparseWritePlan` | `pllm/execution/ptts/sparse_entry_pool.py` | Rust `SlotLedger([entry_capacity])` plus `PageEvents`; one shared zero payload, N holds per admitted slot; FIFO pinned D2H deltas retire duplicates and unused allocations; nonblocking completion polling | Kernels: **Native**; prepare/commit/abort/release: **Eager-Only**, outside capture | `SlotPools.sparse_entries` uses `max((capacity+4)*min(N,64)+N, 2*N)` entries. Capacity pressure may wait for oldest pending deltas. Release flushes touching deltas. Dense fallback materializes live maps before retiring entry holds |
| `PageBundleArena` & `LazyRoots` | `pllm/execution/ptts/page_bundle.py:36-851` | Single-thread-owned logical `StateRef` COW arena backed by Rust `PageLedger`; admission headroom check; `writer_fields` excluded from `pin_exact`; `record_stream` on every new stream; poisons on event failure | Pools: **Native**; Arena API: **CPU-Only** | Sole owner of state versions & reclamation. **Anti-pattern**: never call `numeric_health()` or `snapshot()` on hot paths (full GPU sync + FP64 clone!) |
| `DeferredCopies` | `pllm/execution/ptts/page_bundle.py:51-90` | Enabled by `copy_fields="defer"`; skips eager `fill_versions`; hands split `(src, dst)` via `.slots(..., writing)` and lazily copies any unvisited pairs in `materialize()` at publish | Bookkeeping: **CPU-Only**; Split slots in table: **Native** | Use for split-slot `OVERWRITE` / `PREFIX_APPEND` executors; **hazard**: claiming `writing=True` disables `materialize()` safety net for that slot |
| `PageBundleProviderFacts` / `compile_page_bundle_plan` | `pllm/execution/ptts/page_bundle_planning.py:32-199` | Two-pass Rust schedule compilation: pass 1 finds `history = max(read_distance)`, pass 2 computes `(1 + history + written) * lineages` (and `2 * lineages` for `writer_fields`) | **CPU-Only** | Compile-time PTTS sizing. **Portability trap**: `host_bytes > 0` reads Linux `/proc/meminfo` (`L83`) |
| `PageFieldTransfer` / `BorrowedPage` | `pllm/execution/ptts/page_borrow.py:30-172` | Cross-process read-only CUDA IPC borrowing (`CudaIpcStorage`), ACK-gated producer pin release | **Eager-Only** | Cross-process `Feed` ingestion; calls `stream.synchronize()` in `close()`/`discard()` per step; CUDA-only |
| `StateRefs` & `RequestStateDirectory` | `pllm/execution/ptts/state_refs.py`, `request_state.py` | Immutable SoA `int64` arrays + Rust `ResourceProjection` (`REQUEST_ID \| PROMPT_INDEX \| SAMPLE_INDEX \| ROUTE`), admission-pin tracking, lag history rewind | **CPU-Only** | Hot-path ref batching; avoid materializing Python `StateRef` / `row_states` tuples in inner loops |
| `SparseFieldPool` & `_SparseFieldTensor` | `pllm/execution/sparse_field.py:22-376` | Flat entry pool + per-version 1D slot map + `__torch_dispatch__` wrapper (`index_select`, `index_copy_`, `index_put_` on `dim`; lazy dense fallback on other ops) | **Eager-Only / CPU-Only** (calls `.tolist()`, Python free-list, no GPU fences) | Eager CPU entry-sparse COW only. **Never** run inside CUDA Graph capture; use `SparseEntryPool` and `pllm::sparse_entry_*` on CUDA |

---

## 4. Overlays, Residual State, Executors & Runtime Orchestration (`pllm/execution/`)

| Primitive | Entry (`file:line`) | Physical Contract & Invariants | CUDA Graph | Scope / Anti-Patterns |
| --- | --- | --- | --- | --- |
| `ChunkUpdate` (`counted` / `contiguous`) & `GradientUpdate` | `pllm/execution/overlay_task.py:51-357` | Chunked recurrence (`PREFIX_APPEND` tails + `OVERWRITE` carry/len) and compiled `vmap(grad)` + `PoolSGD` (`OVERWRITE` params/pending grads) | `counted` / `GradientUpdate`: **Native**; `contiguous`: **Eager-Only** | In-forward TTT/fast-weight updates; `GradientUpdate` uses `chunk_size=1` in `vmap` to preserve BF16 reduction order |
| `OverlayBatch` / `OverlayTile` & `ProgramOverlay` | `pllm/execution/overlay_batch.py:37-375`, `overlay_task.py:752` | Buckets prefill/mixed overlays into up to 8 captured tiles (`StepCapture`); `ProgramOverlay` uses 3 persistent root copies + `gate` tensor for `@pllm.custom_forward` | **Native** (batched/capturable tiles & `ProgramOverlay.run`) / **Eager-Only** (oversized/serial) | Prefill/mixed overlay execution; do not use `OverlayBatch` inside vLLM decode graph (use `DecodeOverlay`) |
| `DecodeOverlay` | `pllm/execution/overlay_batch.py:377-678` | Runs **inside vLLM's captured decode graph**; bounded 2-slot `PinnedStaging`; `decode_batch` (`paged_dense_mv` + `append_tail` + `device_branch` `inherit_carry` & `complete_row`), `decode_row`, or `counted` | **Conditional-Node** | Single-row-per-request captured decode; emits `requests` IF nodes for `complete_row` (`L586,638`) |
| `admit_update` | `pllm/execution/overlay_parallel.py:158` | Static FX prover that overlay update is rank-local under TP > 1 with zero collectives | **CPU-Only** | Compile-time TP admission; conservative ATen allowlist (rejects `get_attr` tensor constants) |
| `StateExecution` & `PostSampleOverlap` | `pllm/execution/state_execution.py:72`, `post_sample.py:27` | Single-thread obligation-ledger step engine (`abort` before `release`), side-stream prefetch, and `side_stream` post-sample overlap with `_history` lag pins | **CPU-Only** (orchestrator; launches **Native** task graphs) | Step lifecycle & overlapped training; never call `diagnostics()` on hot path; pass `stream=None` to `finish_step` to preserve overlap |
| `Feed` / `FanoutFeed` / `FeedReceiver` | `pllm/execution/state_feed.py:34-531` | Credit-bounded cross-process CUDA IPC ring (`FEED_SLOTS=3`), `FIFO`/`LATEST` selection, Linux `pidfd_open` peer liveness | **CPU-Only / Eager-Only** | External async state streaming; **Linux x86-64 syscall 434** (`L82`) + per-step `stream.synchronize()` (`L317`) |
| `SiteMemorySchedule` & `StepMemorySchedule` | `pllm/execution/site_memory.py:43`, `residual_state_schedule.py:20` | Power-of-two compacted residual recurrence buckets gated by `device_branch((table[1] > 1).any())`; `StepMemorySchedule` adds CPU sparse loop, multi-field carry and width-one `execute_gated_transition` dispatch | **Conditional-Node** (CUDA) / **Eager-Only** (CPU sparse) | `@pllm.custom_residual(state=...)` runtime. Other buckets retain uncompiled `torch.vmap` and clone written fields per step |
| `TensorExecutor`, `FieldWriteExecutor`, `TableLayout`, `FixedRows` | `pllm/execution/tensor_executor.py:79`, `tensor_frame.py:194` | Packed flat `int64` step table filled by Rust `_core.fill_table`, indirect `gather_rows`, `StepCapture` graph capture, `UpdateOutput` 0-d device counters, `TensorPort` readers | **Native** (captured body) / **CPU-Only** (`RowPlan.build`, staging) | `@pllm.train`, `@pllm.write`, `@pllm.observe`, `@pllm.guide_sampling`, `@pllm.add_logits` execution; `hidden_port` casts FP16/BF16 -> FP32 (`tensor_frame.py:385`) |

---

## 5. Rust `pllm_core` Native Ledger & Planner (`rust/pllm_core/src/`)

Boundary rule: tensors, CUDA streams/events, and IPC stay in Python; Rust owns numeric bookkeeping, indexing, and closed pure-data JSON planning.

| Module | PyO3 Exports | Core State Invariants |
| --- | --- | --- |
| `slot_ledger.rs` | `SlotLedger`, `PageCapacity` | Clock-hand per-field allocation preferring unfenced `ready` slots before event-fenced `reuse`; `holders` refcount; monotonic `generations` incremented only when `holders` hits `0`. |
| `page_ledger.rs` | `PageLedger` | Single-writer-per-lineage (`!row.writing`), latest-source transitions, certified `PREFIX_APPEND` sole-owner reuse with `owner_pin` discount (external/history/fork holds still force COW), admission mutable headroom (`count + non_writing_live`), `Table.pinned` mask excluding `writer_fields` from reader pins, `publish` (releases target 1x, source 2x), `abort` (releases target 1x, source 1x), `copy_fields` filtering in `copy_descriptors` (`L750-779`), negative access tokens for writes / positive stream-checked tokens for pins. |
| `packed_rows.rs` | `RowLabeler` | 7-row packed token matrix + retained-state preemption frontier (`RECOMPUTED=1` for `offset < frontier`) + 4 tap selections (`decode`, `prefill`, `both`, `fresh`). |
| `host_step.rs` | `ResourceProjection` + 8 batch functions (`row_plan`, `fill_table`, `rewind_versions`, `select_states`, etc.) | Bitmask key projection (`REQUEST_ID\|PROMPT_INDEX\|SAMPLE_INDEX\|ROUTE`), exact pinned-host `TableLayout` fill (`6*rows + fields*(2*states+1) + inputs`), GIL-released numeric kernels. |
| `planning/tensor_layout.rs` | `intern_tensor_layouts` | Closed `#[serde(deny_unknown_fields)]` `TensorFieldSpec` (incl. optional `sparse_dim`), canonical ASCII JSON `BTreeSet` interning -> deterministic `LayoutId`. |
| `planning/semantic_graph.rs` & `version_hazards.rs` | (internal to `compile_schedule`) | Validates `ConditionalInputGroup` feed chains; injects SSA producer edges, writer serialization, and WAR anti-dependence edges whenever a provider lacks `"state/exact_versions@1"`. |
| `planning/scheduler.rs` & `state_representation.rs` | `compile_schedule`, `compile_state_schedule` | Kahn + Bellman-Ford anchor/lag propagation, capability-filtered implementation search, `Lane::Side` post-sample & prefetch placement, value-lifetime peak memory budgeting (with Main fallback), preemption recompute eligibility, and multi-provider state-representation search under `state_page_budget_bytes`. |

---

## 6. Contracts Layer Map (`pllm/contracts/` — 24 modules)

Import firewall (`tools/check_import_layers.py`): `contracts` depends ONLY on `contracts` and `_core` (never `vllm`, `transformers`, `torch._inductor`, `execution`, or `kernels`).

- **Core Planner & Wire IR**: `codec.py` (closed `cattrs` + SHA-256 `boundary_digest`), `semantic_graph.py`, `tensor_layout.py`, `state_representation.py`, `compilation.py`, `state_ref.py`, `visibility.py`, `tensor_policy.py`.
- **Write & Cross-Step Analysis IR**: `write_contract.py` (`OpContract`, `@op_contract`, `FieldWriteMode`, `WriteContract`), `cross_step.py` (`StateEdge`, `RecurrenceGraph`, `GatedTransition`).
- **Execution & Attachment Contracts**: `packed_rows.py`, `packed_hidden.py`, `hidden_locator.py`, `parameter_overlay.py`, `sampler.py`, `backend_attachment.py`, `request_identity.py`, `request_state.py`, `state_feed.py`, `kv_layout.py`, `tensor_borrow.py`, `host_batch.py`, `feedback.py`, `member.py`.

---

## 7. Implemented-But-Under-Wired Capabilities & Known Traps ("灯下黑" Checklist)

Check this table **before** designing any new storage, copy, or CUDA Graph optimization:

| # | Capability / Hazard | Exact Location | Current State & Opportunity / Action |
| --- | --- | --- | --- |
| 2 | **`writer_fields` infrastructure is complete but only wired for AdamW** | `page_bundle.py:311`, `page_bundle_planning.py:169`, `page_ledger.rs:531`, `tensor_declaration.py:822` | Automatically drops page budget from `(1+H+1)*N` to `2*N` and prevents `PostSampleOverlap._history` from pinning slots (enabling `holders == 1` even when `publish_lag > 0`). Not yet wired for `ChunkUpdate._pending_rows_*`, `GradientUpdate._pending_grad_*`, or write-only scratch. |
| 5 | **Sparse storage still reserves dense fallback backing** | `pllm/execution/ptts/slot_pools.py` | CPU retains its eager sparse wrapper. CUDA now has bounded indirect entry storage, but both paths still reserve the dense fallback tensor. Arbitrary dense writers materialize the field permanently; sparse recurrence lowering beyond these atomic primitives remains separate work. |
| 7 | **`additive_scan.launch_prefix` & `MatrixPrefixBuffers` reuse** | `pllm/kernels/additive_scan.py:153`, `scan_execution.py:147` | Zero-alloc `launch_prefix` has 0 callers; `PreparedScan.prefix` reallocates 7 `MatrixPrefixBuffers` per window iteration. |
| 8 | **`paged_dense_mv` CUDA `float64` graph trap** | `pllm/kernels/paged_projection.py:67-68, 91-92` | `float64` CUDA falls back to `_eager_paged_dense_mv`, calling `.item()` in a Python loop (fatal inside CUDA Graph capture). |
| 9 | **`TensorExecutor` training writes allocate all fields** | `pllm/execution/tensor_executor.py:488` | Passes `fields=None, copy_fields=()` instead of sharing unwritten fields in `PageLedger`. |
| 10 | **`StepMemorySchedule.bucket` uncompiled on CUDA** | `pllm/execution/residual_state_schedule.py:127, 176` | Outside eligible width-one gated decode, runs raw `torch.vmap(self.counted)` and clones written fields per step (unlike `SiteMemorySchedule.compute` which uses `make_fx` + `compile_math`). |
| 11 | **`ScanTemplate.latency` bare graph capture** | `pllm/execution/scan.py:241-243` | Captures `CUDAGraph` without `gc.disable()` or `conditional_graph_pool(...)`. |
| 12 | **Hidden hot-path syncs & Linux-only assumptions** | `page_bundle.py:740`, `page_borrow.py:64`, `state_feed.py:82,317`, `page_bundle_planning.py:83` | `diagnostics()` calls `numeric_health()` (full GPU sync); `Feed._publish`/`BorrowedPage.close` sync per step; `/proc/meminfo` & syscall `434` assume x86-64 Linux. |

## 8. Sparse Entry Replay and Ownership Protocol

1. Call `prepare_step` outside capture with CPU slot IDs. It leases one physical entry for each possible write on each active lane. Allocation starts with one hold per entry. Distinct lanes must have distinct destinations, and no destination may alias another lane's source.
2. Run only `gather`, `scatter` and `materialize` inside capture. Values use `[lanes, k_max, *entry_shape]`; `materialize` restores the declared sparse axis. Negative slots/IDs are sentinels. Logical IDs must otherwise be in range; all new physical IDs must be private.
3. Call `commit_step` after execution or replay. It copies only IDs and displaced IDs into pinned host buffers with `non_blocking=True`, then records a completion event. CPU applies the same delta immediately with `event=None`. Commit and ordinary completion polling never synchronize the host.
4. Reconcile completed deltas in FIFO order. A split destination inherits one hold per source map entry, then releases its previous map and every displaced entry. An in-place destination adds no inheritance holds. Sequential duplicate IDs release intermediate new entries too. Unused allocations (`id < 0`) are released. Sources retain their own holds until explicitly released.
5. Call `release_slots` outside capture. It flushes pending deltas touching those slots and releases every map hold. Shared zero entries have no permanent cache hold, so releasing all slots restores the exact initial capacity. `abort_step` releases private leases and restores split destination maps; an executed in-place update is not abort-safe.

Use the same ordered CUDA stream for preparation, scatter/replay and commit. When moving consumers between streams, call `pool.order(stream)` outside capture and order any external reader completion before release. Capture uses plan-owned fixed buffers; later replays copy freshly prepared lease IDs into those same captured addresses and commit the fresh plan against the captured `out_replaced` buffer. Never replay already committed entry leases. Pressure waits and slot-release waits are explicit host-side exceptions to nonblocking polling, never captured operations.

`RecurrenceGraph.gated` contains a complete single-gate overwrite transition only when every written field belongs to that transition. Binding retains per-rewrite token graphs and passes tensor invariants/results as runtime inputs. Partial gates, multiple gates, opaque non-tensor extras, buffered updates and wider token buckets use the existing execution path. Width-one gated execution gathers all source snapshots before stores, computes readout independently, and masks inactive output rows with `copy_pages`. CUDA warmup executes heavy bodies speculatively; captured replay uses device IF nodes. CPU does not call `heavy` for false gates.
