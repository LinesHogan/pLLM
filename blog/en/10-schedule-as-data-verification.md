# `h - h.mean(dim=0)` Throws Zero Errors While Leaking Prompts Across Tenants: Turning Continuous Batching Schedules into Testable Data

> **TL;DR**: Single-sequence unit tests assume hidden states belong to one isolated request, missing cross-request reductions, chunk-boundary drift, and KV preemption corruption on ragged `continuous batching` tensors. A one-liner like `h - h.mean(dim=0, keepdim=True)` passes static type checks and `CUDA Graph` capture cleanly, yet silently blends Tenant A's prompt into Tenant B's decode stream. Rather than gambling on flaky multi-GPU stress tests, pair zero-byte `meta` symbolic tracing with `Schedule-as-Data`, treating chunk splits, co-batched decoys, and forced KV evictions as first-class test inputs. Driving deterministic metamorphic invariants on CPU turns serving correctness into a two-second gate with no golden outputs required. Before any custom stateful operator touches production traffic, its target slice must stay invariant across fixed-shape salt probes, arbitrary chunk splits, and 1-line `return None` preemption replay—cleanly separating systems safety from model quality.

Ask an assistant or a coding agent to write a quick activation-centering hook at Layer 8 of a Transformer. Nine times out of ten, it will hand back this one-liner:

```python
centered = h - h.mean(dim=0, keepdim=True)
```

Run strict static type checking over it: zero errors. Run a single-prompt functional unit test: clean output. Warm up and capture `CUDA Graphs` inside a GPU serving engine: passes without a warning.

Yet the moment multi-tenant traffic hits production, prompts begin leaking across users with zero exceptions raised. Inside a `continuous batching` engine, `h` entering a model layer is not a single request's 3D sequence tensor. It is a flattened 2D `[total_tokens, H]` ragged tensor packing every active request's tokens end to end. Suppose rows `0..49` hold 50 tokens of Company A's confidential legal contract, while row `50` holds 1 chat decode token for User B. Calling `h.mean(dim=0)` (instead of per-token channel reduction along `dim=-1`) averages straight across row boundaries, blending Company A's 50 tokens into User B's hidden state at a `50 / 51` weight. Not a single error fires, yet multi-tenant isolation is broken on the spot.

![On a flattened 51xH continuous batching tensor, dim=0 reduction bleeds 50 Tenant A rows into Tenant B row 50, whereas dim=-1 stays isolated within each row](../assets/10-schedule-as-data-verification-fig0.svg)

When coding agents can draft a custom stateful operator in minutes, **writing code is no longer the bottleneck—verifying whether it is safe to load into a multi-tenant server is.** Reserving a multi-GPU node and loading tens of GiB of weights to stress-test every two-line edit kills iteration speed. Compressing that gate down to two seconds on a laptop CPU means intercepting bugs in layers by their algebraic and runtime structure.

---

## 1. Filtering Before Touching a GPU: Why Static AST Bans Fail Where Zero-Byte `meta` Tracing Succeeds

To reject unsafe code in milliseconds without a GPU, a tempting first try is mimicking the Linux kernel's eBPF verifier. Walk the Python AST and ban cross-row operators or host-sync calls statically. Across PyTorch's thousand-operator surface, however, pure syntax inspection falls apart. Legitimate per-row projections and illegal cross-row reductions share identical AST shapes once stripped of tensor dimensions and device metadata, so blanket syntax bans only bury authors under false positives.

A sharper first filter is PyTorch's native zero-byte **`device="meta"` symbolic tracing**. It allocates zero bytes of HBM, running the user function end to end on shape-and-dtype-only symbolic shells. Alongside catching shape mismatches and `dtype` conflicts immediately, it traps hidden GPU-to-CPU synchronizations (`D2H`) that break `CUDA Graph` capture with zero false positives. Any stray `if (h > 0).any():`, `x.item()`, or `assert not torch.isnan(h).any()` evaluates a data-dependent boolean on a symbolic node and immediately trips `GuardOnDataDependentSymNode`—blocking async pipeline stalls before touching a GPU.

---

## 2. Catching Shape-Preserving Bugs: Why Treat the Execution Schedule Itself as Test Data?

Zero-byte `meta` tracing blocks shape mismatches and implicit `D2H` branches, yet it lets `h - h.mean(dim=0, keepdim=True)` right through. Its output shape, `dtype`, and device match valid `h - h.mean(dim=-1, keepdim=True)` identically, with zero host boolean guards triggered. Catching cross-request reductions and stateful lifecycle bugs on CPU without multi-GiB weights comes down to one modeling move: **treat the `continuous batching` schedule itself as plain static test data (`Schedule-as-Data`).**

Offline tests need no heavy mock `vLLM` scheduler. On every step, the production row labeler and stateful executor consume only a list of `(req_id, scheduled, computed)` integer triples—recording request ID, tokens scheduled in the current batch, and historical tokens already processed. Three lines of static Python tuples are enough to script interleaved chunked prefill, mixed decode-plus-prefill batching, and KV eviction replay against a tiny synthetic CPU model:

```python
schedule = [
    [("req_b", 3, 0), ("req_a", 2, 0)],  # Step 1: mixed chunked prefill packed as [5, H]
    [("req_b", 1, 3), ("req_a", 3, 2)],  # Step 2: req_b decode (1 row) + req_a prefill tail (3 rows)
    [("req_a", 5, 0)],                   # Step 3: KV eviction resets computed=0 and replays all 5 tokens
]
```

Walk through what those three lines drive. Step 1 packs `req_b`'s first 3 prompt tokens ahead of `req_a`'s first 2 prompt tokens into a `[5, H]` ragged tensor. Step 2 co-batches `req_b`'s first decode token (`1` row) alongside `req_a`'s remaining prompt chunk (`3` rows) in a `[4, H]` batch. Step 3 resets `req_a`'s `computed` cursor back to `0` and replays all `5` tokens from scratch, exposing rollback and replay idempotence bugs in any custom state.

![Three static integer-triple steps driving chunked prefill, mixed decode plus tail, and KV eviction replay](../assets/10-schedule-as-data-verification-fig1.svg)

---

## 3. Asserting Correctness Without Golden Outputs: Three Metamorphic Invariants and Fixed-Shape Salt Probes

Running scripted schedules on a miniature CPU engine takes milliseconds, but it raises an immediate oracle problem. For an arbitrary user-written operator, there is no hand-computed "golden output tensor" on file. How does the verifier tell automatically whether an output is right or leaking?

Borrowing **Metamorphic Testing** from compiler fuzzing and security non-interference proofs—asserting output invariance across equivalent schedules—reduces serving correctness to three domain-agnostic invariants:

1. **Chunk Invariance**: Processing `req_a`'s 5-token prompt in a single `[("req_a", 5, 0)]` step versus splitting it into `2 + 3` chunks must yield equal output slices and final persistent state. This catches dropped chunk tails and miscounted position offsets.
2. **Preemption Invariance**: Forcing `req_a` through mid-generation KV eviction (`computed` reset to `0` to replay historical tokens) before resuming decode must match an uninterrupted baseline run. This catches double-updated replay tokens under state-preserving modes and missed rollbacks under reset modes.
3. **Cross-Tenant Non-Interference**: As long as `req_a`'s own tokens and history stay unchanged, varying co-batched neighbor `req_b` must leave `req_a`'s output slice unchanged at every hook point.

### 3.1 Why Solo-vs.-Batched Comparison Is Not Enough: Pinpointing Leaks with Fixed `[51, H]` Salt

The obvious way to test Non-Interference is comparing "`req_a` solo (`[1, H]`)" against "`req_b` and `req_a` co-batched (`[51, H]`)". Changing batch dimensions across the two runs, however, leaves two blind spots. First, branches like `if h.shape[0] > 4:` (or batch-size-dependent GEMM tile reductions) change execution paths whenever row counts change. Second, when a 12-layer model drifts at the final logits, an end-to-end diff cannot tell *which* user hook leaked across rows—or whether the framework misrouted row slices upstream.

Holding the ragged batch shape fixed at `[51, H]` with identical row layout removes shape drift and isolates the culprit via a **Million-Salt Perturbation**. Run 1 sets `salt = 0` on both decoy `req_b` (rows `0..49`) and target `req_a` (row `50`). Run 2 adds `+10⁶` to decoy `req_b` while leaving `req_a`'s input untouched.

Because shapes and operator dispatch paths stay identical across both runs, any valid row-isolated operator produces an exact `0` diff on row `50`. Any shift above `1e-6` proves cross-request coupling algebraically. Comparing `req_a`'s slice at both **hook entry** and **hook exit** then pinpoints ownership in one pass: zero diff on entry paired with drift on exit convicts the user operator itself, while drift already present on entry flags an upstream row-routing bug.

![Fixed 51xH million-salt probe comparing req_a slices at hook entry versus hook exit to isolate internal operator leaks](../assets/10-schedule-as-data-verification-fig2.svg)

### 3.2 18-Line Standalone Reproduction: Catching the Cross-Tenant Leak on CPU

Turning that fixed-shape `[51, H]` salt probe into 18 lines of standalone PyTorch makes the leak concrete on any laptop CPU. `h - h.mean(dim=0, keepdim=True)` bleeds the 50 salted decoy rows into row `50` by `(50 / 51) × 10⁶ ≈ 9.80 × 10⁵`, whereas channel-wise `dim=-1` centering holds both entry and exit diffs at `0.0`:

```python
import torch

bad_op = lambda h: h - h.mean(dim=0, keepdim=True)
safe_op = lambda h: h - h.mean(dim=-1, keepdim=True)

def probe_salt(op, n_decoy=50, hidden=16, salt=1e6):
    torch.manual_seed(0)
    req_b, req_a = torch.randn(n_decoy, hidden), torch.randn(1, hidden)
    h_run1 = torch.cat([req_b, req_a], dim=0)         # [51, 16], salt = 0
    h_run2 = torch.cat([req_b + salt, req_a], dim=0)  # [51, 16], req_a untouched
    entry_delta = (h_run1[n_decoy:] - h_run2[n_decoy:]).abs().max().item()
    exit_delta = (op(h_run1)[n_decoy:] - op(h_run2)[n_decoy:]).abs().max().item()
    return entry_delta, exit_delta

print("bad_op  (entry, exit):", probe_salt(bad_op))   # (0.0, 980392.1875)
print("safe_op (entry, exit):", probe_salt(safe_op))  # (0.0, 0.0)
```

---

## 4. Two Live-GPU Blind Spots: Why Sync Debug Mode Misses Explicit `synchronize()`, and 1-Line `return None` Preemption Injection

Clearing two-second CPU metamorphic checks proves algebraic isolation and schedule invariance. Before shipping to a live GPU engine (`check_on_gpu`), however, two runtime hazards only appear on real CUDA streams and physical KV block allocators:

1. **PyTorch's `torch.cuda.set_sync_debug_mode("error")` misses explicit `synchronize()` calls.** Enabling sync debug mode reliably traps implicit host transfers such as `.item()` and `.cpu()`. While diagnosing throughput stalls, however, we found it stays completely silent on explicit **`event.synchronize()` and `stream.synchronize()` calls**. Even while the host thread blocks waiting on the GPU, debug mode says nothing. Guarding a zero-stall async pipeline requires pairing PyTorch's sync debug flag with explicit audits over synchronization primitives.
2. **Test live KV preemption deterministically by injecting one `return None` into `allocate_slots`, rather than gambling on OOM stress tests.** Provoking live KV eviction by tuning `--gpu-memory-utilization` and firing concurrent traffic is slow and flaky. Checking `vLLM`'s scheduler contract shows that preemption triggers whenever block allocation returns `None` on a step:

```python
orig_alloc = kv_cache_manager.allocate_slots
injected = False

def fault_inject_alloc(request, num_new_tokens, *args, **kwargs):
    nonlocal injected
    if not injected and request.request_id == target_id and request.num_output_tokens == 4:
        injected = True
        return None  # deterministically triggers upstream KV eviction, block release & computed=0 replay
    return orig_alloc(request, num_new_tokens, *args, **kwargs)
```

Those few wrapper lines inject one allocation failure right after the target request's fourth decode token. The upstream production scheduler then walks through eviction, physical KV block release, and `computed = 0` prefill recomputation deterministically on every run.

---

Pairing zero-byte `meta` sync interception, `Schedule-as-Data` triples, fixed-shape million-salt probes, and 1-line `return None` preemption injection turns multi-tenant concurrency hazards into a deterministic two-second gate after every edit. In our daily workflow, every custom stateful operator drafted by a coding agent must clear this CPU invariance gate before touching a GPU.

One candid boundary on what this verifier does *not* cover: it acts as a machine-shop **go/no-go gauge**. In two seconds, it catches cross-tenant prompt leaks, corrupted state across KV preemption, and async CUDA pipeline stalls. It has zero opinion on whether your new math makes the model smarter or just helps it talk nonsense at lower latency—for that half of the job, you still need an evaluation suite.

---

### Codebase Map

The four-layer verification toolchain described above ships in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) through three public entry points:

- **Zero-byte symbolic tracing and static execution-path diagnostics**: `pllm.explain()`
- **CPU `Schedule-as-Data` metamorphic invariants and million-salt non-interference checks**: `pllm.testing.check()`
- **Live-GPU synchronization primitive audits and 1-line `return None` KV preemption injection**: `pllm.testing.check_on_gpu()`
