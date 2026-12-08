# Deleting 450,000 Lines of Polyhedral C for 40 Lines of Longest-Path: An Over-Engineering Postmortem

> **TL;DR**: General polyhedral compilation and integer linear programming—such as 457,770 lines of ISL—are built for multi-dimensional loop nests with coupled affine subscripts. Outer step scheduling in an autoregressive LLM engine, by contrast, coordinates tasks whose cross-step dependencies never change with token step $t$. Mapping step $t$ and intra-step phase anchor $a \in \{0,\dots,7\}$ onto global tick $T = 8t + a$ cancels $t$ out of every uniform lag inequality. That folds an unbounded token loop into a tiny 8-anchor difference-constraint graph solvable in microseconds by 40 lines of longest-path relaxation, complete with direct phase-conflict and deadlock diagnostics. Drawing that domain boundary cleanly—`torch.compile` inside tasks, polyhedral solvers for coupled multi-dimensional grids, and 40 lines for 1D step placement—frees engineering effort for the physical bottlenecks that actually govern multi-stream decode: VRAM bandwidth saturation, multi-GPU All-Reduce barriers, and pinned DMA staging rings.

Systems engineers have a soft spot for compiler machinery. Hand us an iterative loop with cross-step state dependencies and two CUDA streams to coordinate, and our minds drift straight toward polyhedral models and integer linear programming. It feels almost improper to solve a scheduling problem with a few dozen lines of graph code without first designing a formal intermediate representation (IR).

No strawman is needed here; we built that monument ourselves.

The engineering problem on the table was concrete. We needed to attach stateful inference algorithms to a `continuous batching` engine: prefetching lookup rows across PCIe at step start (`prefetch`), running the model forward pass (`execute`), steering vocabulary logits before sampling (`steer`), and running backward passes plus `AdamW` on a side stream after token commit (`adamw`). The runtime had to answer three scheduling questions automatically: **when inside the step may each task start, does it run on the main stream or the side stream, and how many steps later do its state writes become visible?**

Seeing "loop iterations" and "loop-carried dependencies," we reached for the bedrock of polyhedral compilation: the **Integer Set Library (ISL, the solver behind LLVM Polly)**. Into the repo went 1,530 files and 457,770 lines of C code alongside big-integer arithmetic. Around it, we wrapped a custom Rust Region IR complete with affine dependence analysis and tile search.

In hindsight, the psychology matched a county machine shop taking out a loan for an aerospace five-axis CNC milling center. Day to day, the shop turns flat flanges and cuts angle iron that never touch the extra axes. Yet parking the giant machine in the middle of the floor reassures the owners and impresses visiting peers.

---

## 1. Auditing 457,000 Lines of C: Where Did Production Speedups Actually Come From?

Once the heavy middle-end was running, we audited every measurable speedup on our production path module by module. We wanted to see how much throughput those 457,000 lines of C were earning back. The ledger came back with dry comedy.

First, on chunkwise recurrent workloads such as In-Place TTT and linear-attention variant GatedDelta, rewriting sequential $S_t = \mathcal{L}_t(S_{t-1}) + B_t$ loops into $\mathcal{O}(\log L)$ Hillis-Steele parallel prefix scans delivered genuine three-to-six-fold wins, cutting single-head $64 \times 64$ state transitions from `1.44 ms` to `0.22 ms`. Inspecting the code that recognized that rewrite, however, turned up a lightweight PyTorch `make_fx` algebraic matcher. It strips state-independent coefficient subgraphs and checks whether the transition falls into one of four associative linear actions (**scalar multiply, diagonal mask, left matmul, right matmul**). **Lines of ISL called: zero.** It merely wore the custom Region IR coat on the outside.

Second, cross-step visibility analysis—checking whether side-stream optimizer writes could overlap the next step's forward pass—did invoke ISL. Opening the call site revealed that it formatted the integer step lag into a polyhedral set string and asked the C solver whether `0 <= b < t` held. Put plainly, we were waking up 457,000 lines of ILP solver machinery to check mental arithmetic: **whether an integer `lag` was at least `1`.**

Meanwhile, the modules that genuinely exercised polyhedral grid expansion hit combinatorial explosion as soon as concurrency grew past toy sizes. Planning took `146 ms` for 1 sequence, `293 ms` for 2, and died with `ISL quota exceeded` at 4. Executing the matrix update directly inside the forward pass took **`19.6 ms`** total.

---

## 2. Why Polyhedral Machinery Misfires Here: Folding an Unbounded Loop onto 8 Anchors

Auditing that ledger raises an immediate question: why did a loop model proven across decades of optimizing compilers misfire inside an LLM serving runtime?

The mismatch comes down to geometry. Polyhedral tools shine on three- or four-level nested loops whose array subscripts couple dimensions together, such as `A[i + j, j - 1]` in image stencils or tiled GEMMs. In a modern PyTorch serving stack, intra-task operator fusion is already handled far more thoroughly by `torch.compile` (Inductor) than by a hand-rolled middle-end. What remains for the outer step runtime is not a high-dimensional integer lattice, but **a one-dimensional sequence of $M = 8$ ordered phase anchors inside each decode step**: `0: request.prepare`, `1: model.execute`, `2: state.publish`, `3: sampler.pre_draw`, `4: sampler.complete`, `5: token.commit`, `6: request.finish`, and `7: next.prepare`.

### 2.1 Plugging In $t = 0$ and $t = 1$ by Hand: How Does Step Index $t$ Cancel Out?

Because every decode step walks through those same 8 ordered anchors, we can lay consecutive steps end to end along a single global tick ruler. Anchor $a \in \{0, \dots, 7\}$ of step $t$ sits at global tick $T = 8t + a$. Step `0` occupies ticks `0..7`, step `1` occupies `8..15`, and step `2` occupies `16..23`.

Check two concrete steps by hand on our main cross-step pair. Side-stream optimizer task $u$ (`adamw`) cannot start until the sampled token commits at `5: token.commit` ($a_u = 5$), and requires at least $d = 2$ ticks to publish its updated fast weights. Main-stream forward task $v$ (`execute`) reads those fast weights at `1: model.execute` ($a_v = 1$). Suppose we set `lag` to $k = 1$, so step $t$ reads fast weights written in step $t - 1$:

- From $t = 0$ to $t = 1$: writer $u$ in step `0` runs at global tick $T_u = 8 \times 0 + 5 = 5$, while reader $v$ in step `1` runs at $T_v = 8 \times 1 + 1 = 9$. Their separation is $9 - 5 = 4 \ge 2$, clearing the 2-tick requirement.
- Advance one step to $t = 1 \to t = 2$: writer $u$ shifts to $8 \times 1 + 5 = 13$, and reader $v$ shifts to $8 \times 2 + 1 = 17$. Their separation is $17 - 13 = 4$—unchanged.

Why does the `+8` added to both ticks vanish every time we advance a step? Write out the general constraint for reader $v$ at step $t$, anchor $a_v$ consuming state written by task $u$ at step $t - k$, anchor $a_u$ (`lag = k`, minimum tick separation $d$):

$$(8t + a_v) - \big(8(t - k) + a_u\big) \ge d$$

Expand the parentheses and look at the `t` terms—wait a second: $+8t$ and $-8t$ cancel right out. The simplified inequality does not mention step index $t$ at all:

$$a_v - a_u \ge d - 8k$$

Plug our numbers back into this folded inequality. For $d = 2$ and $k = 1$, the right-hand weight is $d - 8k = 2 - 8 = -6$, requiring only $a_v - a_u \ge -6$ ($1 - 5 = -4 \ge -6$, satisfied). Now set `lag` to $k = 0$, trying to read the current step's post-commit update inside the same step's forward pass. The weight becomes $2 - 0 = +2$, demanding $a_v \ge 5 + 2 = 7$, which collides directly with `execute` pinned at anchor `1`.

![1D 8-anchor step timeline and uniform-dependence folding across consecutive decode steps](../assets/02-fig1.svg)

### 2.2 Down to 40 Lines of Longest-Path: Tightening Windows and Catching Deadlocks

Eliminating $t$ turns each dependency into a constant-offset difference constraint between two intra-step anchors. Next, we need to solve the valid placement window $[a_u^{\min}, a_u^{\max})$ of every task simultaneously and report actionable diagnostics whenever constraints conflict.

Karp, Miller, and Winograd showed in 1967 that loops with **uniform dependencies** (constant step distances independent of $t$) fold directly into a finite directed graph: one node per task, with edge weights $w = d - 8k$. Each task starts with an initial half-open phase window $[\text{lo}_u, \text{hi}_u + 1)$ dictated by when its inputs exist and when its effects must finish. Every edge $a_v - a_u \ge w$ enforces two relaxation rules: a forward push on earliest start ($\text{lo}_v \leftarrow \max(\text{lo}_v, \text{lo}_u + w)$) and a backward pull on latest deadline ($\text{hi}_u \leftarrow \min(\text{hi}_u, \text{hi}_v - w)$). Solving all windows reduces to ~40 lines of standard Bellman-Ford longest-path relaxation in Rust:

```rust
fn propagate(bounds: &[(u32, u32)], edges: &[(usize, usize, i64)]) -> Result<Vec<(u32, u32)>, String> {
    let mut lo: Vec<_> = bounds.iter().map(|b| i64::from(b.0)).collect();
    let mut hi: Vec<_> = bounds.iter().map(|b| i64::from(b.1) - 1).collect();
    for pass in 0..=bounds.len() {
        let mut changed = false;
        for &(u, v, weight) in edges {
            if lo[u] + weight > lo[v] { lo[v] = lo[u] + weight; changed = true; }
            if hi[v] - weight < hi[u] { hi[u] = hi[v] - weight; changed = true; }
        }
        if lo.iter().zip(&hi).any(|(a, b)| a > b) {
            return Err("a task reads a value that exists only after its phase ends".into());
        }
        if !changed {
            return Ok(lo.iter().zip(&hi).map(|(&a, &b)| (a as u32, b as u32 + 1)).collect());
        }
        if pass == bounds.len() {
            return Err("placement constraints contain a contradictory cycle".into());
        }
    }
    unreachable!()
}
```

Tracing our four-task decode step shows how quickly those bounds settle. We start from declared bounds: `prefetch` in `[0, 3)`, `execute` at `[1, 2)`, `steer` in `[0, 4)`, and `adamw` in `[4, 8)`. Pass 1 pushes `steer` right to `2` (after `execute`) and `adamw` right to `5` (after `commit`). Pass 2 pulls `prefetch`'s deadline left to `1` (before `execute`), while the `lag = 1` edge of weight `-6` leaves `execute` undisturbed. Two passes converge to `[0, 1)`, `[1, 2)`, `[2, 4)`, and side-stream `[5, 8)`.

![Bellman-Ford window relaxation tightening four task intervals across 8 step anchors into a converged wavefront schedule](../assets/02-wavefront.gif)

Unlike a generic integer linear solver that fails with an opaque `empty set`, both error branches map straight to concrete fixes:

- **`lo > hi` (empty window)**: A task's earliest valid start was pushed past its latest allowed phase. For instance, feeding a post-commit `adamw` update with `lag = 0` into `execute` at anchor `1` triggers this immediately, pinpointing which phase declaration or lag must change.
- **Still changing on pass $|V|$**: The graph contains a positive-weight cycle ($\sum (d_i - 8k_i) > 0$). That identifies a circular cross-step dependency that needs a larger `publish_lag`.

Because the folded graph has one node per task regardless of how many sequences run concurrently in a batch, deleting all 457,770 lines of C dropped planning latency from hundreds of milliseconds down to microseconds.

---

## 3. After Clearing Out the Middle-End: Why Did Two CUDA Streams Run Slower on Silicon?

Forty lines of difference constraints solved logical legality, telling us *when* a side-stream task is allowed to overlap the main stream. Once the compiler monument was out of the way and we opened Nsight Systems to inspect microsecond GPU timelines, we ran into a harder physical rule. **Drawing two parallel `CUDA Stream` arrows on a whiteboard is free, whereas on silicon, multi-stream concurrency only saves wall-clock time when the two streams consume complementary hardware resources.** When both streams fight over the same saturated unit, overlap turns negative-sum.

Whenever a legally overlapped side stream fails to deliver expected speedups, checking three physical contention points isolates the bottleneck: **VRAM bus saturation, multi-GPU collective barriers, and host memory pageability**.

![Multi-stream GPU timeline contrasting single-GPU VRAM bus collision against multi-GPU stream-priority overlap](../assets/02-fig2.svg)

### 3.1 Launching the Side Stream Earlier Dropped Throughput: VRAM Bus Saturation

On a `0.5B` online-training run, profiler traces showed roughly `70 µs` of side-stream weight update poking out past the end of the main stream. Since its inputs were ready earlier, the obvious move was removing the pre-sampler fence so the side stream could launch sooner. On the Nsight timeline, the exposed tail shrank from `70 µs` down to `8 µs`—yet end-to-end throughput dropped by nearly `2%`.

Hardware counters during that window explained why. At that exact moment, the main-stream sampler was sweeping an `80 MB` vocabulary logits buffer at peak GDDR/HBM memory bandwidth. Releasing memory-bound side-stream copy and `AdamW` kernels into an already-saturated memory bus simply stretched both streams out.

### 3.2 Multi-GPU TP Dropped to 87%: Stream Priorities Around All-Reduce Barriers

Even after pacing single-GPU fences cleanly, scaling to multi-GPU Tensor Parallelism (`TP > 1`) caused throughput with side-stream updates enabled to sag to **`87%`** of native TP. Each rank replicates the small per-request fast weights locally, so updates add zero extra cross-GPU communication—yet the slowdown persisted.

Zooming into cross-rank traces revealed straggler amplification. Under TP, every Transformer layer ends with a tight `Custom All-Reduce` barrier across all GPUs. Whenever a side-stream backward kernel stole streaming multiprocessors (SMs) on *one* GPU and delayed its arrival at the collective by tens of microseconds, every other GPU sat idle at the barrier waiting for that single rank. The fix took a few lines: initialize the main TP stream at high priority (`torch.cuda.Stream(priority=-1)`), leave the side stream at default priority `0`, and stagger publication. Side-stream updates now ride local NVLink/PCIe wait gaps without delaying collective entry, lifting multi-GPU throughput from `87%` back to **`97.6%`**.

### 3.3 Why `non_blocking=True` Still Blocked: Pageable Memory vs. Pinned Rings

Clearing out GPU-side bus and barrier contention leaves one last host-side trap: if the CPU stalls while enqueuing work, GPU multi-stream overlap starves anyway. In a healthy async decode loop, ~`700 µs` of CPU routing table preparation hides behind a multi-millisecond GPU forward pass. A single blocking host-device sync drains the queue and exposes that full `700 µs` bubble—removing our last stray sync lifted early `0.5B` CUDA Graph throughput from `11k` to `19k tok/s`.

The sneakiest sync does not even write `.item()` or `synchronize()`. Calling `.to("cuda", non_blocking=True)` on an ordinary CPU tensor still blocks the host thread. Because standard OS memory is pageable and can be swapped out at any moment, the CUDA driver cannot hand it directly to background hardware DMA and falls back to a synchronous copy under the hood. Genuine `6 µs` asynchronous H2D uploads require pre-allocated `pin_memory()` ring buffers recycled via `cuda.Event` markers and non-blocking `event.query()` checks.

---

## 4. Comparison Summary and 20-Line Reproduction Script

Putting compile-time footprint, batch scaling, and failure diagnostics side by side clarifies the exact boundary between general polyhedral compilation and uniform-dependence relaxation:

| Dimension | Polyhedral Middle-End (ISL + Region IR) | Uniform-Dependence Relaxation (`propagate`) |
| --- | --- | --- |
| Solver footprint | `457,770` lines of C + custom Rust IR | **`40` lines of Rust** (zero external solver) |
| Planning latency (4 sequences) | `146 ms` (1 seq) → `ISL quota exceeded` (4 seqs) | **`< 10 µs`** (graph size independent of batch size) |
| Conflict diagnostics | Opaque ILP `empty set` | Separates **phase-order inversion** (`lo > hi`) from **positive lag cycles** (`publish_lag` hint) |
| Right problem domain | Multi-dimensional coupled affine loop nests (stencils, tiled GEMMs) | 1D phase pipelines with constant cross-step lags |

Paste these 20 standalone lines of Python into a terminal (zero third-party packages required) to reproduce Section 2's $T = 8t + a$ folding, four-task window convergence at `lag = 1`, and same-step phase-conflict detection at `lag = 0`:

```python
def propagate(bounds, deps):
    lo, hi = [a for a, _ in bounds], [b - 1 for _, b in bounds]
    edges = [(u, v, d - 8 * k) for u, v, d, k in deps]
    for step in range(len(bounds) + 1):
        changed = False
        for u, v, w in edges:
            if lo[u] + w > lo[v]: lo[v], changed = lo[u] + w, True
            if hi[v] - w < hi[u]: hi[u], changed = hi[v] - w, True
        if any(a > b for a, b in zip(lo, hi)):
            return "error: task reads a value that exists only after its phase ends"
        if not changed:
            return [(a, b + 1) for a, b in zip(lo, hi)]
        if step == len(bounds):
            return "error: placement constraints contain a contradictory cycle"

bounds = [(0, 3), (1, 2), (0, 4), (4, 8)]  # prefetch, execute, steer, adamw
deps = lambda lag: [(0, 1, 1, 0), (1, 2, 1, 0), (2, 3, 3, 0), (3, 1, 2, lag)]
print("lag=1 windows:", propagate(bounds, deps(lag=1)))
print("lag=0 check:  ", propagate(bounds, deps(lag=0)))
```

Replacing 450,000 lines of C with 40 lines of Rust is nothing to boast about when we hauled the five-axis CNC mill onto the shop floor ourselves. Systems culture often subtly rewards building grand compiler middle-ends over tuning a single line of stream priority, even though silicon only settles accounts against the final bus timeline. Keeping architectural boundaries modest—`torch.compile` fuses operators inside a task, 40 lines of difference constraints place tasks across eight phase anchors, and hardware profilers arbitrate physical contention—cuts maintenance weight by four orders of magnitude. Should a genuinely non-uniform, multi-dimensional recurrence ever show up where $t$ no longer cancels out, bringing the heavy polyhedral machinery back is always an import away.

---

### Codebase Map

The scheduling and multi-stream runtime mechanisms discussed in this post live in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **8-anchor uniform-dependence difference-constraint solver (`propagate`)**: Rust step-planning core with zero ISL dependency, computing `[lo, hi)` phase windows and reporting phase-order inversions vs. `publish_lag` cycles.
- **Four-action associative recurrence matcher & parallel prefix scan**: PyTorch `make_fx` algebraic linear-action recognizer covering scalar multiply, diagonal mask, left matmul, and right matmul.
- **Multi-stream hardware arbitration**: Multi-GPU TP high-priority main stream (`priority=-1`) vs. side stream (`priority=0`) isolation and `pin_memory()` + `cuda.Event` asynchronous upload ring buffers.
