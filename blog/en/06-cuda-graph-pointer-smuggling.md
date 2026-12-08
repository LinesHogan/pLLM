# Dead Graphs, Live Tables: Smuggling Dynamic Pointers and Autograd Inside Frozen CUDA Graphs

> **TL;DR**: Serving engines capture decode steps into static CUDA Graphs to eliminate CPU launch overhead, freezing every kernel's tensor shapes and entry base addresses at capture time. Under `continuous batching`, however, per-request online training faces changing active `Batch Size`s, shuffling request rows, and upstream buffers that reallocate at new HBM addresses. Binding tensors directly either triggers frequent recaptures or bakes dangling pointers into the graph. Borrowing **Bindless Descriptor Tables** from graphics APIs decouples static ops from live memory targets: fixed slot tables absorb row shuffling, and an asymmetric read-only `Padding Sink` column absorbs partial batches inside a single full-capacity graph. For moving upstream tensors, GPU device pointers are physically plain `int64` integers—writing them into a fixed buffer each step lets Triton cast them back in registers. As long as losses stay independent along `dim=0` and stream side effects (warmup stores, cross-stream `gc` frees, defensive clones) are isolated, one static graph runs dynamic online training with zero recaptures and zero `D2H` sync.

Getting an online learning loop working in a single-request script is straightforward. On each generated token, compute a loss from hidden states, run `autograd` backward, and step per-request `AdamW` weights. Moving that loop into a concurrent serving engine hits an immediate wall—and that first wall is not on the GPU, but on the CPU.

During autoregressive decode, each request processes 1 token per step. A small GPU kernel finishes in a few microseconds. Launching it from Python, however, walks through the interpreter, the PyTorch dispatcher, and the CUDA driver. Disabling CUDA Graphs on a 0.5B model cuts throughput in half from CPU launch gaps alone. Add backward gradients and optimizer updates, and one step launches fifty to sixty small kernels. To erase that host-side launch overhead, online training must live inside a static CUDA Graph just like the trunk model.

![Eager CPU kernel launch gaps versus static CUDA Graph single-launch replay](../assets/06-fig1.svg)

Put both sets of constraints side by side, and they collide head-on. CUDA Graphs require **constant tensor shapes, constant kernel entry base pointers (`data_ptr`), and zero `D2H` synchronization**. Yet the outer `continuous batching` scheduler changes every step. Active `Batch Size` changes, request row positions shuffle, and upstream tensors (such as sampler feedback buffers) periodically free old blocks and reallocate at new HBM addresses.

---

## 1. Dead Graphs, Live Tables: When Requests Shuffle Rows Every Step, How Does a Frozen Graph Find Their State?

"Fixed instruction stream, moving memory targets" is not a new problem. OS virtual memory page tables and **Bindless Descriptor Tables** in Vulkan and DirectX 12 solved it long ago. Compiled shader code never changes because it binds a single fixed-address integer table. Before each frame, the CPU writes active resource slots and addresses into that table, and the GPU dereferences them indirectly.

Carry that pattern into PyTorch and Triton, and the runtime data layout reduces to six words: **dead graphs, live tables.**

At engine startup, we allocate two buffers whose base addresses never change. One is a paged physical state pool `pool[capacity, *field_shape]` holding parameter and optimizer pages. The other is a `~20 KB` fixed-address `int64` routing table `TableLayout`. Before each replay, the CPU populates this table in pinned host memory and copies it asynchronously to HBM in `~6 µs`.

With `TableLayout` in place, the first layer of dynamism—**requests shuffling row positions every step**—dissolves immediately. Suppose Request A sits at row 0 on step $t$. On step $t + 1$, an earlier request finishes and Request C moves into row 0. Graph kernels never bind per-request tensors; they bind only the `pool` base pointer and the `TableLayout` base pointer. At runtime, kernels read `src` and `dst` slot IDs from the table's `rows` segment, load from `pool[src]`, and store back to `pool[dst]`. Reshuffling requests across steps merely updates a handful of `int64` integers in the table.

---

## 2. When a Partial Batch Arrives Below Capacity: How Does One Padding Sink Column Avoid Multi-Bucket Recapture?

Slot indirection handles row shuffling at full capacity, **yet production traffic rarely sits pinned at max capacity.** Suppose capacity is configured for $R = 128$ rows and $S = 128$ request states. On an off-peak step, only 30 active requests arrive—what happens to the remaining 98 empty rows?

Stateless forward decode typically pre-records a dozen CUDA Graphs bucketed by `Batch Size`. Online training includes backward passes, however, and each captured graph holds a private memory pool for intermediate autograd activations. Recording dozens of `(rows, states)` bucket graphs multiplies those private pools and starves the KV cache.

To capture **one single full-capacity ($R = 128$) graph**, the 98 padded rows must satisfy three invariants at once. Forward loads must not produce `NaN`s from invalid slots, backward passes must contribute zero gradients to live states, and optimizer writes must not overwrite valid pages in `pool`. We enforce all three with an asymmetric column split in `TableLayout`. The read table `sources` has `S + 1` columns (`0..S`), while the write table `destinations` has only `S` columns (`0..S-1`). That extra column `S` serves as a read-only **Padding Sink**:

- **Read stage**: Padded rows `rows[30..127]` all map to state ID `S`, where `sources[..., S]` is fixed to `-1`. Load kernels mask negative slots to `0.0`, preventing out-of-bounds reads and `NaN`s.
- **Gradient stage**: Multiplying per-row loss by `active_mask` (`0.0` on padded rows) zeroes out gradient contributions to live states.
- **Write stage**: `destinations` has no column `S`. Store kernels iterate only over `0..S-1` and drop padded results with zero HBM writes.

![Fixed-shape TableLayout and asymmetric Padding Sink with S+1 read columns and S write columns](../assets/06-fig2.svg)

Whether 1 request or 128 requests arrive, the frozen graph runs the same fixed tensor shapes. That same principle—resolving branches inside tables and slots—also handles data-dependent conditional updates. Even if an algorithm updates weights only when loss crosses a threshold, the CPU never calls `.tolist()` to trigger a `D2H` sync. Instead, it pre-allocates fresh `dst` slots for all active requests up front. Whenever a row misses the update condition, an in-graph kernel simply copies `pool[src]` into `pool[dst]`.

---

## 3. When Upstream Tensors Move to New HBM Addresses: How Do You Pass a Live Pointer Through a Fixed int64 Table?

We allocate `pool` and `TableLayout` ourselves, so their base pointers remain unchanged. **External tensors handed over by upstream host stages (such as freshly produced sampler feedback tensors) are not under our control.** Whenever upstream resizes its `Batch Size`, PyTorch's caching allocator can free the old block (say `0x7f881200`). Next, it allocates a new block at a different HBM address (say `0x7f889a00`).

At first glance that looks like a catch-22. Passing the external `Tensor` directly as a graph argument freezes old address `0x7f881200` into the command buffer. On the next replay, the kernel reads freed memory. Yet if you do not pass the tensor into the graph, how can in-graph ops read upstream data?

Look one layer beneath PyTorch's `Tensor` wrapper at the hardware representation, and the answer is right there—**wait a second: under 64-bit unified virtual addressing (UVA) on modern GPUs, isn't a device pointer (`T*`) physically just an ordinary `int64` integer?**

CUDA Graphs freeze the *base addresses of kernel entry buffers*. They never freeze the *`int64` numbers stored inside a fixed-address buffer*. So we never pass the external tensor as a graph argument at all. Before each replay, the CPU calls `external_tensor.data_ptr()` to grab its current 64-bit address. It then writes `(ptr, stride0, stride1)` as three plain `int64` integers into `descriptor[0..2]` inside `TableLayout` (at fixed `0xAAAA0000`). On replay, the kernel dereferences the live HBM block automatically.

![Direct tensor arguments read freed HBM after reallocation, whereas fixed-address int64 table indirection swings the dereferenced pointer to the live block each step](../assets/06-pointer-swing.gif)

Inside Triton, loading `int64` slots from constant `descriptor`, casting back to a typed pointer `T*` in registers, and gathering strided rows takes 10 lines:

![Loading int64 descriptor slots from fixed-address TableLayout and casting back to a 2D device pointer in Triton](../assets/06-fig3.svg)

```python
@triton.jit
def _gather_rows(descriptor, rows, output, width: tl.constexpr):
    row = tl.program_id(0) // tl.cdiv(width, 256)
    col = (tl.program_id(0) % tl.cdiv(width, 256)) * 256 + tl.arange(0, 256)
    # Capture binds only constant `descriptor`; runtime casts the loaded int64 back to T*
    address = tl.load(descriptor).to(tl.pointer_type(output.dtype.element_ty))
    stride0 = tl.load(descriptor + 1)
    stride1 = tl.load(descriptor + 2)
    index = tl.load(rows + row)
    value = tl.load(address + index * stride0 + col * stride1, col < width, 0)
    tl.store(output + row * width + col, value, col < width)
```

One `.to(tl.pointer_type(...))` cast decouples the capture lifetime of the frozen CUDA Graph from the allocation lifetime of upstream tensors.

---

## 4. What Does CUDA Graph Capture Actually Record: Why Do Warmup, Cross-Stream GC, and `torch.compile` Trip Over Stateful Graphs?

Once an `int64` routing table resolves all three layers of dynamic addressing, running stateful CUDA Graphs in production still surfaces strange failures. Live weights get silently corrupted, captures abort intermittently, or compiler fusion makes latency worse.

You do not need to memorize these as disconnected gotchas; all three follow from one underlying mechanism. **A CUDA Graph recorder does not understand Python math—it simply records every memory store and allocator event hitting the capturing stream.** **At the same time, mutating a persistent state pool in place clashes directly with pure-functional graph compilers.**

Trace forward from those two facts, and three classic traps explain themselves:

1. **Warmup and capture execute real instructions, so unmasked in-place writers corrupt live state.**  
   Before `torch.cuda.graph` capture, standard practice runs 3 warmup passes on a private stream so cuBLAS and Triton finish lazy workspace allocations. If the graph ends with an in-place paged `AdamW`, 3 warmup passes plus 1 capture pass overwrite live parameters four times with uninitialized scratch buffers. The fix follows directly: call `destinations.fill_(-1)` before warmup and capture to mask all destination slots. All four passes become strictly read-only against `pool`, and real destination slots are restored on replay.
2. **Allocator events are recorded too, so background cross-stream `gc` frees abort capture.**  
   When `operation not permitted when stream is capturing` fires intermittently, engineers usually hunt for stray `.item()` calls. The real culprit is often Python's cyclic garbage collector (`gc`). Allocating wrapper objects mid-capture can trip a GC threshold and finalize a dead tensor. If that tensor was last used on *another* CUDA Stream, its C++ destructor emits a cross-stream free event into the allocator. That event hits the capturing stream and aborts capture immediately, so capture windows must be wrapped with `gc.disable()`. A similar pool-lifecycle trap appears with device-side conditional `IF` nodes: PyTorch's C++ internals increment the graph memory pool refcount twice across conditional scope entry and exit, whereas `CUDAGraph.reset()` decrements it once. Checking pool refcounts exposes the manual scope release needed to stop pool leaks.
3. **When an in-place state pool meets `@torch.compile`, check profiler wall time rather than counting kernels.**  
   After capturing a training step, wrapping it in `@torch.compile` looks like an easy way to fuse fifty small ops. In our measurements, side-stream kernel launches did drop from `59` to `25`. Yet per-step GPU duration regressed from **`~180 µs` to nearly `260 µs`**. Opening the profiler showed why: the compiler inserted a `~40 µs` `clone_paged_adamw_slice` kernel before `AdamW`. `AOTAutograd`'s Functionalization pass requires side-effect-free pure functions, so seeing an in-place write into the persistent state pool caused it to clone the slice out and copy it back. Once CUDA Graphs have already erased CPU launch overhead, layering pure-functional compilation onto in-place pools wastes HBM bandwidth on defensive copies.

---

## 5. What Zero-Recapture Graphs Buy—and Their Two Invariant Boundaries

This fixed `int64` descriptor-table architecture powers all per-request online training graphs in **[pLLM](https://github.com/LinesHogan/pLLM)**. At 128-way concurrency on a 7B model, asynchronously updating the `20 KB` routing table takes `~6 µs` on the CPU. Replaying the full forward loss, backward pass, and paged `AdamW` step takes `~600 µs` on the GPU—with zero recaptures and zero `D2H` synchronization.

There is no free lunch in systems engineering. Trading multi-bucket graphs for "one graph, zero recaptures" via `Padding Sink` and `int64` pointer tables comes with two explicit boundaries:

1. **Full-capacity GEMM compute during low concurrency**: When active requests fall below capacity $R$, padded rows issue zero state writes, yet they still participate in fixed-shape forward and backward matrix multiplies. Size $R$ to realistic peak concurrency rather than over-provisioning arbitrarily.
2. **Strict row independence along `dim=0` in loss functions**: Live rows and `Padding Sink` rows share the same `batch` tensor, so losses and normalizations must stay independent along `dim=0`. Any unmasked cross-row `.mean()` mixes `0.0` sink values directly into live request gradients.

---

### Codebase Map

Corresponding static-graph descriptor table and pointer-indirection implementation in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Fixed-address routing table & asymmetric `Padding Sink` (`TableLayout`)**: state-pool routing and single-graph capture runtime
- **External dynamic tensor `int64` descriptor gather & paged `AdamW` kernels**: Triton `_gather_rows` and in-graph optimizer execution path
