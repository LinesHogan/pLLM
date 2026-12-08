# Concurrent Residual Interventions and Fast-Weight Updates Under `torch.compile` and Tensor Parallelism: Finding the Seam Between Dynamic Intent and Static Graphs

> **TL;DR**: Open-source Test-Time Training (In-Place TTT) and activation steering scripts routinely hardcode `assert len(input_ids) == 1`. The bottleneck is not algorithmic parallelism, but structural friction between dynamic user code and static serving compilers. Rather than forking vLLM or writing custom C++/CUDA kernels, concurrent serving reduces to cutting four clean seams along the compiler's existing invariants. Hooking `fused_add_rms_norm`'s unmerged tuple boundary with dynamic tensor-pointer handles and pruning root additions via `make_fx` eliminates 61,440 extra kernels (retaining 99.5% throughput); composing `grad → vmap(chunk_size=1) → torch.compile` over isolated `float32` delta buffers preserves batch-invariant GEMM rounding and stops `bfloat16` from swallowing 99.998% of updates; and diffing global against sharded `FakeTensor` graphs at startup statically rejects cross-shard contractions that would break zero-collective `TP > 1` updates.

Inference-time adaptation turns serving from read-only forward passes into live state updates. In-Place TTT treats selected MLP `down_proj` matrices as per-request fast weights updated every token chunk; activation steering injects per-request direction vectors into the residual stream. Yet open their reference `generate` entrypoints, and the same guard almost always sits at the top:

```python
assert len(input_ids) == 1, "only support bs=1 for inference"
```

Our goal is straightforward: let algorithm authors write ordinary PyTorch for residual interventions and fast-weight updates while still running on production continuous batching, `torch.compile`, CUDA Graphs, and Tensor Parallelism (`TP > 1`). Every time you try the obvious implementation, however, the compiler and runtime push back.

Those failures look like four unrelated systems bugs, yet they all stem from one recurring design question: **where is the exact seam between dynamic user intent and the compiler's static graph?**

Without forking vLLM or maintaining custom C++/CUDA extensions across upstream releases, the only clean path is to align each mechanism with the invariants already enforced by the host runtime and compiler. Below, we walk through all four seams—from inter-layer activations to intra-layer weights, and from single-GPU batches to multi-GPU Tensor Parallelism.

---

## 1. Entering the Compiled Graph: The `fused_add_rms_norm` Tuple Seam and Dynamic Handles

The first tension is basic: where should a user's residual intervention actually attach?

Textbook Transformers end every sublayer with a standalone addition: `x = x + sublayer(norm(x))`. In vLLM's execution graph, that standalone `+` node does not exist. To save one full-hidden-width HBM round-trip per sublayer, vLLM defers each residual addition and fuses it into the *next* sublayer's `fused_add_rms_norm` C++ kernel.

That fusion spans all `2L + 1` normalization sites and exposes a uniform boundary. At every `fused_add_rms_norm` entry, the sublayer output `branch` and running `residual` are still unmerged, arriving as a two-tensor tuple `(branch, residual)`. Attaching at this tuple boundary leaves unhooked layers on the unmodified native C++ kernel with zero dispatch overhead.

![Unfused sublayer boundary with two HBM passes versus vLLM's 2L + 1 fused_add_rms_norm unmerged tuple seams](../assets/05-fig1.svg)

With the seam located, the next hurdle is avoiding Dynamo graph breaks. Breaking the graph is immediately expensive: on a 32-request `Qwen2.5-0.5B` benchmark, dropping out of CUDA Graphs to run Python callbacks yields `4,258 tok/s`, whereas staying in-graph reaches `12,174 tok/s`—nearly a 3× gap.

The standard bridge into a Dynamo graph is an opaque `@torch.library.custom_op`. However, its schema only accepts `Tensor` arguments and primitive scalars (`int`, `float`), not Python session objects. The intuitive workaround is passing an integer `session_id: int` to look up a process-global routing table.

That works fine for a single engine instance. The moment the same process closes Engine #1 and launches Engine #2 on the same architecture, activations cross-contaminate across sessions. Dynamo specializes every non-`Tensor` `int` input as a **compile-time constant** baked directly into the AOT cache; Engine #2 hits that cached artifact and keeps reading slot `1` from the closed first session.

The fix is separating *static topology* from *dynamic engine identity*. Every engine session already owns a persistent GPU routing tensor `reads[0]`. While the session is alive, the CUDA caching allocator cannot assign its physical address to any other tensor.

Passing `reads[0]` as a `Tensor` argument and keying the host routing table by its 64-bit device address `reads[0].data_ptr()` preserves AOT cache reuse while isolating concurrent or sequential engine instances. Meanwhile, the layer site index `hook: int` genuinely is a compile-time constant, so keeping it as an `int` lets Dynamo specialize each call site with zero runtime argument cost.

Repeated in-process engine lifecycles also expose a companion GPU memory leak. Compiler closures registered in Dynamo's global bytecode-hook registry are not unloaded automatically and pin closed engine graphs in HBM. Taking a before/after snapshot diff on `close()` and removing the session's hooks reclaims tens of GiB cleanly.

![Dynamo baking scalar int arguments into AOT constants versus dynamic session addressing via persistent Tensor data_ptr](../assets/05-fig2.svg)

---

## 2. Preserving Host Fusion: Pruning Redundant Root Additions with `make_fx`

Staying inside `custom_op` prevents graph breaks, yet it does not automatically preserve upstream operator fusion. Before running complex interventions, attach a trivial no-op—`def identity(x, y): return x + y`—to measure raw boundary cost.

On an 8,192-token `Qwen2.5-0.5B` benchmark, that single line drops throughput to **65.8%** of native vLLM. Total GPU kernel launches jump from `104,837` to `166,277`—an extra **61,440** kernels:

- `37,119` `memcpy` and `12,240` `direct_copy` launches staging tensors into and out of port buffers;
- `12,288` `zero_` kernels pre-clearing output buffers that are overwritten immediately;
- `12,288` standalone `bfloat16` `aten.add` kernels—because returning a single summed tensor `x + y` forces the residual sum out to HBM instead of keeping it in registers inside `fused_add_rms_norm`, only for `rms_norm` to read it back.

Buffer reuse removes the staging copies and zero-fills, leaving the `12,288` standalone additions. We should not force algorithm authors to rewrite their math just to satisfy a fused C++ kernel. Could we instead split an arbitrary single-tensor output `out` algebraically into `(out - x, x)` and feed that to `fused_add_rms_norm`?

Numerical parity rules that shortcut out. Adding an extra `bfloat16` subtraction and re-addition shifts intermediate rounding points, degrading worst-case sequence log-probability error against a `float32` reference from `0.243` to `0.394`.

To get both zero extra kernels and bit-identical `bfloat16` rounding, we inspect the expression structure at bind time rather than inverting floats at runtime. Tracing the user function once on zero-storage `FakeTensor`s via `make_fx` checks whether the **outermost root node** feeding the output is `aten.add.Tensor`:

```python
body = make_fx(trace, tracing_mode="fake", _allow_non_fake_inputs=True)(samples, arguments)
output = next(node for node in body.graph.nodes if node.op == "output")
(tail,) = output.args[0]
if isinstance(tail, fx.Node) and tail.target == torch.ops.aten.add.Tensor and not tail.kwargs:
    left, right = tail.args  # Once shapes/dtypes match, prune the root add and emit (left, right)
    set_tuple_output(body, output, (left, right))
    body.graph.erase_node(tail)
    body.recompile()
```

![Single-tensor return forcing standalone aten.add and an extra HBM round-trip versus make_fx root-addition pruning feeding fused_add_rms_norm directly](../assets/05-fig3.svg)

This pass mirrors the native kernel's input contract directly. Whenever the root node is a shape- and dtype-compatible tensor addition, pruning it hands `(left, right)` straight back to `fused_add_rms_norm`. Gated multiplications, low-rank projections, and nonlinearities inside either operand—such as `x + gate * silu(y @ W)`—all take this fast path.

In benchmarks, all `61,440` extra kernels drop to zero and throughput returns to **99.5%** of native vLLM. If the traced graph is purely `x + y`, the hook uninstalls itself entirely. Only when the root operator itself is non-additive (e.g., `tanh(x + y)`) does an isolated `torch.compile` pass fuse the user math and output write into a single Inductor kernel, paying one unavoidable HBM round-trip.

---

## 3. Breaking `assert bs == 1` for Fast Weights: Shape Locking and FP32 Delta Isolation

Residual seams only modify activations between layers while leaving model weights read-only. In-Place TTT goes deeper: every `chunk = 1024` tokens during the forward pass, each request differentiates a loss and updates its private `down_proj` fast weights (`[2560, 9728]` on `Qwen3-4B`), with subsequent tokens reading the updated weights immediately.

Under continuous batching, multiple requests hit chunk boundaries in the same batch. Turning a single-request scalar loss into a deterministic batched compiled graph depends on an exact functional composition:

```python
eager = torch.func.grad(loss)
# 1. Broadcast frozen base weights via None; 2. Lock GEMM M-dimension via chunk_size=1
eager = torch.vmap(eager, in_dims=(0, 0, None, 0), chunk_size=1)
compiled = torch.compile(eager, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
```

Two constraints govern this pipeline.

First is the **composition order (`grad → vmap → torch.compile`)**. `torch.func.grad` differentiates the masked scalar loss within a single request first, then `torch.vmap` maps across the batch dimension. Passing `None` in `in_dims` for the shared frozen base weight gives zero-copy broadcasting, and the outer `torch.compile` lowers the entire forward-and-backward pass into one static graph.

Second is **locking batch-size invariance with `chunk_size=1`**. Setting `chunk_size=1` inside `vmap` looks counter-intuitive when batching, yet it prevents cuBLAS tile drift. Whenever the update multiplies activations by the frozen base weight (`x @ base.T`), unchunked `vmap` flattens $B$ requests into a single `[B * C, H]` GEMM.

As the row count $M$ changes with active batch size $B$, cuBLAS heuristics switch tile kernels and alter internal `bfloat16` reduction order. The same request then produces slightly different gradients depending on co-scheduled batch size. Setting `chunk_size=1` locks every base-weight GEMM at `[C, H]` while keeping all chunks inside the same compiled graph.

Once batched differentiation runs, numerical verification on a real `Qwen3-4B` In-Place TTT checkpoint exposes a severe precision cliff: **cloning `bfloat16` base weights per request and accumulating updates in place ($W \leftarrow \text{BF16}(W + \Delta W)$) discards over 99% of every update.**

The culprit is floating-point **swamping**. `bfloat16` has only **7 mantissa bits**, giving a minimum relative step of $2^{-7} \approx 0.78\%$. Under the paper's `1e-5` Frobenius-norm update clipping, adding an update directly onto Layer 0's `down_proj` (**24,903,680** parameters) modifies **only 472 elements**. The remaining **99.998%** fall below half a ULP and round to zero, leaving just **0.97%** of the intended update norm.

The fix again separates *static base state* from *dynamic per-request delta*. Keep the shared base weight $W$ read-only in `bfloat16`, and store each request's update in a zero-initialized **`float32` delta buffer `delta`**.

Small gradients accumulate cleanly around zero in `float32`'s 23-bit mantissa without duplicating base weights. Forward reads simply add `inputs @ delta.to(inputs.dtype).T` onto the base linear projection. On a single GPU at 4k context, this isolated `float32`-delta design already beats the `bs = 1`-only Hugging Face reference at `bs = 1` (`59.6 tok/s` vs. `54.8 tok/s`, and +21% at 16k context), scaling to **`111.4 tok/s`** at `bs = 4`.

---

## 4. Scaling to Tensor Parallelism (`TP > 1`): Zero-Extra-Collective Reads and Dual-Graph Verification

Larger models require multi-GPU Tensor Parallelism (`TP > 1`). Under `TP = 2`, `down_proj` (`RowParallelLinear`) shards both input activations `[C, H/2]` and weights `[Out, H/2]` along the feature axis. Each GPU computes a local partial matmul, followed by a single host `all-reduce`.

Forward reads piggyback on that existing collective at zero communication cost. Instead of wrapping `RowParallelLinear.forward` after reduction, we sink the hook down to `quant_method.apply` *before* vLLM's `all-reduce`, accumulating each rank's local delta projection in `float32` into the partial sum. Reduction then completes with a single final `bfloat16` cast.

The real correctness hazard hides in `@pllm.train_in_forward` updates. When each rank only holds half the features `[C, H/2]`, running the user's update locally matches single-GPU execution only if the math never contracts across the sharded feature axis:

- **Token-axis outer products (`values.T @ inputs` in TTT)**: contract along chunk length `C`, leaving the sharded `H/2` columns independent. Local per-rank updates concatenate to the exact single-GPU result with zero communication.
- **Feature-axis contractions (`pred = inputs @ base.T` or `inputs.square().sum(-1)`)**: contract across the sharded `H` axis. Without an explicit cross-rank `all-reduce`, each GPU computes half the sum and silently corrupts its fast weights without raising any shape error.

Writing manual sharding rules for over a thousand ATen operators is a maintenance trap. A far simpler abstraction is letting the compiler verify **dimensional scaling invariance** at startup.

We trace the update function twice on `FakeTensor`s via `make_fx`: once at global width `H`, and once at shard width `H/2`. After dead-code elimination, we align live operator nodes pair by pair. If any operator consumes a sharded input (scaling `2 : 1` between the two graphs) yet produces an output with identical shape in both graphs, the sharded axis contracted locally inside that operator. Startup aborts immediately with an operator-level diagnostic.

![Dual FakeTensor graph diffing at global width H versus shard width H/2 admitting outer-product updates and rejecting feature-axis contractions at startup](../assets/05-fig4.svg)

---

## 5. Operational Boundaries and Trade-Offs

Together, these four seams form the execution backbone for `@pllm.custom_residual` and `@pllm.train_in_forward` in [pLLM](https://github.com/LinesHogan/pLLM), running without upstream patches across vLLM `0.27`–`0.32`. Two clear operational boundaries come with the design:

1. **Source-operator CUDA Graph capture overhead**: When custom residual hooks are active, the main model graph captures over source operators rather than whole-model Inductor fusion to avoid nested-FX tracing conflicts and guarantee bitwise neutral parity. Even with identity hooks attached across all 28 layers of a 7B model, throughput holds at **97%** of native vLLM (~3% fixed seam cost).
2. **Full-rank `float32` delta footprint and Prefix Caching**: Full-rank `float32` delta buffers scale linearly with adapted parameter count (`714 MiB` per request state root on 4B In-Place TTT). Because internal activations or fast weights diverge per request, Prefix Caching must be disabled whenever in-layer state mutations are active.

---

## Codebase Map

Key entrypoints and runtime symbols in [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM):

- **Declarative decorators**: `@pllm.custom_residual` (sublayer residual stream interventions) and `@pllm.train_in_forward` (chunked in-forward fast-weight updates).
- **Dynamo bridge & dynamic session routing**: opaque `@torch.library.custom_op("pllm::model_site", ...)` dispatching into host table `_SITES` keyed by persistent routing tensor address `reads[0].data_ptr()`, while static site index `hook: int` stays compile-time specialized.
- **In-process multi-lifecycle VRAM reclamation**: `close()` snapshot-diffs `torch._dynamo.convert_frame._bytecode_hooks` and `CleanupManager` to release compiler closures that would otherwise pin closed engine graphs in HBM.
- **FX root-add pruning & TP sharding verifier**: bind-time `FakeTensor` + `make_fx` pass pruning terminal `aten.add.Tensor` nodes into `(left, right)` tuples and diffing `H` vs. `H/2` graphs for sharded-axis contractions; `RowParallelLinear` delta reads hook `quant_method.apply` prior to host `all-reduce`.
