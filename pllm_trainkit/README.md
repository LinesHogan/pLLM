# Standalone PyTorch training toolkit

Copy the directory into a project with Python 3.11+ and PyTorch installed:

```bash
cp -r /path/to/pLLM/pllm_trainkit/ /path/to/project/
cd /path/to/project
python pllm_trainkit/examples/01_residual_and_looped_depth.py
```

There are no dependencies beyond PyTorch and the Python standard library. The
package never imports `pllm`, serving backends, or the parent compiled extension.

| Tool | Entry points | CPU example |
| --- | --- | --- |
| Residual and layer surgery | `attach_residual`, `run_layers`, `LayerTap`, stream helpers | [01](examples/01_residual_and_looped_depth.py) |
| Fast-weight overlays | `attach_overlay`, `ProjectionOverlay` | [02](examples/02_fast_weight_overlay_ttt.py) |
| Chunk execution and verification | `run_chunked`, `verify_chunk_equivalence` | [03](examples/03_dual_chunk_equivalence.py) |
| Sparse state undo log | `run_sparse_chunks`, `SparseChunkOutput` | [04](examples/04_sparse_state_undo_log.py) |
| Differentiable scans | `associative_scan`, `affine_scan` | [05](examples/05_differentiable_scan.py) |

## Residuals, depth schedules, history, and taps

`ResidualWrapper(base, combine)` computes `combine(x, base(x, ...))`.
`attach_residual(model, combine, names=("branch",))` installs these wrappers and
restores the original modules on exit, including exceptions. Names select exact
paths or leaf names; `predicate(path, module)` can select other boundaries.
Nested residual targets are rejected. For either attachment helper, select every alias
path that reaches the same child slot on a shared parent. A module combiner registers its parameters.
Function subclasses use `.apply`; ordinary callables and registered custom ops
work directly. Custom ops must provide an autograd implementation.

**Select a complete residual boundary.** The caller must consume the wrapped
result directly. An existing `x + branch(x)` would add `x` twice; attachment
cannot discover or rewrite an addition inside arbitrary Python code. Attach
before optimizer construction, `fully_shard`, and compilation. Structural
attachment needs exclusive model access. Keep it active through backward when
checkpoint replay looks up child modules on the model.

```python
y, tapped = run_layers(
    layers, x, schedule=(0, 1, 2, 1, 2, 3), lookahead=2,
    checkpoint=True, taps=(LayerTap(2),), tap_policy=KeepGrad(),
)
loss = y.square().mean() + tapped[2].square().mean()
```

Each layer implements `forward(x, *, depth: int, history: tuple[Tensor, ...])`.
`depth` counts executions, not layer identities. At execution `l`, `x` is `h_l`;
`history` contains `h_max(0,l-d), ..., h_(l-1)`, oldest first. With `d=2`,
`history[0]` is `h_(l-2)` once two previous inputs exist. History is empty at the
first layer. Taps select outputs by execution depth; `LayerTap(2)` returns `h_3`.
`KeepGrad()` retains their graph; `Detached()` returns detached views.

Checkpointing uses `use_reentrant=False` and captures each module and its depth.
Layers must be replay-safe. Put counters and logging in `on_step(depth, output)`,
which runs once per execution outside checkpoint replay. Side effects inside
layer forward methods can still repeat. No forward hooks or global tap buffers
are installed. `run_layers` also accepts an empty schedule and returns `x`.

`expand_streams(x, n)` maps `(..., H)` to `(..., n, H)` as an expanded view.
Do not mutate that shared-storage view in place. `collapse_streams` averages the
stream axis by default. With `weights` shaped `(n,)`, it computes a weighted sum
without normalizing the weights. Gradients reach both inputs and weights.

## Sparse table training

```python
def chunk(table, x_chunk, *params):
    ids = torch.tensor([3, 7], device=table.device)
    values = (table.index_select(0, ids) * params[0] + x_chunk).tanh()
    return SparseChunkOutput(values.sum(0), ids, values)

y, final = run_sparse_chunks(chunk, table, chunks, scale, sparse_dim=0)
```

`chunks` has shape `(C, ...)`; outputs stack on dimension zero. The table has
arbitrary rank and `sparse_dim` accepts positive or negative dimensions. Indices
are 1D int32/int64 tensors on the table device. Values match the table shape,
with the sparse axis replaced by the number of writes. Duplicate indices use
last-write-wins semantics; earlier duplicates receive zero write gradient.
Empty write sets work; empty chunk sequences are rejected.

The chunk rule must be deterministic, must not mutate inputs, and must return
`SparseChunkOutput`. A callable or module can implement the rule. Wrap custom
ops or autograd Function calls inside the rule to construct this dataclass.
Pass **all trainable parameters as positional tensor arguments** and use those
arguments in the rule, including for modules. Do not close over trainable module
weights instead. Parameters cross the custom Function boundary individually;
local recomputation uses detached leaves, and outer autograd delivers the
accumulated gradients to the original parameters and their hooks.

Forward clones one working table and saves only unique overwritten entries per
chunk. Backward clones the final table once into scratch storage, restores each
undo record exactly, and recomputes one chunk at a time. It does not copy the
full table per chunk. Returned outputs and final state remain unchanged across
backward, including repeated backward with `retain_graph=True`.

`inspect=callback` receives immutable `SparseMemoryStats` once after forward:
`entries_total=N`, `entries_saved=sum(U_t)`, and `dense_equivalent_entries=C*N`.
For `N=128`, `W=2` distinct writes, and `C=16`, undo activations contain 32 entries
instead of 2048: **64× fewer saved table entries**. This excludes inputs, outputs,
indices, the final table, backward scratch, and transient chunk activations; it
is not a claim about total peak training memory. Multiply entries by the other
table dimensions and element size to obtain undo tensor bytes.

Sparse recomputation supports **first-order gradients only** and real floating
tables. Integer chunks and frozen/unused parameters are allowed. Distributed
execution still requires the caller's normal DDP/FSDP setup; CPU tests verify
parameter hook delivery, not a multi-rank deployment.

## Overlays, chunk rules, and scans

`DenseDelta(delta)` and `LowRankAdapter(a, b, scale=1.0)` support shared or
per-example fast weights. A shared `delta` has shape `(out_features, in_features)`.
For the low-rank adapter, `a` has shape `(rank, in_features)` and `b` has shape
`(out_features, rank)`, matching serving's `Adapter(operator="low_rank")`.
The update is `scale * (x @ a.T) @ b.T`. Each matrix can independently take a
leading batch dimension. In that case the same formula applies within each example.

`CustomOverlay(fn)` accepts a callable, module, custom
op, or autograd Function subclass. `OverlayContext(policy, state)` binds a copied
mapping without copying or detaching its tensors. Fast weights remain
caller-owned. A module callback registers its parameters and buffers on the wrapper.
`attach_overlay` selects linear paths and restores them on exit.
Keep attachment active through backward when replay performs model lookups.

Chunk rules return `(output, state_updates)` for inputs `(batch, time, ...)`.
`run_chunked(step, chunk_rule, x, state, chunk=..., checkpoint=True)` routes full
chunks to `chunk_rule` and tails to `step`. Omitted state keys persist. Rules must
not mutate their inputs. `verify_chunk_equivalence` compares outputs, terminal
states, and input/state/explicit-parameter gradients using joint, output-only,
and state-only losses. Results are `EquivalencePass` or `EquivalenceFailure`.
Optional BF16 cosine and relative-L2 tolerances relax elementwise comparisons.

`associative_scan(combine, elems, dim=1)` performs an inclusive parallel scan over
tensor PyTrees in O(log T) stages and O(T log T) work. The combine must be
associative, preserve shapes/tree structure, and act independently across the
scan axis. `affine_scan(gates, updates, carry=None, dim=1, acc_dtype=None)` computes
`h_t = gates_t * h_(t-1) + updates_t`. The optional carry removes the scan axis;
results retain the accumulation dtype. Floating-point reassociation can produce
small differences from sequential execution.

## Bridge trained math to serving

| Operation | TrainKit | pLLM serving |
| --- | --- | --- |
| Custom projection | `CustomOverlay` returns the full projection, including the base contribution. | A custom adapter returns the delta that serving adds to the base projection. |
| Residual | `attach_residual` wraps a module and calls `combine(x, base(x))`. | `@pllm.custom_residual` binds the method to a declared residual site and layers. |
| Layer selection | `run_layers` numbers executions. A repeated layer has a new depth on each visit. | Layer selectors use physical layer indices. Map each depth through the training schedule. |
| Chunk updates | `run_chunked` processes the supplied sequence immediately, including its tail. | Buffered chunk updates carry partial chunks across serving calls until the chunk boundary. |
| Scan readout | An inclusive scan returns the state after each update. | An exclusive readout observes the incoming state. To align states, prepend the initial carry and shift the inclusive result by one position. |

In a separate serving integration:

1. Save learned tensors and specify the exact step equation, state layout,
   residual boundary, depth schedule, and sparse last-write semantics.
2. Map that equation onto the public `pllm` model-edit/state/custom-op APIs. Define
   request-owned state and write lifetimes explicitly; training wrappers are not
   automatic serving adapters.
3. Compare serving outputs and terminal state with the PyTorch reference before
   enabling batching, graph capture, or optimized kernels. Use
   `verify_chunk_equivalence` to establish step/chunk parity during development.

In the parent repository, start with [model edits](../doc/guides/model-edits.md),
[state](../doc/guides/state.md), and [custom ops](../doc/guides/custom-ops.md).
These links are optional reading and are not needed by the copied package.
