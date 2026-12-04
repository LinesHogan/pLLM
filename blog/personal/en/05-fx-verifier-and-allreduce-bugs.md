# A Voight-Kampff Test for `All-Reduce`: Three Expressions That Fooled a `torch.fx` Verifier

> **TL;DR**: In a tensor-parallel `RowParallelLinear` layer, adding a custom delta into the backbone's local sum lets both share a single `All-Reduce(SUM)` and saves a collective round-trip. After local matrix multiplication, however, 1-GPU and sharded tensors share the exact same `[B, O]` shape, so `FakeTensor` shape checks will not catch broken math. We wrote a small CPU `make_fx` verifier to check cross-rank additivity, only to watch three FX graph quirks slip past it: `node.all_input_nodes` deduplicating `z * z`, string-prefix matching on `"div"` admitting floor division, and a zero-factory carve-out bypassed by `out.view(-1).fill_(1.0)`. This note walks step by step through each failure, its minimal fix, and a twenty-line pure-CPU two-shard differential test for checking the verifier itself.

In *Blade Runner*, the Voight-Kampff test exists for one reason: from the outside, a Replicant is indistinguishable from a human. After the local matrix multiplication in a tensor-parallel `RowParallelLinear` layer, tensors present the exact same problem.

Start with concrete numbers on two GPUs. `RowParallelLinear` splits the input activation along its last dimension and splits the weight matrix along its input rows: GPU 0 computes its local sum `y0 = 2`, GPU 1 computes `y1 = 3`, and a single cross-GPU `All-Reduce(SUM)` adds them to recover the single-GPU answer `2 + 3 = 5`.

When a workload adds a custom side branch at that layer—such as a low-rank delta, a light gate, or a projection readout—running one `All-Reduce` for the backbone and a second for the side branch wastes a collective round-trip. Adding both local sums before reducing merges $\operatorname{AR}(y_r) + \operatorname{AR}(\Delta_r)$ into $\operatorname{AR}(y_r + \Delta_r)$ and removes that second collective (this saves a collective communication round, not GPU kernel launches).

Not every expression can enter that shared reduction. Using the same `z0 = 2`, `z1 = 3` (single-GPU total `z = 5`), test three downstream expressions through `All-Reduce(SUM)`:

- **Linear scaling `2 * z`**: 1-GPU gives `2 * 5 = 10`; summing per-rank results gives `4 + 6 = 10`. Safe to merge.
- **Squaring `z * z`**: 1-GPU gives `5 * 5 = 25`; squaring per rank and summing gives `4 + 9 = 13`, dropping the cross term `2 * 2 * 3 = 12`. Wrong.
- **Constant `1.0`**: 1-GPU gives `1.0`; returning `1.0` on two ranks sums to `2.0`, scaling the constant by the rank count. Wrong.

The catch is that once the local matmul finishes, the 1-GPU tensor and every per-rank shard already have the exact same shape `[B, O]`. Standard `FakeTensor` shape checks pass all three paths without a whisper until multi-GPU execution drifts.

![RowParallel local matmul matches 1-GPU shapes yet diverges across All-Reduce(SUM) depending on linearity](../../assets/personal-05-fig1-en.svg)

That gives us a crisp admission rule: nonlinear ops are fine *before* contracting the sharded dimension (as long as the contraction forms a valid local sum), but once a `PartialSum` is formed, any subsequent transform $g$ (with rank-identical parameters $\theta$) before `All-Reduce(SUM)` must preserve additivity:

$$g\!\left(\sum_{r=0}^{P-1} z_r;\; \theta\right) = \sum_{r=0}^{P-1} g(z_r;\; \theta)$$

---

To check that property on CPU in milliseconds without spawning distributed workers, we trace the function with PyTorch's `make_fx` and propagate three distributed semantics:

- `Sharded(dim)`: partitioned across ranks along `dim` (such as the `RowParallelLinear` input shard);
- `Replicated`: identical value on every rank (independent parameters, Python scalars, replicated inputs);
- `PartialSum`: per-rank tensors whose sum equals the single-GPU value (such as `z0 = 2, z1 = 3`).

If you have never written an FX pass before, five lines are enough to see the whole graph representation. Trace the simplest valid scaling `2.0 * z`:

```python
import torch
from torch.fx.experimental.proxy_tensor import make_fx

gm = make_fx(lambda z: 2.0 * z)(torch.zeros(2, 4))
print(gm.graph)
```

`make_fx` produces a three-line graph:

```text
graph():
    %z_1 : [num_users=1] = placeholder[target=z_1]                               # input node
    %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%z_1, 2.0), kwargs = {})
    return mul                                                                   # output node
```

Every `call_function` node exposes three fields: the op overload `node.target`, positional `node.args`, and keyword `node.kwargs`. Walk forward from `placeholder` to `output`; if the returned node still carries `PartialSum`, admit it into the shared `All-Reduce`.

That first verifier takes sixteen lines, paired with a four-line two-shard check (paste straight into a local CPU Python session):

```python
def naive_admit(fn) -> bool:
    gm = make_fx(fn)(torch.zeros(2, 4))
    roles: dict[torch.fx.Node, str] = {}
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            roles[node] = "partial"
        elif node.op == "call_function":
            op = str(node.target).split(".")[1]
            inputs = [n for n in node.all_input_nodes if n in roles]
            if op in ("add", "sub") and len(inputs) == 2 and all(roles[n] == "partial" for n in inputs):
                roles[node] = "partial"
            elif op == "mul" and sum(roles[n] == "partial" for n in inputs) == 1:
                roles[node] = "partial"
            elif op == "div" and len(inputs) == 1 and roles[inputs[0]] == "partial":
                roles[node] = "partial"
        elif node.op == "output":
            return roles.get(node.args[0]) == "partial"
    return False

def check_tp2(name, fn, a, b):
    single = fn(a + b)[0, 0].item()
    tp2_sum = (fn(a) + fn(b))[0, 0].item()
    print(f"{name:10s} | admit={naive_admit(fn)!s:5s} | 1-GPU={single:5.1f} | TP=2 sum={tp2_sum:5.1f}")

z0, z1 = torch.full((2, 4), 2.0), torch.full((2, 4), 3.0)
check_tp2("scale", lambda z: 2.0 * z, z0, z1)
check_tp2("add_bias", lambda z: z + 1.0, z0, z1)
```

The baseline looks clean: `scale` passes with `10.0 == 10.0`, while `add_bias` (`PartialSum + Replicated`, which adds `+ 1.0` twice) is rejected:

```text
scale      | admit=True  | 1-GPU= 10.0 | TP=2 sum= 10.0
add_bias   | admit=False | 1-GPU=  6.0 | TP=2 sum=  7.0
```

Then we tried three adversarial expressions.

---

**First false approval — multiplication counting: if we required exactly one `PartialSum` input, why did `z * z` pass?**

Run `z * z` through `check_tp2`:

```python
check_tp2("square", lambda z: z * z, z0, z1)
# square     | admit=True  | 1-GPU= 25.0 | TP=2 sum= 13.0
```

Single-GPU computes `25.0`, two-rank reduction computes `13.0`, and `naive_admit` returns `True`. Look back at the two lines handling `mul`:

```python
inputs = [n for n in node.all_input_nodes if n in roles]
if op == "mul" and sum(roles[n] == "partial" for n in inputs) == 1:
    roles[node] = "partial"
```

Printing the `%mul` node's attributes from `make_fx(lambda z: z * z)(torch.zeros(2, 4))` shows the mismatch right away:

```text
mul.args            -> (%z_1, %z_1)   # two positional operand slots
mul.all_input_nodes -> [%z_1]         # deduplicated by node identity, length 1
```

![z * z has two argument edges in make_fx, but node.all_input_nodes deduplicates them into one](../../assets/personal-05-fig2-en.svg)

`node.all_input_nodes` is a deduplicated predecessor set intended for graph traversal, not an ordered operand list. Because `%z_1` occupies both operand slots, deduplication collapses `(%z_1, %z_1)` to `[%z_1]`, making a quadratic look like linear scaling.

Fix it by flattening the argument tree to preserve multiplicity and writing a strict positive rule for `aten.mul`:

```python
from torch.utils._pytree import tree_leaves

args = [x for x in tree_leaves((node.args, node.kwargs)) if isinstance(x, torch.fx.Node)]
if node.target in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar):
    if sum(roles.get(n) == "partial" for n in args) == 1 and all(
        roles.get(n) in ("partial", "replicated") for n in args
    ):
        roles[node] = "partial"
```

That rejects `PartialSum * PartialSum`, `PartialSum * Sharded`, and unknown roles in one pass.

---

**Second false approval — division matching: both ops are named `div`, so why did `rounding_mode="floor"` sum to `0`?**

Dividing by a rank-identical non-zero constant preserves additivity: $(z_0 + z_1) / c = z_0 / c + z_1 / c$. Now try floor division on `z0 = 2.0, z1 = 2.0`:

```python
check_tp2("floor_div", lambda z: torch.div(z, 3.0, rounding_mode="floor"), z0, z0)
# floor_div  | admit=True  | 1-GPU=  1.0 | TP=2 sum=  0.0
```

Single-GPU computes $\lfloor (2+2)/3 \rfloor = 1.0$, while per-rank floor division sums to $\lfloor 2/3 \rfloor + \lfloor 2/3 \rfloor = 0.0$, yet `naive_admit` approves it.

The culprit is the string slice `op = str(node.target).split(".")[1]`. Print the `make_fx` targets for true division and floor division side by side:

```text
z / 3.0                                  -> target=aten.div.Tensor,      kwargs={}
torch.div(z, 3.0, rounding_mode="floor") -> target=aten.div.Tensor_mode, kwargs={'rounding_mode': 'floor'}
```

Splitting on `"."` and taking element `1` flattens both `aten.div.Tensor` and `aten.div.Tensor_mode` to `"div"`. Matching only the family prefix dropped the overload suffix and `kwargs`, treating nonlinear `floor` and `trunc` division like true floating-point division.

Drop string slicing and bind exact `OpOverload` objects instead:

```python
LINEAR_DIV = (torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
if node.target in LINEAR_DIV and node.kwargs.get("rounding_mode") is None:
    lhs, rhs = node.args[0], node.args[1]
    if roles.get(lhs) == "partial" and _is_nonzero_replicated(rhs, roles):
        roles[node] = "partial"
```

Because division is asymmetric, the operand rules split into two conditions:

- **Numerator must be `PartialSum`**: rejects `3.0 / z`, where the partial sum sits in the denominator;
- **Denominator must be rank-identical (`Replicated` or scalar) and non-zero**: rejects `z / z`, sharded divisors, and the IEEE 754 zero-divisor split where $z_0 = 1.0, z_1 = 0.0, c = 0.0$ gives $(1+0)/0 = +\infty$ on one GPU but $1/0 + 0/0 = +\infty + \text{NaN} = \text{NaN}$ across two.

---

**Third false approval — the all-zero carve-out: why does `out.fill_(1.0)` get caught while `out.view(-1).fill_(1.0)` slips through?**

Sometimes an inactive branch wants to return an all-zero delta via `torch.zeros_like(z)`. Returning the same constant $c$ (`Replicated`) on $P > 1$ ranks sums to $P \cdot c$, and over real numbers $P \cdot c = c$ has only one solution: $c = 0$.

Following that logic, we added a three-line exit carve-out allowing `zeros`, `zeros_like`, or `new_zeros` directly:

```python
ZERO_OPS = (torch.ops.aten.zeros.default, torch.ops.aten.zeros_like.default, torch.ops.aten.new_zeros.default)
if node.target in ZERO_OPS:
    roles[node] = "zero"
# Output check: return roles.get(node.args[0]) in ("partial", "zero")
```

We immediately tested an in-place mutation (`case_direct_fill`) and watched the verifier reject it. Then we inserted one `.view(-1)` call (`case_view_fill`), and the verifier let `1.0` walk straight through:

```python
def case_direct_fill(z):
    out = torch.zeros_like(z)
    out.fill_(1.0)
    return out

def case_view_fill(z):
    out = torch.zeros_like(z)
    out.view(-1).fill_(1.0)
    return out

# direct_fill | admit=False | 1-GPU=  1.0 | TP=2 sum=  2.0
# view_fill   | admit=True  | 1-GPU=  1.0 | TP=2 sum=  2.0
```

Put both `make_fx` graphs (with unrelated kwargs omitted) next to each other, and the structural difference stands out immediately:

```text
# case_direct_fill: ProxyTensor rebinds out to %fill_
%zeros_like = aten.zeros_like.default(%z_1)
%fill_      = aten.fill_.Scalar(%zeros_like, 1.0)   # users=1
return fill_                                        # <-- output points to fill_; rejected

# case_view_fill: mutation hits the view while out stays bound to %zeros_like
%zeros_like = aten.zeros_like.default(%z_1)         # users=2
%view       = aten.view.default(%zeros_like, [-1])
%fill_      = aten.fill_.Scalar(%view, 1.0)         # <-- users=0, dangling side branch
return zeros_like                                   # <-- output still points to zeros_like; admitted
```

![Direct out.fill_(1.0) rebinds output to %fill_, while out.view(-1).fill_(1.0) mutates shared storage while output still returns %zeros_like](../../assets/personal-05-fig3-en.svg)

`case_direct_fill` gave a false sense of security because `out.fill_(1.0)` rebound the Python variable `out` to `%fill_`. Once `out.view(-1)` creates a view sharing the same underlying storage, `.fill_(1.0)` overwrites the buffer to `1.0` while `output` still returns `%zeros_like`. In an unfunctionalized `make_fx` graph, node def-use edges do not represent complete value and storage-effect dependence.

One related pitfall when slicing FX graphs by hand: even though `%fill_` above has `num_users = 0`, `node.is_impure()` is `True`, so PyTorch's `eliminate_dead_code()` keeps it alive. A custom backward slicer from `output` that forgets `is_impure()` will silently drop the write node altogether.

Two distinct fix boundaries apply here depending on what your pass needs:

- **Inside this lightweight, unfunctionalized verifier**: delete the zero-factory exit carve-out. Be honest about the scope—this removes an unsound shortcut that assumed no later aliased write, rather than implementing general alias analysis. And avoid constructing zero via `0.0 * z`, since in IEEE 754 `0.0 * inf` evaluates to `NaN`;
- **Inside a general pass that must track value properties across mutations**: do not patch alias heuristics onto a raw graph. Wrap the callable with `torch.func.functionalize` before `make_fx`; `make_fx(functionalize(case_view_fill))` rewrites the aliased write into a pure value chain `zeros_like -> view -> fill(1.0) -> view_1 -> return view_1`, turning the storage side effect back into an explicit data edge.

---

The enduring twist in *Blade Runner* is that the testing instrument itself is never above suspicion. Static verifiers are no different: reviewing your own propagation rules by eye leaves blind spots intact until multi-GPU outputs drift.

You do not need an NCCL process group or multiple GPUs to test the verifier. Translate the additivity invariant directly into a twenty-line pure-CPU two-shard differential check:

```python
def check_verifier_case(admit, fn, *, should_admit: bool) -> None:
    admitted = admit(fn)
    assert admitted is should_admit, f"expected admit={should_admit}, got {admitted}"
    if not admitted:
        return

    # For every admitted function, simulate two-rank All-Reduce(SUM) on CPU
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        z0 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        z1 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        expected = fn(z0 + z1)
        actual = fn(z0) + fn(z1)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
```

Run it in two tiers:

1. **Deterministic counterexamples first**: pin `z * z`, `torch.div(z, 3.0, rounding_mode="floor")`, `3.0 / z`, and `case_view_fill` to `should_admit=False` so any regression fails immediately.
2. **Randomized two-shard checks on every admitted case**: compare `fn(z0 + z1)` against `fn(z0) + fn(z1)` across random inputs. Use `assert_close` rather than bitwise equality—floating-point addition is not strictly associative, so rounding tolerance is expected while structural bugs like `25` vs. `13` or `1.0` vs. `2.0` fail loudly.

This admission check now runs in the open-source `pLLM` project's `TP > 1` row-parallel readout verification. Its boundary is explicit: node-by-node propagation proves a sufficient condition, not general symbolic equivalence. Expressions like `(z + 1.0) - 1.0`—which step outside `PartialSum` at an intermediate node and recover linearity only by later algebraic cancellation—are conservatively rejected. Rejecting a few clever cancellations is a small price for millisecond CPU checks with zero distributed setup and no bad math entering `All-Reduce`.
