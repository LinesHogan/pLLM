# 给 `All-Reduce` 做一次 Voight-Kampff 测试：三次骗过 `torch.fx` 验证器的错误放行

> **TL;DR**：在多卡行并行线性层（`RowParallelLinear`）里，把自定义旁路增量并入主干局部和可以共享同一次 `All-Reduce(SUM)`，省掉一轮跨卡集合通信；但局部矩阵乘完成后单卡与分片张量形状同为 `[B, O]`，靠 `FakeTensor` 形状对比拦不住算错。我们用 `make_fx` 在 CPU 上手写了一个静态验证器检查跨卡加性保持，却接连被原始 FX 图的三处细节骗过：输入节点自动去重放行了 `z * z`、算子包名字符串匹配漏掉了 `floor` 取整除法、零张量出口特例被 `.view(-1).fill_(1.0)` 绕过。本文按渐进示例逐一拆解这三处 FX 读图盲区与修复代码，并给出 20 行纯 CPU 双分片差分自检写法。

在《银翼杀手》里，Voight-Kampff 测试存在的唯一理由，是从外表分不出仿生人与真人。在多卡张量并行（Tensor Parallelism）下，做完局部矩阵乘之后的张量面对的是同一个困境。

先拿两张 GPU 算一笔直白的数字账。Transformer 的行并行线性层（`RowParallelLinear`）会把输入特征沿最后一维切成两半，权重矩阵同步按行切成两半：GPU 0 用自己那一半算出局部和 `y0 = 2`，GPU 1 用另一半算出局部和 `y1 = 3`，最后通过一次跨卡 `All-Reduce(SUM)` 相加，还原出单卡真值 `2 + 3 = 5`。

如果要在这一层顺手叠加一个自定义增量（例如低秩旁路、轻量门控或投影读出），朴素做法是主干归约一次、旁路再归约一次，白多一轮跨卡通信。只要把两者的局部和在归约前先加在一起，把 $\operatorname{AR}(y_r) + \operatorname{AR}(\Delta_r)$ 合并为一次 $\operatorname{AR}(y_r + \Delta_r)$，就能省掉第二次集合通信（这里省的是跨卡通信轮次，不是 GPU 内核融合）。

可并不是所有算式都能放进这次共享归约。沿用上面 `z0 = 2`、`z1 = 3`（单卡总和 `z = 5`）的例子，拿三条下游变换过一遍 `All-Reduce(SUM)` 立刻见分晓：

- **线性缩放 `2 * z`**：单卡得 `2 * 5 = 10`；双卡各算各的再求和得 `4 + 6 = 10`，一致，可以合并；
- **平方 `z * z`**：单卡得 `5 * 5 = 25`；双卡各自平方再求和得 `4 + 9 = 13`，少了跨卡交叉项 `2 * 2 * 3 = 12`，算错；
- **常量 `1.0`**：单卡得 `1.0`；两张卡各返回一个 `1.0` 再求和变成 `2.0`，被卡数放大了，算错。

麻烦在于，局部矩阵乘落地之后，单卡张量和分片卡上的局部和形状就已经都是 `[B, O]`。上面三条路径在常规的 `FakeTensor` 形状检查里全都会亮绿灯，只有真跑进多卡 `All-Reduce` 才会把数算歪。

![行并行局部乘输出形状已与单卡一致，但不同变换过 All-Reduce(SUM) 后结果分叉](../assets/personal-05-fig1-zh.svg)

因此需要一条明确的数学准入条件：分片维收缩之前允许任意非线性计算（只要收缩后形成合法局部和），但一旦形成局部和（`PartialSum`），之后到 `All-Reduce(SUM)` 之间的这段变换 $g$（参数 $\theta$ 各卡一致）必须满足加性保持：

$$g\!\left(\sum_{r=0}^{P-1} z_r;\; \theta\right) = \sum_{r=0}^{P-1} g(z_r;\; \theta)$$

---

要在不拉起多卡进程的前提下在 CPU 上毫秒级检查这条性质，最顺手的工具是 PyTorch 自带的 `make_fx`。我们先给计算图里的每个张量标上三类分布式语义：

- `Sharded(dim)`：沿维度 `dim` 切分在各张卡上（例如 `RowParallelLinear` 的输入分片）；
- `Replicated`：每张卡上值相同（例如独立参数、Python 标量、各卡一致的输入）；
- `PartialSum`：各张卡上的张量相加才等于单卡真值（例如局部矩阵乘产出 `z0 = 2, z1 = 3`）。

如果你之前没写过 FX Pass，先看一段 5 行代码就能认全 `make_fx` 产出的对象。把最简单的合法缩放 `2.0 * z` 交给 `make_fx`：

```python
import torch
from torch.fx.experimental.proxy_tensor import make_fx

gm = make_fx(lambda z: 2.0 * z)(torch.zeros(2, 4))
print(gm.graph)
```

打印出来的计算图只有三行：

```text
graph():
    %z_1 : [num_users=1] = placeholder[target=z_1]                               # 输入占位节点
    %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%z_1, 2.0), kwargs = {})
    return mul                                                                   # output 返回节点
```

每个 `call_function` 节点有三个核心字段：算子重载 `node.target`、位置参数 `node.args`、关键字参数 `node.kwargs`。顺着图从 `placeholder` 走到 `output`，只要返回值依然保持 `PartialSum`，就允许并入共享 `All-Reduce`。

照这个思路写出来的第一版最小验证器只有 16 行，再配一个 4 行双分片对账辅助函数（下面整段可直接拷进本地 CPU Python 运行）：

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

基准测试完全符合预期：`scale` 放行且两边都是 `10.0`，`add_bias`（`PartialSum + Replicated` 会把 `+ 1.0` 加两遍）被成功拦下：

```text
scale      | admit=True  | 1-GPU= 10.0 | TP=2 sum= 10.0
add_bias   | admit=False | 1-GPU=  6.0 | TP=2 sum=  7.0
```

一切看起来井井有条，直到我们开始往里喂真正的对抗用例。

---

**第一处误判出在乘法计数上：明明规定“只允许 1 个 `PartialSum` 输入”，为什么二次项 `z * z` 还是过了？**

把 `case_square` 喂给上面的 `check_tp2`：

```python
check_tp2("square", lambda z: z * z, z0, z1)
# square     | admit=True  | 1-GPU= 25.0 | TP=2 sum= 13.0
```

单卡算出 `25.0`，双卡归约算出 `13.0`，`naive_admit` 却放行了。回头看 `naive_admit` 里判定乘法的那两行：

```python
inputs = [n for n in node.all_input_nodes if n in roles]
if op == "mul" and sum(roles[n] == "partial" for n in inputs) == 1:
    roles[node] = "partial"
```

把 `make_fx(lambda z: z * z)(torch.zeros(2, 4))` 里的 `%mul` 节点属性打出来，原因立刻暴露：

```text
mul.args            -> (%z_1, %z_1)   # 实参槽位有 2 个
mul.all_input_nodes -> [%z_1]         # 按节点身份去重，长度变成 1
```

![z * z 在 make_fx 图里有两条实参边，但 node.all_input_nodes 去重后只剩一个节点](../assets/personal-05-fig2-zh.svg)

`node.all_input_nodes` 的本意是图遍历用的去重前驱集合，不是算子的位置参数列表。`%z_1` 同时占了左右两个操作数位置，去重之后只剩一个名字，验证器数出 `1` 个 `PartialSum`，就把二次项认成了线性缩放。

修法直接拆实参树保留重数，同时把乘法条件写成正向约束：

```python
from torch.utils._pytree import tree_leaves

args = [x for x in tree_leaves((node.args, node.kwargs)) if isinstance(x, torch.fx.Node)]
if node.target in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar):
    if sum(roles.get(n) == "partial" for n in args) == 1 and all(
        roles.get(n) in ("partial", "replicated") for n in args
    ):
        roles[node] = "partial"
```

这样不仅拦住 `z * z`（`PartialSum * PartialSum`），也会把 `PartialSum * Sharded` 以及带未知角色的乘法一并挡在门外。

---

**第二处误判出在除法匹配上：同样叫 `div`，为什么 `rounding_mode="floor"` 把双卡和算成了 `0`？**

除以各卡一致的非零常数确实保持加性：$(z_0 + z_1) / c = z_0 / c + z_1 / c$。但拿地板除法试一下 `z0 = 2.0, z1 = 2.0`：

```python
check_tp2("floor_div", lambda z: torch.div(z, 3.0, rounding_mode="floor"), z0, z0)
# floor_div  | admit=True  | 1-GPU=  1.0 | TP=2 sum=  0.0
```

单卡先加再向下取整得 $\lfloor (2+2)/3 \rfloor = 1.0$，双卡各取整再求和得 $\lfloor 2/3 \rfloor + \lfloor 2/3 \rfloor = 0.0$，`naive_admit` 照样放行。

问题就在前面偷懒写的那一行字符串切片 `op = str(node.target).split(".")[1]`。把普通除法与取整除法的 `make_fx` 节点靶标并排打印出来：

```text
z / 3.0                                  -> target=aten.div.Tensor,      kwargs={}
torch.div(z, 3.0, rounding_mode="floor") -> target=aten.div.Tensor_mode, kwargs={'rounding_mode': 'floor'}
```

按 `.` 切完取第 1 段，`aten.div.Tensor` 和 `aten.div.Tensor_mode` 都变成了字符串 `"div"`。只看算子包名、不看具体重载与 `kwargs`，直接把非线性的 `floor` / `trunc` 取整除法和普通浮点除法混成了一类。

修复时放弃字符串匹配，直接绑定精确的 `OpOverload` 白名单：

```python
LINEAR_DIV = (torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
if node.target in LINEAR_DIV and node.kwargs.get("rounding_mode") is None:
    lhs, rhs = node.args[0], node.args[1]
    if roles.get(lhs) == "partial" and _is_nonzero_replicated(rhs, roles):
        roles[node] = "partial"
```

除法左右操作数不对称，放行条件需要分两条写清：

- **分子必须是 `PartialSum`**：拒绝 `3.0 / z` 这类把局部和放在分母里的非线性变换；
- **分母必须各卡一致（`Replicated` 或 Python 标量）且非零**：既拒绝 `z / z` 与分片分母，也规避零分母在 IEEE 754 下的分叉——当 $z_0 = 1.0, z_1 = 0.0, c = 0.0$ 时，单卡算出 $(1 + 0)/0 = +\infty$，双卡算出 $1/0 + 0/0 = +\infty + \text{NaN} = \text{NaN}$。

---

**第三处误判出在全零特例上：为什么 `out.fill_(1.0)` 拦得住，隔一层 `.view(-1).fill_(1.0)` 就漏过去了？**

有时候用户写的旁路分支在未激活时只想返回一个全零增量 `torch.zeros_like(z)`。回到开头的规则：如果每张卡都返回相同的常数 $c$（`Replicated`），经 $P > 1$ 张卡求和后会变成 $P \cdot c$，在实数上要让 $P \cdot c = c$ 成立，唯一解就是 $c = 0$。

顺着这个推论，我们给验证器补了三条零工厂规则——出口允许返回 `"partial"` 或 `"zero"`：

```python
ZERO_OPS = (torch.ops.aten.zeros.default, torch.ops.aten.zeros_like.default, torch.ops.aten.new_zeros.default)
if node.target in ZERO_OPS:
    roles[node] = "zero"
# 出口：return roles.get(node.args[0]) in ("partial", "zero")
```

加完这条特例后，我们立刻拿直接原地写 `case_direct_fill` 测试，验证器返回 `False`，顺利拦住了；可一换成隔一层视图的 `case_view_fill`，验证器竟然放行了：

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

把两个函数的 `make_fx` 图（省略无关关键字参数）并排对比，差异藏在最后两行：

```text
# case_direct_fill：ProxyTensor 把 out 重绑到 %fill_
%zeros_like = aten.zeros_like.default(%z_1)
%fill_      = aten.fill_.Scalar(%zeros_like, 1.0)   # users=1
return fill_                                        # <-- 出口指向 fill_，被拦住

# case_view_fill：修改发生在视图节点上，out 仍绑定 %zeros_like
%zeros_like = aten.zeros_like.default(%z_1)         # users=2
%view       = aten.view.default(%zeros_like, [-1])
%fill_      = aten.fill_.Scalar(%view, 1.0)         # <-- users=0，悬在支路上
return zeros_like                                   # <-- 出口仍指向 zeros_like，被放行
```

![out.fill_(1.0) 会把返回值重绑到 %fill_，而 out.view(-1).fill_(1.0) 经共享存储改写后 output 仍指向 %zeros_like](../assets/personal-05-fig3-zh.svg)

`case_direct_fill` 之所以被拦住，是因为 `out.fill_(1.0)` 直接把 Python 变量 `out` 重绑到了 `%fill_` 上，给人制造了“原地修改都会串进返回值”的错觉。一旦中间多了一层 `out.view(-1)`，`%view` 与 `%zeros_like` 共享同一块底层存储，`.fill_(1.0)` 把底层全零改写成了 `1.0`，出口 `output` 却依然直指 `%zeros_like`。在非函数化的 `make_fx` 图里，节点数据边并不代表完整的值与存储副作用依赖。

顺带提一个手写图切片时常见的坑：上面 `case_view_fill` 里悬空的 `%fill_` 虽然 `num_users = 0`，但它的 `node.is_impure()` 为 `True`，所以 PyTorch 自带的 `eliminate_dead_code()` 会保留它；如果你自己从 `output` 反向遍历剪枝却忘了检查 `is_impure()`，连这个写节点都会一起剪丢。

针对这类视图别名写入，修复边界需要分两档说清：

- **本文的轻量非函数化验证器**：直接删掉零工厂出口特例，不再允许“看创建算子名就推断返回时刻仍为全零”。明确说，这只是撤回一条依赖“后续无别名修改”的不安全捷径，并不等于实现了通用别名分析。同时不要试图用 `0.0 * z` 绕过去构造全零——在 IEEE 754 下 `0.0 * inf` 会算出 `NaN`，照样不安全；
- **需要跨原地写追踪数值属性的通用编译器 Pass**：不要在原始非函数化图上打补丁，应在 `make_fx` 前先套一层 `torch.func.functionalize`。把 `case_view_fill` 交给 `make_fx(functionalize(case_view_fill))` 后，视图原地写会被消解为纯值边 `zeros_like -> view -> fill(1.0) -> view_1 -> return view_1`，副作用重新变成显式数据依赖。

---

《银翼杀手》里耐人寻味的地方，在于测试仪自己也得经得起检验。写静态验证器同样如此：只靠肉眼审查自己写的规则，验证器和作者容易互相放行，直到多卡上线把数算歪。

给这类验证器做自检不需要拉起多机 NCCL 进程组，把加性保持定义直接翻译成 20 行纯 CPU 双分片差分测试即可：

```python
def check_verifier_case(admit, fn, *, should_admit: bool) -> None:
    admitted = admit(fn)
    assert admitted is should_admit, f"expected admit={should_admit}, got {admitted}"
    if not admitted:
        return

    # 凡是验证器放行的算式，在 CPU 上用双分片模拟 All-Reduce(SUM) 做数值对账
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        z0 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        z1 = torch.randn(4, 16, generator=g, dtype=torch.float64)
        expected = fn(z0 + z1)
        actual = fn(z0) + fn(z1)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
```

测试分两层跑：

1. **确定性反例集先上**：把 `z * z`、`torch.div(z, 3.0, rounding_mode="floor")`、`3.0 / z`、`case_view_fill` 这类定向反例全部钉死为 `should_admit=False`，任何规则回退都会立刻报红；
2. **放行集再跑随机双分片对账**：对所有放行算式用多组随机 `(z0, z1)` 对照 `fn(z0 + z1)` 与 `fn(z0) + fn(z1)`。这里用 `assert_close` 而不是逐比特相等——浮点加法本身不满足严格结合律，允许舍入容差，但不会放过 `25` 对 `13` 或 `1.0` 对 `2.0` 的结构性错误。

这套 `torch.fx` 准入检查目前跑在开源项目 `pLLM` 的 `TP > 1` 行并行读出验证里。它的工程边界同样明确：逐节点语义传播只证明充分条件，不是全能符号代数求值器。像 `(z + 1.0) - 1.0` 这样中间节点离开 `PartialSum`、靠后续代数抵消才恢复线性的算式会被保守拒绝。代价只是拒掉少数绕远路的写法，换来的是零分布式初始化、毫秒级静态检查，以及不再把非加性算式放进共享 `All-Reduce`。
