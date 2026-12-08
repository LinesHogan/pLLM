# `h - h.mean(dim=0)` 一行错都不报，却会让多租户推理串味：把 continuous batching 调度变成可测数据

> **TL;DR**：单请求单元测试默认隐藏状态只属于单个序列，查不出 `continuous batching` 拍平张量上的跨请求归约、分块偏移和 KV 抢占污染。像 `h - h.mean(dim=0, keepdim=True)` 这样的代码，能零报错通过类型检查和 `CUDA Graph` 录制。可一旦同 batch 混跑，它就会把甲租户的提示词混进乙租户的生成流。与其上多卡节点靠随机压测碰运气，不如先用零字节 `meta` 符号追踪拦截隐式同步，再把调度本身抽成测试输入（`Schedule-as-Data`）。用预填充分块、同 batch 陪跑诱饵和强制 KV 驱逐驱动确定性蜕变不变量，就能在不依赖人工标准答案的前提下做两秒 CPU 核验。任何自定义有状态算子上线前，都必须在固定形状加盐扰动、任意分块边界与单行 `return None` 抢占重放下保持目标切片不变，以此划清系统安全与模型效果的边界。

假设你让助手或 Coding Agent 写一个最简单的激活探针：在 Transformer 第 8 层对隐藏状态 `h` 做一次中心化处理。它十有八九会随手交出这一行代码：

```python
centered = h - h.mean(dim=0, keepdim=True)
```

拿这行代码去跑严格模式的类型检查，零报错。喂一条提示词跑单请求单测，输出正常。放进 GPU 推理引擎做 `CUDA Graph` 预热录制，同样一路绿灯。

遗憾的是，一旦推上多租户并发环境，泄漏就会在零异常的情况下发生。在 `continuous batching` 引擎里，传进模型层的 `h` 不是单条请求的三维序列。它把当前步所有在场词元首尾相接，拍平成 `[total_tokens, H]` 二维张量。假设第 `0..49` 行是甲公司刚发来的 50 个保密合同提示词，第 `50` 行是乙用户正在逐字解码的第 1 个闲聊词。那句 `h.mean(dim=0)` 本想沿通道做归一化，却误把 `dim=-1` 写成了 `dim=0`。沿着第 0 维一求平均，甲公司的 50 个词就按 `50 / 51` 的权重灌进了乙用户的隐藏状态。全程不抛一行报错，多租户隔离边界却已当场失效。

![拍平的 51xH 张量上 dim=0 跨行归约将甲租户 50 词混入乙租户第 50 行，而 dim=-1 保持单行通道内隔离](../assets/10-schedule-as-data-verification-fig0.svg)

在 Coding Agent 几分钟就能写出一套自定义算子的今天，**写代码的成本降下来了，“敢不敢把它装进多租户生产引擎”的核验成本成了真瓶颈。** 如果每次改两行代码都得申请多卡节点、加载几十 GiB 权重跑并发压测，日常迭代根本转不起来。要把核验门禁压缩到“普通笔记本 CPU 上两秒跑完”，就得按代数与运行时性质分层拦截故障。

---

## 一、上卡前先拦第一道：为什么纯静态 AST 走不通，而零字节 `meta` 追踪能抓出隐式同步？

想在接触 GPU 之前用毫秒级时间筛掉违规算子，最直觉的思路是模仿 Linux 内核的 eBPF 校验器。扫描 Python 抽象语法树（AST），静态禁用一切跨行算子和主机同步调用。但在 PyTorch 上千个动态算子面前，纯静态语法审查走不通。合法的逐行矩阵乘与违例的跨行归约在语法树上结构相同，脱离张量维度与设备元数据做一刀切禁用，只会制造大量误报。

更可靠的静态前置防线，是直接运行 PyTorch 原生的零字节 **`device="meta"` 符号追踪**。它不分配一字节真实显存，只用带形状与类型元数据的符号张量把用户函数完整跑通一遍。除了当场拦截维度错配和 `dtype` 冲突，它还能零误报地抓出破坏 `CUDA Graph` 录制的隐式主从同步（`D2H`）。只要代码里藏着 `if (h > 0).any():`、`x.item()` 或 `assert not torch.isnan(h).any()`，就会在符号节点上求取数据相关的布尔值。PyTorch 随即抛出 `GuardOnDataDependentSymNode` 异常。不必上显卡，阻塞异步流水线的同步点就能悉数拦下。

---

## 二、`meta` 追踪漏掉的形状合法代码怎么测：把执行调度本身变成静态输入数据

零字节 `meta` 追踪能拦住维度错误和隐式 `D2H` 同步，却抓不住开头的 `h - h.mean(dim=0, keepdim=True)`。因为它的输出形状、数据类型与所在设备，都和合法的 `h - h.mean(dim=-1, keepdim=True)` 完全一致，全程也没有触发主机布尔分支。要在不依赖 GPU、不加载权重的前提下测出并发交错漏洞，核心只有一步。**把 `continuous batching` 调度本身剥离成静态测试输入（`Schedule-as-Data`）。**

单测里并不需要再去写一套沉重的“模拟 `vLLM` 调度器”。底层行标注器与有状态执行器每一拍真正消费的调度信息，只是一组 `(req_id, scheduled, computed)` 整数三元组。三个字段分别记录请求 ID、本步计划处理词数和历史已算词数。直接在 Python 里写三行静态列表，就能编出覆盖分块预填充、预填充与解码混跑、以及 KV 驱逐重算的交错剧本，直接喂给微型合成 CPU 模型执行：

```python
schedule = [
    [("req_b", 3, 0), ("req_a", 2, 0)],  # Step 1: 两请求分块预填充拼成 [5, H]
    [("req_b", 1, 3), ("req_a", 3, 2)],  # Step 2: req_b 转解码 (1 行) + req_a 预填充尾块 (3 行)
    [("req_a", 5, 0)],                   # Step 3: 模拟 KV 驱逐后 computed 归零，从头重放 5 词
]
```

看这三步剧本如何驱动执行器：第 1 步把 `req_b` 的前 3 个提示词与 `req_a` 的前 2 个提示词拼成 `[5, H]` 拍平张量。第 2 步让进入解码期的 `req_b`（1 行）与算完剩余提示词的 `req_a`（3 行）挤进同一个 `[4, H]` batch。第 3 步把 `req_a` 的 `computed` 游标重置回 `0`，强制重放全部 5 个历史词元，专用来暴露抢占重算时的状态回滚与幂等缺陷。

![三步静态整数三元组依次驱动分块预填充、解码与尾块同 batch 混跑、以及 KV 驱逐归零重放](../assets/10-schedule-as-data-verification-fig1.svg)

---

## 三、没有人工标准答案怎么判对错：三条蜕变不变量与固定形状加盐探针

有了两秒跑完的合成 CPU 执行器和静态调度剧本，紧接着就会撞上断言难题。面对用户临时编写的任意有状态算子，测试框架手里并没有人工算好的“黄金输出张量”。它怎么自动判定算子算得对不对、有没有串味？

我们可以借用编译器测试与安全验证里的**蜕变测试（Metamorphic Testing）**——检验等价调度变换下的输出不变性。这样就能把正确性收束为三条确定性不变量：

1. **分块不变性（Chunk Invariance）**：同一请求 `req_a` 处理同一串提示词，一步 `[("req_a", 5, 0)]` 整段算完，或拆成 `2 + 3` 分步算完，结果必须等价。两者的输出切片与持久状态均须相等，以此抓出跨分块漏存尾部状态或错算偏移的漏洞。
2. **抢占重放不变性（Preemption Invariance）**：请求中途遭遇模拟 KV 驱逐（`computed` 归零重放历史词元）再继续解码，最终产出须等于无驱逐的基准运行。它专抓保留状态模式下重复更新历史词元，或重置模式下漏回滚中间状态的漏洞。
3. **跨租户无干扰性（Non-Interference）**：只要 `req_a` 自身的输入与历史状态未改动，同 batch 陪跑的 `req_b` 怎么变，`req_a` 在各挂载点的输出切片都须保持不变。

### 3.1 为什么“单跑对比混跑”还不够：固定 `[51, H]` 形状下的百万加盐定位

检验第 3 条无干扰性时，最直觉的写法是拿“`req_a` 单独跑（`[1, H]`）”对比“`req_b` 与 `req_a` 混跑（`[51, H]`）”。但这种变形状对比有两个盲区。第一，如果问题代码包在 `if h.shape[0] > 4:` 这类按总行数分流的分支里，或者矩阵乘在不同 `Batch Size` 下走了不同累加顺序，形状变化本身就会干扰归因。第二，当 12 层模型在末端出现偏差时，首尾对比分不清究竟是哪个用户钩子跨行归约，还是上游框架把行切片路由错了。

要排除形状干扰并定位到具体函数，只需固定两轮运行的形状为 `[51, H]`、保持行序不变。在此基础上，对陪跑请求做一次**百万加盐扰动（Million-Salt Perturbation）**。第 1 轮基准运行中，行 `0..49` 的陪跑诱饵 `req_b` 与第 `50` 行的目标 `req_a` 均取 `salt = 0`。第 2 轮加盐运行中，`req_a` 的输入保持不变，仅给陪跑行 `req_b` 叠加 `+10⁶` 的常数偏移。

两轮运行的张量维度与算子分派路径完全一致，合法的逐行算子在第 `50` 行上的输出差值恰为 `0`。一旦 `req_a` 的输出偏移超过 `1e-6`，就从代数上证实存在跨请求耦合。核验器同时在每个挂载点的**入口处**与**出口处**比对 `req_a` 切片。入口差值为 `0` 而出口漂移，说明跨行泄漏就发生在该用户函数内部；入口处即已漂移，则直接归因于上游行路由异常。

![固定 51xH 张量形状的百万加盐探针通过比对挂载点入口与出口切片锁定算子内部泄漏](../assets/10-schedule-as-data-verification-fig2.svg)

### 3.2 18 行独立复现脚本：在 CPU 上当场抓出跨租户串味

把固定形状 `[51, H]` 与 `+10⁶` 加盐写成下面 18 行独立 PyTorch 脚本，无需 GPU，在终端一眼就能算出泄漏量级。`h - h.mean(dim=0, keepdim=True)` 会把 `50` 行盐值按 `(50 / 51) × 10⁶ ≈ 9.80 × 10⁵` 灌进第 `50` 行。而沿通道维归约的 `dim=-1` 写法，入口与出口的差值均恰为 `0.0`：

```python
import torch

bad_op = lambda h: h - h.mean(dim=0, keepdim=True)
safe_op = lambda h: h - h.mean(dim=-1, keepdim=True)

def probe_salt(op, n_decoy=50, hidden=16, salt=1e6):
    torch.manual_seed(0)
    req_b, req_a = torch.randn(n_decoy, hidden), torch.randn(1, hidden)
    h_run1 = torch.cat([req_b, req_a], dim=0)         # [51, 16], salt = 0
    h_run2 = torch.cat([req_b + salt, req_a], dim=0)  # [51, 16], req_a 未改动
    entry_delta = (h_run1[n_decoy:] - h_run2[n_decoy:]).abs().max().item()
    exit_delta = (op(h_run1)[n_decoy:] - op(h_run2)[n_decoy:]).abs().max().item()
    return entry_delta, exit_delta

print("bad_op  (entry, exit):", probe_salt(bad_op))   # (0.0, 980392.1875)
print("safe_op (entry, exit):", probe_salt(safe_op))  # (0.0, 0.0)
```

---

## 四、上真卡前的两处盲区：为什么同步调试漏抓显式 `synchronize()`，以及怎样用一行 `return None` 测准 KV 抢占？

通过笔记本 CPU 上的两秒蜕变测试后，算子的代数隔离性与调度不变性已经落定。但在最终推上真 GPU 跑端到端烟雾核验（`check_on_gpu`）时，真实的 CUDA 流与物理 KV 块分配器上还有两处容易踩坑的盲区：

1. **官方 `torch.cuda.set_sync_debug_mode("error")` 抓不住显式 `synchronize()` 调用**。开启 PyTorch 同步调试开关后，隐式的 `.item()` 与 `.cpu()` 拷贝确实会立刻抛错。但我们在排查吞吐抖动时发现，它对显式调用的 **`event.synchronize()` 和 `stream.synchronize()` 完全不报警**。哪怕主机线程停在原地阻塞等 GPU，调试模式也保持静默。要守住异步流水线零主机阻塞的底线，核验器除开启调试模式外，还必须对同步原语做显式拦截审计。
2. **测真卡在线 KV 抢占不必靠调小显存赌随机 OOM，向块分配器注入一次 `return None` 即可确定性触发**。过去想在真卡上验证 KV 满载驱逐后的状态回滚，往往要反复微调 `--gpu-memory-utilization` 并发压测撞时机，既耗时又难复现。拆开 `vLLM` 调度器的分配契约就会发现，抢占分支的触发条件仅仅是某一步 `allocate_slots` 返回 `None`：

```python
orig_alloc = kv_cache_manager.allocate_slots
injected = False

def fault_inject_alloc(request, num_new_tokens, *args, **kwargs):
    nonlocal injected
    if not injected and request.request_id == target_id and request.num_output_tokens == 4:
        injected = True
        return None  # 强制触发一次原厂 KV 驱逐、物理块释放与下一拍 computed=0 重放
    return orig_alloc(request, num_new_tokens, *args, **kwargs)
```

只用这几行包装，就能在目标请求刚生成满 4 个解码词那一拍精准注入分配失败。线上原厂调度器随之完整走完驱逐请求、释放物理 KV 块、下一拍从 `computed = 0` 重新预填充的生产路径，每次运行都可确定性复现。

---

把零字节 `meta` 同步拦截、`Schedule-as-Data` 剧本、百万加盐测试和单行 `return None` 抢占注入串在一起，整套门禁就能在两秒内跑完。过去需要多卡集群压测才能碰运气撞出来的并发隐患，如今每次改完代码就能确定性拦截。在我们的日常开发流里，Coding Agent 写出的每一版自定义有状态算子，都必须先在 CPU 上过完这道不变量检查，才有资格碰真 GPU。

最后也坦白这套核验器的边界：它扮演的是车间门口那把**通止规（Go/No-Go Gauge）**。两秒内，它能卡住跨请求串味、KV 抢占算错状态和阻塞 CUDA 流水线这三类系统事故。至于你的新数学究竟是让模型更聪明了，还是在更低延迟地胡说八道，它给不出判断——算法本身的成色，终归还得靠下游评测集说话。

---

### 代码坐标

上述四层核验工具链内置于 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) 的诊断与测试接口中：

- **零字节符号追踪与执行路径静态诊断**：`pllm.explain()`
- **CPU `Schedule-as-Data` 蜕变不变量与百万加盐无干扰核验**：`pllm.testing.check()`
- **真卡异步同步原语审计与单次 `return None` KV 抢占注入核验**：`pllm.testing.check_on_gpu()`
