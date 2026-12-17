# 可续接会话与可回滚试算

> **先看心智模型**：如果你还不清楚为什么会有 1-token 滞后、无空洞 KV 压紧怎么保持三套坐标一致，或者 CoW 试算分支在引擎内部怎么运转，建议先花五分钟读完姊妹篇 [跨轮会话、KV 生命周期与试算隔离](../explain/sessions-and-kv.md)。
>
> **本页解决**：用一个贯穿全页的交互会话场景，带你一步步把 `llm.sequence()`、`llm.prepare_media()`、`seq.compact()`、`seq.rebase()`、`seq.begin_trial()` 和 `llm.release_route()` 拼成可落地的异步代码，并说明每个分叉点怎么选型。

---

## 先看一张选型地图：什么时候用哪一个原语

```text
你的请求模式是什么？
  │
  ├─ 一次喂完 prompt，只需边生成边流式吐字 ──► 用 llm.stream()（见 在线服务）
  │
  └─ 生成中途还要不断追加新输入（工具返回 / 新画面 / 语音段）──► 用 llm.sequence()（vLLM >= 0.32）
        │
        ├─ CPU 图像/音频预处理拖慢了 GPU ──► 上游并发调 llm.prepare_media()，序列所有者调 append_prepared()
        │
        ├─ 历史越积越长，快撞上 max_model_len：
        │    ├─ 要精确保留系统提示词 + 关键历史 KV、真正退还物理块 ──► seq.compact(keep_spans=...)（vLLM 0.35）
        │    └─ 可用新锚点重开上下文，长期记忆留在 RequestState     ──► seq.rebase(anchor=...)
        │
        ├─ 外部输入还没尘埃落定，想抢跑生成但随时可能被打断 ──► seq.begin_trial() + promote() / cancel()
        │
        └─ 整个业务会话彻底结束，不再复用该 route ──► llm.release_route(route)
```

下面我们用一条贯穿全页的**持续多轮交互助手**主线，把这五个环节依次组装起来：用户通过同一个 `route="session-42"` 持续发来新画面与指令，负载用按 `route` 隔离的 `RequestState` 维护跨轮状态，并用 `@pllm.decision` 在每轮输入后给出控制信号。

---

## 第 1 步：打开可续接序列，按“单元”推进

与 `llm.generate()` 一次跑到 `EOS` 不同，`llm.sequence()` 允许你把一条长会话拆成若干个**单元（unit）**：追加新输入 → 推进有限个 token → 停下来观察输出和 `@pllm.decision` 决策 → 决定下一轮做什么。停驻期间，物理 KV 原封不动留在显存里，下一轮无需重算前面的历史。

```python
# check-docs: skip: requires a running async vLLM 0.32+ engine
from vllm import SamplingParams

params = SamplingParams(n=1, temperature=0.0)

async with llm.sequence(route="session-42", sampling_params=params) as seq:
    # 单元 1：喂入首轮输入并生成 3 个 token
    await seq.append_tokens([101, 202, 303, 404])
    u1 = await seq.advance(max_new_tokens=3)
    print(u1.text, u1.decisions)

    # 单元 2：不需要重发前面历史，直接追加新输入继续推进
    await seq.append_tokens([505, 606])
    u2 = await seq.advance(max_new_tokens=4)

    # 单元 3：甚至可以不追加任何新输入，把长回复切成小量子接着往后推
    u3 = await seq.advance(max_new_tokens=4)
```

使用这条主线时，牢记三条实践约定：
1. **单写者串行推进**：同一条 `seq` 上的追加、推进、压紧、重建必须由同一个协程串行调用（多路输入可先经队列汇总给这一个 Sequence Actor）。
2. **绝不手工补发 `pending_tail_token`**：上一轮最后采样出的那 1 个 token 尚未进入模型前向，引擎会在下一次 `advance()` 自动把它排在新输入最前面消费一次（这也是 `u2.prompt_tokens == 1 + 2 == 3` 的原因；物理成因见 [1-token 滞后](../explain/sessions-and-kv.md#2-停驻单元与-1-token-滞后它不是奇怪的规则而是自回归的物理事实)）。
3. **单样本生成参数**：序列要求 `n=1`、不设置字符串 `stop` 且 `min_tokens <= max_new_tokens`。

---

## 第 2 步：把 CPU 媒体准备从 GPU 推进里拆出来

如果只是偶尔发一段文本或图片，直接调用 `await seq.append_media(prompt)` 即可。但在持续多模态流里，图像裁剪、音频分帧和提示词渲染都在 CPU 上执行；如果等 `seq.advance()` 返回后才开始准备下一帧，GPU 就会被迫空等 CPU。

做法是把**只读的媒体准备**（`llm.prepare_media()`）移出序列锁，与当前单元的 `seq.advance()` 并行：

```python
# check-docs: skip: requires a running async vLLM 0.32+ engine
import asyncio

# 在 GPU 推进当前单元的同时，并发渲染下一帧多模态输入
current_unit, next_media = await asyncio.gather(
    seq.advance(max_new_tokens=8),
    llm.prepare_media(next_frame_prompt),
)

# 真正写入序列前，先用 prepared.token_count 检查上下文还够不够装
if next_media.token_count + 8 <= seq.capacity.remaining_tokens:
    await seq.append_prepared(next_media)
```

几个容易忽略的关系：
- **引擎归属与只读约定**：`PreparedMedia` 绑定到创建它的 `AsyncVllmLlm` 实例，同一序列内必须保持相同的 `cache_salt`；其中的共享张量请视为只读。
- **它重叠的是 CPU 准备，不是 GPU 编码**：`prepare_media()` 负责宿主机渲染和预处理，统计记在 `prepared.prepare_ms`、`prepared.token_count` 和 `prepared.media_positions`；真正的视觉/音频编码器前向仍在 `advance()` 里执行。

---

## 第 3 步：上下文逼近上限时怎么选——`compact()` 还是 `rebase()`？

只要流持续不断，KV 早晚会逼近 `max_model_len`。pLLM 给出两种在停驻边界执行的解法，它们解决的是**不同的业务诉求**：

| 维度 | `seq.compact(keep_spans=...)`（vLLM 0.35） | `seq.rebase(anchor=...)`（vLLM >= 0.32） |
| :--- | :--- | :--- |
| **核心目的** | **留住**部分旧 KV（如系统提示词 + 最近两帧），精准删掉中间过期片段并回收物理块 | **换掉**整段旧 KV，以新锚点重开一代上下文，靠 `RequestState` 延续长期记忆 |
| **对模型注意力的影响** | 与“不删内存、只屏蔽被删区间”**数学等价**（保留 Post-RoPE 数值与旋转游标） | 主动放弃旧 KV，模型只看新锚点与持久状态 |
| **保留未消费尾 token？** | **保留**（无缝续写） | 丢弃（当前仅支持 `tail="drop"`） |
| **缓存与试算限制** | 必须关闭前缀缓存与 KV offload；压紧后需先 `rebase()` 才能再开启 `begin_trial()` | 无前缀缓存限制；重建后可立即开启 `begin_trial()` |

> [!TIP]
> 如果你的算法是规则固定的滑动窗口或跨层共享（例如“永远只留最近 256 token”），不必在停驻边界手动压紧，直接在负载上声明静态 `@pllm.custom_attention(keep="window", ...)` 让引擎在每步解码里自动按块回收即可（见 [改 forward 结构](forward-structure.md)）。

### 做法 A：无空洞物理压紧 `seq.compact()`（vLLM 0.35）

假设你的会话包含开头的 32 个系统提示词 token、中间一堆过期旧画面，以及末尾 64 个最新画面 token。在停驻边界（无待推进输入、无活动试算）上，你可以把中间旧画面精准剔除，并立刻把省出来的物理块还给调度器空闲池：

```python
# check-docs: skip: requires a parked vLLM 0.35 GPU sequence
kv_len = seq.capacity.committed_tokens
if kv_len > 128:
    before_free = await llm.free_kv_blocks()
    receipt = await seq.compact(keep_spans=[(0, 32), (kv_len - 64, kv_len)])
    after_free = await llm.free_kv_blocks()
    print(
        f"保留 {receipt.kept_tokens} 位置，搬运 {receipt.copied_tokens} 位置，"
        f"释放 {receipt.freed_blocks} 块（空闲块变化 {after_free - before_free}）"
    )
```

使用 `compact()` 时，把握两个最核心的心智锚点：
1. **选区永远用物理长度 `seq.capacity.committed_tokens`，不要用 `unit.committed_prefix`**：压紧之后物理槽位缩短了，但逻辑流位置 `unit.committed_prefix` 与 `@pllm.decision` 的 `positions` 会继续单调向前走（详见 [三套坐标分离](../explain/sessions-and-kv.md#由此自然长出的三套坐标分离)）。
2. **块对齐时自动零拷贝**：如果保留区间的边界刚好对齐物理块大小（仅最后一段可不满块），`receipt.copied_tokens == 0`，引擎直接重映射块表；任意非对齐区间则自动走无竞态连续打包。

### 做法 B：重建上下文并保留长期路由记忆 `seq.rebase()`

当你希望周期性用一张完整锚点画面（或一段浓缩摘要）彻底刷新 KV、同时把跨轮学到的 `RequestState` 留下来继续演化时，用 `rebase()`：

```python
# check-docs: skip: requires a running async vLLM 0.32+ engine
anchor = await llm.prepare_media(full_anchor_frame_prompt)
receipt = await seq.rebase(anchor=anchor, preserve_route_state=True, tail="drop")
# anchor 已经作为新上下文的首段待推进输入挂在 seq 上，直接 advance() 即可，不要重复 append
first_in_new_gen = await seq.advance(max_new_tokens=4)
```

- `preserve_route_state=True`（默认）：旧 KV 与旧尾 token 清空、`context_generation` 加一、重放边界归零，但绑定到 `"session-42"` 的 `RequestState` 原样存活。
- `preserve_route_state=False`：连同原路由状态一起释放，等价于彻底重开一个干净会话。

---

## 第 4 步：在不确定边界上抢跑与即时打断（`begin_trial`）

现在加入实时交互中最棘手的场景：用户说话停顿了半秒，你不确定他是说完了还是在换气。为了抢时间，你可以在停驻的父序列上开启一条**私有试算分支**提前生成草稿：

- 如果用户确实说完了，调用 `await trial.promote()`——父序列原子接纳草稿后缀和写时复制过来的路由状态；
- 如果用户在草稿还没算完时突然开口插话，**立刻在应用层停播、关闸门**，同时调用 `await trial.cancel()` 在后台干净排空并撤销试算分支，父序列毫发无伤。

```python
# check-docs: skip: requires a parked async vLLM 0.32+ engine
async with seq.begin_trial(max_tokens=16) as trial:
    await trial.append_prepared(candidate_media)
    draft_task = asyncio.create_task(trial.advance(max_new_tokens=16))

    # 等待“草稿完成”或“用户突然插话”先到哪一个
    done, _ = await asyncio.wait(
        {draft_task, barge_in_event.wait()},
        return_when=asyncio.FIRST_COMPLETED,
    )
    if barge_in_event.is_set():
        # 1. 先立刻在本地停止播音/关闭外部动作闸门（不阻塞等 GPU）
        stop_local_output_immediately()
        # 2. 再取消在途试算，等待 worker 回收私有后缀与 CoW 状态页
        await trial.cancel()
    else:
        draft = draft_task.result()
        if user_confirmed(draft):
            committed = await trial.promote()
        else:
            await trial.discard()
```

写这段逻辑时，分清四个极容易混淆的边界：
1. **`discard()` vs `cancel()`**：`discard()` 要求分支已经停驻（没有在跑 `advance()`）；`cancel()` 在分支**仍在途生成**或已停驻时都能安全调用，且退出 `async with` 时若分支仍存活会自动触发 `cancel()`。已经 `promote()` 成功的分支无法撤销。
2. **试算期间父序列冻结**：在 `trial` 走到唯一终态（晋升 / 丢弃 / 取消）之前，不能修改父序列；父序列已有已提交前缀时要求 `ModelConfig(max_num_seqs >= 2)`。
3. **带路由写入时的前置条件**：需要在 `ExecutionOptions(publish_lag=0)`、按 `route` 隔离的非破坏性稠密 `RequestState`、且 `pllm.explain(...).preemption == "keep"` 下使用（原因见 [CoW 与重放边界](../explain/sessions-and-kv.md#5-试算分支speculativetrial如何在抢跑与打断之间做到零污染)）。如果序列刚做过 `seq.compact()`，需先 `rebase()` 并推进新锚点，才能再次开启试算。
4. **外部副作用不由 `cancel()` 撤回**：框架只回滚 GPU 里的后缀与张量状态；发出去的点击、工具调用或语音流必须由应用层通过代次闸门延后提交（完整工程范例见 [Open-Skydive 运行时架构](../../examples/open_skydive/architecture.md)）。

---

## 第 5 步：看清容量账本与干净释放路由

长会话上线前，最容易踩的两个运营坑是“不知不觉撞上 `max_model_len`”和“客户端断开后路由状态泄漏占满 `max_num_seqs`”。用好下面三个接口即可闭环：

- **事前看容量（`seq.capacity`）**：每次准备追加输入前，读取 `seq.capacity.remaining_tokens`（等于 `max_model_len - committed_tokens - pending_tail - pending_tokens`），快触及安全水位时主动触发 `compact()` 或 `rebase()`，而不是等引擎报错。
- **事后看成本（`unit.stats`）**：每次 `advance()` 返回的 `unit.stats` 把本轮**真正新增的** `input_positions`、`media_positions`、`generated_tokens` 以及 `first_token_ms` / `advance_ms` 与历史重放严格拆开，方便把耗时归因到 CPU 准备、GPU 首字还是续写。
- **会话彻底结束时释放路由（`llm.release_route`）**：`llm.sequence()` 默认 `release_route_on_exit=False`，这样同一用户的多次重连可以继续沿用它的 `RequestState`。当整个业务会话真正结束（且该路由下所有序列与试算均已退出）时，调用 `await llm.release_route("session-42")` 回收各 rank 上的状态页；如果一条路由只对应这一条序列，直接在打开时传 `release_route_on_exit=True` 即可。

所有回执与诊断对象的逐字段说明、完整组合限制与报错原文见 [诊断与回执](../reference/diagnostics.md)、[组合规则](../reference/composition-rules.md) 与 [报错目录](../reference/errors.md#决策可续接会话与-kv-压紧)。

---

## 自测小问题

<details>
<summary>1. 退出 <code>async with llm.sequence(route="u1")</code> 后，用同一个 <code>route="u1"</code> 再次打开序列，哪些东西还在，哪些已经没了？</summary>

外层的业务路由状态（<code>RequestState(key_fields=("route",))</code>）只要没有开启 <code>release_route_on_exit=True</code> 或显式调用 <code>release_route("u1")</code> 就依然保留；但内层的物理 KV 缓存、对话前缀和 <code>pending_tail_token</code> 会随旧序列退出一起释放，不会自动带入新序列。
</details>

<details>
<summary>2. 执行一次 <code>seq.compact()</code> 后，下一次计算 <code>keep_spans</code> 时为什么必须用 <code>seq.capacity.committed_tokens</code>，而不是 <code>unit.committed_prefix</code>？</summary>

因为压紧把物理坐标和逻辑坐标拆开了：<code>unit.committed_prefix</code> 记录的是单调递增的逻辑消费位置 <code>stream_pos</code>（可以大于物理长度甚至超过 <code>max_model_len</code>），用来保证决策与状态不撞号；而 <code>keep_spans</code> 索引的是当前连续物理 KV 数组里的 <code>kv_pos</code>，其真实长度是 <code>seq.capacity.committed_tokens</code>。
</details>

<details>
<summary>3. 为什么用户突然插话时，不应该先 <code>await trial.cancel()</code> 等它返回再去停播语音？</summary>

<code>trial.cancel()</code> 需要等待 GPU 上正在执行的解码步安全退出并回收 worker 分支（通常几十毫秒），而宿主机本地切 epoch、关动作闸门和清空音频队列只需亚毫秒。把二者解耦，用户立刻感到“一开口对方就闭嘴”，同时 GPU 侧在后台无损完成分支清理。
</details>
