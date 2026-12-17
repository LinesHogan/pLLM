# 可续接会话与可回滚试算

在交互式代理、工具调用与连续多模态流场景里，外部输入何时到达无法预先确定。`AsyncVllmLlm.sequence()` 允许把一条长会话拆成若干个有界生成**单元（unit）**：每个单元追加新输入、推进有限个 token、读出决策与输出，然后停驻在清晰的边界上等待下一次观测、压紧历史 KV、重建上下文或发起可回滚试算。

文本续写、工具返回与交错音视频输入共用这一套协议；具体多模态包装模型的准入细节见 [在新模型家族上使用](../howto/new-model-families.md)，完整异步服务配方见 [在线服务](../howto/online-serving.md)。

---

## 1. 先分清四种生命周期

| 对象 | 持有什么 | 何时结束 |
| :--- | :--- | :--- |
| `AsyncVllmLlm` | 模型权重、vLLM 引擎与 `InstanceState` | 退出 `async with` 或调用 `close()` |
| `RequestState(key_fields=("route",))` | 绑定同一路由的持久张量状态版本 | 显式调用 `release_route()`、退出带自动释放的序列或关闭引擎 |
| `ResumableSequence` | 单条流的 KV 缓存、上下文代次与待消费尾 token | 退出 `async with llm.sequence(...)` |
| `SpeculativeTrial` | 基于父序列分叉的私有后缀与写时复制状态分支 | `promote()`、`discard()` 或 `cancel()` |

同一 `route` 可以在多条先后打开的序列之间继承 `RequestState`（例如长期滑动均值或在线快权重），但重新打开序列**不会**自动恢复旧序列的物理 KV 缓存。

---

## 2. 追加输入与推进单元（1-token 滞后契约）

在 vLLM `>= 0.32` 上，通过 `async with llm.sequence(route=..., sampling_params=...) as seq` 打开一条可续接序列：

1. `await seq.append_tokens(ids)` 或 `await seq.append_media(prompt)` 暂存本轮新输入；
2. `unit = await seq.advance(max_new_tokens=N)` 消费暂存输入并生成至多 $N$ 个 token；
3. 从 `unit` 读取 `token_ids`、`text`、`finish_reason`、`decisions`、`committed_prefix` 与 `stats`；
4. 停驻等待新输入，或在不追加新输入的情况下继续推进下一个生成量子。

序列要求单样本生成（`n=1`、不设置字符串 `stop`、`min_tokens <= max_new_tokens`），同一条序列的修改操作必须由单一执行者串行调用。

### 理解 1-token 滞后

设上一边界的逻辑已提交长度为 $C$，待消费尾 token 数为 $T \in \{0, 1\}$，本轮新追加 $A$ 个输入位置，实际生成 $G$ 个 token，则：

$$\text{prompt\_tokens} = T + A, \qquad C' = C + T + A + G - 1.$$

本轮最后采样的第 $G$ 个 token 记录在 `unit.pending_tail_token`，它尚未进入模型前向；下一次 `advance()` 会自动把它排在新追加输入之前并恰好消费一次。例如首轮输入 10 个 token、生成 3 个 token 后，`committed_prefix = 12`；下轮追加 4 个 token 时，引擎实际消费 $1 + 4 = 5$ 个输入位置。

**不要手工把 `pending_tail_token` 重新追加进输入。** 只要 `pending_tail_token` 存在，即使没有新输入，也可以直接继续 `advance()`（例如将长推理切成固定 token 量子与其他会话协作调度）。

---

## 3. 将媒体准备与 GPU 推进解耦：`prepare_media`

多模态提示词渲染、图像缩放与音频分帧发生在宿主机 CPU 上。若在持有序列锁时同步准备输入，CPU 预处理会直接串行阻塞下一轮 GPU 推进。

`prepared = await llm.prepare_media(prompt)` 在序列锁外把文本、token 序列或多模态提示词渲染为不可变的 `PreparedMedia` 对象，再通过 `await seq.append_prepared(prepared)` 交付给序列所有者：

- **可与 `advance()` 并行**：上游采集协程可以在当前单元运行 `seq.advance()` 的同时提前调用 `llm.prepare_media()`；
- **前置容量检查**：通过 `prepared.token_count`、`prepared.media_positions`、`prepared.media_items` 与 `prepared.prepare_ms` 在提交前核对 `seq.capacity.remaining_tokens`；
- **所有权与只读约定**：`PreparedMedia` 绑定到创建它的引擎实例，且必须与目标序列保持相同的 `cache_salt`；共享媒体张量视为只读，勿原地修改。

需要注意，`prepare_media()` 覆盖的是宿主机渲染与特征预处理；视觉/音频编码器前向与解码器 prefill 仍在 `advance()` 期间由引擎执行。

---

## 4. 长流上下文维护：`rebase()` 与无空洞 `compact()`

持续运行的会话总会逼近 `max_model_len`。pLLM 提供两种互补的原语，均在**无待推进输入、无活动试算**的停驻边界执行：

### 4.1 重建上下文并保留路由记忆：`seq.rebase()`

```python
# check-docs: skip: requires a running async vLLM 0.32+ engine
receipt = await seq.rebase(anchor=anchor_media, preserve_route_state=True, tail="drop")
```

`rebase()` 关闭旧流、丢弃旧 KV 与未消费尾 token、将 `context_generation` 加一，并把已校验的 `anchor`（token ID 序列、提示词或 `PreparedMedia`）暂存为新一代上下文的首段输入；调用后直接 `advance()` 即可，无需再次追加锚点：

- `preserve_route_state=True`（默认）：保留绑定到 `route` 的 `RequestState` 版本，并将重放边界重置为 0，适合长期跨上下文保存均值、摘要或快权重；
- `preserve_route_state=False`：同步释放原路由状态，等价于全新开始；
- 返回 `RebaseReceipt`，记录 `previous_generation`、`context_generation`、`dropped_prefix_tokens`、`anchor_tokens`、`preserved_route_state` 与 `rebase_ms`。当前仅支持 `tail="drop"`。

### 4.2 停驻边界物理无空洞 KV 压紧：`seq.compact()`（vLLM 0.35）

在 vLLM `0.35` 上，若需要**精确保留**部分历史 KV（例如系统提示词 + 最近帧），同时真正归还已淘汰历史占用的物理 KV 块，可调用 `seq.compact(keep_spans=...)`：

```python
# check-docs: skip: requires a parked vLLM 0.35 GPU sequence
n = seq.capacity.committed_tokens
if n > 96:
    before = await llm.free_kv_blocks()
    receipt = await seq.compact(keep_spans=[(0, 32), (n - 64, n)])
    after = await llm.free_kv_blocks()
    print(receipt.kept_tokens, receipt.copied_tokens, receipt.freed_blocks, after - before)
```

- **选区规则**：`keep_spans` 是当前已提交物理 KV `[0, seq.capacity.committed_tokens)` 上严格有序、互不重叠的整数半开区间（相邻区间自动合并），必须至少保留 1 个位置且至少删除 1 个位置。
- **两种零洞实现路径**：当保留区间全部对齐块边界（仅最后一段允许部分填充）时，直接零拷贝重映射块表（`copied_tokens == 0`）；否则跳过开头的连续保留前缀，逐层无竞态打包其余已旋转 Post-RoPE K/V 至前缀连续块，并在全部 rank 同步完成后将尾部闲置块归还调度器空闲池。
- **三套独立坐标**：压紧不重算历史 RoPE，而是将三套坐标严格解耦：

| 坐标 | 含义 | 压紧后的行为 |
| :--- | :--- | :--- |
| `stream_pos` | 当前上下文代次内的逻辑消费位置 | 保持严格单调递增（`unit.committed_prefix` 与决策 `positions` 均沿用此坐标） |
| `kv_pos` | 连续物理 KV 中的下标 | 压缩为保留后的新长度 `seq.capacity.committed_tokens` |
| `rope_pos` | 1D RoPE 或 3D M-RoPE 旋转游标 | 延续压紧前的真实旋转游标，使后续文本与多模态续写与逻辑掩码注意力数学等价 |

- **空闲块观测**：`await llm.free_kv_blocks()` 查询调度器当前空闲块总量；并发场景下以 `CompactReceipt.freed_blocks` 核对本次操作释放的块数。
- **准入边界**：要求 `enable_prefix_caching=False`、`kv_offload=None`、未量化单一全注意力组且全部物理块独占可写；压紧后的序列不能直接开启 `begin_trial()`，需先 `rebase()` 并消费新锚点。完整数学原理见 [设计取舍：无空洞 KV 压紧](../explain/design-tradeoffs.md#1-按分数驱逐-kv-显存与无空洞-kv-压紧)。

---

## 5. 单元边界试算与在途取消：`begin_trial()`

当外部事件尚未尘埃落定（例如语音端点尚未确认或环境反馈仍在路上），可以在停驻父序列上开启私有试算分支，提前生成候选后缀并在确认后晋升，或在被打断时无损撤销：

```python
# check-docs: skip: requires a parked async vLLM 0.32+ sequence
async with seq.begin_trial(max_tokens=8) as trial:
    await trial.append_tokens(candidate_ids)
    draft = await trial.advance(max_new_tokens=8)
    if confirm(draft):
        accepted = await trial.promote()
    else:
        await trial.discard()
```

- **单一终态状态机**：每个试算分支只能走向唯一终态：
  - `await trial.promote()`：要求分支已停驻且至少推进过一个单元、无待提交输入；父序列原子接纳其历史、尾 token 与写时复制的路由状态版本，返回绑定到父序列的 `UnitBoundary`；
  - `await trial.discard()`：在分支停驻时立即丢弃私有后缀与私有状态页，父序列保持原状；
  - `await trial.cancel()`：支持在 `trial.advance()` **仍在途执行时**取消生成并等待 worker 完整回收分支状态，不污染父序列；退出 `async with` 时若分支仍存活会自动触发 `cancel()`。已晋升的分支不可撤销。
- **状态隔离前提**：带可变 `RequestState` 的试算要求该状态按 `route` 隔离、字段为非破坏性稠密写时复制、`ExecutionOptions(publish_lag=0)`、且 `pllm.explain(...).preemption == "keep"`；父序列已有已提交前缀时要求 `max_num_seqs >= 2`。
- **外部副作用不由框架回滚**：`cancel()` / `discard()` 只撤销模型后缀与路由状态；已发出的动作、播放的音频或写入的外部系统必须由应用层通过代次闸门与幂等账本保护（参见 [Open-Skydive 架构说明](../../examples/open_skydive/architecture.md)）。

---

## 6. 容量观测、耗时统计与路由释放

- **容量账本 `seq.capacity`（`SequenceCapacity`）**：实时给出 `committed_tokens`、`pending_tail`、`pending_tokens`、`remaining_tokens`、`max_model_len` 与 `context_generation`，满足：

  $$\text{remaining\_tokens} = \text{max\_model\_len} - \text{committed\_tokens} - \text{pending\_tail} - \text{pending\_tokens}.$$

- **单元统计 `unit.stats`（`UnitStats`）**：记录本轮实际新增的 `input_positions`（含上轮尾 token，不含重放历史）、`media_positions`、`generated_tokens`、`first_token_ms`、`advance_ms` 与 `context_generation`。
- **显式释放路由 `release_route()`**：`llm.sequence()` 默认 `release_route_on_exit=False`，允许业务会话跨越多次重连或序列重建继续持有 `RequestState`。当会话彻底结束且所有请求与试算均已退出后，调用 `await llm.release_route(route)` 回收该路由在各 rank 上的状态页（返回释放的状态根数量）；若路由与单条序列生命周期完全一致，可直接传入 `release_route_on_exit=True`。

---

## 7. 自测小问题

<details>
<summary>1. 退出 <code>async with llm.sequence(route="u1")</code> 后再次用 <code>route="u1"</code> 打开新序列，哪些状态还在？</summary>

若未开启 <code>release_route_on_exit=True</code> 且未调用 <code>llm.release_route("u1")</code>，按 <code>route</code> 隔离的 <code>RequestState</code> 版本依然保留；但旧序列的物理 KV 缓存、对话前缀和 <code>pending_tail_token</code> 已经随旧序列退出而销毁，不会自动带入新序列。
</details>

<details>
<summary>2. 执行一次 <code>seq.compact()</code> 后，再次计算下一次 <code>keep_spans</code> 应当用 <code>unit.committed_prefix</code> 还是 <code>seq.capacity.committed_tokens</code>？</summary>

必须使用 <code>seq.capacity.committed_tokens</code>。压紧之后，<code>unit.committed_prefix</code> 延续单调递增的逻辑流坐标 <code>stream_pos</code>（可以超过物理上下文长度甚至超过 <code>max_model_len</code>），而 <code>keep_spans</code> 索引的是当前连续物理 KV 的坐标 <code>kv_pos</code>。
</details>

<details>
<summary>3. 为什么 <code>seq.compact()</code> 之后不能直接调用 <code>seq.begin_trial()</code>，必须先 <code>rebase()</code>？</summary>

试算分支的启动与晋升恢复依赖可重放的原始 token/媒体历史；而在 <code>compact()</code> 之后，被保留下来的历史 KV 曾经在最初的 prefill 中关注过后来被删除的 token，单靠重放剩余 token 无法重构出相同的数值状态。调用 <code>rebase()</code> 并推进新锚点会建立一段全新的可重放上下文，之后即可恢复试算。
</details>
