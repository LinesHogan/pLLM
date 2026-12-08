# Continuous Batching 下的行坐标还原：实测 vLLM `attn_metadata` 与图内零同步反解

> **TL;DR**：在 `continuous batching` 下，引擎把所有活跃请求压成一维张量 `[N_pad, H]`。进入模型层后，每一行都丢失了请求 ID 与序列位置。若在层内调 `.item()` 或 `.tolist()` 找坐标，D2H 同步会直接打断 CUDA Graph 捕获。把 `query_start_loc` 当作 CSR 偏移数组，`searchsorted` 加右边界夹紧即可在 GPU 内零同步反解 `(req_idx, token_pos)`。尾部空行由 `slot_mapping = -1` 统一屏蔽。至于提示词完结与抢占重算，GPU 元数据本就不存这些信息，应留在降级前的 CPU 侧用三个整数解决。

在静态填充脚本里，激活张量是规整的三维数组 `[Batch Size, seq_len, hidden_size]`。第 0 维是请求，第 1 维是序列位置，坐标一目了然。

进入生产级 vLLM 引擎后，这种规整结构不复存在。在 `continuous batching` 与 `chunked prefill` 下，按最长提示词做矩形填充会浪费大量带宽。引擎改在每步为各请求切出变长片段，首尾拼成一维张量 `[N_pad, hidden_size]`。开启 `FULL` CUDA Graph 后，张量末尾还会补入空行，以对齐预捕获的图档位。

![变长请求切片首尾拼接为一维紧凑 token 张量并在尾部附加 CUDA Graph 补齐行](../assets/09-attn-meta-fig1.svg)

线性投影与 RMSNorm 按行独立计算，丢掉二维坐标并不影响它们。但稀疏 KV 选择、自适应跳层、按请求更新状态等算子都依赖上下文。进入模型层后，每一行 token 都处于“坐标失忆”状态。它不知道自己属于哪条请求，不知道处在序列第几位，也不知道自己是不是补齐空行。

层内唯一携带切分信息的结构体是 `attn_metadata`。你不能调 `.item()` 或 `.tolist()` 去问 CPU。D2H（Device-to-Host）同步会直接打断 CUDA Graph 捕获，并迫使 `torch.compile` 断图。你也不能靠读注释去猜字段含义，因为不同后端的补齐规则各不相同。

整个工程问题由此收束为一个核心命题：**如何仅凭静态偏移数组，在 GPU 内零同步地把一维行号反解为 `(req_idx, token_pos, is_valid)`？**

下面分三步展开。先用五步最小探针看清运行时到底给了什么；再在 GPU 上完成零同步反解与缓存控制；最后划清 GPU 元数据与 CPU 调度的边界。

---

## 一、运行时到底给了什么：五步最小探针实测

`attn_metadata` 横跨 FlashAttention、FlashInfer 与 MLA 多个后端，且缺乏公开契约文档。通读数万行后端源码既低效，又容易漏掉运行期补齐逻辑。更直接的做法是在 `prepare_attn` 入口挂一个十余行的探针，用最短步数跑完所有状态转移。

我们将单步预算压到 `max_num_batched_tokens = 64`，强制触发 `chunked prefill`。同时开启 `FULL` CUDA Graph，并发提交三条互补的请求：

- **`Req 0`**：5 个提示词 token，并行采样 `n = 2`（拆为子序列 `0_0` 与 `1_0`）。
- **`Req 1`**：2 个提示词 token 的短请求。
- **`Req 2`**：150 个提示词 token 的长请求（64 词预算下分三步预填充：`52 + 61 + 37`）。

仅用 5 步，探针就覆盖了 prefill、多样本拆分、chunked prefill、decode 与尾部补齐：

| Step | Graph Mode | Batch 内请求顺序 | `scheduled` | `computed` | `query_start_loc` | `seq_lens` | `logits_indices` | `is_prefilling` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | `NONE` | `[1, 0_0, 1_0, 2]` | `[2, 5, 5, 52]` | `[0, 0, 0, 0]` | `[0, 2, 7, 12, 64]` | `[2, 5, 5, 52]` | `[1, 6, 11, 63]` | `[T, T, T, T]` |
| `2` | `NONE` | `[0_0, 1_0, 1, 2]` | `[1, 1, 1, 61]` | `[5, 5, 2, 52]` | `[0, 1, 2, 3, 64]` | `[6, 6, 3, 113]` | `[0, 1, 2, 63]` | `[F, F, F, T]` |
| `3` | `NONE` | `[0_0, 1_0, 1, 2]` | `[1, 1, 1, 37]` | `[6, 6, 3, 113]` | `[0, 1, 2, 3, 40]` | `[7, 7, 4, 150]` | `[0, 1, 2, 39]` | `[F, F, F, T]` |
| `4` | `FULL` | `[0_0, 1_0, 1, 2]` | `[1, 1, 1, 1]` | `[7, 7, 4, 150]` | `[0, 1, 2, 3, 4]` | `[8, 8, 5, 151]` | `[0, 1, 2, 3]` | `[F, F, F, F]` |
| `5` | `FULL` | `[0_0, 1_0, 1, pad]` | `[1, 1, 1]` | `[8, 8, 5]` | `[0, 1, 2, 3, 3]` | `[9, 9, 6, 0]` | `[0, 1, 2]` | `[F, F, F]` |

看懂这张表的关键在于定位：**`attn_metadata` 不是请求生命周期表，而是底层 CUDA 注意力内核的启动参数包**。它的每个字段都只服务于内核网格切分与静态图分桶。由此可以提炼出三条跨阶段不变量：

- **`seq_lens` 恒等于 `computed + scheduled`**。第 1 步到第 2 步之间，`sort_batch_req_ids` 按当步长度升序重排请求。步长为 `1` 的 decode 排在前面，多 token 的 prefill 排在末尾。各后端的阶段计数器都服务于自身内核分发，不可通用。例如 `FlashInferMetadata` 把长度为 `1` 的末块 prefill 也计入 `num_decodes`。`FlashAttentionMetadata` 的 `num_decode_reqs` 与 `num_prefill_tokens` 则长期为 `0`。唯独 `seq_lens` 跨阶段、跨后端一致，始终等于当步结束后的有效 KV 长度。
- **`FULL` CUDA Graph 用零长度区间和 `-1` 占位**。第 5 步中 `Req 2` 退出，只剩 3 条真实 decode 请求。为对齐容量为 4 的图档位，张量末尾补入 1 个空行。`query_start_loc` 在末尾重复写 `3`（`[0, 1, 2, 3, 3]`），用空区间 `[3, 3)` 表示虚拟槽。同时 `seq_lens` 补 `0`，`slot_mapping` 填 `-1`。注意 `num_actual_tokens` 此时记录的是补齐后的档位高度 `4`，而非真实 token 数 `3`。
- **`logits_indices` 只标投影行，不代表提示词结束**。第 1、2 步中 `Req 2` 尚未算完 150 个提示词。但分块末行 `Row 63` 仍会进入 `logits_indices` 做 `lm_head` 投影，采样后再丢弃。直到第 3 步 `seq_lens` 达到 `150`，末行 `Row 39` 才产出首个生成 token。在 `TP = 2` 下复测可见，各张量并行 rank 收到的 `InputBatch` 与 `attn_metadata` 逐字节相同，仅本地 KV 头数减半。

![第 2 步混合分块预填充与第 5 步 FULL CUDA Graph 补齐档位下的行区间与 query_start_loc 边界](../assets/09-attn-meta-fig2.svg)

写完任何行提取逻辑后，都可以用单请求 MSE 对账验收。先以 `Batch Size = 1` 贪心模式逐条单跑，记录第 0 层 decode 隐藏状态作为真值。再把多条请求混跑，逐拍比对提取行与单流真值的 MSE。只要分块或补齐边界错位 1 行，MSE 就会立刻暴露。

---

## 二、零同步反解：如何仅靠静态数组在 GPU 内还原二维坐标

摸清布局后，层内实现必须满足两条硬约束。第一，全程禁止 `.cpu()`、`.tolist()` 或 `.item()`，避免主机同步。第二，所有索引运算必须安全兼容尾部的补齐空行。下面依次拆解坐标反解、页表读取与缓存控制三个原语。

### 2.1 用 CSR 偏移和并行二分反解 `(req_idx, token_pos)`

无循环反解 `(req_idx, token_pos)` 的突破口在于 `query_start_loc`。看第 2 步的 `[0, 1, 2, 3, 64]`，它与 CSR 稀疏矩阵的 `row_ptr` 完全同构。请求 `i` 占据扁平张量里的半开区间 `[query_start_loc[i], query_start_loc[i + 1])`。

因此，对右端点数组 `query_start_loc[1:]` 做一次 `torch.searchsorted(..., right=True)` 即可。该操作查找首个严格大于 `row` 的边界下标，每线程只需 $O(\log B)$ 步就能定位所属请求槽位。

遇到 `FULL` CUDA Graph 尾部补齐时，需要防越界兜底。第 5 步的 `query_start_loc[1:]` 是 `[1, 2, 3, 3]`，末尾存在零长度区间。补齐行 `row = 3` 对所有右端点都满足 `3 >= 3`，二分查找会返回越界下标 `4`。在后面接上 `.clamp(max=len(seq_lens) - 1)`，即可无分支地将其折叠进第 `3` 号虚拟槽。

拿到请求槽位 `requests` 后，结合 `seq_lens` 不变量（等于步末 token 的逻辑位置加 1），一次向量加减就能算出每行的 `positions`：

```python
rows = torch.arange(query_count, device=pages.device)
# 1. O(log B) 并行反解每行所属请求槽位；clamp 兜住静态图尾部的零长度补齐行
requests = torch.searchsorted(query_start_loc[1:], rows, right=True).clamp(
    max=len(seq_lens) - 1
)
# 2. 由步末有效长度与区间右端点直接推出每行的逻辑序列位置
positions = seq_lens[requests] - query_start_loc[requests + 1] + rows
```

用第 2 步的 `Req 2` 验算：它占据 `Row 3..63`，`seq_lens = 113`，`query_start_loc[4] = 64`。代入公式，`Row 3` 得 `113 - 64 + 3 = 52`，`Row 63` 得 `113 - 64 + 63 = 112`。这恰为该分块真实的逻辑偏移 `52..112`。

在 DeepSeek V2/V3 的 MLA 后端上有一点差异。`MLACommonMetadata` 把 `decode` 和 `prefill` 拆成了两个子结构。设备端拼接 `seq_lens` 时，若 `prefill.chunked_context` 非空，就把分块差分长度加上 `context_lens`。这样才能把前序分块的已缓存 token 数算进去。

![在带零长度补齐槽的 query_start_loc 右边界上执行并行 searchsorted 与 clamp 反解坐标](../assets/09-attn-meta-fig3.svg)

### 2.2 页表稀疏读取：先夹紧地址，再掩码清零

算出 `requests` 和 `positions` 后，稀疏注意力按历史位置 `chosen` 查询二维页表 `block_table`，再收集对应的 Key/Value。

在固定形状的静态图里，未命中槽位和补齐行通常填着 `-1`。开启滑窗驱逐的层还可能产生越过物理页界的下标。拿原始 `chosen` 直接索引页表，会立刻触发 GPU 越界内存错误。无分支的安全写法是把地址合法性与数值掩码拆开：先夹紧下标完成收集，再把无效通道清零。

```python
valid = (chosen >= 0) & (chosen <= positions[:, None])
safe = torch.where(valid, chosen.clamp(0, block_table.shape[1] * 16 - 1), 0).long()
blocks = torch.where(valid, block_table[requests[:, None], safe // 16], 0).long()
keys = key_cache[blocks, safe % 16].masked_fill(~valid[..., None, None], 0.0)
```

### 2.3 复用上游哨兵：零自定义 CUDA 控制缓存读写

除了反解坐标和读页表，自适应路由与层间探测还需按行控制 KV Cache 的写入与可见范围。直接复用上游 C++ 内核的哨兵约定，就能免去跨模型家族维护定制 CUDA 内核的负担：

- **用 `slot_mapping = -1` 屏蔽指定行的缓存写入**。vLLM 缓存写入内核遇到负数槽位会自动跳过落盘。在自适应跳层（如 CALM 早退）中，跳过第 16 层主干的行仍需补写该层 KV Cache，供后续 token 读取。但同 batch 里未跳层的活跃行已经写过缓存了。此时把未跳层行的 `slot_mapping` 设为 `-1`。再将 `self_attn.attn.forward` 临时包成只调 `do_kv_cache_update` 的五行函数。这样就能直接复用原生 `QKV + QK-norm + RoPE` 投影代码。若把活跃行紧缩进 2 的幂次 CUDA Graph 分桶，空闲行除设 `slot_mapping = -1` 外，还需将 `seq_lens` 设为 `1` 而非 `0`。否则注意力归一化会出现 `0 / 0` 导致 `NaN`。
- **用 `seqused_k = seq_lens - 1` 做只读注意力探测**。想在中间层试算探测性注意力，同时保持物理 KV Cache 未改动，可以把可见长度设为 `(metadata.seq_lens - 1).clamp_min(0)`。内核只读取严格早于当前 token 的历史缓存。随后调用上游 `merge_attn_states`，将当前未入库 token 的对角线得分在线归并。全程不改写物理页中的任何字节。

---

## 三、抽象边界：GPU 元数据到哪里为止，CPU 调度从哪里接管

既然 CSR 二分和元数据哨兵在 GPU 上如此干净，是否所有需要请求身份的机制都该放在层内解析 `attn_metadata`？不是的。看看 `InputBatch` 降级为 `attn_metadata` 时丢掉了什么，边界就清楚了。

作为单步内核参数包，`attn_metadata` 只回答一个问题：**这一行在当前步里处于什么位置**。它既不保存原始提示词总长 `prompt`，也不记录请求是否经历过 KV 驱逐。

仅凭 GPU 端的 `attn_metadata`，算子无法分辨两件事。第一，它分不清 `logits_indices` 里的行是 chunked prefill 的中间分块尾（`Row 63`），还是真正的提示词终点（`Row 39`）。第二，它分不清当前的 prefill 切片是首次输入，还是显存不足触发抢占后的重算回放。

因此，第 0 层激活捕获、旁路流预取、每请求状态路由与抢占过滤，都应该向上游退一步。退回主机侧 `GPUModelRunner.prepare_attn`，在 `InputBatch` 降级之前直接读取调度状态。那里保留着三个决定单步调度的整数：当步调度词数 `scheduled`、提示词总长 `prompt` 与历史已算词数 `computed`。

给每条请求维护单调递增的水位线 `frontier`，遍历 `0 <= k < scheduled` 并令 `offset = computed + k`。一段约 30 行的无 GIL Rust 整数循环（单步约 `122 µs`），就能确定性地判定所有跨步生命周期事件：

- **提示词完结行**：`offset == prompt - 1` 只在真实提示词末尾（`Req 2` 的 `offset = 149`）触发一次，不受中间分块尾干扰。
- **最新 decode 生成行**：`offset >= prompt` 且 `k == scheduled - 1` 锁定当步新生成的 token 行，供跨步状态更新消费。
- **抢占重算过滤**：KV 驱逐触发从 `0` 重算（如回放 `0..63`）时，`offset < frontier`（`0..63 < 113`）直接标为回放。有状态模型因此不会重复更新。

![上游 CPU 基于 scheduled、prompt、computed 三整数与单调水位线 frontier 的序列生命周期判定](../assets/09-attn-meta-fig4.svg)

至此，pLLM 运行时的两层边界已经划清。**跨步生命周期与状态路由留在上游 CPU，靠三个标量整数隔离各注意力后端的字段差异。层内自定义注意力与稀疏缓存访问留在下游 GPU，靠 CSR `searchsorted` 与元数据哨兵守住 CUDA Graph 的零同步执行。** 入口处通过 `num_draft_tokens == 0` 显式断言关闭多草稿词投机解码，以守住单槽位采样约定。把跨步语义交还 CPU、把单步寻址留在 GPU，两边都能保持最小复杂度。

---

### 代码坐标

上述机制在 [LinesHogan/pLLM](https://github.com/LinesHogan/pLLM) 中的对应位置：

- **五步 `attn_metadata` 探针与单流 MSE 对账脚本**：`tools/probe_attention_metadata.py`
- **图内 CSR `searchsorted` 反解与页表安全收集**：`pllm/execution/attention.py`
