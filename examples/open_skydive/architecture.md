# Open-Skydive 运行时架构：为什么这样拆分

如果想用一个单线程 `while True:` 循环去写实时音视频代理，很快会在四个地方同时失控：
1. **CPU 预处理卡死 GPU**：一边拉新帧、裁剪画面，一边等模型吐字，两条流水线互相干等；
2. **视觉参考悄悄漂移**：如果某帧被丢弃或试算分支被取消，而下一帧仍拿“刚采集的上一帧”做像素差分，模型看到的画面就会缺块错位；
3. **打断卡在 GPU 取消上**：用户开口说“停”，如果先等 GPU 上的解码步安全退出再去停播音频，用户就会听见模型多吐几十到上百毫秒的废话；
4. **模型回滚撤销不了现实世界**：就算把 GPU 里的草稿和状态全回滚干净，已经点出去的鼠标按钮和发出去的请求也收不回来。

Open-Skydive 的整个架构围绕**解决这四个工程失控点**展开。在深入代码前，先看懂整条控制闭环的全局关系：

```text
  摄像头 / 麦克风
        │
        ▼
  ┌──────────────────────────┐    queue(size=1)    ┌─────────────────────────────────┐
  │ Ingress 协程             │ ── PreparedMedia ─► │ Sequence Actor（唯一序列写者）   │
  │ • 采集帧与 16kHz 音频     │                     │ • 独占 ResumableSequence        │
  │ • Delta-Vision（对照帧A） │ ◄── confirm(id) ─── │ • 按 capacity 决定 append/rebase │
  │ • llm.prepare_media()    │                     │ • 驱动 @pllm.decision + trial   │
  └───────────┬──────────────┘                     └───────────────┬─────────────────┘
              │ 检测到用户插话                                      │ Emit-then-Finalize 意图
              │（立刻触发本地停播，不阻塞等 GPU）                    ▼
              └────────────────────────► epoch fence ◄─── ┌──────────────────────────┐
                                                          │ Egress 协程              │
                                                          │ • 16kHz 合成 PCM 播放    │
                                                          │ • CausalExecutorGate     │
                                                          │ • ActionLedger 幂等账本   │
                                                          └──────────────────────────┘
```

下面逐层拆解每个核心机制的“为什么”与“怎么运转”。

---

## 1. 为什么必须拆成三个协程，且本地打断不能等 `trial.cancel()`

传统服务常把“读输入 → 调模型 → 播输出”串在同一协程里。但在全双工交互中，**采集节奏、GPU 推理节奏、语音/动作输出节奏**天然不同步：

- **Ingress（采集与准备）**只负责拉流、计算视觉差分并在序列锁外调用 `llm.prepare_media()`，通过容量为 `1` 的有界队列把最新的 `PreparedMedia` 递给 Actor（容量为 `1` 既允许下一帧准备与当前 GPU 推进重叠，又防止积压过时旧帧）。
- **Sequence Actor（单一序列写者）**是 `ResumableSequence` 的唯一所有者。它根据 `seq.capacity` 决定是直接 `append_prepared()`、触发 `seq.rebase()`，还是开启 `SpeculativeTrial` 抢跑；每次推进成功后向 Ingress 确认帧号，并将语音/动作意图投递给 Egress。
- **Egress（输出与外部执行）**独立消费播放（16 kHz 合成 PCM，10 ms 分片；因为 Thinker 权重本身不含 Talker 语音头）与外部动作。

**最关键的解耦发生在打断瞬间**：一旦检测到用户开口插话，应用层**同步执行本地撤回**——把 `epoch` 加一、关闭 `CausalExecutorGate`、立刻清空播放队列并停止发声（RTX 4090 实测仅需 **0.1167 ms**）。与此同时，Sequence Actor 在后台异步 `await trial.cancel()` 等 worker 回收 GPU 里的试算分支与 CoW 状态页（约 **66.3 ms**）。用户耳朵感受到的是“一开口立刻安静”，GPU 侧则无损回收资源，父序列毫发无伤。

---

## 2. 为什么 Delta-Vision 必须对照“模型已确认帧 $A$”，而不是“上一帧采集图像”

在桌面或监控视频流里，相邻两帧往往只有很小一块区域在变化。直觉上把变化区域裁剪出来喂给 VLM 可以大幅省掉视觉 token——但如果直接拿“当前采集帧 $F_t$”减去“上一采集帧 $F_{t-1}$”，在真实异步系统里立刻会出致命 Bug：

假设 $F_{t-1}$ 刚被采集完还没进模型就被跳过，或者它只进了试算分支而该分支随后被 `cancel()` 了。此时**模型脑子里的画面还停留在更早的 $F_{t-2}$**！如果 $F_t$ 只发 $F_t - F_{t-1}$ 的差分块，模型就永远丢掉了 $F_{t-1}$ 的变化，画面从此悄悄漂移。

[vision.py](vision.py) 中的 `DeltaVisionEncoder` 用一条铁律根治了视觉漂移：**永远只与最后一次经模型确认接纳的参考帧 $A$ 做差分**：

1. **双向光标遮罩**：在原始 RGB 分辨率比较当前帧与参考帧 $A$ 之前，同时遮罩**旧光标位置与新光标位置**，防止鼠标滑过留下的边缘残影触发假差分（甚至避免了光标连移两次后旧位置“复活”的经典坑）。
2. **网格检出 + 28 像素块对齐**：在 $8 \times 8$ 网格上计算残差能量，提取四连通变化区域，将外接框对齐到 Qwen2.5-Omni 视觉编码器的 28 像素 patch 边界并合并重叠框，为每个裁剪块附上结构化空间锚点头（`[screen=WxH rev=R anchor=A] [replace x=... y=... w=... h=...]`）；画面静止时直接跳过图像提交。
3. **自动回退完整锚点**：遇到首帧、分辨率或 `display_rev` 变更、外部强制刷新、达到锚点周期（会话默认每 5 步）、变化网格占比超 45%、裁剪块超 8 个或总面积覆盖整屏时，自动发完整帧。
4. **事务性确认与丢弃**：只有 Sequence Actor 真正接纳该单元后才调用 `confirm(frame_id)` 将参考帧推进至新画面；若试算分支被取消则调用 `drop()`，参考帧 $A$ 原封不动；触发 `seq.rebase()` 重建上下文时强制发送完整视觉锚点。

---

## 3. 六路 `@pllm.decision` 激活控制面：为什么不让模型再生成一段 JSON

如果要模型先输出一段 `{"action": "INTERRUPT", ...}` JSON 再由宿主解析，既增加首字与解码延迟，又容易在 3B 小模型上出现格式跑偏。

[workload.py](workload.py) 在每个 prefill 末行直接复用模型已经算完的隐藏状态 $h_t$，减去该路由在 `RequestState(key_fields=("route",))` 中维护的指数滑动基线 $m_t$，用一个离线标定后冻结在 `InstanceState` 里的单层线性头 $(W, b)$ 一步算出六路控制分数：

$$z_t = W(h_t - m_t) + b, \qquad m_{t+1} = 0.8\, m_t + 0.2\, h_t.$$

这里有一个精妙的配合：`h_t - m_t` 捕捉的是**当前这一帧/这一段语音相对于本会话近期基线的“变化方向”**；`@pllm.decision` 零额外前向地把 6 维 FP32 分数可靠交付到 `unit.decisions`，随后 `@pllm.write` 更新 `hidden_ema` 与 `steps`（并且因为绑定在 `route` 上，跨过多次 `seq.rebase(preserve_route_state=True)` 后基线依然连续）：

| 控制信号 | 应用侧动作 |
| :--- | :--- |
| `LISTEN` | 保持静默，继续吸纳新帧与音频 |
| `SPEAK` | 将语音播放意图推入 Egress 队列 |
| `ACT` | 提交候选外部动作，交由因果闸门核验 |
| `INTERRUPT` | 正在播音时触发本地打断 |
| `ZOOM` | 要求下一帧强制发送完整高清晰锚点帧 |
| `REVIEW` | 标记人工复核，不直接执行外部动作 |

为防止时间序列泄漏，离线标定（[calibration.py](calibration.py)、[speculation.py](speculation.py)）按**完整轨迹**严格切分 `train / calibration / test`：只在 `train` 拟合权重、只在 `calibration` 拟合单标量温度并折入权重、保存至 `probe.safetensors` 后重启全新引擎在从未见过的 `test` 轨迹上评估。

---

## 4. `CausalExecutorGate` 与 `ActionLedger`：为什么模型回滚护不住现实世界

`trial.cancel()` 可以完美回滚 GPU 显存里的 KV 后缀和路由状态，但它**碰不到现实世界**——一旦点击或 API 调用发了出去，就无法靠回滚张量撤回。

因此 [protocol.py](protocol.py) 在 Egress 出口前立起两道确定性防线（所有逻辑均经 10,000 组对抗性乱序/超时/断连调度验证）：

- **`CausalExecutorGate`（提交瞬间重新核验）**：只放行属于当前 `epoch`、来自已提交主干（非试算分支）且就绪的动作。真正派发前，还会按**包含真实宿主排队延时的当前时钟**重新校验绑定帧、显示版本号、观测年龄、截止期、前置依赖证据、安全结果及参数摘要授权——哪怕排队卡顿超过截止期，也会在门口被拦截。
- **`ActionLedger`（幂等与乱序对账）**：按动作 ID 杜绝重复派发（支持可选 SQLite 持久化）。现实环境里“执行回执（ACK）”与“界面渲染更新证据”谁先到并不确定，账本允许二者以任意顺序到达，全部齐备后才标记 `OBSERVED`；若超时未决则进入 `UNKNOWN`，在可信状态核对完成前阻塞后续写操作。

---

## 5. 职责分界：pLLM 通用原语 vs Open-Skydive 应用运行时

把哪些东西放进 pLLM 底座、哪些留在应用层，是我们整个设计的核心取舍：

| 归属层 | 承担能力 | 为什么放在这一层 |
| :--- | :--- | :--- |
| **pLLM 通用原语（已落地底座）** | `@pllm.decision` 可靠控制通道、`RequestState(key_fields=("route",))` 版本化与 CoW 分叉、`llm.prepare_media()`、`llm.sequence()`、`seq.rebase()`、`seq.compact()`（vLLM 0.35）、`llm.release_route()`、`trial.cancel()`、`seq.capacity`、`unit.stats` | 这些是所有交互式、多轮、多模态或代理架构都需要的**通用引擎与状态基建**，与具体业务策略无关 |
| **Open-Skydive 应用运行时（Bucket B：应用层职责）** | 音视频采集与合成播音、Delta-Vision 像素差分与确认帧协议、6 路探针标定与路由策略、双会话协作调度器（[scheduler.py](scheduler.py)）、`CausalExecutorGate` / `ActionLedger`、WebSocket 剖析看板 | 这些强绑定特定业务语义、媒体 I/O 协议与外部安全模型，不该硬编码进推理底座 |

> [!NOTE]
> Open-Skydive 当前五组长流实验采用 `seq.rebase()` 验证跨 KV 重置的路由状态连续性；vLLM 0.35 停驻边界物理无空洞 KV 压紧（`seq.compact()` 对比只读 `@pllm.custom_attention` Oracle）由独立 GPU 契约测试 [test_kv_compaction_gpu.py](../../test/gpu/core/test_kv_compaction_gpu.py) 专项验证。
