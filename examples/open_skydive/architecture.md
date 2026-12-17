# Open-Skydive 运行时架构

本页说明 Open-Skydive 如何在 pLLM 通用原语之上组织全双工实时多模态运行时，明确区分**谁拥有序列状态、谁负责提交外部动作、哪些能力属于 pLLM 底座、哪些属于应用运行时**。

---

## 1. 三个解耦协程与单写者边界

```text
Ingress ── PreparedMedia (queue=1) ──> Sequence Actor ── intent ──> Egress
   │                                         │                         │
   └────────────── barge-in ─────────────────┴────── epoch fence ──────┘
```

- **Ingress（采集与准备）**：连续拉取图像帧与 16 kHz 音频窗口，运行 `DeltaVisionEncoder` 并在序列锁外调用 `llm.prepare_media()`，通过容量为 1 的有界队列交给 Actor。检测到用户插话时直接触发本地打断，无需等待 GPU。
- **Sequence Actor（唯一序列所有者）**：独占 `ResumableSequence`，按 `seq.capacity` 决定 `append_prepared()`、`rebase()` 或开启 `SpeculativeTrial`，推进 `advance()` 并在接纳单元后向 `DeltaVisionEncoder` 确认参考帧，让下一帧的 `prepare_media()` 与当前规划生成真正重叠。
- **Egress（输出与外部动作）**：独立消费语音播放（16 kHz 合成 PCM，10 ms 分片，因为 Thinker 本身不含 Talker 音频头）与外部动作意图。收到打断时同步递增 `epoch`、关闭闸门、清空播放队列，再由 Actor 在后台等待 `await trial.cancel()` 完成回收。

---

## 2. 基于已确认帧的 Delta-Vision 压缩

`DeltaVisionEncoder`（[vision.py](vision.py)）只与**最后一次经模型确认接纳的参考帧 $A$** 比较，而不是与上一帧本地采集图像比较：

1. 在原始 RGB 分辨率上同时遮罩旧光标与新光标区域，避免光标拖影触发假变化；
2. 按 $8 \times 8$ 网格计算残差能量，提取四连通区域并将外接框对齐至 28 像素块边界后合并重叠框；
3. 为每个差分块附带结构化空间锚点头（屏幕尺寸、显示版本号、参考帧号与 `[replace x=... y=... w=... h=...]` 替换坐标）；画面无变化时跳过图像提交；
4. 遇到首帧、分辨率或 `display_rev` 变化、强制刷新、达到锚点间隔（默认每 5 步）、变化网格占比超过 45%、差分块超过 8 个或总面积覆盖整屏时回退为完整锚点帧；
5. 仅当 Sequence Actor 成功接纳单元后才调用 `confirm(frame_id)` 更新参考帧 $A$；若试算分支被取消，则调用 `drop()`，防止丢帧或取消导致视觉参考漂移。`seq.rebase()` 时强制附带完整视觉锚点。

---

## 3. 六路 `@pllm.decision` 激活控制面

[workload.py](workload.py) 在每个 prefill 末行读取隐藏状态 $h_t$ 与写入前的路由滑动均值 $m_t$（按 `route` 隔离存于 `RequestState`），冻结线性分类头 $(W, b)$ 存于 `InstanceState`：

$$z_t = W(h_t - m_t) + b, \qquad m_{t+1} = 0.8\, m_t + 0.2\, h_t.$$

`@pllm.decision` 零额外前向地可靠交付 6 维 FP32 分数，`@pllm.write` 更新 `hidden_ema` 与 `steps`（跨 `seq.rebase(preserve_route_state=True)` 连续存活）：

| 类别 | 应用侧路由动作 |
| :--- | :--- |
| `LISTEN` | 保持静默，继续监听输入 |
| `SPEAK` | 将语音播放意图推入 Egress 队列 |
| `ACT` | 提交候选外部动作，进入因果闸门核验 |
| `INTERRUPT` | 正在播音时触发本地打断 |
| `ZOOM` | 请求下一帧强制全帧锚点刷新 |
| `REVIEW` | 标记人工复核，不直接执行外部动作 |

离线标定（[calibration.py](calibration.py)、[speculation.py](speculation.py)）按**完整轨迹**严格划分 `train / calibration / test` 三个互不相交的集合：仅在 `train` 拟合线性头、仅在 `calibration` 拟合温度缩放并折入权重、保存至 `probe.safetensors` 后重启全新引擎在未见 `test` 轨迹上评估。

---

## 4. `CausalExecutorGate` 与 `ActionLedger`

模型试算回滚（`trial.cancel()`）只能撤销模型后缀与路由张量状态，无法撤回已发出的点击、写库或网络请求。因此所有外部动作在 [protocol.py](protocol.py) 中经过两道应用层防线：

- **`CausalExecutorGate`**：只放行当前 `epoch`、非试算分支且已就绪的动作，并在提交瞬间重新核验绑定帧、显示版本号、观测年龄、截止时间、前置依赖证据、安全判定与参数摘要授权；
- **`ActionLedger`**：按动作 ID 保证幂等（支持可选 SQLite 持久化）。执行回执（ACK）与界面渲染呈现证据允许任意顺序到达，二者全部匹配后才跃迁至 `OBSERVED`；超时动作进入 `UNKNOWN`，在取得可信状态核对前阻塞后续写入。

---

## 5. 职责划分：pLLM 通用底座 vs 应用运行时

| 归属层 | 承担能力 |
| :--- | :--- |
| **pLLM 通用原语（已落地底座）** | `@pllm.decision` 可靠交付、`RequestState(key_fields=("route",))` 版本化与 CoW 分叉、`llm.prepare_media()`、`llm.sequence()`、`seq.rebase()`、`seq.compact()`（vLLM 0.35）、`llm.release_route()`、`trial.cancel()`、`seq.capacity` 与 `unit.stats` |
| **Open-Skydive 应用运行时（Bucket B：应用层职责）** | 音视频采集与合成播放、Delta-Vision 像素差分与确认帧协议、6 路探针标定与业务路由策略、双会话协作调度器（[scheduler.py](scheduler.py)）、`CausalExecutorGate` / `ActionLedger` 与 WebSocket 剖析看板 |

> [!NOTE]
> Open-Skydive 当前五组长流实验使用 `seq.rebase()` 演示跨 KV 重置的路由状态连续性；vLLM 0.35 停驻边界物理无空洞 KV 压紧（`seq.compact()` 对比只读 `@pllm.custom_attention` Oracle）由独立 GPU 契约测试 [test_kv_compaction_gpu.py](../../test/gpu/core/test_kv_compaction_gpu.py) 专项验证。
