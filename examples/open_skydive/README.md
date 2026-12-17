# Open-Skydive：实时全双工多模态服务示例

把一个多模态大模型变成“边看屏幕、边听声音、边思考、随时能被打断”的实时交互服务端，真正卡脖子的往往不是单次推理快几毫秒，而是**五条相互打架的系统时间线**：持续涌入的音视频帧、有限的 KV 窗口、动辄上百毫秒的外部界面渲染、并发会话之间的 GPU 争抢，以及用户突然开口插话时的撤回与安全边界。

Open-Skydive 是一个基于 pLLM 通用原语搭建的端到端系统实验台与 10 秒多泳道剖析看板。它用五组可复现的受控实验，把上面五个系统问题逐一拆开量化（在单张 RTX 4090 上以 `Qwen/Qwen2.5-Omni-3B` 实测，全程受 13.0 GiB 进程树显存门禁约束）。

本目录按阅读目标拆为三页：
- **本页（5 分钟跑通）**：在 CPU 或 RTX 4090 上启动基准与 10 秒多泳道剖析看板；
- **[运行时架构](architecture.md)**：为什么拆成三协程、为什么视觉差分必须对照“模型已确认帧”、6 路 `@pllm.decision` 探针与因果执行闸门如何组成闭环，以及 pLLM 底座与应用运行时的职责分界；
- **[五组受控系统实验](experiments.md)**：每组实验试图暴露哪一个系统瓶颈、RTX 4090 3 种子完整实测结果，以及如实记录的负面发现。

---

## 1. 无 GPU 快速体验（CPU 模式）

在仓库根目录激活虚拟环境，先跑 2 种子基准生成探针权重与 trace，再启动本地剖析器：

```bash
python -m examples.open_skydive.benchmark --backend cpu --experiment all --seeds 2 --output-dir /tmp/skydive
python -m examples.open_skydive.server --backend cpu --probe-weights /tmp/skydive/probe.safetensors
```

浏览器打开 <http://127.0.0.1:8000>。CPU 模式在每条 trace 中显式标注 `execution_mode = "assisted"`：它使用合成观测与模拟解码器，但**真实编译并执行 pLLM 负载、路由状态账本、Delta-Vision、协作调度器与因果闸门**，适合验证协议正确性与时间线结构（注意：CPU 耗时不能用于推算 GPU 加速比）。

---

## 2. 原生模型运行（vLLM 0.35 + RTX 4090）

在安装 vLLM `0.35` 且 GPU 0 可用的环境中，使用 `Qwen/Qwen2.5-Omni-3B`（BF16 Thinker，256 MiB KV 预算，进程树显存上限 13.0 GiB）：

```bash
python -m test.gpu.vllm_open_skydive_smoke
python -m examples.open_skydive.benchmark --backend vllm --experiment all --seeds 3 --output-dir /tmp/skydive-native
python -m examples.open_skydive.server --backend vllm --probe-weights /tmp/skydive-native/probe.safetensors
```

> [!NOTE]
> CPU 模式与 `Qwen2.5-Omni-3B` 的隐藏层宽度不同，请使用各自独立的 `--output-dir` 存放 `probe.safetensors`。

CLI 支持 `--experiment 1`–`5` 或 `all`（默认 CPU 4 种子、原生模式 12 种子，长对照可用 `--seeds 100`）。每次运行输出逐种子原始 JSON trace、`summary.json` 与 `summary.md`；实验 5 额外写出 `calibration.json` 与离线冻结的 `probe.safetensors`。

---

## 3. 在 10 秒多泳道剖析看板里看什么

打开看板后，所有操作都在同一条单调宿主机时钟下渲染，让你亲眼看到“串行等待”和“系统重叠”的差别：

1. **切换实验与对照**：顶部选择 `Exp 1`–`Exp 5` 并点 **Run trace**；切换 **Overlap**、**Render Delay**（`0/150/300/500 ms`）与 **Quantum**（`2/4/8/16`），对比彩色实验泳道与虚线 **Serial Reference** 参照条，点 **10 s window** 锁定 10 秒横轴。
2. **观察三条同步曲线**：泳道下方同步展示 KV 前缀锯齿（标出 `rebase()` 重置点）、路由 `RequestState` 步数（验证跨 KV 重置不丢失），以及实时观测年龄（AoI）。
3. **亲手触发全双工打断**：切到 **Exp 5** 并开启 Overlap，待试算启动后点击 **Barge-In**——看板会同时标出宿主机亚毫秒级本地停播/关闸门，以及后台在途 `trial.cancel()` 的排空区间（若不手动点击，服务端约 5 秒后自动注入打断）。
4. **导出原始数据**：点击 **Download Trace JSON** 保存当前实验组与参照组的完整 span 账本。
