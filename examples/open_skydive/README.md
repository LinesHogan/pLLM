# Open-Skydive：实时全双工多模态服务示例

Open-Skydive 用一套可复现的受控实验与 10 秒多泳道剖析看板，演示如何基于 pLLM 的通用原语构建持续音视频会话、计算重叠、多会话协作调度与可打断试算运行时。

本目录按职责拆为三页：
- **本页**：5 分钟在 CPU 或 RTX 4090 上跑通实验与可视化剖析器；
- **[运行时架构](architecture.md)**：三任务全双工运行时、已确认帧 Delta-Vision、6 路 `@pllm.decision`、因果执行闸门与 pLLM / 应用层职责边界；
- **[系统实验与实测](experiments.md)**：五组受控系统实验设计、RTX 4090 `Qwen/Qwen2.5-Omni-3B` 3 种子实测表与负面结果说明。

---

## 1. CPU 快速开始（无需 GPU）

在仓库根目录激活虚拟环境后，先跑 2 种子 CPU 检查并启动本地剖析看板：

```bash
python -m examples.open_skydive.benchmark --backend cpu --experiment all --seeds 2 --output-dir /tmp/skydive
python -m examples.open_skydive.server --backend cpu --probe-weights /tmp/skydive/probe.safetensors
```

浏览器打开 <http://127.0.0.1:8000>。CPU 模式在所有 trace 中显式标注 `execution_mode = "assisted"`：它使用合成观测、模拟解码器以及真实编译的 pLLM 负载与路由状态账本，用来核对协议不变量与泳道时间线，**不能用来推算 GPU 加速比**。

---

## 2. 原生模型运行（vLLM 0.35 + RTX 4090）

在装有 vLLM `0.35` 且 GPU 0 可用的环境中，使用 `Qwen/Qwen2.5-Omni-3B`（BF16 Thinker，256 MiB KV 预算，进程树显存门禁 13.0 GiB）：

```bash
python -m test.gpu.vllm_open_skydive_smoke
python -m examples.open_skydive.benchmark --backend vllm --experiment all --seeds 3 --output-dir /tmp/skydive-native
python -m examples.open_skydive.server --backend vllm --probe-weights /tmp/skydive-native/probe.safetensors
```

> [!NOTE]
> CPU 模式与 `Qwen2.5-Omni-3B` 的隐藏宽度不同，请使用不同的 `--output-dir` 存放各自的 `probe.safetensors`。

命令行支持 `--experiment 1`–`5` 或 `all`，默认 CPU 跑 4 种子、原生模式跑 12 种子（长对照可设 `--seeds 100`）。每次运行输出逐实验逐种子的 JSON trace、`summary.json` 与 `summary.md`；实验 5 额外写出 `calibration.json` 与冻结探针 `probe.safetensors`。

---

## 3. 使用 10 秒多泳道剖析看板

1. 在顶部切换实验场景（`Exp 1`–`Exp 5`）并点击 **Run trace**，悬停任意色块查看单调时钟起止与元数据；
2. 切换 **Overlap**、**Render Delay**（`0/150/300/500 ms`）与 **Quantum**（`2/4/8/16`），对比实验组与虚线 **Serial Reference** 参照条，并可点 **10 s window** 锁定 10 秒横轴；
3. 下方同步三条曲线：KV 前缀锯齿（含 `rebase()` 重置标记）、路由 `RequestState` 步数与实时观测年龄（AoI）；
4. 在 **Exp 5** 开启 Overlap 后，点击 **Barge-In** 体验即时本地停播 + 后台在途 `trial.cancel()`（若不手动点击，服务端约 5 秒后自动注入打断）；
5. 点击 **Download Trace JSON** 导出当前实验组与参照组的完整原始 trace。
