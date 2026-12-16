# 实时多模态会话、激活决策与可回滚试算

这一页介绍 pLLM 为实时交互式推理新增的三组通用底层原语，以及构建在其上的 [Open-Skydive 示例](../../examples/open_skydive/README.md)：

1. **`@pllm.decision`（可靠、按位置对齐的激活决策）**：直接复用当步前向的残差流或最终隐藏状态输出定宽决策码或打分，无需额外模型前向，结果随输出边界强制交付，缺失或出现非有限值立即失败。
2. **多模态包装器只读准入与媒体上限**：在保持外层视觉/音频编码与位置编码归属 vLLM 的前提下，将 `Qwen2_5OmniThinkerForConditionalGeneration`、`MiniCPMO`（`2.6` / `4.5`）的内层解码器接入观测、决策与后向密集状态；并通过 `ModelConfig(limit_mm_per_prompt=..., mm_processor_kwargs=...)` 显式声明媒体预算。
3. **可续接流式序列与事务性推测后缀（`llm.sequence()` / `begin_trial()`）**：面向 vLLM 0.32+ 的长驻会话接口，可在不销毁已有上下文的前提下分单元追加 token 或媒体、在软停顿期发起隔离试算分支（配合 Rust 写时复制路由状态分支与前缀重放边界），按验证结果原子 `promote()` 或 `discard()`。

## 什么时候用

- **用 `@pllm.decision` 替代 `@pllm.export` 做在线控制**：`@pllm.export` 面向遥测监控，允许按步抽样或队列满时丢行；安全一级门控、主动视觉裁剪触发或早停判断必须每个有效位置都有确定结果，应使用 `@pllm.decision`。
- **用 `llm.sequence()` 替代逐轮重发完整历史**：实时音视频或环境反馈流需要在同一条序列上交替推进少量生成与外部输入，保留已有 KV cache 并显式处理 vLLM 流式接口的末尾 1-token 滞后。
- **用 `seq.begin_trial()` 做可回滚的推测执行**：当语音软停顿或异步环境等待期间希望抢跑后续推理，但用户随时可能插话打断或界面状态发生突变时，把试算放进隔离分支；**注意：模型状态与 KV 回滚永远不会撤销已经发往外部环境的动作**，外部动作的新鲜度、幂等与授权必须由应用层执行闸门负责。

## 最小可运行示例（CPU 契约检查）

下面这段代码声明了一个带路由持久化状态和四分类线性探针的负载，先在 CPU 上通过 `pllm.explain` 与 `pllm.testing.check`：

```python
from dataclasses import dataclass

import torch

import pllm
from pllm import testing


def probe_weight_shape(hidden: int, _vocab: int) -> tuple[int, ...]:
    return (4, hidden)


def ema_shape(hidden: int, _vocab: int) -> tuple[int, ...]:
    return (hidden,)


@dataclass(frozen=True)
class ActionProbeWorkload(pllm.Workload):
    decay: float = 0.8

    head = pllm.InstanceState(
        {"weight": pllm.Field(probe_weight_shape), "bias": (4,)},
        dtype=torch.float32,
        init=pllm.Zeros(),
    )
    session = pllm.RequestState(
        {"hidden_ema": pllm.Field(ema_shape), "steps": (1,)},
        dtype=torch.float32,
        key_fields=("route",),
    )

    @pllm.write(state="session", fields=("hidden_ema", "steps"))
    def update_memory(
        self,
        h: torch.Tensor = pllm.final_hidden(tokens="prefill"),
        ema: torch.Tensor = pllm.parameter("session", "hidden_ema"),
        steps: torch.Tensor = pllm.parameter("session", "steps"),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        next_ema = self.decay * ema + (1.0 - self.decay) * h.float()
        return next_ema, steps + 1.0

    @pllm.decision
    def gate(
        self,
        h: torch.Tensor = pllm.final_hidden(tokens="prefill"),
        weight: torch.Tensor = pllm.parameter("head", "weight"),
        bias: torch.Tensor = pllm.parameter("head", "bias"),
    ) -> torch.Tensor:
        return h.float() @ weight.transpose(0, 1) + bias


cfg = pllm.ModelConfig("Qwen/Qwen2.5-0.5B-Instruct", max_num_seqs=4)
report = pllm.explain(ActionProbeWorkload(), cfg)
check = testing.check(ActionProbeWorkload(), cfg)
assert report.decision is not None
print(bool(check.passed), report.decision.name, report.decision.width)
```

```text
True gate 4
```

## 异步流式序列与事务性试算（GPU，vLLM 0.32+）

在 `AsyncVllmLlm` 上打开一个带路由标识的持久序列，分单元追加多模态输入或 token，并在不确定边界发起可回滚试算：

```python
# check-docs: skip: requires GPU engine and vLLM 0.32+
import asyncio

from vllm import SamplingParams

import pllm


async def run_session() -> None:
    cfg = pllm.ModelConfig(
        "Qwen/Qwen2.5-Omni-3B",
        max_model_len=2048,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.49,
        cuda_graphs=False,
        enable_chunked_prefill=True,
        execution=pllm.ExecutionOptions(publish_lag=0),
        limit_mm_per_prompt={"image": 2, "audio": 2, "video": 0},
    )
    async with pllm.make_async_llm(cfg, workload=ActionProbeWorkload()) as llm:
        async with llm.sequence(route="session-a") as seq:
            await seq.append_tokens([151644, 872, 198])
            unit = await seq.advance(max_new_tokens=1, sampling_params=SamplingParams(temperature=0.0))
            print(unit.committed_prefix, unit.decisions[0].scores)

            async with seq.begin_trial(max_tokens=4) as trial:
                await trial.append_tokens([198])
                tentative = await trial.advance(max_new_tokens=2, sampling_params=SamplingParams(temperature=0.0))
                if tentative.decisions:
                    await trial.discard()  # 原子回滚路由状态与影子分支，不污染父序列
```

## 边界与代价

- **`@pllm.decision` 约束**：返回必须是 `int32[rows]`（离散类别码）或 `float32[rows, K]`（`1 <= K <= 16` 的定宽打分）；支持 `tokens="prefill"` 与 `tokens="decode"`，拒绝 `tokens="all"`；当前每个负载最多声明一个 `@pllm.decision`。主机侧使用预分配固定槽位异步回传，不与 `@pllm.export` 队列竞争，在图捕获路径下不引入图内 D2H 同步。
- **多模态包装器边界**：`Qwen2_5OmniThinkerForConditionalGeneration`（内层 `Qwen2ForCausalLM`）与 `MiniCPMO`（`2.6` → `Qwen2ForCausalLM`，`4.5` → `Qwen3ForCausalLM`，需显式版本配置）当前按只读外层准入，允许隐藏层/残差/最终隐藏读取、`layer_logits`、`@pllm.decision`、`@pllm.export`、采样阶段与后向密集状态；拒绝参数叠加、激活补丁、`@pllm.custom_forward`、`@pllm.custom_residual`、`@pllm.custom_attention`、自定义 KV 布局、`PositionState` 与前向内训练。
- **前缀缓存与多模态占位区间**：开启前缀缓存时，pLLM 的块哈希会显式拒绝重叠的媒体占位区间（例如 `use_audio_in_video=True` 产生的重叠图像/音频跨度），以避免缓存键失真；请将图像与音频分开放置为互不重叠的跨度，或关闭前缀缓存。
- **事务性试算边界**：`llm.sequence()` 与 `seq.begin_trial()` 需要 vLLM 0.32.0 或更新版本；试算要求密集路由状态、`publish_lag=0`、`preemption="keep"` 与非破坏性写入。前缀缓存只是可选加速项，完全未命中时依赖前缀重放边界仍保证状态语义正确。

## 端到端实测参考（Open-Skydive）

完整的实时桌面竞态环境（“选择蓝色发票 → 语音中途改口绿色 + 表格重排 + 延迟弹窗”）、10,000 组故障注入压力测试、WebSocket `/realtime/sd` 服务端、分屏可视化看板与 6 组消融脚本位于 [examples/open_skydive/README.md](../../examples/open_skydive/README.md)。

在单张 RTX 4090（`Qwen/Qwen2.5-Omni-3B`，vLLM 0.32.0，6 个配对种子，含 3 组语音打断与 3 组确认，进程树峰值显存 12.89 GiB）上的实测结果（详见 [measurements.toml](../reference/measurements.toml)）：

- 相对每轮重建请求的 `serial_fresh`（成功回合汇总揭示到正确动作中位耗时 **192.32 ms**），开启可续接序列、瓦片差分门控与主动视觉原生裁剪的 `resumable_tile_crop` 将提交的图像输入次数减少四分之一、保留 2,466 个前缀 token，并将中位耗时降至 **163.66 ms**，任务成功率保持 100%，过期与重复提交均为 0。
- 开启软停顿推测试算后，成功回合汇总（含 3 组确认与 3 组语音打断）的揭示到动作中位耗时降至 **2.18 ms**（开启前缀缓存，p95 **152.70 ms**）与 **2.29 ms**（关闭前缀缓存，p95 **182.75 ms**）——确认场景直接晋升已算出的推测后缀，打断场景则经分支撤销与写时复制状态回滚（回滚 p95 分别为 **2.36 ms** 与 **1.88 ms**）后重算，过期与重复提交同样保持 0。
