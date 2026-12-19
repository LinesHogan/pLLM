"""Stateless pLLM logit additions for the Ascend sampler. No vLLM or NPU imports."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import getmembers_static
from types import FunctionType, MethodType
from typing import TYPE_CHECKING

import torch

from pllm.contracts.sampler import SamplerStage
from pllm.execution.declaration import When
from pllm.execution.method_effects import Sampler
from pllm.execution.method_inputs import InputTokens, LayerLogits

if TYPE_CHECKING:
    from pllm.execution.workload_lowering import WorkloadContext

# The runner appends generated tokens to the same output list throughout a request.
TokenHistory = tuple[list[int], list[int]]


def _history(prompt: list[int], output: list[int], width: int) -> list[int]:
    recent = output[-width:]
    if len(recent) < width:
        recent = prompt[-(width - len(recent)) :] + recent
    if not recent or any(token < 0 for token in recent):
        raise ValueError("expected input token ids, not missing or async placeholder tokens")
    return recent[::-1] + [-1] * (width - len(recent))


class LogitsProgram:
    """Bind unmasked @add_logits methods once. Only sample rows have a last-layer distribution."""

    def __init__(self, context: WorkloadContext) -> None:
        if (
            context.state_definitions
            or context.position_definitions
            or context.activations
            or context.adapters
            or context.shared_layers
            or context.custom_forwards
            or any(c.owner.required_publish_lag is not None for c in context.components)
        ):
            raise ValueError("the Ascend sampler only supports stateless workloads without model hooks")
        # Workload reflection only binds ordinary methods. Never silently lose an addition.
        for component in context.components:
            for name, member in getmembers_static(type(component.owner)):
                if not isinstance(member, (staticmethod, classmethod)):
                    continue
                wrapped = member.__func__  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                if "__pllm_effect__" in vars(member) or "__pllm_effect__" in vars(wrapped):
                    raise ValueError(f"{name}: declare pLLM effects on instance methods")
        self._width = 0
        self._steps: list[tuple[FunctionType | MethodType, dict[str, int]]] = []
        for op in context.operations:
            if (
                not isinstance(op.effect, Sampler)
                or op.effect.stage is not SamplerStage.PACKED_PRE_FILTER_ADD
                or op.phase is not When.BEFORE_SAMPLE
                or op.gradient is not None
                or op.rows
            ):
                raise ValueError(f"{op.name}: the Ascend sampler only supports unmasked @pllm.add_logits")
            sources, carries = op.arguments()
            if carries or not sources:
                raise ValueError(f"{op.name}: expected sampler inputs without carry")
            widths: dict[str, int] = {}
            for key, source in sources.items():
                if isinstance(source, LayerLogits) and source.layers == (-1,):
                    widths[key] = 0  # Logits, not token ids: input_tokens always has at least one column.
                elif isinstance(source, InputTokens):
                    widths[key] = source.history + 1
                    self._width = max(self._width, widths[key])
                else:
                    raise ValueError(f"{op.name}.{key}: use only pllm.layer_logits((-1,)) or pllm.input_tokens()")
            self._steps.append((op.function, widths))
        if not self._steps:
            raise ValueError("the Ascend sampler needs at least one @pllm.add_logits method")

    def apply(self, logits: torch.Tensor, active: Mapping[int, TokenHistory]) -> torch.Tensor:
        if not active:
            return logits
        if logits.ndim != 2 or logits.dtype != torch.float32:
            raise ValueError("expected FP32 sampler logits [rows, vocab]")
        rows = sorted(active)
        if rows[0] < 0 or rows[-1] >= logits.shape[0]:
            raise ValueError("pLLM request index outside the sampler batch")
        indices = None if len(rows) == len(logits) else torch.tensor(rows, device=logits.device, dtype=torch.long)
        base = logits if indices is None else logits.index_select(0, indices)
        tokens = None
        if self._width:
            histories = [_history(*active[row], self._width) for row in rows]
            tokens = torch.tensor(histories, device=logits.device, dtype=torch.long)
        adjusted = base
        for method, widths in self._steps:
            inputs: dict[str, torch.Tensor] = {}
            for name, width in widths.items():
                # Each method sees the original inputs even if another mutates its arguments.
                if width:
                    assert tokens is not None
                    inputs[name] = tokens[:, :width].clone()
                else:
                    inputs[name] = base.unsqueeze(1).clone()
            delta = method(**inputs)
            if (
                not isinstance(delta, torch.Tensor)
                or delta.shape != base.shape
                or delta.device != base.device
                or not delta.is_floating_point()
            ):
                raise ValueError("@pllm.add_logits must return floating [rows, vocab] on the sampler device")
            adjusted = adjusted + delta.float()
        if indices is None:
            return adjusted
        # torch_npu 2.10 on 910B3 also mutated the input of out-of-place index_copy.
        result = logits.clone()
        result.index_copy_(0, indices, adjusted)
        return result
