"""Format actionable advice from planned copies and residual dependencies.

Read explanation for the enclosing report; execution.op_contract and
execution.residual_state describe the write guarantees behind these suggestions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from pllm.contracts.semantic_graph import TaskSymbol
from pllm.contracts.write_contract import DeferCopies, WriteContract, get_op_contract
from pllm.cost_estimates import CostEstimate

if TYPE_CHECKING:
    from pllm.execution.tensor_declaration import TensorDeclaration


class EstimatedTask(Protocol):
    """The one report field needed to explain preservation costs."""

    @property
    def estimate(self) -> CostEstimate | None: ...


@dataclass(frozen=True, slots=True)
class ExplainAdvice:
    """An author action tied to measured planning sizes, with a conditional benefit."""

    target: str
    summary: str
    reason: str
    suggestion: str
    expected_benefit: str


def lookahead(binding: TensorDeclaration) -> tuple[str, ...]:
    """Exact source-to-consumer layer distance, without promising runtime overlap."""
    return tuple(
        dict.fromkeys(
            f"lookahead {source.task}: computed after layer {source.producer.source_layer}, consumed at layer "
            f"{source.producer.target_layer}; {source.producer.target_layer - source.producer.source_layer} layers of scheduling slack."
            for rewrite in binding.sites.rewrites
            for source in rewrite.results
            if source.producer is not None
        )
    )


def _sparse_advice(binding: TensorDeclaration) -> tuple[ExplainAdvice, ...]:
    """Report the synthesis decision without rediscovering authored contracts."""
    result: list[ExplainAdvice] = []
    for decision in binding.layout_decisions.values():
        target = f"{decision.resource}.{decision.field_name}"
        if decision.origin == "blocked_fallback":
            result.append(
                ExplainAdvice(
                    target,
                    "Automatic sparse storage was blocked."
                    if decision.explicit_sparse_dim is None
                    else f"The requested sparse_dim={decision.explicit_sparse_dim} uses dense storage on this backend.",
                    decision.reason,
                    "Keep reads and writes indexed along the same replicated axis and bound the number of updates.",
                    "Eligible fields preserve unchanged entries without full-field copies.",
                )
            )
        elif decision.origin == "explicit" and decision.reason.startswith("Dense fallback:"):
            dim = decision.resolved_sparse_dim
            assert dim is not None
            count = binding.logical_states[decision.resource].field(decision.field_id).shape[dim]
            result.append(
                ExplainAdvice(
                    target,
                    f"A dense operation bypassed sparse_dim={dim}; the field has {count} entries.",
                    decision.reason,
                    f"Keep reads and writes indexed along dim={dim}, using index_select, index_copy or index_put.",
                    "Indexed operations preserve unchanged entries in CPU and CUDA graph sparse pools.",
                )
            )
    return tuple(result)


def advice(binding: TensorDeclaration, costs: Mapping[str, EstimatedTask]) -> tuple[ExplainAdvice, ...]:
    """Report only actual planned pre-copies; deferred and empty copy policies stay quiet."""
    result: list[ExplainAdvice] = list(_sparse_advice(binding))
    for symbol, cost in costs.items():
        estimate = cost.estimate
        if estimate is None or not estimate.pre_copy_bytes_estimate:
            continue
        size = estimate.pre_copy_bytes_estimate
        task_symbol = TaskSymbol(symbol)
        target = ", ".join(binding.task_members.get(task_symbol, ())) or symbol
        operation = binding.operations.get(task_symbol)
        contract = None if operation is None else operation.write_contract
        if binding.overlay_math is not None and binding.overlay_math.task == task_symbol:
            contract = binding.overlay_math.write_contract
        tensor_task = binding.tensor_tasks.get(task_symbol)
        expert = None if tensor_task is None else get_op_contract(tensor_task.function)
        gate = contract.gate if contract is not None else expert.when if expert is not None else None
        reason = (
            "pLLM cannot prove that an opaque callable or partial in-place update replaces every element, "
            "so it preserves old field values."
        )
        suggestion = (
            'If every element is replaced without reading its old value, declare @pllm.op_contract(writes="overwrite"). '
            "For an accumulating update, set chunk= to the number of rows per complete update."
        )
        match gate, contract:
            case _ if gate is not None:
                reason = (
                    f"The update can be skipped by {gate!r}; this write path preserves old values for skipped calls."
                )
                suggestion = (
                    "Move unconditional full-field replacements into a separate update method; "
                    f"keep when={gate!r} on the conditional method."
                )
            case None, WriteContract(copy_policy=DeferCopies()):
                reason = (
                    "The write contract permits replacement, but this write path still borrows initialized state pages."
                )
                suggestion = (
                    "Return complete replacement tensors with @pllm.write(...), or use chunk= on an accumulating update "
                    "to give the writer separate output pages."
                )
            case _:
                pass
        result.append(
            ExplainAdvice(
                target,
                f"Up to {size:,} bytes ({size / (1 << 20):.3f} MiB) of state are copied before this task each decode step.",
                reason,
                suggestion,
                f"Once the write path supports skipping preservation, remove up to {size:,} pre-copy bytes/step "
                f"({2 * size:,} bytes of read + write traffic). Untouched fields may still need copies.",
            )
        )
    return tuple(result)
