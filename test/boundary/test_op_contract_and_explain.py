"""Preservation traffic estimates and author-facing advice on CPU."""

from __future__ import annotations

# Unit tests intentionally inspect internal lowering and report builders.
# pyright: reportPrivateUsage=false
import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from pllm.backends.vllm.model_shape import ModelShape
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.semantic_graph import (
    ImplementationId,
    StateEffectKind,
    StateResource,
    StateScope,
    TaskSymbol,
)
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType
from pllm.contracts.write_contract import (
    OVERWRITE,
    CopyAll,
    CopyOnly,
    CopyPolicy,
    DeferCopies,
    WriteContract,
)
from pllm.cost_estimates import CostEstimate, _pre_copy_bytes
from pllm.execution.compile_facts import BackendCompileFacts
from pllm.execution.declaration import Dimensions, LayoutField, When
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.tensor_program import TaskOutput, TensorOperation
from pllm.execution.tensor_task import TensorTask
from pllm.explanation import ExplainAdvice, ExplainResult, KernelEstimate, TaskCost, _advice


def _operation(**kwargs: Any) -> TensorOperation:
    return TensorOperation(
        ImplementationId("test"),
        lambda data, batch, context: TaskOutput(),
        lambda data, batch: TaskOutput(),
        mode="transition",
        resource=StateResource("state"),
        **kwargs,
    )


def _planning(scope: StateScope = StateScope.REQUEST) -> tuple[TensorDeclaration, BackendCompileFacts, TaskSymbol]:
    binding = TensorDeclaration("generic", Dimensions(2, 4))
    state = binding.state(
        "state",
        (
            LayoutField("weight", (256, 1024), TensorDType.FLOAT32),
            LayoutField("counter", (3,), TensorDType.INT64, alignment=64),
        ),
        scope=scope,
    )
    call = binding.compute(
        "update", inputs={}, when=When.AFTER_SAMPLE, changes=state, effect=StateEffectKind.TRANSITION
    )
    binding.task_members[call.symbol] = ("update_state",)
    facts = cast(BackendCompileFacts, SimpleNamespace(max_admitted_lineages=3))
    from pllm.execution.storage_policy import synthesize_physical_layouts

    binding.finalize_layouts(*synthesize_physical_layouts(binding.logical_states, {}))
    return binding, facts, call.symbol


@pytest.mark.parametrize("copies", [DeferCopies(), CopyOnly(()), CopyAll(), CopyOnly((LayoutFieldId(1),))])
@pytest.mark.parametrize("scope", [StateScope.REQUEST, StateScope.INSTANCE])
def test_byte_accounting_and_quiet_fast_paths(copies: CopyPolicy, scope: StateScope) -> None:
    binding, facts, symbol = _planning(scope)
    roots = 3 if scope is StateScope.REQUEST else 1
    total = roots * ((1 << 20) + 24)
    expected = total if isinstance(copies, CopyAll) else 24 * roots if copies == CopyOnly((LayoutFieldId(1),)) else 0
    copied, saved = _pre_copy_bytes(binding, facts, symbol, _operation(copy_policy=copies))
    assert (copied, saved) == (expected, total - expected)
    costs = {
        str(symbol): _cost(CostEstimate(roots, pre_copy_bytes_estimate=copied, avoided_pre_copy_bytes_estimate=saved))
    }
    advice = _advice(binding, costs)
    assert len(advice) == int(copied > 0)
    if advice:
        assert advice[0].target == "update_state"
        assert f"{copied:,} bytes" in advice[0].summary
        assert f"{2 * copied:,} bytes" in advice[0].expected_benefit
        assert "@pllm.write(...)" in advice[0].suggestion
        assert "opaque callable" in advice[0].reason
        assert not any(word in str(advice[0]) for word in ("LCDG", "SCEV", "DeferredCopies"))


def test_contract_copy_savings_and_prefill() -> None:
    binding, facts, symbol = _planning()
    contract = WriteContract(((0, OVERWRITE), (1, OVERWRITE)), "state")
    operation = _operation(write_contract=contract, copy_policy=contract.copy_policy)
    assert _pre_copy_bytes(binding, facts, symbol, operation) == (0, 3 * ((1 << 20) + 24))
    binding.tensor_tasks[symbol] = cast(TensorTask, SimpleNamespace(phase=HiddenPhase.PREFILL))
    assert _pre_copy_bytes(binding, facts, symbol, _operation()) == (0, 0)


def _cost(estimate: CostEstimate) -> TaskCost:
    return TaskCost("update", "token.commit", "main", False, ("state",), "input", 0, 0, 0, estimate)


def _report(advice: tuple[ExplainAdvice, ...] = ()) -> ExplainResult:
    return ExplainResult(
        model=ModelShape("GenericDecoder", 8, 2, 16, 16, ()),
        dtype="float32",
        tensor_parallel_size=1,
        eager_reason="",
        members=(),
        framework_tasks=(),
        states=(),
        anchors=(),
        taps=(),
        peak_memory_bytes=0,
        memory_label="planned",
        overlap_threshold_bytes=None,
        inline_peak_memory_bytes=0,
        budget_errors=(),
        preemption="keep",
        recompute_rejection=None,
        workload_host_syncs=0,
        exports=(),
        escape_hatches=(),
        limitations=(),
        custom_ops=(),
        attention=(),
        kv_capacity=(),
        kernels=KernelEstimate(),
        flops_per_token_estimate=None,
        advice=advice,
    )


def test_explain_rendering_and_json_serialization() -> None:
    assert "advice" not in str(_report())
    assert asdict(_report())["advice"] == ()
    binding, facts, symbol = _planning()
    copied, _ = _pre_copy_bytes(binding, facts, symbol, _operation())
    advice = _advice(binding, {str(symbol): _cost(CostEstimate(3, pre_copy_bytes_estimate=copied))})
    report = _report(advice)
    rendered = str(report)
    for label in ("Summary:", "Why:", "Suggestion:", "Expected benefit:"):
        assert label in rendered
    assert "3,145,800 bytes (3.000 MiB)" in rendered
    assert json.loads(json.dumps(asdict(report)))["advice"][0]["target"] == "update_state"
    assert replace(report, advice=()).advice == ()


def test_advice_explains_borrowed_root_fallback() -> None:
    binding, facts, symbol = _planning()
    copied, _ = _pre_copy_bytes(binding, facts, symbol, _operation())
    costs = {str(symbol): _cost(CostEstimate(3, pre_copy_bytes_estimate=copied))}
    contract = WriteContract(((0, OVERWRITE), (1, OVERWRITE)), "state")
    binding.operations[symbol] = _operation(
        write_contract=contract, copy_policy=CopyOnly((LayoutFieldId(0), LayoutFieldId(1)))
    )
    borrowed = _advice(binding, costs)[0]
    assert "borrows initialized state pages" in borrowed.reason
    assert "@pllm.write(...)" in borrowed.suggestion
