"""Expert contracts, conservative discovery and byte-accurate author advice on CPU."""

from __future__ import annotations

# Unit tests intentionally inspect internal lowering and report builders.
# pyright: reportPrivateUsage=false
import inspect
import json
import pickle
from collections.abc import Callable
from dataclasses import FrozenInstanceError, asdict, replace
from functools import partial, wraps
from io import BytesIO
from types import SimpleNamespace
from typing import Any, TypeVar, cast

import cloudpickle
import pytest
import torch

import pllm
from pllm.backends.vllm.model_shape import ModelShape
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.parameter_overlay import FieldView, ParameterOverlayOperator, Projection, ProjectionShape
from pllm.contracts.semantic_graph import (
    ImplementationId,
    MathContract,
    StateEffectKind,
    StateResource,
    StateScope,
    TaskSymbol,
)
from pllm.contracts.tensor_layout import LayoutFieldId, TensorDType
from pllm.contracts.visibility import VisibilitySource
from pllm.contracts.write_contract import (
    IN_PLACE,
    INDEXED_SPARSE,
    OVERWRITE,
    CopyAll,
    CopyOnly,
    CopyPolicy,
    DeferCopies,
    OpContract,
    WriteContract,
    authored_write_contract,
    get_op_contract,
)
from pllm.cost_estimates import CostEstimate, _pre_copy_bytes
from pllm.execution.compile_facts import BackendCompileFacts
from pllm.execution.declaration import Dimensions, LayoutField, When
from pllm.execution.overlay_task import OverlayTransition
from pllm.execution.ptts.page_bundle import DeferredCopies
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.tensor_frame import TensorFrame, UpdateOutput
from pllm.execution.tensor_program import TaskOutput, TensorBatch, TensorOperation
from pllm.execution.tensor_task import TensorTask
from pllm.explanation import ExplainAdvice, ExplainResult, KernelEstimate, TaskCost, _advice

T = TypeVar("T")


def _round_trip(value: T) -> T:
    stream = BytesIO()
    cloudpickle.Pickler(stream).dump(value)
    return pickle.loads(stream.getvalue())


@pllm.op_contract(writes="overwrite")
def _plain(value: int, /, increment: int = 2, *, scale: int = 1) -> int:
    """An ordinary Python function."""
    return (value + increment) * scale


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"writes": "overwite"}, "writes modes"),
        ({"writes": {}}, "non-empty"),
        ({"writes": {"field": "unknown"}}, "writes modes"),
        ({"writes": {4: "overwrite"}}, "field names"),
        ({"writes": {"": "overwrite"}}, "field names"),
        ({"writes": ["overwrite"]}, "writes must"),
        ({"writes": "indexed", "dim": True}, "dim"),
        ({"writes": "indexed", "dim": 1.5}, "dim"),
        ({"writes": "indexed", "max_writes": -1}, "max_writes"),
        ({"writes": "indexed", "max_writes": True}, "max_writes"),
        ({"writes": "indexed", "max_writes": 1.5}, "max_writes"),
        ({"writes": "overwrite", "max_writes": 3}, "require writes='indexed'"),
        ({"writes": "in_place", "dim": 1}, "require writes='indexed'"),
        ({"writes": "overwrite", "when": ""}, "when"),
        ({"writes": "overwrite", "when": "gate()"}, "when"),
        ({"writes": "overwrite", "when": True}, "when"),
    ],
)
def test_invalid_contract_is_rejected_eagerly(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        pllm.op_contract(**kwargs)


def test_identity_signature_behavior_and_serialization() -> None:
    assert _plain(3, scale=2) == 10
    assert _plain.__name__ == "_plain" and _plain.__doc__ == "An ordinary Python function."
    assert tuple(inspect.signature(_plain).parameters) == ("value", "increment", "scale")
    assert inspect.signature(_plain).parameters["value"].kind is inspect.Parameter.POSITIONAL_ONLY
    assert pickle.loads(pickle.dumps(_plain)) is _plain
    assert _round_trip(_plain)(3, scale=2) == 10
    contract = get_op_contract(partial(_plain, 3))
    assert contract == OpContract("overwrite")
    with pytest.raises(FrozenInstanceError):
        setattr(contract, "when", "changed")
    with pytest.raises(ValueError, match="already declared"):
        pllm.op_contract(writes="overwrite")(_plain)

    def local(value: int = 4) -> int:
        return value + 1

    signature = inspect.signature(local)
    assert pllm.op_contract(writes="in_place")(local) is local
    restored = _round_trip(local)
    assert restored() == 5 and inspect.signature(restored) == signature
    assert get_op_contract(restored) == OpContract("in_place")


class _LockedCallable:
    __slots__ = ()

    def __call__(self, value: int, *, scale: int = 2) -> int:
        return value * scale


def test_fallback_wrapper_and_custom_op() -> None:
    original = _LockedCallable()
    wrapped = pllm.op_contract(writes="overwrite")(original)
    assert wrapped is not original and wrapped(4) == 8
    assert inspect.signature(wrapped) == inspect.signature(original)
    restored = _round_trip(wrapped)
    assert restored(3, scale=3) == 9
    assert get_op_contract(restored) == OpContract("overwrite")

    @torch.library.custom_op("pllm_contract_test::identity_copy", mutates_args=())
    def custom(value: torch.Tensor) -> torch.Tensor:
        return value.clone()

    signature = inspect.signature(custom)
    decorated = pllm.op_contract(writes="overwrite")(cast(Callable[[torch.Tensor], torch.Tensor], custom))
    assert decorated is custom and inspect.signature(decorated) == signature
    assert torch.equal(decorated(torch.tensor([1, 2])), torch.tensor([1, 2]))
    assert get_op_contract(decorated) == OpContract("overwrite")


@pllm.op_contract(writes={"weight": "indexed"}, when="gate", dim=-1, max_writes=3)
def _helper(weight: torch.Tensor, gate: bool) -> torch.Tensor:
    return weight if gate else weight.clone()


def test_direct_indexed_contract_preserves_gate_when_remapped() -> None:
    contract = authored_write_contract(_helper, {"weight": 4}, resource="state")
    assert contract is not None and contract.mode(4) == INDEXED_SPARSE(-1, 3)
    assert contract.resource == "state" and contract.remap(str).gate == "gate"


class _Methods(pllm.Workload):
    @pllm.op_contract(writes="overwrite")
    def direct(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.clone()


def test_methods_partials_and_wrapped_callables() -> None:
    owner = _Methods()
    assert get_op_contract(owner.direct) == OpContract("overwrite")
    assert get_op_contract(partial(owner.direct)) == OpContract("overwrite")

    @wraps(owner.direct)
    def wrapped(weight: torch.Tensor) -> torch.Tensor:
        return owner.direct(weight)

    assert get_op_contract(wrapped) == OpContract("overwrite")


def test_per_field_snapshot_aliases_and_typos() -> None:
    modes: dict[str, Any] = {"weight": "overwrite", "cache": "indexed"}
    contract = OpContract(modes, "gate", 1, 7)
    modes["weight"] = "in_place"
    assert hash(contract) == hash(_round_trip(contract))
    bound = contract.bind({"weight": 0, "cache": 1, "untouched": 2}, resource="state")
    assert bound.fields == ((0, OVERWRITE), (1, INDEXED_SPARSE(1, 7)), (2, IN_PLACE))
    assert bound.resource == "state" and bound.gate == "gate"
    assert bound.copy_policy == CopyAll()
    with pytest.raises(ValueError, match="unknown fields: cache"):
        contract.bind({"weight": 0})
    with pytest.raises(ValueError, match="conflicting"):
        OpContract({"a": "in_place", "b": "overwrite"}).bind({"a": 0, "b": 0})


def _overlay(function: Callable[..., UpdateOutput]) -> OverlayTransition:
    return OverlayTransition(
        ("weight", "cache"),
        (ProjectionShape(Projection("down_proj", 0), 2, 2), ProjectionShape(Projection("down_proj", 1), 2, 2)),
        (HiddenPhase.DECODE,),
        lambda x, values: x,
        function,
        {"weight": "weight", "cache": "cache"},
        VisibilitySource.post_sampler(0),
        TaskSymbol("update"),
        ParameterOverlayOperator.DENSE_ADD,
        StateResource("state"),
        {},
    )


def test_overlay_contract_derivation_and_safe_execution_policy() -> None:
    @pllm.op_contract(writes={"weight": "overwrite", "cache": "indexed"}, when="gate", max_writes=2)
    def update(**values: torch.Tensor) -> UpdateOutput:
        raise AssertionError("contract discovery must not execute the callable")

    overlay = _overlay(update)
    contract = overlay.write_contract
    assert contract.fields == ((0, OVERWRITE), (1, INDEXED_SPARSE(0, 2)), (2, OVERWRITE), (3, INDEXED_SPARSE(0, 2)))
    assert contract.gate == "gate"

    def opaque(**values: torch.Tensor) -> UpdateOutput:
        return update(**values)

    assert _overlay(opaque).write_contract.mode(0) == IN_PLACE
    binding = TensorDeclaration("generic", Dimensions(2, 4))
    binding.overlay_math = overlay
    binding.operations[overlay.task] = _operation()
    operation = binding._operation(overlay.task, False, {})
    assert operation.write_contract == contract
    assert operation.copy_policy == CopyOnly(tuple(LayoutFieldId(i) for i in range(4)))

    @pllm.op_contract(writes="overwrite")
    def overwrite(**values: torch.Tensor) -> UpdateOutput:
        raise AssertionError("not executed")

    binding.overlay_math = _overlay(overwrite)
    assert binding._operation(overlay.task, False, {}).copy_policy == DeferCopies()


def test_overlay_split_slots_preserve_skipped_fields() -> None:
    @pllm.op_contract(writes="overwrite")
    def overwrite(**values: torch.Tensor) -> UpdateOutput:
        raise AssertionError("not executed")

    overlay = _overlay(overwrite)
    pools = tuple(torch.tensor([[3.0, 4.0], [-99.0, -99.0]]) for _ in range(4))
    deferred = DeferredCopies({"state": 0}, {("state", i): {1: 0} for i in range(4)})

    def field_slots(i: int) -> tuple[torch.Tensor, tuple[int, ...]]:
        return pools[i], (1,)

    batch = cast(
        TensorBatch, SimpleNamespace(roots=(), field_slots=field_slots, read_field_slots=field_slots, deferred=deferred)
    )
    skipped = overlay.private_values(0, (0,), batch, writing=False)[0]
    assert torch.equal(skipped["weight"], pools[0][0])
    written = overlay.private_values(1, (0,), batch, writing=True)[0]
    written["weight"].fill_(7)
    written["cache"].fill_(8)
    assert deferred.fields["state", 0][1] == 0
    assert deferred.fields["state", 2][1] == 1
    assert torch.equal(pools[2][0], torch.tensor([3.0, 4.0]))
    assert torch.equal(pools[2][1], torch.tensor([7.0, 7.0]))

    def fill(copies: list[Any]) -> None:
        for _, field, sources, destinations in copies:
            pool = pools[int(field)]
            for source, destination in zip(sources.tolist(), destinations.tolist(), strict=True):
                pool[int(destination)].copy_(pool[int(source)])

    deferred.materialize(fill)
    assert torch.equal(pools[0][1], pools[0][0])
    assert torch.equal(pools[1][1], pools[1][0])
    assert torch.equal(pools[2][1], torch.tensor([7.0, 7.0]))
    assert torch.equal(pools[3][1], torch.tensor([8.0, 8.0]))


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


def test_native_callable_and_tensor_task_derivation() -> None:
    binding, _, _ = _planning()
    state = binding.state("other", (LayoutField("weight", (2,)),))
    binding.field_views["other", "weight"] = FieldView(LayoutFieldId(0), 0, (2,))

    @pllm.op_contract(writes="overwrite", when="gate")
    def native(data: TensorFrame, batch: TensorBatch) -> TaskOutput:
        return TaskOutput()

    call = binding.compute(
        "native", inputs={}, when=When.AFTER_SAMPLE, changes=state, effect=StateEffectKind.TRANSITION, function=native
    )
    operation = binding.operations[call.symbol]
    assert operation.write_contract == WriteContract(((0, OVERWRITE),), "other", "gate")
    assert operation.copy_policy == CopyOnly((LayoutFieldId(0),))

    def unannotated(data: TensorFrame, batch: TensorBatch) -> TaskOutput:
        return TaskOutput()

    plain = binding.compute(
        "plain",
        inputs={},
        when=When.AFTER_SAMPLE,
        changes=state,
        effect=StateEffectKind.TRANSITION,
        function=unannotated,
    )
    assert binding.operations[plain.symbol].write_contract is None
    assert binding.operations[plain.symbol].copy_policy == CopyAll()

    @pllm.op_contract(writes="indexed", max_writes=1, when="gate")
    def tensor(**values: torch.Tensor) -> torch.Tensor:
        return values["weight"]

    task = TensorTask(call.symbol, tensor, {}, {}, MathContract(), (), {}, resource=state.declaration.resource)
    operation = binding._tensor_operation(task, {task.symbol: task}, None, {}, None)
    assert operation.write_contract == WriteContract(((0, INDEXED_SPARSE(0, 1)),), "other", "gate")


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
        assert '@pllm.op_contract(writes="overwrite")' in advice[0].suggestion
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


def test_advice_explains_gated_and_borrowed_root_fallbacks() -> None:
    binding, facts, symbol = _planning()
    copied, _ = _pre_copy_bytes(binding, facts, symbol, _operation())
    costs = {str(symbol): _cost(CostEstimate(3, pre_copy_bytes_estimate=copied))}
    contract = WriteContract(((0, OVERWRITE), (1, OVERWRITE)), "state", "gate")
    binding.operations[symbol] = _operation(
        write_contract=contract, copy_policy=CopyOnly((LayoutFieldId(0), LayoutFieldId(1)))
    )
    gated = _advice(binding, costs)[0]
    assert "skipped by 'gate'" in gated.reason
    assert "when='gate'" in gated.suggestion
    binding.operations[symbol] = replace(binding.operations[symbol], write_contract=replace(contract, gate=None))
    borrowed = _advice(binding, costs)[0]
    assert "borrows initialized state pages" in borrowed.reason
    assert "@pllm.write(...)" in borrowed.suggestion


def test_tensor_task_advice_uses_resolved_overwrite_contract() -> None:
    binding, _, symbol = _planning()
    resource = StateResource("state")
    binding.field_views[resource, "weight"] = FieldView(LayoutFieldId(0), 0, (256, 1024))

    @pllm.op_contract(writes="overwrite")
    def tensor(**values: torch.Tensor) -> torch.Tensor:
        return values["weight"]

    task = TensorTask(symbol, tensor, {}, {}, MathContract(), (), {}, resource=resource)
    binding.tensor_tasks[symbol] = task
    from pllm.execution.storage_policy import analyze_field_accesses

    _, policies = analyze_field_accesses(binding, ())
    binding.task_write_policies.update(policies)
    contract, copies = binding.task_write_policies[symbol]
    assert contract is not None and contract.copy_policy == DeferCopies()
    assert copies == CopyAll()
    (advice,) = _advice(binding, {str(symbol): _cost(CostEstimate(1, pre_copy_bytes_estimate=1 << 20))})
    assert "borrows initialized state pages" in advice.reason


def test_author_namespace_keeps_testing_and_reflection_helpers_scoped() -> None:
    from pllm import testing, usage
    from pllm.execution.residual_state import check_chunk_rule_equivalence

    assert testing.check_chunk_rule_equivalence is check_chunk_rule_equivalence
    assert "check_chunk_rule_equivalence" in testing.__all__
    for name in ("OpContract", "get_op_contract", "check_chunk_rule_equivalence"):
        assert not hasattr(pllm, name)
        assert name not in pllm.__all__
        assert name not in usage.__all__
    assert "op_contract" in pllm.__all__
