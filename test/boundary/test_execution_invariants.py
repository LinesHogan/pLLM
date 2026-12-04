"""Execution boundaries for immutable pages, result DAGs, graph capture and teardown."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import pllm
from pllm.backends.vllm.model_sites import ModelSites
from pllm.backends.vllm.parameter_overlay import ProjectionHook
from pllm.backends.vllm.session import VllmSession
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.parameter_overlay import FieldView, ParameterOverlayOperator, ProjectionDelta
from pllm.contracts.semantic_graph import (
    MathContract,
    StateSelectionInputSource,
    TaskResourceFact,
    TaskResultInputSource,
)
from pllm.contracts.tensor_layout import TensorDType
from pllm.execution.declaration import Call, Dimensions, LayoutField, When
from pllm.execution.method_effects import causal_training_port
from pllm.execution.method_inputs import CausalModelInput, Parameter
from pllm.execution.parameter_projection import custom_operator_id
from pllm.execution.ptts.request_state import RequestStateSelection, ResourceSelection
from pllm.execution.row_task_binding import declare_parameters
from pllm.execution.step_capture import StepCapture
from pllm.execution.task_memory import producers_first
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.tensor_executor import FieldWriteExecutor, TensorExecutor
from pllm.execution.tensor_frame import TensorFrame, TensorPort, result_port
from pllm.execution.tensor_program import PooledRoots, TaskOutput, TensorBatch, autograd_loss
from pllm.execution.tensor_task import FieldWriter, TensorTask
from pllm.execution.trace import TraceEventKind, TraceSelection
from pllm.kernels.adamw import AdamWConfig
from pllm.kernels.page_copy import copy_pages
from pllm.testing import RequestIdentity, step_input
from pllm.workload import read_workload
from test.state_fixtures import multistate, refs


def page_reader(function, observe=None):
    step = step_input((RequestIdentity("a", 0, 0),))
    rows = step.rows.rows
    selected = refs(1)
    group = ResourceSelection("state", {1: None}, selected, np.array([0]))
    pool = torch.tensor([[7.0]])
    batch = TensorBatch(
        RequestStateSelection(rows, (group,)),
        PooledRoots("state", (pool,)),
        selected,
        None,
    )
    source = StateSelectionInputSource("state", HiddenPhase.DECODE)
    port = TensorPort(source, lambda data, batch: batch.roots[0][0], field=0)
    task = TensorTask(
        "read", function, {"x": port}, {"x": source}, MathContract(), ("v",), {}, resource="state", observe=observe
    )
    return task, TensorFrame(step, rows), batch, pool


@pytest.mark.parametrize("diagnostic", [False, True])
def test_mutating_a_single_page_reader(diagnostic):
    task, data, batch, pool = page_reader(lambda x: x.add_(1), Mock() if diagnostic else None)
    with pytest.raises(ValueError, match="mutates borrowed|mutated immutable"):
        TensorExecutor(task, {"read": task})(data, batch, None)
    assert pool.item() == (7 if diagnostic else 8)


def test_result_consumers_share_producer_evaluation():
    calls = Mock(side_effect=lambda x: x + 2)
    producer, data, batch, _ = page_reader(calls)
    source = TaskResultInputSource("read", "v")
    port = result_port(source)
    mixed = replace(
        producer,
        symbol="mixed",
        function=lambda x, prev: x + prev,
        sources={**producer.sources, "prev": source},
        ports={**producer.ports, "prev": port},
    )
    pure = replace(
        producer, symbol="pure", function=lambda prev: prev * 2, sources={"prev": source}, ports={"prev": port}
    )
    binding = TensorDeclaration("test", Dimensions(1, 1))
    binding.tensor_tasks.update({t.symbol: t for t in (producer, mixed, pure)})
    for task in (producer, mixed, pure):
        TensorExecutor(task, binding.tensor_tasks, reuse_results=binding.reuses_results(task))(data, batch, None)
    assert (batch.results["mixed", "v"].item(), batch.results["pure", "v"].item(), calls.call_count) == (16, 18, 1)


def test_field_writer_rejects_malformed_result_before_preparing_a_write():
    _, data, batch, pool = page_reader(lambda x: x)
    writer = FieldWriter(Call("produce", ("v",)), (FieldView(0, 0, (1,)),), "state", None)
    batch.results["produce", "v"] = torch.ones(2)
    context = Mock()
    with pytest.raises(ValueError, match="layout shape"):
        FieldWriteExecutor(writer)(data, batch, context)
    context.prepare_owned_write.assert_not_called()
    assert pool.item() == 7


def test_copy_pages_rejects_invalid_metadata_before_writing():
    indices = torch.tensor([0])
    dst = torch.zeros(2, 3)
    for src, selected in (
        (torch.zeros(2, 4), indices),
        (dst.double(), indices),
        (dst, indices[None]),
        (dst, indices[:0]),
    ):
        with pytest.raises(ValueError):
            copy_pages(src, dst, selected, indices)
    assert not dst.any()


def test_operator_ids_include_bound_configuration():
    def build(scale):
        def op(x, bias=1, *, offset=0):
            return x * scale + bias + offset

        return op

    class Adapter:
        __slots__ = ("__scale",)

        def __init__(self, scale):
            self.__scale = scale

        def __call__(self, x):
            return x * self.__scale

    op = build(2)
    initial = custom_operator_id(op)
    assert initial == custom_operator_id(build(2)) != custom_operator_id(build(3))
    op.__defaults__ = (3,)
    changed = custom_operator_id(op)
    op.__kwdefaults__ = {"offset": 2}
    assert len({initial, changed, custom_operator_id(op)}) == 3
    for bind in (lambda x: x, lambda x: x.__call__, lambda x: partial(op, offset=x(1))):
        assert (
            custom_operator_id(bind(Adapter(2)))
            == custom_operator_id(bind(Adapter(2)))
            != custom_operator_id(bind(Adapter(3)))
        )


def test_training_reads_physical_field_and_preserves_packed_precision():
    binding = TensorDeclaration("test", Dimensions(1, 1))
    state, _ = declare_parameters(
        binding,
        "s",
        (LayoutField("a", (1,), TensorDType.FLOAT16), LayoutField("b", (1,), TensorDType.FLOAT64, 64)),
        optimizer=AdamWConfig(0.1),
        carry=(LayoutField("aux", (1,)),),
    )
    assert state.fields is binding.logical_states["s"].fields
    assert (state.fields[0].dtype, state.fields[0].alignment_bytes) == (TensorDType.FLOAT64, 64)
    context = SimpleNamespace(parameter=Mock(), binding=binding, states={"s": state})
    aux = causal_training_port(Parameter("s", "aux"), context, "")
    view = binding.field_views["s", "aux"]
    root = (
        torch.tensor([3.0, 4.0]),
        torch.tensor(0),
        torch.zeros(2),
        torch.zeros(2),
        torch.tensor([9.0], requires_grad=True),
    )
    assert isinstance(view, FieldView)
    loss = autograd_loss(
        lambda data, fields: fields[0].sum() * aux.adapt(None, fields).sum(), lambda data: TaskOutput(trained_rows=1)
    )
    output = loss(None, SimpleNamespace(roots=(root,)))
    assert output.loss.item() == 63
    torch.testing.assert_close(output.gradients[0], torch.tensor([9.0, 9.0]))


def test_causal_model_rejects_custom_projection_before_binding():
    adapter = ProjectionDelta("s", (), operator=ParameterOverlayOperator.CUSTOM, custom_operator=torch.mul)
    context = SimpleNamespace(adapters={"adapter": adapter})
    with pytest.raises(ValueError, match=r"causal_model\('adapter'\).*custom projection operators"):
        causal_training_port(CausalModelInput("adapter"), context, "")


def test_shared_dag_edges_are_traversed_once():
    task, *_ = page_reader(lambda x: x)
    tasks = {}
    edges = 0

    class Edges(dict):
        def values(self):
            nonlocal edges
            edges += len(self)
            assert edges <= 40
            return super().values()

    for i in range(18):
        sources = Edges({str(j): TaskResultInputSource(str(j), "v") for j in range(max(0, i - 2), i)})
        tasks[str(i)] = replace(task, symbol=str(i), sources=sources)
    assert tuple(t.symbol for t in tasks["17"].dependencies(tasks)) == tuple(tasks)
    graph = SimpleNamespace(
        tasks=[
            SimpleNamespace(symbol=t.symbol, inputs=[SimpleNamespace(source=s) for s in dict.values(t.sources)])
            for t in tasks.values()
        ]
    )
    assert producers_first(graph, ("17", "0")) == ("0", "17")


def test_transitive_helper_uses_earliest_consumer_phase():
    class Shared(pllm.Workload):
        def base(self, x=pllm.input_tokens()):
            return x

        def helper(self, x=pllm.result("base")):
            return x

        @pllm.on(pllm.Phase.BEFORE_FORWARD)
        def early(self, x=pllm.result("helper")):
            return x

        @pllm.on(pllm.Phase.AFTER_SAMPLE)
        def late(self, x=pllm.result("helper")):
            return x

    phases = {op.name: op.phase for op in read_workload(Shared()).operations}
    assert phases["helper"] == phases["base"] == When.BEFORE_FORWARD


def test_cancel_trace_and_missing_feed_leave_no_pin():
    execution, _ = multistate()
    execution.admit(())
    execution.trace.configure(TraceSelection())
    rows = step_input(()).rows.rows
    context = execution.begin(rows)
    execution.cancel_step(context)
    kinds = [event.kind for event in execution.trace.snapshot().events if event.invocation_id == context.invocation_id]
    assert TraceEventKind.ABORT in kinds and TraceEventKind.COMMITTED not in kinds
    execution.feeds = ("feed",)
    with pytest.raises(ValueError, match="feed"):
        execution.begin(rows)
    assert not execution._active and execution.arena.usage().pinned_versions == 0


def test_side_lane_waits_for_the_input_pin_stream(monkeypatch):
    execution, implementation = multistate()
    stream = Mock(cuda_stream=1)
    input_stream = Mock(cuda_stream=2)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    execution.side_stream = stream
    execution.admit(())
    context = execution.begin(step_input(()).rows.rows, input_stream)
    pin = context.pin

    def check_side_pin(context):
        stream.wait_stream.assert_called_once_with(input_stream)
        assert context.pin.stream is stream

    implementation.update = check_side_pin
    execution.execute_task(context, replace(execution.plan.tasks[0], lane="side", read_origin="input"))
    assert implementation.context is context and context.pin is pin
    execution.cancel_step(context)


@pytest.mark.parametrize("failure", ["budget", "refill"])
def test_failed_recapture_requires_a_fresh_graph(monkeypatch, failure):
    graph = Mock()
    pool = 10 if failure == "budget" else 0
    capture = Mock(side_effect=lambda *_: (graph, None, pool))
    monkeypatch.setattr("pllm.execution.step_capture.capture_graph", capture)
    step = StepCapture(TaskResourceFact("s", 0, 8), 1, graph=Mock(), key=(1,), resident_bytes=8)
    table = torch.zeros(1)
    refill = Mock(side_effect=RuntimeError("refill") if failure == "refill" else None)
    with pytest.raises(AssertionError if failure == "budget" else RuntimeError):
        step.run(Mock(), table, table, (2,), refill)
    assert step.graph is None and step.key == () and step.resident_bytes == 0
    pool = 0
    step.run(Mock(), table, table, (1,), Mock())
    assert capture.call_count == 2
    graph.replay.assert_called_once()


@pytest.mark.parametrize("failure", ["abort_active", "retire_all", "release", None])
def test_session_close_unwinds_nested_hooks(failure):
    session = object.__new__(VllmSession)
    module = torch.nn.Identity()
    session.parameter_overlay = ProjectionHook(module)
    session.parameter_overlay.install(lambda x: x + 1)
    session.model_sites = object.__new__(ModelSites)
    session.model_sites._installed = [(module, module.forward)]
    session.model_sites._requests_of = torch.zeros(1)
    module.forward = lambda x: x + 2
    session.custom_forward = session._attention = None
    session.abort_active = Mock()
    session.retire_all = Mock()
    session.driver = Mock()
    if failure:
        (session.driver.release if failure == "release" else getattr(session, failure)).side_effect = RuntimeError(
            failure
        )
    with pytest.raises(RuntimeError) if failure else nullcontext():
        session.close()
    assert module(torch.tensor(9)).item() == 9
    session.driver.close.assert_called_once()


def fanout_ranks(count=2):
    from pllm.contracts.state_feed import FeedBinding, FeedOrder
    from pllm.execution.state_feed import FanoutFeed, Feed

    ranks = tuple(Feed.__new__(Feed) for _ in range(count))
    for rank in ranks:
        rank.closed = rank.moved = rank.ended = rank.failed = False
        rank._fields = {"v": LayoutField("v", (1,))}
        rank._binding = FeedBinding("state", FeedOrder.ORDERED, ("v",))
        rank._device = torch.device("cpu")
    return FanoutFeed(ranks)


def test_fanout_checks_every_schema_before_forward_publication(monkeypatch):
    feed = fanout_ranks()
    calls = []
    for i, rank in enumerate(feed.feeds):
        monkeypatch.setattr(rank, "_publish_validated", lambda fields, i=i: calls.append((i, fields["v"].item())))
    with feed.publish() as fields:
        fields["v"].fill_(7)
    assert calls == [(0, 7), (1, 7)]
    calls.clear()
    feed.feeds[1]._fields["v"] = LayoutField("v", (2,))
    with pytest.raises(ValueError):
        feed.publish(v=torch.ones(1))
    assert not calls and all(rank.failed for rank in feed.feeds)


def test_fanout_materializes_every_copy_before_publishing(monkeypatch):
    feed = fanout_ranks()
    calls = []
    for i, rank in enumerate(feed.feeds):
        monkeypatch.setattr(rank, "_publish_validated", lambda fields, i=i: calls.append(i))
    feed.feeds[0]._device = torch.device("meta")
    with pytest.raises(NotImplementedError):
        feed.publish(v=torch.ones(1, device="meta"))
    assert not calls and all(rank.failed for rank in feed.feeds)


@pytest.mark.parametrize("method", ["publish", "missing", "end"])
@pytest.mark.parametrize("closed", [False, True])
def test_fanout_stops_every_rank_on_closed_or_failing_peer(monkeypatch, method, closed):
    feed = fanout_ranks(3)
    calls = []

    def send(i):
        calls.append(i)
        if i == 1:
            raise RuntimeError("peer failure")

    for i, rank in enumerate(feed.feeds):
        if method == "publish":
            monkeypatch.setattr(rank, "_publish_validated", lambda fields, i=i: send(i))
        else:
            monkeypatch.setattr(rank, "_send", lambda record, i=i: send(i))
    feed.feeds[1].closed = closed
    with pytest.raises(RuntimeError, match="closed" if closed else "peer failure"):
        getattr(feed, method)(**({"v": torch.ones(1)} if method == "publish" else {}))
    assert calls == ([] if closed else [0, 1])
    assert all(rank.failed for rank in feed.feeds)


@pytest.mark.parametrize("wait", [False, True])
def test_pinned_staging_capacity_and_fifo(monkeypatch, wait):
    from pllm.execution.cuda_stream import PinnedStaging

    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory, **kw: empty(*args, **kw))
    monkeypatch.setattr(torch.cuda, "Event", lambda: Mock(query=Mock(return_value=True)))
    staging = PinnedStaging(capacity=4, slots=3, wait_if_busy=wait)
    addresses = [buf.data_ptr() for buf, _ in staging._buffers]
    with pytest.raises(ValueError, match="pinned staging size 5 exceeds reserved capacity 4"):
        staging.take(5)
    order = [addresses.index(staging.take(4).ctypes.data) for _ in range(4)]
    assert order == [0, 1, 2, 0]
    if wait:
        oldest = staging._buffers[0][1]
        for _, event in staging._buffers:
            event.query.return_value = False
        assert staging.take(4).ctypes.data == addresses[1]
        oldest.synchronize.assert_called_once()


def test_non_batchable_overlay_tiles_cache_only_declared_capacities():
    from pllm.contracts.write_contract import WriteContract
    from pllm.execution.overlay_batch import OverlayBatch

    math = SimpleNamespace(
        chunk=SimpleNamespace(chunk=2),
        operator=ParameterOverlayOperator.DENSE_ADD,
        buffers=("w",),
        write_contract=WriteContract(),
    )
    batch = OverlayBatch(math)
    pools = (torch.ones(1, 2, 2),)

    def tile(rows):
        values = torch.ones(rows, 2)
        operand = SimpleNamespace(hidden=values, desired=values, embedding=values, prompt_end=torch.tensor(False))
        return batch.tile(0, False, rows, pools, operand, 1, {})

    for rows in batch.capacities():
        assert tile(rows) is tile(rows)
    largest = max(batch.capacities())
    for rows in range(largest + 1, largest + 21):
        assert not tile(rows).batchable
    assert len(batch.tiles) == len(batch.capacities())
