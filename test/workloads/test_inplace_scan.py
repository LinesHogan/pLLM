"""The production In-Place TTT overlay runs a bound region scan with page publication.

Its outputs match an independent serial PyTorch recurrence on CPU and CUDA, and
the measured region-tuning policy is signed into the backend facts.
"""

import time
import warnings
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import TorchDispatchMode

import pllm
from pllm.contracts.codec import decode_boundary, encode_boundary
from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.parameter_overlay import (
    Projection,
    ProjectionOperands,
)
from pllm.contracts.tensor_policy import TensorPolicy
from pllm.execution.compile_facts import BackendCompileFacts
from pllm.execution.overlay_batch import DecodeOverlay
from pllm.execution.overlay_task import ChunkUpdate, ProgramOverlay
from pllm.execution.ptts.slot_pools import TailBounds
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.scan import ScanContext, ScanTemplate, prepare_scan
from pllm.execution.scan_analysis import analyze
from pllm.execution.scan_execution import PreparedScan
from pllm.execution.torch_private import (
    MemoryTrace,
    tensor_has_overlap,
)
from pllm.kernels.page_copy import copy_pages
from pllm.testing import RequestIdentity, backend_facts
from pllm.workloads.gated_delta import GatedDeltaConfig, GatedDeltaWorkload
from test.dense_update import SCAN_TARGET, DenseUpdate, DenseUpdateConfig, scan_facts
from test.state_fixtures import CPUStaging
from test.workloads.test_inplace_ttt import projection_input


def _increment_carry(w, x):
    return w.add_(1), x + w


def _chunk_inputs(carry, rows, tail, *, length=None, **invariants):
    return {
        "w": carry,
        "x": rows,
        "_pending_rows_x": tail,
        "_pending_length": torch.tensor(0) if length is None else length,
        **invariants,
    }


class _CarryCopies(TorchDispatchMode):
    def __init__(self, carry_pool):
        super().__init__()
        self.storage = carry_pool.untyped_storage()
        self.pre_copies = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.copy_.default:
            dst, src = args[:2]
            if dst.shape == src.shape == (5, 7) and dst.untyped_storage() == src.untyped_storage() == self.storage:
                self.pre_copies += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("numerics", (False, True))
def test_bound_scan_matches_original_chunk_math_bitwise(device, numerics):
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    workload = DenseUpdate(DenseUpdateConfig((SCAN_TARGET,), chunk_size=3, learning_rate=0.017, tokens="all"))
    facts = scan_facts(device, dtype)
    facts = replace(facts, timeline=replace(facts.timeline, tensor_policy=TensorPolicy(numerics)))
    execution = workload.compile_backend(facts).execution
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    identity = RequestIdentity("region", 0, 0)
    (ref,) = execution.admit((identity,), stream)
    delta, input_tail, target_tail, length = (torch.zeros_like(t) for t in execution.snapshot(ref, stream))
    pending = 0
    generator = torch.Generator(device=device).manual_seed(127)
    # A transposed (non-contiguous) base weight, as vLLM linear layers store it.
    base = torch.randn((7, 5), dtype=dtype, device=device, generator=generator).T
    # Partial, full and multi-chunk prefill, then decode rows.
    for rows, phase in (
        (1, HiddenPhase.PREFILL),
        (7, HiddenPhase.PREFILL),
        (2, HiddenPhase.DECODE),
        (1, HiddenPhase.DECODE),
    ):
        hidden = torch.randn(rows, 7, dtype=dtype, device=device, generator=generator)
        desired = torch.randn(rows, 5, dtype=dtype, device=device, generator=generator)
        inputs = torch.cat((input_tail[:pending], hidden))
        targets = torch.cat((target_tail[:pending], desired))
        chunk = workload.config.chunk_size
        trained = len(inputs) // chunk * chunk
        outputs = []
        for start in range(0, len(inputs), chunk):
            x, y = inputs[start : start + chunk], targets[start : start + chunk]
            # The authored GEMM always sees a full chunk, including the zero-padded tail.
            padded = torch.nn.functional.pad(x, (0, 0, 0, chunk - len(x)))
            outputs.append((padded @ delta.to(x.dtype).T)[: len(x)])
            if len(x) == chunk:
                delta = delta + (workload.config.learning_rate * (y.T @ x)).to(delta)
        expected = torch.cat(outputs)[pending:]
        pending = len(inputs) - trained
        input_tail.zero_()[:pending].copy_(inputs[trained:])
        target_tail.zero_()[:pending].copy_(targets[trained:])
        length.fill_(pending)
        operand = ProjectionOperands(
            identity,
            SCAN_TARGET,
            phase,
            hidden,
            desired,
            base,
            hidden.new_full((), False, dtype=torch.bool),
            embedding=hidden.new_empty((0, 0)),
        )
        arena = execution.arena
        pin = arena.pin_exact(StateRefs.of((ref,)), stream)
        before = arena.snapshot(pin, ref)
        pool = arena.field_pool(arena.ref_resource(pin.refs), 0)
        with (
            _CarryCopies(pool) as carry_copies,
            patch.object(arena, "fill_versions", wraps=arena.fill_versions) as fill,
        ):
            (result,) = execution.step(projection_input((operand,)), stream=stream).entries
        assert carry_copies.pre_copies == 0
        assert not any(copies for (copies,), _ in fill.call_args_list)
        torch.testing.assert_close(arena.snapshot(pin, ref), before, rtol=0, atol=0)
        arena.wait_release(arena.release_pin(pin))
        got = result.targets[0].update
        tolerance = {"rtol": 0.02, "atol": 0.001} if numerics else {"rtol": 0, "atol": 0}
        torch.testing.assert_close(got.output, expected, **tolerance)
        assert (got.changed, got.update_count, got.trained_rows, got.metrics) == (
            trained > 0,
            trained // chunk,
            trained,
            {"tail_rows": pending},
        )
        assert result.before_ref == ref and result.after_ref.version_id == ref.version_id + 1
        ref = result.after_ref
        for a, b in zip(execution.snapshot(ref, stream), (delta, input_tail, target_tail, length), strict=True):
            torch.testing.assert_close(a, b, **tolerance)
    execution.retire((identity,))
    assert execution.arena.active_states == 0


def test_production_tuning_policy_is_signed_into_worker_facts():
    workload = DenseUpdate(DenseUpdateConfig((SCAN_TARGET,), chunk_size=3))
    options = pllm.ExecutionOptions(
        allow_numerical_transforms=False, tuning="measured", execution_peak_budget_bytes=1 << 20
    )
    facts, _ = workload.specialize(scan_facts(torch.device("cpu"), torch.float32), options)
    policy = TensorPolicy(False, "measured")
    assert facts.timeline.tensor_policy == policy
    # The policy crosses the process boundary inside the facts the worker binds with.
    facts = decode_boundary(encode_boundary(facts), BackendCompileFacts)
    declaration = workload.build(facts)
    attachment = workload.plan_backend(facts, declaration)
    rng = torch.get_rng_state().clone()
    workload.bind_backend(facts, attachment, declaration)
    assert torch.equal(rng, torch.get_rng_state())  # measurement does not consume the global RNG
    assert attachment.plan.timeline.tensor_policy == policy


def test_scan_matches_the_serial_loop_including_carry_views(device):

    def step(carry, x):
        # Views of the carry are rematerialized inside the cell that consumes them.
        view = carry.view_as(carry).reshape(1, -1).permute(1, 0).transpose(0, 1).expand(2, -1)[1]
        return carry + view + x.sum(0), x + carry

    for rows in (0, 1, 6):
        carry, over = torch.zeros(7, device=device), torch.ones(rows, 7, device=device)
        expected, outputs = carry, []
        for start in range(0, rows, 3):
            expected, output = step(expected, over[start : start + 3])
            outputs.append(output)
        actual = pllm.scan(step, carry=carry, over=(over,), chunk=3)
        torch.testing.assert_close(actual, (expected, tuple(outputs)), rtol=0, atol=0)

    if device.type == "cpu":
        return
    generator = torch.Generator(device=device).manual_seed(315)
    carry = torch.randn(11, 13, device=device, generator=generator) * 0.01
    x = torch.randn(20, 13, device=device, generator=generator)
    y = torch.randn(20, 11, device=device, generator=generator)
    workload = DenseUpdate(DenseUpdateConfig((SCAN_TARGET,), chunk_size=4, learning_rate=0.013))

    for kind in ("additive", "nonlinear", "bilinear", "downcast", "random", "alpha"):

        def transition(state, inputs, targets):
            result, output = workload.step(state, inputs, targets)
            if kind == "nonlinear":
                result = result.tanh()
            elif kind == "bilinear":
                result = result * state
            elif kind == "downcast":
                result = result.to(torch.bfloat16).float()
            elif kind == "random":
                result = result + torch.rand_like(result)
            elif kind == "alpha":
                result = torch.add(state, result - state, alpha=2)
            return result, output

        with FakeTensorMode():
            samples = tuple(torch.empty(shape, device=device) for shape in ((11, 13), (4, 13), (4, 11)))
            classification = analyze(transition, tuple((t.shape, t.stride(), t.dtype, t.device) for t in samples))
        if kind in ("nonlinear", "bilinear", "downcast", "random"):
            assert classification is None
        else:
            assert classification is not None and classification.kind == "additive"
        reference, outputs = carry, []
        rng = torch.cuda.get_rng_state()
        for xx, yy in zip(x.split(4), y.split(4), strict=True):
            reference, output = transition(reference, xx, yy)
            outputs.append(output)
        for numerics in (False, True) if kind == "additive" else (True,):
            torch.cuda.set_rng_state(rng)
            context = ScanContext(TensorPolicy(numerics), 20, torch.device(device))
            with warnings.catch_warnings(record=True) as reported:
                actual = context.bind(pllm.scan)(transition, carry=carry, over=(x, y), chunk=4)
            tolerance = {"rtol": 1e-5, "atol": 1e-6} if numerics else {"rtol": 0, "atol": 0}
            torch.testing.assert_close(actual, (reference, tuple(outputs)), **tolerance)
            if kind not in ("additive", "alpha") or not numerics:
                assert not any("additive scan" in str(item.message) for item in reported)
    # Alias guards are checked on each invocation, not inferred from fake samples.
    alias_y = x[:, :11]
    reference, outputs = carry, []
    for xx, yy in zip(x.split(4), alias_y.split(4), strict=True):
        reference, output = workload.step(reference, xx, yy)
        outputs.append(output)
    actual = pllm.scan(workload.step, carry=carry, over=(x, alias_y), chunk=4)
    torch.testing.assert_close(actual, (reference, tuple(outputs)), rtol=0, atol=0)
    # Prime bounded buckets with real C, then vary C within them without any
    # warm export. The measured policy must not specialize on every count.
    x, y = torch.cat((x, x[:12])), torch.cat((y, y[:12]))
    context = ScanContext(TensorPolicy(True, tuning="measured"), 32, torch.device(device))
    run = context.bind(pllm.scan)
    run(workload.step, carry=carry, over=(x[:20], y[:20]), chunk=4)
    with (
        patch("pllm.execution.scan.analyze", side_effect=AssertionError("warm C caused a trace")),
        patch.object(ScanTemplate, "prepare_plan", side_effect=AssertionError("warm C caused plan preparation")),
    ):
        for count in (0, 6, 5, 8, 7):
            expected, outputs = carry, []
            for xx, yy in zip(x[: 4 * count].split(4), y[: 4 * count].split(4), strict=True):
                if not len(xx):
                    continue
                expected, output = workload.step(expected, xx, yy)
                outputs.append(output)
            actual = run(workload.step, carry=carry, over=(x[: 4 * count], y[: 4 * count]), chunk=4)
            torch.testing.assert_close(actual, (expected, tuple(outputs)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("numerics", (False, True))
@pytest.mark.gpu
def test_counted_gated_tail_keeps_inactive_chunks_and_never_reads_device_counts(numerics):
    """An independent chunk oracle covers C=0, carried tails and inactive capacity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from pllm.kernels.head_overlay import head_correction

    target = Projection("q_proj", 0)
    workload = GatedDeltaWorkload(GatedDeltaConfig((target,), head_width=4, chunk_size=4))
    context = ScanContext(TensorPolicy(numerics), 32, torch.device("cuda:0"), 64 << 20)
    run = context.bind(ChunkUpdate(workload.step, 4, ("state", "hidden")))
    generator = torch.Generator(device="cuda").manual_seed(512)
    weights = torch.randn(2, 4, 4, device="cuda", generator=generator) * 0.1
    tail = torch.zeros(3, 8, device="cuda")
    length = torch.zeros((), dtype=torch.int64, device="cuda")
    state, retained = weights.clone(), tail[:0].clone()
    for count in (1, 1, 9, 2, 17, 3):
        hidden = torch.randn(count, 8, device="cuda", generator=generator)
        joined = torch.cat((retained, hidden))
        complete = len(joined) // 4 * 4
        expected = []
        for start in range(0, complete, 4):
            x = joined[start : start + 4].view(4, 2, 4).transpose(0, 1)
            k = torch.nn.functional.normalize(x, dim=-1)
            expected.append((x @ state.transpose(1, 2)).transpose(0, 1).reshape(4, 8))
            decayed = state * workload.config.alpha
            error = k @ decayed.transpose(1, 2) - x
            state = decayed - workload.config.beta / 4 * (error.transpose(1, 2) @ k)
        retained = joined[complete:]
        expected.append(head_correction(retained, state))
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("device count read")):
            result = run(state=weights, hidden=hidden, _pending_rows_hidden=tail, _pending_length=length)
        torch.testing.assert_close(result.output, torch.cat(expected)[-count:], rtol=2e-5, atol=1e-6)
        torch.testing.assert_close(weights, state, rtol=2e-5, atol=1e-6)
        torch.testing.assert_close(tail[: len(retained)], retained, rtol=0, atol=0)
        assert int(length) == len(retained) and int(result.trained_rows) == complete
        assert bool(result.changed) == (complete > 0)
    # Warm the same source/layout, then forbid every host CUDA synchronization.
    torch.cuda.synchronize()
    with (
        patch.object(torch.Tensor, "item", side_effect=AssertionError("scalar read")),
        patch.object(torch.cuda.Event, "synchronize", side_effect=AssertionError("host event wait")),
        patch.object(torch.cuda.Stream, "synchronize", side_effect=AssertionError("host stream wait")),
    ):
        run(state=weights, hidden=hidden, _pending_rows_hidden=tail, _pending_length=length)


def _step_add_carry_row(carry, row):
    carry.add_(1)
    return carry + row[0], row.clone()


def test_counted_active_scan_keeps_row_view_of_carry():

    carry = torch.ones(1)
    updated, (readout,) = pllm.scan(
        _step_add_carry_row, carry=carry, over=(carry.view(1, 1),), chunk=1, valid_rows=torch.tensor(1)
    )
    torch.testing.assert_close(updated, torch.tensor([4.0]), atol=0, rtol=0)
    torch.testing.assert_close(readout, torch.tensor([[2.0]]), atol=0, rtol=0)


def test_mapped_counted_active_scan_keeps_row_view_of_carry(device):

    def one(carry, count):
        return pllm.scan(_step_add_carry_row, carry=carry, over=(carry.view(1, 1),), chunk=1, valid_rows=count)

    carry, (readout,) = torch.vmap(one)(torch.ones(2, 1, device=device), torch.ones(2, dtype=torch.long, device=device))
    torch.testing.assert_close(carry, carry.new_full((2, 1), 4.0), rtol=0, atol=0)
    torch.testing.assert_close(readout, carry.new_full((2, 1, 1), 2.0), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ("eager", "aot_eager"))
def test_compiled_scan_keeps_inplace_row_alias(backend):

    def one(carry, count):
        return pllm.scan(_step_add_carry_row, carry=carry, over=(carry.view(1, 1),), chunk=1, valid_rows=count)

    updated, (output,) = torch.compile(one, backend=backend, fullgraph=True)(torch.tensor([2.0]), torch.tensor(1))
    assert (updated.item(), output.item()) == (6, 3)


@pytest.mark.parametrize("alias", ("detached", "independent_grad", "sparse", "numpy"))
def test_active_scan_reads_updated_alias(alias):
    array = np.array([2.0], dtype=np.float32)
    carry = torch.from_numpy(array)
    if alias == "numpy":
        other = torch.from_numpy(array[:])
    elif alias == "sparse":
        other = torch.sparse_coo_tensor([[0]], carry, (1,), is_coalesced=True, check_invariants=True)
    else:
        carry = carry.requires_grad_().clone()
        other = carry.detach().requires_grad_(alias == "independent_grad")

    def step(c, row, weight):
        c.add_(1)
        value = weight.values() if alias == "sparse" else weight
        return c + value, value.clone()

    def one(count):
        return pllm.scan(step, carry=carry, over=(torch.zeros(1),), invariants=(other,), chunk=1, valid_rows=count)

    state, (readout,) = torch.vmap(one)(torch.tensor([1]))
    assert (state.item(), readout.item()) == (6, 3)


def test_scan_keeps_expanded_carry_strides():
    def step(carry, row):
        carry[0].add_(1)
        return carry, carry.clone()

    def one(value, count):
        return pllm.scan(step, carry=value.expand(2), over=(torch.zeros(1),), chunk=1, valid_rows=count)

    state, (readout,) = torch.vmap(one)(torch.tensor([4.0]), torch.tensor([1]))
    assert state.tolist() == readout.tolist() == [[5, 5]]


def _aliased_readout(carry, row):
    return carry + 3 * row[0], 5 * row


@pytest.mark.parametrize("sliced", (False, True))
def test_mapped_counted_scan_preserves_aliased_readout_gradient(sliced):
    def one(carry, count):
        return pllm.scan(_aliased_readout, carry=carry, over=(carry.view(1, 1),), chunk=1, valid_rows=count)

    carry = torch.tensor([[2.0], [4.0]], requires_grad=True)
    if sliced:
        carry = torch.arange(4.0, requires_grad=True)[1::2, None]
    counts = torch.tensor([0, 1])
    state, (readout,) = torch.vmap(one)(carry, counts)
    expected = [_aliased_readout(row, row.view(1, 1)) for row in carry]
    torch.testing.assert_close(state, torch.stack([carry[0], expected[1][0]]), rtol=0, atol=0)
    torch.testing.assert_close(readout, torch.stack([out for _, out in expected]), rtol=0, atol=0)
    (grad,) = torch.autograd.grad(state.sum() + readout.sum(), carry)
    torch.testing.assert_close(grad, torch.tensor([[6.0], [9.0]]), rtol=0, atol=0)


def test_zero_count_preserves_independent_gradient_of_overlapping_row():
    carry = torch.tensor([2.0], requires_grad=True)
    row = carry.detach().view(1, 1).requires_grad_(True)
    state, (readout,) = pllm.scan(_aliased_readout, carry=carry, over=(row,), chunk=1, valid_rows=torch.tensor(0))
    grads = torch.autograd.grad(state.sum() + readout.sum(), (carry, row))
    torch.testing.assert_close(grads, (torch.ones_like(carry), torch.full_like(row, 5)), rtol=0, atol=0)


def test_scan_preserves_alias_gradient_edges_and_tangents():
    class DoubleBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.view_as(value)

        @staticmethod
        def backward(ctx, grad):
            return 2 * grad

    def scan(carry, alias):
        def one(count):
            return pllm.scan(
                lambda c, r, a: (c + 5 * a, r),
                carry=carry,
                over=(torch.zeros(1),),
                invariants=(alias,),
                chunk=1,
                valid_rows=count,
            )[0]

        return torch.vmap(one)(torch.tensor([1]))

    carry = torch.tensor([2.0], requires_grad=True)
    alias = DoubleBackward.apply(carry)
    grad, alias_grad = torch.autograd.grad(scan(carry, alias).sum(), (carry, alias))
    assert (grad.item(), alias_grad.item()) == (11, 5)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(carry, torch.tensor([5.0]))
        alias_dual = torch.autograd.forward_ad.make_dual(carry.view_as(carry), torch.tensor([10.0]))
        primal, tangent = torch.autograd.forward_ad.unpack_dual(scan(dual, alias_dual))
        assert (primal.item(), tangent.item()) == (12, 55)


def test_forward_dual_carry_keeps_serial_scan_and_tangent():
    def step(w, x):
        return w + x.sum(0), x + w

    context = ScanContext(TensorPolicy(True), 4, torch.device("cuda"), blas_workspace_bytes=0)
    prepare = context.bind(prepare_scan)
    with FakeTensorMode(), torch.autograd.forward_ad.dual_level():
        w, x = torch.zeros(2, device="cuda:0"), torch.ones(4, 2, device="cuda:0")
        assert prepare(step, w, (x,), 2).analysis is not None
        dual = torch.autograd.forward_ad.make_dual(w, torch.ones_like(w))
        assert not dual.requires_grad
        plan = prepare(step, dual, (x,), 2)
        assert plan.analysis is None
        updated, _ = plan(dual, (x,), (), None)
        assert torch.autograd.forward_ad.unpack_dual(updated).tangent is not None

    with torch.autograd.forward_ad.dual_level():
        w = torch.autograd.forward_ad.make_dual(torch.zeros(2), torch.tensor([2.0, 3.0]))

        def run(carry, x):
            return pllm.scan(step, carry=carry, over=(x,), chunk=2)[0]

        eager_updated = run(w, torch.ones(4, 2))
        torch.testing.assert_close(
            torch.autograd.forward_ad.unpack_dual(eager_updated).tangent, torch.tensor([2.0, 3.0])
        )
        # PyTorch 2.14+ Dynamo rejects forward-AD dual tensors at graph entry before pllm.scan runs.
        if tuple(int(part) for part in torch.__version__.split(".", 2)[:2]) < (2, 14):
            updated = torch.compile(run, backend="eager", fullgraph=True)(w, torch.ones(4, 2))
            torch.testing.assert_close(torch.autograd.forward_ad.unpack_dual(updated).tangent, torch.tensor([2.0, 3.0]))


def test_functional_graph_rejects_transformed_captures():
    from pllm.execution.scan_analysis import functional_graph

    weight = torch.ones(1)
    specs = ((weight.shape, weight.stride(), weight.dtype, weight.device),) * 2

    def check_capture(captured):
        assert not captured.requires_grad
        assert functional_graph(lambda w, x: (w + captured, x + w), specs) is None
        return captured

    with torch.autograd.forward_ad.dual_level():
        check_capture(torch.autograd.forward_ad.make_dual(weight, torch.ones_like(weight)))
    torch.vmap(check_capture)(weight.unsqueeze(0))


def test_functional_graph_cache_rechecks_live_captures_and_preserves_update():
    from pllm.execution.scan_analysis import functional_graph, readout_graph

    weight = torch.ones(2)
    specs = ((weight.shape, weight.stride(), weight.dtype, weight.device),) * 2

    def step(carry, rows):
        return carry + weight, rows - carry

    source = functional_graph(step, specs)
    readout = readout_graph(step, specs)
    assert source is not None and readout is not None
    assert functional_graph(step, specs) is source
    updated, output = source(weight, weight)
    torch.testing.assert_close(updated, 2 * weight)
    torch.testing.assert_close(readout(weight, weight), output)
    weight.requires_grad_(True)
    assert functional_graph(step, specs) is None
    weight.requires_grad_(False)
    assert functional_graph(step, specs) is source

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(weight, torch.ones_like(weight))

        def dual_step(carry, rows):
            return carry + dual, rows

        assert functional_graph(dual_step, specs) is None
        with torch.inference_mode():
            assert functional_graph(dual_step, specs) is None


def test_functional_graph_traces_unhashable_callable():
    from pllm.execution.scan_analysis import functional_graph

    class Step:
        __hash__ = None

        def __call__(self, carry, rows):
            return carry + rows, rows

    value = torch.ones(1)
    specs = ((value.shape, value.stride(), value.dtype, value.device),) * 2
    source = functional_graph(Step(), specs)
    assert source is not None
    torch.testing.assert_close(source(value, value), (value * 2, value))


def test_scan_with_only_valid_rows_mapped(monkeypatch):
    context = ScanContext(TensorPolicy(True), 2, torch.device("cuda"), blas_workspace_bytes=0)

    def run(w, x, count):
        return pllm.scan(lambda w, x: (w + x.sum(0), x + w), carry=w, over=(x,), chunk=1, valid_rows=count)

    def reject_specialization(*args, **kwargs):
        pytest.fail("mapped valid_rows must use the serial scan")

    monkeypatch.setattr(context, "specialize", reject_specialization)
    mapped = torch.vmap(run, in_dims=(None, None, 0))
    state, reads = context.bind(mapped)(torch.tensor(1.0), torch.tensor([2.0, 3.0]), torch.tensor([0, 1, 2]))
    assert state.tolist() == [1, 3, 6]
    assert reads[0].flatten().tolist() == [3, 3, 3]
    assert reads[1].flatten().tolist() == [4, 6, 6]


def test_chunk_prepare_checks_row_autograd_before_sampling():
    chunk = ChunkUpdate(lambda w, x: (w + x.sum(0), x + w), 2, ("w", "x"))
    context = ScanContext(TensorPolicy(True), 4, torch.device("cuda"), blas_workspace_bytes=0)
    prepare = context.bind(chunk.prepare)
    with FakeTensorMode(), torch.autograd.forward_ad.dual_level():
        x = torch.ones(2, 2, device="cuda:0")
        values = _chunk_inputs(x[0].clone(), x, x[:1], length=x.new_zeros((), dtype=torch.long))
        assert prepare(values).analysis is not None
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        assert prepare({**values, "x": dual}).analysis is None
        assert prepare({**values, "x": x.requires_grad_()}).analysis is None


def test_jvp_of_mapped_scan_under_cuda_policy():
    context = ScanContext(TensorPolicy(True), 2, torch.device("cuda"), blas_workspace_bytes=0)

    def run(x):
        return pllm.scan(lambda w, rows: (w + rows.sum(0), rows + w), carry=x.new_zeros(2), over=(x,), chunk=1)[0]

    x = torch.arange(8.0).reshape(2, 2, 2)
    primal, tangent = context.bind(torch.func.jvp)(torch.vmap(run), (x,), (torch.ones_like(x),))
    torch.testing.assert_close(primal, x.sum(1))
    torch.testing.assert_close(tangent, torch.full_like(primal, 2))


def test_disjoint_strided_scan_workspace_scales_with_carry_size():
    bank = torch.arange(512 * 512.0).view(512, 512)
    carries = bank[:, :1]
    rows = torch.ones(1, 1)

    def one(carry, count):
        return pllm.scan(
            lambda c, r, bias: (c + r[0], c + bias[:1]),
            carry=carry,
            over=(rows,),
            invariants=(bank[0, 1:],),
            chunk=1,
            valid_rows=count,
        )

    counts = torch.arange(512) % 2
    with MemoryTrace() as usage:
        state, _ = torch.vmap(one)(carries, counts)
    torch.testing.assert_close(state, carries + counts[:, None], rtol=0, atol=0)
    assert usage.peak <= 4 * carries.nbytes


@pytest.mark.parametrize("count", (0, 1, 2))
def test_counted_scan_accepts_sparse_invariant(count, device):
    matrix = torch.tensor([[0.0, 3.0], [2.0, 0.0]], device=device).to_sparse()
    rows = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    carry = torch.tensor([2.0, 5.0], device=device)

    def step(c, row, weight):
        readout = c + torch.sparse.mm(weight, row.T).flatten()
        return readout, readout

    state, readouts = pllm.scan(
        step,
        carry=carry,
        over=(rows,),
        invariants=(matrix,),
        chunk=1,
        valid_rows=torch.tensor(count, device=device),
    )
    expected = carry
    for i, row in enumerate(rows):
        output = expected + matrix.to_dense() @ row
        torch.testing.assert_close(readouts[i], output, atol=0, rtol=0)
        if i < count:
            expected = output
    torch.testing.assert_close(state, expected, atol=0, rtol=0)


def test_prepared_counted_cpu_scan_compiles_fullgraph():
    prepared = torch.compile(PreparedScan(_aliased_readout, 1), backend="eager", fullgraph=True)
    carry = torch.tensor([2.0])
    for count in (0, 1):
        state, (readout,) = prepared(carry, (carry.view(1, 1),), (), torch.tensor(count))
        torch.testing.assert_close(state, carry * (4 if count else 1), rtol=0, atol=0)
        torch.testing.assert_close(readout, (5 * carry).view(1, 1), rtol=0, atol=0)


def test_mixed_counts_keep_sliced_invariant_across_chunks():
    def step(carry, row, window):
        carry.add_(1)
        return carry + row[0], window.clone()

    def one(base, count):
        return pllm.scan(
            step, carry=base[1:3], over=(base[2:].expand(2, 2),), invariants=(base,), chunk=1, valid_rows=count
        )

    bases = torch.arange(8.0).reshape(2, 4)
    state, reads = torch.vmap(one)(bases, torch.tensor([0, 2]))
    torch.testing.assert_close(state, torch.tensor([[1.0, 2.0], [21.0, 22.0]]), atol=0, rtol=0)
    for read in reads:
        torch.testing.assert_close(read[1], torch.tensor([4.0, 6.0, 7.0, 7.0]), atol=0, rtol=0)


def test_counted_active_scan_separates_consecutive_readout_views():
    def step(carry, row):
        carry.add_(row[0])
        return carry, carry.view_as(carry)

    carry = torch.ones(1)
    updated, readouts = pllm.scan(step, carry=carry, over=(carry.expand(2, 1),), chunk=1, valid_rows=torch.tensor(2))
    torch.testing.assert_close(updated, torch.tensor([4.0]), atol=0, rtol=0)
    torch.testing.assert_close(torch.cat(readouts), torch.tensor([2.0, 4.0]), atol=0, rtol=0)


@pytest.mark.parametrize("destination", ("implicit", "tail_only", "carry_view", "private"))
@pytest.mark.parametrize("rows", (1, 5))
def test_counted_inplace_candidate_only_commits_complete_chunks(destination, rows):
    def step(w, x):
        output = x + w
        return w.add_(1), output

    chunk = ChunkUpdate(step, 4, ("w", "x"))
    source = torch.zeros(1)
    x = torch.arange(rows).float().view(-1, 1)
    values = _chunk_inputs(source, x, torch.zeros(3, 1))
    dest = None
    if destination != "implicit":
        dest = {key: values[key].clone() for key in ("_pending_rows_x", "_pending_length")}
        if destination == "carry_view":
            dest["w"] = source.view_as(source)
        if destination == "private":
            dest["w"] = torch.full_like(source, -9)

    assert chunk.readout(values) is None
    result = chunk.contiguous(values, chunk.prepare(values), 0, dest)
    expected_updates = rows // chunk.chunk
    assert bool(result.changed) == bool(expected_updates)
    assert int(result.update_count) == expected_updates
    assert int(result.trained_rows) == expected_updates * chunk.chunk
    assert source.item() == (expected_updates if destination in ("implicit", "carry_view") else 0)
    written = values if dest is None else dest
    if "w" in written:
        assert written["w"].item() == expected_updates
    assert int(written["_pending_length"]) == 1
    torch.testing.assert_close(written["_pending_rows_x"], torch.tensor([[rows - 1.0], [0.0], [0.0]]), atol=0, rtol=0)
    torch.testing.assert_close(result.output, x + torch.arange(rows).view(-1, 1) // 4, atol=0, rtol=0)


@pytest.mark.parametrize("contiguous", (False, True))
def test_incomplete_chunk_preserves_saved_carry_view(contiguous):
    chunk = ChunkUpdate(_increment_carry, 4, ("w", "x"))
    leaf = torch.ones(1, requires_grad=True)
    source = leaf * 2
    saved = source.square()
    version = source._version
    values = _chunk_inputs(source, torch.ones(1, 1), torch.zeros(3, 1))
    dest = {**values, "w": source.view_as(source)}
    plan = chunk.prepare(values)
    result = (
        chunk.contiguous(values, plan, 0, dest) if contiguous else chunk.counted(plan, torch.tensor(1), values, dest)
    )
    assert not result.changed and source._version == version
    saved.backward()
    torch.testing.assert_close(leaf.grad, torch.tensor([8.0]))


@pytest.mark.parametrize("counts", ((0, 0), (0, 2)))
def test_mapped_chunk_publishes_only_trained_carries(counts):
    chunk = ChunkUpdate(_increment_carry, 2, ("w", "x"))
    plan = PreparedScan(_increment_carry, chunk.chunk)

    def one(w, x, count):
        values = _chunk_inputs(w, x, x.new_zeros((1, 1)), length=count.new_zeros(()))
        return chunk.counted(plan, count, values, {**values, "w": w.view_as(w)}).trained_rows

    source = torch.ones(2, 1)
    leaf = torch.ones_like(source, requires_grad=True)
    saved = (leaf * source).sum()
    trained = torch.vmap(one)(source, torch.ones(2, 2, 1), torch.tensor(counts))
    assert trained.tolist() == list(counts)
    torch.testing.assert_close(source[:, 0], torch.tensor(counts) / 2 + 1, atol=0, rtol=0)
    if not any(counts):
        assert source._version == 0
        saved.backward()
        torch.testing.assert_close(leaf.grad, source)


def test_incomplete_implicit_carry_saved_for_another_gradient(device):

    source = torch.ones(1, device=device)
    leaf = torch.ones_like(source, requires_grad=True)
    saved = (leaf * source).sum()
    chunk = ChunkUpdate(_increment_carry, 2, ("w", "x"))
    values = _chunk_inputs(
        source, source.new_ones((1, 1)), source.new_zeros((1, 1)), length=source.new_zeros((), dtype=torch.long)
    )
    result = chunk(**values)
    assert not result.changed and source._version == 0
    saved.backward()
    torch.testing.assert_close(leaf.grad, source)


@pytest.mark.parametrize("fullgraph,private_page", ((True, False), (False, False), (True, True)))
def test_compiled_counted_chunk_with_implicit_destination(fullgraph, private_page):
    from torch._dynamo.exc import Unsupported, UserError

    chunk = ChunkUpdate(_increment_carry, 2, ("w", "x"))
    plan = PreparedScan(_increment_carry, 2)

    def run(source, count):
        values = _chunk_inputs(source, source.new_ones((2, 1)), source.new_zeros((1, 1)), length=count.new_zeros(()))
        return chunk.counted(plan, count, values, private_page=private_page).trained_rows

    compiled = torch.compile(run, backend="eager", fullgraph=fullgraph)
    source = torch.ones(1)
    if private_page:
        with torch.no_grad():
            for count, expected in ((1, 1), (2, 2)):
                assert compiled(source, torch.tensor(count)).item() == count // 2 * 2
                assert source.item() == expected
    else:
        leaf = torch.ones(1, requires_grad=True)
        saved = (leaf * source).sum()
        if fullgraph:
            with pytest.raises((Unsupported, UserError), match=r"(?i)data.dependent|Tensor.item"):
                compiled(source, torch.tensor(1))
        else:
            assert compiled(source, torch.tensor(1)).item() == 0
        assert source.item() == 1 and source._version == 0
        saved.backward()
        assert leaf.grad.item() == 1
        if not fullgraph:
            assert compiled(source, torch.tensor(2)).item() == 2
            assert source.item() == 2


@pytest.mark.parametrize("layout", ("interleaved", "transposed", "separate", "numpy"))
def test_empty_counted_chunk_copies_distinct_carry_views(layout):
    chunk = ChunkUpdate(_increment_carry, 2, ("w", "x"))
    bank = torch.arange(8.0)
    if layout == "numpy":
        array = np.arange(4, dtype=np.float32).reshape(2, 2)
        source, target = torch.from_numpy(array), torch.from_numpy(array.T)
    elif layout == "interleaved":
        source, target = bank[::2], bank[1::2]
    else:
        source = bank[:4].view(2, 2)
        target = source.T if layout == "transposed" else bank[4:].view_as(source)
    expected = source.clone()
    values = _chunk_inputs(source, source.new_ones((1, *source.shape)), source.new_zeros((1, *source.shape)))
    result = chunk.counted(chunk.prepare(values), torch.tensor(1), values, {**values, "w": target})
    assert int(result.trained_rows) == 0
    torch.testing.assert_close(target, expected, atol=0, rtol=0)


def test_empty_mapped_chunk_copies_between_rows_and_columns():
    def step(w, x):
        return w + 1, x + w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    plan = PreparedScan(step, 2)

    def one(w, target, x, count):
        values = _chunk_inputs(w, x, torch.zeros_like(x), length=count.new_zeros(()))
        return chunk.counted(plan, count, values, {**values, "w": target}).trained_rows

    bank = torch.arange(4.0).view(2, 2)
    expected = bank.T.clone()
    trained = torch.vmap(one, in_dims=(0, 1, 0, 0))(bank, bank, torch.ones(2, 1, 2), torch.ones(2, dtype=torch.long))
    assert not trained.any()
    torch.testing.assert_close(bank, expected, atol=0, rtol=0)


@pytest.mark.parametrize("external_storage", (False, True))
def test_incomplete_contiguous_chunk_copies_to_transposed_carry(external_storage):
    def step(w, x):
        return w + 1, x @ w

    chunk = ChunkUpdate(step, 4, ("w", "x"))
    array = np.arange(4, dtype=np.float32).reshape(2, 2)
    source = torch.from_numpy(array)
    target = torch.from_numpy(array.T) if external_storage else source.T
    expected = source.clone()
    values = _chunk_inputs(source, torch.ones(1, 2), torch.zeros(3, 2))
    assert chunk.readout(values) is not None
    result = chunk.contiguous(values, chunk.prepare(values), 0, {**values, "w": target})
    assert int(result.trained_rows) == 0
    torch.testing.assert_close(target, expected, atol=0, rtol=0)
    torch.testing.assert_close(result.output, values["x"] @ expected, atol=0, rtol=0)


def test_contiguous_tail_reads_transposed_updated_carry():
    def step(w, x):
        return w.T, x + w.reshape(-1)[:2]

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    values = _chunk_inputs(torch.arange(4.0).view(2, 2), torch.arange(6.0).view(3, 2), torch.zeros(1, 2))
    reference = {key: value.clone() for key, value in values.items()}
    plan = chunk.prepare(values)
    expected = chunk.counted(plan, torch.tensor(3), reference)
    result = chunk.contiguous(values, plan, 0)
    torch.testing.assert_close(result.output, expected.output, rtol=0, atol=0)
    torch.testing.assert_close(values, reference, rtol=0, atol=0)


@pytest.mark.parametrize("storage", ("numpy", "slots"))
@pytest.mark.parametrize("contiguous, rows", ((True, 1), (True, 2), (False, 2)))
def test_carry_publication_preserves_matmul_gradient(storage, contiguous, rows):
    chunk = ChunkUpdate(lambda w, x: (w + 1, x @ w), 2, ("w", "x"))
    if storage == "numpy":
        array = np.arange(4, dtype=np.float32).reshape(2, 2)
        source, target = torch.from_numpy(array), torch.from_numpy(array.T)
    else:
        source, target = torch.arange(8.0).view(2, 2, 2).unbind()
    expected = source + rows // 2
    x = torch.ones(rows, 2, requires_grad=True)
    values = _chunk_inputs(source, x, torch.zeros(1, 2))
    plan, dest = chunk.prepare(values), {**values, "w": target}
    result = (
        chunk.contiguous(values, plan, 0, dest) if contiguous else chunk.counted(plan, torch.tensor(rows), values, dest)
    )
    torch.testing.assert_close(target, expected)
    result.output.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([1.0, 5.0]).expand_as(x), atol=0, rtol=0)


@pytest.mark.parametrize("contiguous", (True, False))
def test_chunk_publication_preserves_saved_invariant(contiguous):
    chunk = ChunkUpdate(lambda w, x, bias: (w + 1, x @ bias), 2, ("w", "x"), ("bias",))
    bias = torch.arange(4.0).reshape(2, 2)
    x = torch.ones_like(bias, requires_grad=True)
    values = _chunk_inputs(torch.zeros_like(bias), x, torch.zeros(1, 2), bias=bias)
    plan, dest = chunk.prepare(values), {**values, "w": bias}
    result = (
        chunk.contiguous(values, plan, 0, dest) if contiguous else chunk.counted(plan, torch.tensor(2), values, dest)
    )
    torch.testing.assert_close(bias, torch.ones_like(bias))
    result.output.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[1.0, 5.0], [1.0, 5.0]]), atol=0, rtol=0)


@pytest.mark.parametrize("contiguous, rows", ((True, 1), (True, 2), (False, 2)))
def test_pending_row_publication_preserves_invariant(contiguous, rows):
    chunk = ChunkUpdate(lambda w, x, b: (w + 1, x @ b), 2, ("w", "x"), ("b",))
    array = np.array([[1, 2], [3, 4]], dtype=np.float32)
    x = torch.ones(rows, 2, requires_grad=rows == 2)
    values = _chunk_inputs(torch.tensor(0.0), x, torch.zeros(1, 2), b=torch.from_numpy(array))
    dest = {**values, "_pending_rows_x": torch.from_numpy(array)}
    with torch.set_grad_enabled(rows == 2):
        plan = chunk.prepare(values)
        result = (
            chunk.contiguous(values, plan, 0, dest)
            if contiguous
            else chunk.counted(plan, torch.tensor(rows), values, dest)
        )
    torch.testing.assert_close(result.output, torch.tensor([[4.0, 6.0]]).expand_as(x), atol=0, rtol=0)
    if rows == 2:
        result.output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[3.0, 7.0]]).expand_as(x), atol=0, rtol=0)


def test_incomplete_carry_ignores_singleton_strides():
    chunk = ChunkUpdate(lambda w, x: (w + 1, x + w), 2, ("w", "x"))
    a = torch.arange(2.0)
    source, target = a.view(1, -1), a[:, None].T
    leaf = torch.ones_like(source, requires_grad=True)
    saved = (leaf * source).sum()
    x = torch.ones_like(source)
    values = _chunk_inputs(source, x, torch.zeros_like(x))
    assert source.stride() != target.stride()
    chunk.counted(chunk.prepare(values), torch.tensor(1), values, {**values, "w": target}, complete=False)
    assert a._version == 0
    saved.backward()
    torch.testing.assert_close(leaf.grad, source, rtol=0, atol=0)


def test_counted_chunk_materializes_invariant_readout_before_publishing():
    chunk = ChunkUpdate(lambda w, x, bias: (w + 10, bias.view_as(x)), 2, ("w", "x"), ("bias",))
    bias = torch.arange(4.0).reshape(2, 2)
    x = torch.zeros_like(bias)
    values = _chunk_inputs(x.clone(), x, torch.zeros(1, 2), bias=bias)
    result = chunk.counted(chunk.prepare(values), torch.tensor(2), values, {**values, "w": bias})
    assert result.output.tolist() == [[0, 1], [2, 3]]
    assert bias.tolist() == [[10, 10], [10, 10]]


def test_contiguous_chunk_materializes_exclusive_readout_before_publishing():
    def step(w, x):
        return w + 10, w.view_as(x)

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    source = torch.arange(4.0).view(2, 2)
    expected = source.clone()
    x = torch.zeros_like(source)
    values = _chunk_inputs(source, x, torch.zeros_like(x))
    result = chunk.contiguous(values, chunk.prepare(values), 0, {**values, "w": source.T})
    torch.testing.assert_close(result.output, expected, atol=0, rtol=0)
    torch.testing.assert_close(source.T, expected + 10, atol=0, rtol=0)


class _SevenfoldBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, grad):
        return 7 * grad


@pytest.mark.parametrize("operand", ("w", "x", "bias"))
def test_contiguous_tail_preserves_custom_backward(operand):
    def step(w, x, bias):
        return w + 1, _SevenfoldBackward.apply(w + x + bias)

    chunk = ChunkUpdate(step, 2, ("w", "x"), ("bias",))
    values = _chunk_inputs(torch.ones(1), torch.ones(1), torch.zeros(2), bias=torch.ones(1))
    leaf = values[operand].requires_grad_()
    result = chunk.contiguous(values, chunk.prepare(values), 0)
    assert torch.autograd.grad(result.output.sum(), leaf)[0].item() == 7.0


def test_contiguous_tail_rechecks_cached_readout_weight():
    weight = torch.tensor(2.0)
    chunk = ChunkUpdate(lambda w, x: (w, x + _SevenfoldBackward.apply(weight)), 2, ("w", "x"))

    def run():
        values = _chunk_inputs(torch.tensor(1.0), torch.ones(1), torch.zeros(2))
        return chunk.contiguous(values, chunk.prepare(values), 0).output

    assert run().item() == 3.0
    weight.requires_grad_()
    assert torch.autograd.grad(run().sum(), weight)[0].item() == 7.0


def test_contiguous_tail_preserves_custom_backward_on_updated_carry():
    weight = torch.tensor(2.0)

    def step(w, x):
        return w + weight, x + _SevenfoldBackward.apply(w)

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    values = _chunk_inputs(torch.tensor(1.0), torch.ones(3), torch.zeros(2))
    # A readout prepared while the weight is frozen remains cached when it starts training.
    assert chunk.readout(values) is not None
    weight.requires_grad_()
    result = chunk.contiguous(values, chunk.prepare(values), 0)
    assert result.output.tolist() == [2, 2, 4]
    assert torch.autograd.grad(result.output[-1], weight)[0].item() == 7.0


def test_incomplete_contiguous_tail_reads_differentiable_carry():
    chunk = ChunkUpdate(lambda w, x: (w + 1, x * w), 2, ("w", "x"))
    source = torch.tensor(2.0, requires_grad=True)
    values = _chunk_inputs(source, torch.tensor([3.0]), torch.zeros(1))
    result = chunk.contiguous(values, chunk.prepare(values), 0, {**values, "w": source.detach()})
    result.output.sum().backward()
    torch.testing.assert_close(source.grad, torch.tensor(3.0), atol=0, rtol=0)


def test_incomplete_chunk_preserves_expanded_leaf_gradient():
    chunk = ChunkUpdate(lambda w, x: (w, x + w[1]), 2, ("w", "x"))
    w = torch.tensor([3.0]).expand(2).detach().requires_grad_()
    x = torch.zeros(1)
    result = chunk(w=w, x=x, _pending_rows_x=torch.zeros_like(x), _pending_length=torch.tensor(0))
    result.output.sum().backward()
    torch.testing.assert_close(w.grad, torch.tensor([0.0, 1.0]), atol=0, rtol=0)


@pytest.mark.parametrize("rows", (1, 2), ids=("incomplete", "complete"))
def test_counted_chunk_rejects_expanded_nonleaf_mutation(rows):
    def step(w, x):
        w[0].add_(2)
        return w, x + w[1]

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    base = torch.tensor([3.0], requires_grad=True)
    w = (base * 1).expand(2)
    with pytest.raises(ValueError, match="internally overlapping carry"):
        chunk(w=w, x=torch.zeros(rows), _pending_rows_x=torch.zeros(1), _pending_length=torch.tensor(0))
    assert w.tolist() == [3.0, 3.0]


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"), ids=("uncompiled", "eager", "aot_eager"))
@pytest.mark.parametrize("view", (False, True), ids=("leaf", "leaf_view"))
def test_incomplete_counted_chunk_preserves_unfolded_leaf_gradient(backend, view):
    chunk = ChunkUpdate(lambda w, x: (w, x + w[1, 0]), 2, ("w", "x"))

    def run(w, x):
        values = _chunk_inputs(w, x, torch.zeros_like(x))
        return chunk.counted(chunk.prepare(values), torch.tensor(1), values, complete=False).output

    leaf = torch.arange(3.0).unfold(0, 2, 1).detach().requires_grad_()
    scan = _compile_counted(run, backend)
    output = scan(leaf.view_as(leaf) if view else leaf, torch.zeros(1))
    assert output.tolist() == [1.0]
    output.sum().backward()
    torch.testing.assert_close(leaf.grad, torch.tensor([[0.0, 0.0], [1.0, 0.0]]), atol=0, rtol=0)


def _mutate_first_coordinate(w):
    def step(w, x):
        w[0].mul_(2)
        return w, x + w[1].sum()

    return _counted_readout(step, w)


def _counted_readout(step, w):
    chunk = ChunkUpdate(step, 2, ("w", "x"))
    values = _chunk_inputs(w, torch.zeros(1), torch.zeros(1))
    return chunk.counted(chunk.prepare(values), torch.tensor(1), values, complete=False).output.sum()


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
def test_expanded_carry_preserves_view_gradients_and_hooks(backend):
    scan = _compile_counted(_read_second_coordinate, backend)
    base = torch.tensor([3.0], requires_grad=True)
    w = base.expand(2)
    (grad,) = torch.autograd.grad(scan(w), w)
    torch.testing.assert_close(grad, torch.tensor([0.0, 1.0]))
    handle = w.register_hook(lambda g: g * torch.tensor([1.0, 3.0]))
    (grad,) = torch.autograd.grad(scan(w), base)
    torch.testing.assert_close(grad, torch.tensor([3.0]))
    handle.remove()
    (grad,) = torch.autograd.grad(scan(w), base)
    torch.testing.assert_close(grad, torch.tensor([1.0]))


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
def test_expanded_mutation_tracks_grad_mode_and_input(backend):
    scan = _compile_counted(_mutate_first_coordinate, backend)
    a = torch.tensor([3.0], requires_grad=True)
    w = _Alias.apply(a).expand(2)
    assert scan(w.detach()).item() == 6.0
    for _ in range(2):
        with pytest.raises(ValueError, match="internally overlapping carry"):
            scan(w)
        with torch.no_grad():
            assert scan(w).item() == 6.0


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"), ids=("uncompiled", "eager", "aot_eager"))
def test_view_of_second_unsafe_chunk_preserves_leaf_gradient(backend):
    root = torch.tensor([3.0]).expand(4).detach().requires_grad_()
    w = torch.unsafe_chunk(root, 2)[1]
    w2 = w.view_as(w)
    scan = _compile_counted(_read_second_coordinate, backend)
    output = scan(w2)
    assert output.item() == 3.0
    output.sum().backward()
    torch.testing.assert_close(root.grad, torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=0, rtol=0)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"), ids=("uncompiled", "eager", "aot_eager"))
def test_dense_carry_preserves_sparse_leaf_gradient(backend):
    sparse = torch.tensor([3.0, 4.0]).to_sparse().requires_grad_()
    w = sparse.to_dense()
    scan = _compile_counted(_read_second_coordinate, backend)
    output = scan(w)
    assert output.item() == 4.0
    output.sum().backward()
    torch.testing.assert_close(sparse.grad.to_dense(), torch.tensor([0.0, 1.0]), atol=0, rtol=0)


def _read_second_coordinate(w):
    return _counted_readout(lambda w, x: (w, x + w[1].sum()), w)


def _compile_counted(run, backend):
    return (
        torch.compile(run, backend=backend, fullgraph=True, dynamic=True, isolate_recompiles=True) if backend else run
    )


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
@pytest.mark.parametrize("levels", (1, 2))
def test_mapped_counted_chunk_preserves_logical_gradients(backend, levels):
    run = _read_second_coordinate
    for _ in range(levels):
        run = torch.vmap(run)
    scan = _compile_counted(run, backend)
    shape = (2, 3)[:levels]
    for independent in (False, True, False):
        base = torch.ones(*shape, 1, requires_grad=True)
        w = base.expand(*shape, 2)
        if independent:
            w = w.detach().requires_grad_()
        leaf = w if independent else base
        expected = torch.autograd.grad(w[..., 1].sum(), leaf)[0]
        actual = torch.autograd.grad(scan(w).sum(), leaf)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_eager_backend_guards_batched_tensor_graph_input():
    # Here the graph input is already wrapped, so its visible requires_grad is false.
    def run(w):
        return _read_second_coordinate(w.view_as(w))

    scan = torch.vmap(_compile_counted(run, "eager"))
    leaf = torch.tensor([[3.0], [4.0]]).expand(2, 2).detach().requires_grad_()
    (grad,) = torch.autograd.grad(scan(leaf).sum(), leaf)
    torch.testing.assert_close(grad, torch.tensor([[0.0, 1.0]] * 2), rtol=0, atol=0)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
@pytest.mark.parametrize("grad_inside", (False, True))
def test_counted_chunk_preserves_grad_tracking_at_each_vmap_level(backend, grad_inside):
    def mapped_sum(w):
        return torch.vmap(_read_second_coordinate)(w).sum()

    run = torch.vmap(torch.func.grad(_read_second_coordinate)) if grad_inside else torch.func.grad(mapped_sum)
    w = torch.tensor([[3.0], [4.0]]).expand(2, 2)
    torch.testing.assert_close(_compile_counted(run, backend)(w), torch.tensor([[0.0, 1.0]] * 2), rtol=0, atol=0)


class _Alias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return w.view_as(w)

    @staticmethod
    def backward(ctx, grad):
        return grad


class _TwoInputAlias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, other):
        return w.view_as(w)

    @staticmethod
    def backward(ctx, grad):
        return grad, grad.flip((0,))


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
def test_counted_chunk_preserves_custom_backward_coordinates(backend):
    scan = _compile_counted(_read_second_coordinate, backend)
    base = torch.tensor([3.0], requires_grad=True)
    expanded = (base * 2).expand(2)
    leaf = expanded.detach().requires_grad_()
    other = torch.zeros(2, requires_grad=True)
    for w, inputs in (
        (base.expand(2), (base,)),
        (_Alias.apply(leaf), (leaf,)),
        (_Alias.apply(leaf).expand(2), (leaf,)),
        (_Alias.apply(expanded), (expanded,)),
        (_TwoInputAlias.apply(expanded, other), (expanded, other)),
        (base.expand(2), (base,)),
    ):
        expected = torch.autograd.grad(w[1], inputs, retain_graph=True)
        actual = torch.autograd.grad(scan(w), inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
def test_counted_chunk_preserves_custom_backward_inside_graph(backend):
    def run(base, other):
        return _read_second_coordinate(_TwoInputAlias.apply(base.expand(2), other))

    base = torch.tensor([3.0], requires_grad=True)
    other = torch.zeros(2, requires_grad=True)
    grads = torch.autograd.grad(_compile_counted(run, backend)(base, other), (base, other))
    torch.testing.assert_close(grads, (torch.ones(1), torch.tensor([1.0, 0.0])), rtol=0, atol=0)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
@pytest.mark.parametrize("layout", (torch.sparse_coo, torch.sparse_csr, torch.sparse_bsr))
def test_counted_chunk_preserves_overlapping_sparse_values_gradient(backend, layout):
    values = torch.tensor([3.0]).expand(2)
    if layout == torch.sparse_coo:
        leaf = torch.sparse_coo_tensor(
            [[0, 1]], values, (2,), is_coalesced=True, check_invariants=True, requires_grad=True
        )
    elif layout == torch.sparse_bsr:
        leaf = torch.sparse_bsr_tensor(
            [0, 1, 2], [0, 0], values.view(2, 1, 1), (2, 1), check_invariants=True, requires_grad=True
        )
    else:
        leaf = torch.sparse_csr_tensor([0, 1, 2], [0, 0], values, (2, 1), check_invariants=True, requires_grad=True)
    scan = _compile_counted(_read_second_coordinate, backend)
    # Dynamo cannot fake a strided graph input with a sparse _base. unsafe_chunk
    # has the same storage and backward ancestry, and can start the compiled graph.
    expected = torch.autograd.grad(leaf.values()[1].sum(), leaf)[0].to_dense()
    for carry in (torch.unsafe_chunk(leaf.values(), 1)[0], leaf.values()):
        actual = torch.autograd.grad(scan(carry), leaf)[0].to_dense()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_large_interleaved_leaf_overlap_guard():
    leaf = torch.empty_strided((65536, 2), (2, 3)).fill_(3.0).requires_grad_()
    assert not tensor_has_overlap(leaf)
    start = time.thread_time()
    for _ in range(100):
        assert not tensor_has_overlap(leaf)
    assert time.thread_time() - start < 0.005


@pytest.mark.parametrize("layout", ("contiguous", "transposed", "sliced", "interleaved"))
def test_disjoint_carry_mutation_preserves_gradient(layout):
    w = {
        "contiguous": lambda: torch.ones(2, 3),
        "transposed": lambda: torch.ones(3, 2).T,
        "sliced": lambda: torch.ones(4, 3)[::2],
        "interleaved": lambda: torch.empty_strided((65536, 2), (2, 3)).fill_(1),
    }[layout]().requires_grad_()

    def step(w, x):
        w[0].mul_(2)
        return w, x + w[0].sum()

    result = _counted_readout(step, w)
    assert result.item() == 2 * w.shape[1]
    expected = torch.zeros_like(w)
    expected[0] = 2
    torch.testing.assert_close(torch.autograd.grad(result, w)[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"), ids=("uncompiled", "eager", "aot_eager"))
def test_incomplete_counted_chunk_preserves_overlap_introduced_by_unfold(backend):
    def step(w, x):
        w[0, 1].mul_(2)
        return w, x + w[1, 0]

    scan = _compile_counted(lambda w: _counted_readout(step, w), backend)
    base = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
    w = base.unfold(0, 2, 1)
    with pytest.raises(ValueError, match="internally overlapping carry"):
        scan(w)
    with torch.no_grad():
        assert scan(w).item() == 6.0


def test_complete_contiguous_chunk_preserves_unfolded_leaf_gradient():
    chunk = ChunkUpdate(lambda w, x: (w, x + w[1, 0]), 2, ("w", "x"))
    w = torch.arange(3.0).unfold(0, 2, 1).detach().requires_grad_()
    values = _chunk_inputs(w, torch.zeros(2), torch.zeros(1))
    result = chunk.contiguous(values, chunk.prepare(values), 0)
    assert result.output.tolist() == [1.0, 1.0]
    result.output.sum().backward()
    torch.testing.assert_close(w.grad, torch.tensor([[0.0, 0.0], [2.0, 0.0]]), atol=0, rtol=0)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
@pytest.mark.parametrize("transform", ("make_dual", "jvp"))
def test_differentiating_forward_ad_uses_logical_coordinates(backend, transform):
    def run(p, t):
        if transform == "jvp":
            return torch.func.jvp(_read_second_coordinate, (p,), (t,))[1]
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(p, t)
            return torch.autograd.forward_ad.unpack_dual(_read_second_coordinate(dual)).tangent

    p = torch.tensor([3.0]).expand(2)
    tangent = torch.tensor([7.0]).expand(2).detach().requires_grad_()
    dy = _compile_counted(run, backend)(p, tangent)
    assert dy.item() == 7.0
    torch.testing.assert_close(torch.autograd.grad(dy, tangent)[0], torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
@pytest.mark.parametrize("transform", ("jvp", "vmap"))
def test_transformed_overlapping_mutation_raises(backend, transform):
    if transform == "jvp":

        def run(w):
            tangent = w.new_ones(1).expand_as(w)
            return torch.func.jvp(_mutate_first_coordinate, (w,), (tangent,))

        w = torch.tensor([3.0]).expand(2)
    else:
        run = torch.vmap(_mutate_first_coordinate)
        w = torch.ones(3, 1, requires_grad=True).expand(-1, 2)
    with pytest.raises(ValueError, match="internally overlapping carry"):
        _compile_counted(run, backend)(w)


@pytest.mark.parametrize(
    ("view", "tracks"),
    [
        (lambda a: a.detach(), False),
        (lambda a: a, True),
        (lambda a: a.view_as(a), True),
        (lambda a: a.int().float(), False),
        (torch.no_grad()(lambda a: a + 0), False),
        (torch.inference_mode()(lambda a: a + 0), False),
    ],
    ids=["detach", "input", "view", "integer", "no_grad", "inference"],
)
def test_mapped_compiled_mutation_after_expand(view, tracks):
    def run(a):
        return _mutate_first_coordinate(view(a).expand(2))

    scan = torch.vmap(torch.compile(run, backend="eager", fullgraph=True, dynamic=True))
    p = torch.full((3, 1), 3.0, requires_grad=True)
    if tracks:
        with pytest.raises(ValueError, match="internally overlapping carry"):
            scan(p)
    else:
        assert scan(p).tolist() == [6.0, 6.0, 6.0]


def test_mapped_compiled_mutation_ignores_metadata_inputs():
    def via_shape(a):
        carry = torch.ops.aten.view_as.default(a.detach(), a)
        return _mutate_first_coordinate(carry.expand(2))

    def via_factory(a):
        return _mutate_first_coordinate(a.new_ones(1).expand(2))

    p = torch.full((3, 1), 3.0, requires_grad=True)
    for run, expected in ((via_shape, 6.0), (via_factory, 2.0)):
        scan = torch.vmap(torch.compile(run, backend="eager", fullgraph=True, dynamic=True))
        assert scan(p).tolist() == [expected] * 3


@pytest.mark.parametrize("backend", (None, "eager"), ids=("uncompiled", "compiled"))
def test_mapped_mutation_with_metadata_keyword_first(backend):
    def run(a):
        carry = torch.ops.aten.view_as.default(other=a.detach(), self=a)
        return _mutate_first_coordinate(carry.expand(2))

    scan = torch.vmap(_compile_counted(run, backend))
    p = torch.full((3, 1), 3.0, requires_grad=True)
    with pytest.raises(ValueError, match="internally overlapping carry"):
        scan(p)


def test_mapped_compiled_mutation_of_carry_slice():
    scan = torch.vmap(_compile_counted(lambda w: _mutate_first_coordinate(w[:]), "eager"))
    w = torch.full((3, 1), 3.0, requires_grad=True).expand(-1, 2)
    assert scan(w.detach()).tolist() == [6.0] * 3
    with pytest.raises(ValueError, match="internally overlapping carry"):
        scan(w)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"))
def test_nested_mapped_two_chunk_readout(backend):
    chunk = ChunkUpdate(lambda w, x: (w, x + w[1]), 2, ("w", "x"))

    def run(w):
        values = _chunk_inputs(w, torch.arange(3.0), torch.zeros(1))
        return chunk.counted(chunk.prepare(values), torch.tensor(1), values, complete=False).output

    scan = _compile_counted(torch.vmap(torch.vmap(run)), backend)
    for shape in ((2, 3), (4, 2)):
        w = torch.randn(*shape, 1, requires_grad=True).expand(*shape, 2)
        y = scan(w)
        torch.testing.assert_close(y, torch.arange(3.0) + w[..., 1:])
        expected = torch.zeros_like(w)
        expected[..., 1] = 3
        torch.testing.assert_close(torch.autograd.grad(y.sum(), w)[0], expected)


@pytest.mark.parametrize("implicit", (True, False))
def test_counted_chunk_preserves_expanded_candidate_aliases(implicit):
    def step(w, x):
        w[0].add_(1)
        return w, w.view_as(x)

    chunk = ChunkUpdate(step, 1, ("w", "x"))
    source = torch.tensor([4.0]).expand(2)
    target = source if implicit else torch.empty(2)
    x = torch.zeros(1, 2)
    values = _chunk_inputs(source, x, x[:0])
    result = chunk.counted(
        chunk.prepare(values), torch.tensor(1), values, None if implicit else {**values, "w": target}
    )
    assert source.tolist() == ([5, 5] if implicit else [4, 4])
    assert target.tolist() == [5, 5]
    assert result.output.tolist() == [[5, 5]]


def test_counted_chunk_rejects_inconsistent_expanded_destination():
    chunk = ChunkUpdate(lambda w, x: (w + x[0], x), 1, ("w", "x"))
    source = torch.tensor([4.0]).expand(2)
    x = torch.tensor([[1.0, 2.0]])
    values = _chunk_inputs(source, x, x[:0])
    with pytest.raises(RuntimeError, match="agree across expanded destination axes"):
        chunk.counted(chunk.prepare(values), torch.tensor(1), values)
    assert source.tolist() == [4, 4]


@pytest.mark.parametrize("compiled", (False, True))
def test_counted_chunk_keeps_overlapping_unfold_coordinates(compiled):
    def step(w, x):
        w[0, 1].add_(8)
        return w, x + w[1, 0]

    chunk = ChunkUpdate(step, 1, ("w", "x"))

    def run(w, x):
        values = _chunk_inputs(w, x, x[:0])
        return chunk.counted(chunk.prepare(values), torch.tensor(2), values, complete=True).output

    scan = torch.compile(run, backend="eager", fullgraph=True, dynamic=True) if compiled else run
    for size in (3, 5):
        source = torch.arange(1.0, size + 1).unfold(0, 2, 1)
        assert scan(source, torch.zeros(2)).tolist() == [10, 18]
        assert source[:2].tolist() == [[1, 18], [18, 3]]


def test_counted_chunk_clones_interleaved_unfold_per_lane():
    chunk = ChunkUpdate(lambda w, x: (w, x + w[0, 1]), 1, ("w", "x"))
    plan = PreparedScan(chunk.step, 1)

    def run(w, x):
        values = _chunk_inputs(w, x, x[:0], length=x.new_zeros((), dtype=torch.long))
        return chunk.counted(plan, torch.tensor(2), values, {k: v for k, v in values.items() if k != "w"}).output

    w = torch.arange(6.0).reshape(3, 2).T.unfold(1, 2, 1)
    assert torch.vmap(run)(w, torch.zeros(2, 2)).tolist() == [[2, 2], [3, 3]]


def test_dynamic_counted_chunk_clones_transposed_carry():
    chunk = ChunkUpdate(lambda w, x: (w + 1, x + w[0, 0]), 2, ("w", "x"))
    plan = PreparedScan(chunk.step, 2)

    def run(w, x):
        values = _chunk_inputs(w, x, torch.zeros_like(x))
        return chunk.counted(plan, torch.tensor(1), values, complete=False).output

    compiled = torch.compile(run, backend="eager", fullgraph=True, dynamic=True)
    for width in (3, 5):
        w = torch.arange(2 * width).reshape(2, width).T
        x = torch.ones(1, width)
        torch.testing.assert_close(compiled(w, x), x)


def test_counted_chunk_clones_only_unique_expanded_coordinates():
    def step(w, x):
        assert w.untyped_storage().nbytes() == 2 * w.element_size()
        return w, x + w[1, 1]

    chunk = ChunkUpdate(step, 1, ("w", "x"))
    stride = 1 << 20
    w = torch.zeros(stride + 1).as_strided((2, 2), (0, stride))
    rows, valid = torch.ones(1), torch.tensor(1)
    dest = {"_pending_rows_x": rows[:0], "_pending_length": torch.tensor(0)}
    values = {**dest, "w": w, "x": rows}
    plan = chunk.prepare(values)
    with MemoryTrace() as usage:
        result = chunk.counted(plan, valid, values, dest)
    torch.testing.assert_close(result.output, rows)
    assert usage.peak <= 6 << 10


@pytest.mark.parametrize("backend", ("eager", "aot_eager"))
def test_known_incomplete_chunk_compiles_for_separate_and_aliased_pages(backend):
    chunk = ChunkUpdate(lambda w, x: (w + 1, x + w), 2, ("w", "x"))
    plan = PreparedScan(chunk.step, 2)

    def run(w, target):
        x = torch.zeros_like(w)
        values = _chunk_inputs(w, x, x.clone())
        return chunk.counted(plan, torch.tensor(1), values, {**values, "w": target}, complete=False).output

    compiled = torch.compile(run, backend=backend, fullgraph=True)
    source = torch.tensor([[1.0, 2.0]])
    for target in (torch.empty_like(source), source, source.view(1, -1), torch.zeros_like(source)):
        output = compiled(source, target)
        torch.testing.assert_close((output, target), (source, source), rtol=0, atol=0)
        assert source._version == 0


@pytest.mark.parametrize("transposed", (True, False), ids=("transposed", "detached"))
def test_incomplete_counted_chunk_compiles_with_carry_view(transposed):
    def step(w, x):
        return w + 1, x @ w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    plan = PreparedScan(step, 2)

    def run(w, count):
        x = w.new_ones((1, 2))
        values = _chunk_inputs(w, x, torch.zeros_like(x), length=count.new_zeros(()))
        target = w.T if transposed else w.detach()
        return chunk.counted(plan, count, values, {**values, "w": target}, complete=False).output

    source = torch.arange(4.0).view(2, 2)
    expected = source.clone()
    output = torch.compile(run, backend="eager", fullgraph=True)(source, torch.tensor(1))
    torch.testing.assert_close(source.T if transposed else source, expected, atol=0, rtol=0)
    if not transposed:
        assert source._version == 0
    torch.testing.assert_close(output, expected.sum(0, keepdim=True), atol=0, rtol=0)


def test_capturing_an_implicit_carry_write_preserves_version():
    from pllm.execution.torch_private import counted_carry_write

    source = torch.ones(1)
    leaf = torch.ones_like(source, requires_grad=True)
    saved = (leaf * source).sum()
    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch("torch.cuda.device"),
        patch("torch.cuda.is_current_stream_capturing", return_value=True),
        pytest.raises(
            RuntimeError, match="Capturing an implicit carry write needs a known chunk completion or a private page"
        ),
    ):
        if counted_carry_write(source, source, torch.tensor(0), None):
            source.copy_(torch.zeros_like(source))
    assert source._version == 0
    saved.backward()
    torch.testing.assert_close(leaf.grad, torch.ones_like(source), atol=0, rtol=0)


def test_fake_tracing_requires_completion_for_an_implicit_carry():
    chunk = ChunkUpdate(_increment_carry, 2, ("w", "x"))
    plan = PreparedScan(_increment_carry, 2)

    def run(w, count):
        values = _chunk_inputs(w, w.new_ones((1, 1)), w.new_zeros((1, 1)), length=count.new_zeros(()))
        return chunk.counted(plan, count, values).trained_rows

    source = torch.ones(1)
    leaf = torch.ones_like(source, requires_grad=True)
    saved = (leaf * source).sum()
    with pytest.raises(RuntimeError, match="known chunk completion"):
        make_fx(run, tracing_mode="fake")(source, torch.tensor(0))
    assert source._version == 0
    saved.backward()
    torch.testing.assert_close(leaf.grad, source)


def test_counted_scan_admission_includes_speculative_carry():
    from pllm.execution.scan import execute_scan, prepare_scan

    def step(w, x):
        return w.add_(1), x

    carry, rows, count = torch.zeros(1024, 1024), torch.ones(2), torch.tensor(2)
    # Exercise CUDA plan selection with real CPU tensors and no library scratch.
    limited = ScanContext(TensorPolicy(False), 2, torch.device("cuda"), 12 << 20, blas_workspace_bytes=0)
    prepare = limited.bind(prepare_scan)
    with pytest.raises(ValueError, match="increase the scan execution budget"):
        prepare(step, carry, (rows,), 1, valid_rows=count)
    with pytest.raises(ValueError, match="increase the scan execution budget"):
        prepare(step, carry, (rows,), 1, valid_rows=count, preserve_source=True)

    chunk = ChunkUpdate(step, 1, ("w", "x"))
    values = _chunk_inputs(carry, rows, rows[:0])
    with pytest.raises(ValueError, match="increase the scan execution budget"):
        limited.bind(chunk.prepare)(values)
    funded = ScanContext(TensorPolicy(False), 2, torch.device("cuda"), 16 << 20, blas_workspace_bytes=0)
    plan = funded.bind(chunk.prepare)(values)
    with MemoryTrace() as trace:
        execute_scan(plan, carry, (rows,), (), count, preserve_source=True)
    assert (15 << 20) <= plan.workspace == trace.peak <= (16 << 20)


class NoScalarRead(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func != torch.ops.aten._local_scalar_dense.default
        return func(*args, **(kwargs or {}))


def test_program_overlay_applies_private_chunk_without_scalar_reads():
    math = (
        DenseUpdate(DenseUpdateConfig((SCAN_TARGET,), chunk_size=2))
        .build(scan_facts(torch.device("cpu"), torch.float32))
        .overlay_math
    )
    batch = Mock()
    batch.for_resource.return_value = batch
    identity = RequestIdentity("private", 0, 0)

    def run(delta, inputs, targets, length):
        fields = (delta, torch.zeros_like(inputs), torch.zeros_like(targets), length)
        batch.roots = (fields,)
        overlay = ProgramOverlay(math, batch, batch, Mock())
        overlay.fields = fields
        overlay.pending = [
            ProjectionOperands(
                identity, SCAN_TARGET, HiddenPhase.PREFILL, inputs, targets, delta, length.bool(), inputs
            )
        ]
        overlay.apply_updates()
        return overlay.results[0].update.trained_rows, delta

    inputs, targets = torch.ones(2, 7), torch.ones(2, 5)

    def args():
        return torch.zeros(5, 7), inputs, targets, torch.tensor(0)

    with NoScalarRead():
        eager = run(*args())
        traced = make_fx(run, tracing_mode="fake")(*args())
        replay = traced(*args())
    for trained, delta in (eager, replay):
        assert trained.item() == 2
        torch.testing.assert_close(delta, torch.full_like(delta, 0.002), atol=0, rtol=0)


@pytest.mark.parametrize("grad_enabled", (False, True))
def test_site_memory_one_keeps_count_on_device(device, grad_enabled):
    from pllm.execution.residual_state_schedule import StepMemorySchedule
    from pllm.testing import compile_execution

    class BufferedCarry(pllm.Workload):
        memory = pllm.RequestState({"carry": (1,)})

        @pllm.custom_residual(site="mlp", layers=(0,), state="memory", chunk=2)
        def step(self, x, y, carry=pllm.parameter("memory", "carry")):
            return x + carry, carry + y.sum()

    x = torch.ones((2, 1, 1), device=device)
    count = torch.ones(2, dtype=torch.long, device=device)
    values = dict(
        carry=x[:, 0].clone(),
        _pending_rows_x=x.clone(),
        _pending_rows_y=x.clone(),
        _pending_length=count.new_tensor([0, 1]),
    )
    with compile_execution(BufferedCarry(), backend_facts(1, layer_count=1)) as execution:
        (rewrite,) = execution.math.model_sites
        schedule = StepMemorySchedule(rewrite, execution.arena, 2, 2)
        with torch.set_grad_enabled(grad_enabled), NoScalarRead():
            mapped = torch.vmap(schedule._buffered_one, in_dims=(0, 0, 0, 0, None))
            traced = make_fx(lambda *args: mapped(*args), tracing_mode="fake")(values, x, x, count, {})
            fields, output = traced(values, x, x, count, {})
    torch.testing.assert_close(values["_pending_length"], count.new_tensor([0, 1]))
    torch.testing.assert_close(fields["carry"], x.new_tensor([[1.0], [3.0]]), atol=0, rtol=0)
    torch.testing.assert_close(output, 2 * x, atol=0, rtol=0)


def _decode_overlay(math, pools, lanes):
    staging = (
        patch("pllm.execution.overlay_batch.PinnedStaging", CPUStaging)
        if pools[0].device.type == "cpu"
        else nullcontext()
    )
    with staging:
        return DecodeOverlay(
            math, 0, pools, {}, lanes, TensorPolicy(), math.keys, track_tail=lambda i: TailBounds(pools[i])
        )


@pytest.mark.parametrize("layout", ("expanded", "transposed"))
def test_decode_completion_publishes_strided_carry(device, layout):
    math = (
        DenseUpdate(DenseUpdateConfig((SCAN_TARGET,), chunk_size=2))
        .build(backend_facts(1, targets={SCAN_TARGET: (4, 4)}))
        .overlay_math
    )
    pools = tuple(torch.zeros((2, *shape), device=device) for shape in ((4, 4), (2, 4), (2, 4), ()))
    decode = _decode_overlay(math, pools, 1)

    def step(w, x, y):
        return (x.sum().expand_as(w) if layout == "expanded" else w.T), x

    decode.plan = PreparedScan(step, 2)
    decode.table[:4].zero_()
    decode.table[4:8].fill_(1)
    pools[0][0].copy_(torch.arange(16, device=device).view(4, 4))
    pools[1][1].fill_(2)
    expected = pools[0][0].new_full((4, 4), 16) if layout == "expanded" else pools[0][0].T.clone()

    def publish(source, *args):
        assert source[0].is_contiguous()
        copy_pages(source, *args)

    with patch("pllm.execution.overlay_batch.copy_pages", publish):
        decode.complete_row(0, torch.tensor(True, device=device), ())
    torch.testing.assert_close(pools[0][1], expected, atol=0, rtol=0)


@pytest.mark.parametrize("read", ("local", "coupled", "broadcast"))
def test_decode_readout_narrows_only_independent_rows(read):
    """A mean over rows and a row-shaped constant must retain full-chunk execution."""
    from pllm.execution.scan_analysis import row_readout

    def step(carry, inputs):
        output = inputs @ carry
        if read == "coupled":
            output = output + inputs.mean(0)
        elif read == "broadcast":
            output = output + carry
        return carry, output

    carry, inputs = torch.randn(4, 4), torch.randn(4, 4)
    specs = tuple((value.shape, value.stride(), value.dtype, value.device) for value in (carry, inputs))
    selected = row_readout(step, specs, 1)
    assert (selected is not None) == (read == "local")
    if selected is not None:
        torch.testing.assert_close(selected(carry, inputs[-1:]), step(carry, inputs)[1][-1:])


@pytest.mark.parametrize("dense", (False, True))
def test_decode_graph_only_scans_completing_lanes(device, dense):
    """A fresh carry can inherit on one replay and be overwritten on the next."""
    from pllm.execution.scan_analysis import DenseReadout
    from pllm.execution.step_capture import capture_graph

    math = (
        DenseUpdate(DenseUpdateConfig((SCAN_TARGET,), chunk_size=3, tokens="all", visibility="exact"))
        .build(backend_facts(1, targets={SCAN_TARGET: (1, 1)}))
        .overlay_math
    )
    pools = (
        torch.zeros(4, 1, 1, device=device),
        torch.zeros(4, 3, 1, device=device),
        torch.zeros(4, 3, 1, device=device),
        torch.zeros(4, dtype=torch.long, device=device),
    )
    carry, inputs, targets, lengths = pools
    calls = torch.zeros((), device=device)

    def step(state, x, y):
        calls.add_(1)
        return state + y.T @ x, x @ state.T

    # This test supplies the device slot table directly, including a padded third lane.
    decode = _decode_overlay(math, pools, 3)
    decode.plan = PreparedScan(step, 3)
    decode.read_full = lambda state, x, y: x @ state.T
    if dense:
        decode.dense_readout = DenseReadout(0, False)
    decode.table[:4] = torch.tensor([0, 1, 0], device=device)
    decode.table[4:8] = torch.tensor([2, 3, -1], device=device)
    decode.table[-1] = torch.tensor([1, 1, 0], device=device)
    carry[:2, 0, 0] = torch.tensor([2.0, 5.0], device=device)
    x = torch.tensor([[3.0], [4.0], [0.0]], device=device)
    y = x + 1
    empty = x[:0]

    def body():
        return decode.run(x, y, empty, empty)

    if device.type == "cuda":
        graph, output, _ = capture_graph(device, body)
    for i, pending in enumerate(((2, 0), (1, 2), (2, 2), (0, 0))):
        decode.table[8:10].fill_(10 + i)
        if i == 0:
            for pool in pools:
                pool[2:].fill_(99)
        lengths[:2] = torch.tensor(pending, device=device)
        inputs[:2].zero_()
        targets[:2].zero_()
        for lane, n in enumerate(pending):
            inputs[lane, :n].fill_(2)
            targets[lane, :n].fill_(3)
        incoming = tuple(pool[:2].clone() for pool in pools)
        calls.zero_()
        if device.type == "cuda":
            graph.replay()
            assert int(calls) == pending.count(2)
        else:
            output = body()
        torch.testing.assert_close(output[:2], x[:2] * incoming[0][:, 0])
        for lane, n in enumerate(pending):
            complete = n + 1 == 3
            dst = lane + 2
            expected = incoming[0][lane] + (6 * n + y[lane] * x[lane] if complete else 0)
            torch.testing.assert_close(carry[dst], expected)
            assert int(lengths[dst]) == (n + 1) % 3
            for old, pool, row in ((incoming[1], inputs, x), (incoming[2], targets, y)):
                tail = torch.zeros_like(pool[dst])
                if not complete:
                    tail[:n].copy_(old[lane, :n])
                    tail[n].copy_(row[lane])
                torch.testing.assert_close(pool[dst], tail)
        torch.testing.assert_close(tuple(pool[:2] for pool in pools), incoming)

    # Abort a second visit to this allocation after the row write but before its bound is recorded.
    from pllm.kernels import page_copy

    if device.type == "cpu":
        original_write = page_copy._write_tail_cpu

        def interrupted_write(*args):
            original_write(*args)
            raise RuntimeError("interrupted append")

        fault = patch("pllm.kernels.page_copy._write_tail_cpu", interrupted_write)
    else:

        def interrupted_commit(*args):
            raise RuntimeError("interrupted append")

        fault = patch("pllm.kernels.page_copy._launch_commit_tail_bounds", interrupted_commit)

    lane = slice(0, 1)
    with fault, pytest.raises(RuntimeError, match="interrupted"):
        decode.append(1, lane, x[:1], torch.ones_like(lengths[:1]))
    torch.testing.assert_close(inputs[2, 1], x[0])
    decode.table[8, 0].add_(1)
    decode.append(1, lane, x[:1], torch.zeros_like(lengths[:1]))
    torch.testing.assert_close(inputs[2, 1:], torch.zeros_like(inputs[2, 1:]))


def test_decode_append_touches_only_prefix_and_stale_rows(device):
    from pllm.kernels.page_copy import append_tail

    # A guard row between pages also catches a flattened copy that ignores the page stride.
    storage = torch.full((4, 1025, 17), -9.0, device=device)
    pages = storage[:, :-1]
    pages[0, :2].fill_(3)
    original = storage.clone()
    rows = torch.arange(17 * 3, device=device, dtype=pages.dtype).reshape(17, 3).T
    bounds = torch.tensor([[-1, 0], [9, 5], [10, 3], [-1, 0]], dtype=torch.long, device=device)
    src, dst, lengths, gens = torch.tensor([[0, 2, 0], [1, 2, -1], [2, 1, 0], [10, 10, 10]], device=device)
    # Strided destination slices must obey logical indexing rather than reading adjacent storage.
    strided_dst = torch.tensor([1, 3, 2, 3, -1, 3], device=device)[::2]
    append_tail(pages, rows, bounds, src, strided_dst, lengths, gens)
    expected = original.clone()
    expected[1, :2] = 3
    expected[1, 2] = rows[0]
    expected[1, 3:5] = 0
    expected[2, 1] = rows[1]
    expected[2, 2] = 0
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)
    assert bounds.tolist() == [[-1, 0], [10, 3], [10, 2], [-1, 0]]


def test_overlay_tile_clears_padded_counts_across_staging_rotation():
    """Shrinking active request counts across PinnedStaging rotation must not leak stale row counts into padding."""
    from pllm.execution.overlay_batch import OverlayTile

    q_target = Projection("q_proj", 0)
    facts = backend_facts(6, device="cpu", pages=6, memory_bytes=65536, max_rows=8, targets={q_target: (6, 6)})
    math = GatedDeltaWorkload(GatedDeltaConfig((q_target,), head_width=3, chunk_size=3)).build(facts).overlay_math
    assert math is not None
    pools = (
        torch.zeros(6, 2, 3, 3),
        torch.zeros(6, 2, 6),
        torch.zeros(6, dtype=torch.long),
    )
    pools[2][:2] = torch.tensor([2, 2])
    base = torch.zeros(6, 6)

    def item(name: str, index: int) -> ProjectionOperands:
        return ProjectionOperands(
            RequestIdentity(name, index, 0),
            q_target,
            HiddenPhase.PREFILL,
            torch.ones(1, 6),
            torch.ones(1, 6),
            base,
            torch.tensor(False),
            torch.empty(0, 0),
        )

    tile = OverlayTile(math, pools, item("a", 0), states=4, rows=4, train=True, invariants={})
    assert tile.batchable
    for _ in range(2):
        reads = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int64)
        writes = np.array([[2, 3], [2, 3], [2, 3]], dtype=np.int64)
        tile.run((item("a", 0), item("b", 1)), reads, writes, pools, None, {})
    # Third call reuses staging slot 0 with only 1 active request; lane 1 must have count 0.
    pools[2][1] = 2
    out = tile.run(
        (item("a", 0),), np.zeros((3, 1), dtype=np.int64), np.full((3, 1), 4, dtype=np.int64), pools, None, {}
    )
    assert len(out) == 1
    assert int(tile.table[-1, 1]) == 0
