"""The production In-Place TTT overlay runs a bound region scan with page publication.

Its outputs match the workload's own chunk transition bitwise on CPU and CUDA, and
the measured region-tuning policy is signed into the backend facts.
"""

import gc
import multiprocessing
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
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
from pllm.execution.cuda_graph import conditional_graph_pool, device_branch
from pllm.execution.overlay_task import ChunkUpdate, ProgramOverlay
from pllm.execution.ptts.state_refs import StateRefs
from pllm.execution.scan import ScanContext, ScanTemplate
from pllm.execution.scan_analysis import analyze
from pllm.execution.torch_private import (
    MemoryTrace,
    captured_blas,
    conditional_node,
    cuda_graph_bindings,
    cuda_graph_pool_bytes,
    load_graph_extension,
    tensor_has_overlap,
)
from pllm.testing import RequestIdentity, backend_facts
from test.dense_update import DenseUpdate, DenseUpdateConfig
from test.workloads.test_inplace_ttt import projection_input

TARGET = Projection("down_proj", 0)


def facts_for(device, dtype):
    return backend_facts(
        7,
        device=device.type,
        pages=4,
        memory_bytes=65536,
        max_rows=8,
        dtype=dtype,
        targets={TARGET: (7, 5)},
    )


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


@pytest.mark.parametrize(
    "device,dtype", (("cpu", torch.float32), pytest.param("cuda:0", torch.bfloat16, marks=pytest.mark.gpu))
)
@pytest.mark.parametrize("numerics", (False, True))
def test_bound_scan_matches_original_chunk_math_bitwise(device, dtype, numerics):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device(device)
    workload = DenseUpdate(DenseUpdateConfig((TARGET,), chunk_size=3, learning_rate=0.017, tokens="all"))
    facts = facts_for(device, dtype)
    facts = replace(facts, timeline=replace(facts.timeline, tensor_policy=TensorPolicy(numerics)))
    execution = workload.compile_backend(facts).execution
    reference_transition = ScanContext(TensorPolicy(False), 8, device).bind(workload.build(facts).overlay_math.function)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    identity = RequestIdentity("region", 0, 0)
    (ref,) = execution.admit((identity,), stream)
    reference = tuple(t.clone() for t in execution.snapshot(ref, stream))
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
        expected = reference_transition(
            delta=reference[0],
            inputs=hidden,
            targets=desired,
            _pending_rows_inputs=reference[1],
            _pending_rows_targets=reference[2],
            _pending_length=reference[3],
        )
        operand = ProjectionOperands(
            identity,
            TARGET,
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
        torch.testing.assert_close(got.output, expected.output, **tolerance)
        assert (got.changed, got.update_count, got.trained_rows, got.metrics) == (
            expected.changed,
            expected.update_count,
            expected.trained_rows,
            expected.metrics,
        )
        assert result.before_ref == ref and result.after_ref.version_id == ref.version_id + 1
        ref = result.after_ref
        for a, b in zip(execution.snapshot(ref, stream), reference, strict=True):
            torch.testing.assert_close(a, b, **tolerance)
    execution.retire((identity,))
    assert execution.arena.active_states == 0


def test_production_tuning_policy_is_signed_into_worker_facts():
    workload = DenseUpdate(DenseUpdateConfig((TARGET,), chunk_size=3))
    options = pllm.ExecutionOptions(
        allow_numerical_transforms=False, tuning="measured", execution_peak_budget_bytes=1 << 20
    )
    facts, _ = workload.specialize(facts_for(torch.device("cpu"), torch.float32), options)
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


@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)))
def test_scan_matches_the_serial_loop_including_carry_views(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")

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

    if device == "cpu":
        return
    generator = torch.Generator(device=device).manual_seed(315)
    carry = torch.randn(11, 13, device=device, generator=generator) * 0.01
    x = torch.randn(20, 13, device=device, generator=generator)
    y = torch.randn(20, 11, device=device, generator=generator)
    workload = DenseUpdate(DenseUpdateConfig((TARGET,), chunk_size=4, learning_rate=0.013))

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
    from pllm.workloads.gated_delta import GatedDeltaConfig, GatedDeltaWorkload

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


def test_counted_active_scan_keeps_row_view_of_carry():
    def step(carry, row):
        carry.add_(1)
        return carry + row[0], row.clone()

    carry = torch.ones(1)
    updated, (readout,) = pllm.scan(step, carry=carry, over=(carry.view(1, 1),), chunk=1, valid_rows=torch.tensor(1))
    torch.testing.assert_close(updated, torch.tensor([4.0]), atol=0, rtol=0)
    torch.testing.assert_close(readout, torch.tensor([[2.0]]), atol=0, rtol=0)


def test_mapped_counted_active_scan_keeps_row_view_of_carry(device_name):
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def step(carry, row):
        carry.add_(1)
        return carry + row[0], row.clone()

    def one(carry, count):
        return pllm.scan(step, carry=carry, over=(carry.view(1, 1),), chunk=1, valid_rows=count)

    carry, (readout,) = torch.vmap(one)(
        torch.ones(2, 1, device=device_name), torch.ones(2, dtype=torch.long, device=device_name)
    )
    torch.testing.assert_close(carry, carry.new_full((2, 1), 4.0), rtol=0, atol=0)
    torch.testing.assert_close(readout, carry.new_full((2, 1, 1), 2.0), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ("eager", "aot_eager"))
def test_compiled_scan_keeps_inplace_row_alias(backend):
    def step(carry, row):
        carry.add_(1)
        return carry + row[0], row.clone()

    def one(carry, count):
        return pllm.scan(step, carry=carry, over=(carry.view(1, 1),), chunk=1, valid_rows=count)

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
    from pllm.execution.scan import prepare_scan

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
        values = {
            "w": x[0].clone(),
            "x": x,
            "_pending_rows_x": x[:1],
            "_pending_length": x.new_zeros((), dtype=torch.long),
        }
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
def test_counted_scan_accepts_sparse_invariant(count, device_name):
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    matrix = torch.tensor([[0.0, 3.0], [2.0, 0.0]], device=device_name).to_sparse()
    rows = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device_name)
    carry = torch.tensor([2.0, 5.0], device=device_name)

    def step(c, row, weight):
        readout = c + torch.sparse.mm(weight, row.T).flatten()
        return readout, readout

    state, readouts = pllm.scan(
        step,
        carry=carry,
        over=(rows,),
        invariants=(matrix,),
        chunk=1,
        valid_rows=torch.tensor(count, device=device_name),
    )
    expected = carry
    for i, row in enumerate(rows):
        output = expected + matrix.to_dense() @ row
        torch.testing.assert_close(readouts[i], output, atol=0, rtol=0)
        if i < count:
            expected = output
    torch.testing.assert_close(state, expected, atol=0, rtol=0)


def test_prepared_counted_cpu_scan_compiles_fullgraph():
    from pllm.execution.scan_execution import PreparedScan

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
    values = {"w": source, "x": x, "_pending_rows_x": torch.zeros(3, 1), "_pending_length": torch.tensor(0)}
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
    def step(w, x):
        return w.add_(1), x + w

    chunk = ChunkUpdate(step, 4, ("w", "x"))
    leaf = torch.ones(1, requires_grad=True)
    source = leaf * 2
    saved = source.square()
    version = source._version
    values = {
        "w": source,
        "x": torch.ones(1, 1),
        "_pending_rows_x": torch.zeros(3, 1),
        "_pending_length": torch.tensor(0),
    }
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
    from pllm.execution.scan_execution import PreparedScan

    def step(w, x):
        return w.add_(1), x + w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    plan = PreparedScan(step, chunk.chunk)

    def one(w, x, count):
        values = {"w": w, "x": x, "_pending_rows_x": x.new_zeros((1, 1)), "_pending_length": count.new_zeros(())}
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


def test_incomplete_implicit_carry_saved_for_another_gradient(device_name):
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def step(w, x):
        return w.add_(1), x + w

    source = torch.ones(1, device=device_name)
    leaf = torch.ones_like(source, requires_grad=True)
    saved = (leaf * source).sum()
    chunk = ChunkUpdate(step, 2, ("w", "x"))
    values = {
        "w": source,
        "x": source.new_ones((1, 1)),
        "_pending_rows_x": source.new_zeros((1, 1)),
        "_pending_length": source.new_zeros((), dtype=torch.long),
    }
    result = chunk(**values)
    assert not result.changed and source._version == 0
    saved.backward()
    torch.testing.assert_close(leaf.grad, source)


@pytest.mark.parametrize("fullgraph,private_page", ((True, False), (False, False), (True, True)))
def test_compiled_counted_chunk_with_implicit_destination(fullgraph, private_page):
    from torch._dynamo.exc import Unsupported, UserError

    from pllm.execution.scan_execution import PreparedScan

    def step(w, x):
        return w.add_(1), x + w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    plan = PreparedScan(step, 2)

    def run(source, count):
        values = {
            "w": source,
            "x": source.new_ones((2, 1)),
            "_pending_rows_x": source.new_zeros((1, 1)),
            "_pending_length": count.new_zeros(()),
        }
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
    def step(w, x):
        return w.add_(1), x + w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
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
    values = {
        "w": source,
        "x": source.new_ones((1, *source.shape)),
        "_pending_rows_x": source.new_zeros((1, *source.shape)),
        "_pending_length": torch.tensor(0),
    }
    result = chunk.counted(chunk.prepare(values), torch.tensor(1), values, {**values, "w": target})
    assert int(result.trained_rows) == 0
    torch.testing.assert_close(target, expected, atol=0, rtol=0)


def test_empty_mapped_chunk_copies_between_rows_and_columns():
    from pllm.execution.scan_execution import PreparedScan

    def step(w, x):
        return w + 1, x + w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    plan = PreparedScan(step, 2)

    def one(w, target, x, count):
        values = {"w": w, "x": x, "_pending_rows_x": torch.zeros_like(x), "_pending_length": count.new_zeros(())}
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
    values = {
        "w": source,
        "x": torch.ones(1, 2),
        "_pending_rows_x": torch.zeros(3, 2),
        "_pending_length": torch.tensor(0),
    }
    assert chunk.readout(values) is not None
    result = chunk.contiguous(values, chunk.prepare(values), 0, {**values, "w": target})
    assert int(result.trained_rows) == 0
    torch.testing.assert_close(target, expected, atol=0, rtol=0)
    torch.testing.assert_close(result.output, values["x"] @ expected, atol=0, rtol=0)


def test_contiguous_tail_reads_transposed_updated_carry():
    def step(w, x):
        return w.T, x + w.reshape(-1)[:2]

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    values = {
        "w": torch.arange(4.0).view(2, 2),
        "x": torch.arange(6.0).view(3, 2),
        "_pending_rows_x": torch.zeros(1, 2),
        "_pending_length": torch.tensor(0),
    }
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
    values = {"w": source, "x": x, "_pending_rows_x": torch.zeros(1, 2), "_pending_length": torch.tensor(0)}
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
    values = {
        "w": torch.zeros_like(bias),
        "bias": bias,
        "x": x,
        "_pending_rows_x": torch.zeros(1, 2),
        "_pending_length": torch.tensor(0),
    }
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
    values = {
        "w": torch.tensor(0.0),
        "x": x,
        "b": torch.from_numpy(array),
        "_pending_rows_x": torch.zeros(1, 2),
        "_pending_length": torch.tensor(0),
    }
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
    values = {"w": source, "x": x, "_pending_rows_x": torch.zeros_like(x), "_pending_length": torch.tensor(0)}
    assert source.stride() != target.stride()
    chunk.counted(chunk.prepare(values), torch.tensor(1), values, {**values, "w": target}, complete=False)
    assert a._version == 0
    saved.backward()
    torch.testing.assert_close(leaf.grad, source, rtol=0, atol=0)


def test_counted_chunk_materializes_invariant_readout_before_publishing():
    chunk = ChunkUpdate(lambda w, x, bias: (w + 10, bias.view_as(x)), 2, ("w", "x"), ("bias",))
    bias = torch.arange(4.0).reshape(2, 2)
    x = torch.zeros_like(bias)
    values = {
        "w": x.clone(),
        "x": x,
        "bias": bias,
        "_pending_rows_x": torch.zeros(1, 2),
        "_pending_length": torch.tensor(0),
    }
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
    values = {"w": source, "x": x, "_pending_rows_x": torch.zeros_like(x), "_pending_length": torch.tensor(0)}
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
    values = {
        "w": torch.ones(1),
        "x": torch.ones(1),
        "bias": torch.ones(1),
        "_pending_rows_x": torch.zeros(2),
        "_pending_length": torch.tensor(0),
    }
    leaf = values[operand].requires_grad_()
    result = chunk.contiguous(values, chunk.prepare(values), 0)
    assert torch.autograd.grad(result.output.sum(), leaf)[0].item() == 7.0


def test_contiguous_tail_rechecks_cached_readout_weight():
    weight = torch.tensor(2.0)
    chunk = ChunkUpdate(lambda w, x: (w, x + _SevenfoldBackward.apply(weight)), 2, ("w", "x"))

    def run():
        values = {
            "w": torch.tensor(1.0),
            "x": torch.ones(1),
            "_pending_rows_x": torch.zeros(2),
            "_pending_length": torch.tensor(0),
        }
        return chunk.contiguous(values, chunk.prepare(values), 0).output

    assert run().item() == 3.0
    weight.requires_grad_()
    assert torch.autograd.grad(run().sum(), weight)[0].item() == 7.0


def test_contiguous_tail_preserves_custom_backward_on_updated_carry():
    weight = torch.tensor(2.0)

    def step(w, x):
        return w + weight, x + _SevenfoldBackward.apply(w)

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    values = {
        "w": torch.tensor(1.0),
        "x": torch.ones(3),
        "_pending_rows_x": torch.zeros(2),
        "_pending_length": torch.tensor(0),
    }
    # A readout prepared while the weight is frozen remains cached when it starts training.
    assert chunk.readout(values) is not None
    weight.requires_grad_()
    result = chunk.contiguous(values, chunk.prepare(values), 0)
    assert result.output.tolist() == [2, 2, 4]
    assert torch.autograd.grad(result.output[-1], weight)[0].item() == 7.0


def test_incomplete_contiguous_tail_reads_differentiable_carry():
    chunk = ChunkUpdate(lambda w, x: (w + 1, x * w), 2, ("w", "x"))
    source = torch.tensor(2.0, requires_grad=True)
    values = {
        "w": source,
        "x": torch.tensor([3.0]),
        "_pending_rows_x": torch.zeros(1),
        "_pending_length": torch.tensor(0),
    }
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
        values = {"w": w, "x": x, "_pending_rows_x": torch.zeros_like(x), "_pending_length": torch.tensor(0)}
        return chunk.counted(chunk.prepare(values), torch.tensor(1), values, complete=False).output

    leaf = torch.arange(3.0).unfold(0, 2, 1).detach().requires_grad_()
    scan = torch.compile(run, backend=backend, fullgraph=True, dynamic=True) if backend else run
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
    values = {"w": w, "x": torch.zeros(1), "_pending_rows_x": torch.zeros(1), "_pending_length": torch.tensor(0)}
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
    readout = _read_second_coordinate
    scan = (
        torch.compile(readout, backend=backend, fullgraph=True, dynamic=True, isolate_recompiles=True)
        if backend
        else readout
    )
    output = scan(w2)
    assert output.item() == 3.0
    output.sum().backward()
    torch.testing.assert_close(root.grad, torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=0, rtol=0)


@pytest.mark.parametrize("backend", (None, "eager", "aot_eager"), ids=("uncompiled", "eager", "aot_eager"))
def test_dense_carry_preserves_sparse_leaf_gradient(backend):
    sparse = torch.tensor([3.0, 4.0]).to_sparse().requires_grad_()
    w = sparse.to_dense()
    readout = _read_second_coordinate
    scan = (
        torch.compile(readout, backend=backend, fullgraph=True, dynamic=True, isolate_recompiles=True)
        if backend
        else readout
    )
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

    chunk = ChunkUpdate(step, 2, ("w", "x"))

    def run(w):
        values = {"w": w, "x": torch.zeros(1), "_pending_rows_x": torch.zeros(1), "_pending_length": torch.tensor(0)}
        return chunk.counted(chunk.prepare(values), torch.tensor(1), values, complete=False).output

    scan = torch.compile(run, backend=backend, fullgraph=True, dynamic=True) if backend else run
    base = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
    w = base.unfold(0, 2, 1)
    with pytest.raises(ValueError, match="internally overlapping carry"):
        scan(w)
    with torch.no_grad():
        assert scan(w).item() == 6.0


def test_complete_contiguous_chunk_preserves_unfolded_leaf_gradient():
    chunk = ChunkUpdate(lambda w, x: (w, x + w[1, 0]), 2, ("w", "x"))
    w = torch.arange(3.0).unfold(0, 2, 1).detach().requires_grad_()
    values = {"w": w, "x": torch.zeros(2), "_pending_rows_x": torch.zeros(1), "_pending_length": torch.tensor(0)}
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
        values = {"w": w, "x": torch.arange(3.0), "_pending_rows_x": torch.zeros(1), "_pending_length": torch.tensor(0)}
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
    values = {"w": source, "x": x, "_pending_rows_x": x[:0], "_pending_length": torch.tensor(0)}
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
    values = {"w": source, "x": x, "_pending_rows_x": x[:0], "_pending_length": torch.tensor(0)}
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
        values = {"w": w, "x": x, "_pending_rows_x": x[:0], "_pending_length": torch.tensor(0)}
        return chunk.counted(chunk.prepare(values), torch.tensor(2), values, complete=True).output

    scan = torch.compile(run, backend="eager", fullgraph=True, dynamic=True) if compiled else run
    for size in (3, 5):
        source = torch.arange(1.0, size + 1).unfold(0, 2, 1)
        assert scan(source, torch.zeros(2)).tolist() == [10, 18]
        assert source[:2].tolist() == [[1, 18], [18, 3]]


def test_counted_chunk_clones_interleaved_unfold_per_lane():
    from pllm.execution.scan_execution import PreparedScan

    chunk = ChunkUpdate(lambda w, x: (w, x + w[0, 1]), 1, ("w", "x"))
    plan = PreparedScan(chunk.step, 1)

    def run(w, x):
        values = {"w": w, "x": x, "_pending_rows_x": x[:0], "_pending_length": x.new_zeros((), dtype=torch.long)}
        return chunk.counted(plan, torch.tensor(2), values, {k: v for k, v in values.items() if k != "w"}).output

    w = torch.arange(6.0).reshape(3, 2).T.unfold(1, 2, 1)
    assert torch.vmap(run)(w, torch.zeros(2, 2)).tolist() == [[2, 2], [3, 3]]


def test_dynamic_counted_chunk_clones_transposed_carry():
    from pllm.execution.scan_execution import PreparedScan

    chunk = ChunkUpdate(lambda w, x: (w + 1, x + w[0, 0]), 2, ("w", "x"))
    plan = PreparedScan(chunk.step, 2)

    def run(w, x):
        values = {"w": w, "x": x, "_pending_rows_x": torch.zeros_like(x), "_pending_length": torch.tensor(0)}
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
    from pllm.execution.scan_execution import PreparedScan

    chunk = ChunkUpdate(lambda w, x: (w + 1, x + w), 2, ("w", "x"))
    plan = PreparedScan(chunk.step, 2)

    def run(w, target):
        x = torch.zeros_like(w)
        values = {"w": w, "x": x, "_pending_rows_x": x.clone(), "_pending_length": torch.tensor(0)}
        return chunk.counted(plan, torch.tensor(1), values, {**values, "w": target}, complete=False).output

    compiled = torch.compile(run, backend=backend, fullgraph=True)
    source = torch.tensor([[1.0, 2.0]])
    for target in (torch.empty_like(source), source, source.view(1, -1), torch.zeros_like(source)):
        output = compiled(source, target)
        torch.testing.assert_close((output, target), (source, source), rtol=0, atol=0)
        assert source._version == 0


@pytest.mark.parametrize("transposed", (True, False), ids=("transposed", "detached"))
def test_incomplete_counted_chunk_compiles_with_carry_view(transposed):
    from pllm.execution.scan_execution import PreparedScan

    def step(w, x):
        return w + 1, x @ w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    plan = PreparedScan(step, 2)

    def run(w, count):
        x = w.new_ones((1, 2))
        values = {"w": w, "x": x, "_pending_rows_x": torch.zeros_like(x), "_pending_length": count.new_zeros(())}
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
    from pllm.execution.scan_execution import PreparedScan

    def step(w, x):
        return w.add_(1), x + w

    chunk = ChunkUpdate(step, 2, ("w", "x"))
    plan = PreparedScan(step, 2)

    def run(w, count):
        values = {
            "w": w,
            "x": w.new_ones((1, 1)),
            "_pending_rows_x": w.new_zeros((1, 1)),
            "_pending_length": count.new_zeros(()),
        }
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
    values = {"w": carry, "x": rows, "_pending_rows_x": rows[:0], "_pending_length": torch.tensor(0)}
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
        DenseUpdate(DenseUpdateConfig((TARGET,), chunk_size=2))
        .build(facts_for(torch.device("cpu"), torch.float32))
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
            ProjectionOperands(identity, TARGET, HiddenPhase.PREFILL, inputs, targets, delta, length.bool(), inputs)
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
def test_site_memory_one_keeps_count_on_device(device_name, grad_enabled):
    from pllm.execution.site_memory import SiteMemorySchedule

    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")

    schedule = SiteMemorySchedule.__new__(SiteMemorySchedule)
    schedule.update = ChunkUpdate(lambda w, x, y: (w + y.sum(), x + w), 2, ("carry", "x", "y"))
    x = torch.ones((2, 1, 1), device=device_name)
    count = torch.ones(2, dtype=torch.long, device=device_name)
    values = dict(
        carry=x[:, 0].clone(),
        _pending_rows_x=x.clone(),
        _pending_rows_y=x.clone(),
        _pending_length=count.new_tensor([0, 1]),
    )
    with torch.set_grad_enabled(grad_enabled), NoScalarRead():
        mapped = torch.vmap(schedule.one, in_dims=(0, 0, 0, 0, None))
        traced = make_fx(lambda *args: mapped(*args), tracing_mode="fake")(dict(values), x, x, count, ())
        fields, output = traced(values, x, x, count, ())
    torch.testing.assert_close(fields["carry"], x.new_tensor([[1.0], [3.0]]), atol=0, rtol=0)
    torch.testing.assert_close(output, 2 * x, atol=0, rtol=0)


@pytest.mark.parametrize("layout", ("expanded", "transposed"))
def test_decode_completion_publishes_strided_carry(device_name, layout):
    from pllm.execution.cuda_stream import PinnedStaging
    from pllm.execution.overlay_batch import DecodeOverlay
    from pllm.execution.ptts.slot_pools import TailBounds
    from pllm.execution.scan_execution import PreparedScan

    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    math = (
        DenseUpdate(DenseUpdateConfig((TARGET,), chunk_size=2))
        .build(backend_facts(1, targets={TARGET: (4, 4)}))
        .overlay_math
    )
    pools = tuple(torch.zeros((2, *shape), device=device_name) for shape in ((4, 4), (2, 4), (2, 4), ()))
    with patch("pllm.execution.overlay_batch.PinnedStaging", return_value=PinnedStaging()):
        decode = DecodeOverlay(
            math, 0, pools, {}, 1, TensorPolicy(), math.keys, track_tail=lambda i: TailBounds(pools[i])
        )

    def step(w, x, y):
        return (x.sum().expand_as(w) if layout == "expanded" else w.T), x

    decode.plan = PreparedScan(step, 2)
    decode.table[:4].zero_()
    decode.table[4:8].fill_(1)
    pools[0][0].copy_(torch.arange(16, device=device_name).view(4, 4))
    pools[1][1].fill_(2)
    expected = pools[0][0].new_full((4, 4), 16) if layout == "expanded" else pools[0][0].T.clone()
    from pllm.kernels.page_copy import copy_pages

    def publish(source, *args):
        assert source[0].is_contiguous()
        copy_pages(source, *args)

    with patch("pllm.execution.overlay_batch.copy_pages", publish):
        decode.complete_row(0, torch.tensor(True, device=device_name), ())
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
def test_decode_graph_only_scans_completing_lanes(device_name, dense):
    """A fresh carry can inherit on one replay and be overwritten on the next."""
    from pllm.execution.cuda_stream import PinnedStaging
    from pllm.execution.overlay_batch import DecodeOverlay
    from pllm.execution.ptts.slot_pools import TailBounds
    from pllm.execution.scan_analysis import DenseReadout
    from pllm.execution.scan_execution import PreparedScan
    from pllm.execution.step_capture import capture_graph

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA conditional graphs")
    math = (
        DenseUpdate(DenseUpdateConfig((TARGET,), chunk_size=3, tokens="all", visibility="exact"))
        .build(backend_facts(1, targets={TARGET: (1, 1)}))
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
    with patch("pllm.execution.overlay_batch.PinnedStaging", return_value=PinnedStaging()):
        decode = DecodeOverlay(
            math, 0, pools, {}, 3, TensorPolicy(), math.keys, track_tail=lambda i: TailBounds(pools[i])
        )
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


def test_decode_append_touches_only_prefix_and_stale_rows(device_name):
    from pllm.kernels.page_copy import append_tail

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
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
    from pllm.workloads.gated_delta import GatedDeltaConfig, GatedDeltaWorkload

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


@pytest.fixture(scope="module")
def native_probe(tmp_path_factory):
    if torch.version.cuda is None:
        pytest.skip("needs the CUDA Torch workspace maps")
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path_factory.mktemp("conditional_extensions")))
        yield load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")


def test_cleanup_worker_allows_normal_process_exit(native_probe):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, sys, torch; sys.path.insert(0, sys.argv[1]); importlib.import_module(sys.argv[2]).start_cleanup()",
            str(Path(native_probe.__file__).parent),
            native_probe.__name__,
        ],
        check=True,
        timeout=30,
    )


def test_mid_body_clear_keeps_both_blas_workspaces(native_probe):
    probe = native_probe.Probe()
    before = native_probe.frees()
    probe.prepare(2)  # Grow live entries as well as replacing cleared ones.
    for size in (4, 8):
        probe.prepare(size)
        with ThreadPoolExecutor(1) as other:
            other.submit(torch._C._cuda_clearCublasWorkspaces).result()
        assert native_probe.frees() == before
        assert probe.alive()
    del probe
    assert native_probe.frees() == before + 6


def test_dispatch_workspace_rejects_allocation_outside_pool(native_probe):
    probe = native_probe.Probe()
    torch._C._cuda_clearCublasWorkspaces()
    before = native_probe.frees()
    with pytest.raises(RuntimeError, match="outside the conditional graph pool"):
        probe.prepare(8, (0, 23))
    assert not probe.cached_address()
    assert native_probe.frees() == before + 1


@pytest.mark.parametrize("handle", (0, 1, 2), ids=("null", "legacy", "per_thread"))
def test_scope_collects_new_default_stream_workspace(native_probe, handle):
    assert native_probe.collects_default_workspace(handle)


def test_scoped_workspace_restores_only_live_eager_entries(native_probe):
    probe = native_probe.Probe()
    cold = probe.scoped_address(False, False)
    assert cold and not probe.cached_address()
    probe.prepare(8)
    warm = probe.cached_address()
    first = probe.scoped_address(False, False)
    second = probe.scoped_address(False, False)
    assert len({cold, warm, first, second}) == 4
    assert probe.cached_address() == warm
    with pytest.raises(RuntimeError, match="body failed"):
        probe.scoped_address(False, True)
    assert probe.cached_address() == warm
    with pytest.raises(RuntimeError, match="body failed"):
        probe.scoped_address(True, True)
    assert not probe.cached_address()
    assert probe.alive()


def test_captured_blas_only_prepares_compute():
    from pllm.kernels.page_copy import copy_pages

    worker = Mock()
    scope = worker.workspaces.return_value
    values = torch.ones(2, 2)
    out = torch.empty_like(values)
    rows = torch.tensor([1, 0])
    with captured_blas(worker):
        values.add_(1)
        out.fill_(0)
        out.copy_(values.index_select(0, rows))
        copy_pages(values, out, rows, rows)
    assert scope.enter_op.call_args_list and all(call.args == (False,) for call in scope.enter_op.call_args_list)
    scope.reset_mock()
    with captured_blas(worker):
        torch.mm(values, values, out=out)
    scope.enter_op.assert_called_once_with(True)
    scope.close.assert_called_once()


@pytest.mark.parametrize("stage", ("before", "between", "after"))
def test_native_host_registration_recognizes_a_reopen(native_probe, stage):
    bindings = cuda_graph_bindings()
    pool = torch.cuda.graph_pool_handle()
    native_probe.begin_host(pool)
    mark = bindings.mark_host(0, pool, 1)
    if stage != "before":
        native_probe.end_host(pool)
    if stage == "after":
        native_probe.begin_host(pool)
    reopened = mark.recover(1)
    assert reopened == (stage == "after")
    if reopened:
        bindings.release_host(pool)
    native_probe.end_host(pool)
    bindings.release_host(pool)


@pytest.mark.parametrize(
    "missing", (("crt/host_config.h",), ("cublas_v2.h", "cusparse.h"), ("cublasLt.h",), ("nv/target",))
)
def test_runtime_wheel_supplements_missing_development_headers(tmp_path, monkeypatch, missing):
    from torch.utils import cpp_extension

    torch_path = tmp_path / "torch" / "__init__.py"
    wheel = tmp_path / "nvidia" / "cuda_runtime"
    (wheel / "lib").mkdir(parents=True)
    runtime = wheel / "lib" / "libcudart.so.12"
    runtime.touch()
    toolkit = tmp_path / "cuda"
    for component, header in (
        ("cuda_runtime", "cuda_runtime.h"),
        ("cuda_runtime", "cuda_runtime_api.h"),
        ("cuda_nvcc", "crt/host_config.h"),
        ("cuda_cccl", "nv/target"),
        ("cublas", "cublas_v2.h"),
        ("cublas", "cublasLt.h"),
        ("cusparse", "cusparse.h"),
        ("cusolver", "cusolverDn.h"),
    ):
        prefix = toolkit if header in missing else tmp_path / "nvidia" / component
        path = prefix / "include" / header
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(toolkit))
    monkeypatch.setattr(torch, "__file__", str(torch_path))
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    build = Mock()
    monkeypatch.setattr(cpp_extension, "load", build)
    load_graph_extension(tmp_path / "probe.cpp", "probe")
    flags = build.call_args.kwargs
    assert str(toolkit / "include") in flags["extra_include_paths"]
    assert str(runtime) in flags["extra_ldflags"]


class _BranchMatmul:
    """Keep a graph and all its replay operands live until the pool is retired."""

    def __init__(self, lanes, device, *, probe=None):
        self.device = device
        self.scratch = set()
        rng = torch.Generator(device=device).manual_seed(lanes)
        self.left, self.right, self.weights = (
            torch.randint(-3, 4, shape, dtype=torch.float32, device=device, generator=rng)
            for shape in ((2048, 16), (16, 896), (lanes, 2048, 896))
        )
        self.expected = self.weights + (self.left @ self.right)
        self.out = torch.zeros_like(self.expected)
        self.pred = torch.ones(lanes, dtype=torch.bool, device=device)
        self.calls = torch.zeros((), dtype=torch.int64, device=device)
        self.graph = torch.cuda.CUDAGraph()
        self.pool = torch.cuda.graph_pool_handle()
        self.workers = set()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved(device)
        with conditional_graph_pool(self.pool), torch.cuda.graph(self.graph, pool=self.pool):
            for i in range(lanes):
                with device_branch(self.pred[i], share_stream=True):
                    self.workers.add(torch.cuda.current_stream(device).cuda_stream)
                    self.calls.add_(1)
                    product = self.left @ self.right
                    if probe is not None:
                        self.scratch.update(probe.workspace_addresses())
                        torch._C._cuda_clearCublasWorkspaces()
                        # Even a raw C++ lookup bypassing ATen cannot allocate
                        # unowned scratch before the next dispatcher boundary.
                        with pytest.raises(RuntimeError, match="BLAS workspace cache changed"):
                            probe.open_blas_workspace()
                        product = (self.left @ self.right + product) * 0.5
                        self.scratch.update(probe.workspace_addresses())
                        torch._C._cuda_clearCublasWorkspaces()
                    self.out[i].copy_(self.weights[i] + product)
        self.reserved = torch.cuda.memory_reserved(device) - reserved
        self.pool_bytes = cuda_graph_pool_bytes(self.pool, device.index)

    def replay(self, mask):
        self.pred.copy_(mask)
        self.calls.zero_()
        self.out.zero_()
        self.graph.replay()

    def check(self, mask):
        assert self.calls.item() == mask.sum().item()
        torch.testing.assert_close(self.out, self.expected.masked_fill(~mask[:, None, None], 0), atol=0, rtol=0)

    def worker_allocations(self):
        # The GEMM inputs/output live outside the pool. Only scratch stays
        # allocated on the worker after the captured arithmetic releases its temps.
        return {
            block["address"]: block["size"]
            for segment in torch.cuda.memory_snapshot(self.pool, False)
            if segment["device"] == self.device.index and segment["stream"] in self.workers
            for block in segment["blocks"]
            if block["state"] == "active_allocated"
        }


def _wait_for_pool_release(pool, device):
    deadline = time.monotonic() + 10
    while cuda_graph_pool_bytes(pool, device.index):
        torch.cuda.empty_cache()
        assert time.monotonic() < deadline, torch.cuda.memory_snapshot(pool, False)
        time.sleep(0.02)


def _check_mid_body_blas_eviction(device):
    torch.backends.cuda.cublas_workspace_size(4 << 20)
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    case = _BranchMatmul(1, device, probe=probe)
    torch._C._cuda_clearCublasWorkspaces()
    assert case.scratch and case.scratch <= case.worker_allocations().keys()
    for take in (True, False, True):
        mask = torch.tensor([take], device=device)
        case.replay(mask)
        case.check(mask)
    case.graph.reset()
    _wait_for_pool_release(case.pool, device)


def _check_joined_stream_matmul(device):
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    torch.backends.cuda.cublas_workspace_size(4 << 20)
    side = torch.cuda.Stream(device=device)
    pred = torch.ones((), dtype=torch.bool, device=device)
    rng = torch.Generator(device=device).manual_seed(73)
    left, right = [torch.randint(-3, 4, (512, 512), device=device, generator=rng).float() for _ in range(2)]
    expected = left @ right

    def capture(left, right, *, opaque=False):
        out = torch.zeros_like(expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), device_branch(pred):
            if opaque:
                with torch._C._DisableTorchDispatch():
                    scratch = set(probe.joined_mm(side.cuda_stream, left, right, out, False, False))
            else:
                body = torch.cuda.current_stream(device)
                side.wait_stream(body)
                with torch.cuda.stream(side):
                    torch.mm(left, right, out=out)
                    scratch = set(probe.workspace_addresses())
                body.wait_stream(side)
        assert scratch
        live = {
            block["address"]
            for segment in torch.cuda.memory_snapshot(graph.pool(), False)
            for block in segment["blocks"]
            if block["state"] == "active_allocated"
        }
        assert scratch <= live
        return graph, out, scratch

    with torch.cuda.stream(side):
        eager_out = torch.empty_like(expected)
        assert not probe.workspace_addresses()
    # A cold Python-dispatched stream must shed every graph-pool allocation.
    cold = capture(left, right)[0]
    with torch.cuda.stream(side):
        assert not probe.workspace_addresses()
    pool = cold.pool()
    cold.reset()
    _wait_for_pool_release(pool, device)

    # The C++ operator itself joins the cold stream, calls ATen, clears the
    # process-wide cache, then returns. The graph must still own both pointers.
    opaque, out, _ = capture(left, right, opaque=True)
    pool = opaque.pool()
    with torch.cuda.stream(side):
        assert not probe.workspace_addresses()
    for take in (False, True):
        pred.fill_(take)
        out.zero_()
        opaque.replay()
        torch.testing.assert_close(out, expected if take else torch.zeros_like(out), atol=0, rtol=0)
    opaque.reset()
    _wait_for_pool_release(pool, device)

    # An allocator miss alone might be an ordinary empty(). Only closing the
    # scope after an unobserved raw lookup and cache eviction must reject it.
    for stream_clear in (False, True):
        raw = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(raw),
            pytest.raises(RuntimeError, match="BLAS workspace cache changed"),
            device_branch(pred),
        ):
            probe.joined_mm(side.cuda_stream, left, right, eager_out, True, stream_clear)
        pool = raw.pool()
        raw.reset()
        _wait_for_pool_release(pool, device)

    eager_left = left + 2
    eager_expected = eager_left @ right
    second_right = right - 1
    second_expected = left @ second_right
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        torch.mm(eager_left, right, out=eager_out)
        warm = set(probe.workspace_addresses())
    assert warm
    first, first_out, first_scratch = capture(left, right)
    second, second_out, second_scratch = capture(left, second_right)
    assert first_scratch.isdisjoint(second_scratch)
    assert warm.isdisjoint(first_scratch | second_scratch)

    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    for _ in range(3):
        first_out.zero_()
        second_out.zero_()
        eager_out.zero_()
        # Queue all three launches behind the same pending event.
        torch.cuda._sleep(50_000_000)
        gate = torch.cuda.current_stream(device).record_event()
        for stream in (*streams, side):
            stream.wait_event(gate)
        for stream, graph in zip(streams, (first, second), strict=True):
            with torch.cuda.stream(stream):
                graph.replay()
        with torch.cuda.stream(side):
            assert set(probe.workspace_addresses()) == warm
            torch.mm(eager_left, right, out=eager_out)
        torch.cuda.synchronize(device)
        for actual, wanted in ((first_out, expected), (second_out, second_expected), (eager_out, eager_expected)):
            torch.testing.assert_close(actual, wanted, atol=0, rtol=0)

    for graph in (first, second):
        pool = graph.pool()
        graph.reset()
        _wait_for_pool_release(pool, device)

    # Unwind a live swap, both with and without eviction of the saved entry.
    for clear in (False, True):
        failed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(failed), pytest.raises(ValueError, match="body failed"), device_branch(pred):
            body = torch.cuda.current_stream(device)
            side.wait_stream(body)
            with torch.cuda.stream(side):
                torch.mm(left, right, out=eager_out)
                if clear:
                    torch._C._cuda_clearCublasWorkspaces()
            body.wait_stream(side)
            raise ValueError("body failed")
        with torch.cuda.stream(side):
            assert set(probe.workspace_addresses()) == (set() if clear else warm)
        pool = failed.pool()
        failed.reset()
        _wait_for_pool_release(pool, device)


def _check_threaded_stream_matmul(device, *, per_thread=False):
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    torch.backends.cuda.cublas_workspace_size(4 << 20)
    side = torch.cuda.Stream(device=device)
    handle = probe.per_thread_stream if per_thread else side.cuda_stream
    pred = torch.ones((), dtype=torch.bool, device=device)
    rng = torch.Generator(device=device).manual_seed(87)
    left, right = [torch.randint(-3, 4, (512, 512), device=device, generator=rng).float() for _ in range(2)]
    expected = left @ right
    worker = probe.ThreadMatmul()
    threaded = torch.cuda.CUDAGraph()
    out = torch.empty_like(expected)
    torch.cuda.synchronize(device)
    assert worker.run(handle, left, right, out, False)
    # A foreign raw workspace erased before collection must invalidate the capture.
    evicted = torch.cuda.CUDAGraph()
    with (
        torch.cuda.graph(evicted, capture_error_mode="thread_local"),
        pytest.raises(RuntimeError, match="BLAS workspace cache changed"),
        device_branch(pred),
    ):
        worker.run(handle, left, right, out, True, clear=True)
    pool = evicted.pool()
    evicted.reset()
    _wait_for_pool_release(pool, device)

    cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold, capture_error_mode="thread_local"), device_branch(pred):
        assert worker.run(handle, left, right, out, True, empty_before_join=True)
    cold.replay()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    pool = cold.pool()
    cold.reset()
    _wait_for_pool_release(pool, device)

    with torch.cuda.graph(threaded, capture_error_mode="thread_local"):
        # Re-establish the eager entry if Torch flushed it on entering the root graph.
        warm_worker = set(worker.run(handle, left, right, out, False))
        with device_branch(pred):
            captured = set(worker.run(handle, left, right, out, True))
    pool = threaded.pool()
    assert set(worker.run(handle, left, right, out, False)) == warm_worker
    torch.cuda.synchronize(device)
    torch._C._cuda_clearCublasWorkspaces()
    live = {
        block["address"]
        for segment in torch.cuda.memory_snapshot(pool, False)
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    }
    assert warm_worker and captured and warm_worker.isdisjoint(captured) and captured <= live
    with torch.cuda.stream(side):
        churn = [torch.full((4 << 20,), i, dtype=torch.uint8, device=device) for i in range(8)]
    torch.cuda.current_stream(device).wait_stream(side)
    for take in (False, True, True):
        pred.fill_(take)
        out.zero_()
        threaded.replay()
        torch.testing.assert_close(out, expected if take else torch.zeros_like(out), atol=0, rtol=0)
    for i, buffer in enumerate(churn):
        assert (buffer == i).all()
    threaded.reset()
    _wait_for_pool_release(pool, device)


def _check_threaded_per_thread_stream_matmul(device):
    _check_threaded_stream_matmul(device, per_thread=True)


_DEFAULT_STREAM_RETRY = "Concurrent default-stream BLAS workspace allocation.*retry graph capture"


def _live_workspace_addresses(device, pool=None):
    return {
        block["address"]
        for segment in torch.cuda.memory_snapshot(pool, False)
        if segment["device"] == device.index
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    }


def _check_per_thread_matmul_warmed_inside_branch(device):
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    torch.backends.cuda.cublas_workspace_size(4 << 20)
    worker, handle = probe.ThreadMatmul(), probe.per_thread_stream
    left, right = (torch.full((512, 512), n, device=device) for n in (2.0, 3.0))
    expected = left @ right
    eager_out, out = torch.empty_like(expected), torch.empty_like(expected)
    pred = torch.ones((), dtype=torch.bool, device=device)
    torch.cuda.synchronize(device)

    for clear in ("all", "stream", None):
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(graph, capture_error_mode="thread_local"),
            pytest.raises(RuntimeError, match="BLAS workspace cache changed" if clear else _DEFAULT_STREAM_RETRY),
            device_branch(pred),
        ):
            scratch = set(worker.run(handle, left, right, eager_out, False))
            captured = worker.run(handle, left, right, out, True, clear=clear == "all", stream_clear=clear == "stream")
            assert scratch and set(captured) == scratch
        pool = graph.pool()
        torch.cuda.synchronize(device)
        if not clear:
            assert set(worker.run(handle, left, right, eager_out, False)) == scratch
            assert scratch.isdisjoint(_live_workspace_addresses(device, pool))
        graph.reset()
        _wait_for_pool_release(pool, device)

    retry = torch.cuda.CUDAGraph()
    with torch.cuda.graph(retry, capture_error_mode="thread_local"):
        warm = set(worker.run(handle, left, right, eager_out, False))
        with device_branch(pred):
            captured = set(worker.run(handle, left, right, out, True))
    pool = retry.pool()
    assert captured and captured <= _live_workspace_addresses(device, pool) and warm.isdisjoint(captured)
    assert set(worker.run(handle, left, right, eager_out, False)) == warm
    retry.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(eager_out, expected, rtol=0, atol=0)
    retry.reset()
    _wait_for_pool_release(pool, device)


def _check_unrelated_per_thread_matmul(device):
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    eager, joined = probe.ThreadMatmul(), probe.ThreadMatmul()
    side = torch.cuda.Stream(device=device)
    pred = torch.ones((), dtype=torch.bool, device=device)
    left, right = (torch.full((64, 64), n, device=device) for n in (2.0, 3.0))
    expected = torch.full_like(left, 384)
    eager_out, out = torch.empty_like(left), torch.empty_like(left)
    native = torch.cuda.get_allocator_backend() == "native"
    torch.cuda.synchronize(device)
    assert eager.run(side.cuda_stream, left, right, eager_out, False)
    if native:
        assert joined.run(probe.per_thread_stream, left, right, out, False)
    torch.cuda.synchronize(device)
    for gemm in (False, True) if native else (False,):
        for handle in (side.cuda_stream, probe.per_thread_stream):
            graph = torch.cuda.CUDAGraph()
            ambiguous = handle == probe.per_thread_stream
            with (
                torch.cuda.graph(graph, capture_error_mode="thread_local"),
                pytest.raises(RuntimeError, match=_DEFAULT_STREAM_RETRY) if ambiguous else nullcontext(),
                device_branch(pred),
            ):
                scratch = set(eager.run(handle, left, right, eager_out, False))
                if gemm:
                    captured = set(joined.run(probe.per_thread_stream, left, right, out, True))
                else:
                    out.copy_(left)
            pool = graph.pool()
            assert scratch and scratch == set(eager.run(handle, left, right, eager_out, False))
            torch.cuda.synchronize(device)
            torch.testing.assert_close(eager_out, expected, rtol=0, atol=0)
            if native:
                live = _live_workspace_addresses(device, pool)
                assert scratch.isdisjoint(live)
                if gemm:
                    assert captured and captured <= live
                torch._C._cuda_clearCublasWorkspaces()
                assert scratch.isdisjoint(_live_workspace_addresses(device))
            if ambiguous:
                graph.reset()
                if native:
                    _wait_for_pool_release(pool, device)
                # Retry after the competing eager work has finished.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, capture_error_mode="thread_local"), device_branch(pred):
                    if gemm:
                        joined.run(probe.per_thread_stream, left, right, out, True)
                    else:
                        out.copy_(left)
                pool = graph.pool()
            for take in (False, True):
                out.zero_()
                pred.fill_(take)
                graph.replay()
                torch.testing.assert_close(
                    out, (expected if gemm else left) if take else torch.zeros_like(out), rtol=0, atol=0
                )
            graph.reset()
            if native:
                _wait_for_pool_release(pool, device)


def _check_threaded_copy(device):
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    worker = probe.ThreadMatmul()
    side = torch.cuda.Stream(device=device)
    source = torch.arange(8, device=device)
    out = torch.empty_like(source)
    pred = torch.ones((), device=device, dtype=torch.bool)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"), device_branch(pred):
        assert not worker.copy(side.cuda_stream, source, out)
    pool = graph.pool()
    if torch.cuda.get_allocator_backend() == "native":
        assert not [
            segment for segment in torch.cuda.memory_snapshot(pool, False) if segment["stream"] == side.cuda_stream
        ]
    for take in (False, True):
        pred.fill_(take)
        out.fill_(-1)
        graph.replay()
        torch.testing.assert_close(out, source if take else torch.full_like(out, -1), atol=0, rtol=0)
    graph.reset()
    if torch.cuda.get_allocator_backend() == "native":
        _wait_for_pool_release(pool, device)


def _check_copy_only_decode_lanes(device):
    from pllm.execution.overlay_batch import DecodeOverlay
    from pllm.execution.ptts.slot_pools import TailBounds

    lanes = 32
    math = DenseUpdate(DenseUpdateConfig((TARGET,), chunk_size=3)).build(facts_for(device, torch.float32)).overlay_math
    pools = tuple(torch.zeros((2 * lanes, *shape), device=device) for shape in ((5, 7), (3, 7), (3, 5), ()))
    decode = DecodeOverlay(
        math, 0, pools, {}, lanes, TensorPolicy(), math.keys, track_tail=lambda i: TailBounds(pools[i])
    )
    rows = torch.arange(lanes, device=device)
    decode.table[0] = rows
    decode.table[len(pools)] = lanes + rows
    complete = rows % 2 == 0
    pages = pools[0]
    decode.inherit_carry(0, slice(0, 1), complete[0])  # Warm the page-copy Triton kernel.
    pages[:lanes].copy_(rows[:, None, None])
    value, out = torch.zeros(2, device=device).unbind()
    graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
    with conditional_graph_pool(pool), torch.cuda.graph(graph, pool=pool):
        root = torch.cuda.current_stream(device).cuda_stream
        for i in range(lanes):
            decode.inherit_carry(0, slice(i, i + 1), complete[i])
        for shared in (False, True):
            with device_branch(complete[0], share_stream=shared):
                value.add_(1)
                out.copy_(value)
    # Mask temporaries belong to the root stream. These bodies need no device allocation.
    assert not [segment for segment in torch.cuda.memory_snapshot(pool, False) if segment["stream"] != root]
    for _ in range(2):
        pages[lanes:].fill_(-1)
        value.zero_()
        out.fill_(-1)
        graph.replay()
        assert out.item() == (2 if complete[0].item() else -1)
        expected = torch.where(complete, -1, rows)[:, None, None].expand_as(pages[lanes:])
        torch.testing.assert_close(pages[lanes:], expected.float(), atol=0, rtol=0)
        complete.logical_not_()
    graph.reset()
    _wait_for_pool_release(pool, device)


def _check_async_copy_only(device):
    assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
    _check_threaded_copy(device)
    _check_unrelated_per_thread_matmul(device)
    pred = torch.ones((), dtype=torch.bool, device=device)
    value, out = torch.zeros(2, device=device).unbind()
    graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
    with conditional_graph_pool(pool), torch.cuda.graph(graph, pool=pool):
        for shared in (False, True):
            with device_branch(pred, share_stream=shared):
                value.add_(1)
                out.copy_(value)
    for take in (False, True):
        pred.fill_(take)
        value.zero_()
        out.fill_(-1)
        graph.replay()
        assert out.item() == (2 if take else -1)
    graph.reset()


def _check_live_matmul_pools(device):
    workspace = torch.backends.cuda.cublas_workspace_size(4 << 20)
    one = _BranchMatmul(1, device)
    # PyTorch cycles normal-priority streams every 32 requests on this build.
    streams = [torch.cuda.Stream(device=device) for _ in range(64)]
    raw = {stream.cuda_stream for stream in streams}
    assert len(raw) < len(streams)
    eight = _BranchMatmul(8, device)
    assert one.pool != eight.pool
    assert len(one.workers) == len(eight.workers) == 1
    assert one.workers.isdisjoint(eight.workers | raw) and eight.workers.isdisjoint(raw)
    assert eight.pool_bytes <= one.pool_bytes + (4 << 20), (one.pool_bytes, eight.pool_bytes)
    assert eight.reserved <= one.reserved + (8 << 20), (one.reserved, eight.reserved)
    first_scratch, scratch = one.worker_allocations(), eight.worker_allocations()
    assert min(sum(first_scratch.values()), sum(scratch.values())) >= workspace > 0
    assert scratch.keys().isdisjoint(first_scratch)

    left, right = streams[:2]
    assert left.cuda_stream != right.cuda_stream
    lanes = torch.arange(8, device=device)
    for mask in (lanes < 0, lanes == 0, lanes % 2 == 1, lanes >= 0):
        for case, selection, stream in ((one, mask[:1], left), (eight, mask, right)):
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                case.replay(selection)
        torch.cuda.synchronize(device)
        one.check(mask[:1])
        eight.check(mask)

    first_pool = one.pool
    one.graph.reset()
    del one
    gc.collect()
    # Model the process-wide eviction performed by a separate Torch client.
    torch._C._cuda_clearCublasWorkspaces()
    _wait_for_pool_release(first_pool, device)
    assert eight.worker_allocations() == scratch
    churn = [torch.full((2 << 20,), 111.0, device=device) for _ in range(8)]
    mask = lanes >= 0
    right.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(right):
        eight.replay(mask)
    right.synchronize()
    eight.check(mask)
    # A stale captured workspace can also silently overwrite its new occupant.
    for tensor in churn:
        assert torch.all(tensor == 111.0).item()
    eight.graph.reset()
    _wait_for_pool_release(eight.pool, device)


def _check_cold_unpooled_matmul(device):
    # The spawned process first needs a BLAS handle inside this conditional.
    pred = torch.ones((), dtype=torch.bool, device=device)
    left = torch.full((64, 32), 2.0, device=device)
    right = torch.ones((32, 48), device=device)
    out = torch.empty((64, 48), device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), device_branch(pred):
        torch.mm(left, right, out=out)

    torch._C._cuda_clearCublasWorkspaces()
    for take in (False, True):
        pred.fill_(take)
        out.fill_(-1)
        graph.replay()
        assert (out == (64 if take else -1)).all().item()
    pool = graph.pool()
    graph.reset()
    _wait_for_pool_release(pool, device)


def _check_branch_pool_reclamation(device):
    pred = torch.ones((), dtype=torch.bool, device=device)
    value = torch.zeros(1024 * 1024, device=device)
    torch.cuda.synchronize(device)
    torch._C._host_emptyCache()
    torch.cuda.empty_cache()
    host_baseline = torch.cuda.host_memory_stats()["allocated_bytes.current"]
    device_baseline = torch.cuda.memory_reserved(device)
    for _ in range(4):
        graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
        with conditional_graph_pool(pool), torch.cuda.graph(graph, pool=pool):
            with device_branch(pred, share_stream=True):
                child_pinned = torch.empty(1 << 20, dtype=torch.uint8, pin_memory=True)
                value.copy_(value + 1)
            root_pinned = torch.empty_like(child_pinned, pin_memory=True)
        graph.replay()
        torch.cuda.synchronize(device)
        del child_pinned, root_pinned
        torch._C._host_emptyCache()
        assert torch.cuda.host_memory_stats()["allocated_bytes.current"] >= host_baseline + (2 << 20)
        assert cuda_graph_pool_bytes(pool, device.index) >= value.nbytes
        graph.reset()

        # CUDA may run graph user-object destructors after reset returns.
        deadline = time.monotonic() + 10
        while True:
            torch._C._host_emptyCache()
            torch.cuda.empty_cache()
            host = torch.cuda.host_memory_stats()["allocated_bytes.current"]
            reserved = torch.cuda.memory_reserved(device)
            pool_bytes = cuda_graph_pool_bytes(pool, device.index)
            if host <= host_baseline and reserved <= device_baseline and pool_bytes == 0:
                break
            assert time.monotonic() < deadline, (host, host_baseline, reserved, device_baseline, pool_bytes)
            time.sleep(0.02)


def _check_nested_stream_workspace_eviction(device):
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    torch.backends.cuda.cublas_workspace_size(4 << 20)
    worker, side = probe.ThreadMatmul(), torch.cuda.Stream(device=device)
    pred = torch.ones((), dtype=torch.bool, device=device)
    left, right = (torch.ones((64, 64), device=device) for _ in range(2))
    out = left @ right
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        with pytest.raises(RuntimeError, match="BLAS workspace cache changed"), device_branch(pred):
            with device_branch(pred):
                warm = worker.run(side.cuda_stream, left, right, out, False)
            hit = worker.run(side.cuda_stream, left, right, out, True, stream_clear=True)
    assert warm and hit == warm
    pool = graph.pool()
    graph.reset()
    _wait_for_pool_release(pool, device)


def _check_branch_matmul_with_other_pool(device):
    probe = load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")
    torch.backends.cuda.cublas_workspace_size(4 << 20)
    pred = torch.ones((), dtype=torch.bool, device=device)
    left, right, out = (torch.ones((64, 64), device=device) for _ in range(3))
    other = torch.cuda.MemPool()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        try:
            with device_branch(pred), torch.cuda.use_mem_pool(other):
                torch.mm(left, right, out=out)
                scratch = set(probe.workspace_addresses())
        except RuntimeError as error:
            assert "outside the conditional graph pool" in str(error)
            scratch = None
    pool = graph.pool()
    if scratch is not None:
        assert scratch and scratch <= _live_workspace_addresses(device, pool)
    assert not _live_workspace_addresses(device, other.id)
    graph.reset()
    _wait_for_pool_release(pool, device)


def _check_nested_branches(device):
    outer, inner = torch.ones(2, dtype=torch.bool, device=device)
    value = torch.zeros((), dtype=torch.int64, device=device)
    for outer_shared in (True, False):
        graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
        with conditional_graph_pool(pool), torch.cuda.graph(graph, pool=pool):
            root = torch.cuda.current_stream(device)
            with device_branch(outer, share_stream=outer_shared):
                enclosing = torch.cuda.current_stream(device)
                value.add_(1)
                with device_branch(inner, share_stream=True):
                    nested = torch.cuda.current_stream(device)
                    assert nested.cuda_stream not in (root.cuda_stream, enclosing.cuda_stream)
                    value.add_(10)
                assert torch.cuda.current_stream(device) == enclosing
                value.add_(100)
            assert torch.cuda.current_stream(device) == root
            with device_branch(inner, share_stream=True):
                if outer_shared:
                    assert torch.cuda.current_stream(device) == enclosing
                value.add_(1000)
        for first in (True, False):
            for second in (True, False):
                outer.fill_(first)
                inner.fill_(second)
                value.zero_()
                graph.replay()
                assert value.item() == first * 101 + (first and second) * 10 + second * 1000
        graph.reset()


def _check_failed_conditional_capture(device):
    pred = torch.ones((), dtype=torch.bool, device=device)
    value = torch.zeros((), device=device)
    parent = torch.cuda.current_stream(device)
    real_end = torch._C._CUDAGraph.end_capture_to_conditional_node

    def fail_before_switch(graph):
        raise RuntimeError("child stream still active")

    def fail_after_switch(graph):
        real_end(graph)
        raise RuntimeError("failed after restoring parent")

    for failure, message in (
        ("body", "authored step failed"),
        ("rng", "(?i)rng|generator"),
        ("early_end", "child stream still active"),
        ("body_and_early_end", "authored step failed"),
        ("end", "failed after restoring parent"),
        ("body_and_end", "authored step failed"),
    ):
        graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
        # Some Torch builds reject the RNG op at dispatch. Force a separate
        # error after a real end switch to exercise both exception timings.
        if failure in ("early_end", "body_and_early_end"):
            fault = patch.object(torch._C._CUDAGraph, "end_capture_to_conditional_node", fail_before_switch)
        elif failure in ("end", "body_and_end"):
            fault = patch.object(torch._C._CUDAGraph, "end_capture_to_conditional_node", fail_after_switch)
        else:
            fault = nullcontext()
        with (
            pytest.raises(RuntimeError, match=message),
            fault,
            conditional_graph_pool(pool),
            torch.cuda.graph(graph, pool=pool),
        ):
            with device_branch(pred, share_stream=True):
                value.add_(1)
                if failure == "rng":
                    value.copy_(torch.rand_like(value))
                if failure in ("body", "body_and_end", "body_and_early_end"):
                    raise RuntimeError("authored step failed")
        graph.reset()
        assert torch.cuda.current_stream(device) == parent
        other = torch.cuda.Stream(device=device)
        with torch.cuda.stream(other):
            del graph
            gc.collect()
            assert torch.cuda.current_stream(device) == other
        fresh, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
        with conditional_graph_pool(pool), torch.cuda.graph(fresh, pool=pool), device_branch(pred, share_stream=True):
            value.fill_(9)
        for take in (False, True):
            pred.fill_(take)
            value.zero_()
            fresh.replay()
            assert value.item() == (9 if take else 0)
        fresh.reset()


def _check_predicate_device(device):
    other = (device.index + 1) % torch.cuda.device_count()
    with torch.cuda.device(other):
        torch.cuda.current_stream()
    pred = torch.zeros((), dtype=torch.bool, device=device)
    value = torch.zeros((), device=device)
    graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
    with conditional_graph_pool(pool), torch.cuda.graph(graph, pool=pool):
        with torch.cuda.device(other):
            with device_branch(pred, share_stream=True):
                assert torch.cuda.current_device() == device.index
                value.add_(1)
            assert torch.cuda.current_device() == other
    graph.replay()
    assert value.item() == 0
    pred.fill_(True)
    graph.replay()
    assert value.item() == 1
    graph.reset()


def _run_on_device(probe, index):
    with torch.cuda.device(index):
        probe(torch.device("cuda", index))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "probe",
    (
        _check_live_matmul_pools,
        _check_mid_body_blas_eviction,
        _check_joined_stream_matmul,
        _check_threaded_stream_matmul,
        _check_threaded_per_thread_stream_matmul,
        _check_per_thread_matmul_warmed_inside_branch,
        _check_unrelated_per_thread_matmul,
        _check_threaded_copy,
        _check_copy_only_decode_lanes,
        _check_async_copy_only,
        _check_cold_unpooled_matmul,
        _check_branch_pool_reclamation,
        _check_nested_branches,
        _check_nested_stream_workspace_eviction,
        _check_branch_matmul_with_other_pool,
        _check_failed_conditional_capture,
        _check_predicate_device,
    ),
)
def test_conditional_cuda_graph(probe, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA conditional graphs")
    if probe is _check_predicate_device and torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    if probe is _check_async_copy_only:
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    # Torch graph capture itself flushes process-wide caches. Isolate every probe.
    child = multiprocessing.get_context("spawn").Process(
        target=_run_on_device, args=(probe, torch.cuda.current_device())
    )
    child.start()
    try:
        child.join(timeout=120)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


_RNG_END_ERROR = "RNG within data-dependent conditional nodes is not supported yet."


@pytest.mark.parametrize(
    ("failures", "primary", "ended"),
    (
        ({"before begin"}, "before begin", False),
        ({"between begin reopens"}, "between begin reopens", False),
        ({"after begin"}, "after begin", True),
        ({"device release"}, "device release", True),
        ({"host release"}, "host release", True),
        ({"body"}, "body", True),
        ({"end host marker"}, "end host marker", False),
        ({"before end"}, "before end", True),
        ({"between end reopens"}, "between end reopens", True),
        ({"sibling reset"}, "sibling reset", True),
        ({"body", "before end"}, "body", True),
        ({"body", "invalidated end"}, "body", True),
        ({"after end"}, "after end", True),
        ({_RNG_END_ERROR}, _RNG_END_ERROR, True),
        ({"body", "after end"}, "body", True),
    ),
)
@pytest.mark.parametrize("async_allocator", (False, True))
def test_conditional_node_balances_completed_switches(failures, primary, ended, async_allocator, monkeypatch):
    # Bare Torch graph capture (no named pLLM pool), on a nonzero device.
    device, pool = 3, (17, 0)
    if async_allocator and "device release" in failures:
        pytest.skip("cudaMallocAsync does not release device references")
    device_users, host_users = (0 if async_allocator else 2), 2
    parent, child = 91, 92
    stream = parent
    child_depth = 0
    active = {"device": object(), "host": object()}
    pending = failures.copy()
    bindings, graph = Mock(), Mock()

    def fail(point):
        if point in pending:
            pending.remove(point)
            raise RuntimeError(point)

    def mark(kind, device_index, handle, capture):
        assert (device_index, handle, capture) == (device, pool, stream)
        if kind == "host" and stream == child:
            fail("end host marker")
        if kind == "device" and async_allocator:
            return None
        incoming = active[kind]
        registration = Mock()
        registration.recover.side_effect = lambda parent_capture: (
            active[kind] is not None and active[kind] is not incoming and parent_capture == parent
        )
        return registration

    def release_device(device_index, handle):
        nonlocal device_users
        assert (device_index, handle) == (device, pool) and device_users > 1
        fail("device release")
        device_users -= 1

    def release_host(handle):
        nonlocal host_users
        assert handle == pool and host_users > 1
        fail("host release")
        host_users -= 1

    def switch(phase):
        nonlocal device_users, host_users, stream, child_depth
        fail(f"before {phase}")
        if phase == "end":
            fail("invalidated end")
            stream = parent
            child_depth = 0
        active.update(device=None, host=None)
        device_users += int(not async_allocator)
        active["device"] = object()
        fail(f"between {phase} reopens")
        host_users += 1
        active["host"] = object()
        stream = child if phase == "begin" else parent
        child_depth = int(phase == "begin")
        if phase == "end" and ("sibling reset" in pending or _RNG_END_ERROR in pending):
            device_users -= int(not async_allocator)
            host_users -= 1
            fail("sibling reset")
            fail(_RNG_END_ERROR)
        fail(f"after {phase}")

    def set_stream(selected):
        nonlocal stream
        stream = selected

    bindings.capture_pool.return_value = pool
    bindings.capture_id.side_effect = lambda: stream
    native_child = bindings.child_capture.return_value
    native_child.child_id.side_effect = lambda: child if child_depth else None
    native_child.unwind.side_effect = lambda: (
        switch("end") if stream == child and active["host"] is not None and "invalidated end" not in failures else None
    )
    bindings.mark_device.side_effect = lambda *args: mark("device", *args)
    bindings.mark_host.side_effect = lambda *args: mark("host", *args)
    bindings.release_device.side_effect = release_device
    bindings.release_host.side_effect = release_host
    graph.begin_capture_to_if_node.side_effect = lambda _predicate: switch("begin")
    graph.end_capture_to_conditional_node.side_effect = lambda: switch("end")
    monkeypatch.setattr("pllm.execution.torch_private.cuda_graph_bindings", lambda: bindings)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_stream", set_stream)

    with pytest.raises(RuntimeError) as raised, conditional_node(graph, torch.tensor(True), None):
        fail("body")
    assert str(raised.value) == primary
    assert not pending
    assert graph.end_capture_to_conditional_node.call_count == int(ended)
    if "end host marker" in failures:
        native_child.unwind.assert_called_once()
        assert child_depth == 0
    expected = 2 - int("sibling reset" in failures or _RNG_END_ERROR in failures)
    assert (device_users, host_users, stream) == (0 if async_allocator else expected, expected, parent)
    if len(failures) > 1:
        assert any(next(iter(failures - {"body"})) in note for note in raised.value.__notes__)
