"""CUDA conditional capture, native workspace ownership and failure recovery probes."""

import gc
import multiprocessing
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from pllm.contracts.tensor_policy import TensorPolicy
from pllm.execution.cuda_graph import conditional_graph_pool, device_branch
from pllm.execution.overlay_batch import DecodeOverlay
from pllm.execution.ptts.slot_pools import TailBounds
from pllm.execution.torch_private import (
    captured_blas,
    conditional_node,
    cuda_graph_bindings,
    cuda_graph_pool_bytes,
    load_graph_extension,
)
from pllm.kernels.page_copy import copy_pages
from test.dense_update import SCAN_TARGET, DenseUpdate, DenseUpdateConfig, scan_facts


@pytest.fixture(scope="module")
def native_probe(tmp_path_factory):
    if torch.version.cuda is None:
        pytest.skip("needs the CUDA Torch workspace maps")
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path_factory.mktemp("conditional_extensions")))
        yield _workspace_probe()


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


def _reset_and_wait(graph, device):
    pool = graph.pool()
    graph.reset()
    _wait_for_pool_release(pool, device)


def _workspace_probe():
    return load_graph_extension(Path(__file__).with_name("conditional_workspace_probe.cpp"), "pllm_workspace_probe")


def _check_mid_body_blas_eviction(device):
    torch.backends.cuda.cublas_workspace_size(4 << 20)
    probe = _workspace_probe()
    case = _BranchMatmul(1, device, probe=probe)
    torch._C._cuda_clearCublasWorkspaces()
    assert case.scratch and case.scratch <= case.worker_allocations().keys()
    for take in (True, False, True):
        mask = torch.tensor([take], device=device)
        case.replay(mask)
        case.check(mask)
    _reset_and_wait(case.graph, device)


def _check_joined_stream_matmul(device):
    probe = _workspace_probe()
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
        live = _live_workspace_addresses(device, graph.pool())
        assert scratch <= live
        return graph, out, scratch

    with torch.cuda.stream(side):
        eager_out = torch.empty_like(expected)
        assert not probe.workspace_addresses()
    # A cold Python-dispatched stream must shed every graph-pool allocation.
    cold = capture(left, right)[0]
    with torch.cuda.stream(side):
        assert not probe.workspace_addresses()
    _reset_and_wait(cold, device)

    # The C++ operator itself joins the cold stream, calls ATen, clears the
    # process-wide cache, then returns. The graph must still own both pointers.
    opaque, out, _ = capture(left, right, opaque=True)
    with torch.cuda.stream(side):
        assert not probe.workspace_addresses()
    for take in (False, True):
        pred.fill_(take)
        out.zero_()
        opaque.replay()
        torch.testing.assert_close(out, expected if take else torch.zeros_like(out), atol=0, rtol=0)
    _reset_and_wait(opaque, device)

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
        _reset_and_wait(raw, device)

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
        _reset_and_wait(graph, device)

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
        _reset_and_wait(failed, device)


def _check_threaded_stream_matmul(device, *, per_thread=False):
    probe = _workspace_probe()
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
    _reset_and_wait(evicted, device)

    cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold, capture_error_mode="thread_local"), device_branch(pred):
        assert worker.run(handle, left, right, out, True, empty_before_join=True)
    cold.replay()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    _reset_and_wait(cold, device)

    with torch.cuda.graph(threaded, capture_error_mode="thread_local"):
        # Re-establish the eager entry if Torch flushed it on entering the root graph.
        warm_worker = set(worker.run(handle, left, right, out, False))
        with device_branch(pred):
            captured = set(worker.run(handle, left, right, out, True))
    pool = threaded.pool()
    assert set(worker.run(handle, left, right, out, False)) == warm_worker
    torch.cuda.synchronize(device)
    torch._C._cuda_clearCublasWorkspaces()
    live = _live_workspace_addresses(device, pool)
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
    _reset_and_wait(threaded, device)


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
    probe = _workspace_probe()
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
        _reset_and_wait(graph, device)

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
    _reset_and_wait(retry, device)


def _check_unrelated_per_thread_matmul(device):
    probe = _workspace_probe()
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
    probe = _workspace_probe()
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
    lanes = 32
    math = (
        DenseUpdate(DenseUpdateConfig((SCAN_TARGET,), chunk_size=3))
        .build(scan_facts(device, torch.float32))
        .overlay_math
    )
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
    _reset_and_wait(graph, device)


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
    _reset_and_wait(eight.graph, device)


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
    _reset_and_wait(graph, device)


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
    probe = _workspace_probe()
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
    _reset_and_wait(graph, device)


def _check_branch_matmul_with_other_pool(device):
    probe = _workspace_probe()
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
    _reset_and_wait(graph, device)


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


class _FakeGraphBindings:
    device, pool = 3, (17, 0)
    parent, child = 91, 92

    def __init__(self, failures, async_allocator):
        self.failures = failures
        self.pending = failures.copy()
        self.async_allocator = async_allocator
        self.users = {"device": 0 if async_allocator else 2, "host": 2}
        self.active = {"device": object(), "host": object()}
        self.stream = self.parent
        self.in_child = False
        self.native_child = Mock(child_id=lambda: self.child if self.in_child else None)
        self.native_child.unwind.side_effect = self.unwind

    def capture_pool(self):
        return self.pool

    def capture_id(self):
        return self.stream

    def child_capture(self):
        return self.native_child

    def fail(self, point):
        if point in self.pending:
            self.pending.remove(point)
            raise RuntimeError(point)

    def unwind(self):
        if self.stream == self.child and self.active["host"] is not None and "invalidated end" not in self.failures:
            self.switch("end")

    def mark(self, kind, device, pool, capture):
        assert (device, pool, capture) == (self.device, self.pool, self.stream)
        if kind == "host" and self.stream == self.child:
            self.fail("end host marker")
        if kind == "device" and self.async_allocator:
            return None
        incoming = self.active[kind]
        return Mock(recover=lambda parent: parent == self.parent and self.active[kind] not in (None, incoming))

    def mark_device(self, *args):
        return self.mark("device", *args)

    def mark_host(self, *args):
        return self.mark("host", *args)

    def release_device(self, device, pool):
        assert device == self.device
        self.release("device", pool)

    def release_host(self, pool):
        self.release("host", pool)

    def release(self, kind, pool):
        assert pool == self.pool and self.users[kind] > 1
        self.fail(f"{kind} release")
        self.users[kind] -= 1

    def switch(self, phase):
        self.fail(f"before {phase}")
        if phase == "end":
            self.fail("invalidated end")
            self.stream, self.in_child = self.parent, False
        self.active.update(device=None, host=None)
        self.users["device"] += int(not self.async_allocator)
        self.active["device"] = object()
        self.fail(f"between {phase} reopens")
        self.users["host"] += 1
        self.active["host"] = object()
        self.in_child = phase == "begin"
        self.stream = self.child if self.in_child else self.parent
        if phase == "end" and self.pending.intersection(("sibling reset", _RNG_END_ERROR)):
            self.users["device"] -= int(not self.async_allocator)
            self.users["host"] -= 1
            self.fail("sibling reset")
            self.fail(_RNG_END_ERROR)
        self.fail(f"after {phase}")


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
    if async_allocator and "device release" in failures:
        pytest.skip("cudaMallocAsync does not release device references")
    bindings = _FakeGraphBindings(failures, async_allocator)
    graph = Mock()
    graph.begin_capture_to_if_node.side_effect = lambda _predicate: bindings.switch("begin")
    graph.end_capture_to_conditional_node.side_effect = lambda: bindings.switch("end")
    monkeypatch.setattr("pllm.execution.torch_private.cuda_graph_bindings", lambda: bindings)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: bindings.device)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: bindings.stream)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_stream", lambda selected: setattr(bindings, "stream", selected))

    with pytest.raises(RuntimeError) as raised, conditional_node(graph, torch.tensor(True), None):
        bindings.fail("body")
    assert str(raised.value) == primary
    assert not bindings.pending
    assert graph.end_capture_to_conditional_node.call_count == int(ended)
    if "end host marker" in failures:
        bindings.native_child.unwind.assert_called_once()
        assert not bindings.in_child
    expected = 2 - int("sibling reset" in failures or _RNG_END_ERROR in failures)
    assert bindings.users == {"device": 0 if async_allocator else expected, "host": expected}
    assert bindings.stream == bindings.parent
    if len(failures) > 1:
        assert any(next(iter(failures - {"body"})) in note for note in raised.value.__notes__)
