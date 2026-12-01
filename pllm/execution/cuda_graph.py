"""Device-selected CUDA graph branches shared by scans and adaptive model slices."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from pllm.execution.torch_private import CudaPoolHandle, release_graph_pool_scope

_pool: ContextVar[CudaPoolHandle | None] = ContextVar("conditional_graph_pool", default=None)
_branch_stream: ContextVar[dict[int, torch.cuda.Stream] | None] = ContextVar("conditional_branch_stream", default=None)


@contextmanager
def conditional_graph_pool(pool: CudaPoolHandle) -> Generator[None]:
    """Name the owning pool and serialized branch stream while Torch switches scopes for conditional nodes."""
    streams: dict[int, torch.cuda.Stream] = {}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        device = torch.cuda.current_device()
        streams[device] = torch.cuda.Stream(device=device)
    pool_token = _pool.set(pool)
    stream_token = _branch_stream.set(streams)
    try:
        yield
    finally:
        _branch_stream.reset(stream_token)
        _pool.reset(pool_token)


def _release_scope() -> None:
    # Torch's conditional begin/end each reopen the same pool, incrementing its
    # use count, but CUDAGraph.reset releases only the capture's first reference.
    # Balance those extra references; the live graph still owns the pool.
    pool = _pool.get()
    if pool is not None:
        release_graph_pool_scope(pool)


def _shared_branch_stream(device: torch.device, parent: torch.cuda.Stream) -> torch.cuda.Stream | None:
    """Return one capture-scoped non-parent stream so serialized IF nodes share allocator and BLAS scratch."""
    streams = _branch_stream.get()
    if streams is None:
        return None
    index = parent.device_index
    worker = streams.get(index)
    if worker is None or worker.cuda_stream == parent.cuda_stream:
        worker = torch.cuda.Stream(device=device)
        if worker.cuda_stream == parent.cuda_stream:
            worker = torch.cuda.Stream(device=device)
        streams[index] = worker
    return worker


@contextmanager
def device_branch(predicate: torch.Tensor, *, share_stream: bool = False) -> Generator[None]:
    """Capture a CUDA IF node; cold warmup runs every branch without reading its predicate.

    When `share_stream=True` inside `conditional_graph_pool`, the branch body runs on one
    capture-scoped worker stream joined into the conditional child capture, letting ordered
    IF nodes reuse a single allocator cache and cuBLAS workspace across lanes and targets.
    """
    graph = (
        torch.cuda.CUDAGraph.get_currently_capturing_graph()
        if predicate.is_cuda and torch.cuda.is_current_stream_capturing()
        else None
    )
    if graph is None:
        yield
        return
    parent = torch.cuda.current_stream(predicate.device)
    worker = _shared_branch_stream(predicate.device, parent) if share_stream else None
    graph.begin_capture_to_if_node(predicate)  # pyright: ignore[reportUnknownMemberType]
    _release_scope()
    try:
        if worker is None:
            yield
        else:
            child = torch.cuda.current_stream(predicate.device)
            worker.wait_stream(child)
            try:
                with torch.cuda.stream(worker):
                    yield
            finally:
                child.wait_stream(worker)
    finally:
        graph.end_capture_to_conditional_node()  # pyright: ignore[reportUnknownMemberType]
        _release_scope()
