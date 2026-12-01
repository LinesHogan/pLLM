"""Device-selected CUDA graph branches shared by scans and adaptive model slices."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

from pllm.execution.torch_private import (
    ConditionalWorker,
    CudaPoolHandle,
    capture_cleanup,
    captured_blas,
    conditional_node,
    cuda_graph_bindings,
)


@dataclass
class _BranchPool:
    handle: CudaPoolHandle
    workers: dict[torch.device, ConditionalWorker] = field(default_factory=dict[torch.device, ConditionalWorker])

    def worker(self, device: torch.device) -> ConditionalWorker:
        if device not in self.workers:
            self.workers[device] = cuda_graph_bindings().Worker()
        return self.workers[device]


@dataclass(frozen=True)
class _BranchCapture:
    device: torch.device
    owner: ConditionalWorker
    worker_leased: bool


_pool: ContextVar[_BranchPool | None] = ContextVar("conditional_graph_pool", default=None)
# Nested branches inherit the root graph's lifetime and the lease on its worker.
_active: ContextVar[_BranchCapture | None] = ContextVar("conditional_branch", default=None)


@contextmanager
def conditional_graph_pool(pool: CudaPoolHandle) -> Generator[None]:
    """Share a worker across ordered conditional branches captured into this pool."""
    token = _pool.set(_BranchPool(pool))
    try:
        yield
    finally:
        _pool.reset(token)


@contextmanager
def _branch_body(owner: ConditionalWorker, device: torch.device, shared: bool) -> Generator[None]:
    child = torch.cuda.current_stream(device)
    stream = torch.cuda.ExternalStream(owner.stream(), device=device) if shared else child
    with capture_cleanup(lambda: owner.collect_workspaces(stream.cuda_stream)):
        if not shared:
            with captured_blas(owner):
                yield
            return
        stream.wait_stream(child)
        with capture_cleanup(lambda: child.wait_stream(stream)), torch.cuda.stream(stream), captured_blas(owner):
            yield


@contextmanager
def device_branch(predicate: torch.Tensor, *, share_stream: bool = False) -> Generator[None]:
    """Capture a CUDA IF node. Eager warmup runs every branch without reading its predicate.

    Serialized shared bodies join one exclusive worker into each child capture.
    A branch nested on that worker runs on Torch's child stream until the outer lease ends.
    """
    if not predicate.is_cuda:
        yield
        return
    with torch.cuda.device(predicate.device):
        if not torch.cuda.is_current_stream_capturing():
            yield
            return
        graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        pool = _pool.get()
        active = _active.get()
        if active is None or active.device != predicate.device:
            owner = pool.worker(predicate.device) if pool is not None else cuda_graph_bindings().Worker()
            owner.retain_graph()
            leased = False
        else:
            owner, leased = active.owner, active.worker_leased
        shared = share_stream and pool is not None and not leased
        with conditional_node(graph, predicate, pool.handle if pool is not None else None):
            token = _active.set(_BranchCapture(predicate.device, owner, leased or shared))
            try:
                with _branch_body(owner, predicate.device, shared):
                    yield
            finally:
                _active.reset(token)
