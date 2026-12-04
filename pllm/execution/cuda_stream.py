"""Small CUDA helpers: stream readiness between producer and consumer, non-blocking uploads and device counters.

The PTTS arena, the tensor executor and host workloads upload small host lists with `upload`; step capture reuses
`PinnedStaging` for its per-step index table; state execution keeps diagnostics in `DeviceCounters`.
None of them makes the host wait for the stream.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager

import numpy as np
import numpy.typing as npt
import torch

from pllm.execution.admission import WindowBackpressure


def upload(
    values: Sequence[float] | Sequence[Sequence[float]] | npt.NDArray[np.int64],
    device: torch.device,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Copy small host lists (indices, or values with a float `dtype`) to `device` without blocking the host.

    `torch.tensor(values, device=cuda)` copies from pageable memory, which makes the host wait for
    the stream. Staging through pinned memory lets the copy queue behind the GPU work instead.
    """
    host = torch.tensor(values, dtype=dtype)
    return host.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else host.to(device)


class PinnedStaging:
    """Pinned host buffers reused for one recurring upload, such as a per-step index table.

    `torch.Tensor.pin_memory()` allocates through the host caching allocator on every call. Here a
    buffer is refilled once the copy that last read it has finished; that is a non-blocking event query,
    and while every buffer is still in flight a new one is added instead of waiting.
    """

    def __init__(self, *, capacity: int = 0, slots: int = 0, wait_if_busy: bool = False) -> None:
        self._wait_if_busy = wait_if_busy
        self._capacity = capacity
        self._bounded = slots > 0
        self._buffers: list[tuple[torch.Tensor, torch.cuda.Event]] = []
        self._buffers.extend(
            (torch.empty(capacity, dtype=torch.long, pin_memory=True), torch.cuda.Event()) for _ in range(slots)
        )
        self._current: tuple[torch.Tensor, torch.cuda.Event] | None = None

    def take(self, size: int) -> npt.NDArray[np.int64]:
        """A zeroed int64 view of pinned host storage, valid until the next `take`."""
        # An oversized request can never fit, so WindowBackpressure would retry forever.
        if self._bounded and size > self._capacity:
            raise ValueError(f"pinned staging size {size} exceeds reserved capacity {self._capacity}")
        index = next(
            (i for i, (host, event) in enumerate(self._buffers) if host.numel() >= size and event.query()), None
        )
        if index is None and self._bounded:
            if not self._wait_if_busy:
                raise WindowBackpressure("pinned staging is still in flight; retry admission after completion")
            index = 0
            self._buffers[index][1].synchronize()
        if index is None:
            # Idle buffers that are too small are dropped; capacities grow in powers of two.
            self._buffers = [item for item in self._buffers if item[0].numel() >= size or not item[1].query()]
            capacity = 1 << max(size - 1, 0).bit_length()
            self._current = (torch.empty(capacity, dtype=torch.long, pin_memory=True), torch.cuda.Event())
        else:
            self._current = self._buffers.pop(index)
        # Move the used buffer to the tail so a full ring waits on its oldest in-flight event at index 0.
        self._buffers.append(self._current)
        host = self._current[0].numpy()[:size]
        host.fill(0)
        return host

    @contextmanager
    def fill(self, table: torch.Tensor) -> Generator[npt.NDArray[np.int64]]:
        """Fill an int64 `table` through a zeroed host array shaped like it, copied into the table on exit (queued
        from a taken pinned buffer for CUDA; a no-op for meta tables while planning)."""
        if not table.is_cuda:
            host = torch.zeros_like(table, device="cpu")
            yield host.numpy()
            table.copy_(host)
            return
        yield self.take(table.numel()).reshape(table.shape)
        self.copy_to(table)

    def copy_to(self, destination: torch.Tensor) -> None:
        """Queue the copy of the taken buffer into `destination` on its device's current stream."""
        assert self._current is not None
        host, copied = self._current
        destination.copy_(host[: destination.numel()].view(destination.shape), non_blocking=True)
        copied.record(torch.cuda.current_stream(destination.device))


class CudaStreamReadiness:
    """A point on a producer stream that consumers on other streams wait for without blocking the host.

    Created right after the producer queues its work; `order_on` makes a consumer stream wait for it.
    """

    __slots__ = ("_producer_stream", "_event")

    def __init__(self, producer_stream: torch.cuda.Stream) -> None:
        event = torch.cuda.Event(blocking=False)
        event.record(producer_stream)
        self._producer_stream = producer_stream
        self._event = event

    @property
    def device(self) -> torch.device:
        return self._producer_stream.device

    def order_on(self, consumer_stream: torch.cuda.Stream) -> None:
        assert consumer_stream.device == self._producer_stream.device
        consumer_stream.wait_event(self._event)

    def synchronize(self) -> None:
        self._event.synchronize()


class DeviceCounters:
    """Two cumulative diagnostics with one ordered asynchronous host snapshot."""

    def __init__(self, device: torch.device) -> None:
        self.device = torch.zeros(2, dtype=torch.int64, device=device)
        self.host = torch.zeros(2, dtype=torch.int64, pin_memory=device.type == "cuda")
        self.ready: torch.cuda.Event | None = None
        self.values = (0, 0)

    def add(self, values: torch.Tensor, stream: torch.cuda.Stream | None) -> None:
        """Order GPU writes to the snapshot; CPU reads only after the latest event."""
        if stream is None and self.device.is_cuda:
            stream = torch.cuda.current_stream(self.device.device)
        if stream is None:
            self.device.add_(values)
            self.host.copy_(self.device)
        else:
            with torch.cuda.stream(stream):
                self.device.record_stream(stream)
                if self.ready is not None:
                    stream.wait_event(self.ready)
                self.device.add_(values)
                self.host.copy_(self.device, non_blocking=True)
                if self.ready is None:
                    self.ready = torch.cuda.Event()
                self.ready.record(stream)

    def read(self, *, wait: bool = False) -> tuple[int, int]:
        """Return the last complete snapshot; `wait` first blocks on the latest copy so no step is missing."""
        if wait and self.ready is not None:
            self.ready.synchronize()
        if self.ready is None or self.ready.query():
            self.values = (int(self.host[0]), int(self.host[1]))
        return self.values


__all__ = ["CudaStreamReadiness", "DeviceCounters", "PinnedStaging", "upload"]
