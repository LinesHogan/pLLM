"""Retain CUDA event objects for numeric Rust ledger fences.

Polling never waits; consumers order reuse dependencies on their own stream.
"""

from contextlib import AbstractContextManager, nullcontext

import numpy as np
import numpy.typing as npt
import torch

Slots = npt.NDArray[np.int64]


def stream_scope(stream: torch.cuda.Stream | None) -> AbstractContextManager[None]:
    return nullcontext() if stream is None else torch.cuda.stream(stream)


def record_event(stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
    if stream is None:
        return None
    event = torch.cuda.Event()
    event.record(stream)
    return event


class PageEvents:
    """Keep CUDA objects alive for the numeric event IDs retained by a Rust ledger."""

    def __init__(self) -> None:
        self._events: dict[int, torch.cuda.Event] = {}

    def add(self, event: torch.cuda.Event | None) -> int:
        """Register a completion without querying or waiting on it."""
        if event is None:
            return 0
        key = id(event)
        self._events[key] = event
        return key

    def get(self, key: int) -> torch.cuda.Event | None:
        """Resolve a retained event for an explicit page snapshot."""
        return self._events[key] if key else None

    def completed(self) -> Slots:
        """Poll fences; queries never wait for device work."""
        return np.fromiter((key for key, event in self._events.items() if event.query()), dtype=np.int64)

    def order(self, keys: Slots, stream: torch.cuda.Stream | None) -> None:
        """Enqueue the ledger's reuse and producer dependencies on the consuming stream."""
        for key in keys.tolist():
            assert stream is not None
            stream.wait_event(self._events[key])

    def retain(self, keys: Slots) -> None:
        """Discard event objects only after the ledger stops referring to them."""
        retained = set(keys.tolist())
        for key in tuple(self._events):
            if key not in retained:
                del self._events[key]
