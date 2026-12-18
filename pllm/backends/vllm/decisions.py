"""Reliable per-generation decision delivery, independent of trace retention and callbacks."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch

from pllm.backends.vllm.control import DecisionBatch, DecisionRequest
from pllm.contracts.backend_attachment import DecisionSpec
from pllm.contracts.feedback import DecisionOutput
from pllm.contracts.packed_rows import PackedRows
from pllm.contracts.request_identity import RequestIdentity
from pllm.contracts.tensor_layout import TensorDType
from pllm.execution.tensor_frame import DecisionRows


@dataclass(slots=True)
class _Record:
    identity: RequestIdentity
    generation: str
    retain: bool
    codes: dict[int, int] = field(default_factory=lambda: {})
    scores: dict[int, tuple[float, ...]] = field(default_factory=lambda: {})
    # Positions at or below this offset have already been delivered and evicted to keep long streams bounded.
    delivered_until: int = -1

    def output(self, spec: DecisionSpec, request: DecisionRequest) -> DecisionOutput:
        positions = request.positions(spec)
        # Async scheduling can compute a lookahead row beyond EOS. Only consumed offsets belong to this sample.
        try:
            if spec.dtype is TensorDType.INT32:
                return DecisionOutput(spec.name, positions, codes=tuple(self.codes[p] for p in positions))
            return DecisionOutput(spec.name, positions, scores=tuple(self.scores[p] for p in positions))
        except KeyError as error:
            raise ValueError(f"missing decision row for {request.request_id} at position {error.args[0]}") from error

    def evict_through(self, offset: int) -> None:
        if offset <= self.delivered_until:
            return
        self.delivered_until = offset
        for store in (self.codes, self.scores):
            for stale in [pos for pos in store if pos <= offset]:
                del store[stale]


@dataclass(slots=True)
class _Slot:
    host: torch.Tensor
    ready: torch.cuda.Event | None
    destinations: tuple[tuple[_Record, int], ...] = ()


class DecisionCollector:
    """Bounded pinned transfers with backpressure. Records survive scheduler retirement until collection."""

    def __init__(self, spec: DecisionSpec, device: torch.device, *, slots: int = 2) -> None:
        if slots < 1:
            raise ValueError("decision delivery requires at least one host slot")
        self.spec = spec
        self.device = device
        self._active: dict[str, _Record] = {}
        self._records: dict[tuple[str, str], _Record] = {}
        self._pending: deque[_Slot] = deque()
        cuda = device.type == "cuda"
        self._free = [
            _Slot(
                torch.empty(spec.shape(spec.rows), dtype=spec.dtype.torch, device="cpu", pin_memory=cuda),
                torch.cuda.Event() if cuda else None,
            )
            for _ in range(slots)
        ]

    def check_admit(self, entries: Sequence[tuple[RequestIdentity, str, bool]]) -> None:
        """Validate a batch before mutating driver or collector state."""
        seen_ids: set[str] = set()
        seen_keys: set[tuple[str, str]] = set()
        for identity, generation, _retain in entries:
            key = identity.request_id, generation
            if (
                not generation
                or identity.request_id in self._active
                or identity.request_id in seen_ids
                or key in self._records
                or key in seen_keys
            ):
                raise ValueError(f"missing or conflicting decision generation for {identity.request_id}")
            seen_ids.add(identity.request_id)
            seen_keys.add(key)

    def admit_batch(self, entries: Sequence[tuple[RequestIdentity, str, bool]]) -> None:
        self.check_admit(entries)
        for identity, generation, retain in entries:
            self._records[identity.request_id, generation] = self._active[identity.request_id] = _Record(
                identity, generation, retain
            )

    def admit(self, identity: RequestIdentity, generation: str, *, retain: bool = True) -> None:
        self.admit_batch(((identity, generation, retain),))

    def record(self, expected: PackedRows, rows: DecisionRows | None) -> None:
        if rows is None:
            if expected:
                raise ValueError(f"missing required decision rows for step {expected.batch.step_id}")
            return
        rows.validate(self.spec, expected)
        if len(expected) > self.spec.rows or rows.values.device.type != self.device.type:
            raise ValueError("decision rows exceed planned capacity or use the wrong device")
        destinations: list[tuple[_Record, int]] = []
        for identity, position in zip(rows.identities, rows.positions, strict=True):
            record = self._active.get(identity.request_id)
            # Admission interns the identity. Reuse of the same textual id must never retarget an old copy.
            if record is None or record.identity is not identity:
                raise ValueError(f"stale decision generation for {identity.request_id}")
            destinations.append((record, position))
        if not self._free:
            self._drain_one()
        slot = self._free.pop()
        slot.destinations = tuple(destinations)
        slot.host[: len(expected)].copy_(rows.values.detach(), non_blocking=True)
        if slot.ready is not None:
            stream = torch.cuda.current_stream(rows.values.device)
            rows.values.record_stream(stream)
            slot.ready.record(stream)
        self._pending.append(slot)

    def _drain_one(self) -> None:
        slot = self._pending.popleft()
        try:
            if slot.ready is not None:
                slot.ready.synchronize()
            values = slot.host[: len(slot.destinations)]
            # Padding is uninitialized. Check all committed scores, including any lookahead past EOS.
            if self.spec.dtype is TensorDType.FLOAT32 and not torch.isfinite(values).all():
                raise ValueError(f"decision {self.spec.name!r} returned nonfinite scores")
            for (record, position), value in zip(slot.destinations, values, strict=True):
                if position <= record.delivered_until or position in record.codes or position in record.scores:
                    raise ValueError(f"duplicate decision position {position} for {record.identity.request_id}")
                if self.spec.dtype is TensorDType.INT32:
                    record.codes[position] = int(value)
                else:
                    record.scores[position] = tuple(float(score) for score in value)
        finally:
            slot.destinations = ()
            self._free.append(slot)

    def drain(self) -> None:
        while self._pending:
            self._drain_one()

    def collect(self, requests: tuple[DecisionRequest, ...]) -> DecisionBatch:
        self.drain()
        entries: list[tuple[str, str, DecisionOutput]] = []
        evictions: list[tuple[_Record, int]] = []
        for request in requests:
            record = self._records.get((request.request_id, request.generation))
            if record is None:
                raise ValueError(f"missing or stale decision generation for {request.request_id}")
            output = record.output(self.spec, request)
            entries.append((request.request_id, request.generation, output))
            if output.positions:
                evictions.append((record, output.positions[-1]))
        # Evict only after every request in the batch succeeds so failed collections remain atomic.
        for record, last_position in evictions:
            record.evict_through(last_position)
        return DecisionBatch(tuple(entries))

    def discard(self, request_ids: Iterable[str], *, generation: str | None = None) -> None:
        keys = set(request_ids)
        # A late cancellation for an earlier generation cannot release its replacement.
        # Empty request_ids with an explicit generation cleans up entries aborted before add_requests rebinding.
        if generation is None:
            targets = tuple(pair for pair in self._records if pair[0] in keys)
        elif not keys:
            targets = tuple(pair for pair in self._records if pair[1] == generation)
        else:
            targets = tuple((key, generation) for key in keys)
        for key, token in targets:
            record = self._records.pop((key, token), None)
            if record is not None and self._active.get(key) is record:
                del self._active[key]

    def retire(self, request_ids: Iterable[str]) -> None:
        for key in request_ids:
            record = self._active.pop(key, None)
            if record is not None and not record.retain:
                del self._records[key, record.generation]

    def clear(self) -> None:
        # Abort must synchronize pending transfers and return slots without validating rejected values.
        try:
            while self._pending:
                slot = self._pending.popleft()
                try:
                    if slot.ready is not None:
                        slot.ready.synchronize()
                finally:
                    slot.destinations = ()
                    self._free.append(slot)
        finally:
            self._active.clear()
            self._records.clear()
