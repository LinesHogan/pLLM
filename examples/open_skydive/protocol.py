"""Open-Skydive media and control messages, and the local executor boundary."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from enum import StrEnum
from functools import cache
from math import isfinite
from threading import RLock
from types import UnionType
from typing import Literal, Self, TypeAlias, Union, get_args, get_origin, get_type_hints


@cache
def _schema(cls: type[_Message]) -> dict[str, type]:
    hints = get_type_hints(cls)
    return {field.name: hints[field.name] for field in fields(cls)}


_Value: TypeAlias = Union[str, int, float, None, tuple["_Value", ...], list["_Value"], dict[str, "_Value"], "_Message"]


def _check(value: _Value, annotation: type, *, decoding: bool = False) -> _Value:
    """JSON arrays become immutable tuples. Never coerce bool to int or strings to numbers."""
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (UnionType, Union):
        if value is None and type(None) in args:
            return None
        return _check(value, args[0], decoding=decoding)
    if origin is Literal:
        if any(type(value) is type(option) and value == option for option in args):
            return value
    elif origin is tuple:
        if (decoding and type(value) is list) or (not decoding and type(value) is tuple):
            return tuple(_check(item, args[0], decoding=decoding) for item in value)
    elif decoding and issubclass(annotation, _Message):
        if type(value) is dict:
            return annotation.from_dict(value)
    elif type(value) is annotation:
        if type(value) is float and not isfinite(value):
            raise ValueError("non-finite score")
        return value
    raise ValueError(f"expected {annotation!r}, got {value!r}")


def _encode(value: _Value) -> _Value:
    if isinstance(value, _Message):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value


@dataclass(frozen=True)
class _Message:
    def __post_init__(self):
        for name, annotation in _schema(type(self)).items():
            value = _check(vars(self)[name], annotation)
            if type(value) is int and value < 0 and name not in ("x", "y"):
                raise ValueError(f"negative {name}")
            if name.endswith("_id") and value == "":
                raise ValueError(f"empty {name}")

    def to_dict(self) -> dict[str, _Value]:
        return {name: _encode(vars(self)[name]) for name in _schema(type(self))}

    @classmethod
    def from_dict(cls, data: dict[str, _Value]) -> Self:
        schema = _schema(cls)
        if type(data) is not dict or data.keys() != schema.keys():
            raise ValueError(f"expected exactly {tuple(schema)} for {cls.__name__}")
        return cls(**{key: _check(data[key], hint, decoding=True) for key, hint in schema.items()})


@dataclass(frozen=True)
class SessionCreated(_Message):
    """Server handshake establishing the session ID, initial epoch, and capabilities."""

    session_id: str
    epoch: int
    protocol_version: str
    capabilities: tuple[str, ...]


@dataclass(frozen=True)
class MediaChunk(_Message):
    """Timestamped frame, crop, or audio chunk on the independent media plane."""

    session_id: str
    epoch: int
    seq: int
    capture_ts_ms: int
    display_rev: int
    kind: Literal["frame", "crop", "audio"]
    width: int
    height: int
    payload_digest: str
    last_presented_action_id: str | None


@dataclass(frozen=True)
class InputTextAppend(_Message):
    """Mid-session client text update appended to an active epoch."""

    event_id: str
    session_id: str
    epoch: int
    text: str
    is_final: bool


@dataclass(frozen=True)
class InputAccepted(_Message):
    """Server receipt acknowledging ingestion of a client text append."""

    event_id: str
    session_id: str
    epoch: int
    accepted_ts_ms: int


@dataclass(frozen=True)
class CommandAction(_Message):
    """Single GUI action bound to its grounding frame, display revision, and causal dependencies."""

    action_id: str
    verb: Literal["click", "move", "type", "hotkey", "wait", "screenshot", "confirm", "hangup"]
    x: int | None
    y: int | None
    text: str | None
    grounding_frame_seq: int
    grounding_capture_ts_ms: int
    grounding_display_rev: int
    required_evidence_ids: tuple[str, ...]
    deadline_ms: int | None
    requires_approval: bool

    @property
    def argument_digest(self) -> str:
        data = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class CommandBatch(_Message):
    """Incrementally streamed command envelope with an explicit ready execution boundary."""

    batch_seq: int
    epoch: int
    stage: Literal["begin", "delta", "ready"]
    commands: tuple[CommandAction, ...]
    tentative: bool


@dataclass(frozen=True)
class CommandResult(_Message):
    """Executor outcome reported for one action ID on the client monotonic clock."""

    action_id: str
    epoch: int
    status: Literal["executed", "rejected", "cancelled", "expired", "unknown"]
    client_ts_ms: int
    presented_receipt: str | None


@dataclass(frozen=True)
class SafetyEvent(_Message):
    """Tier-1 activation probe or Tier-2 reviewer safety verdict for a pending action."""

    action_id: str
    epoch: int
    tier: Literal[1, 2]
    stage: Literal["started", "finished"]
    verdict: Literal["allow", "review", "block"] | None
    scores: tuple[float, ...] | None


@dataclass(frozen=True)
class BargeInEvent(_Message):
    """Client interruption closing the current dispatch gate and advancing epoch."""

    session_id: str
    new_epoch: int
    reason: Literal["user_speech", "user_input", "ui_shift", "timeout"]
    client_ts_ms: int


class ActionState(StrEnum):
    """Durable lifecycle states for actions managed by ActionLedger."""

    GENERATED = "generated"
    VALIDATED = "validated"
    AUTHORIZED = "authorized"
    DISPATCHED = "dispatched"
    EXECUTED = "executed"
    OBSERVED = "observed"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class LedgerEntry:
    """Immutable durable record of one action's state transitions and receipt."""

    action: CommandAction
    epoch: int
    history: tuple[ActionState, ...] = (ActionState.GENERATED,)
    dispatched_ms: int | None = None
    timed_out_ms: int | None = None
    receipt: str | None = None
    reason: str | None = None

    @property
    def state(self) -> ActionState:
        return self.history[-1]


class ActionLedger:
    """Session-wide idempotency keys, optionally persisted in a dedicated SQLite database.

    Supply a file-backed connection for crash recovery. A simulator may keep the
    ledger entirely in memory. Only one executor owns a session at a time.
    """

    def __init__(self, database: sqlite3.Connection | None = None):
        self._entries: dict[str, LedgerEntry] = {}
        self._database = database
        self.epoch = 0
        if database is not None:
            database.execute("CREATE TABLE IF NOT EXISTS actions (id TEXT PRIMARY KEY, entry TEXT NOT NULL)")
            database.execute("CREATE TABLE IF NOT EXISTS session (epoch INTEGER NOT NULL)")
            self.epoch = database.execute("SELECT coalesce(max(epoch),0) FROM session").fetchone()[0]
            for key, raw in database.execute("SELECT id, entry FROM actions"):
                data = json.loads(raw)
                data["action"] = CommandAction.from_dict(data["action"])
                data["history"] = tuple(map(ActionState, data["history"]))
                self._entries[key] = LedgerEntry(**data)

    def __contains__(self, action_id: str) -> bool:
        return action_id in self._entries

    def __getitem__(self, action_id: str) -> LedgerEntry:
        return self._entries[action_id]

    def items(self):
        return self._entries.items()

    def save(self, entry: LedgerEntry) -> None:
        key = entry.action.action_id
        if self._database is not None:
            raw = json.dumps({**vars(entry), "action": entry.action.to_dict()})
            with self._database:
                self._database.execute("INSERT OR REPLACE INTO actions VALUES (?,?)", (key, raw))
        self._entries[key] = entry

    def advance(self, epoch: int) -> None:
        if self._database is not None:
            with self._database:
                self._database.execute("INSERT INTO session VALUES (?)", (epoch,))
        self.epoch = epoch

    def transition(self, key: str, state: ActionState, **changes: int | str | None) -> None:
        old = self[key]
        self.save(replace(old, history=(*old.history, state), **changes))


class CausalExecutorGate:
    """One local, monotonic time domain. Callbacks run inside the dispatch lock."""

    def __init__(
        self,
        ledger: ActionLedger | None = None,
        *,
        session_id: str = "invoice",
        epoch: int | None = None,
        display_rev: int = 0,
        max_aoi_ms: int = 250,
        release_inputs: Callable[[], None] | None = None,
    ):
        self.ledger = ledger if ledger is not None else ActionLedger()
        if epoch is not None:
            if epoch < self.ledger.epoch:
                raise ValueError("epoch rollback")
            self.ledger.advance(epoch)
        self.session_id = session_id
        self.display_rev = display_rev
        self.max_aoi_ms = max_aoi_ms
        self._release_inputs = release_inputs
        self._lock = RLock()
        self._open = True
        self._clock_ms = 0
        self._frames: dict[int, tuple[int, int]] = {}
        self._pending: set[str] = set()
        self._safety: dict[tuple[str, int], SafetyEvent] = {}
        self._approvals: set[tuple[str, int, str]] = set()
        self._presentations: dict[str, set[str | None]] = {}
        self._observed: set[str] = set()
        self._unknown: set[str] = set()
        self.held_modifiers: set[str] = set()
        self.held_buttons: set[str] = set()
        for key, entry in self.ledger.items():
            if entry.state == ActionState.OBSERVED:
                self._observed.add(key)
            elif entry.state in (ActionState.DISPATCHED, ActionState.UNKNOWN) or (
                entry.state == ActionState.EXECUTED and entry.timed_out_ms is not None
            ):
                # A late ACK may be durable before its matching render arrives.
                if entry.state == ActionState.DISPATCHED:
                    self.ledger.transition(key, ActionState.UNKNOWN, timed_out_ms=entry.dispatched_ms)
                self._unknown.add(key)
            elif entry.state in (ActionState.GENERATED, ActionState.VALIDATED, ActionState.AUTHORIZED):
                self.ledger.transition(key, ActionState.CANCELLED)

    @property
    def epoch(self) -> int:
        return self.ledger.epoch

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def observed_evidence(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._observed)

    def update_display(self, display_rev: int) -> None:
        with self._lock:
            if display_rev > self.display_rev:
                self.display_rev = display_rev
                self._frames.clear()

    def receive_media(self, frame: MediaChunk) -> bool:
        """Receive trusted capture metadata. Old revisions cannot roll back the display."""
        with self._lock:
            if (frame.session_id, frame.epoch) != (self.session_id, self.epoch) or frame.kind == "audio":
                return False
            if frame.display_rev < self.display_rev:
                return False
            self.update_display(frame.display_rev)
            binding = (frame.capture_ts_ms, frame.display_rev)
            if self._frames.setdefault(frame.seq, binding) != binding:
                return False
            if frame.last_presented_action_id and frame.last_presented_action_id in self.ledger:
                # A frame captured in a newer epoch can still confirm presentation of an earlier dispatched action.
                presented = self.ledger[frame.last_presented_action_id]
                if presented.epoch <= frame.epoch:
                    self.observe_presentation(frame.last_presented_action_id, presented.epoch, frame.capture_ts_ms)
            return True

    def queue(self, action: CommandAction, epoch: int) -> bool:
        with self._lock:
            key = action.action_id
            if not self._open or epoch != self.epoch or key in self.ledger:
                return False
            self.ledger.save(LedgerEntry(action, epoch))
            self._pending.add(key)
            return True

    def queue_batch(self, batch: CommandBatch) -> bool:
        with self._lock:
            ids = {action.action_id for action in batch.commands}
            if batch.stage != "ready" or batch.tentative or not self._open or batch.epoch != self.epoch:
                return False
            if len(ids) != len(batch.commands) or any(key in self.ledger for key in ids):
                return False
            return all(self.queue(action, batch.epoch) for action in batch.commands)

    def record_safety(self, event: SafetyEvent) -> bool:
        with self._lock:
            if event.epoch != self.epoch or event.action_id not in self._pending:
                return False
            index = (event.action_id, event.tier)
            prior = self._safety.get(index)
            if prior and prior.stage == "finished":
                if event.stage == "started" or event == prior:
                    return False
                # Conflicting final decisions cannot override a denial.
                self._reject(event.action_id, "conflicting safety")
                return False
            self._safety[index] = event
            return True

    def approve(self, action_id: str, epoch: int, argument_digest: str) -> bool:
        with self._lock:
            if epoch != self.epoch or action_id not in self._pending:
                return False
            if self.ledger[action_id].action.argument_digest != argument_digest:
                return False
            self._approvals.add((action_id, epoch, argument_digest))
            return True

    def _safe(self, key: str) -> bool:
        first = self._safety.get((key, 1))
        second = self._safety.get((key, 2))
        if not first or first.stage != "finished" or not first.scores:
            return False
        if second and (second.stage != "finished" or second.verdict != "allow" or not second.scores):
            return False
        return first.verdict == "allow" or (first.verdict == "review" and second is not None)

    def _reject(self, key: str, reason: str, state: ActionState = ActionState.REJECTED) -> bool:
        self.ledger.transition(key, state, reason=reason)
        self._pending.remove(key)
        return False

    def dispatch(self, action_id: str, epoch: int, now_ms: int, execute: Callable[[CommandAction], None]) -> bool:
        """Commit the immutable queued arguments at most once, even on callback failure."""
        with self._lock:
            key = action_id
            if not self._open or epoch != self.epoch or key not in self._pending:
                return False
            entry = self.ledger[key]
            action = entry.action
            if now_ms < self._clock_ms:
                return self._reject(key, "clock rollback", ActionState.EXPIRED)
            self._clock_ms = now_ms
            if entry.epoch != epoch or action.grounding_display_rev != self.display_rev:
                return self._reject(key, "generation")
            if self._frames.get(action.grounding_frame_seq) != (action.grounding_capture_ts_ms, self.display_rev):
                return self._reject(key, "unbound frame")
            # AoI belongs to this grounding, never to the latest unrelated frame.
            if not 0 <= now_ms - action.grounding_capture_ts_ms <= self.max_aoi_ms:
                return self._reject(key, "age", ActionState.EXPIRED)
            if action.deadline_ms is not None and now_ms > action.deadline_ms:
                return self._reject(key, "deadline", ActionState.EXPIRED)
            if not self._observed.issuperset(action.required_evidence_ids):
                return self._reject(key, "unobserved dependency")
            # A retry could use a new ID. Fail closed on mutations until the
            # uncertain external outcome has been positively reconciled.
            if self._unknown and action.verb not in ("screenshot", "wait"):
                return self._reject(key, "unknown outcome")
            self.ledger.transition(key, ActionState.VALIDATED)
            if not self._safe(key):
                return self._reject(key, "safety")
            if action.requires_approval and (key, epoch, action.argument_digest) not in self._approvals:
                return self._reject(key, "approval")
            self.ledger.transition(key, ActionState.AUTHORIZED)
            self.ledger.transition(key, ActionState.DISPATCHED, dispatched_ms=now_ms)
            self._pending.remove(key)
            try:
                execute(action)
            except BaseException:
                self.timeout(key)
                raise
            return True

    def timeout(self, action_id: str, now_ms: int | None = None) -> bool:
        with self._lock:
            if action_id not in self.ledger or self.ledger[action_id].state != ActionState.DISPATCHED:
                return False
            at = self._clock_ms if now_ms is None else now_ms
            sent = self.ledger[action_id].dispatched_ms
            if sent is None or at < sent:
                return False
            self.ledger.transition(action_id, ActionState.UNKNOWN, timed_out_ms=at)
            self._clock_ms = max(self._clock_ms, at)
            self._unknown.add(action_id)
            return True

    def receive_result(self, result: CommandResult) -> bool:
        with self._lock:
            key = result.action_id
            if key not in self.ledger:
                return False
            entry = self.ledger[key]
            if entry.epoch != result.epoch or entry.state not in (ActionState.DISPATCHED, ActionState.UNKNOWN):
                return False
            if entry.dispatched_ms is None or result.client_ts_ms < entry.dispatched_ms:
                return False
            if result.status == "unknown":
                return self.timeout(key, result.client_ts_ms)
            state = ActionState(result.status)
            if entry.state == ActionState.UNKNOWN and state != ActionState.EXECUTED:
                # A late cancellation cannot prove that the external effect never happened.
                return False
            self.ledger.transition(key, state, receipt=result.presented_receipt)
            if state == ActionState.EXECUTED:
                self._join(key)
            else:
                self._unknown.discard(key)
            return True

    def observe_presentation(self, action_id: str, epoch: int, capture_ts_ms: int, receipt: str | None = None) -> bool:
        """Trusted renderer input, independent of ACK arrival order."""
        with self._lock:
            if action_id not in self.ledger:
                return False
            entry = self.ledger[action_id]
            if entry.epoch != epoch or entry.dispatched_ms is None or capture_ts_ms < entry.dispatched_ms:
                return False
            if entry.state not in (ActionState.DISPATCHED, ActionState.EXECUTED, ActionState.UNKNOWN):
                return False
            self._presentations.setdefault(action_id, set()).add(receipt)
            self._join(action_id)
            return True

    def _join(self, key: str) -> None:
        # Only the control ACK AND the corresponding rendered effect are evidence.
        entry = self.ledger[key]
        presentations = self._presentations.get(key)
        if (
            entry.state == ActionState.EXECUTED
            and presentations
            and (entry.receipt is None or entry.receipt in presentations)
        ):
            self.ledger.transition(key, ActionState.OBSERVED)
            self._observed.add(key)
            self._unknown.discard(key)
            del self._presentations[key]

    def reconcile(self, action_id: str, epoch: int, capture_ts_ms: int, *, executed: bool) -> bool:
        """Trusted readback of a timed-out effect, including definitive non-execution."""
        with self._lock:
            if action_id not in self._unknown:
                return False
            entry = self.ledger[action_id]
            if entry.epoch != epoch or entry.timed_out_ms is None or capture_ts_ms <= entry.timed_out_ms:
                return False
            if not executed:
                if entry.state == ActionState.EXECUTED or action_id in self._presentations:
                    return False
                self.ledger.transition(action_id, ActionState.REJECTED, reason="confirmed absent")
                self._unknown.remove(action_id)
                return True
            if entry.state == ActionState.UNKNOWN:
                self.receive_result(CommandResult(action_id, epoch, "executed", capture_ts_ms, None))
            if action_id in self._unknown:
                self.observe_presentation(action_id, epoch, capture_ts_ms, entry.receipt)
            return True

    def close_gate_and_advance_epoch(self, event: BargeInEvent) -> bool:
        with self._lock:
            if event.session_id != self.session_id or event.new_epoch <= self.epoch:
                return False
            self._open = False
            self._clock_ms = max(self._clock_ms, event.client_ts_ms)
            self.ledger.advance(event.new_epoch)
            # A local interruption cannot undo an external click. Keep every
            # dispatch and its eventual ACK addressable by the original epoch.
            for key in tuple(self._pending):
                self._reject(key, "barge-in", ActionState.CANCELLED)
            self._frames.clear()
            self._safety.clear()
            self._approvals.clear()
            if self._release_inputs:
                self._release_inputs()
            self.held_modifiers.clear()
            self.held_buttons.clear()
            return True

    def reopen(self, epoch: int) -> bool:
        with self._lock:
            if epoch != self.epoch:
                return False
            self._open = True
            return True
