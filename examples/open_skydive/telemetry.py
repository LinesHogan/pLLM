"""Host wall time for all lanes, and an independent process-tree GPU sampler."""

import asyncio
import os
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns
from typing import Literal

ExecutionMode = Literal["assisted", "native-media"]
Kind = Literal[
    "capture",
    "prep",
    "submit",
    "prefill_decode",
    "decision",
    "gate",
    "dispatch",
    "ack",
    "render",
    "feedback",
    "rebase",
    "trial_fork",
    "trial_promote",
    "trial_cancel",
    "barge_in",
]
Scalar = str | int | float | bool | None


@dataclass(frozen=True)
class SpanRecord:
    lane: str
    kind: Kind
    start_ms: float
    end_ms: float
    session_id: str
    epoch: int
    metadata: dict[str, Scalar]
    execution_mode: ExecutionMode


@dataclass
class Ledger:
    execution_mode: ExecutionMode
    spans: list[SpanRecord] = field(default_factory=list[SpanRecord])
    origin: int = field(default_factory=monotonic_ns)
    arm: str = ""

    def now(self) -> float:
        return (monotonic_ns() - self.origin) / 1e6

    @contextmanager
    def span(
        self, kind: Kind, session_id: str = "A", epoch: int = 0, *, since: float | None = None, **metadata: Scalar
    ) -> Generator[dict[str, Scalar], None, None]:
        start = self.now() if since is None else since
        metadata["arm"] = self.arm
        try:
            yield metadata
        finally:
            lane = {
                "capture": "Capture/Audio",
                "prep": "CPU Prep",
                "prefill_decode": f"Session {session_id} GPU",
                "submit": f"Session {session_id} GPU",
                "decision": "Probe",
                "render": "Env Render",
                "feedback": "Env Render",
                "ack": "Env Render",
                "dispatch": "Gate",
                "barge_in": "Gate",
                "gate": "Gate",
                "rebase": f"Session {session_id} GPU",
            }.get(kind, "Trial")
            self.spans.append(
                SpanRecord(lane, kind, start, self.now(), session_id, epoch, metadata, self.execution_mode)
            )


def _descendants(root: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            parent = int(path.read_text().rsplit(")", 1)[1].split()[1])
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        children.setdefault(parent, []).append(int(path.parent.name))
    pids = [root]
    for pid in pids:
        pids.extend(children.get(pid, ()))
    return set(pids)


def tree_vram_mib() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        if Path("/dev/nvidia0").exists():
            raise
        return 0
    if result.returncode:
        if not Path("/dev/nvidia0").exists():
            return 0
        raise RuntimeError(result.stderr or result.stdout)
    pids = _descendants(os.getpid())
    return sum(
        int(used)
        for line in result.stdout.splitlines()
        if line.strip()
        for pid, used in (line.split(",", 1),)
        if int(pid) in pids
    )


@dataclass
class VramMonitor:
    peak_mib: int = 0
    _lock: Lock = field(default_factory=Lock)

    def check_vram_budget(self, limit_gib: float = 13.0) -> int:
        current = tree_vram_mib()
        with self._lock:
            self.peak_mib = max(self.peak_mib, current)
            peak = self.peak_mib
        if peak > limit_gib * 1024:
            raise MemoryError(f"GPU 0 process tree peaked at {peak} MiB (limit {limit_gib} GiB)")
        return peak

    @contextmanager
    def sampling(self) -> Generator[None, None, None]:
        owner = asyncio.current_task()
        done = Event()
        failure: list[Exception] = []

        def poll() -> None:
            try:
                while not done.is_set():
                    self.check_vram_budget()
                    done.wait(0.04)
            except Exception as exc:
                failure.append(exc)
                if owner and not done.is_set():
                    owner.get_loop().call_soon_threadsafe(owner.cancel)

        worker = Thread(target=poll, daemon=True)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join()
            if failure:
                raise failure[0]


_process_monitor = VramMonitor()


def check_vram_budget(limit_gib: float = 13.0) -> int:
    """Return the process-lifetime sampled peak. Runs use their own VramMonitor."""
    return _process_monitor.check_vram_budget(limit_gib)
