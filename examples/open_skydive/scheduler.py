"""One outstanding quantum across two persistent sessions sharing a single engine."""

import asyncio
from collections import deque
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .runtime import advance, prepare
from .sensors import window
from .telemetry import Ledger
from .units import Backend, Prepared

Policy = Literal["non_yielding", "round_robin", "slack_deadline"]
POLICIES: tuple[Policy, ...] = ("non_yielding", "round_robin", "slack_deadline")
QUANTA = (2, 4, 8, 16)


@dataclass
class Arbiter:
    policy: Policy
    quantum: int
    consecutive: int = 0
    max_consecutive: int = 0

    def __post_init__(self) -> None:
        if self.quantum not in QUANTA or self.policy not in POLICIES:
            raise ValueError("invalid policy or quantum")

    def grant(self, remaining: int, slack_ms: float | None, background_ms: float) -> tuple[str, int]:
        urgent = slack_ms is not None and (
            not remaining
            or (self.policy == "round_robin" and self.consecutive == 0)
            or (self.policy == "slack_deadline" and self.consecutive < 3 and slack_ms <= background_ms)
        )
        if urgent:
            if remaining:
                self.consecutive += 1
                self.max_consecutive = max(self.max_consecutive, self.consecutive)
            return "B", 1
        self.consecutive = 0
        return "A", remaining if self.policy == "non_yielding" else min(remaining, self.quantum)


@dataclass(frozen=True)
class Schedule:
    policy: Policy
    quantum: int
    urgent_aoi_p50_ms: float
    urgent_aoi_p95_ms: float
    background_tok_s: float
    deadline_miss_rate: float
    longest_wait_ms: float
    fairness_satisfied: bool
    pareto: bool = False


@dataclass(frozen=True)
class Arrival:
    at: float
    media: Prepared


async def schedule(
    backend: Backend, trace: Ledger, seed: int, policy: Policy, quantum: int, *, deadline_ms: float = 80
) -> Schedule:
    arbiter = Arbiter(policy, quantum)
    ready: deque[Arrival] = deque()
    ages: list[float] = []
    waits: list[float] = []
    remaining = 64
    service = deadline_ms
    background = 0.0

    async def burst() -> None:
        for index in range(5):
            at = trace.now()
            with trace.span("capture", "B", frame_id=index):
                obs = window(seed, index + 1)
            ready.append(Arrival(at, await prepare(backend, trace, obs, "B")))
            await asyncio.sleep(0)

    async with backend.sequence("A") as a, backend.sequence("B") as b:
        obs = replace(window(seed, 0), instruction="Plan a detailed inspection of all four regions in order.")
        media = await prepare(backend, trace, obs)
        with trace.span("submit"):
            await a.append_prepared(media)
        start = last = trace.now()
        async with asyncio.TaskGroup() as group:
            producer = group.create_task(burst())
            while remaining or ready or not producer.done():
                if not remaining and not ready:
                    await producer
                    continue
                now = trace.now()
                slack = ready[0].at + deadline_ms - now - service if ready else None
                session, q = arbiter.grant(remaining, slack, background)
                if session == "A":
                    waits.append(now - last)
                    unit = await advance(a, trace, q)
                    remaining -= unit.stats.generated_tokens
                    last = trace.now()
                    background = last - now
                else:
                    event = ready.popleft()
                    with trace.span("submit", "B", slack_ms=slack, queue_ms=now - event.at):
                        await b.append_prepared(event.media)
                    await advance(b, trace, q, "B", capture=event.at)
                    ages.append(trace.now() - event.at)
                    service = trace.now() - now
    return Schedule(
        policy,
        quantum,
        float(np.percentile(ages, 50)),
        float(np.percentile(ages, 95)),
        64000 / (last - start),
        sum(x > deadline_ms for x in ages) / len(ages),
        max(waits),
        arbiter.max_consecutive <= 3,
    )


def frontier(rows: list[Schedule]) -> list[Schedule]:
    def dominates(other: Schedule, row: Schedule) -> bool:
        faster = other.background_tok_s >= row.background_tok_s
        fresher = other.urgent_aoi_p95_ms <= row.urgent_aoi_p95_ms
        return (
            faster
            and fresher
            and (other.background_tok_s, other.urgent_aoi_p95_ms) != (row.background_tok_s, row.urgent_aoi_p95_ms)
        )

    return [replace(row, pareto=not any(dominates(other, row) for other in rows)) for row in rows]
