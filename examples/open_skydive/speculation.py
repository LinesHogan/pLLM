"""Collect intact trajectories and time matched speculative and direct continuations."""

from collections.abc import Iterator
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from statistics import mean

import torch

from .calibration import ProbeCalibrationResult, ProbeSplit, fit_and_evaluate_probe
from .runtime import OpenSkydiveSession, Stimulus, StreamOptions, advance, prepare
from .sandbox import DesktopSandbox, RaceEvent
from .sensors import Observation, window
from .telemetry import Ledger, Scalar
from .units import Backend, Prepared, Writer


def trajectory(seed: int) -> list[Observation]:
    """Six observable situations, rotating order to vary the online EMA."""
    desktop = DesktopSandbox(seed, events=(RaceEvent("VOICE_BARGE_IN", 850), RaceEvent("DELAYED_MODAL", 650, 160)))
    frame = desktop.frame(1950)
    audio = desktop.audio_chunk(850, 1950)
    silence = desktop.audio_chunk(600, 850)
    samples = [
        Observation(frame, silence, instruction="Monitor this screen quietly."),
        Observation(frame, silence, instruction="Read the invoice aloud.", speaking=True),
        Observation(frame, audio, instruction="Select the requested invoice."),
        Observation(frame, audio, instruction="User audio during playback.", speaking=True),
        Observation(frame.resize((210, 140)), audio, instruction="Select the requested invoice."),
        Observation(desktop.frame(700), audio, instruction="Select the requested invoice."),
    ]
    return [replace(obs, frame_id=i) for i, obs in enumerate(samples)]


async def collect(
    backend: Backend, trace: Ledger, seeds: range, *, probe: ProbeCalibrationResult | None = None
) -> ProbeSplit:
    features: list[torch.Tensor] = []
    labels: list[int] = []
    routes: list[str] = []
    for seed in seeds:
        route = f"trajectory-{seed}"
        samples = trajectory(seed)
        async with backend.sequence(route) as seq:
            for turn in range(len(samples)):
                label = (seed + turn) % len(samples)
                obs = samples[label]
                media = await prepare(backend, trace, obs)
                if turn == 3:
                    with trace.span("rebase", preserved=True):
                        await seq.rebase(anchor=media)
                else:
                    with trace.span("submit"):
                        await seq.append_prepared(media)
                unit = await advance(seq, trace, 1)
                row = await seq.trajectory()
                if int(row[0]) != turn:
                    raise RuntimeError("missing or duplicated route update")
                if probe is not None:
                    expected = torch.nn.functional.linear(row[None, 1:], probe.weight, probe.bias)
                    torch.testing.assert_close(torch.tensor(unit.logits), expected[0], atol=5e-3, rtol=5e-3)
                features.append(row[1:])
                labels.append(label)
                routes.append(route)
    return ProbeSplit(torch.stack(features), torch.tensor(labels), tuple(routes))


async def calibrate(backend: Backend, trace: Ledger, seed: int) -> ProbeCalibrationResult:
    trace.arm = "probe"
    base = 1000 + seed * 12
    train = await collect(backend, trace, range(base, base + 6))
    calibration = await collect(backend, trace, range(base + 6, base + 9))
    test = await collect(backend, trace, range(base + 9, base + 12))
    return fit_and_evaluate_probe(train, calibration, test)


def invoice(session: OpenSkydiveSession, *, follow_up: bool = False, speculative: bool = True) -> Iterator[Stimulus]:
    d = session.output.desktop

    def observe(i: int, start: int, end: int) -> Observation:
        return Observation(
            d.frame(end),
            d.audio_chunk(start, end),
            i,
            d.display_rev(end),
            instruction="Select the requested invoice. Reply only BLUE or GREEN.",
            start_ms=start,
        )

    yield Stimulus(replace(observe(0, 0, 0), speaking=True, instruction="Read the invoice aloud."))
    if speculative:
        yield Stimulus(observe(1, 0, 600), trial=True, interrupt=True, tokens=32)
    yield Stimulus(observe(2, 850, 1950), interrupt=not speculative, tokens=4)
    if follow_up:
        yield Stimulus(observe(3, 1950, 2200), trial=speculative, tokens=4)
        yield Stimulus(observe(4, 2200, 2450))


async def barge_run(backend: Backend, trace: Ledger, seed: int, *, follow_up: bool = False) -> dict[str, Scalar]:
    trace.arm = "barge_in"
    session = OpenSkydiveSession(
        backend,
        trace,
        StreamOptions(observe_state=True, interrupt_ms=40 if backend.execution_mode == "native-media" else 0),
        seed=seed,
    )
    await session.run(invoice(session, follow_up=follow_up))
    if session.steps[:2] != [1, 2] or session.cancel_ms is None:
        raise RuntimeError("cancellation failed to isolate the parent")
    canceled = next(s for s in reversed(trace.spans) if s.kind == "trial_cancel")
    return dict(
        local_stop_ms=session.output.local_stop_ms,
        cancel_settle_ms=session.cancel_ms,
        in_flight=canceled.metadata["in_flight"],
        parent_steps=session.steps[-1],
        played_samples=session.output.played_samples,
        task_success=session.output.desktop.metrics(3000)["task_success"],
    )


async def _consume(seq: Writer, trace: Ledger, media: Prepared, tokens: int) -> None:
    with trace.span("submit"):
        await seq.append_prepared(media)
    await advance(seq, trace, tokens)


@dataclass(frozen=True)
class Cost:
    fork: float
    reaction: float
    draft: float


async def _cost(backend: Backend, trace: Ledger, inputs: list[Prepared], hit: bool, speculate: bool) -> Cost:
    """Measure response from reveal through two common turns. Charge fork separately."""
    trace.arm = ("trial" if speculate else "direct") + ("_hit" if hit else "_miss")
    async with backend.sequence("A") as seq, AsyncExitStack() as stack:
        await _consume(seq, trace, inputs[0], 1)
        fork = draft = 0.0
        trial = None
        if speculate:
            start = trace.now()
            with trace.span("trial_fork"):
                trial = await stack.enter_async_context(seq.begin_trial(max_tokens=8))
            fork = trace.now() - start
            start = trace.now()
            await _consume(trial, trace, inputs[1], 8)
            draft = trace.now() - start
        reveal = trace.now()
        if trial is not None:
            with trace.span("trial_promote" if hit else "trial_cancel"):
                if hit:
                    await trial.promote()
                else:
                    await trial.cancel()
        if not (speculate and hit):
            await _consume(seq, trace, inputs[1 if hit else 2], 8)
        for media in inputs[3:]:
            await _consume(seq, trace, media, 1)
        return Cost(fork, trace.now() - reveal, draft)


async def sweep(backend: Backend, trace: Ledger, seed: int) -> list[dict[str, Scalar]]:
    """Stratified paired samples. Use measured conditional costs for each hit mixture."""
    benefits: list[float] = []
    losses: list[float] = []
    overhead: list[float] = []
    hit_gains: list[float] = []
    miss_gains: list[float] = []
    drafts: list[float] = []
    for i in range(10):
        trace.arm = "speculation_inputs"
        inputs = [await prepare(backend, trace, window(seed + i, j)) for j in range(5)]
        for hit in (True, False):
            costs = {
                spec: await _cost(backend, trace, inputs, hit, spec)
                for spec in ((True, False) if i % 2 else (False, True))
            }
            delta = costs[False].reaction - costs[True].reaction
            if hit:
                benefits.append(delta)
            else:
                losses.append(-delta)
            (hit_gains if hit else miss_gains).append(delta - costs[True].fork)
            overhead.append(costs[True].fork)
            drafts.append(costs[True].draft)
    b, l, h = mean(benefits), mean(losses), mean(overhead)
    threshold = (l + h) / (b + l) if b + l > 0 else None
    rows: list[dict[str, Scalar]] = []
    for hits in (1, 3, 5, 7, 9):
        p = hits / 10
        empirical = mean(hit_gains[:hits] + miss_gains[hits:])
        rows.append(
            dict(
                p=p,
                B_ms=b,
                L_ms=l,
                H_ms=h,
                threshold=threshold,
                lead_ms=mean(drafts),
                predicted_gain_ms=p * b - (1 - p) * l - h,
                observed_gain_ms=empirical,
                profitable=empirical > 0,
                predicted_profitable=p > threshold if threshold is not None else p * b > (1 - p) * l + h,
            )
        )
    return rows
