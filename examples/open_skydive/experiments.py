"""Controlled, paired runs. Each arm uses one clock and records every submitted unit."""

import asyncio
import re
from dataclasses import asdict, dataclass, replace
from random import Random
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

from .calibration import ProbeCalibrationResult
from .runtime import OpenSkydiveSession, Stimulus, StreamOptions, advance, prepare
from .scheduler import POLICIES, QUANTA, Schedule, frontier, schedule
from .sensors import Observation, window
from .speculation import barge_run, collect, sweep
from .telemetry import Ledger, Scalar, SpanRecord
from .units import Backend, BackendSequence, Unit

Row = dict[str, Scalar]
DELAYS = (0, 150, 300, 500)


@dataclass(frozen=True)
class Controls:
    overlap: bool = True
    delay_ms: int = 300
    quantum: int = 4


async def persistent(backend: Backend, trace: Ledger, seed: int, controls: Controls | None) -> list[Row]:
    rows: list[Row] = []
    for video, delta, preserve in (
        (False, False, True),
        (False, True, True),
        (False, True, False),
        (True, False, True),
    ):
        trace.arm = "video_audio" if video else ("delta_vision" if delta else "full_frame")
        if not preserve:
            trace.arm += "_fresh_route"
        count = 30 if video else 60
        options = StreamOptions(
            delta=delta,
            effects=False,
            preserve=preserve,
            observe_state=True,
            pace_ms=500 if backend.execution_mode == "native-media" and not controls else 0,
        )
        session = OpenSkydiveSession(backend, trace, options, seed=seed)
        await session.run(Stimulus(window(seed, i, video=video)) for i in range(count))
        stats = [unit.stats for unit in session.units]
        resets = stats[-1].context_generation
        continuity = session.steps == list(range(1, count + 1))
        expected = 0
        for i, stat in enumerate(stats):
            if i and not preserve and stat.context_generation != stats[i - 1].context_generation:
                expected = 0
            expected += 1
            if session.steps[i] != expected:
                raise RuntimeError("unexpected session.steps after rebase")
        if resets < 2:
            raise RuntimeError("insufficient KV stress")
        rows.append(
            dict(
                arm=trace.arm,
                duration_s=count / 2,
                steps=count,
                rebases=resets,
                continuous=continuity,
                last_steps=session.steps[-1],
                preserve_route_state=preserve,
                visual_tokens_per_step=mean(session.visual_tokens),
                kv_positions_per_s=sum(s.input_positions + s.generated_tokens - 1 for s in stats) / (count / 2),
                peak_prefix=max(unit.committed_prefix for unit in session.units),
            )
        )
    return rows


def _timings(spans: list[SpanRecord]) -> tuple[Row, list[str], float, float]:
    prep = [s for s in spans if s.kind == "prep"]
    gpu = [s for s in spans if s.kind == "prefill_decode"]
    capture = [s.start_ms for s in spans if s.kind == "capture" and "frame_id" in s.metadata]
    # Completion-to-completion includes the pipeline fill and drain exactly once.
    boundaries = [capture[0], *(s.end_ms for s in gpu[1::2])]
    steps = [b - a for a, b in zip(boundaries, boundaries[1:])]
    overlap = sum(max(0, min(p.end_ms, g.end_ms) - max(p.start_ms, g.start_ms)) for p in prep for g in gpu)
    p_ms = [p.end_ms - p.start_ms for p in prep]
    g_ms = [g.end_ms - g.start_ms for g in gpu]
    available = sum(min(p, g) for p, g in zip(p_ms[1:], g_ms[1::2]))
    row: Row = dict(
        step_mean_ms=mean(steps),
        step_p95_ms=float(np.percentile(steps, 95)),
        prep_ms=mean(p_ms),
        prep_p95_ms=float(np.percentile(p_ms, 95)),
        advance_ms=sum(g_ms) / len(steps),
        advance_p95_ms=float(np.percentile(np.add(g_ms[::2], g_ms[1::2]), 95)),
        visual_tokens_per_step=mean(float(p.metadata["visual_tokens"] or 0) for p in prep),
        intersection_ms=overlap,
    )
    return row, [str(p.metadata["payload_hash"]) for p in prep], sum(steps), available


async def media_matrix(backend: Backend, trace: Ledger, seed: int) -> list[Row]:
    rows: list[Row] = []
    for delta in (False, True):
        reference: list[str] = []
        baseline = bound = 0.0
        for pipeline in (False, True):
            vision = "delta_vision" if delta else "full_frame"
            policy = "pipelined_prepare_media" if pipeline else "serial"
            trace.arm = f"{vision}/{policy}"
            first = len(trace.spans)
            options = StreamOptions(delta=delta, pipelined=pipeline, plan_tokens=8, effects=False)
            session = OpenSkydiveSession(backend, trace, options, seed=seed)
            await session.run(Stimulus(window(seed, i)) for i in range(6))
            row, hashes, elapsed, available = _timings(trace.spans[first:])
            if not pipeline:
                reference, baseline, bound = hashes, elapsed, available
            if hashes != reference:
                raise RuntimeError("unmatched payloads")
            row.update(
                arm=trace.arm,
                vision=vision,
                policy=policy,
                matched_payloads=True,
                prep_hiding_efficiency=(baseline - elapsed) / bound if bound else None,
            )
            rows.append(row)
    return rows


@dataclass(frozen=True)
class Panel:
    observation: Observation
    index: int
    color: str


async def _render(trace: Ledger, delay: int, seed: int) -> Panel:
    with trace.span("render", delay_ms=delay):
        await asyncio.sleep(delay / 1000)
        rng = Random(seed)
        index = rng.randrange(4)
        color = rng.choice(("blue", "green"))
        image = Image.new("RGB", (448, 112), "white")
        ImageDraw.Draw(image).rectangle((112 * index, 0, 112 * index + 111, 111), fill=color)
        return Panel(replace(window(seed, 1), frame=image), index, color)


async def _generate(backend: Backend, seq: BackendSequence, trace: Ledger, obs: Observation, tokens: int) -> Unit:
    media = await prepare(backend, trace, obs)
    with trace.span("submit"):
        await seq.append_prepared(media)
    return await advance(seq, trace, tokens)


async def _inspect(backend: Backend, seq: BackendSequence, trace: Ledger, panel: Panel, plan: Unit) -> bool:
    order = list(dict.fromkeys(int(x) - 1 for x in re.findall("[1-4]", plan.text)))
    with trace.span("capture", plan=plan.text, valid_plan=len(order) == 4):
        for index in dict.fromkeys([*order, 0, 1, 2, 3]):
            roi = panel.observation.frame.crop((112 * index, 0, 112 * (index + 1), 112))
            if roi.getpixel((0, 0)) != (255, 255, 255):
                break
        else:
            raise RuntimeError("missing target")
    verify = replace(
        panel.observation,
        frame=roi,
        instruction="Name the square color. Reply with one word only: blue or green.",
    )
    result = await _generate(backend, seq, trace, verify, 8)
    answer = re.search(r"\b(blue|green)\b", result.text.lower())
    with trace.span("dispatch", region=index, answer=result.text):
        success = bool(answer and answer.group() == panel.color and index == panel.index)
        if success:
            ImageDraw.Draw(panel.observation.frame).rectangle(
                (index * 112, 0, index * 112 + 111, 111), outline="black", width=4
            )
    with trace.span("feedback", target=panel.color, success=success):
        return success


async def render_arm(backend: Backend, trace: Ledger, seed: int, delay: int, arm: str) -> Row:
    trace.arm = f"{arm}/{delay}"
    request = replace(window(seed, 0), instruction="List all four region numbers 1 through 4 in inspection order.")
    async with backend.sequence("A") as seq:
        start = trace.now()
        with trace.span("dispatch", operation="open panel"):
            pass
        if arm == "independent_overlap":
            panel, plan = await asyncio.gather(_render(trace, delay, seed), _generate(backend, seq, trace, request, 16))
        else:
            panel = await _render(trace, delay, seed)
            if arm == "dependent_control":
                request = replace(
                    panel.observation,
                    instruction="Starting with the colored square, list the four regions 1 through 4.",
                )
            plan = await _generate(backend, seq, trace, request, 16)
        success = await _inspect(backend, seq, trace, panel, plan)
        elapsed = trace.now() - start
    render = next(s for s in reversed(trace.spans) if s.kind == "render")
    return dict(
        arm=arm,
        delay_ms=delay,
        render_ms=render.end_ms - render.start_ms,
        total_ms=elapsed,
        gpu_ms=plan.stats.advance_ms,
        generated_tokens=plan.stats.generated_tokens,
        success=success,
        valid_plan=len(set(re.findall("[1-4]", plan.text))) == 4,
    )


async def renders(backend: Backend, trace: Ledger, seed: int, controls: Controls | None) -> list[Row]:
    rows: list[Row] = []
    delays = [controls.delay_ms] if controls else list(DELAYS)
    rng = Random(seed)
    rng.shuffle(delays)
    for delay in delays:
        arms = ["serial", "independent_overlap", "dependent_control"]
        rng.shuffle(arms)
        paired = {arm: await render_arm(backend, trace, seed, delay, arm) for arm in arms}
        serial, overlap = paired["serial"], paired["independent_overlap"]
        gpu = float(overlap["gpu_ms"] or 0)
        bound = min(delay, gpu)
        saving = float(serial["total_ms"] or 0) - float(overlap["total_ms"] or 0)
        overlap.update(hiding_efficiency=saving / bound if bound else None, knee_ms=gpu)
        rows.extend(paired.values())
    return rows


async def sessions(backend: Backend, trace: Ledger, seed: int, controls: Controls | None) -> list[Row]:
    results: list[Schedule] = []
    for policy in POLICIES:
        for quantum in (controls.quantum,) if controls else QUANTA:
            trace.arm = f"{policy}/{quantum}"
            results.append(await schedule(backend, trace, seed, policy, quantum))
    return [asdict(result) for result in frontier(results)]


async def run_experiment(
    number: int,
    backend: Backend,
    trace: Ledger,
    seed: int,
    controls: Controls | None = None,
    *,
    probe: ProbeCalibrationResult | None = None,
) -> list[Row]:
    match number:
        case 1:
            return await persistent(backend, trace, seed, controls)
        case 2:
            return await media_matrix(backend, trace, seed)
        case 3:
            return await renders(backend, trace, seed, controls)
        case 4:
            return await sessions(backend, trace, seed, controls)
        case 5:
            rows = [await barge_run(backend, trace, seed, follow_up=controls is not None)]
            if not controls:
                if probe is None:
                    raise ValueError("load the calibrated probe before the sweep")
                trace.arm = "probe_test"
                base = 10000 + seed * 3
                fit = probe.evaluate(await collect(backend, trace, range(base, base + 3), probe=probe))
                rows.append(
                    dict(
                        arm="probe",
                        accuracy=fit.accuracy,
                        macro_f1=fit.macro_f1,
                        ece=fit.ece,
                        false_act_rate=fit.false_act_rate,
                        false_interrupt_rate=fit.false_interrupt_rate,
                        temperature=fit.temperature,
                    )
                )
                rows.extend(await sweep(backend, trace, seed))
            return rows
        case _:
            raise ValueError("expected experiment 1 through 5")
