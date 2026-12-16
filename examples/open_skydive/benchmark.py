"""Paired invoice races. Time the actor without engine startup, oracle replay or dashboard pacing."""

import argparse
import asyncio
import json
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Literal

import numpy as np
import torch
from vllm import SamplingParams

import pllm

from .backends import OMNI, CpuDriverBackend, PllmSequenceBackend, model_config, prompt
from .runtime import POLICIES, EpisodeReport, OpenSkydiveSession, PolicyMode
from .sandbox import DesktopSandbox, RaceEvent
from .sensors import Observation
from .workload import OpenSkydiveWorkload, ProbeCalibrationResult, fit_calibrated_probe

Mode = Literal["cpu", "gpu"]


def calibration_split(validation: bool) -> tuple[list[Observation], torch.Tensor]:
    """Disjoint layout families, voice ranges and modal durations, with both voice cues in each."""
    rows: list[Observation] = []
    labels: list[int] = []
    for i in range(4):
        family = 2 * int(validation) + i % 2
        pitch = (205 if validation else 125) + i * 5
        delay = (500 if validation else 120) + i * 10
        desktop = DesktopSandbox(
            40 * int(validation) + i,
            layout_family=family,
            pitch_hz=pitch,
            events=(RaceEvent("VOICE_BARGE_IN", 850), RaceEvent("DELAYED_MODAL", 650, delay)),
        )
        frame = desktop.frame(1950)
        crop = frame.crop((frame.width // 2, 132, frame.width, 356))
        speech = desktop.audio_chunk(0, 600) if i < 2 else desktop.audio_chunk(850, 1950)
        rows.extend(
            (
                Observation(frame, desktop.audio_chunk(600, 800)),
                Observation(frame, speech),
                Observation(crop, speech),
                Observation(frame.resize((210, 140)), speech),
                Observation(desktop.frame(650 + delay // 2), speech),
            )
        )
        labels.extend((0, 1, 1, 2, 3))
    return rows, torch.tensor(labels)


async def calibrate(mode: Mode, model: str) -> ProbeCalibrationResult:
    train, y = calibration_split(False)
    valid, targets = calibration_split(True)
    rows = train + valid
    if mode == "cpu":
        features = torch.cat([obs.features() for obs in rows])
    else:
        config = replace(model_config(model, apc=False), max_num_seqs=len(rows))
        async with pllm.make_async_llm(config, workload=OpenSkydiveWorkload()) as engine:
            inputs = [prompt(obs, omni="omni" in model.lower(), continuation=False) for obs in rows]
            batch = await engine.generate_completions(
                inputs,
                SamplingParams(temperature=0, max_tokens=1),
                group_id="calibration",
                routes=tuple(f"sample-{i}" for i in range(len(rows))),
            )
            features = batch.hidden.float()
    return fit_calibrated_probe(features[: len(y)], y, val_features=features[len(y) :], val_labels=targets)


def _tree_vram() -> int:
    """Sum the NVML process records for this host and every live EngineCore descendant."""
    tree = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True)
    children: dict[int, list[int]] = {}
    for line in tree.splitlines():
        pid, parent = map(int, line.split())
        children.setdefault(parent, []).append(pid)
    pids = [os.getpid()]
    for pid in pids:
        pids.extend(children.get(pid, ()))
    samples = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    return sum(int(mib) for pid, mib in (line.split(",") for line in samples.splitlines()) if int(pid) in pids)


def _peak_vram(done: Event) -> float:
    peak = 0
    while not done.is_set():
        peak = max(peak, _tree_vram())
        done.wait(0.1)
    if not peak:
        raise RuntimeError("no process-tree GPU memory samples")
    return peak / 1024


@dataclass(frozen=True)
class Summary:
    policy: PolicyMode
    episodes: int
    correct_actions_per_sec: float
    reveal_to_action_p50_ms: float | None
    reveal_to_action_p95_ms: float | None
    task_success_pct: float
    stale_action_count: int
    duplicate_commit_count: int
    encoder_calls: int
    encoder_calls_saved: int
    retained_prefix_tokens: int
    trials_promoted: int
    trials_discarded: int
    rollback_p95_ms: float | None
    peak_vram_gib: float | None
    torch_peak_gib: float | None


def _percentile(values: list[float], q: int) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarize(policy: PolicyMode, reports: list[EpisodeReport], peak: float | None, allocated: float | None) -> Summary:
    successes = [r for r in reports if r.metrics["task_success"]]
    latencies = [
        event.latency_ms["reveal_to_action"] for r in successes for event in r.events if event.kind == "commit"
    ]
    rollbacks = [r.rollback_latency_ms for r in reports if r.trials_discarded]
    return Summary(
        policy,
        len(reports),
        1000 * len(successes) / sum(r.elapsed_ms for r in reports),
        _percentile(latencies, 50),
        _percentile(latencies, 95),
        100 * len(successes) / len(reports),
        sum(r.metrics["stale_action_count"] for r in reports),
        sum(r.metrics["duplicate_commit_count"] for r in reports),
        sum(r.encoder_calls for r in reports),
        sum(r.encoder_calls_saved for r in reports),
        sum(r.retained_prefix_tokens for r in reports),
        sum(r.trials_promoted for r in reports),
        sum(r.trials_discarded for r in reports),
        _percentile(rollbacks, 95),
        peak,
        allocated,
    )


async def _episodes(
    policy: PolicyMode, seeds: int, mode: Mode, model: str, workload: OpenSkydiveWorkload
) -> list[EpisodeReport]:
    reports: list[EpisodeReport] = []
    async with AsyncExitStack() as stack:
        engine = None
        if mode == "gpu":
            # Each independent sequence (including a fresh oracle) owns a distinct route until shutdown.
            config = replace(
                model_config(model, apc=policy == "speculative_trial_apc"), max_num_seqs=max(4, 2 * seeds + 1)
            )
            engine = await stack.enter_async_context(pllm.make_async_llm(config, workload=workload))
        for seed in range(seeds):
            backend = (
                CpuDriverBackend(workload) if engine is None else PllmSequenceBackend(model, workload, engine=engine)
            )
            actor = OpenSkydiveSession(backend, seed=seed, policy=policy, barge_in_ms=850 if seed % 2 == 0 else None)
            report = await actor.run()
            if report.state_parity is False or report.greedy_parity is False:
                raise AssertionError(
                    f"{policy}, seed {seed}: trial parity failure "
                    f"(state_parity={report.state_parity}, greedy_parity={report.greedy_parity})"
                )
            reports.append(report)
    return reports


async def run_benchmark(
    *,
    mode: Mode = "cpu",
    model: str = OMNI,
    seeds: int = 12,
    policies: Sequence[PolicyMode] = tuple(POLICIES),
    probe_weights: Path | None = None,
    max_vram_gib: float = 13.5,
) -> list[Summary]:
    if seeds < 1 or mode not in ("cpu", "gpu"):
        raise ValueError("expected positive seed count and cpu or gpu mode")
    workload = OpenSkydiveWorkload(probe_weights=probe_weights)
    summaries: list[Summary] = []
    for policy in policies:
        peak = allocated = None
        if mode == "gpu":
            # Never lazily initialize a parent CUDA context before spawning EngineCore (~400 MiB overhead).
            if torch.cuda.is_initialized():
                torch.cuda.reset_peak_memory_stats()
            done = Event()
            with ThreadPoolExecutor(max_workers=1) as pool:
                monitor = pool.submit(_peak_vram, done)
                try:
                    reports = await _episodes(policy, seeds, mode, model, workload)
                finally:
                    done.set()
                peak = monitor.result()
            allocated = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_initialized() else 0.0
            if max(peak, allocated) > max_vram_gib:
                raise RuntimeError(
                    f"{policy} exceeded {max_vram_gib:.1f} GiB VRAM ({peak:.3f} GiB tree, {allocated:.3f} GiB torch)"
                )
        else:
            reports = await _episodes(policy, seeds, mode, model, workload)
        summaries.append(summarize(policy, reports, peak, allocated))
    return summaries


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def markdown(rows: Sequence[Summary]) -> str:
    lines = [
        "| Policy | Correct Actions/s | Reveal→Action p50/p95 (ms) | Task Success % | Stale/Dup Commits | Encoder Calls | Retained Prefix Tokens | Trial Promo/Discard | Rollback p95 (ms) | Peak VRAM (GiB) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.policy} | {r.correct_actions_per_sec:.2f} | {_fmt(r.reveal_to_action_p50_ms)}/{_fmt(r.reveal_to_action_p95_ms)} "
            f"| {r.task_success_pct:.1f} | {r.stale_action_count}/{r.duplicate_commit_count} | {r.encoder_calls} "
            f"| {r.retained_prefix_tokens} | {r.trials_promoted}/{r.trials_discarded} | {_fmt(r.rollback_p95_ms)} | {_fmt(r.peak_vram_gib)} |"
        )
    lines.extend(
        [
            "",
            "Wall times exclude startup and parity replay. Encoder calls count submitted images. "
            "CPU prefix counts refer to logical sensor tokens. Even seeds interrupt and odd seeds confirm.",
        ]
    )
    return "\n".join(lines) + "\n"


async def _run(args: argparse.Namespace) -> None:
    calibration: dict[str, float] | None = None
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        path = None
        if args.calibrate_probe:
            result = await calibrate(args.mode, args.model)
            path = (
                args.output_json.with_suffix(".safetensors") if args.output_json else Path(temp) / "probe.safetensors"
            )
            result.save_probe_weights(path)
            calibration = {k: v for k, v in vars(result).items() if isinstance(v, float)}
            print(json.dumps(calibration, indent=2))
        rows = await run_benchmark(
            mode=args.mode,
            model=args.model,
            seeds=args.seeds,
            policies=args.policies,
            probe_weights=path,
            max_vram_gib=args.max_vram_gib,
        )
    table = markdown(rows)
    print(table)
    if args.output_md:
        args.output_md.write_text(table)
    if args.output_json:
        args.output_json.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "model": args.model,
                    "seeds": args.seeds,
                    "calibration": calibration,
                    "results": [asdict(row) for row in rows],
                },
                indent=2,
            )
            + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--model", default=OMNI)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--policies", nargs="+", choices=tuple(POLICIES), default=tuple(POLICIES))
    parser.add_argument("--calibrate-probe", action="store_true")
    parser.add_argument("--max-vram-gib", type=float, default=13.5)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
