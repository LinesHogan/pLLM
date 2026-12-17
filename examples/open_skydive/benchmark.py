"""Run paired Open-Skydive experiments and persist a replayable span ledger for each seed."""

import argparse
import asyncio
import json
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from .backends import open_backend
from .calibration import ProbeCalibrationResult
from .experiments import Row, run_experiment
from .sandbox import run_fault_injection_suite
from .speculation import calibrate
from .telemetry import ExecutionMode, Ledger, VramMonitor
from .units import Backend
from .workload import OpenSkydiveWorkload

TITLES = (
    "Persistent AV and KV rollover",
    "Media preparation",
    "Render overlap",
    "Cooperative scheduling",
    "Duplex and speculation",
)


@dataclass(frozen=True)
class Run:
    experiment: int
    seed: int
    execution_mode: ExecutionMode
    trace: str
    rows: list[Row]


@dataclass(frozen=True)
class Summary:
    backend: str
    execution_mode: ExecutionMode
    seeds: int
    peak_mib: int
    runs: list[Run]
    faults: dict[str, int]


def _table(rows: list[Row]) -> list[str]:
    headers = list(rows[0])

    def line(items: list[str]) -> str:
        return "| " + " | ".join(items) + " |"

    lines = [line(headers), line(["---"] * len(headers))]
    for row in rows:
        lines.append(line([f"{v:.4g}" if isinstance(v, float) else "—" if v is None else str(v) for v in row.values()]))
    return lines


def markdown(summary: Summary) -> str:
    lines = [
        "# Open-Skydive",
        "",
        f"{summary.backend} · {summary.execution_mode} · {summary.seeds} seeds · peak {summary.peak_mib} MiB",
        "",
        "Numeric values are seed means. The advance clock includes host and engine overhead. "
        "CPU visual positions are patch estimates. Native positions come from rendered placeholders.",
    ]
    for number, title in enumerate(TITLES, 1):
        groups: dict[tuple[str, ...], dict[tuple[str, ...], list[Row]]] = defaultdict(lambda: defaultdict(list))
        for run in summary.runs:
            if run.experiment != number:
                continue
            for row in run.rows:
                key = tuple(str(row.get(name)) for name in ("arm", "policy", "delay_ms", "quantum", "p"))
                groups[tuple(row)][key].append(row)
        if groups:
            lines.extend(["", f"## {number}. {title}"])
        for headers, arms in groups.items():
            averages: list[Row] = []
            for samples in arms.values():
                combined: Row = {}
                for name in headers:
                    values = [r[name] for r in samples]
                    numbers = [v for v in values if isinstance(v, (int, float))]
                    combined[name] = mean(numbers) if numbers else values[0]
                averages.append(combined)
            lines.extend(["", *_table(averages)])
    if summary.faults:
        lines.extend(["", "## Fault injection", "", *_table([dict(summary.faults)])])
    return "\n".join(lines) + "\n"


def fault_gate() -> dict[str, int]:
    counts = run_fault_injection_suite()
    allowed = {"schedules", "successful_schedules", "ack_before_media", "media_before_ack"}
    if counts["successful_schedules"] != 10000 or any(v for k, v in counts.items() if k not in allowed):
        raise RuntimeError(f"fault gate failed {counts}")
    return counts


async def run_benchmark(
    output_dir: Path, *, backend: str = "cpu", experiment: str = "all", seeds: int | None = None
) -> Summary:
    count = seeds if seeds is not None else (12 if backend == "vllm" else 4)
    if count < 1 or experiment not in ("all", "1", "2", "3", "4", "5"):
        raise ValueError("expected positive seeds and a valid experiment")
    numbers = range(1, 6) if experiment == "all" else (int(experiment),)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs: list[Run] = []
    monitor = VramMonitor()

    async def measure(engine: Backend, number: int, probe: ProbeCalibrationResult | None = None) -> None:
        for seed in range(count):
            ledger = Ledger(engine.execution_mode)
            rows = await run_experiment(number, engine, ledger, seed, probe=probe)
            if backend == "vllm" and not monitor.check_vram_budget():
                raise RuntimeError("missing GPU 0 process-tree samples")
            run = Run(number, seed, ledger.execution_mode, f"exp{number}-seed{seed:03}.json", rows)
            raw = {**asdict(run), "spans": [asdict(s) for s in ledger.spans], "peak_mib": monitor.peak_mib}
            (output_dir / run.trace).write_text(json.dumps(raw, allow_nan=False))
            runs.append(run)

    with monitor.sampling() if backend == "vllm" else nullcontext():
        fit = None
        path = output_dir / "probe.safetensors"
        async with open_backend(backend) as engine:
            mode = engine.execution_mode
            for number in numbers:
                if number != 5:
                    await measure(engine, number)
            if 5 in numbers:
                trace = Ledger(mode)
                fit = await calibrate(engine, trace, 0)
                fit.save_probe_weights(path)
                (output_dir / "calibration.json").write_text(json.dumps(asdict(trace), allow_nan=False))
        # Load frozen instance state once. Never train on an evaluation trajectory.
        if fit is not None:
            async with open_backend(backend, OpenSkydiveWorkload(probe_weights=path)) as calibrated:
                await measure(calibrated, 5, fit)
    summary = Summary(backend, mode, count, monitor.peak_mib, runs, fault_gate() if 5 in numbers else {})
    (output_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2, allow_nan=False))
    (output_dir / "summary.md").write_text(markdown(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "vllm"), default="cpu")
    parser.add_argument("--experiment", choices=("1", "2", "3", "4", "5", "all"), default="all")
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("skydive-results"))
    args = parser.parse_args()
    summary = asyncio.run(run_benchmark(**vars(args)))
    print(f"{len(summary.runs)} {summary.execution_mode} traces written to {args.output_dir}")


if __name__ == "__main__":
    main()
