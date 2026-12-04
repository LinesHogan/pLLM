"""Select feature verification groups from changed paths for local and cluster drivers."""

import argparse
import os
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

# First match wins; shared execution, backend and verification changes reach the fallback.
PATH_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pllm/workloads/dola*", ()),
    ("pllm/workloads/concertina*", ("concertina",)),
    ("pllm/workloads/dummy*", ("enginecore", "tp")),
    ("examples/huber.py", ("enginecore",)),
    ("tools/benchmark*", ()),
    ("tools/ai_eval/*", ()),
    ("pllm/workloads/adaptive*", ("adaptive",)),
    ("pllm/workloads/state_producers*", ("producers", "enginecore")),
    ("pllm/workloads/esamp*", ("esamp", "enginecore")),
    ("pllm/workloads/override*", ("feedback", "enginecore")),
    ("pllm/workloads/fttt/*", ("feedback", "enginecore")),
    ("pllm/workloads/reward_head*", ("feedback", "enginecore", "tp")),
    ("pllm/workloads/reft*", ("reft", "enginecore")),
    ("pllm/workloads/tlm/*", ("tlm", "enginecore", "tp")),
    ("pllm/workloads/lora*", ("enginecore",)),
    ("pllm/workloads/inplace*", ("inplace", "routes", "enginecore")),
    ("pllm/workloads/gated_delta*", ("inplace",)),
    ("pllm/workloads/prefill_adapters*", ("inplace", "producers", "enginecore")),
    ("pllm/workloads/recirculation*", ("routes",)),
    ("pllm/workloads/jacobi*", ("routes",)),
    ("pllm/workloads/step_loop*", ("positions",)),
    ("pllm/workloads/video*", ("feeds", "tp")),
    ("examples/video_session.py", ("feeds",)),
    ("test/gpu/*adaptive*", ("adaptive",)),
    ("test/gpu/*custom_forward_adapter*", ("routes",)),
    ("test/gpu/*engram*", ("residual",)),
    ("examples/engram_lite.py", ("residual",)),
    ("test/gpu/*custom_residual*", ("residual",)),
    ("test/gpu/*custom_attention*", ("attention",)),
    ("test/gpu/*custom_kernels*", ("residual",)),
    ("test/gpu/*composed_model_sites*", ("routes", "residual", "inplace")),
    ("test/gpu/*state_producers*", ("producers",)),
    ("test/gpu/*state_feed*", ("feeds",)),
    ("test/gpu/*video*", ("feeds",)),
    ("test/gpu/vllm_esamp_smoke.py", ("esamp",)),
    ("test/gpu/vllm_inplace_ttt_smoke.py", ("inplace",)),
    ("test/gpu/vllm_*loop_smoke.py", ("routes", "positions")),
    ("test/gpu/vllm_recirculation_smoke.py", ("routes",)),
    ("test/gpu/vllm_route_updates_smoke.py", ("routes",)),
    ("test/gpu/vllm_grpo_smoke.py", ("feedback",)),
    ("test/gpu/vllm_override_smoke.py", ("feedback",)),
    ("test/gpu/fttt_cuda_smoke.py", ("feedback",)),
    ("test/gpu/vllm_reft_smoke.py", ("reft",)),
    ("test/gpu/vllm_concertina_smoke.py", ("concertina",)),
    ("test/gpu/vllm_tlm_smoke.py", ("tlm",)),
    ("test/gpu/enginecore_smoke.py", ("enginecore",)),
    ("test/gpu/vllm_tp_smoke.py", ("tp",)),
    ("test/tp_overlays.py", ("tp",)),
    ("test/release/*", ("release",)),
    ("test/workloads/test_esamp.py", ("esamp",)),
    ("test/workloads/test_jacobi.py", ("routes",)),
    ("test/workloads/test_gpu_contracts.py", ("residual",)),
    ("test/workloads/*grpo*", ("feedback",)),
    ("test/workloads/*", ()),
    ("test/boundary/test_tensor_borrow.py", ("residual",)),
    ("test/boundary/*", ()),
    ("test/gpu/core/test_sampler_composition.py", ()),
    ("test/gpu/core/test_guided_sampling.py", ()),
    ("test/gpu/core/*", ()),
    ("test/gpu/esamp_cuda_graph_replay_smoke.py", ()),
    ("doc/*", ()),
    ("docs/*", ()),
    ("*.md", ()),
)
# Startup demand per GPU, including resident oracles; unlisted stages use 0.5.
GPU_MEMORY_FRACTIONS = {
    "gpu-core": 0.4,  # 0.3 startup plus retained FP32 oracle and closed-engine allocations.
    "graph-replay": 0.25,
    "enginecore-capture": 0.25,
    "enginecore-io": 0.35,
    "enginecore": 0.35,
    "attention": 0.3,
    "residual": 0.2,
    "producers": 0.25,
    "feeds": 0.25,
    "routes": 0.4,  # Composed TTT state/scratch accompanies the 0.3 model reservation.
    "esamp": 0.4,
    "feedback": 0.35,
    "reft": 0.25,
    "tp": 0.35,
    "tp-step-loop": 0.75,  # The native StepLoop oracle retains its 0.35 baseline during TP startup.
    "adaptive-quality": 0.75,
}

GROUPS = tuple(sorted({group for _, groups in PATH_GROUPS for group in groups}))

DEFAULT_GROUPS = tuple(group for group in GROUPS if group != "concertina")


def selection(base: str, all_groups: bool) -> dict[str, str]:
    """Return each selected group and the changed path that requires it."""
    merge_base = subprocess.check_output(["git", "merge-base", base, "HEAD"], text=True).strip()
    # On the base itself there is no branch diff to select from; nothing says which groups the commits need.
    chosen: dict[str, str] = {}
    if all_groups:
        chosen = dict.fromkeys(DEFAULT_GROUPS, "--all")
    elif merge_base == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        chosen = dict.fromkeys(DEFAULT_GROUPS, f"HEAD is on {base}; no branch diff to select from")
    changed = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", merge_base], text=True)
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], text=True)
    for path in sorted(set((changed + untracked).strip("\0").split("\0")) - {""}):
        workload_path = path.replace("test/workloads/test_", "pllm/workloads/")
        groups = next(
            (
                groups
                for pattern, groups in PATH_GROUPS
                if fnmatchcase(path, pattern) or fnmatchcase(workload_path, pattern)
            ),
            DEFAULT_GROUPS,
        )
        for group in groups:
            chosen.setdefault(group, path)
    return chosen


def main() -> None:
    """Print the selection, or replay the driver's frozen selection on a compute node."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-memory-fraction", metavar="STAGE", help="Print a stage's maximum vLLM startup fraction")
    parser.add_argument("--base", default="main")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    if args.gpu_memory_fraction:
        print(GPU_MEMORY_FRACTIONS.get(args.gpu_memory_fraction, 0.5))
        return
    plan = os.environ.get("VERIFY_SELECTION")
    chosen = (
        dict(line.split("\t", 1) for line in Path(plan).read_text().splitlines())
        if plan
        else selection(args.base, args.all)
    )
    for group, reason in sorted(chosen.items()):
        if group not in GROUPS:
            parser.error(f"unknown feature group {group!r}; regenerate the verification selection")
        print(f"{group}\t{reason}" if args.explain else group)


if __name__ == "__main__":
    main()
