#!/bin/bash
# Verify the author loop, GPU core and changed-path feature groups.
set -uo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$ROOT" || exit 1
_COMMON_ROOT=$(cd "$(git rev-parse --git-common-dir 2>/dev/null || echo "$ROOT/.git")/.." && pwd)
export PY=${PY:-$_COMMON_ROOT/.venv/bin/python}
export PATH="$(dirname "$PY"):$PATH" PYTHONPATH=$ROOT HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
options=(); requested=(); listing=''; explain=no
while [ "$#" -gt 0 ]; do
  case "$1" in
    --help|-h)
      cat <<'HELP'
Usage: ROOT=<checkout> PY=<venv/bin/python> bash tools/full_verify.sh [options] [cpu|gpu|stage...]
Default: static checks + tier 0 CPU + tier 1 GPU core + affected tier 2 groups.
--base REF  Compare changed paths with merge-base(REF, HEAD); default main, including dirty paths.
            When HEAD is that merge-base (e.g. on main), all default feature groups run.
--all       Run all default feature groups for scheduled/release sweeps.
--explain   Print selected feature groups and the changed paths requiring them; do not run tests.
--list cpu|gpu|all  Print the selected stages, suitable for cluster_verify.
Stages: ruff format pyright typing layers docs cpu gpu-core graph-replay enginecore-capture enginecore-io,
        plus feature group names from tools/verify_groups.py. Explicit stages run only those stages.
Concertina runs for Concertina changes or an explicit concertina stage and reads CONCERTINA_SOURCE (a local checkpoint or cached HF repository).
TP stages are selected only under vLLM 0.32; with fewer than two visible GPUs they record exit=NOT_RUN (a failure).
CPU tests hide CUDA. Local GPU work holds PLLM_GPU_LOCK (default /tmp/pllm-gpu.lock); set PLLM_CPU_AFFINITY for taskset.
Logs, exit codes and per-stage wall seconds go to LOGS (default .verify). No test retries.
A failing stage's log is also copied to <stage>.fail-<UTC time>.log, which reruns never overwrite.
HELP
      exit 0 ;;
    --all) options+=(--all); shift ;;
    --base) options+=(--base "$2"); shift 2 ;;
    --explain) explain=yes; shift ;;
    --list) listing=$2; shift 2 ;;
    *) requested+=("$1"); shift ;;
  esac
done
[ "$explain" = no ] || exec "$PY" tools/verify_groups.py "${options[@]}" --explain
selection=$("$PY" tools/verify_groups.py "${options[@]}" --explain) || exit 1
vllm_tp_capable=no
vllm_config=""
if "$PY" -c "import importlib.metadata as m; v = m.version('vllm'); assert not v.startswith(('0.27.', '0.28.', '0.29.', '0.30.', '0.31.'))" 2>/dev/null; then vllm_tp_capable=yes; fi
if "$PY" -c "import importlib.metadata as m; v = m.version('vllm'); assert v.startswith(('0.33.', '0.34.'))" 2>/dev/null; then vllm_config="pyrightconfig.vllm034.json"; elif "$PY" -c "import importlib.metadata as m; v = m.version('vllm'); assert not v.startswith('0.27.')" 2>/dev/null; then vllm_config="pyrightconfig.vllm032.json"; fi
features=(); while IFS=$'\t' read -r group reason; do [ -z "$group" ] || features+=("$group"); done <<< "$selection"
CPU_STAGES=(ruff format pyright typing layers docs cpu)
GPU_STAGES=(gpu-core graph-replay enginecore-capture enginecore-io)
for group in "${features[@]}"; do
  case "$group" in
    release) CPU_STAGES+=(release) ;;
    tp) [ "$vllm_tp_capable" = no ] || GPU_STAGES+=(tp tp-step-loop) ;;
    *) GPU_STAGES+=("$group") ;;
  esac
done
if [ -n "$listing" ]; then
  case "$listing" in
    cpu) printf '%s\n' "${CPU_STAGES[@]}" ;;
    gpu) printf '%s\n' "${GPU_STAGES[@]}" ;;
    all) printf '%s\n' "${CPU_STAGES[@]}" "${GPU_STAGES[@]}" ;;
    *) exit 2 ;;
  esac
  exit 0
fi
stages=("${CPU_STAGES[@]}" "${GPU_STAGES[@]}")
if [ "${#requested[@]}" -gt 0 ]; then
  case "${requested[*]}" in
    cpu) stages=("${CPU_STAGES[@]}") ;;
    gpu) stages=("${GPU_STAGES[@]}") ;;
    *) stages=("${requested[@]}") ;;
  esac
fi
LOGS=${LOGS:-$ROOT/.verify}; mkdir -p "$LOGS"
printf '%s' "$selection" > "$LOGS/selection.tsv"
if [ -n "$selection" ]; then printf 'Selected feature groups (group / reason):\n%s\n' "$selection"
else echo 'Selected feature groups: none (no changed path maps to a feature group)'; fi
if git rev-parse --git-dir >/dev/null 2>&1; then
  commit=$(git rev-parse HEAD); dirty=no
  [ -z "$(git status --porcelain)" ] || dirty=yes
  printf 'commit=%s dirty=%s\n' "$commit" "$dirty" > "$LOGS/verification.txt"
else
  head -1 "$ROOT/verification.txt" > "$LOGS/verification.txt"
fi
PROJECT=()
if [ -n "$vllm_config" ] && [ -f "$vllm_config" ]; then PROJECT=(-p "$vllm_config"); fi
CPU=(); GPU=(); GPU_LOCK=${PLLM_GPU_LOCK:-/tmp/pllm-gpu.lock}
if [ -z "${SLURM_JOB_ID:-}" ] && [ -n "${PLLM_CPU_AFFINITY:-}" ]; then CPU=(taskset -c "$PLLM_CPU_AFFINITY"); fi
pytest_cpu() { env CUDA_VISIBLE_DEVICES='' "${CPU[@]}" "$PY" -m pytest -q -p no:cacheprovider --durations=0 "$@"; }
pytest_gpu() { "${GPU[@]}" "${CPU[@]}" "$PY" -m pytest -q -p no:cacheprovider --durations=0 --tb=long "$@"; }
smoke() { "${GPU[@]}" "${CPU[@]}" "$PY" "test/gpu/$1.py" "${@:2}"; }
run_stage() {
  local rc=0
  case "$1" in
    ruff) "$PY" -m ruff check ;;
    format) "$PY" -m ruff format --check ;;
    pyright) "$PY" -m pyright --pythonpath "$PY" "${PROJECT[@]}" ;;
    typing) "$PY" tools/check_typing.py ;;
    layers) "$PY" tools/check_import_layers.py ;;
    docs) "${CPU[@]}" "$PY" tools/check_docs.py ;;
    cpu)
      local suites=(test/boundary test/workloads)
      [ ! -d test/trainkit ] || suites+=(test/trainkit)
      pytest_cpu -m 'not gpu' "${suites[@]}" ;;
    release) pytest_cpu test/release ;;
    gpu-core) pytest_gpu --import-mode=importlib -m gpu test/boundary test/workloads test/gpu/core ;;
    graph-replay) smoke esamp_cuda_graph_replay_smoke ;;
    enginecore-capture) smoke enginecore_smoke --captured-only ;;
    enginecore-io) smoke enginecore_smoke --gpu-io-only ;;
    adaptive) pytest_gpu test/gpu/features/test_adaptive_depth.py ;;
    attention) pytest_gpu test/gpu/features/test_custom_attention.py ;;
    residual)
      # The FP32 oracle and compiled engines must leave before subprocess kernels and the 3 GiB host table.
      for name in custom_residual custom_kernels engram_lite; do
        pytest_gpu "test/gpu/features/test_$name.py" || rc=1
      done
      return "$rc" ;;
    producers) pytest_gpu test/gpu/features/test_state_producers.py ;;
    routes)
      pytest_gpu test/gpu/features/test_composed_model_sites.py || rc=1
      pytest_gpu test/gpu/features/test_custom_forward_adapter.py || rc=1
      for name in vllm_layer_loop_smoke vllm_recirculation_smoke vllm_route_updates_smoke; do smoke "$name" || rc=1; done
      return "$rc" ;;
    positions) smoke vllm_step_loop_smoke ;;
    feeds) pytest_gpu test/gpu/features/test_state_feed_cuda.py test/gpu/features/test_video_session.py ;;
    esamp) smoke vllm_esamp_smoke ;;
    feedback) smoke vllm_override_smoke || rc=1; smoke fttt_cuda_smoke || rc=1; smoke vllm_grpo_smoke || rc=1; return "$rc" ;;
    concertina)
      if [ -z "${CONCERTINA_SOURCE:-}" ]; then
        echo "Set CONCERTINA_SOURCE to the folded checkpoint" >&2
        return 2
      fi
      smoke vllm_concertina_smoke --source "$CONCERTINA_SOURCE" --prepared "${CONCERTINA_PREPARED:-$LOGS/concertina-checkpoint}" ;;
    reft) smoke vllm_reft_smoke ;;
    inplace) smoke vllm_inplace_ttt_smoke ;;
    tlm) smoke vllm_tlm_smoke ;;
    enginecore) smoke enginecore_smoke ;;
    tp) pytest_gpu test/gpu/vllm_tp_smoke.py -k 'not (test_j5_routes and step_loop)' ;;
    tp-step-loop) pytest_gpu test/gpu/vllm_tp_smoke.py -k 'test_j5_routes and step_loop' ;;
    *) echo "Unknown stage: $1; use --help" >&2; return 2 ;;
  esac
}
# TP tests skip themselves without two GPUs and vLLM 0.32; a vacuous pass must not read as verified.
host_lacks_tp() {
  case "$1" in
    tp|tp-step-loop) [ "$vllm_tp_capable" = no ] || [ "$("$PY" -c 'import torch; print(torch.cuda.device_count())')" -lt 2 ] ;;
    *) return 1 ;;
  esac
}
gpu_lock_held() {
  local descriptor
  # An outer flock passes its open file description; reopening the file would deadlock.
  for descriptor in /proc/$$/fd/*; do
    if [ "$(readlink "$descriptor")" = "$GPU_LOCK" ] && flock -n "${descriptor##*/}"; then return 0; fi
  done
  return 1
}
failed=0
for stage in "${stages[@]}"; do
  if host_lacks_tp "$stage"; then
    echo "$stage exit=NOT_RUN: TP needs two visible GPUs and vLLM 0.32" | tee "$LOGS/$stage.log"
    echo NOT_RUN > "$LOGS/$stage.exit"
    failed=1
    continue
  fi
  gpu_lock=''
  if [ -z "${SLURM_JOB_ID:-}" ] && [ -n "$GPU_LOCK" ] && ! gpu_lock_held; then
    case "$stage" in
      ruff|format|pyright|typing|layers|docs|cpu|release) ;;
      *) exec {gpu_lock}>"$GPU_LOCK"; flock "$gpu_lock" ;;
    esac
  fi
  start=$(date +%s%N)
  run_stage "$stage" > "$LOGS/$stage.log" 2>&1; rc=$?
  end=$(date +%s%N)
  awk -v start="$start" -v end="$end" 'BEGIN {printf "%.3f\n", (end-start)/1e9}' > "$LOGS/$stage.seconds"
  printf '%s\n' "$rc" > "$LOGS/$stage.exit"
  printf '%s exit=%s wall=%ss\n' "$stage" "$rc" "$(cat "$LOGS/$stage.seconds")"
  tail -1 "$LOGS/$stage.log"
  [ -z "$gpu_lock" ] || { flock -u "$gpu_lock"; exec {gpu_lock}>&-; }
  if [ "$rc" -ne 0 ]; then
    # A rerun in the same snapshot rewrites $stage.log; an intermittent failure must outlive it.
    kept=$LOGS/$stage.fail-$(date -u +%Y%m%dT%H%M%SZ).log
    cp "$LOGS/$stage.log" "$kept"
    echo "failure log kept: $kept"
    failed=1
  fi
done
if [ -n "${commit:-}" ] && [ "$dirty" = no ]; then
  [ "$(git rev-parse HEAD)" = "$commit" ] && [ -z "$(git status --porcelain)" ] || failed=1
fi
exit "$failed"
