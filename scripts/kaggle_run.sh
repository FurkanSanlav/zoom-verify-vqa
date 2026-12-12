#!/usr/bin/env bash
# Kaggle (GPU T4 x2) runner: install, prepare data, start vLLM, run experiment stages,
# and pack cache/outputs/logs into $ARTIFACT_DIR/look_closer_artifacts.tar.gz after every stage.
#
# Usage (from a Kaggle notebook cell, see docs/INTERFACES.md):
#   STAGES="smoke" bash scripts/kaggle_run.sh
#   STAGES="baseline agent ablations" SPLIT=test bash scripts/kaggle_run.sh
#
# Environment overrides:
#   STAGES       smoke | baseline | agent | ablations | diagnostics | dev | demo | all (default: smoke; all = baseline agent ablations)
#   SPLIT        dev | test                                      (default: dev)
#   LIMIT        max samples per run, empty = all                (default: empty; smoke uses 10)
#   KS           step budgets for the agent stage                (default: "1 2 4 8")
#   CONFIG       config file                                     (default: configs/default.yaml)
#   MODEL        must match vlm.model in CONFIG                  (default: Qwen/Qwen2.5-VL-7B-Instruct)
#   GPU_UTIL     vLLM memory fraction; rest is left for OWLv2    (default: 0.80)
#   VLLM_SPEC    pip spec for vLLM; auto-picked from driver CUDA version if unset
#   VLLM_EXTRA   extra args appended to `vllm serve`
#   RESTORE_FROM previous look_closer_artifacts.tar.gz; auto-found under /kaggle/input if unset
#   ARTIFACT_DIR where the tarball is written                    (default: /kaggle/working)
#   SKIP_INSTALL=1 to skip pip installs (re-running in the same session)

# Stop on the first error (-e), on unset variables (-u), and on failures inside pipes.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# ${NAME:-value} means: use $NAME if it is set, otherwise the default value.
STAGES="${STAGES:-smoke}"
SPLIT="${SPLIT:-dev}"
LIMIT="${LIMIT:-}"
KS="${KS:-1 2 4 8}"
CONFIG="${CONFIG:-configs/default.yaml}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
GPU_UTIL="${GPU_UTIL:-0.80}"
VLLM_EXTRA="${VLLM_EXTRA:-}"
ARTIFACT_DIR="${ARTIFACT_DIR:-/kaggle/working}"
PORT=8000
ARTIFACT="$ARTIFACT_DIR/look_closer_artifacts.tar.gz"

# Print a message with the current time, e.g. "[14:02:31] vLLM ready".
log() { printf '\n[%(%H:%M:%S)T] %s\n' -1 "$*"; }

if [[ "$STAGES" == *all* ]]; then
  STAGES="baseline agent ablations"
fi
mkdir -p logs outputs cache "$ARTIFACT_DIR"

# ---------------------------------------------------------------- GPU check
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "No GPU visible. Enable Accelerator: GPU T4 x2 in the notebook settings." >&2
  exit 1
fi
N_GPUS="$(nvidia-smi -L | wc -l)"
TP="${TP:-$N_GPUS}"
# Major CUDA version the driver supports, read from the nvidia-smi header (0 if not found).
DRIVER_CUDA="$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+' || echo 0)"
log "GPUs: $N_GPUS, driver CUDA major: $DRIVER_CUDA, tensor parallel: $TP"

# ---------------------------------------------------------------- install
if [[ "${SKIP_INSTALL:-0}" != "1" ]]; then
  if [[ -z "${VLLM_SPEC:-}" ]]; then
    # vLLM > 0.32.0 ships CUDA 13 wheels and needs a CUDA 13 capable driver.
    if (( DRIVER_CUDA >= 13 )); then VLLM_SPEC="vllm"; else VLLM_SPEC="vllm==0.32.0"; fi
  fi
  log "Installing project (vision extras) and $VLLM_SPEC"
  # vLLM last, so its pins (e.g. huggingface_hub>=2) win over the project's extras.
  if [[ " $STAGES " == *" demo "* ]]; then
    pip install -q -e ".[vision,demo]"
  else
    pip install -q -e ".[vision]"
  fi
  pip install -q "$VLLM_SPEC"
fi
# OWLv2 boxes are only right on transformers versions that undo its square padding.
log "transformers $(python -c 'import transformers; print(transformers.__version__)')"

# ---------------------------------------------------------------- restore artifacts
# Reuse the cache and outputs of an earlier run (added as notebook input), so finished
# model calls are not repeated. Existing files are never overwritten.
if [[ -z "${RESTORE_FROM:-}" && -d /kaggle/input ]]; then
  RESTORE_FROM="$(find /kaggle/input -name look_closer_artifacts.tar.gz 2>/dev/null | head -n1 || true)"
fi
if [[ -n "${RESTORE_FROM:-}" && -f "$RESTORE_FROM" ]]; then
  log "Restoring cache/outputs from $RESTORE_FROM"
  tar -xzf "$RESTORE_FROM" --skip-old-files
fi

# ---------------------------------------------------------------- data
# Ask the Python config which data folder to use, so the script and the code agree.
if [[ "$STAGES" != "demo" ]]; then
  DATA_DIR="$(python -c "import sys; sys.path.insert(0, 'src'); from look_closer.config import load_config; print(load_config('$CONFIG').data.data_dir)")"
  if [[ ! -f "$DATA_DIR/manifest.jsonl" ]]; then
    log "Preparing full V* Bench + HR-Bench manifest into $DATA_DIR (downloads a few GB)"
    python scripts/prepare_data.py --all --output "$DATA_DIR" 2>&1 | tail -n 5
  fi
  log "Manifest: $(wc -l < "$DATA_DIR/manifest.jsonl") samples in $DATA_DIR"
fi
# ---------------------------------------------------------------- vLLM server
VLLM_PID=""

# Save cache/, outputs/ and logs/ into one archive that Kaggle keeps as notebook output.
pack() {
  # GNU tar exits 1 when a file (vllm.log) changes while being read; the archive is still valid.
  tar --warning=no-file-changed -czf "$ARTIFACT.tmp" cache outputs logs || (( $? == 1 ))
  # Write to .tmp first and rename, so a half-written archive never replaces a good one.
  mv "$ARTIFACT.tmp" "$ARTIFACT"
  log "Artifacts saved: $ARTIFACT ($(du -h "$ARTIFACT" | cut -f1))"
}
# Runs when the script ends for any reason (finished, error or stopped):
# stop vLLM, then save the artifacts one last time.
cleanup() {
  local code=$?
  if [[ -n "$VLLM_PID" ]]; then
    # vLLM was started with setsid, so "-PID" stops its whole process group (all workers).
    kill -- "-$VLLM_PID" 2>/dev/null || true
    # Wait up to 30 s for it to exit; "kill -0" only checks whether it is still running.
    for _ in $(seq 1 30); do
      if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
  fi
  pack || true
  exit "$code"
}
trap cleanup EXIT

log "Starting vLLM: $MODEL (fp16, TP=$TP, gpu util $GPU_UTIL)"
# setsid starts vLLM in its own process group so cleanup() can stop all of its workers.
# $VLLM_EXTRA is left unquoted on purpose so it can hold several arguments.
# shellcheck disable=SC2086
setsid vllm serve "$MODEL" \
  --dtype float16 \
  --tensor-parallel-size "$TP" \
  --max-model-len 8192 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --limit-mm-per-prompt '{"image": 5}' \
  --host 127.0.0.1 --port "$PORT" \
  $VLLM_EXTRA > logs/vllm.log 2>&1 &
VLLM_PID=$!

# Wait for the server: check every 5 s, up to 240 times (20 min). Stop early if it crashed.
for _ in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then break; fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM exited during startup. Last log lines:" >&2
    tail -n 40 logs/vllm.log >&2
    exit 1
  fi
  sleep 5
done
if ! curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
  echo "vLLM not ready after 20 min" >&2
  tail -n 40 logs/vllm.log >&2
  exit 1
fi
log "vLLM ready"

# ---------------------------------------------------------------- stages
# Prints "--limit N" when a limit is set, otherwise nothing (= run all samples).
limit_args() {
  if [[ -n "$1" ]]; then
    echo "--limit $1"
  fi
}

# run <log-name> <command...>: run one experiment, keep its log, then save artifacts.
run() {
  local name="$1"
  shift  # the remaining arguments are the command to run
  log "RUN $name: $*"
  "$@" 2>&1 | tee "logs/$name.log"
  pack
}

# Print accuracy and cost for one results file, and add it to logs/scores.log.
score() { python scripts/evaluate.py --results "$1" 2>&1 | tee -a logs/scores.log; }

# $(limit_args ...) is left unquoted on purpose: with no limit it must add no argument.
for stage in $STAGES; do
  case "$stage" in
    demo)
      python -u app/demo.py --config "$CONFIG" --share
      ;;
    smoke)
      L="${LIMIT:-10}"
      run smoke_single python scripts/run_baseline.py --config "$CONFIG" --mode single_pass \
        --split "$SPLIT" --limit "$L" --output "outputs/smoke_single_pass_$SPLIT.jsonl"
      run smoke_agent python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --limit "$L" --output "outputs/smoke_agent_k4_$SPLIT.jsonl"
      score "outputs/smoke_single_pass_$SPLIT.jsonl"
      score "outputs/smoke_agent_k4_$SPLIT.jsonl"
      ;;
    baseline)
      for mode in single_pass fixed_tiling; do
        # shellcheck disable=SC2046
        run "baseline_$mode" python scripts/run_baseline.py --config "$CONFIG" --mode "$mode" \
          --split "$SPLIT" $(limit_args "$LIMIT")
        score "outputs/${mode}_$SPLIT.jsonl"
      done
      ;;
    agent)
      for k in $KS; do
        # shellcheck disable=SC2046
        run "agent_k$k" python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
          --step-budget "$k" $(limit_args "$LIMIT")
        score "outputs/agent_k${k}_$SPLIT.jsonl"
      done
      ;;
    ablations)
      # shellcheck disable=SC2046
      run ablation_nodet python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --no-detector $(limit_args "$LIMIT")
      score "outputs/agent_k4_nodet_$SPLIT.jsonl"
      # shellcheck disable=SC2046
      run ablation_noconf python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --no-confidence-stop $(limit_args "$LIMIT")
      score "outputs/agent_k4_noconf_$SPLIT.jsonl"
      # shellcheck disable=SC2046
      run ablation_nozoomreq python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --no-zoom-requirement $(limit_args "$LIMIT")
      score "outputs/agent_k4_nozoomreq_$SPLIT.jsonl"
      # shellcheck disable=SC2046
      run ablation_verbalconf python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --confidence-source verbal $(limit_args "$LIMIT")
      score "outputs/agent_k4_verbalconf_$SPLIT.jsonl"
      run ablation_nolocate python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --no-locate-first $(limit_args "$LIMIT")
      score "outputs/agent_k4_nolocate_$SPLIT.jsonl"
      run ablation_nodetloc python scripts/run_agent.py --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --no-detector-locate $(limit_args "$LIMIT")
      score "outputs/agent_k4_nodetloc_$SPLIT.jsonl"
      ;;
    diagnostics)
      run baseline_oracle python scripts/run_baseline.py \
        --config "$CONFIG" --mode oracle_crop \
        --split "$SPLIT" $(limit_args "$LIMIT")

      score "outputs/oracle_crop_$SPLIT.jsonl"

      run diagnostic_nodetloc python scripts/run_agent.py \
        --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --no-detector-locate \
        $(limit_args "$LIMIT")

      score "outputs/agent_k4_nodetloc_$SPLIT.jsonl"

      run diagnostic_nodet python scripts/run_agent.py \
        --config "$CONFIG" --split "$SPLIT" \
        --step-budget 4 --no-detector \
        $(limit_args "$LIMIT")

      score "outputs/agent_k4_nodet_$SPLIT.jsonl"
      ;;
    dev)
      # Dev check on the 414 dev questions: what the detector-placed first zoom (option D) adds.
      # Always uses the dev split.
      run dev_single_pass python scripts/run_baseline.py --config "$CONFIG" --mode single_pass \
        --split dev $(limit_args "$LIMIT")
      score "outputs/single_pass_dev.jsonl"
      run dev_agent_k4 python scripts/run_agent.py --config "$CONFIG" --split dev \
        --step-budget 4 $(limit_args "$LIMIT")
      score "outputs/agent_k4_dev.jsonl"
      run dev_agent_k4_nodetloc python scripts/run_agent.py --config "$CONFIG" --split dev \
        --step-budget 4 --no-detector-locate $(limit_args "$LIMIT")
      score "outputs/agent_k4_nodetloc_dev.jsonl"
      ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
  esac
done

log "All stages done: $STAGES"
