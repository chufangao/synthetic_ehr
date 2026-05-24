#!/usr/bin/env bash
# Launch the full benchmark grid defined in run_benchmark.py.
# All flags below are forwarded to run_benchmark.py; you can also pass extra
# flags on the command line, e.g. `./run.sh --models seqsyntab --vae-iter 100`.
set -euo pipefail

cd "$(dirname "$0")"

LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run_$(date +%Y%m%d_%H%M%S).log"

# ===================== CONFIG =====================
DATA_DIR="data"
RESULTS_DIR="results"

# Selection (leave commented to run the full default set)
# MODELS=(seqsyntab halo promptehr)
MODELS=(seqsyntab)
# DATASETS=(Libras FingerMovements Epilepsy ArticularyWordRecognition config0 config1 config2 config3 mimic synthea_covid_10k)
DATASETS=(mimic synthea_covid_10k)
VARIANTS=(ar_mh ar_mh_no_contrastive ar_mh_pooled_latent ar_mh_boost_contrastive ar_mh_fm)
# Iter overrides (empty = use each run()'s default)
ITER=""
VAE_ITER=""
DIFF_ITER=""

BATCH_SIZE=""
DEVICE="cuda"
SEED=0

SKIP_EXISTING=true
# =================================================

ARGS=(
    --data-dir    "$DATA_DIR"
    --results-dir "$RESULTS_DIR"
    --device      "$DEVICE"
    --seed        "$SEED"
)

# Boolean flags
$SKIP_EXISTING && ARGS+=(--skip-existing) || ARGS+=(--no-skip-existing)

# Optional ints
[[ -n "$ITER"       ]] && ARGS+=(--iter       "$ITER")
[[ -n "$VAE_ITER"   ]] && ARGS+=(--vae-iter   "$VAE_ITER")
[[ -n "$DIFF_ITER"  ]] && ARGS+=(--diff-iter  "$DIFF_ITER")
[[ -n "$BATCH_SIZE" ]] && ARGS+=(--batch-size "$BATCH_SIZE")

# Optional list selections
[[ -n "${MODELS[*]:-}"   ]] && ARGS+=(--models   "${MODELS[@]}")
[[ -n "${DATASETS[*]:-}" ]] && ARGS+=(--datasets "${DATASETS[@]}")
[[ -n "${VARIANTS[*]:-}" ]] && ARGS+=(--variants "${VARIANTS[@]}")

{
    echo "===== run.sh @ $(date -Iseconds) ====="
    echo "host:    $(hostname)"
    echo "pwd:     $(pwd)"
    echo "log:     $LOG_FILE"
    echo "models:  ${MODELS[*]:-<default>}"
    echo "datasets:${DATASETS[*]:-<default>}"
    echo "device:  $DEVICE  seed: $SEED  skip_existing: $SKIP_EXISTING"
    echo "command: python src/run_benchmark.py ${ARGS[*]} $*"
    echo "======================================="
} | tee "$LOG_FILE"

conda run -n seq --no-capture-output python -u src/run_benchmark.py "${ARGS[@]}" "$@" 2>&1 | tee -a "$LOG_FILE"
