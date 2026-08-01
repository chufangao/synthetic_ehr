#!/usr/bin/env bash
# plan4 E2 — utility / privacy / joint eval for the calibrated-guidance methods.
#
# Stamps a config.json + success status.json into each calibrun_* cell saved by
# calib_guidance_probe.py --save-synth-dir, then runs the SAME src/eval.py harness
# the rest of the project uses (shared ehr_patient_split, EXPIRE_FLAG label,
# NNAAR+MIA privacy, LSTM TSTR utility, prevalence). Output: per-cell metrics.json
# under paper2/eval/mdlm_ehr/mimic/calibrun_*/.
#
# Usage:  ./paper2/figures/run_e2_eval.sh <gpu>   (default gpu 2)
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

GPU="${1:-2}"
ENV="${CONDA_ENV:-longehr}"
CELLS_DIR="results/mdlm_ehr/mimic"
SRC_CFG="$CELLS_DIR/wk5_baseline/config.json"
CELLS=(calibrun_vanilla calibrun_static_g0.2 calibrun_static_g0.4 calibrun_calibrated calibrun_thinned)

# E4: build the trivial post-hoc thinning baseline from the saved vanilla synth
# (CPU-only) so it is evaluated through the identical harness as the other cells.
if [[ -f "$CELLS_DIR/calibrun_vanilla/synth.csv" && ! -f "$CELLS_DIR/calibrun_thinned/synth.csv" ]]; then
    echo "building E4 thinning baseline from calibrun_vanilla ..."
    conda run -n "$ENV" --no-capture-output python -u paper2/figures/thin_baseline.py \
        --vanilla "$CELLS_DIR/calibrun_vanilla/synth.csv" \
        --out "$CELLS_DIR/calibrun_thinned/synth.csv" --seed 0
fi

for cell in "${CELLS[@]}"; do
    d="$CELLS_DIR/$cell"
    if [[ ! -f "$d/synth.csv" ]]; then
        echo "MISSING $d/synth.csv — skipping (generation not finished?)"; continue
    fi
    cp -f "$SRC_CFG" "$d/config.json"
    echo '{"status": "success"}' > "$d/status.json"
    echo "stamped $cell ($(wc -l < "$d/synth.csv") rows)"
done

present=()
for cell in "${CELLS[@]}"; do
    [[ -f "$CELLS_DIR/$cell/synth.csv" ]] && present+=("$cell")
done
echo "evaluating: ${present[*]}"

CUDA_VISIBLE_DEVICES="$GPU" conda run -n "$ENV" --no-capture-output \
    python -u src/eval.py \
        --data-dir data --results-dir results --eval-out paper2/eval \
        --models mdlm_ehr --datasets mimic \
        --variants "${present[@]}" \
        --metrics-subset all \
        --icd-bottom-pct 1 5 25 \
        --no-skip-existing

echo "===== E2 done; per-cell metrics: paper2/eval/mdlm_ehr/mimic/calibrun_*/metrics.json ====="
