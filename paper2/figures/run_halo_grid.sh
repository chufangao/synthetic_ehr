#!/usr/bin/env bash
# plan4 W7 — calibrated guidance on the 2nd real EHR generator (HALO).
# Mirrors run_e2_grid.sh but drives paper2/figures/halo_calib.py and saves cells
# under results/halo/<dataset>/. Generates vanilla/static_g0.2/calibrated at
# n=6000 per seed, builds the thinning baseline, then runs the canonical
# src/eval.py over every cell (joint disc / TSTR utility / NNAAR+MIA privacy /
# prevalence). The cell config.json is reused from MDLM's wk5_baseline (eval.py
# derives column roles from the real data; it only reads multicat_cols here).
#
# Usage:  ./paper2/figures/run_halo_grid.sh <gpu> <seed> [<seed> ...]
#    or:  CKPT=results/halo/mimic/baseline/checkpoint.pt CLAMP=6 NCAL=2000 \
#         ./paper2/figures/run_halo_grid.sh 3 0 1 2 3 4
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${1:?usage: run_halo_grid.sh <gpu> <seed>...}"; shift
SEEDS=("$@")
ENV="${CONDA_ENV:-longehr}"
DATASET="${DATASET:-mimic}"
CKPT="${CKPT:-results/halo/$DATASET/baseline/checkpoint.pt}"
PREFIX="${PREFIX:-halo_calibrun}"
ROUNDS="${ROUNDS:-5}"
CLAMP="${CLAMP:-4.0}"
NCAL="${NCAL:-2000}"
NSEQ="${NSEQ:-6000}"
# HALO's "shared-first" batched sampler couples batch elements: per-patient code
# count (and sampling cost) depend on batch size, so it is FIXED across all methods
# for a consistent comparison. batch=8 = ~2x over-emitter (cpt~28 vs real ~14) at a
# tractable ~10 pt/s; calibration then drives the realized patient prevalence to pi*.
BATCH="${BATCH:-8}"
CELLS_DIR="results/halo/$DATASET"
SRC_CFG="results/mdlm_ehr/$DATASET/wk5_baseline/config.json"
METHODS=(${PREFIX}_vanilla ${PREFIX}_static_g0.2 ${PREFIX}_calibrated ${PREFIX}_thinned)

echo "[halo-grid] dataset=$DATASET gpu=$GPU prefix=$PREFIX ckpt=$CKPT rounds=$ROUNDS clamp=$CLAMP n_cal=$NCAL seeds=${SEEDS[*]}  $(date -Iseconds)"

# 1) generate + save per-seed cells (vanilla, static_g0.2, calibrated) + PJ trace
CUDA_VISIBLE_DEVICES="$GPU" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/halo_calib.py \
    --gpu 0 --dataset "$DATASET" --ckpt "$CKPT" --n-seq "$NSEQ" --batch "$BATCH" \
    --n-cal "$NCAL" --rounds "$ROUNDS" --eta 0.7 --clamp "$CLAMP" \
    --gammas 0.2 --seeds "${SEEDS[@]}" \
    --save-synth-dir "$CELLS_DIR" --save-prefix "$PREFIX" \
    --out "paper2/figures/halo_calib_${DATASET}_gpu${GPU}.json"

# 2) per-seed thinning baseline; 3) stamp config + success status into every cell
VARIANTS=()
for s in "${SEEDS[@]}"; do
    conda run -n "$ENV" --no-capture-output python -u paper2/figures/thin_baseline.py \
        --dataset "$DATASET" \
        --vanilla "$CELLS_DIR/${PREFIX}_vanilla_s${s}/synth.csv" \
        --out "$CELLS_DIR/${PREFIX}_thinned_s${s}/synth.csv" --seed "$s"
    for m in "${METHODS[@]}"; do
        d="$CELLS_DIR/${m}_s${s}"
        cp -f "$SRC_CFG" "$d/config.json"
        echo '{"status": "success"}' > "$d/status.json"
        VARIANTS+=("${m}_s${s}")
    done
done

# 4) canonical eval over every cell of this shard
echo "[halo-grid] evaluating ${VARIANTS[*]}"
CUDA_VISIBLE_DEVICES="$GPU" conda run -n "$ENV" --no-capture-output python -u src/eval.py \
    --data-dir data --results-dir results --eval-out paper2/eval \
    --models halo --datasets "$DATASET" --variants "${VARIANTS[@]}" \
    --aggregate-name "halo_calib_grid_${DATASET}_gpu${GPU}.csv" \
    --metrics-subset all --icd-bottom-pct 1 5 25 --no-skip-existing
echo "[halo-grid] done dataset=$DATASET gpu=$GPU prefix=$PREFIX seeds=${SEEDS[*]}  $(date -Iseconds)"
