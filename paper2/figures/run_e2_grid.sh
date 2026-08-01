#!/usr/bin/env bash
# plan4 E2/E3 grid — multi-seed utility/privacy/joint + prevalence CIs (Gate M-A/M-B).
# One shard = one GPU + a seed list. Generates vanilla/static_g0.2/calibrated at n=6000
# per seed (saving discoverable per-seed cells calibrun_*_s{seed}), builds the thinning
# baseline per seed, then runs the canonical src/eval.py over every cell.
# Usage:  ./paper2/figures/run_e2_grid.sh <gpu> <seed> [<seed> ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
# Usage: run_e2_grid.sh <gpu> <seed>...                         (default mimic/wk5_baseline / prefix calibrun)
#    or: PREFIX=calibrun_fm05 CKPT=results/.../freqmask_a05/checkpoint.pt run_e2_grid.sh <gpu> <seed>...
#    or: DATASET=eicu CLAMP=6 run_e2_grid.sh <gpu> <seed>...     (P0 #1 multi-dataset; ckpt/cells follow DATASET)
GPU="${1:?usage: run_e2_grid.sh <gpu> <seed>...}"; shift
SEEDS=("$@")
ENV="${CONDA_ENV:-longehr}"
DATASET="${DATASET:-mimic}"
CELLS_DIR="results/mdlm_ehr/$DATASET"
SRC_CFG="$CELLS_DIR/wk5_baseline/config.json"
PREFIX="${PREFIX:-calibrun}"
CKPT="${CKPT:-$CELLS_DIR/wk5_baseline/checkpoint.pt}"
ROUNDS="${ROUNDS:-5}"
CLAMP="${CLAMP:-4.0}"
METHODS=(${PREFIX}_vanilla ${PREFIX}_static_g0.2 ${PREFIX}_calibrated ${PREFIX}_thinned)

echo "[grid] dataset=$DATASET gpu=$GPU prefix=$PREFIX ckpt=$CKPT rounds=$ROUNDS clamp=$CLAMP seeds=${SEEDS[*]}  $(date -Iseconds)"

# 1) generate + save per-seed cells (vanilla, static_g0.2, calibrated) + inline prevalence
CUDA_VISIBLE_DEVICES="$GPU" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/calib_guidance_probe.py \
    --gpu 0 --dataset "$DATASET" --ckpt "$CKPT" --n-seq 6000 --batch 256 --n-cal 2000 --rounds "$ROUNDS" --eta 0.7 \
    --clamp "$CLAMP" --gammas 0.2 --seeds "${SEEDS[@]}" \
    --save-synth-dir "$CELLS_DIR" --save-prefix "$PREFIX" \
    --out "paper2/figures/calib_grid_${PREFIX}_${DATASET}_gpu${GPU}.json"

# 2) per-seed thinning baseline; 3) stamp config + success status into every cell
VARIANTS=()
for s in "${SEEDS[@]}"; do
    conda run -n "$ENV" --no-capture-output python -u paper2/figures/thin_baseline.py \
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
echo "[grid] evaluating ${VARIANTS[*]}"
CUDA_VISIBLE_DEVICES="$GPU" conda run -n "$ENV" --no-capture-output python -u src/eval.py \
    --data-dir data --results-dir results --eval-out paper2/eval \
    --models mdlm_ehr --datasets "$DATASET" --variants "${VARIANTS[@]}" \
    --aggregate-name "calib_grid_${PREFIX}_${DATASET}_gpu${GPU}.csv" \
    --metrics-subset all --icd-bottom-pct 1 5 25 --no-skip-existing
echo "[grid] done dataset=$DATASET gpu=$GPU prefix=$PREFIX seeds=${SEEDS[*]}  $(date -Iseconds)"
