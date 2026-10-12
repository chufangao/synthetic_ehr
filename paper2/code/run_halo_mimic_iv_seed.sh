#!/usr/bin/env bash
# HALO x MIMIC-IV cell resurrection (2026-08-30): one full seed chain.
#   bash run_halo_mimic_iv_seed.sh <seed> <gpu-index>
# calibrate (final spec, pooled subfloor, batched sampler) -> generate calib
# -> generate vanilla. Eval runs once at the end across all seeds (separate).
set -eu
SEED="$1"; GPU="$2"
source /home/chufan2/miniconda3/etc/profile.d/conda.sh
conda activate longehr
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="$GPU"

echo "=== [$(date '+%F %T')] HALO/mimic_iv seed $SEED on GPU $GPU: calibrate"
python run_ml4h_bench.py --model halo --dataset mimic_iv \
    --stage calibrate --variants calib --seeds "$SEED"

echo "=== [$(date '+%F %T')] seed $SEED: generate calib"
python run_ml4h_bench.py --model halo --dataset mimic_iv \
    --stage generate --variants calib --seeds "$SEED"

echo "=== [$(date '+%F %T')] seed $SEED: generate vanilla"
python run_ml4h_bench.py --model halo --dataset mimic_iv \
    --stage generate --variants vanilla --seeds "$SEED"

echo "=== [$(date '+%F %T')] seed $SEED chain DONE"
