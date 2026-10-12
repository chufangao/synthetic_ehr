#!/usr/bin/env bash
# Redo the calib variants of already-completed cells under the measurement
# dead-zone controller (calib_hooks.calibrate deadzone=True, 2026-08-23).
# Vanilla rows are untouched (their evals stay cached). Usage:
#   bash redo_deadzone.sh <gpu> <model> <dataset> [extra run_ml4h args...]
set -eu
cd "$(dirname "$0")"
PY=${PY:-/home/chufan2/miniconda3/envs/longehr/bin/python}
gpu=$1; model=$2; ds=$3; shift 3
export CUDA_VISIBLE_DEVICES=$gpu

$PY run_ml4h_bench.py --model "$model" --dataset "$ds" --stage calibrate \
    --variants calib --seeds 0 1 2 --device cuda --force "$@"
$PY run_ml4h_bench.py --model "$model" --dataset "$ds" --stage generate \
    --variants calib --seeds 0 1 2 --device cuda --force "$@"
rm -rf "../results/eval/$model/$ds"/calib__s*
$PY run_ml4h_bench.py --model "$model" --dataset "$ds" --stage eval \
    --variants vanilla calib --seeds 0 1 2 --device cuda "$@"
echo "REDO DONE $model/$ds"
