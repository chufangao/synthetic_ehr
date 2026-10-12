#!/usr/bin/env bash
# Review response E4: decoding-hyperparameter sweep for the softmax models,
# reference and calibrated arms, seed 0. Variant names carry the setting
# (run_ml4h_bench.sweep_overrides): k = top-k (0 = off), p = top-p, t = temperature.
# Reference decoding is k50_p0.95_t1.0; the paper's no-truncation probe is k0_p1.0_t1.0.
# Usage: bash run_sweep.sh <gpt2|promptehr> <dataset>
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/chufan2/miniconda3/envs/longehr/bin/python}
model=$1; ds=$2
if [ "$model" = gpt2 ]; then KS="0 50 1000"; PS="0.95 1.0"; TS="0.8 1.0 1.2"; else KS="0 50"; PS="0.95 1.0"; TS="1.0"; fi
vanilla=(); calib=()
for t in $TS; do for k in $KS; do for p in $PS; do
  vanilla+=("vanilla_sweep_k${k}_p${p}_t${t}"); calib+=("calib_sweep_k${k}_p${p}_t${t}")
done; done; done
echo "[sweep] $model/$ds: ${#calib[@]} settings"
$PY -u run_ml4h_bench.py --model $model --dataset $ds --stage calibrate --variants "${calib[@]}" --seeds 0 --device cuda
$PY -u run_ml4h_bench.py --model $model --dataset $ds --stage generate --variants "${vanilla[@]}" "${calib[@]}" --seeds 0 --device cuda
echo "[sweep] $model/$ds done"
