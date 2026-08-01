#!/usr/bin/env bash
# plan4 W8 — 5-seed toy-LM ladder (seed CIs for the E8a generality + §6 theory verification).
# Runs e8_toy_lm.py over a seed list x the temperature ladder, writing per-(seed,temp) JSONs
# e8_toy_lm_s{S}_T{T}.json that aggregate_toy.py averages into mean±std.
# Usage:  ./paper2/figures/_toy_sweep_5seed.sh <gpu> <seed> [<seed> ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${1:?usage: _toy_sweep_5seed.sh <gpu> <seed>...}"; shift
SEEDS=("$@")
for S in "${SEEDS[@]}"; do
  for T in 1.0 1.3 1.6; do
    echo "===== SEED $S TEMP $T  $(date -Iseconds) ====="
    conda run -n longehr --no-capture-output python -u paper2/figures/e8_toy_lm.py \
      --gpu "$GPU" --seed "$S" --train-steps 3000 --temp "$T" \
      --n-seq 8000 --n-cal 8000 --rounds 12 \
      --out "paper2/figures/e8_toy_lm_s${S}_T${T}.json"
  done
done
echo "===== TOY SWEEP DONE gpu=$GPU seeds=${SEEDS[*]}  $(date -Iseconds) ====="
