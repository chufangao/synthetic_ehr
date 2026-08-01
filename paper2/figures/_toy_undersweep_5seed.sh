#!/usr/bin/env bash
# plan5 A2 — UNDER-emission half of the toy-LM ladder (the mirror of _toy_sweep_5seed.sh).
# The original sweeps temp 1.0/1.3/1.6 (HIGH temp ⇒ the model OVER-emits the rare tail). This
# sweeps temp 0.85/0.7 (LOW temp ⇒ the trained AR model UNDER-emits — the mode-collapse regime
# reviewers cite for transformers). Same toy, same source π*, same controller: shows the SAME
# closed loop recovers π* by BOOSTING (positive bias) and that §4's contraction holds in the
# up direction (diag-gain<1, ρ<1) when the under-emission is smooth. Writes the same
# e8_toy_lm_s{S}_T{T}.json files aggregate_toy.py reads (TEMPS now spans 0.7..1.6).
# Usage:  ./paper2/figures/_toy_undersweep_5seed.sh <gpu> <seed> [<seed> ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${1:?usage: _toy_undersweep_5seed.sh <gpu> <seed>...}"; shift
SEEDS=("$@")
for S in "${SEEDS[@]}"; do
  for T in 0.85 0.7; do
    echo "===== SEED $S TEMP $T (under-emission)  $(date -Iseconds) ====="
    conda run -n longehr --no-capture-output python -u paper2/figures/e8_toy_lm.py \
      --gpu "$GPU" --seed "$S" --train-steps 3000 --temp "$T" \
      --n-seq 8000 --n-cal 8000 --rounds 12 \
      --out "paper2/figures/e8_toy_lm_s${S}_T${T}.json"
  done
done
echo "===== TOY UNDER-SWEEP DONE gpu=$GPU seeds=${SEEDS[*]}  $(date -Iseconds) ====="
