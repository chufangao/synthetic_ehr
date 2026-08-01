#!/usr/bin/env bash
# plan5 — temp-0.7 DPO-then-calibrate on MDLM. Tests whether DPO restoring support
# lets the training-free controller exceed its documented support-hole wall (~0.394).
# Produces, at gen-temp 0.7:
#   t07van_{vanilla,calibrated}_s*  = vanilla-wk5 and calibrate-on-vanilla (the 0.245->0.394 baseline)
#   t07dpo_{vanilla,calibrated}_s*  = DPO-alone and DPO-then-calibrate
set -uo pipefail
cd "$(dirname "$0")/../.."
ENV="${CONDA_ENV:-longehr}"
WK5="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt"
DPO="results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt"
STEPS="${STEPS:-1500}"

echo "[t07] 1) DPO-tune wk5 at temp 0.7 + save ckpt $(date -Iseconds)"
CUDA_VISIBLE_DEVICES=1 conda run -n "$ENV" --no-capture-output python -u \
  paper2/figures/mdlm_dpo.py --gpu 0 --ckpt "$WK5" --gen-temp 0.7 --steps "$STEPS" \
  --save-ckpt "$DPO" --out paper2/figures/mdlm_dpo_meta.json
[ -f "$DPO" ] || { echo "[t07] ABORT: DPO ckpt missing"; exit 1; }

echo "[t07] 2) calib_guidance_probe --gen-temp 0.7 on BOTH ckpts (6 procs parallel) $(date -Iseconds)"
run_one () {  # ckpt prefix gpu seed
  CUDA_VISIBLE_DEVICES="$3" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/calib_guidance_probe.py --gpu 0 --dataset mimic --ckpt "$1" \
    --n-seq 6000 --batch 256 --n-cal 2000 --rounds 6 --eta 0.7 --clamp 4 --gammas 0.2 \
    --gen-temp 0.7 --seeds "$4" \
    --save-synth-dir results/mdlm_ehr/mimic --save-prefix "$2" \
    --out "paper2/figures/t07_${2}_s${4}.json" > "/tmp/t07_${2}_s${4}.log" 2>&1
}
pids=()
GV=(1 3 5); GD=(7 4 0)
for k in 0 1 2; do run_one "$WK5" t07van "${GV[$k]}" "$k" & pids+=($!); done
for k in 0 1 2; do run_one "$DPO" t07dpo "${GD[$k]}" "$k" & pids+=($!); done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[t07] probes done fail=$fail $(date -Iseconds)"
for pf in t07van t07dpo; do for s in 0 1 2; do
  f="results/mdlm_ehr/mimic/${pf}_calibrated_s${s}/synth.csv"
  [ -f "$f" ] && echo "  ok $f" || { echo "  MISSING $f"; fail=1; }
done; done
echo "[t07] T07 DPOCALIB DONE fail=$fail $(date -Iseconds)"
