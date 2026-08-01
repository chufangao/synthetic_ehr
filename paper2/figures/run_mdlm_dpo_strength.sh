#!/usr/bin/env bash
# plan5 v6 — ROBUSTNESS: DPO-STRENGTH sweep at temp 0.7, C=4. Rebuts "you under-trained
# DPO" and confirms the broad-logit-inflation mechanism: train DPO at a ladder of
# strengths (training steps), measure each ckpt's UNBIASED temp-0.7 cpt inflation, then
# run the training-free controller ON TOP and check PJ_test vs calibrate-on-vanilla (0.403).
# Hypothesis: no strength beats calibrate-on-vanilla; the more DPO inflates cpt, the lower
# the post-calibration PJ (DPO raises logits broadly -> entrenches the over-emitted head).
#
# stage 1: train DPO ckpts at steps {500,3000} (1500=dpo_tuned already exists) on a free GPU
# stage 2: probe DPO-then-calibrate at C=4, 3 seeds, for each new ckpt
set -uo pipefail
cd "$(dirname "$0")/../.."
ENV="${CONDA_ENV:-longehr}"
WK5="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt"
TRAIN_GPU="${TRAIN_GPU:-2}"

train_one () {  # steps tag
  local steps="$1" tag="$2"
  local ck="results/mdlm_ehr/mimic/dpo_tuned_${tag}/checkpoint.pt"
  if [ -f "$ck" ]; then echo "[strength] $tag ckpt exists, skip train"; return; fi
  echo "[strength] train DPO steps=$steps -> $tag $(date -Iseconds)"
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/mdlm_dpo.py --gpu 0 --ckpt "$WK5" --gen-temp 0.7 --steps "$steps" \
    --save-ckpt "$ck" \
    --out "paper2/figures/mdlm_dpo_meta_${tag}.json" > "/tmp/mdlm_dpo_${tag}.log" 2>&1
  [ -f "$ck" ] || { echo "[strength] ABORT: $tag ckpt missing"; exit 1; }
}

echo "[strength] STAGE 1: train ckpts $(date -Iseconds)"
train_one 500  s500
train_one 3000 s3000
echo "[strength] stage 1 done $(date -Iseconds)"
