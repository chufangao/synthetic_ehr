#!/usr/bin/env bash
# plan5 v6 — ROBUSTNESS: extend temp-0.7 DPO-then-calibrate vs calibrate-on-vanilla
# from 3 seeds (C=4) / 1 seed (C=8) to 5 seeds at BOTH clamp budgets.
# Reuses the EXISTING DPO ckpt (results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt);
# only runs the missing probe seeds. Each probe writes vanilla/static/calibrated cells.
#   C=4 add seeds 3,4     (existing t07_t07{van,dpo}_s{0,1,2})
#   C=8 add seeds 1,2,3,4 (existing t07{van,dpo}_c8_s0)
set -uo pipefail
cd "$(dirname "$0")/../.."
ENV="${CONDA_ENV:-longehr}"
WK5="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt"
DPO="results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt"
[ -f "$DPO" ] || { echo "ABORT: DPO ckpt missing ($DPO)"; exit 1; }

run_one () {  # gpu ckpt prefix clamp seed outfile
  CUDA_VISIBLE_DEVICES="$1" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/calib_guidance_probe.py --gpu 0 --dataset mimic --ckpt "$2" \
    --n-seq 6000 --batch 256 --n-cal 2000 --rounds 6 --eta 0.7 --clamp "$4" --gammas 0.2 \
    --gen-temp 0.7 --seeds "$5" \
    --save-synth-dir results/mdlm_ehr/mimic --save-prefix "$3" \
    --out "$6" > "/tmp/$(basename "$6" .json).log" 2>&1
}

# each line: gpu ckpt prefix clamp seed outfile
JOBS=(
  "0 $WK5 t07van    4 3 paper2/figures/t07_t07van_s3.json"
  "1 $WK5 t07van    4 4 paper2/figures/t07_t07van_s4.json"
  "3 $DPO t07dpo    4 3 paper2/figures/t07_t07dpo_s3.json"
  "4 $DPO t07dpo    4 4 paper2/figures/t07_t07dpo_s4.json"
  "5 $WK5 t07van_c8 8 1 paper2/figures/t07van_c8_s1.json"
  "6 $WK5 t07van_c8 8 2 paper2/figures/t07van_c8_s2.json"
  "7 $WK5 t07van_c8 8 3 paper2/figures/t07van_c8_s3.json"
  "0 $WK5 t07van_c8 8 4 paper2/figures/t07van_c8_s4.json"
  "1 $DPO t07dpo_c8 8 1 paper2/figures/t07dpo_c8_s1.json"
  "3 $DPO t07dpo_c8 8 2 paper2/figures/t07dpo_c8_s2.json"
  "4 $DPO t07dpo_c8 8 3 paper2/figures/t07dpo_c8_s3.json"
  "5 $DPO t07dpo_c8 8 4 paper2/figures/t07dpo_c8_s4.json"
)
WAVE=7   # 7 GPUs -> wave1 first 7 jobs, wave2 remaining 5
fail=0; i=0
while [ $i -lt ${#JOBS[@]} ]; do
  pids=()
  for ((k=0; k<WAVE && i<${#JOBS[@]}; k++, i++)); do
    set -- ${JOBS[$i]}
    echo "  gpu$1 <- $3 C=$4 s$5 -> $6 $(date -Iseconds)"
    run_one "$1" "$2" "$3" "$4" "$5" "$6" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  echo "[seeds] wave done (through job $i) fail=$fail $(date -Iseconds)"
done
echo "[seeds] ALL DONE fail=$fail $(date -Iseconds)"
