#!/usr/bin/env bash
# plan5 v6 — Exp B stage 2: probe DPO-then-calibrate at C=4 (temp 0.7) for the strength
# ladder ckpts {s500, s3000}. 3 seeds each. Run AFTER run_mdlm_dpo_strength.sh (training)
# AND after the GPUs free from run_mdlm_dpocalib_seeds.sh. Compares against the 5-seed
# calibrate-on-vanilla (0.403) and default-DPO (s1500=dpo_tuned, 0.325).
set -uo pipefail
cd "$(dirname "$0")/../.."
ENV="${CONDA_ENV:-longehr}"
run_one () {  # gpu ckpt prefix seed outfile
  CUDA_VISIBLE_DEVICES="$1" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/calib_guidance_probe.py --gpu 0 --dataset mimic --ckpt "$2" \
    --n-seq 6000 --batch 256 --n-cal 2000 --rounds 6 --eta 0.7 --clamp 4 --gammas 0.2 \
    --gen-temp 0.7 --seeds "$4" \
    --save-synth-dir results/mdlm_ehr/mimic --save-prefix "$3" \
    --out "$5" > "/tmp/$(basename "$5" .json).log" 2>&1
}
S500="results/mdlm_ehr/mimic/dpo_tuned_s500/checkpoint.pt"
S3000="results/mdlm_ehr/mimic/dpo_tuned_s3000/checkpoint.pt"
for ck in "$S500" "$S3000"; do [ -f "$ck" ] || { echo "ABORT: missing $ck (run training first)"; exit 1; }; done

# gpu ckpt prefix seed outfile
JOBS=(
  "0 $S500  t07dpo_s500  0 paper2/figures/t07dpo_s500_s0.json"
  "1 $S500  t07dpo_s500  1 paper2/figures/t07dpo_s500_s1.json"
  "3 $S500  t07dpo_s500  2 paper2/figures/t07dpo_s500_s2.json"
  "4 $S3000 t07dpo_s3000 0 paper2/figures/t07dpo_s3000_s0.json"
  "5 $S3000 t07dpo_s3000 1 paper2/figures/t07dpo_s3000_s1.json"
  "6 $S3000 t07dpo_s3000 2 paper2/figures/t07dpo_s3000_s2.json"
)
fail=0; pids=()
for j in "${JOBS[@]}"; do
  set -- $j
  echo "  gpu$1 <- $3 s$4 -> $5 $(date -Iseconds)"
  run_one "$1" "$2" "$3" "$4" "$5" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[strength-probe] DONE fail=$fail $(date -Iseconds)"
