#!/usr/bin/env bash
# MIMIC-IV ablation queue (2026-08-30), seed-0 probes per house pattern.
# Priority order = plan_ml4h.md P-A1 > subfloor/mask-label replication >
# P-A2 (K sweep) > P-A4 (clamp) > P-A3 (n_cal) > P-A6 (oracle).
# Every calib_<tag> variant writes its own results dir; nothing overwrites
# the main-table cells. --stage all skips train (ckpt exists) and runs
# calibrate -> generate -> eval per invocation.
#   bash run_mimic_iv_ablations.sh <gpu-index>
set -u
GPU="$1"
source /home/chufan2/miniconda3/etc/profile.d/conda.sh
conda activate longehr
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="$GPU"

run() {
  echo "=== [$(date '+%F %T')] $*"
  python run_ml4h_bench.py --dataset mimic_iv --seeds 0 "$@" \
    || echo "!!! FAILED (continuing): $*"
}

# --- P-A1a: truncation probe (reference sampling, truncation off) ----------
run --model gpt2      --stage generate --variants vanilla_notrunc
run --model promptehr --stage generate --variants vanilla_notrunc
run --model gpt2      --stage eval     --variants vanilla_notrunc
run --model promptehr --stage eval     --variants vanilla_notrunc

# --- P-A1b: calibrated ON TOP of untruncated sampling ----------------------
run --model gpt2      --stage all --variants calib_notrunc --no-trunc
run --model promptehr --stage all --variants calib_notrunc --no-trunc

# --- subfloor ablation replication on the deep-tail dataset ----------------
run --model promptehr --stage all --variants calib_off    --subfloor off
run --model promptehr --stage all --variants calib_freeze --subfloor freeze

# --- label-mask ablation replication ---------------------------------------
run --model gpt2      --stage all --variants calib_masklbl --mask-label
run --model promptehr --stage all --variants calib_masklbl --mask-label

# --- P-A2: K sweep (rounds), GPT-2 + MedGAN --------------------------------
for K in 1 2 3 10; do
  run --model gpt2   --stage all --variants "calib_k${K}" --rounds "$K"
  run --model medgan --stage all --variants "calib_k${K}" --rounds "$K"
done

# --- P-A4: clamp sweep, MedGAN (10^4x over-emission cell) + GPT-2 control --
for C in 2 6 8; do
  run --model medgan --stage all --variants "calib_c${C}" --clamp "$C"
done
run --model gpt2 --stage all --variants calib_c2 --clamp 2
run --model gpt2 --stage all --variants calib_c8 --clamp 8

# --- P-A3: n_cal sweep (measurement floor), PromptEHR ----------------------
for N in 500 1000 4000 8000; do
  run --model promptehr --stage all --variants "calib_n${N}" --n-cal "$N"
done

# --- P-A6: oracle-target probe, PromptEHR ----------------------------------
run --model promptehr --stage all --variants calib_oracle --oracle-target

echo "=== [$(date '+%F %T')] ablation queue DONE"
