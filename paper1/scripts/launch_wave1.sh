#!/usr/bin/env bash
# paper1 revision, GPU wave 1: complete the head x geometry x sampler factorial
# with a *competent* focal side.
#   - 7 fix_* retrains: identical settings to the published focal variants,
#     with multihot_decode="topk_matched" replacing the sigmoid>0.5 threshold
#     that made them emit 72-100% empty visits (R4).
#   - ar_mh_fm_pooled: the 8th factorial cell, never run for the submission (R3).
# One job per GPU. Logs to logs/wave1_<variant>.log.
set -u
cd /home/chufan2/github/synthetic_ehr

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs

# variant:gpu
JOBS=(
  "fix_no_fft:0"            # matched focal comparator for ar_mh (both use_fft=False)
  "fix_baseline:1"
  "fix_pooled_latent:2"
  "fix_flow_matching:3"
  "fix_fm_pooled:4"
  "ar_mh_fm_pooled:5"       # R3 missing cell
  "fix_no_contrastive:6"
  "fix_boost_contrastive:7"
)

for job in "${JOBS[@]}"; do
  variant="${job%%:*}"
  gpu="${job##*:}"
  log="logs/wave1_${variant}_${STAMP}_gpu${gpu}.log"
  echo "launch ${variant} -> gpu ${gpu}  (${log})"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup conda run -n longehr --no-capture-output \
    python -u src/run_benchmark.py \
      --data-dir data --results-dir results \
      --device cuda --seed 0 --skip-existing \
      --models seqsyntab --datasets mimic \
      --variants "${variant}" \
    > "${log}" 2>&1 &
  sleep 5
done

echo "all ${#JOBS[@]} jobs launched at ${STAMP}"
wait
