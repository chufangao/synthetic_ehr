#!/usr/bin/env bash
# paper1 revision, GPU wave "calib": a focal-head baseline that is competent
# WITHOUT being handed the answer.
#
# Why this wave exists
# --------------------
# Wave 1 fixed the degenerate factorized head with
# `multihot_decode="topk_matched"`: draw the visit's code count k from the
# TRAINING per-visit count distribution, then take the top-k logits. It works
# (prevalence Pearson 0.59 -> 0.99, 11.8 codes/visit), but it injects a real
# data statistic into the baseline at sampling time. The obvious reviewer
# response is "you only rescued the baseline by telling it how many codes to
# emit, and your set-size KL is vacuous for those rows" — and that objection is
# correct as far as it goes.
#
# This wave removes the need for the injection by fixing the TRAINING OBJECTIVE
# instead. Diagnosed with paper1/tools/head_calibration.py on the existing focal
# checkpoint (results/seqsyntab/mimic/no_fft, V=6,519, 11.82 real codes/visit):
#
#     sum_v p_v per visit ............ 197.4   (16.8x the true count)
#     plain bernoulli decode ......... 200.2 codes/visit
#     sigmoid > 0.5 decode ........... 0.11 codes/visit, 89% empty visits
#     ECE (log-spaced bins) .......... 0.0285
#     fitted per-code prob range ..... [0.006, 0.35]  regardless of true rate
#     best-fit single global bias .... b = -2.90 -> count fixed (11.6/visit)
#                                      but prevalence Pearson only 0.68 -> 0.74
#
# i.e. focal loss is not a proper scoring rule and no constant rescues it.
# `multihot_loss="bce_posweight"` IS proper up to an exactly-known constant
# logit shift log(pos_weight), which is stored in the checkpoint and subtracted
# at decode time — so `multihot_decode="bernoulli"` samples from calibrated
# probabilities and the model decides both which codes and how many, with
# nothing injected at sampling time.
#
# Cells
# -----
#   calib_no_fft       loss fix + plain bernoulli decode. The row the paper
#                      should report as the fixed, uninjected baseline.
#   calib_no_fft_topk  identical training, topk_matched decode. Separates the
#                      loss fix from the decode fix: if these two land in the
#                      same place, the calibrated head no longer needs the
#                      injected count distribution at all.
#
# Both are matched to the published `no_fft` / `fix_no_fft` comparator
# (use_fft=False, everything else at the shipped MIMIC config).
#
# Cost: ~7.5 h wall per MIMIC seqsyntab run (the published no_fft run took
# 26,824 s = 7.45 h at vae_iter=30 / diff_iter=5000 / batch=64 on one A6000).
# 2 jobs, 1 GPU each, run in parallel => ~7.5 h wall, ~15 GPU-hours total.
#
# Logs to logs/wave_calib_<variant>_<stamp>_gpu<N>.log.
# Check `nvidia-smi` before launching: each job needs ~13-20 GB.
set -u
cd /home/chufan2/github/synthetic_ehr

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs

# variant:gpu
JOBS=(
  "calib_no_fft:0"        # bce_posweight loss + plain bernoulli decode
  "calib_no_fft_topk:1"   # same training, topk_matched decode (decode ablation)
  # Optional third cell — keeps multihot_loss_weight at the focal default of
  # 5.0 instead of the magnitude-matched 1.0, so the one non-forced knob in
  # calib_no_fft is itself checkable. +7.5 GPU-hours. Uncomment to include.
  # "calib_no_fft_w5:2"
)

for job in "${JOBS[@]}"; do
  variant="${job%%:*}"
  gpu="${job##*:}"
  log="logs/wave_calib_${variant}_${STAMP}_gpu${gpu}.log"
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

echo "all ${#JOBS[@]} jobs launched at ${STAMP}  (~7.5 h wall, ~$(( ${#JOBS[@]} * 8 )) GPU-hours)"
echo
echo "After they finish, verify the loss fix actually calibrated the head:"
echo "  python paper1/tools/head_calibration.py \\"
echo "    --checkpoint results/seqsyntab/mimic/calib_no_fft/checkpoint.pt \\"
echo "    --out results/eval/head_calibration_calib_no_fft.json"
echo "Compare 'expected_count_ratio' against 16.84 (focal). Success = ~1.0."
wait
