#!/usr/bin/env bash
# R1 fix rerun (review_response_plan.md R1 / review W1): calib_guidance_probe.py:210
# previously drew the CALIBRATED deliverable without gen_temp/gen_topk, so every
# temp-0.7 experiment scored a calibrated arm decoded at temp 1.0. After the fix,
# re-run ALL temp-0.7 probes. Vanilla/static cells are re-generated identically
# (same seeds) and act as a regression check; only the calibrated cells change.
# The t07* JSONs below are overwritten in place by this rerun (no pre-fix copy survives);
# the a3 job's pre-fix outputs used different names and are kept in paper2/old2/.
#
# 27 jobs on a flock work-queue over the GPUs given in $GPUS (default "4 5 6 7"):
#   C=4  t07van/t07dpo       seeds 0-4  (tab:dpocalib)
#   C=8  t07van_c8/t07dpo_c8 seeds 0-4  (tab:dpocalib)
#   C=4  t07dpo_s500/s3000   seeds 0-2  (tab:dpostrength)
#   a3under_t07 5-seed single job       (§4.6 manufactured under-emission, rounds=5)
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
WK5="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt"
DPO="results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt"
S500="results/mdlm_ehr/mimic/dpo_tuned_s500/checkpoint.pt"
S3000="results/mdlm_ehr/mimic/dpo_tuned_s3000/checkpoint.pt"
for ck in "$WK5" "$DPO" "$S500" "$S3000"; do [ -f "$ck" ] || { echo "ABORT missing $ck"; exit 1; }; done
GPUS=(${GPUS:-4 5 6 7})
LOGDIR="${LOGDIR:-/tmp/r1fix_logs}"; mkdir -p "$LOGDIR"

# each line: ckpt|prefix|clamp|rounds|seeds|outfile   (a3 5-seed job first: longest)
JOBS=(
  "$WK5|a3under_t07|4|5|0 1 2 3 4|paper2/figures/a3_upcalib_t07.json"
  "$WK5|t07van|4|6|0|paper2/figures/t07_t07van_s0.json"
  "$WK5|t07van|4|6|1|paper2/figures/t07_t07van_s1.json"
  "$WK5|t07van|4|6|2|paper2/figures/t07_t07van_s2.json"
  "$WK5|t07van|4|6|3|paper2/figures/t07_t07van_s3.json"
  "$WK5|t07van|4|6|4|paper2/figures/t07_t07van_s4.json"
  "$DPO|t07dpo|4|6|0|paper2/figures/t07_t07dpo_s0.json"
  "$DPO|t07dpo|4|6|1|paper2/figures/t07_t07dpo_s1.json"
  "$DPO|t07dpo|4|6|2|paper2/figures/t07_t07dpo_s2.json"
  "$DPO|t07dpo|4|6|3|paper2/figures/t07_t07dpo_s3.json"
  "$DPO|t07dpo|4|6|4|paper2/figures/t07_t07dpo_s4.json"
  "$WK5|t07van_c8|8|6|0|paper2/figures/t07van_c8_s0.json"
  "$WK5|t07van_c8|8|6|1|paper2/figures/t07van_c8_s1.json"
  "$WK5|t07van_c8|8|6|2|paper2/figures/t07van_c8_s2.json"
  "$WK5|t07van_c8|8|6|3|paper2/figures/t07van_c8_s3.json"
  "$WK5|t07van_c8|8|6|4|paper2/figures/t07van_c8_s4.json"
  "$DPO|t07dpo_c8|8|6|0|paper2/figures/t07dpo_c8_s0.json"
  "$DPO|t07dpo_c8|8|6|1|paper2/figures/t07dpo_c8_s1.json"
  "$DPO|t07dpo_c8|8|6|2|paper2/figures/t07dpo_c8_s2.json"
  "$DPO|t07dpo_c8|8|6|3|paper2/figures/t07dpo_c8_s3.json"
  "$DPO|t07dpo_c8|8|6|4|paper2/figures/t07dpo_c8_s4.json"
  "$S500|t07dpo_s500|4|6|0|paper2/figures/t07dpo_s500_s0.json"
  "$S500|t07dpo_s500|4|6|1|paper2/figures/t07dpo_s500_s1.json"
  "$S500|t07dpo_s500|4|6|2|paper2/figures/t07dpo_s500_s2.json"
  "$S3000|t07dpo_s3000|4|6|0|paper2/figures/t07dpo_s3000_s0.json"
  "$S3000|t07dpo_s3000|4|6|1|paper2/figures/t07dpo_s3000_s1.json"
  "$S3000|t07dpo_s3000|4|6|2|paper2/figures/t07dpo_s3000_s2.json"
)
printf '%s\n' "${JOBS[@]}" > "$LOGDIR/jobs.txt"
echo 0 > "$LOGDIR/next"; : > "$LOGDIR/fail"; : > "$LOGDIR/done"

run_one () {  # gpu jobline
  local gpu="$1"; IFS='|' read -r ckpt prefix clamp rounds seeds outfile <<< "$2"
  local tag; tag="$(basename "$outfile" .json)"
  echo "[gpu$gpu] START $tag (clamp=$clamp rounds=$rounds seeds=$seeds) $(date -Iseconds)"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u paper2/figures/calib_guidance_probe.py \
    --gpu 0 --dataset mimic --ckpt "$ckpt" \
    --n-seq 6000 --batch 256 --n-cal 2000 --rounds "$rounds" --eta 0.7 \
    --clamp "$clamp" --gammas 0.2 --gen-temp 0.7 --seeds $seeds \
    --save-synth-dir results/mdlm_ehr/mimic --save-prefix "$prefix" \
    --out "$outfile" > "$LOGDIR/$tag.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "$tag" >> "$LOGDIR/done"; echo "[gpu$gpu] DONE  $tag $(date -Iseconds)"
  else echo "$tag rc=$rc" >> "$LOGDIR/fail"; echo "[gpu$gpu] FAIL  $tag rc=$rc $(date -Iseconds)"; fi
}

worker () {
  local gpu="$1"
  while :; do
    local i
    i=$(flock "$LOGDIR/next.lock" bash -c "i=\$(cat '$LOGDIR/next'); echo \$((i+1)) > '$LOGDIR/next'; echo \$i")
    [ "$i" -ge "${#JOBS[@]}" ] && break
    run_one "$gpu" "${JOBS[$i]}"
  done
}

touch "$LOGDIR/next.lock"
pids=()
for g in "${GPUS[@]}"; do worker "$g" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
nd=$(wc -l < "$LOGDIR/done"); nf=$(wc -l < "$LOGDIR/fail")
echo "[r1fix] ALL DONE done=$nd fail=$nf $(date -Iseconds)"
[ "$nf" -eq 0 ]
