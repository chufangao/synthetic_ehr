#!/usr/bin/env bash
# paper1 revision, GPU wave 3: the R7 CARDINALITY LADDER (the N1 regime map).
#
# WHAT THIS RUNS
#   The matched AR-vs-focal pair at each of the four new ladder rungs built by
#   `paper1/tools/make_cardinality_ladder.py`:
#
#       data/mimic_v32  data/mimic_v128  data/mimic_v512  data/mimic_v2048
#
#   4 rungs x 2 decoder heads = 8 jobs, one per GPU. The fifth rung (full V =
#   6,558) is `data/mimic` and is ALREADY covered: `ar_mh` shipped with the
#   submission and `fix_no_fft` is wave 1. Nothing here retrains it.
#
# WHY `ar_mh` vs `fix_no_fft` AND NOT `baseline`
#   Both of these set use_fft=False, so the pair differs in the decoder head and
#   nothing else. The published `baseline` leaves use_fft=True (run_seqsyntab.py
#   keeps FFT active because MIMIC has a numerical column), so `ar_mh` vs
#   `baseline` swaps TWO factors at once — the exact confound found in the
#   submission (see review_response_plan.md R3). `fix_no_fft` also carries
#   multihot_decode="topk_matched", i.e. the R4 fix for the sigmoid>0.5 decoding
#   bug that made the shipped focal rows 72-100% empty. Using anything else here
#   would rebuild a known-broken low anchor at four new cardinalities.
#
# CHECKPOINTS
#   save_checkpoint=True comes from PER_DATASET_KWARGS[("seqsyntab","mimic_v*")]
#   (merged before the variant overrides), so BOTH arms write checkpoint.pt.
#   That makes later re-decoding (R4-style), the R8b step sweep and any
#   latent-seed diagnostic free — no retraining. Budget ~0.2-1.9 GB/run
#   (231 MB at full V; the rungs are smaller because the V x d_token embedding
#   table and the V-wide output layer shrink with V). CHECK FREE DISK FIRST —
#   the volume was at 84 GB free on 2026-07-26.
#
# GPU-HOUR ESTIMATE — read the caveat, do not quote a point estimate
#   A full-V MIMIC seqsyntab run is ~7.5 h wall (wave 1, measured: ~230-260 s per
#   VAE epoch x 30 epochs ~= 2.1 h, then diff_iter=5000). The ladder rungs should
#   be FASTER, but not proportionally to V, because only part of the cost scales
#   with the vocabulary:
#     - shrinks with V: the V x d_token code-embedding table, the focal head's
#       Linear(256, V) output, the AR head's softmax over V+2 classes, and the
#       AR head's per-visit sequence length (T = max_codes_per_visit + 2, which
#       falls from 41 at full V to ~22 at V=32).
#     - does NOT shrink with V: the 5,000-iteration latent diffusion stage, the
#       transformer backbone, data loading, and the fixed 48,205 rows x 36,653
#       patients that every rung shares by construction.
#   So treat 7.5 h as the per-job UPPER bound and expect the low rungs to land
#   somewhere below it; the honest budget is "one <=7.5 h wall-clock window with
#   all 8 GPUs occupied, i.e. <=60 GPU-hours for the wave." Time the first rung
#   before promising anything sharper.
#
# USAGE
#   All 8 GPUs must be idle. The preflight below refuses to launch onto a busy
#   GPU; override with FORCE=1 only if you are certain.
#
#     bash paper1/scripts/launch_wave3_ladder.sh
#
#   Logs: logs/wave3_<dataset>_<variant>_<stamp>_gpu<N>.log
#
# AFTER IT LANDS — the per-rung ceiling and floor are NOT optional
#   R1 established that phi is not comparable across emission densities, and
#   density falls with V along this ladder by construction (11.82 codes/visit at
#   full V down to 3.68 at V=32). A constant full-V ceiling/floor is therefore
#   the wrong reference at the low rungs, and a gap curve drawn against it can
#   show a "knee" that is really a density gradient. Produce a real-vs-real
#   ceiling and a scrambled-null floor AT EVERY RUNG:
#
#     conda run -n longehr python src/eval.py --results-dir results \
#       --datasets mimic_v32 mimic_v128 mimic_v512 mimic_v2048
#     for V in 32 128 512 2048; do
#       conda run -n longehr python paper1/tools/scrambled_null.py --dataset "mimic_v$V"
#       conda run -n longehr python paper1/tools/cooccur_metrics.py --dataset "mimic_v$V"
#     done      # cooccur_metrics.py has --real-ceilings on by default
#     conda run -n longehr python paper1/scripts/make_regime_map_fig.py
#
#   make_regime_map_fig.py warns loudly if any rung is missing either reference.
set -u
cd /home/chufan2/github/synthetic_ehr

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs

# dataset:variant:gpu — same-V pairs on adjacent GPUs so a rung finishes together
JOBS=(
  "mimic_v32:ar_mh:0"
  "mimic_v32:fix_no_fft:1"
  "mimic_v128:ar_mh:2"
  "mimic_v128:fix_no_fft:3"
  "mimic_v512:ar_mh:4"
  "mimic_v512:fix_no_fft:5"
  "mimic_v2048:ar_mh:6"
  "mimic_v2048:fix_no_fft:7"
)

# --- OPTIONAL capacity control (paper1 R7, NOT part of the primary ladder) ---
# d_token=32 was widened for the ~6.5k vocab and is held fixed at every rung so
# that architecture is constant. A reviewer may ask whether a 32-dim per-code
# token is overparameterised at V=32 and whether that, not V, drives the gap.
# These two jobs answer it: if the V=32 gap is unchanged at d_token=8, input-side
# capacity is not the explanation. Run as a second wave, not alongside.
#   "mimic_v32:ar_mh_dtok8:0"
#   "mimic_v32:fix_no_fft_dtok8:1"

# --- preflight ---------------------------------------------------------------
fail=0
for job in "${JOBS[@]}"; do
  ds="${job%%:*}"
  if [ ! -f "data/${ds}/${ds}.csv" ] || [ ! -f "data/${ds}/test_patient_ids.txt" ]; then
    echo "MISSING rung data/${ds} — run: conda run -n longehr python paper1/tools/make_cardinality_ladder.py"
    fail=1
  fi
done
# The rungs are only comparable if the held-out patients are the same at every
# rung; make_cardinality_ladder.py asserts this at build time, re-assert here.
for job in "${JOBS[@]}"; do
  ds="${job%%:*}"
  if [ -f "data/${ds}/test_patient_ids.txt" ] && \
     ! cmp -s "data/${ds}/test_patient_ids.txt" "data/mimic/test_patient_ids.txt"; then
    echo "SPLIT DRIFT: data/${ds}/test_patient_ids.txt != data/mimic/test_patient_ids.txt"
    fail=1
  fi
done
if [ "${FORCE:-0}" != "1" ]; then
  while read -r idx used; do
    if [ "${used%% *}" -gt 2000 ]; then
      echo "GPU ${idx} is busy (${used} MiB used) — wave 3 must not disturb it."
      fail=1
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ',')
fi
if [ "$fail" -ne 0 ]; then
  echo "preflight FAILED; nothing launched. (FORCE=1 overrides the GPU check only.)"
  exit 1
fi

# --- launch ------------------------------------------------------------------
for job in "${JOBS[@]}"; do
  ds="${job%%:*}"
  rest="${job#*:}"
  variant="${rest%%:*}"
  gpu="${rest##*:}"
  log="logs/wave3_${ds}_${variant}_${STAMP}_gpu${gpu}.log"
  echo "launch ${ds}/${variant} -> gpu ${gpu}  (${log})"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup conda run -n longehr --no-capture-output \
    python -u src/run_benchmark.py \
      --data-dir data --results-dir results \
      --device cuda --seed 0 --skip-existing \
      --models seqsyntab --datasets "${ds}" \
      --variants "${variant}" \
    > "${log}" 2>&1 &
  sleep 5
done

echo "all ${#JOBS[@]} jobs launched at ${STAMP}"
wait
