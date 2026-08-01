#!/usr/bin/env bash
# paper1 revision, R14: the multi-seed replication the submitted "±" claimed.
#
# The submitted tables carried error bars and a checklist answer asserting
# "standard deviations over n >= 3 seeds". No such protocol existed: results
# were written to results/<model>/<dataset>/<variant>/ with no seed level, so
# a second seed would have overwritten the first, and every EHR config.json on
# disk records "random_state": 0. This script produces the missing replicates.
#
# Seed 0 already exists on disk (and, for the fix_* cells, is being produced by
# launch_wave1.sh right now), so this launches seeds 1 and 2 only. With
# --seed-in-path each run lands in
#     results/seqsyntab/mimic/<variant>__s<N>/
# leaving the seed-0 directories completely untouched. Without that flag
# run_benchmark.py now refuses to start at a non-zero seed.
#
# ---------------------------------------------------------------------------
# GPU-HOUR COST  (measured, from results/seqsyntab/mimic/*/status.json:
#                 no_fft 26,824 s = 7.45 h, ar_mh 28,305 s = 7.86 h;
#                 take ~7.5 h per MIMIC SeqSynTab run)
#
#   default set: 4 variants x 2 seeds =  8 runs = ~60 GPU-h  (~7.5 h wall on 8 GPUs)
#   AR block:    5 variants x 2 seeds = 10 runs = ~75 GPU-h  (~15 h wall on 8 GPUs)
#   full MIMIC:  13 variants x 2 seeds = 26 runs = ~195 GPU-h (~25 h wall on 8 GPUs)
#   + Synthea:   13 variants x 2 seeds = 26 runs = ~50 GPU-h  (Synthea runs are
#                ~1.9 h each; ~25 GPU-h/seed per paper1/revision_notes/
#                traceability_audit.md)
#
# Three seeds total (0,1,2) is the minimum for a sample standard deviation, and
# it is what the default set buys. It is NOT enough for a paired hypothesis
# test: with n=3 the smallest attainable two-sided p from any paired
# randomisation test is 2/2^3 = 0.25. paper1/tools/aggregate_seeds.py reports
# that as `min_attainable_p` / `powered=False`; quote the paired mean
# difference with its bootstrap CI, not a p-value. n >= 6 seeds would be
# needed for p <= 0.05 — ~390 GPU-h for the full MIMIC table.
# ---------------------------------------------------------------------------
#
# Usage:
#   bash paper1/scripts/launch_seeds.sh                       # default variants
#   bash paper1/scripts/launch_seeds.sh ar_mh fix_no_fft       # explicit list
#   SEEDS="1 2 3" DATASET=synthea_covid_10k bash paper1/scripts/launch_seeds.sh
#
# Logs to logs/seeds_<variant>_s<seed>_<stamp>_gpu<N>.log.
set -u
cd /home/chufan2/github/synthetic_ehr

DATASET="${DATASET:-mimic}"
MODEL="${MODEL:-seqsyntab}"
SEEDS="${SEEDS:-1 2}"
NGPU="${NGPU:-8}"

# Default = the four cells that carry the headline focal-vs-AR claim, using the
# *competent* focal comparators from wave 1 (the shipped focal variants decode
# at sigmoid>0.5 and emit 72-100% empty visits, so their spread is not a
# meaningful error bar for the claim). Both matched pairs: EDM and FM.
DEFAULT_VARIANTS=(ar_mh fix_no_fft ar_mh_fm fix_flow_matching)
if [ "$#" -gt 0 ]; then
  VARIANTS=("$@")
else
  VARIANTS=("${DEFAULT_VARIANTS[@]}")
fi

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs

# Build the (variant, seed) job list.
JOBS=()
for seed in $SEEDS; do
  for variant in "${VARIANTS[@]}"; do
    JOBS+=("${variant}:${seed}")
  done
done

echo "model=${MODEL} dataset=${DATASET}"
echo "variants: ${VARIANTS[*]}"
echo "seeds:    ${SEEDS}"
echo "${#JOBS[@]} runs over ${NGPU} GPUs  (~7.5 h each => ~$(( ${#JOBS[@]} * 75 / 10 )) GPU-h)"
echo

# Round-robin the jobs onto GPUs, then run each GPU's queue SEQUENTIALLY so
# more jobs than GPUs is safe (one training process per GPU at a time).
for gpu in $(seq 0 $((NGPU - 1))); do
  queue=()
  i=0
  for job in "${JOBS[@]}"; do
    if [ $((i % NGPU)) -eq "$gpu" ]; then queue+=("$job"); fi
    i=$((i + 1))
  done
  [ ${#queue[@]} -eq 0 ] && continue

  (
    for job in "${queue[@]}"; do
      variant="${job%%:*}"
      seed="${job##*:}"
      log="logs/seeds_${variant}_s${seed}_${STAMP}_gpu${gpu}.log"
      echo "launch ${variant} seed=${seed} -> gpu ${gpu}  (${log})"
      CUDA_VISIBLE_DEVICES="${gpu}" conda run -n longehr --no-capture-output \
        python -u src/run_benchmark.py \
          --data-dir data --results-dir results \
          --device cuda --seed "${seed}" --seed-in-path --skip-existing \
          --models "${MODEL}" --datasets "${DATASET}" \
          --variants "${variant}" \
        > "${log}" 2>&1
    done
  ) &
  sleep 5
done

echo "all ${#JOBS[@]} runs queued at ${STAMP} across ${NGPU} GPUs"
wait
echo
echo "next:"
echo "  conda run -n longehr python src/eval.py --data-dir data --results-dir results \\"
echo "      --datasets ${DATASET} --models ${MODEL}"
echo "  conda run -n longehr python paper1/tools/aggregate_seeds.py --datasets ${DATASET}"
echo "  conda run -n longehr python paper1/scripts/update_paper_tables.py"
