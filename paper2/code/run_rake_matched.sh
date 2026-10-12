#!/usr/bin/env bash
# Matched-draw-budget check (Andy, 2026-10-08): strong (IPF, capped) raking on a pool of
# exactly the calibration budget, 5*n_cal + n_gen = 16,000 on MIMIC-III/IV, 26,000 on
# eICU. Pool = the seed's own reference cell (6k) + the first records of the 30k pool.
# Archived-only (not in the response). Usage: bash run_rake_matched.sh <dataset> <gpu>
set -u
ds=$1; gpu=$2
source /home/chufan2/miniconda3/etc/profile.d/conda.sh
conda activate longehr
cd "$(dirname "$0")"
R=../results
budget=16000; [ "$ds" = eicu ] && budget=26000
run() { echo "=== [$(date '+%F %T')] $*"; "$@" || echo "!!! FAILED (continuing): $*"; }
for m in halo gpt2 promptehr corgan medgan; do
  # MedGAN on the MIMIC vocabularies: raking collapses at 6k already (ESS ~0, 24 to 42
  # distinct records) and the 9k-code IPF takes hours per seed; skipped as in the archive.
  if [ "$m" = medgan ] && [ "$ds" != eicu ]; then continue; fi
  for s in 0 1 2; do
    if [ "$m" = halo ] && [ "$ds" != eicu ]; then pools="vanilla__s$s vanilla_pool__s10 vanilla_pool__s11"
    else pools="vanilla__s$s vanilla_pool__s10"; fi
    run python resample_baseline.py --model $m --dataset $ds --method rake --weights rake \
        --pool $pools --max-pool $budget --out-variant rake_p$budget --seed $s
  done
done
if [ "$ds" != eicu ]; then
  for m in gpt2 promptehr; do for s in 0 1 2; do
    run python resample_baseline.py --model $m --dataset $ds --method rake --weights rake \
        --pool vanilla_notrunc__s0 vanilla_notrunc_pool__s10 --max-pool $budget \
        --out-variant rake_notrunc_p$budget --seed $s
  done; done
fi
# Shared analysis files (tail_mass_<ds>.csv, joint_<ds>.csv): wait for the Bernoulli
# pipeline on this dataset to finish before scoring.
until grep -q "bern $ds DONE" $R/logs/bern_$ds.log 2>/dev/null; do sleep 60; done
vars=$(ls -d $R/*/$ds/rake_p${budget}__s? $R/*/$ds/rake_notrunc_p${budget}__s? 2>/dev/null | xargs -n1 basename | sort -u | tr '\n' ' ')
echo "=== scoring variants: $vars"
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
run python prevalence_only.py --dataset $ds --variants $vars
run python tail_mass.py --dataset $ds
run python disc_rerun.py --dataset $ds --variants $vars
run python joint_metrics.py --dataset $ds --variants $vars
run python response_summary.py --dataset $ds
echo "=== [$(date '+%F %T')] rake-matched $ds DONE"
