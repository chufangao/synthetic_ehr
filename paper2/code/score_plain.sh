#!/usr/bin/env bash
# Score the literal selection baselines (imp_*/rej_*) once run_resample_plain.sh has
# finished on all datasets, then refresh tables/figures/PDF.
set -u
cd "$(dirname "$0")"
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
until grep -q 'resample_plain ALL\] done' ../results/logs/resample_plain.log; do sleep 30; done
echo "[score-plain] start $(date)"
for ds in mimic mimic_iv eicu; do
  vars=$(ls -d ../results/*/$ds/imp_*__s0 ../results/*/$ds/rej_*__s0 2>/dev/null | xargs -n1 basename | sort -u | tr '\n' ' ')
  echo "[score-plain] $ds variants: $vars"
  $PY -u prevalence_only.py --dataset $ds
  $PY -u tail_mass.py --dataset $ds > ../results/logs/tail_mass_${ds}_plain.log 2>&1
  CUDA_VISIBLE_DEVICES=7 $PY -u disc_rerun.py --dataset $ds --variants $vars
  $PY -u joint_metrics.py --dataset $ds --variants $vars 2>&1 | grep -v -i warning | tail -3
done
bash refresh_response.sh
echo "[score-plain] done $(date)"
