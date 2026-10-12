#!/usr/bin/env bash
# Review response: score the decoding-sweep cells once run_sweep.sh has finished
# (prevalence metrics, tail mass, balanced discriminator), then refresh the
# MIMIC-IV summary/table/figures.
set -u
cd "$(dirname "$0")"
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
until grep -qE '^\[sweep\] promptehr[/ ]mimic_iv done' ../results/logs/sweep.log; do sleep 120; done
echo "[finish-sweep] sweep generation complete $(date)"
for ds in mimic mimic_iv; do
  $PY -u prevalence_only.py --dataset $ds
  $PY -u tail_mass.py --dataset $ds
  vars=$(ls -d ../results/*/$ds/*_sweep_*__s0 | xargs -n1 basename | sort -u | tr '\n' ' ')
  CUDA_VISIBLE_DEVICES=7 $PY -u disc_rerun.py --dataset $ds --variants $vars
  $PY response_summary.py --dataset $ds > /dev/null
  $PY make_response_table.py --dataset $ds > /dev/null
  $PY make_response_figs.py --dataset $ds
done
echo "[finish-sweep] done $(date)"
