#!/usr/bin/env bash
# Same body as finish_sweep.sh, without the wait (sweep generation already done).
set -u
cd "$(dirname "$0")"
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
echo "[finish-sweep] start $(date)"
for ds in mimic mimic_iv; do
  $PY -u prevalence_only.py --dataset $ds
  $PY -u tail_mass.py --dataset $ds
  vars=$(ls -d ../results/*/$ds/*_sweep_*__s0 | xargs -n1 basename | sort -u | tr '\n' ' ')
  CUDA_VISIBLE_DEVICES=7 $PY -u disc_rerun.py --dataset $ds --variants $vars
done
bash refresh_response.sh
echo "[finish-sweep] done $(date)"
