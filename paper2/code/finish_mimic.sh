#!/usr/bin/env bash
# MIMIC-III: HALO 30k selection cells (five 6k pools) and their scores.
set -u
cd "$(dirname "$0")"
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
bash run_resample_all.sh mimic
$PY -u prevalence_only.py --dataset mimic
$PY -u tail_mass.py --dataset mimic
$PY -u joint_metrics.py --dataset mimic
CUDA_VISIBLE_DEVICES=5 $PY -u disc_rerun.py --dataset mimic
echo "[finish-mimic] done $(date)"
