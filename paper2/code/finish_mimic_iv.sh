#!/usr/bin/env bash
# Review response: MIMIC-IV finishing pipeline. Waits for the last HALO pool
# draw and the running resampling pass, then runs the HALO 36k selection
# baselines and every post-hoc scorer on the new cells.
set -u
cd "$(dirname "$0")"
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
until [ -f ../results/halo/mimic_iv/vanilla_pool__s11/status.json ]; do sleep 60; done
echo "[finish] HALO MIMIC-IV pools complete $(date)"
while pgrep -f 'resample_baseline.py --model [a-z]* --dataset mimic_iv' > /dev/null; do sleep 60; done
echo "[finish] resampling pass 2 ended $(date); starting pass 3"
bash run_resample_all.sh mimic_iv
echo "[finish] pass 3 done $(date)"
$PY -u prevalence_only.py --dataset mimic_iv
$PY -u tail_mass.py --dataset mimic_iv
$PY -u joint_metrics.py --dataset mimic_iv
CUDA_VISIBLE_DEVICES=6 $PY -u disc_rerun.py --dataset mimic_iv
$PY response_summary.py --dataset mimic_iv > /dev/null
$PY make_response_table.py --dataset mimic_iv > /dev/null
$PY make_response_figs.py --dataset mimic_iv
echo "[finish] MIMIC-IV pipeline complete $(date)"
