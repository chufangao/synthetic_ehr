#!/usr/bin/env bash
# Review response (2026-10-06), E1: reference-decoding POOLS for the post-hoc
# resampling baselines. Each HALO MIMIC seed is one 6k draw on its own GPU
# (4.7 h / 1.8 h per 6k on MIMIC-III / MIMIC-IV); the pools are concatenated
# by resample_baseline.py. Cheap models draw 30k in one go, sequentially on
# one GPU (pool_cheap_queue.sh). Seeds 10+ keep the pools independent of the
# evaluated vanilla__s{0,1,2} samples.
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/chufan2/miniconda3/envs/longehr/bin/python}
LOGDIR=../results/logs; mkdir -p "$LOGDIR"
gpu=0
for seed in 10 11 12; do
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY run_ml4h_bench.py --model halo --dataset mimic \
      --stage generate --variants vanilla_pool --seeds $seed --device cuda \
      > "$LOGDIR/pool_halo_mimic_s$seed.log" 2>&1 &
  echo "[launch] halo/mimic vanilla_pool s$seed on GPU $gpu (pid $!)"; gpu=$((gpu+1))
done
for seed in 10 11; do
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY run_ml4h_bench.py --model halo --dataset mimic_iv \
      --stage generate --variants vanilla_pool --seeds $seed --device cuda \
      > "$LOGDIR/pool_halo_mimic_iv_s$seed.log" 2>&1 &
  echo "[launch] halo/mimic_iv vanilla_pool s$seed on GPU $gpu (pid $!)"; gpu=$((gpu+1))
done
CUDA_VISIBLE_DEVICES=$gpu nohup bash pool_cheap_queue.sh > "$LOGDIR/pool_cheap.log" 2>&1 &
echo "[launch] cheap pool queue on GPU $gpu (pid $!)"
