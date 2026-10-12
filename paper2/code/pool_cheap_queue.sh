#!/usr/bin/env bash
# Sequential 30k reference pools for the fast generators (seconds to minutes
# each). Untruncated softmax pools first: they are the only softmax pools
# with tail support, so they are where the resampling baseline is strongest.
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/chufan2/miniconda3/envs/longehr/bin/python}
run() { echo "[queue] $*"; $PY run_ml4h_bench.py "$@" --stage generate --seeds 10 --n-gen 30000 --device cuda; }
for ds in mimic mimic_iv; do
  for m in gpt2 promptehr; do run --model $m --dataset $ds --variants vanilla_notrunc_pool; done
done
for ds in mimic mimic_iv eicu; do
  for m in gpt2 promptehr corgan medgan; do run --model $m --dataset $ds --variants vanilla_pool; done
done
run --model halo --dataset eicu --variants vanilla_pool
echo "[queue] done"
