#!/usr/bin/env bash
# Score every review-response cell (rake_*/reject_*/thin_*/..._sweep_...) that has
# no metrics.json yet, with the paper's eval_lib (full metric stack, no bot-pct
# re-evals). Usage: bash run_eval_new.sh <dataset> <shard> <num_shards>
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/chufan2/miniconda3/envs/longehr/bin/python}
ds=$1; shard=${2:-0}; nsh=${3:-1}; seedre=${4:-.}; subset=${5:-all}
R=../results
vars=$(ls -d $R/*/$ds/*/ 2>/dev/null | xargs -n1 basename | grep -E '^(rake|reject|thin)_|_sweep_' | grep -E "$seedre" | sort -u)
[ -z "$vars" ] && { echo "[eval_new $ds] nothing to score"; exit 0; }
echo "[eval_new $ds] $(echo "$vars" | wc -l) variant names, shard $shard/$nsh"
$PY -u eval_lib.py --data-dir ../../data --results-dir $R --eval-out $R/eval --images-dir ../images \
    --datasets $ds --variants $vars --device cuda --shard $shard --num-shards $nsh --metrics-subset $subset
