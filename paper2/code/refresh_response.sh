#!/usr/bin/env bash
# Re-join every score into the response tables/figures and rebuild the companion
# PDF. Safe to run at any time; run it once the background pipelines
# (finish_mimic_iv.sh, finish_sweep.sh, run_eval_new.sh shards) have finished.
set -u
cd "$(dirname "$0")"
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
for ds in mimic mimic_iv eicu; do
  $PY response_summary.py --dataset $ds > /dev/null && $PY make_response_table.py --dataset $ds > /dev/null
  $PY make_response_figs.py --dataset $ds 2>&1 | grep -v -i warning
done
bash ../response/build.sh mimic
echo "pending cells without any prevalence metrics:"
for ds in mimic mimic_iv eicu; do
  for d in $(ls -d ../results/*/$ds/*/ | grep -E '(rake|reject|thin|imp|rej)_|_sweep_'); do
    m=$(basename $(dirname $(dirname $d))); v=$(basename $d)
    [ -f ../results/eval/$m/$ds/$v/metrics.json ] || [ -f ../results/eval/$m/$ds/$v/prev_metrics.json ] || echo "  $m/$ds/$v"
  done
done
