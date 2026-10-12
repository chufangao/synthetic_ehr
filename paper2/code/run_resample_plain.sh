#!/usr/bin/env bash
# Review response, literal baseline: one-shot importance resampling (imp_p<P>) and
# rejection sampling (rej_p<P>) with plain density-ratio weights on the generator's
# own reference-decoded samples. No IPF, no cap, no untruncated pools, no thinning.
# Idempotent. Usage: bash run_resample_plain.sh <dataset>
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/chufan2/miniconda3/envs/longehr/bin/python}
ds=$1
R=../results
run() {  # run <model> <method> <out-variant> <seed> <pool dirs...>
  local m=$1 meth=$2 out=$3 seed=$4; shift 4
  for p in "$@"; do [ -f "$R/$m/$ds/$p/synth.csv" ] || { echo "[skip] $m/$ds $out s$seed: pool $p missing"; return; }; done
  [ -f "$R/$m/$ds/calib__s0/bias.json" ] || { echo "[skip] $m/$ds: no calib__s0/bias.json"; return; }
  $PY -u resample_baseline.py --model $m --dataset $ds --method $meth --weights plain --pool "$@" \
      --out-variant $out --seed $seed 2>&1 | grep -v -i warning | grep -E '^\[|plain weights'
}
for m in halo gpt2 promptehr corgan medgan; do
  for s in 0 1 2; do
    run $m rake imp_p6000 $s vanilla__s$s
    run $m reject rej_p6000 $s vanilla__s$s
  done
  if [ "$m" = halo ] && [ "$ds" != eicu ]; then continue; fi
  for s in 0 1 2; do
    run $m rake imp_p30000 $s vanilla_pool__s10
    run $m reject rej_p30000 $s vanilla_pool__s10
  done
done
for s in 0 1 2; do
  run halo rake imp_p18000 $s vanilla__s0 vanilla__s1 vanilla__s2
  run halo reject rej_p18000 $s vanilla__s0 vanilla__s1 vanilla__s2
  [ "$ds" = eicu ] || run halo rake imp_p30000 $s vanilla__s0 vanilla__s1 vanilla__s2 vanilla_pool__s10 vanilla_pool__s11
  [ "$ds" = eicu ] || run halo reject rej_p30000 $s vanilla__s0 vanilla__s1 vanilla__s2 vanilla_pool__s10 vanilla_pool__s11
  run halo rake imp_p36000 $s vanilla__s0 vanilla__s1 vanilla__s2 vanilla_pool__s10 vanilla_pool__s11 vanilla_pool__s12
  run halo reject rej_p36000 $s vanilla__s0 vanilla__s1 vanilla__s2 vanilla_pool__s10 vanilla_pool__s11 vanilla_pool__s12
done
echo "[resample_plain $ds] done"
