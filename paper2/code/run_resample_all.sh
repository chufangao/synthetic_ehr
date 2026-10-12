#!/usr/bin/env bash
# Review response E1 driver: every selection baseline on every pool that
# exists. Idempotent (resample_baseline.py skips cells whose synth.csv exists),
# so re-run it as more pools land. Usage: bash run_resample_all.sh <dataset>
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/chufan2/miniconda3/envs/longehr/bin/python}
ds=$1
R=../results
run() {  # run <model> <method> <out-variant> <seed> <pool dirs...>
  local m=$1 meth=$2 out=$3 seed=$4; shift 4
  for p in "$@"; do [ -f "$R/$m/$ds/$p/synth.csv" ] || { echo "[skip] $m/$ds $out s$seed: pool $p missing"; return; }; done
  [ -f "$R/$m/$ds/calib__s0/bias.json" ] || { echo "[skip] $m/$ds: no calib__s0/bias.json"; return; }
  $PY -u resample_baseline.py --model $m --dataset $ds --method $meth --pool "$@" \
      --out-variant $out --seed $seed 2>&1 | grep -v -i warning | grep '^\[' 
}
for m in halo gpt2 promptehr corgan medgan; do
  for s in 0 1 2; do
    for meth in rake reject thin; do run $m $meth ${meth}_p6000 $s vanilla__s$s; done
  done
  # 30k reference pool (cheap models), three resampling seeds on one pool.
  # MedGAN is skipped at 30k: its saturated decoder gives ESS ~0 already at 6k and the
  # 9k-code x 30k-patient raking takes hours per seed for a foregone conclusion.
  [ "$m" = medgan ] && continue
  # HALO's vanilla_pool__s10 is a true 30k pool only on eICU (on the MIMIC vocabularies the
  # HALO pools are 6k per seed and are concatenated below), so skip HALO here off eICU.
  if [ "$m" = halo ] && [ "$ds" != eicu ]; then continue; fi
  for s in 0 1 2; do
    for meth in rake reject; do run $m $meth ${meth}_p30000 $s vanilla_pool__s10; done
  done
done
# softmax models: untruncated pools (the only softmax pools with tail support)
for m in gpt2 promptehr; do
  for s in 0 1 2; do
    for meth in rake reject thin; do run $m $meth ${meth}_notrunc_p6000 $s vanilla_notrunc__s0; done
    for meth in rake reject; do run $m $meth ${meth}_notrunc_p30000 $s vanilla_notrunc_pool__s10; done
  done
done
# HALO: concatenated pools (18k from the evaluated seeds; 36k once the s10-12 draws land)
for s in 0 1 2; do
  for meth in rake reject; do
    run halo $meth ${meth}_p18000 $s vanilla__s0 vanilla__s1 vanilla__s2
    [ "$ds" = eicu ] || run halo $meth ${meth}_p30000 $s vanilla__s0 vanilla__s1 vanilla__s2 vanilla_pool__s10 vanilla_pool__s11
    run halo $meth ${meth}_p36000 $s vanilla__s0 vanilla__s1 vanilla__s2 vanilla_pool__s10 vanilla_pool__s11 vanilla_pool__s12
  done
done
echo "[resample_all $ds] done"
