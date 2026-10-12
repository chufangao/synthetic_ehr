#!/usr/bin/env bash
# Review response (7L3i): Bernoulli-only GAN baseline, bias zero, Bernoulli decoding
# (variant vanilla_bern) for CorGAN and MedGAN, three seeds, then the full scoring
# stack. Usage: bash run_bern.sh <dataset> <gpu>
set -u
ds=$1; gpu=$2
source /home/chufan2/miniconda3/etc/profile.d/conda.sh
conda activate longehr
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
run() { echo "=== [$(date '+%F %T')] $*"; "$@" || echo "!!! FAILED (continuing): $*"; }
for m in corgan medgan; do
  run python run_ml4h_bench.py --model $m --dataset $ds --stage generate --variants vanilla_bern --seeds 0 1 2
done
for m in corgan medgan; do
  run python run_ml4h_bench.py --model $m --dataset $ds --stage eval --variants vanilla_bern --seeds 0 1 2
done
run python disc_rerun.py --dataset $ds --models corgan medgan --variants vanilla_bern__s0 vanilla_bern__s1 vanilla_bern__s2
run python joint_metrics.py --dataset $ds --models corgan medgan --variants vanilla_bern__s0 vanilla_bern__s1 vanilla_bern__s2
run python tail_mass.py --dataset $ds
echo "=== [$(date '+%F %T')] bern $ds DONE"
