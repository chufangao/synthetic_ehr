#!/usr/bin/env bash
# Fan the ML4H benchmark out over GPUs. Usage:
#   bash launch_all.sh p0            # MIMIC-III x 5 + MIMIC-IV x 4 trainings
#   bash launch_all.sh p1            # PromptEHR x mimic_iv, eICU x 5
#   GPUS="4 5 6 7" bash launch_all.sh p0   # restrict to specific GPUs
#
# Each job runs train -> calibrate -> generate -> eval for one (model,dataset)
# cell on one GPU, logging to paper2_old/results/logs/. PromptEHR jobs are
# placed first (they dominate wall-clock).
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
SEEDS=${SEEDS:-"0 1 2"}
LOGDIR=../results/logs
mkdir -p "$LOGDIR"

phase=${1:-p0}
case "$phase" in
  smoke) JOBS=("medgan mimic" "gpt2 mimic");;
  p0)    JOBS=("promptehr mimic" "halo mimic" "gpt2 mimic" "medgan mimic" "corgan mimic"
               "halo mimic_iv" "gpt2 mimic_iv" "medgan mimic_iv" "corgan mimic_iv");;
  p1)    JOBS=("promptehr mimic_iv" "promptehr eicu" "halo eicu" "gpt2 eicu"
               "medgan eicu" "corgan eicu");;
  *) echo "unknown phase $phase"; exit 1;;
esac

i=0
pids=()
for job in "${JOBS[@]}"; do
  set -- $job
  model=$1; dataset=$2
  gpu=${GPUS[$((i % ${#GPUS[@]}))]}
  log="$LOGDIR/${model}_${dataset}.log"
  extra=""
  [ "$phase" = smoke ] && extra="--smoke"
  echo "[launch] $model/$dataset on GPU $gpu -> $log"
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY run_ml4h_bench.py \
      --model "$model" --dataset "$dataset" --stage all \
      --variants vanilla calib --seeds $SEEDS --device cuda $extra \
      > "$log" 2>&1 &
  pids+=($!)
  i=$((i + 1))
done
echo "launched ${#pids[@]} jobs: ${pids[*]}"
echo "watch: tail -f $LOGDIR/*.log"
