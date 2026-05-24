#!/usr/bin/env bash
# Fan-out launcher: run ./run.sh as N shards in parallel, one shard per GPU.
# Extra flags after the script name are forwarded to every shard, e.g.:
#   ./run_parallel.sh --models tvae ddpm --iter 50
set -euo pipefail
cd "$(dirname "$0")"

GPUS=(0 1 2 4 5 7)            # CUDA_VISIBLE_DEVICES values, one per shard
N=${#GPUS[@]}

LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)

pids=()
for i in "${!GPUS[@]}"; do
    gpu="${GPUS[$i]}"
    log="$LOG_DIR/run_${STAMP}_shard${i}_gpu${gpu}.log"
    echo "Launching shard $i on GPU $gpu -> $log"
    CUDA_VISIBLE_DEVICES="$gpu" \
        ./run.sh --shard "$i" --num-shards "$N" "$@" \
        > "$log" 2>&1 &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
done
exit "$fail"
