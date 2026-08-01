#!/usr/bin/env bash
# plan5 — DPO-then-calibrate COMPOSITION probe on HALO/MIMIC-III.
# Tests whether the training-free controller adds value ON TOP of a DPO-tuned base,
# and specifically whether DPO restoring support lets calibration exceed the
# calibrate-on-vanilla 0.720. Produces:
#   - DPO-alone   = halo_dpocalib_vanilla_s*   (sampling the DPO base unbiased)
#   - DPO+calib   = halo_dpocalib_calibrated_s* (training-free controller on DPO base)
# Compare vs existing calibrate-on-vanilla (0.720) and DPO-alone RLTF row (0.702).
set -uo pipefail
cd "$(dirname "$0")/../.."
ENV="${CONDA_ENV:-longehr}"
BASE_CKPT="${BASE_CKPT:-results/halo/mimic/baseline/checkpoint_ep4.pt}"
DPO_CKPT="${DPO_CKPT:-results/halo/mimic/dpo_tuned/checkpoint.pt}"

echo "[dpocalib] 1) DPO-tune HALO + save ckpt $(date -Iseconds)"
CUDA_VISIBLE_DEVICES=1 conda run -n "$ENV" --no-capture-output python -u \
  paper2/figures/dpo_baseline.py --gpu 0 --ckpt "$BASE_CKPT" \
  --seeds 0 --n-seq 500 --batch 8 --steps 2000 \
  --save-ckpt "$DPO_CKPT" --out paper2/figures/dpo_tuned_meta.json
[ -f "$DPO_CKPT" ] || { echo "[dpocalib] ABORT: DPO ckpt missing"; exit 1; }

echo "[dpocalib] 2) training-free controller ON TOP of DPO base (seeds 0,1,2 parallel) $(date -Iseconds)"
GPUS=(1 3 5); SEEDS=(0 1 2); pids=()
for k in "${!SEEDS[@]}"; do
  s="${SEEDS[$k]}"; g="${GPUS[$k]}"
  CUDA_VISIBLE_DEVICES="$g" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/halo_calib.py --gpu 0 --dataset mimic --ckpt "$DPO_CKPT" \
    --n-seq 6000 --batch 8 --n-cal 2000 --rounds 5 --eta 0.7 --clamp 4 --gammas 0.2 \
    --seeds "$s" --save-synth-dir results/halo/mimic --save-prefix halo_dpocalib \
    --out "paper2/figures/halo_dpocalib_mimic_s${s}.json" > "/tmp/dpocalib_s${s}.log" 2>&1 &
  pids+=($!)
  echo "  seed $s -> GPU $g (pid $!)"
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[dpocalib] calib done fail=$fail $(date -Iseconds)"
for s in "${SEEDS[@]}"; do
  f="results/halo/mimic/halo_dpocalib_calibrated_s${s}/synth.csv"
  [ -f "$f" ] && echo "  ok $f" || { echo "  MISSING $f"; fail=1; }
done
echo "[dpocalib] DPOCALIB PROBE DONE fail=$fail $(date -Iseconds)"
