#!/usr/bin/env bash
# plan5 — RLTF (Lin et al. 2025) baseline grid on HALO/MIMIC-III.
# Generates 5 seeds of the DPO-Positive fine-tune (one per GPU, parallel), saves
# synth.csv into the canonical cell dirs, then scores them with the IDENTICAL
# harness (src/eval.py + cooccur_eval.py) used for vanilla/static/calibrated/thinned,
# so the RLTF row in tab:halo is byte-comparable.
set -uo pipefail
cd "$(dirname "$0")/../.."
ENV="${CONDA_ENV:-longehr}"
CKPT="${CKPT:-results/halo/mimic/baseline/checkpoint_ep4.pt}"
PREFIX="${PREFIX:-halo_calibrun}"
STEPS="${STEPS:-2000}"
NSEQ="${NSEQ:-6000}"
GPUS=(1 3 5 7 4)
SEEDS=(0 1 2 3 4)

echo "[rltf-grid] launching generation ckpt=$CKPT steps=$STEPS nseq=$NSEQ $(date -Iseconds)"
pids=()
for k in "${!SEEDS[@]}"; do
  s="${SEEDS[$k]}"; g="${GPUS[$k]}"
  CUDA_VISIBLE_DEVICES="$g" conda run -n "$ENV" --no-capture-output python -u \
    paper2/figures/dpo_baseline.py --gpu 0 --ckpt "$CKPT" \
    --seeds "$s" --n-seq "$NSEQ" --batch 8 --steps "$STEPS" \
    --save-synth-dir results/halo/mimic --save-prefix "$PREFIX" \
    --out "paper2/figures/dpo_baseline_mimic_s${s}.json" \
    > "/tmp/rltf_gen_s${s}.log" 2>&1 &
  pids+=($!)
  echo "  seed $s -> GPU $g (pid $!)"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[rltf-grid] generation done fail=$fail $(date -Iseconds)"
for s in "${SEEDS[@]}"; do
  f="results/halo/mimic/${PREFIX}_rltf_s${s}/synth.csv"
  if [ -f "$f" ]; then echo "  ok $f ($(wc -l < "$f") rows)"; else echo "  MISSING $f"; fail=1; fi
done
[ "$fail" -ne 0 ] && { echo "[rltf-grid] ABORT: generation incomplete (see /tmp/rltf_gen_s*.log)"; exit 1; }

echo "[rltf-grid] canonical eval (Disc/PJ/Pearson/R2/util/priv) $(date -Iseconds)"
VARIANTS=(); for s in "${SEEDS[@]}"; do VARIANTS+=("${PREFIX}_rltf_s${s}"); done
CUDA_VISIBLE_DEVICES=1 conda run -n "$ENV" --no-capture-output python -u src/eval.py \
  --data-dir data --results-dir results --eval-out paper2/eval \
  --models halo --datasets mimic --variants "${VARIANTS[@]}" \
  --aggregate-name "halo_rltf_grid_mimic.csv" \
  --metrics-subset all --icd-bottom-pct 1 5 25 --no-skip-existing

echo "[rltf-grid] phi-correlation (joint) $(date -Iseconds)"
conda run -n "$ENV" --no-capture-output python -u paper2/figures/cooccur_eval.py \
  --dataset mimic --results-dir results/halo --prefix "$PREFIX" \
  --methods rltf --seeds "${SEEDS[@]}" \
  --out paper2/figures/cooccur_halo_calibrun_rltf.json

echo "[rltf-grid] ALL DONE $(date -Iseconds)"
