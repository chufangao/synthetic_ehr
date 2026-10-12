#!/usr/bin/env bash
# End-to-end regeneration of every ML4H result from data/ to the paper's
# tables and figures, touching only paper2_old/ + data/ (read-only) + the
# PyHealth editable install.
#
#   conda activate longehr
#   bash paper2_old/reproduce.sh            # full benchmark (hundreds of GPU-h)
#   bash paper2_old/reproduce.sh --smoke    # tiny end-to-end wiring check
set -eu
cd "$(dirname "$0")/code"

SMOKE=""
if [ "${1:-}" = "--smoke" ]; then SMOKE="--smoke"; fi

MODELS="medgan corgan gpt2 halo promptehr"
DATASETS="mimic mimic_iv eicu"
SEEDS="0 1 2"

# --- main matrix: 5 models x 3 datasets x {vanilla, calib} x 3 seeds --------
for ds in $DATASETS; do
  for m in $MODELS; do
    if [ "$m" = "halo" ] && [ "$ds" = "mimic_iv" ]; then
      # Cell cut (results/halo/mimic_iv/CELL_CUT.md): reference sampler needs
      # ~12h / 2,000 patients at the 9,155-code vocabulary.
      continue
    fi
    python run_ml4h_bench.py --model "$m" --dataset "$ds" --stage all \
        --variants vanilla calib --seeds $SEEDS $SMOKE
  done
done

# --- step-schedule ablation: GPT-2/MIMIC-III damped eta/sqrt(k+1) -----------
python run_ml4h_bench.py --model gpt2 --dataset mimic --stage all \
    --variants calib_sqrt --step-schedule sqrt --seeds $SEEDS $SMOKE

# --- GAN decode diagnostic (threshold vs Bernoulli), MIMIC-III only ---------
for m in medgan corgan; do
  python run_ml4h_bench.py --model "$m" --dataset mimic --stage generate \
      --variants vanilla_bern --seeds $SEEDS $SMOKE
  python run_ml4h_bench.py --model "$m" --dataset mimic --stage eval \
      --variants vanilla vanilla_bern calib --seeds $SEEDS $SMOKE
done

# --- controller ablations (appendix "Controller Ablations"), seed 0 ---------
# Sub-floor handling: naive per-code ("off") and freeze, vs the pooled default.
for sf in off freeze; do
  for st in calibrate generate eval; do
    python run_ml4h_bench.py --model promptehr --dataset mimic --stage $st \
        --variants "calib_$sf" --subfloor "$sf" --seeds 0 $SMOKE
  done
done
# Label-token masking (LBL_DEATH excluded from the calibration target).
for m in gpt2 promptehr; do
  for st in calibrate generate eval; do
    python run_ml4h_bench.py --model "$m" --dataset mimic --stage $st \
        --variants calib_masklbl --mask-label --seeds 0 $SMOKE
  done
done
# Decoding probe: reference sampling with top-k/top-p truncation disabled.
for m in gpt2 promptehr; do
  for st in generate eval; do
    python run_ml4h_bench.py --model "$m" --dataset mimic --stage $st \
        --variants vanilla_notrunc --seeds 0 $SMOKE
  done
done

# --- analysis + paper artifacts (no hand-typed numbers, no hand-drawn data) -
for ds in $DATASETS; do
  python tail_mass.py --dataset "$ds"
done
python make_tables.py $SMOKE    # -> results/tables/{main,tail}_*.tex
python make_supp.py             # -> results/tables/{ablation,death,seeds}*.tex
python make_figs.py             # -> latex/figures/*.pdf
python sync_tables.py           # re-paste results/tables/ into latex/main.tex
