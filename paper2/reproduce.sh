#!/usr/bin/env bash
# =============================================================================
# paper2/reproduce.sh  —  single entry point for every result in main_neurips.tex
# -----------------------------------------------------------------------------
# A *conductor*: it calls the EXISTING paper2/figures/run_*.sh + aggregators in
# dependency order. It does NOT reimplement any experiment. The per-table source
# of truth is paper2/REPRODUCE.md (this script wraps the exact commands there).
#
#   ./paper2/reproduce.sh [--target paper|ablations|all] [--stage train|generate|eval|aggregate|build|all]
#                         [--smoke] [--gpus 0,1,3,4,5,6,7] [--env longehr]
#                         [--force-train] [--dry-run]
#
# Defaults: --target all --stage all --gpus <all detected> --env longehr.
# Idempotent: every step skips work whose primary output already exists; pass
# --force-train (or delete the output) to recompute. --dry-run prints the ordered
# command list WITHOUT executing (living documentation + a diff target vs REPRODUCE.md).
#
# NOTE on the env: the underlying run_*.sh wrappers activate conda themselves; for
# the direct python steps we call the longehr env python by absolute path, because
# `conda run` mangles the --n* flags (see REPRODUCE.md §tab:priorart).
#
# NOTE on "from scratch": generation/training are opt-in heavy. The reviewer-facing
# path (aggregate -> build, on the artifacts already on disk) is fully reproducible
# and is what the default `--stage aggregate,build` run exercises. The generate/train
# blocks faithfully encode REPRODUCE.md incl. the historical output-name renames the
# hardcoded aggregators expect — verify against a saved checkpoint before trusting.
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"          # paper2/ -> repo root (synthetic_ehr)
cd "$REPO"

# ---- defaults ---------------------------------------------------------------
TARGET=all
STAGE=all
SMOKE=0
DRYRUN=0
FORCE=0
ENV_NAME=longehr
GPUS_CSV=""
REPORT="$REPO/paper2/figures/repro_report.txt"
FAIL=0

# Pinned training recipe (read from results/mdlm_ehr/mimic/<variant>/config.json on 2026-06-21).
# The full recipe (wk5 vs wk4 encoding, freqmask noise) is the variant entry in
# src/run_benchmark.py; n_iter shown here for the record.  wk5=300  wk4(baseline)=100  fm05=100.
HALO_ITER=18
DPO_STEPS=1500

usage() { sed -n '2,33p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# ---- arg parse --------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --target)      TARGET="$2"; shift 2;;
    --stage)       STAGE="$2";  shift 2;;
    --smoke)       SMOKE=1; shift;;
    --gpus)        GPUS_CSV="$2"; shift 2;;
    --env)         ENV_NAME="$2"; shift 2;;
    --force-train|--force) FORCE=1; shift;;
    --dry-run)     DRYRUN=1; shift;;
    -h|--help)     usage 0;;
    *) echo "unknown arg: $1" >&2; usage 1;;
  esac
done

PY="/home/chufan2/miniconda3/envs/${ENV_NAME}/bin/python"
[ -x "$PY" ] || { echo "WARN: $PY not executable; falling back to 'python'"; PY="python"; }

# ---- GPU pool ---------------------------------------------------------------
if [ -z "$GPUS_CSV" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPUS_CSV="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd, -)"
  fi
  [ -z "$GPUS_CSV" ] && GPUS_CSV="0"
fi
IFS=',' read -ra GPU_POOL <<< "$GPUS_CSV"
NG=${#GPU_POOL[@]}
gpu() { echo "${GPU_POOL[$(( $1 % NG ))]}"; }   # gpu <i> -> i-th GPU in the pool

# ---- smoke knobs ------------------------------------------------------------
if [ "$SMOKE" = 1 ]; then
  SEEDS=(0); NSEQ=256
  echo "## SMOKE: 1 seed; direct-python steps use --n-seq 256."
  echo "## (run_*.sh wrappers hardcode n=6000, so they still draw 6000 even in smoke —"
  echo "##  use --stage aggregate,build for a fast artifacts-present check.)"
else
  SEEDS=(0 1 2 3 4); NSEQ=6000
fi
SEEDLIST="${SEEDS[*]}"

# ---- helpers ----------------------------------------------------------------
hr()   { printf '\n========== %s ==========\n' "$*" | tee -a "$REPORT"; }
note() { printf '   # %s\n' "$*"; }

# run "<shell command string>" — echo, then execute (unless --dry-run). Failures
# are counted and reported but do not abort the run (so one missing input does not
# kill the whole report).
run() {
  printf '+ %s\n' "$1"
  [ "$DRYRUN" = 1 ] && return 0
  if ! eval "$1"; then FAIL=$((FAIL+1)); printf '!! FAILED: %s\n' "$1" | tee -a "$REPORT"; fi
}
# like run() but tee stdout/stderr into the report (for aggregator table blocks)
run_tee() {
  printf '+ %s\n' "$1" | tee -a "$REPORT"
  [ "$DRYRUN" = 1 ] && return 0
  eval "$1" 2>&1 | tee -a "$REPORT"
  [ "${PIPESTATUS[0]}" -ne 0 ] && { FAIL=$((FAIL+1)); printf '!! FAILED: %s\n' "$1" | tee -a "$REPORT"; }
  return 0
}
# gen <sentinel-output> "<command>" — skip when sentinel exists unless --force.
gen() {
  local out="$1"; shift
  if [ "$FORCE" = 0 ] && [ -e "$out" ]; then note "skip (have $(basename "$out"))"; return 0; fi
  run "$1"
}
want() { case ",$1," in *",$2,"*|*",all,"*) return 0;; esac; return 1; }  # want <csv> <item>

# =============================================================================
# STAGE: train  (opt-in heavy; skip-if-checkpoint-exists)
# =============================================================================
stage_train() {
  hr "STAGE train  (target=$TARGET)"
  # --- MDLM backbones: variant registry in src/run_benchmark.py is the pinned recipe ---
  if want "$TARGET" paper; then
    gen "results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt" \
      "$PY src/run_benchmark.py --models mdlm_ehr --datasets mimic --variants wk5_baseline"
    gen "results/mdlm_ehr/eicu/wk5_baseline/checkpoint.pt" \
      "$PY src/run_benchmark.py --models mdlm_ehr --datasets eicu --variants wk5_baseline"
    gen "results/mdlm_ehr/mimic_iv/wk5_baseline/checkpoint.pt" \
      "$PY src/run_benchmark.py --models mdlm_ehr --datasets mimic_iv --variants wk5_baseline"
    # HALO (ep4 is the paper checkpoint; train_halo writes ep{4,8,12,18}+final)
    gen "results/halo/mimic/baseline/checkpoint_ep4.pt" \
      "$PY paper2/figures/train_halo.py --dataset mimic --iter $HALO_ITER --out results/halo/mimic/baseline/checkpoint.pt"
  fi
  if want "$TARGET" ablations; then
    # severe wk4 + frequency-reweighted retrain (over-emission ladder checkpoints)
    gen "results/mdlm_ehr/mimic/baseline/checkpoint.pt" \
      "$PY src/run_benchmark.py --models mdlm_ehr --datasets mimic --variants baseline"
    gen "results/mdlm_ehr/mimic/freqmask_a05/checkpoint.pt" \
      "$PY src/run_benchmark.py --models mdlm_ehr --datasets mimic --variants freqmask_a05"
    # DPO-tuned temp-0.7 MDLM checkpoints for the "can DPO improve the controller?" appendix
    gen "results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/mdlm_dpo.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --gen-temp 0.7 --steps $DPO_STEPS --save-ckpt results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt --out paper2/figures/mdlm_dpo_meta.json"
    gen "results/mdlm_ehr/mimic/dpo_tuned_s500/checkpoint.pt" \
      "./paper2/figures/run_mdlm_dpo_strength.sh"        # trains dpo_tuned_s{500,3000} (+metas)
  fi
}

# =============================================================================
# STAGE: generate
# =============================================================================
# Helper: run an e2 grid shard then rename its output JSON to the name the
# hardcoded aggregator globs.  rename_grid <prefix> <gpu> <emitted> <expected>
rename_grid() { [ "$DRYRUN" = 1 ] && return 0; [ -e "paper2/figures/$1" ] && mv -f "paper2/figures/$1" "paper2/figures/$2"; }

stage_generate() {
  hr "STAGE generate  (target=$TARGET)"

  if want "$TARGET" paper; then
    # ---- tab:marginal / tab:joint / tab:value / tab:stdmetrics : 3-dataset MDLM grid ----
    # MIMIC-III (C=4). aggregate_grid.py reads calib_e1_n6k.json(seed0)+calib_grid_gpu{1,2}.json(seeds1-4).
    gen "paper2/figures/calib_e1_n6k.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/calib_guidance_probe.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq $NSEQ --batch 256 --n-cal 2000 --rounds 5 --eta 0.7 --clamp 4 --gammas 0.2 --nfe 128 --seeds 0 --out paper2/figures/calib_e1_n6k.json"
    if [ "$SMOKE" = 0 ]; then
      gen "paper2/figures/calib_grid_gpu1.json" "./paper2/figures/run_e2_grid.sh $(gpu 1) 1 2"
      rename_grid "calib_grid_calibrun_mimic_gpu$(gpu 1).json" "calib_grid_gpu1.json"
      gen "paper2/figures/calib_grid_gpu2.json" "./paper2/figures/run_e2_grid.sh $(gpu 2) 3 4"
      rename_grid "calib_grid_calibrun_mimic_gpu$(gpu 2).json" "calib_grid_gpu2.json"
    fi
    # eICU (C=6) and MIMIC-IV (C=6) — wrapper output names already match the aggregator.
    # NB ROUNDS=6 is REQUIRED (tab:hparams): run_e2_grid defaults to 5, which is correct only for
    # MIMIC-III; eICU/MIMIC-IV need 6 rounds or the calibrated marginal lands off-claim (e.g. eICU
    # 0.63 instead of 0.699). The controller is deterministic at fixed seed, so rounds is the knob.
    gen "paper2/figures/calib_grid_calibrun_eicu_gpu1.json" \
      "DATASET=eicu ROUNDS=6 CLAMP=6 ./paper2/figures/run_e2_grid.sh 1 $SEEDLIST"
    gen "paper2/figures/calib_grid_calibrun_mimic_iv_gpu3.json" \
      "DATASET=mimic_iv ROUNDS=6 CLAMP=6 ./paper2/figures/run_e2_grid.sh 3 0 1 2"
    [ "$SMOKE" = 0 ] && gen "paper2/figures/calib_grid_calibrun_mimic_iv_gpu5.json" \
      "DATASET=mimic_iv ROUNDS=6 CLAMP=6 ./paper2/figures/run_e2_grid.sh 5 3 4"

    # ---- tab:halo : HALO grid + RLTF baseline ----
    gen "paper2/figures/halo_calib_mimic_gpu2.json" \
      "CKPT=results/halo/mimic/baseline/checkpoint_ep4.pt CLAMP=4 ./paper2/figures/run_halo_grid.sh $(gpu 0) $SEEDLIST"
    gen "paper2/figures/cooccur_halo_calibrun_rltf.json" "./paper2/figures/run_rltf_grid.sh"

    # ---- fig:convergence : data ----
    gen "paper2/figures/e6_convergence_wk5.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/e6_convergence.py --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --out paper2/figures/e6_convergence_wk5.json"
  fi

  if want "$TARGET" ablations; then
    # ---- tab:overemit / tab:ladder : ladder checkpoints' cells ----
    gen "paper2/figures/calib_grid_calibrun_fm05_gpu1.json" \
      "PREFIX=calibrun_fm05 CKPT=results/mdlm_ehr/mimic/freqmask_a05/checkpoint.pt ./paper2/figures/run_e2_grid.sh 1 0 1 2"
    rename_grid "calib_grid_calibrun_fm05_mimic_gpu1.json" "calib_grid_calibrun_fm05_gpu1.json"
    gen "paper2/figures/calib_grid_calibrun_wk4_gpu2.json" \
      "PREFIX=calibrun_wk4 CKPT=results/mdlm_ehr/mimic/baseline/checkpoint.pt CLAMP=4 ./paper2/figures/run_e2_grid.sh 2 0 1 2"
    rename_grid "calib_grid_calibrun_wk4_mimic_gpu2.json" "calib_grid_calibrun_wk4_gpu2.json"
    # wk4c8 rescue (C=8, 10 rounds, 5 seeds): aggregator wants gpu2(seed0)+mimic_gpu1(1,2)+mimic_gpu5(3,4)
    gen "paper2/figures/calib_grid_calibrun_wk4c8_gpu2.json" \
      "PREFIX=calibrun_wk4c8 CKPT=results/mdlm_ehr/mimic/baseline/checkpoint.pt CLAMP=8 ROUNDS=10 ./paper2/figures/run_e2_grid.sh 2 0"
    rename_grid "calib_grid_calibrun_wk4c8_mimic_gpu2.json" "calib_grid_calibrun_wk4c8_gpu2.json"
    if [ "$SMOKE" = 0 ]; then
      gen "paper2/figures/calib_grid_calibrun_wk4c8_mimic_gpu1.json" \
        "PREFIX=calibrun_wk4c8 CKPT=results/mdlm_ehr/mimic/baseline/checkpoint.pt CLAMP=8 ROUNDS=10 ./paper2/figures/run_e2_grid.sh 1 1 2"
      gen "paper2/figures/calib_grid_calibrun_wk4c8_mimic_gpu5.json" \
        "PREFIX=calibrun_wk4c8 CKPT=results/mdlm_ehr/mimic/baseline/checkpoint.pt CLAMP=8 ROUNDS=10 ./paper2/figures/run_e2_grid.sh 5 3 4"
    fi

    # ---- tab:fkg / tab:temper / Prop-1 M-wall : FK-G probes (appendix negative) ----
    for s in "${SEEDS[@]}"; do
      gen "paper2/figures/fk_g_probe_n6k_s$s.json" \
        "CUDA_VISIBLE_DEVICES=$(gpu "$s") $PY paper2/figures/fk_g_probe.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq $NSEQ --nfe 128 --gammas 0.1 0.2 0.4 --lams 0.5 --Ms 32 --tempers 1.0 --seeds $s --out paper2/figures/fk_g_probe_n6k_s$s.json"
      gen "paper2/figures/fk_g_temper_n6k_s$s.json" \
        "CUDA_VISIBLE_DEVICES=$(gpu "$s") $PY paper2/figures/fk_g_probe.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq $NSEQ --nfe 128 --gammas 0.4 --lams 0.5 --Ms 32 --tempers 0 0.1 0.25 0.5 1.0 --seeds $s --out paper2/figures/fk_g_temper_n6k_s$s.json"
    done
    for s in 0 1 2; do
      gen "paper2/figures/fk_g_mwall_n6k_s$s.json" \
        "CUDA_VISIBLE_DEVICES=$(gpu "$s") $PY paper2/figures/fk_g_probe.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq $NSEQ --nfe 128 --gammas 0.4 --lams 0.5 --Ms 16 32 64 128 --tempers 1.0 --seeds $s --out paper2/figures/fk_g_mwall_n6k_s$s.json"
    done

    # ---- tab:priorart : CGM-objective head-to-head on our actuator ----
    gen "paper2/figures/cgm_n6k_e40_s0.json" \
      "for e in 10 20 40; do g=\$((e/10)); CUDA_VISIBLE_DEVICES=\$(gpu \$g) $PY paper2/figures/cgm_baseline.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq $NSEQ --n-cal 2000 --nfe 128 --rm-rounds 5 --cgm-rounds 12 --cgm-etas \$e --cgm-lams 0 0.1 --seeds 0 --out paper2/figures/cgm_n6k_e\${e}_s0.json & done; wait"
    if [ "$SMOKE" = 0 ]; then
      gen "paper2/figures/cgm_n6k_grid_s4.json" \
        "gpus=(1 3 4 5); seeds=(1 2 3 4); for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=\${gpus[\$i]} $PY paper2/figures/cgm_baseline.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq $NSEQ --n-cal 2000 --nfe 128 --rm-rounds 5 --cgm-rounds 12 --cgm-etas 10 20 40 --cgm-lams 0 --seeds \${seeds[\$i]} --out paper2/figures/cgm_n6k_grid_s\${seeds[\$i]}.json & done; wait"
    fi

    # ---- tab:toy : toy-LM over- AND under-emission ladder ----
    gen "paper2/figures/e8_toy_lm_s4_T1.6.json" "./paper2/figures/_toy_sweep_5seed.sh 0 $SEEDLIST"
    gen "paper2/figures/e8_toy_lm_s4_T0.7.json" \
      "for s in $SEEDLIST; do CUDA_VISIBLE_DEVICES=$(gpu 0) bash paper2/figures/_toy_undersweep_5seed.sh 0 \$s; done"

    # ---- tab:gpt2 : non-EHR generality ----
    gen "paper2/figures/e8_gpt2_freq.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/e8_gpt2_freq.py --gpu 0 --n-seq 256 --max-new 30 --rounds 8 --eta 0.7 --clamp 8 --step-schedule sqrt --top-k 50 --temp 1.0 --statistic presence --static-gamma 1.0 --seed 0 --out paper2/figures/e8_gpt2_freq.json"

    # ---- tab:dpocalib / tab:dpostrength : DPO-then-calibrate suite ----
    gen "paper2/figures/t07_t07dpo_s2.json"  "./paper2/figures/run_mdlm_dpocalib.sh"          # C=4 s0-2, C=8 s0
    gen "paper2/figures/t07dpo_c8_s4.json"   "./paper2/figures/run_mdlm_dpocalib_seeds.sh"    # C=4 s3,4 ; C=8 s1-4
    gen "paper2/figures/t07dpo_s3000_s2.json" "./paper2/figures/run_mdlm_dpostrength_probe.sh" # strength ladder probes
    gen "paper2/figures/halo_dpocalib_mimic_s2.json" "./paper2/figures/run_dpocalib_probe.sh"  # HALO composition null

    # ---- §baselines : discriminator-guidance baseline (the "3.4x" number) [CORRECTION] ----
    gen "paper2/figures/disc_baseline_eicu.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/disc_baseline.py --gpu 0 --dataset eicu --ckpt results/mdlm_ehr/eicu/wk5_baseline/checkpoint.pt --seeds 0 1 2"

    # ---- A3 up-calibration witness : manufacture an under-emitter, controller boosts it back [CORRECTION] ----
    # diagnostic that picks the under-emitting temp (0.7); gated on the A3 output so it
    # is skipped once the witness cells exist (temp 0.7 is already pinned below).
    gen "paper2/figures/a3_upcalib_t07.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/_a3_underemit_diag.py --gpu 0 --n-seq 800 | tee paper2/figures/a3_underemit_diag.log"
    gen "paper2/figures/a3_upcalib_t07.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/calib_guidance_probe.py --gpu 0 --gen-temp 0.7 --n-seq $NSEQ --n-cal 2000 --rounds 5 --clamp 4 --gammas 0.2 --seeds $SEEDLIST --save-synth-dir results/mdlm_ehr/mimic --save-prefix a3under_t07 --out paper2/figures/a3_upcalib_t07.json"

    # ---- B3 real-EHR Jacobian (scopes Thm 1) ; B7 clamp-C sensitivity (tab:clampsweep) ----
    gen "paper2/figures/real_jacobian.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/real_jacobian.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-codes 24 --n-jac 2000 --jac-eps 0.5"
    gen "paper2/figures/clamp_sweep.json" \
      "CUDA_VISIBLE_DEVICES=$(gpu 0) $PY paper2/figures/clamp_sweep.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --clamps 2 3 4 6 8"
  fi
}

# =============================================================================
# STAGE: eval  (folded into the grid drivers; standalone re-eval of MDLM cells)
# =============================================================================
stage_eval() {
  hr "STAGE eval  (target=$TARGET)"
  note "MDLM/HALO/RLTF cells are eval'd inline by their grid drivers (src/eval.py)."
  note "Standalone re-eval of the MIMIC-III calibrun_* cells:"
  run "./paper2/figures/run_e2_eval.sh $(gpu 0)"
}

# =============================================================================
# STAGE: aggregate  (CPU-only; every table block teed into repro_report.txt)
# =============================================================================
stage_aggregate() {
  hr "STAGE aggregate  (target=$TARGET)  -> $REPORT"
  if want "$TARGET" paper; then
    hr "tab:marginal + tab:stdmetrics";  run_tee "$PY paper2/figures/aggregate_grid.py"
    hr "tab:joint (phi-correlation)"
    for d in mimic eicu mimic_iv; do run_tee "$PY paper2/figures/cooccur_eval.py --dataset $d --prefix calibrun --seeds $SEEDLIST"; done
    hr "tab:value + tab:panel (downstream prevalence)"
    for d in mimic eicu mimic_iv; do run_tee "$PY paper2/figures/downstream_prevalence.py --dataset $d --prefix calibrun --seeds $SEEDLIST"; done
    hr "tab:halo"
    run_tee "$PY paper2/figures/aggregate_halo.py"
    run_tee "$PY paper2/figures/cooccur_eval.py --dataset mimic --prefix halo_calibrun --seeds $SEEDLIST"
    run_tee "$PY paper2/figures/downstream_prevalence.py --dataset mimic --prefix halo_calibrun --seeds $SEEDLIST"
    hr "fig:convergence (render PDF)";   run "$PY paper2/figures/convergence_fig.py"   # [CORRECTION]
    note "fig:overview is a hand-drawn schematic: run make_main_figure.py, then export main_figure.pptx -> main_figure.pdf manually."
  fi
  if want "$TARGET" ablations; then
    hr "tab:overemit + tab:ladder LEFT"; run_tee "$PY paper2/figures/ladder_summary.py"
    hr "tab:ladder RIGHT (wk4 C=8)";     run_tee "$PY paper2/figures/aggregate_wk4c8.py"
    hr "tab:fkg / tab:temper / Prop-1 M-wall"
    run_tee "$PY paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_probe_n6k_s*.json' --out paper2/figures/fk_g_probe_n6k_agg.json"
    run_tee "$PY paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_temper_n6k_s*.json' --temper"
    run_tee "$PY paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_mwall_n6k_s*.json' --out paper2/figures/fk_g_mwall_n6k_agg.json"
    hr "tab:priorart (CGM)";  run_tee "$PY paper2/figures/aggregate_cgm.py 'paper2/figures/cgm_n6k_*_s*.json' --out paper2/figures/cgm_n6k_agg.json"
    hr "tab:toy";             run_tee "$PY paper2/figures/aggregate_toy.py"
    hr "tab:dpocalib + tab:dpostrength"; run_tee "$PY paper2/figures/aggregate_dpocalib.py"
    hr "tab:floor";           run_tee "$PY paper2/figures/floor_table.py"
    hr "tab:direction"
    run_tee "$PY paper2/figures/direction_table.py --dataset mimic --prefix calibrun --seeds $SEEDLIST"
    run_tee "$PY paper2/figures/direction_table.py --dataset mimic --prefix halo_calibrun --results-dir results/halo --seeds $SEEDLIST"
    run_tee "$PY paper2/figures/direction_table.py --dataset mimic --prefix a3under_t07 --seeds $SEEDLIST"   # [CORRECTION] A3 table
    hr "§baselines disc-guidance (3.4x) [CORRECTION]"
    run_tee "$PY paper2/figures/cooccur_eval.py --dataset eicu --prefix discrun --seeds 0 1 2"
    hr "B2 cohort estimand (log-odds-ratio)"
    run_tee "$PY paper2/figures/cohort_estimand.py --dataset mimic --prefix calibrun --methods vanilla static_g0.2 calibrated thinned --topk 40 --seeds $SEEDLIST"
    hr "B5 TSTR equivalence (TOST)"; run_tee "$PY paper2/figures/tstr_equivalence.py --margin 0.05"
    hr "tab:clampsweep / B3 Jacobian (self-reported in clamp_sweep.json / real_jacobian.json)"
  fi
}

# =============================================================================
# STAGE: build
# =============================================================================
stage_build() {
  hr "STAGE build"
  run "( cd paper2 && bash buildv.sh )"
  [ "$DRYRUN" = 1 ] && return 0
  local log="paper2/main_neurips.log"
  if [ -f "$log" ]; then
    local undef; undef="$(grep -c -E 'Reference .* undefined|Citation .* undefined|There were undefined references' "$log" 2>/dev/null || true)"
    printf 'undefined refs/citations in %s: %s\n' "$log" "${undef:-?}" | tee -a "$REPORT"
  fi
  if [ -f paper2/main_neurips.pdf ] && command -v pdfinfo >/dev/null 2>&1; then
    pdfinfo paper2/main_neurips.pdf 2>/dev/null | grep -E '^Pages:' | tee -a "$REPORT"
  fi
}

# =============================================================================
# Target -> table map (documentation):
#   paper     : fig:overview*, fig:convergence, tab:marginal, tab:joint, tab:value,
#               tab:stdmetrics, tab:halo            (*overview is hand-drawn)
#   ablations : tab:overemit, tab:ladder, tab:direction, tab:clampsweep, tab:gpt2,
#               tab:toy, tab:fkg, tab:temper, Prop-1 M-wall, tab:priorart (CGM),
#               tab:dpocalib, tab:dpostrength, tab:floor, §baselines disc 3.4x,
#               A3 up-calibration, B2 cohort, B3 Jacobian, B5 TSTR
#   hand-authored (no compute): tab:hparams, tab:fiveaxis, tab:baselines, tab:regime
# =============================================================================
main() {
  : > "$REPORT" 2>/dev/null || REPORT=/dev/stdout
  printf '# reproduce.sh  target=%s stage=%s smoke=%s gpus=%s env=%s dry=%s\n' \
    "$TARGET" "$STAGE" "$SMOKE" "$GPUS_CSV" "$ENV_NAME" "$DRYRUN" | tee -a "$REPORT"
  want "$STAGE" train     && stage_train
  want "$STAGE" generate  && stage_generate
  want "$STAGE" eval      && stage_eval
  want "$STAGE" aggregate && stage_aggregate
  want "$STAGE" build     && stage_build
  hr "DONE  (failures: $FAIL)"
  [ "$FAIL" -eq 0 ]
}
main
