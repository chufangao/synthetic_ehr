#!/usr/bin/env bash
# paper1 revision, GPU wave 2 (R2): the second corpus.
#
# R2 asks whether the head x geometry x sampler result holds on more than one
# EHR corpus. This runs the same grid on MIMIC-IV (131,136 patients, 291,814
# rows, V = 9,155 ICD codes, ~10.0 codes/visit, 2.23 visits/patient — vs
# MIMIC-III's 36,653 / 48,205 / 6,558 / 11.8 / 1.32).
#
# The grid is the 4 AR cells and the 5 FIXED focal cells (the shipped focal
# variants decode at sigmoid > 0.5 and emit 72-100% empty visits, so they are
# not a usable low anchor on a second corpus either), plus the two external
# baselines.
#
# PROTOCOL: the per-dataset settings live in src/run_benchmark.py's
# PER_DATASET_ITERS / PER_DATASET_KWARGS under ("seqsyntab", "mimic_iv"),
# ("halo", "mimic_iv") and ("promptehr", "mimic_iv"). They hold the GRADIENT-
# STEP budget and the architecture fixed against MIMIC-III and scale only the
# epoch count by the 3.65x larger training set (130,136 vs 35,653 patients).
# See the comments there for the full derivation and the one deviation (HALO,
# whose matched-step target of 0.55 epochs is floored to 1).
#
# WITHOUT those entries a mimic_iv run would silently fall back to
# vae_n_iter=1000 (65x over-training) and d_token=8 (the input bottleneck the
# mimic entry exists to remove), and the cross-corpus comparison would be
# meaningless. Do not run this script against a checkout that lacks them.
#
# --batch-size 32 is passed EXPLICITLY: the "batch_size" key inside
# PER_DATASET_ITERS is silently dropped by build_kwargs (it only reads keys
# present in spec["iters"]), so every EHR run to date has actually used
# run_*.py's default batch_size=32 despite the entries saying 64. Passing it
# on the CLI pins MIMIC-IV to the same effective 32 that MIMIC-III used, which
# is what keeps the two corpora comparable. See paper1/revision_notes/
# bookkeeping.md; the code fix belongs in a later wave, not here.
#
# ---------------------------------------------------------------------------
# ESTIMATED WALL CLOCK
#   MIMIC-III SeqSynTab measures ~7.5 h/run (status.json: no_fft 26,824 s,
#   ar_mh 28,305 s). MIMIC-IV runs the same number of gradient steps but each
#   step is more expensive: 1.7x longer padded sequences and a 1.4x larger
#   multi-hot vocabulary, so budget ~1.5-2x per step => ~12 h/run (11-15 h).
#     9 SeqSynTab runs        ~108 GPU-h
#     HALO      (1 epoch)       ~5.6 GPU-h  (MIMIC-III: 11,266 s at 2 epochs)
#     PromptEHR (7 epochs)      ~0.6 GPU-h  (MIMIC-III:    733 s at 25 epochs)
#     ------------------------------------
#     total                   ~115 GPU-h
#   11 jobs on 8 GPUs = 2 rounds on three of them => ~24 h wall.
#   Order the JOBS list so the two cheap baselines share a GPU with a long
#   SeqSynTab cell rather than extending the critical path.
# ---------------------------------------------------------------------------
#
# One job per GPU. Logs to logs/wave2_<model>_<variant>_<stamp>_gpu<N>.log.
set -u
cd /home/chufan2/github/synthetic_ehr

DATASET="${DATASET:-mimic_iv}"
NGPU="${NGPU:-8}"
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs

# model:variant  (queued round-robin onto GPUs, each GPU's queue sequential)
JOBS=(
  # --- AR multi-hot head (the R3 factorial's AR side) --------------------
  "seqsyntab:ar_mh"                 # EDM,  sequential latent
  "seqsyntab:ar_mh_fm"              # FM,   sequential latent
  "seqsyntab:ar_mh_pooled_latent"   # EDM,  pooled latent
  "seqsyntab:ar_mh_fm_pooled"       # FM,   pooled latent
  # --- competent focal head (R4 topk_matched decode) --------------------
  "seqsyntab:fix_no_fft"            # matched focal comparator for ar_mh
  "seqsyntab:fix_baseline"
  "seqsyntab:fix_pooled_latent"
  "seqsyntab:fix_flow_matching"
  "seqsyntab:fix_fm_pooled"
  # --- external baselines (cheap; tail of a queue) ----------------------
  "halo:baseline"
  "promptehr:baseline"
)

echo "dataset=${DATASET}  ${#JOBS[@]} runs over ${NGPU} GPUs  (~115 GPU-h, ~24 h wall)"
echo

for gpu in $(seq 0 $((NGPU - 1))); do
  queue=()
  i=0
  for job in "${JOBS[@]}"; do
    if [ $((i % NGPU)) -eq "$gpu" ]; then queue+=("$job"); fi
    i=$((i + 1))
  done
  [ ${#queue[@]} -eq 0 ] && continue

  (
    for job in "${queue[@]}"; do
      model="${job%%:*}"
      variant="${job##*:}"
      log="logs/wave2_${model}_${variant}_${STAMP}_gpu${gpu}.log"
      echo "launch ${model}/${variant} -> gpu ${gpu}  (${log})"
      CUDA_VISIBLE_DEVICES="${gpu}" conda run -n longehr --no-capture-output \
        python -u src/run_benchmark.py \
          --data-dir data --results-dir results \
          --device cuda --seed 0 --skip-existing --batch-size 32 \
          --models "${model}" --datasets "${DATASET}" \
          --variants "${variant}" \
        > "${log}" 2>&1
    done
  ) &
  sleep 5
done

echo "all ${#JOBS[@]} runs queued at ${STAMP} across ${NGPU} GPUs"
wait
echo
echo "next:"
echo "  conda run -n longehr python src/eval.py --data-dir data --results-dir results \\"
echo "      --datasets ${DATASET} --metrics-subset utility"
echo "  (NNAAR/MIA OOM on MIMIC-IV's vocab x synth size; --metrics-subset utility"
echo "   is the documented workaround in src/eval.py's --metrics-subset help.)"
