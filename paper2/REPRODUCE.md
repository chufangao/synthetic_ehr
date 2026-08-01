# Reproducing every result in the paper

Paper: **`main_neurips.tex`** (9-page main track — the single maintained version) — *Calibrated
Guidance: Training-Free Inference-Time Control of Population Marginals in Discrete Generative
Models*. This file maps **every figure and table** in `main_neurips.tex` to the exact
script(s), input data, and command that produce its numbers. The companion design doc is
`plan4.md`; the proofs are in `theory.md`.

Last reconciled against `main_neurips.tex` / `plan4.md` on 2026-06-07.

---

## Quick reproduce (`reproduce.sh`)

A single conductor wraps every command below in dependency order:

```bash
./paper2/reproduce.sh --target all --stage all          # train→generate→eval→aggregate→build
./paper2/reproduce.sh --stage aggregate,build           # rebuild all tables + the PDF from artifacts on disk
./paper2/reproduce.sh --target all --stage all --dry-run # print the ordered command list (no execution)
./paper2/reproduce.sh --smoke --stage aggregate,build   # fast end-to-end plumbing check
```

It is idempotent (skips any step whose output already exists; `--force-train` recomputes), and the
table output of every aggregator is teed into `figures/repro_report.txt`. The conductor does **not**
reimplement anything — it calls the `figures/run_*.sh` + aggregators documented in §1–4 below, which
remain the per-table source of truth. Flags: `--target paper|ablations|all`,
`--stage train|generate|eval|aggregate|build|all`, `--gpus <csv>`, `--env <conda-env>`, `--dry-run`,
`--smoke`. Genuinely-unreferenced cruft (unused HP-sweep / HALO checkpoints) is archived under
`old2/` (see `old2/README.md`), mirroring the `old/` convention.

---

## 0. Environment & layout

```bash
# all commands are run from the repository root:
cd /home/chufan2/github/synthetic_ehr
# python env (NOT base — see AGENTS.md / memory):
conda run -n longehr python ...      # or: conda activate longehr
```

* **Generators (checkpoints)** live **outside** `paper2/`, under the repo's `results/` tree —
  they are the inputs every generation step reads:
  * `results/mdlm_ehr/{mimic,eicu,mimic_iv}/wk5_baseline/checkpoint.pt` — the three MDLM
    backbones (cpt 82 / 28 / 107). `wk5_baseline` is the canonical vanilla checkpoint.
  * `results/mdlm_ehr/mimic/baseline/checkpoint.pt` — the **severe ("wk4") 220-cpt** MDLM
    checkpoint used by the severity ladder.
  * `results/mdlm_ehr/mimic/freqmask_a05/checkpoint.pt` — the frequency-reweighted retrain
    (the `freqmask` baseline; cpt 58).
  * `results/halo/mimic/baseline/checkpoint_ep{4,8,12,18}.pt` — HALO checkpoints
    (the paper uses **ep4**, see `tab:hparams`).
* **Shared eval harness:** `src/eval.py` (`calculate_all_metrics`) computes joint
  (discriminator), utility (TSTR), privacy (MIA/NNAAR), and standard prevalence for every
  generated cell. `src/run_benchmark.py` registers `mdlm_ehr` / `mdlm_fk`.
* **Method code** lives in `paper2/code/` (see §5).
* **GPU** is required for any *generation* step (`calib_guidance_probe.py`, `halo_calib.py`,
  `e6_convergence.py`, `e8_*`, `fk_g_probe.py`, `train_halo.py`). The post-hoc aggregators,
  `cooccur_eval.py`, `downstream_prevalence.py`, `floor_table.py`, `thin_baseline.py`, and the
  LaTeX build are CPU-only.

### The pipeline in three layers

1. **Generate** synthetic patients + an inline de-circularized PJ trace → writes per-(method,seed)
   *synth cells* under `results/.../<prefix>_<method>_s<seed>/synth.csv` **and** a probe JSON
   `paper2/figures/calib_grid_*.json` (holding `PJ_train`/`PJ_test`/cpt/uniqPt per row).
   Driver: **`run_e2_grid.sh`** (MDLM) / **`run_halo_grid.sh`** (HALO).
2. **Eval** each cell through the canonical `src/eval.py` → per-cell
   `paper2/eval/.../<cell>/metrics.json` (+ `metrics_bot{1,5,10,25}.json`). Folded into the
   driver above; standalone re-eval via **`run_e2_eval.sh`**.
3. **Aggregate** the probe JSONs + per-cell `metrics.json` (+ post-hoc joint/value metrics)
   into the printed table numbers (mean ± std over seeds). Aggregators:
   `aggregate_grid.py`, `aggregate_wk4c8.py`, `aggregate_halo.py`, `aggregate_toy.py`,
   `ladder_summary.py`, `cooccur_eval.py`, `downstream_prevalence.py`, `floor_table.py`.

> The table numbers in the `.tex` are **hand-transcribed** from these aggregator outputs. To
> verify a table, run its aggregator and compare. The `paper2/eval/*.csv` files are
> human-readable mirrors of the per-cell `metrics.json` and are **not** read by any aggregator.

---

## 1. Figures

| Fig | File | How to (re)produce |
|---|---|---|
| **Fig 1** `fig:overview` | `figures/main_figure.pdf` | Schematic (no data). `conda run -n longehr python paper2/figures/make_main_figure.py` writes `main_figure.pptx`/`.png`; export the `.pptx` to `main_figure.pdf`. |
| **Fig 2** `fig:convergence` | `figures/convergence_fig.pdf` | **Data:** `python paper2/figures/e6_convergence.py --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --out paper2/figures/e6_convergence_wk5.json` (GPU; fixed/√k/harmonic schedules, 12 rounds). **Plot:** `python paper2/figures/convergence_fig.py` (reads `e6_convergence_wk5.json`, writes `convergence_fig.pdf`/`.png`). |

---

## 2. Main-body tables

### `tab:marginal` — held-out-test marginal calibration (3 datasets, 5 seeds)
Generate + eval all four methods per dataset, then aggregate.
```bash
# MIMIC-III (clamp C=4, rounds 5 = run_e2_grid defaults), seeds 0..4 across GPU shards:
./paper2/figures/run_e2_grid.sh 0 0 1 2 3 4
# eICU (C=6, ROUNDS=6 — REQUIRED; run_e2_grid defaults to 5, which lands eICU calibrated at
#   PJ_test 0.63 instead of the claimed 0.699. See tab:hparams; controller is deterministic):
DATASET=eicu  ROUNDS=6 CLAMP=6 ./paper2/figures/run_e2_grid.sh 0 0 1 2 3 4
# MIMIC-IV (C=6, ROUNDS=6 — REQUIRED, same reason; rounds 5 gives 0.52 vs claimed 0.425):
DATASET=mimic_iv ROUNDS=6 CLAMP=6 ./paper2/figures/run_e2_grid.sh 0 0 1 2 3 4
# aggregate MIMIC-III rows (PJ_test, cpt, uniqPt + std-metrics + joint/util/priv):
python paper2/figures/aggregate_grid.py
```
* MIMIC-III PJ_test/cpt come from `figures/calib_grid_gpu1.json` (seeds 1,2) +
  `calib_grid_gpu2.json` (seeds 3,4) joined with the `eval/mdlm_ehr/mimic/calibrun_*` cells.
* eICU / MIMIC-IV rows come from `figures/calib_grid_calibrun_{eicu_gpu1, mimic_iv_gpu3, mimic_iv_gpu5}.json`
  + the `eval/mdlm_ehr/{eicu,mimic_iv}/calibrun_*_s{0..4}` cells.
* **Seed 0 (MIMIC-III)** lives in `figures/calib_e1_n6k.json` (regenerated 2026-06-07 with the
  command below, **without** `--save-synth-dir` so the original seed-0 eval cells are untouched);
  seeds 1–4 are in `calib_grid_gpu{1,2}.json`. `aggregate_grid.py` reports `seeds present: [0,1,2,3,4]`
  and the printed MIMIC-III row (calibrated PJ_test **0.437±.003**, cpt 34.9, uniqPt 0.99) reproduces
  exactly. To rebuild seed 0 from scratch:
  `CUDA_VISIBLE_DEVICES=0 conda run -n longehr python paper2/figures/calib_guidance_probe.py --gpu 0 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq 6000 --batch 256 --n-cal 2000 --rounds 5 --eta 0.7 --clamp 4 --gammas 0.2 --nfe 128 --seeds 0 --out paper2/figures/calib_e1_n6k.json`.

### `tab:joint` — φ-correlation (3 datasets × {vanilla, static, calibrated, thinned})
Post-hoc on the saved synth cells from `tab:marginal`:
```bash
python paper2/figures/cooccur_eval.py --dataset mimic    --prefix calibrun --seeds 0 1 2 3 4
python paper2/figures/cooccur_eval.py --dataset eicu     --prefix calibrun --seeds 0 1 2 3 4
python paper2/figures/cooccur_eval.py --dataset mimic_iv --prefix calibrun --seeds 0 1 2 3 4
```
→ `figures/cooccur_{mimic,eicu,mimic_iv}_calibrun.json`.

### `tab:value` — prevalence/epidemiological estimation error (also feeds `tab:panel`)
Post-hoc on the same cells:
```bash
python paper2/figures/downstream_prevalence.py --dataset mimic    --prefix calibrun --seeds 0 1 2 3 4
python paper2/figures/downstream_prevalence.py --dataset eicu     --prefix calibrun --seeds 0 1 2 3 4
python paper2/figures/downstream_prevalence.py --dataset mimic_iv --prefix calibrun --seeds 0 1 2 3 4
```
→ `figures/downstream_prevalence_{mimic,eicu,mimic_iv}_calibrun.json` (per-stratum relative
error + the per-code panel rows: eICU 2869, MIMIC-IV 04149, MIMIC-III 03812).

### `tab:halo` — HALO (autoregressive 2nd generator), MIMIC-III, 5 seeds
```bash
# (one-time) train HALO if results/halo/mimic/baseline/checkpoint_ep4.pt is absent:
python paper2/figures/train_halo.py --dataset mimic --iter 18 --out results/halo/mimic/baseline/checkpoint.pt
# generate + eval all methods (batch fixed at 8; ep4 checkpoint, C=4):
CKPT=results/halo/mimic/baseline/checkpoint_ep4.pt CLAMP=4 \
    ./paper2/figures/run_halo_grid.sh 0 0 1 2 3 4
# aggregate the grid:
python paper2/figures/aggregate_halo.py            # -> figures/halo_calib_aggregate.txt
# joint + downstream value rows for HALO:
python paper2/figures/cooccur_eval.py        --dataset mimic --prefix halo_calibrun --seeds 0 1 2 3 4
python paper2/figures/downstream_prevalence.py --dataset mimic --prefix halo_calibrun --seeds 0 1 2 3 4
# RLTF (Lin et al. 2025) baseline row — DPO-Positive fine-tune of HALO on the under-emitted
# tail, scored on the SAME harness (gen on GPUs 1,3,5,7,4 in parallel, then src/eval + cooccur):
./paper2/figures/run_rltf_grid.sh
#   -> results/halo/mimic/halo_calibrun_rltf_s{0..4}/, paper2/eval/halo/mimic/halo_calibrun_rltf_s*,
#      paper2/figures/cooccur_halo_calibrun_rltf.json, paper2/figures/dpo_baseline_mimic_s*.json
```
* PJ_test/Pearson/R² grid ← `figures/halo_calib_mimic_gpu{2,3,4,5,7}.json` + `eval/halo/mimic/halo_calibrun_*_s{0..4}`.
* RLTF row (`0.702/14.2/0.857/0.485/0.989/0.962`): PJ_test ← test-target Prevalence_Jaccard of
  `halo_calibrun_rltf_s*/synth.csv`; φ ← `cooccur_halo_calibrun_rltf.json`; Disc/Pearson/R² ←
  `eval/halo/mimic/halo_calibrun_rltf_s*/metrics.json`. Hyperparams: β=0.1, λ=0.1, lr=2e-5, 2000 steps.
* φ-corr ← `figures/cooccur_halo_calibrun.json`; downstream ← `figures/downstream_prevalence_halo_calibrun.json`.

### `tab:dpocalib` + `tab:dpostrength` (App `app:dpo`) — "can DPO improve the controller?"
```bash
# (one-time) DPO-tune the temp-0.7 MDLM (default 1500 steps) -> dpo_tuned ckpt + smoke meta:
CUDA_VISIBLE_DEVICES=1 python paper2/figures/mdlm_dpo.py --gpu 0 \
    --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --gen-temp 0.7 --steps 1500 \
    --save-ckpt results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt --out paper2/figures/mdlm_dpo_meta.json
# All temp-0.7 probes were RE-RUN 2026-07-11 after the R1 gen_temp fix in
# calib_guidance_probe.py (the calibrated deliverable previously decoded at temp 1.0).
# The t07* JSONs were overwritten in place by the rerun, so no pre-fix copy of them survives;
# the a3 job changed output name (a3_upcalib_t07_gpu{0,1}.json -> a3_upcalib_t07.json), so its
# pre-fix copies do survive, in paper2/old2/ (see old2/README.md). One script reproduces the whole
# matrix (27 jobs incl. the §4.6 a3 run, flock work-queue over $GPUS, default "4 5 6 7"):
./paper2/figures/run_t07_r1fix_rerun.sh
# (training prerequisites, one-time: run_mdlm_dpo_strength.sh for dpo_tuned_s{500,3000})
# aggregate both tables (prints + writes aggregate_dpocalib.json):
python paper2/figures/aggregate_dpocalib.py
```
* `tab:dpocalib` (5 seeds): C=4 calibrate-on-vanilla `0.410±.002` (cpt 41.6) vs DPO-then-calibrate
  `0.348±.001` (cpt 51.8), paired Δ +0.062 (t=65); C=8 `0.550±.002` (32.3) vs `0.441±.002` (44.7),
  paired Δ +0.109 (t=98); vanilla `0.245±.001`. PJ_test/cpt ← `calibrated`/`vanilla` rows of the probe JSONs.
* `tab:dpostrength` (C=4): none `0.410` / 500 `0.359±.002` / 1500 `0.348±.001` / 3000 `0.354±.001`;
  DPO unbiased cpt ← `cpt_dpo` in `mdlm_dpo_meta{,_s500,_s3000}.json` (55.7→58.0/59.8/59.6).
* DPO mechanism (Diffusion-DPO, SUBS surrogate, DPO-Positive λ inside sigmoid `pal2024dpop`):
  `paper2/figures/mdlm_dpo.py`. HALO composition null (0.719≈0.720): `run_dpocalib_probe.sh`
  -> `halo_dpocalib_mimic_s{0,1,2}.json`.

---

## 3. Appendix tables

### `tab:overemit` — over-emission ladder (MIMIC-III) & `tab:ladder` — severity ladder
```bash
# generate the ladder checkpoints' cells (if not already present):
# freqmask (3.7x, cpt 58), 3 seeds:
PREFIX=calibrun_fm05  CKPT=results/mdlm_ehr/mimic/freqmask_a05/checkpoint.pt \
    ./paper2/figures/run_e2_grid.sh 0 0 1 2
# severe wk4 (14x, cpt 220) at the matched clamp C=4, 3 seeds:
PREFIX=calibrun_wk4   CKPT=results/mdlm_ehr/mimic/baseline/checkpoint.pt CLAMP=4 \
    ./paper2/figures/run_e2_grid.sh 0 0 1 2
# the C=8 / 10-round RESCUE of the severe checkpoint, 5 seeds (tab:ladder RIGHT):
PREFIX=calibrun_wk4c8 CKPT=results/mdlm_ehr/mimic/baseline/checkpoint.pt CLAMP=8 ROUNDS=10 \
    ./paper2/figures/run_e2_grid.sh 0 0 1 2 3 4

python paper2/figures/ladder_summary.py     # tab:overemit cpt/×, tab:ladder LEFT (fm05/wk5/wk4 @C=4)
python paper2/figures/aggregate_wk4c8.py    # tab:ladder RIGHT -> figures/wk4c8_5seed_agg.json
```
* `ladder_summary.py` reads `calib_grid_gpu{1,2}.json` (wk5), `calib_grid_calibrun_wk4_gpu2.json`
  (wk4 @C=4), `calib_grid_calibrun_fm05_gpu1.json` (fm05) + the matching `eval/.../calibrun_{,wk4_,fm05_}*` cells.
* `aggregate_wk4c8.py` reads `calib_grid_calibrun_wk4c8_*.json` + `eval/.../calibrun_wk4c8_*_s{0..4}`.
* The `freqmask` row of `tab:overemit` (cpt 58.1) is the `freqmask_a05` cell; `real`≈15.6 is the
  dataset's real codes-per-patient; the rare-tail ≈25× is the bottom-25% prevalence ratio.

### `tab:stdmetrics` — standard prevalence metrics (MIMIC-III)
Produced by the same `python paper2/figures/aggregate_grid.py` run as `tab:marginal`
(Pearson/R²/RMSE/PJ_train columns).

### `tab:gpt2` — GPT-2 marker-token presence (generality)
```bash
CUDA_VISIBLE_DEVICES=1 conda run -n longehr python paper2/figures/e8_gpt2_freq.py --gpu 0 \
    --n-seq 256 --max-new 30 --rounds 8 --eta 0.7 --clamp 8 --step-schedule sqrt \
    --top-k 50 --temp 1.0 --statistic presence --static-gamma 1.0 --seed 0 \
    --out paper2/figures/e8_gpt2_freq.json
```
The committed `e8_gpt2_freq.json` (regenerated 2026-06-07 at exactly these params) reproduces
`tab:gpt2` to the printed precision: vanilla `[.00,.00,.01,.00]`/L1 0.99/d2 0.79, static one-shot
`[.45,.60,.01,.05]`/L1 1.39/d2 0.25, calibrated `[.16,.18,.25,.33]`/L1 0.19/d2 0.64. (The
parameters matter: `--n-seq 256 --rounds 8 --clamp 8` is the paper run; an earlier n=512/rounds=10
draw gave a different calibrated L1.)

### `tab:toy` — toy-LM ladder with known π★ (generality + theory verification)
```bash
./paper2/figures/_toy_sweep_5seed.sh 0 0 1 2 3 4   # OVER-emit rows: figures/e8_toy_lm_s{0..4}_T{1.0,1.3,1.6}.json
# plan5 A2 UNDER-emission rows (low-temp ⇒ the AR toy under-emits its own tail; the loop boosts it back):
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=0 bash paper2/figures/_toy_undersweep_5seed.sh 0 $s; done  # -> ..._T{0.7,0.85}.json
python paper2/figures/aggregate_toy.py             # -> figures/e8_toy_lm_5seed_agg.json (TEMPS 0.7..1.6)
```
This also yields the §theory verification numbers (diag-gain, (J−I)b₁ correlation, ρ predicted/observed)
quoted in §convergence-theory, in BOTH the over- and under-emission directions.

### `tab:fkg` & `tab:temper` — FK / FK-G negative result (deliverable scale, n=6000, 5 seeds)
```bash
# tab:fkg (gamma-frontier, M=32) — one process per seed across free GPUs (seeds 0..4):
for s in 0 1 2 3 4; do python paper2/figures/fk_g_probe.py --gpu $s \
    --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
    --n-seq 6000 --nfe 128 --gammas 0.1 0.2 0.4 --lams 0.5 --Ms 32 --tempers 1.0 \
    --seeds $s --out paper2/figures/fk_g_probe_n6k_s$s.json; done
python paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_probe_n6k_s*.json' \
    --out paper2/figures/fk_g_probe_n6k_agg.json
# tab:temper (weight-temperature alpha bridge at gamma=0.4), seeds 0..4:
for s in 0 1 2 3 4; do python paper2/figures/fk_g_probe.py --gpu $s \
    --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
    --n-seq 6000 --nfe 128 --gammas 0.4 --lams 0.5 --Ms 32 --tempers 0 0.1 0.25 0.5 1.0 \
    --seeds $s --out paper2/figures/fk_g_temper_n6k_s$s.json; done
python paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_temper_n6k_s*.json' --temper
# Prop 1 (1/M wall): FK-G coverage/tail-bias do NOT close as M grows {16,32,64,128}, gamma=0.4:
for s in 0 1 2; do python paper2/figures/fk_g_probe.py --gpu $s \
    --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
    --n-seq 6000 --nfe 128 --gammas 0.4 --lams 0.5 --Ms 16 32 64 128 --tempers 1.0 \
    --seeds $s --out paper2/figures/fk_g_mwall_n6k_s$s.json; done
python paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_mwall_n6k_s*.json' \
    --out paper2/figures/fk_g_mwall_n6k_agg.json
```
(Verified: aggregated `fk_g_probe_n6k_agg.json` / `fk_g_temper_n6k_*` match the printed tables;
the probe-scale `fk_g_probe.json` / `fk_g_temper_sweep.json` are retained as the n=256 archive.)
The FK appendix is at **deliverable scale** (n=6000, M=32, NFE=128, 5 seeds): the negative is
confirmed, not a small-sample artifact (no longer owed). The FK *code* is
`paper2/code/_fk_smc.py` / `_pearson_potential.py`, aggregator `figures/aggregate_fkg.py`;
archived n=6000 FK exploration cells are in `old/eval/mdlm_fk/`.

### `tab:priorart` — CGM head-to-head (B1, closest prior art), MIMIC-III wk5, n=6000, 5 seeds
The CGM-relax **objective** ported onto our **identical** logit-bias actuator (mechanism-isolating
proxy): same sampler/measurement/metrics, `(eta,lambda)` tuned ≥ as hard as ours. NB use the env
python directly (`conda run` mangles `--n*` flags) and one process per seed across free GPUs.
```bash
PY=/home/chufan2/miniconda3/envs/longehr/bin/python
CK=results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt
# seed 0: eta sweep {10,20,40} x lambda {0,0.1} (one eta per GPU; vanilla+RM recomputed as a cross-GPU check):
for e in 10 20 40; do g=$((e/10)); CUDA_VISIBLE_DEVICES=$g $PY paper2/figures/cgm_baseline.py --gpu 0 \
    --ckpt $CK --n-seq 6000 --n-cal 2000 --nfe 128 --rm-rounds 5 --cgm-rounds 12 \
    --cgm-etas $e --cgm-lams 0 0.1 --seeds 0 --out paper2/figures/cgm_n6k_e${e}_s0.json & done; wait
# seeds 1..4: full eta grid, lambda=0 (CGM's best), one seed per GPU:
gpus=(1 3 4 5); seeds=(1 2 3 4)
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=${gpus[$i]} $PY paper2/figures/cgm_baseline.py --gpu 0 \
    --ckpt $CK --n-seq 6000 --n-cal 2000 --nfe 128 --rm-rounds 5 --cgm-rounds 12 \
    --cgm-etas 10 20 40 --cgm-lams 0 --seeds ${seeds[$i]} \
    --out paper2/figures/cgm_n6k_grid_s${seeds[$i]}.json & done; wait
python paper2/figures/aggregate_cgm.py 'paper2/figures/cgm_n6k_*_s*.json' \
    --out paper2/figures/cgm_n6k_agg.json
```
Finding (objective geometry, not capacity): CGM-relax's best (`eta=40,lambda=0`) reaches
PJ_full_test ≈0.23 vs RM ≈0.43 and *worsens* the rare-tail bias; the squared LINEAR loss is
dominated by common codes, the KL anchor drives PJ below vanilla, and RM wins at lower compute.
Full-weight CGM is not run (operational delta recorded in `tab:fiveaxis`). Controller code:
`run_cgm_calibration` / `calibrate_bias(controller='cgm')` in `paper2/code/_logit_guidance.py`.

### `tab:floor` — bottom-25% sub-resolution disclosure
```bash
python paper2/figures/floor_table.py    # -> figures/floor_table.json
```

### Discriminator-guidance baseline (cited in §baselines text / `tab:baselines`)
The "beats a real inference-time baseline by 3.4×" number (eICU PJ_test ≈ 0.206 vs calibrated 0.699):
```bash
python paper2/figures/disc_baseline.py --dataset eicu \
    --ckpt results/mdlm_ehr/eicu/wk5_baseline/checkpoint.pt --seeds 0 1 2   # -> figures/disc_baseline_eicu.json
python paper2/figures/cooccur_eval.py --dataset eicu --prefix discrun --seeds 0 1 2  # -> figures/cooccur_eicu_discrun.json
```

### `tab:direction` — bidirectional action of the controller (plan5 A1, zero new compute)
```bash
python paper2/figures/direction_table.py --dataset mimic --prefix calibrun --seeds 0 1 2 3 4
python paper2/figures/direction_table.py --dataset mimic --prefix halo_calibrun --results-dir results/halo --seeds 0 1 2 3 4
```
→ `figures/direction_table_mimic_{calibrun,halo_calibrun}.json` (% boosted, boosted-subset recovery).

### plan5 reviewer-response items (A3, B2, B3, B5, B7)
```bash
# A3 — real-EHR up-calibration: low-temp decode MANUFACTURES an under-emitter (rare tail → ~0.5× real),
#      the identical controller boosts it back. First find the under-emitting temperature:
python paper2/figures/_a3_underemit_diag.py --gpu 0 --n-seq 800     # -> logs (rare/real ratio vs temp)
# then the 5-seed grid at temp 0.7 (cells a3under_t07_*). RE-RUN 2026-07-11 post-R1-fix
# (also part of run_t07_r1fix_rerun.sh); §4.6 numbers: PJ_test 0.245→0.422±.002, 77.6% of
# boosted codes raised, median rare boosted ratio 0.10→0.49:
python paper2/figures/calib_guidance_probe.py --gpu 0 --gen-temp 0.7 --n-seq 6000 --n-cal 2000 --rounds 5 \
    --clamp 4 --gammas 0.2 --seeds 0 1 2 3 4 --save-synth-dir results/mdlm_ehr/mimic --save-prefix a3under_t07 \
    --out paper2/figures/a3_upcalib_t07.json
python paper2/figures/direction_table.py --dataset mimic --prefix a3under_t07 --seeds 0 1 2 3 4   # boost-subset recovery
# R2/W6 diagnostic — inclusive vs structured π̂ gap on one wk5 batch (App "What the controller
# measures vs. what the eval scores"): cpt 70.1 vs 62.5, ratio 1.14, Pearson 0.998:
python paper2/figures/r2_pihat_gap.py --gpu 0 --n-seq 2000 --gen-temp 1.0   # -> r2_pihat_gap.json
# B2 — comorbidity log-odds-ratio estimand (joint+marginal; saved cells, GPU-free):
python paper2/figures/cohort_estimand.py --dataset mimic --prefix calibrun \
    --methods vanilla static_g0.2 calibrated thinned --topk 40 --seeds 0 1 2 3 4   # -> cohort_estimand_mimic_calibrun.json
# B3 — finite-diff Jacobian diagonal-dominance on a real generator (scopes Theorem 1):
python paper2/figures/real_jacobian.py --gpu 4 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
    --n-codes 24 --n-jac 2000 --jac-eps 0.5   # -> real_jacobian.json
# B5 — TSTR equivalence (TOST) bound (saved eval JSONs, GPU-free):
python paper2/figures/tstr_equivalence.py --margin 0.05   # -> tstr_equivalence.json
# B7 — clamp-C sensitivity sweep (makes the "read C off the π̂₀/π* tail" recipe testable):
python paper2/figures/clamp_sweep.py --gpu 3 --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
    --clamps 2 3 4 6 8   # -> clamp_sweep.json
```

### Qualitative tables (no run)
`tab:hparams` (hyperparameters), `tab:baselines` (fail-axis ✓/✗), `tab:fiveaxis` (positioning),
`tab:regime` (taxonomy) are authored prose/config — nothing to regenerate. The hyperparameter
values in `tab:hparams` are the defaults used by the commands above.

---

## 4. Building the PDFs

```bash
cd paper2
bash buildv.sh     # -> main_neurips.pdf  (the single maintained version)
```
Loads `neurips_2026.sty`, cites `bibliography.bib`, and `\includegraphics` only the two PDFs in
`figures/`. Last verified: `main_neurips.pdf` 18 pp, **0 undefined refs/citations**.
(The former preprint `main.tex` + its `build.sh` are archived in `old/paper/`.)

---

## 5. Method code (`paper2/code/`)

| File | Role |
|---|---|
| `_logit_guidance.py` | **The method.** `run_rm_calibration` (model-agnostic Robbins–Monro controller), `calibrate_bias` (MDLM wrapper), `guided_sample`, `build_log_ratio`. |
| `_mdlm.py` | Self-contained MDLM (absorbing-state masked diffusion) — the primary backbone. |
| `run_mdlm_ehr.py` | EHR train/encode/decode/checkpoint harness (registered as `mdlm_ehr`). |
| `_freq_noise.py` | Noise schedules incl. frequency-informed reweighting (the `freqmask` baseline). |
| `_pearson_potential.py` | `compute_pi_star` + `decode_streams_to_bags` (shared helpers) and the FK prevalence reward (appendix negative). |
| `_fk_smc.py`, `run_mdlm_fk.py` | Feynman–Kac / FK-G SMC sampler — **appendix negative only**. |
| `third_party/{mdlm, Fk-Diffusion-Steering}` | Vendored upstream deps (Sahoo 2024; Singhal 2025). |

Tests: `cd paper2 && conda run -n longehr python -m pytest tests/ -q` (17 pass on CPU; covers
`calibrate_bias`, FK-G IS-correction unbiasedness, and the MDLM/FK round-trips).

---

## 6. What was archived and why

Everything not backing a current result was moved to **`old/`** during the 2026-06-07 cleanup;
nothing was deleted (paper2 is largely untracked by git, so moves are the only reversible option).
See `old/README.md` for the full inventory. Headline: plan3-era weekly harnesses (`run_wk*`/`eval_wk*`),
the abandoned regime-instrument paper (`plan3*.md`, `figures/regime_*`, `eval/regime/`), all FK-era
reanalysis probes (`figures/fk_*`, `figures/gate_b*`, `figures/logit_guidance_*`), the n=6000 FK
exploration grid (`eval/mdlm_fk/`), single-seed precursors of the toy/convergence runs, the regime
ablation sweeps (`eval/.../wk5_a*`, `wk5b_*`), and stale CSV snapshots.
