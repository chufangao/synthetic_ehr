# paper2 — external dependencies (read-only)

Everything this paper produces lives under `paper2/`. The only external
inputs, never modified by any code here:

| Dependency | Path | Role |
|---|---|---|
| MIMIC-III (ICD-9, 6,955 codes) | `data/mimic/` | prepared CSV + `metadata_v2.json` + frozen seed-42 split files |
| MIMIC-IV (ICD-10, 9,155 codes) | `data/mimic_iv/` | same layout |
| eICU (941 codes) | `data/eicu/` | same layout |
| PyHealth (editable install, env `longehr`) | `/home/chufan2/github/ehr_syn_repro_ws/github_eval_pr/PyHealth` | the five generators under `pyhealth/models/generators/` |

The five generator files receive minimal `logit_bias` kwarg patches in place
(that install is the PR-able artifact); the exact diffs are mirrored in
`paper2/code/pyhealth_patches/*.py.diff` against PyHealth commit `7ebf9b2`.

Split protocol: patient-level, sorted unique ids, sklearn `train_test_split`
seed 42, 1000 held-out test patients per dataset — reimplemented in
`code/data_to_pyhealth.py` and verified at load time against the frozen
`data/{name}/{train,test}_patient_ids.txt` files (`verify_frozen_split`).

Vendored code (frozen copies, origin headers at the top of each file):

- `code/eval_lib.py` ← `src/eval.py` (2026-08-23): identical metric stack for
  every model — LSTM discriminator, GPU NNAAR, MIA, TSTR mortality, prevalence
  metrics + bot-% rare strata. One documented deviation: `_pairwise_min_hamming_gpu`
  streams the reference pack from host memory chunk-by-chunk (bit-exact output,
  verified against the CPU path) — the original upfronted the full pack to the
  GPU and OOMs at MIMIC-IV scale. Candidate for upstreaming to `src/eval.py`.
  Second documented deviation (2026-09-09): `calculate_all_metrics` scores
  the prevalence metrics (`Prevalence_{Pearson,R2,RMSE,Jaccard}`) against the
  held-out TEST patients, as the paper states, and keeps the training-referenced
  values under `*_train` keys (`prevalence_reference: "test"`). The upstream
  `src/eval.py` scores them against the training split. Every metrics*.json on
  disk was rescored by `code/rescore_prevalence.py`, which reproduces the stored
  training-referenced values exactly before overwriting; the per-file
  before/after log is `results/analysis/prevalence_rescore_2026-09-09.csv`.
  Tail-mass ratios (`tail_mass.py`) stay referenced to training prevalence
  because 1,000 test patients cannot express single-patient codes.
- `code/_logit_guidance.py` ← `paper2/code/_logit_guidance.py`: the
  model-agnostic RM controller (MDLM-specific parts removed).
- `code/_pearson_potential.py` ← `paper2/code/_pearson_potential.py`:
  pi*/prevalence helpers only.

Self-containment check (must return nothing):

    grep -rn "paper2/\|src\.eval\|from src" paper2/code/

Reuse policy: repo-level `results/halo/mimic/halo_calibrun_*` (src-HALO, 5
seeds) is a read-only cross-implementation consistency check only; if cited,
the needed metrics.json files are copied to `paper2/results/_external/`.
`paper2/eval/` MDLM results are cite-only, never re-tabulated.
