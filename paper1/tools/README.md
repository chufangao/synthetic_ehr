# `paper1/tools` — released evaluation artifacts

Standalone, GPU-free tools for evaluating synthetic EHR **joint structure** and for
screening a dataset before training (paper1 items R1 / N3 / N4 / N5). Each is a single
documented script with a one-command invocation; they read the repo's existing
`results/<model>/<dataset>/<variant>/synth.csv` layout and write into `results/eval/`,
so nothing else has to be re-wired.

Everything below assumes the repo root as the working directory and the `longehr`
conda env.

---

## Why these exist

The metric suite in `src/eval.py` (and in the HALO / PromptEHR literature it follows)
is **marginal**: per-code prevalence Pearson plus one TSTR task. Neither one looks at
*which codes appear together inside a visit*. `scrambled_null.py` builds a generator
that matches the real marginals essentially exactly while destroying all within-visit
dependence; `cooccur_metrics.py` is the suite that can tell the difference. Run both
and the contrast is a single table.

---

## 1. `cooccur_metrics.py` — visit-level joint-structure metrics

Builds visit x code binary matrices for the real training split and for every
synthetic run, restricted to the top-K most prevalent **real** codes, and reports:

| column | meaning |
| --- | --- |
| `cooccur_pearson_raw` | Pearson of the upper triangle of `C[i,j] = P(i and j in the same visit)`, real vs synth. **Confounded by the marginals** — a marginal-only generator already scores high. |
| `cooccur_pearson_phi` | Pearson of the upper triangle of the marginal-controlled phi coefficient `phi[i,j] = (C[i,j] - p_i p_j)/sqrt(p_i(1-p_i)p_j(1-p_j))`. **The discriminative metric**: getting the marginals right buys nothing here. |
| `setsize_kl` | KL(real \|\| synth) over the per-visit code-set-size distribution (integer sizes; synth additively smoothed by `--kl-alpha`). |
| `jaccard_nn_mean` | Mean over subsampled synthetic visits of the max Jaccard to any subsampled real visit, over the **full** vocabulary. Also a copying signal — compare to `jaccard_nn_real_base`, the same statistic for held-out **real** visits against the same pool. `jaccard_nn_mean` >> `jaccard_nn_real_base` = the generator is closer to the training data than real data is to itself. |
| `prevalence_pearson` | The existing **marginal** metric, recomputed with `src/eval.py`'s exact definition (patient-level, union vocabulary), so marginal and joint sit side by side. |
| `cooccur_pearson_phi_selfscramble` (+`_sd`), `phi_gain_over_selfscramble` | **Per-run floor.** Each run is re-scored after column-permuting its *own* visit x code matrix (same marginals, same emission density, zero within-visit dependence), averaged over `--self-scramble-reps` draws. A healthy generator's floor is ~0.00 +- 0.01, so its phi is directly interpretable; a degenerate generator's floor is far from 0 and wildly variable, and only the *gain* over the floor is attributable to modelled joint structure. |
| `mean_codes_syn`, `mean_codes_syn_nonempty`, `frac_empty_syn` | Degeneracy diagnostics. Read every other column next to these. |

Additional diagnostic columns: `cooccur_l1`, `phi_l1`, `phi_real_mean_abs`,
`phi_syn_mean_abs`, `prevalence_pearson_topk_visit`, `n_real_patients`,
`n_syn_patients`, `jaccard_n_query`, `jaccard_n_pool`, `note`.

**Run it (regenerates `results/eval/cooccur_metrics.csv` for MIMIC-III):**

```bash
conda run -n longehr python -u paper1/tools/cooccur_metrics.py \
    --dataset mimic --data-dir data --results-dir results \
    --models seqsyntab halo promptehr --exclude-variants 'halo_*' dpo_tuned \
    --top-k 200 --out results/eval/cooccur_metrics.csv
```

Runtime ~4 min for 21 rows on CPU. Useful flags: `--variants` (restrict to specific
runs), `--top-k` (K, default 200), `--jaccard-n-syn` / `--jaccard-n-real` (Jaccard
subsample sizes, default 2000 / 10000; both recorded in the output CSV),
`--no-real-ceilings`, `--seed`.

**Ceiling rows.** With `--real-ceilings` (default on) the CSV gains four `model=real`
rows that calibrate the top of the scale:

* `train_half_vs_disjoint_half` — **the honest finite-sample ceiling**: two disjoint
  halves of the real training split (~23k visits each) scored against each other.
* `train_half_vs_train` — same half scored against the *full* train reference; optimistic,
  because the half is contained in the reference.
* `holdout_vs_train` — the 1000 held-out real patients vs the training reference. This is
  a *small-sample* row (~1.3k visits): its phi is far below 1 purely from estimation noise,
  so do **not** read it as "the ceiling" for corpora with 46k visits.
* `holdout_half_vs_half` — ~500 held-out patients; the noise floor at that size.

**Degeneracy — read this before comparing rows.** Nothing crashes on empty/degenerate
synthetic output: any correlation with (near-)zero-variance input returns `NaN`, as does
the Jaccard statistic when the generator emits no codes at all. But the deeper problem is
that **phi is not comparable across generators with very different emission densities**:

* Real MIMIC-III visits *thinned* to a degenerate variant's set-size distribution
  (~0.25 codes/visit) score phi ~ 0.15 — i.e. below what some degenerate variants score.
  Ordering on phi in that regime does not track fidelity.
* The per-run self-scramble floor for such variants is both far from 0 and very noisy
  (sd 0.07-0.33 across permutations); for the most degenerate runs the floor *exceeds*
  the run's own phi.
* `jaccard_nn_mean` is likewise inflated for them: a 1-code synthetic visit matches any
  1-code real visit exactly (MIMIC-III has 243 such visits), so a near-empty generator
  can look like a copier without copying anything. Always read `mean_codes_syn_nonempty`
  alongside it.

Treat co-occurrence numbers for a variant with `mean_codes_syn` << real as
undefined-in-practice, not as a measurement, and compare only runs of similar density.

---

## 2. `scrambled_null.py` — the scrambled-marginals null model

Builds "generators" that reproduce the real per-code marginals while destroying the
within-visit joint structure. Three variants, all derived from the **real training
split** (no model is trained):

* `column_permute` -> `results/seqsyntab/mimic/null_scrambled_colperm`
  Each code's column of the visit x code matrix is permuted independently across visits.
  Per-code prevalence is **exact**; all within-visit dependence is gone; the visit count
  and per-patient visit structure are preserved. Set sizes become Poisson-binomial
  (visible in `setsize_kl`). It also destroys the code<->label association, so its TSTR
  score collapses to chance — informative, but see the next variant for the sharper
  demonstration.
* `column_permute_by_label` -> `results/seqsyntab/mimic/null_scrambled_colperm_bylabel`
  The same permutation applied **within each stratum of the downstream label**
  (`--strata-col`, default `EXPIRE_FLAG`), so every code keeps both its overall and its
  per-label prevalence and a bag-of-codes TSTR classifier keeps all the marginal signal
  it uses — while within-visit combinations are still destroyed. **This is the null that
  instantiates the reviewer's hypothetical**: near-ceiling on *both* standard metrics
  (prevalence Pearson and TSTR), floored on `cooccur_pearson_phi`.
* `independent_bernoulli` -> `results/seqsyntab/mimic/null_scrambled_bernoulli`
  Each real visit of size k redraws k distinct codes from the real marginal (Gumbel
  top-k = weighted sampling without replacement). The real set-size distribution is
  preserved **exactly**; marginals are preserved up to the mild without-replacement
  attenuation of the most frequent codes (e.g. ICD 4019: 0.403 real -> 0.329 null).

Output is `synth.csv` + `config.json` + `status.json` in exactly the format
`src/eval.py:discover_runs` expects, so both the standard harness and
`cooccur_metrics.py` pick the nulls up as ordinary variants.

**Run it:**

```bash
conda run -n longehr python -u paper1/tools/scrambled_null.py \
    --dataset mimic --data-dir data --results-dir results \
    --model seqsyntab --seed 0
```

Runtime ~25 s for all three. Flags: `--nulls` (pick a subset of
`column_permute column_permute_by_label independent_bernoulli`), `--model` (which model
dir to write under, so `eval.py --models` finds it), `--strata-col` (label defining the
strata for `column_permute_by_label`), `--template-variant` (existing variant whose
`config.json` is adapted).

**Then score the nulls with the standard suite** (this is the N3 evidence — the null
should sit near the ceiling on `Prevalence_Pearson` while flooring `cooccur_pearson_phi`):

```bash
conda run -n longehr python -u src/eval.py \
    --data-dir data --results-dir results --eval-out results/eval \
    --datasets mimic --models seqsyntab \
    --variants null_scrambled_colperm null_scrambled_colperm_bylabel \
               null_scrambled_bernoulli \
    --aggregate-name aggregate_metrics.csv --seed 0 --no-skip-existing
```

(`--metrics-subset utility` skips NNAAR/MIA if they are slow or OOM.
`_write_aggregate` always rebuilds from every `metrics*.json` on disk, so a filtered
invocation extends `aggregate_metrics.csv` rather than clobbering it.)

**Caveat when reading privacy metrics on the nulls:** the null rows are *derived from*
the real training rows (their per-visit sizes and demographics are copied), so their
NNAAR/MIA numbers are not comparable to a trained generator's. The nulls are a control
for the *fidelity* metrics.

---

## 3. `data_diagnostic.py` — the pre-training data diagnostic (R8 / N4)

The other two tools score a generator *after* it is trained. This one runs on **raw
event data before any training** and answers T1: is the decoder head going to be your
binding bottleneck, or is it geometry/sampler? Theory, equations and honest limits are
in **[`THEORY.md`](THEORY.md)** next to this file; the short version is that a
factorized sigmoid multi-hot head pays an irreducible per-visit KL of
`TC(c|z) = sum_i H(c_i|z) - H(c|z)`, and this script estimates the data-only
screening analogue `TC(c)` together with the cardinality statistics.

```bash
# one dataset: human-readable summary + full JSON record
conda run -n longehr python paper1/tools/data_diagnostic.py --dataset mimic

# every dataset in data/ -> the released artifacts
conda run -n longehr python paper1/tools/data_diagnostic.py --all \
    --out      results/eval/data_diagnostics.csv \
    --json     results/eval/data_diagnostics.json \
    --markdown results/eval/data_diagnostics.md

# validate the estimators against exactly-computable cases
conda run -n longehr python paper1/tools/data_diagnostic.py --selftest
```

Runtime is seconds per corpus; the full 12-dataset sweep is ~25 s on CPU.

| output | meaning |
| --- | --- |
| `V` | multi-hot vocabulary cardinality (distinct codes). 0, with an explanation, for the small-scale benchmarks, which have no multi-categorical column at all. |
| `V_eff` | effective cardinality `2^H(code prevalence)`. 8–10% of `V` on the MIMIC corpora — the long tail is brutal, and any claim phrased in raw `V` overstates the modelling load. |
| `tc_pairwise_bits` | `sum_{i<j} I(c_i;c_j)` over the top-K codes. Not a bound in either direction; grows as K^2. |
| `tc_chowliu_bits` | **Certified lower bound** on `TC(c)`: max-weight spanning forest of the MI graph. K-1 terms, so it scales linearly in K. |
| `tc_norm` | `tc_chowliu / sum_i H(c_i)` in [0,1] — "fraction of marginal code entropy that is redundant". The V-decoupled *intensity* axis. |
| `tc_bits_per_visit` | The Chow–Liu bound at coverage-matched K (smallest K covering ≥99% of occurrences). The *magnitude* the KL bound charges; use this, not `tc_norm`, for absolute cross-corpus comparisons. |
| `*_null_bits`, `tc_norm_null` | Marginal-preserving permutation null (each code column shuffled independently). The estimator's own floor; real signal sits ≥70× above it. |
| `predicted_binding_axis` | `decoder-head-bound` vs `geometry/sampler-bound`, from the `KNEE` rule. |
| `predicted_min_refinement_steps` | R8b's generalization: the head axis is a *joint-capability spectrum*, so the output is a step budget (single-step factorized → K-step masked diffusion → fully AR), not "use AR". |

**The knee is not calibrated yet.** `KNEE` at the top of the script is a single dict
of provisional constants with `calibrated: False`, and every emitted record carries
that flag. R7 (cardinality ladder) sets `V`/`TC_NORM`; R8b (unmasking-step sweep) sets
`TOL_BITS`. Nothing else in the codebase reads them — recalibration is a one-dict edit.

**Read `THEORY.md` §6 before quoting the numbers.** `tc_norm` currently comes out
*anti*-correlated with `V` across the four EHR corpora (Synthea 0.346 > eICU 0.165 >
MIMIC-IV 0.099 > MIMIC-III 0.082), so the shipped rule is discriminating entirely on
`V` and the dependence axis is untested as a discriminator.

---

## 4. `aggregate_seeds.py` — real error bars and paired tests across seeds (R14)

Replaces `placeholder_std_ehr` / `placeholder_std_small`, the two deleted functions that
manufactured the submitted "±" as uniform random draws while the checklist claimed
"standard deviations over n ≥ 3 seeds". Reads the per-seed rows that `src/eval.py` now
writes and emits real dispersion.

```bash
# 0. one-off: refresh the aggregate so it carries `seed` / `variant_base`
conda run -n longehr python src/eval.py --data-dir data --results-dir results \
    --variants __refresh__

# 1. mean ± sd, bootstrap 95% CI, and paired variant comparisons
conda run -n longehr python paper1/tools/aggregate_seeds.py --datasets mimic

# 2. rebuild the tables; only cells with >= 2 real seeds get a '±'
conda run -n longehr python paper1/scripts/update_paper_tables.py
```

Writes `results/eval/seed_summary.csv` (one row per model × dataset × variant × metric:
`n_seeds`, `mean`, `sd`, `sem`, `ci_lo`, `ci_hi`, and the literal seed list) and
`results/eval/seed_tests.csv` (paired comparisons over shared seeds:
`diff_mean`, `diff_ci_lo/hi`, exact sign-flip `perm_p`, exact `wilcoxon_p`,
`perm_p_holm`, `min_attainable_p`, `powered`).

Produce the seeds with `paper1/scripts/launch_seeds.sh` (seeds 1 and 2; seed 0 is
already on disk). Reuses `bootstrap_ci` / `holm_bonferroni` / `_rankdata` from
`paper2/old/figures/stat_rigor.py`.

**Read this before quoting a p-value.** Both candidate paired tests are randomisation
tests over 2ⁿ sign assignments, so the smallest attainable two-sided p is 2/2ⁿ:

| n seeds | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|
| min two-sided p | 0.250 | 0.125 | 0.063 | **0.031** | 0.016 |

At n = 3 **no** paired test can reach p < 0.05 — Wilcoxon signed-rank included. Three
seeds buy a standard deviation, not a hypothesis test. Every test row therefore carries
`min_attainable_p` and `powered`; when `powered` is False, quote `diff_mean` with
`[diff_ci_lo, diff_ci_hi]` and state that the design is unpowered. The default statistic
is the exact sign-flip test on the raw differences (it uses magnitudes, not just ranks,
which matters at tiny n); Wilcoxon is computed alongside as a cross-check and matches
`scipy.stats.wilcoxon(..., mode="exact")` (asserted in `tests/test_seed_protocol.py`).

A cell with one seed gets `sd = NaN` and no error bar. There is no code path that
invents one: `update_paper_tables.seed_std(..., required=True)` raises
`MissingErrorBarError` rather than fall back.

---

## Reproducing the paper1 co-occurrence table end to end

```bash
conda run -n longehr python -u paper1/tools/scrambled_null.py --dataset mimic \
    --data-dir data --results-dir results --model seqsyntab --seed 0
conda run -n longehr python -u paper1/tools/cooccur_metrics.py --dataset mimic \
    --data-dir data --results-dir results --models seqsyntab halo promptehr \
    --exclude-variants 'halo_*' dpo_tuned --top-k 200 --self-scramble-reps 5 \
    --out results/eval/cooccur_metrics.csv
conda run -n longehr python -u src/eval.py --data-dir data --results-dir results \
    --eval-out results/eval --datasets mimic --models seqsyntab \
    --variants null_scrambled_colperm null_scrambled_colperm_bylabel \
               null_scrambled_bernoulli \
    --aggregate-name aggregate_metrics.csv --seed 0 --no-skip-existing
```

Outputs: `results/eval/cooccur_metrics.csv` (joint-structure suite, one row per run
plus the four ceiling rows) and the null rows inside
`results/eval/aggregate_metrics.csv` (standard marginal suite).
