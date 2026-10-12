# Traceability — every number in the body of `latex/example_paper.tex`

One row per quantity that appears in the body (abstract, Sections 1–6, figure captions and
Table `tab:box`). Appendix-only numbers are listed where the body points at them.

Paths are relative to the repo root. `mean over seeds` means the mean over the `gen_seed` column
after the family restriction in the same row; where a row says **family-matched**, only
`family == categorical` rows are used, because that is the only decode family present at every
step count (`K = 1, 4, 39` cohorts exist as `categorical`; `K = 1` additionally exists as
`bernoulli`). Verification item 5 of `plan_iclr3.md` requires this and it is asserted
mechanically by `scripts/check_readability.py`.

Regenerate the two derived tables with:

```bash
~/miniconda3/envs/longehr/bin/python paper1/scripts/make_clinical_table.py \
    --cohorts results/cohorts/mimic --dataset mimic \
    --out results/eval/paper1_iclr/c1_clinical_mimic.csv
~/miniconda3/envs/longehr/bin/python paper1/scripts/refit_threshold.py \
    --ladders 'results/eval/paper1_iclr/e13_mladder_*.csv' \
    --out results/eval/paper1_iclr/c7_threshold_refit.csv
~/miniconda3/envs/longehr/bin/python paper1/scripts/refit_bands.py \
    --out results/eval/paper1_iclr/c8_band_refit.csv
~/miniconda3/envs/longehr/bin/python paper1/scripts/refit_instrument.py \
    --out results/eval/paper1_iclr/c9_instrument.csv
```

The band-level likelihood inputs `c9` reads are written by `paper1/tools/rk_estimator.py` in
NLL-only mode (`--gen-seeds` with no values), one run per corpus — forward passes over the
held-out split, no generation and no training:

```bash
~/miniconda3/envs/longehr/bin/python paper1/tools/rk_estimator.py \
    --ckpt results/anyorder/mimic/random_s0/checkpoint.pt --gen-seeds \
    --out results/eval/paper1_iclr/nllband_mimic.csv --device cuda
```

**Which instrument a budget is read off is part of its provenance.** Every budget in the paper is
read off a fitted saturating curve under the same three pre-registered forms (`budget_from_fit` in
`scripts/refit_threshold.py`), so no grid-interpolated number is ever compared with a fitted one.
Rows below say `co-occurrence` or `likelihood` wherever a budget appears.

## Section 4.1 — the axis, and what is blind to it

| number | file | column | aggregation |
|---|---|---|---|
| $0.998$/$0.137$, $0.9975$/$-0.002$ (scrambled nulls: rate correlation / recovered structure) | `results/eval/paper1_iclr/e10_field_mimic.csv` | `prevalence_pearson`, `cooccur_pearson_phi` | the three permutation-null rows (`n_syn_visits == n_real_visits == 46899`, codes/visit equal to real). They carry `model == seqsyntab` as a file-level label only; they are constructed from real visits and are not backbone output. **Not** `e04_null.csv`, which is the $R(K)$ gate on a null and reports different quantities |
| $0.991$ / $0.912$ (the one re-scorable published generator) | same | `prevalence_pearson`, `cooccur_pearson_phi` | `model == halo`, the full-size row (`n_syn_visits = 45027`). **Not** `e22_halo_sweep.csv`, whose `block == 1` row is the $\sim$5,100-visit sweep at $0.9894$/$0.7993$ |
| $84\%$ empty visits, rate correlation $0.159$ (PromptEHR) | same | `frac_empty_syn`, `prevalence_pearson` | `model == promptehr` |
| $0.032$ / $0.038$ (category-count distance, one shot vs fully sequential) | `results/eval/paper1_iclr/c1_clinical_mimic.csv` | `index_ks_per_visit_max` | **family-matched**, mean over 3 seeds at `K = 1` and `K = 39` |
| $0.62 \to 0.92$ (agreement on the twenty named associations, same arms) | same | `named_pair_phi_pearson` | **family-matched**, mean over seeds at `K = 1, 39`. This is the named-pair correlation, *not* the corpus-wide $\varphi$ of the next rows, which is $0.546 \to 0.918$ on the same corpus |
| $2.0$ seed SD (margin), one seed inverting | same | `index_ks_per_visit_max` | gap $K{=}39 - K{=}1$ divided by the SD over seeds at $K{=}39$; per-seed values in the script's printout |
| $0.017 \to 0.021 \to 0.025$, $4.7$ seed SD, no inversion | same | `index_ks_record_union` | **family-matched**, mean over seeds at `K = 1, 4, 39` |
| mean falls $3.1\%$, $5.0\%$, $5.9\%$ below the real $3.00$ at $K = 1, 4, 39$ | same | `index_mean_real_per_visit_max`, `index_mean_syn_per_visit_max` | **family-matched**, mean over seeds: $2.908$, $2.849$, $2.821$ against $3.000$ |
| $0.546$ / $0.584$ at one step, $0.843$ at two, worst-case seed spread $0.026$ | `results/eval/paper1_iclr/rk_mimic_random_s{0,1,2}.csv` | `cooccur_pearson_phi` | mean and SD over the 9 (train seed $\times$ gen seed) rows per `(K, family)`, `decode_order == random` |
| successive gaps $25$, $4.4$, $1.9$ seed SD | same | `cooccur_pearson_phi` | consecutive per-$K$ mean differences over the SD at the upper $K$ |
| $0.546 \to 0.918$, budget $3.74$ | `paper1/images/fig0_headline_b_table.csv` | `phi`, `K95` | the plotted curve and the budget are both **categorical** (count-matched) at every $K$, including $K{=}1$; the file has one row per $K$ and its $K{=}1$ row is $0.5463$ |
| $0.584$ (the Bernoulli one-shot arm, quoted alongside) | `results/eval/paper1_iclr/rk_mimic_random_s{0,1,2}.csv` | `cooccur_pearson_phi` | `family == bernoulli`, `K == 1`, mean over the 9 rows. Appendix `app:corpora`'s one-step column is this arm for all four corpora; its budget column is the categorical one, and the caption says so |
| per-code rates $0.987$–$0.993$ | same | `prevalence_pearson` | min/max of the per-$K$ means |
| $3.8$\,s–$47.1$\,s per $10{,}000$ patients | `results/eval/paper1_iclr/rk_mimic_random_s*.csv` | `gen_wall_sec`, `n_syn_patients` | mean over seeds of `gen_wall_sec / n_syn_patients * 1e4` at $K{=}1$ and $K{=}39$ |
| four-corpus table (codes/visit, one-step, all-step, rates, budget) | `results/eval/paper1_iclr/rk_{mimic,mimic_iv,eicu,synthea_covid_10k}_random_s*.csv` | as labelled | mean over seeds per corpus |
| $0.503$ nats/code; $0.027$ from unlimited history | `results/eval/paper1_iclr/rk_mimic_random_s0.csv`, `rk_mimic_hw{0,1,2}_s0.csv` | `nll_per_code` | $K{=}1$ minus $K{=}39$, `family == categorical`, **one checkpoint** (`random_s0`) — the same single checkpoint the history-window arms are matched to, which is why the body says "on one checkpoint". Pooling the three train seeds as the budget rows below do gives $0.5242$; `rk_cache_mimic.csv`, which an earlier version of this row named, carries no NLL column at all |
| $18.8\%$ / $41.4\%$ multi-visit | `results/eval/paper1_iclr/e26_e27_mimic.csv` and the MIMIC-IV twin | `frac_multivisit` | real-side value |
| confidence-ordered reveal, $5$–$16$ steps, $3.6$–$6.5\times$ | `results/eval/paper1_iclr/e111_shape_*.csv` | `cooccur_pearson_phi` by `decode_order` | first $K$ per corpus reaching the random-order full-sequential level |

## Section 4.2 — the rule

| number | file | column | aggregation |
|---|---|---|---|
| $K_{95} = 1.38\,m^{0.43}$, rmse$(\log) = 0.300$ | `paper1/images/fig2_law_fit.json` | `a`, `b`, `rmse_log` | log-log least squares over the 28 bands |
| CI $[0.22, 0.61]$ (the interval the body prints) | `results/eval/paper1_iclr/c8_band_refit.json` | `cluster_ci` | 4000-resample bootstrap resampling the four **corpora**, not the 28 bands. The i.i.d. band bootstrap gives $[0.29, 0.58]$ (`fig2_law_fit.json`, `b_ci`) and is reported only in `app:gates` |
| exponent $0.35$–$0.55$ across band subsets; budget $3.87$–$4.02$ at $m = 11.82$; the `app:gates` band table | `results/eval/paper1_iclr/c8_band_refit.csv` | `b`, `b_lo`, `b_hi`, `budget_at_m_11_82` | one row per band subset, from `paper1/scripts/refit_bands.py`; the "budget inside the realised $K$ range" row drops the four bands whose fitted $K_{95}$ exceeds their largest `K_eff` |
| budget $2.90 / 3.97 / 8.18$ at $m = 11.82$ (Table `tab:box`, `app:gates`) | `results/eval/paper1_iclr/c7_threshold_refit.csv` | `budget_at_m_11_82` | `estimator == phi`, one row per threshold |
| the 28 visit-length bands | `results/eval/paper1_iclr/e13_mladder_{mimic,mimic_iv,eicu,synthea_covid_10k}_k95.csv` | `m_band_mean`, `K95_phi` | one row per band ($8 + 8 + 7 + 5$) |
| $3.99$ vs $3.44$ at $m = 11.82$; $1.91$ vs $1.46$ at $m = 2.14$; $2.19$ measured | `paper1/images/fig2_law_fit.json` | `a`, `b` | the **rounded** rule the body prints, $1.38 \\cdot m^{0.43}$, evaluated at each $m$ --- the unrounded fit gives $3.97$ and $1.91$; measured value from the Synthea corpus curve in `paper1/images/fig2_law_table.csv` |
| exponents $0.32 / 0.43 / 0.69$; estimators agree to $0.015$ | `results/eval/paper1_iclr/c7_threshold_refit.csv` | `b` | one row per (estimator, threshold); agreement is $\max_\theta \lvert b_{\text{phi}} - b_{\text{gain}}\rvert$ |
| held-out rmse table ($0.357$ / $0.406$ / $0.456$ / $0.989$; ratios) | `results/eval/paper1_iclr/e16_e17_law.json` | `E1.7_loco` | mean over the four held-out corpora |
| Chow–Liu predictor, Spearman $-1$ | `results/eval/paper1_iclr/e17_dependence.csv` | `D_chow_liu_sum` | rank correlation against the per-corpus budgets |
| eleven out-of-sample ratios | `paper1/images/fig2_law_table.csv` | `m`, `K95`, `source` | observed over rule-predicted, per held-out point |
| collapse band $\pm 0.092$ / $\pm 0.132$ / $\pm 0.953$ | `results/eval/paper1_iclr/e16_e17_law.json` | `E1.6_collapse.*.band_max_abs_dev` | max deviation of any corpus curve from the master curve |
| fit error against the $28$ bands: mean $\lvert$error$\rvert$ $0.89$ steps, median $0.73$, max $3.38$ | `results/eval/paper1_iclr/e13_mladder_*_k95.csv` | `m_band_mean`, `K95_phi` | residual of `K95_phi` against $1.383363\,m^{0.427060}$ (the unrounded fit in `paper1/images/fig2_law_fit.json`) over all 28 bands. The worst band is MIMIC-III's `5-6`, $m = 5.54$: observed $6.25$ against predicted $2.87$. The **rounded** rule the body prints gives $0.89$ / $0.74$ / $3.37$, i.e. the same three figures |
| $1.43\times$ typical held-out error ("lands within about a step") | `results/eval/paper1_iclr/e16_e17_law.json` | `E1.7_loco[0].loco_rmse_log` | $\exp(0.35663) = 1.4284$. Stated because the section's earlier title claimed a precision the fit does not have: against the 28 bands the same fit has mean $\lvert$error$\rvert$ $0.89$ steps, median $0.73$, max $3.38$ |

### Slope heterogeneity, the band-size confound, training seeds (Section 4.2, `app:gates`)

Regenerate with:

```bash
~/miniconda3/envs/longehr/bin/python paper1/scripts/band_heterogeneity.py \
    --out results/eval/paper1_iclr/c10_heterogeneity.csv
~/miniconda3/envs/longehr/bin/python paper1/scripts/training_seed_variance.py \
    --k95 results/eval/paper1_iclr/e13_mladder_mimic_k95.csv \
          results/eval/paper1_iclr/e13_mladder_mimic_ts{1,2}_k95.csv \
    --out results/eval/paper1_iclr/c11_training_seed.json
```

| number | file | column | aggregation |
|---|---|---|---|
| per-corpus exponents $0.07 / 0.31 / 0.59 / 0.59$ and their CIs; the `app:gates` per-corpus table | `results/eval/paper1_iclr/c10_heterogeneity.csv` | `b`, `b_lo`, `b_hi`, `rmse_log` | log-log least squares within each corpus over the same 28 bands, `subset == "all 28 bands (the pre-registered fit)"`. The `24 spendable bands` rows are the same fit after dropping the four bands with $K_{95} > m$ |
| $F(6,20) = 3.46$, $p = 0.016$; RSS $2.51$ on 2 params vs $1.23$ on 8 | `results/eval/paper1_iclr/c10_heterogeneity.json` | `all_bands.F`, `all_bands.p`, `all_bands.pooled.rss`, `all_bands.rss_sep` | standard nested-model $F$-test, pooled slope+intercept against per-corpus slope+intercept |
| $F(6,16) = 4.46$, $p = 0.008$ (spendable bands) | same | `spendable.F`, `spendable.p` | as above on the 24 bands with $K_{95} \le m$ |
| $0.74$–$1.21\times$ at corpus means; worst band $1.71\times$ | same | `practical_cost`, `worst_ratio` | pooled rule over per-corpus rule, evaluated at each corpus's mean $m$ and at every band's $m$. Compare against $1.43\times$ (`e16_e17_law.json`, `E1.7_loco[0].loco_rmse_log`) |
| band size vs $m$: Pearson $-0.385$, Spearman $-0.372$; $n$ from $750$ to $67{,}010$ | same | `size_confound.pearson_logm_logn`, `.spearman_m_n` | over the 28 bands; band size is `n_syn_visits` in the `_k95.csv` files |
| exponent $0.427 \to 0.407$ adjusting for $\log$ band size; $b(n) = -0.038$, CI $[-0.14, 0.07]$ | same | `size_confound.b_unadjusted`, `.b_adjusted`, `.b_adjusted_ci`, `.b_size`, `.b_size_ci` | multiple regression of $\log K_{95}$ on $\log m$ and $\log n$ over the same 28 bands. **Adjustment, not subsampling** — a size-matched refit would need fresh cohorts and would compare $\varphi$ across cohort sizes |
| training-seed spread: median across-band SD $0.35$ steps, max $1.13$; headline band $4.23 / 4.25 / 4.16$ | `results/eval/paper1_iclr/c11_training_seed.json` | `median_sd_steps`, `max_sd_steps`, `per_band` | three independent MIMIC-III training runs (`results/anyorder/mimic/random_s{0,1,2}`, early stops at $7$k / $12$k / $7$k steps), each re-run through the same visit-length ladder (`e13_mladder_mimic{,_ts1,_ts2}_k95.csv`), 2 generation seeds each |
| MIMIC-III exponent per training seed $0.47 / 0.59 / 0.66$, SD $0.09$ | same | `exponent_per_seed`, `exponent_sd` | log-log fit over that seed's own 8 bands. The $0.52$ per-corpus spread is $\approx 5.7\times$ this SD |

### The two instruments (Section 4.2, `app:corpora`, `app:width`)

Everything in this block is produced by `paper1/scripts/refit_instrument.py`, which reads both
budgets off `refit_threshold.budget_from_fit` — the same three pre-registered forms, the same
winner-by-rmse selection, the same read off a dense grid — at the pre-registered $0.95$ threshold.
Held-out likelihood is lower-is-better, so it enters as $-\,$`nll_per_code`.

| number | file | column | aggregation |
|---|---|---|---|
| likelihood budgets $9.26 / 8.41 / 5.52 / 4.83$ against co-occurrence $3.74 / 3.09 / 2.33 / 2.19$; ratio $2.2$–$2.7$ | `results/eval/paper1_iclr/c9_instrument_corpus.csv` | `K95_nll`, `K95_phi`, `ratio` | one row per corpus, `family == categorical`, `decode_order == random`, mean over train seeds (3 for MIMIC-III, 2 for MIMIC-IV/eICU/Synthea, 1 for MovieLens). Both budgets off the fit; the winning form is `power` for every likelihood curve and for every co-occurrence curve except MovieLens (`exponential`) |
| MovieLens inverts, $0.53\times$ | same | `ratio` | `dataset == movielens`: $11.48 / 21.75$ |
| $84\%$ and $96\%$ (four steps and eight, held-out likelihood, MIMIC-III) | `results/eval/paper1_iclr/rk_mimic_random_s*.csv` | `nll_per_code` | $R_{\text{NLL}}(K) = (\text{NLL}(1) - \text{NLL}(K)) / (\text{NLL}(1) - \text{NLL}(39))$ at the **grid points** $K = 4$ and $K = 8$: $0.842$ and $0.962$. These are measured recoveries at two decode settings, not budgets — nothing is interpolated and nothing is compared against a fitted number |
| band-level exponents $0.36 \to 0.85$, clustered $[0.17, 0.51]$ and $[0.73, 0.99]$, on 25 bands | `results/eval/paper1_iclr/c9_instrument_law.csv` | `b`, `b_lo_clustered`, `b_hi_clustered` | rows `co-occurrence, bands carrying both instruments` and `held-out likelihood, the same bands`. Both regressed against the **same** $m$ (the co-occurrence ladder's `m_band_mean`), so a difference in the fit is a difference in the response. The cluster bootstrap resamples the four corpora, as in Section 4.2 |
| the 25 bands, and the 3 that carry only one instrument | `results/eval/paper1_iclr/c9_instrument.csv` | `matched`, `K95_phi`, `K95_nll` | the held-out split is far smaller than the training split, so eICU's `14-18` and `19-25` and MIMIC-III's `1-2` have fewer than 30 held-out visits to band and carry no likelihood budget |
| on the 14 admissible bands, exponents $0.59$ and $0.69$ with overlapping intervals | `results/eval/paper1_iclr/c9_instrument_law.csv` | `b`, `b_lo_clustered`, `b_hi_clustered` | the last two rows. A band is admissible for an instrument when that instrument's fitted budget does not exceed the band's largest realised `K_eff` — verification item 14's rule, applied to both. It removes 8 bands on likelihood against 4 on co-occurrence, because the winning power form approaches its asymptote slowly and the $95\%$ crossing is read further out |
| width budgets $9.70 / 9.59 / 9.24$ (likelihood) and $4.31 / 3.91 / 3.63$ (co-occurrence); gap $2.25$–$2.54\times$ | `results/eval/paper1_iclr/c9_instrument_width.csv` | `K95_nll`, `K95_phi`, `ratio` | `rk_mimic_head{64,128,256}_s{0,1}.csv`, `family == categorical`, `decode_order == random`, two train seeds pooled. The co-occurrence column is the one `app:width` already printed |
| ceiling $0.880 \to 0.919$ while the budget falls $4.31 \to 3.63$ | same | `phi_Kmax`, `K95_phi` | widths $64$ and $256$ |
| iso-quality pairs $0.9015 / 0.9018$ and $0.8756$ twice | `paper1/images/fig_e21_steps_vs_size_table.csv` | `phi` | width $128$ at $K{=}7$ vs width $256$ at $K{=}4$; width $64$ at $K{=}8$ vs width $128$ at $K{=}3$. Two-seed means, the same aggregation the figure plots |
| MovieLens row of `app:corpora` ($0.409$, $0.987$, $0.970$–$0.992$) | `results/eval/paper1_iclr/rk_movielens_random_s0.csv` | `cooccur_pearson_phi`, `prevalence_pearson` | one-step column is `family == bernoulli` as in every other row; all-step and rate columns are `family == categorical` |

### The confidence-adaptive baseline (Section 4.2, `sec:limitations`)

Regenerate with:

```bash
~/miniconda3/envs/longehr/bin/python paper1/tools/e28_adaptive.py \
    --ckpt results/anyorder/mimic/random_s0/checkpoint.pt \
    --out results/eval/paper1_iclr/e28_adaptive_mimic.csv --device cuda --gen-seeds 0 1 2
~/miniconda3/envs/longehr/bin/python paper1/scripts/adaptive_baseline.py \
    --sweeps 'results/eval/paper1_iclr/e28_*.csv' \
    --out results/eval/paper1_iclr/e28_summary.json
```

| number | file | column | aggregation |
|---|---|---|---|
| the adaptive (realised steps, phi) curve per corpus | `results/eval/paper1_iclr/e28_adaptive_{mimic,mimic_iv,eicu,synthea_covid_10k}.csv` | `steps_mean`, `cooccur_pearson_phi`, `tau` | mean over generation seeds per `tau`, `schedule == "adaptive"`. **Realised** steps are measured per visit inside `decode_codes`, never assumed from `tau` |
| the fixed-K comparison curve, same run and same cohort size | `results/eval/paper1_iclr/e28_adaptive_mimic.csv`, `e28_fixed_eicu.csv` | same | `schedule == "fixed"`. Realised steps for a fixed schedule are `len(block_sizes(m, K))` per generated visit, i.e. $\min(K, m)$ blocks --- never $K$. This is why $K = 32$ and $K = 39$ both report $\approx 11.5$ steps on MIMIC-III |
| $\varphi$(adaptive) $-$ $\varphi$(fixed) at matched realised steps | `results/eval/paper1_iclr/e28_summary.json` | `matched.delta` | the fixed curve interpolated in $\log$ steps to each adaptive arm's realised mean, inside the fixed curve's own range. Judged against `matched.seed_sd`, the median across-arm generation-seed SD |
| phi of each schedule at the rule's predicted spend | same | `at_rule.phi_fixed`, `at_rule.phi_adaptive`, `at_rule.tau_at_rule` | both curves interpolated to $1.38\,m^{0.43} = 3.97$ steps at $m = 11.82$ |
| the `confidence-adaptive, tau transferred` row: $0.681 / 0.813 / 0.74$ | same | `loco_row.rmse_log`, `.worst`, `.median_ratio`, `.tau_star` | $\tau$ chosen on the other three corpora by minimising $\log$-error against their measured budgets, then applied to the held-out one --- the same leave-one-corpus-out protocol the other three rows are scored under, against measured budgets $3.74 / 3.09 / 2.33 / 2.19$ |
| the `tau tuned on the target corpus` oracle row: $0.055 / 0.088 / 1.01$ | `results/eval/paper1_iclr/e28_summary.json` | `per_corpus_arms` | per corpus, the adaptive arm whose realised steps are closest in $\log$ to that corpus's measured budget. **Not a rule**: it reads the answer off the corpus it is scored on, and is printed only as the ceiling adaptation reaches |
| $\tau^\star = 0.020 / 0.025 / 0.060 / 0.300$ (MIMIC-III / MIMIC-IV / eICU / Synthea), a fifteenfold range | same | `per_corpus_arms` | the oracle $\tau$ per corpus. At a single $\tau = 0.025$ the realised spends are $5.19$ (MIMIC-III), $3.16$ (MIMIC-IV), $1.18$ (eICU), $1.00$ (Synthea) |
| matched-steps deltas at/above the knee: mean $-0.003$ (MIMIC-III), $+0.001$ (eICU) | `results/eval/paper1_iclr/e28_summary.json`, `e28_adaptive_{mimic,eicu}.csv`, `e28_fixed_eicu.csv` | `matched.delta` | the two corpora where both schedules were swept into the same cohort size (MIMIC-III 35,653 patients both arms; eICU 117,728 both arms). The fixed curve is interpolated in $\log$ steps to each adaptive arm's realised mean |
| at the rule's predicted spend: $0.894$ vs $0.888$ at $3.97$ steps (MIMIC-III), $0.9747$ vs $0.9774$ at $2.51$ steps (eICU) | same | `at_rule` | $1.7\%$ and $0.8\%$ of each corpus's own axis range ($0.39$, $0.36$). **The sign differs between the two corpora**, which is why this is reported as a tie rather than a win for either schedule |
| below the knee: $+0.035$ (MIMIC-III, $1.2$ steps), $+0.173$ (eICU, $1.18$ steps) | same | `matched.delta` | seed SD $\le 0.002$ at MIMIC-III's sub-knee arms and $\le 0.005$ at eICU's |
| MIMIC-IV's tau-to-steps mapping | `results/eval/paper1_iclr/e28_steps_mimic_iv_sub.csv` | `steps_mean`, `tau` | `subsampled == True`: 30,000 patients rather than the full split. Realised steps are a per-visit quantity and converge long before $\varphi$ does, so this feeds **only** the leave-one-corpus-out row; its `cooccur_pearson_phi` sits at a different cohort size and is never quoted |

## Section 4.3 — width, and the named pairs

| number | file | column | aggregation |
|---|---|---|---|
| $+0.319$ vs $+0.039$, $8.3\times$; $0.546$ vs $0.863$ | `results/eval/paper1_iclr/rk_mimic_head{64,128,256}_s{0,1}.csv` | `cooccur_pearson_phi` | **family-matched**: both ends are `family == categorical`, mean over 2 seeds per (width, $K$). The $K{=}1$ anchors are $0.5866 / 0.5632 / 0.5455$ at widths $64/128/256$. Reading $K{=}1$ off the `bernoulli` arm instead ($0.624 / 0.619 / 0.587$, the convention of the `app:width` table) gives $+0.275$ and $7.1\times$, which is what earlier drafts printed and which understates the exchange rate |
| $0.913$ / $0.924$ association strength; prevalence $0.961$ | `results/eval/paper1_iclr/c1_clinical_mimic.csv` | `named_pair_phi_pearson`, `group_prevalence_pearson` | **family-matched**, mean over seeds. Pooling families at $K{=}1$ would give $0.976$ for the prevalence, which is what earlier drafts printed |
| $0.747 \to 0.980 \to 0.960$ known associations surviving | same | `assoc_rule_recall` | **family-matched**, mean over seeds. Pooling families would give $0.767$ at $K{=}1$ |

## Section 4.4 — external weights

| number | file | column | aggregation |
|---|---|---|---|
| $425.4$ / $206.3$ / $103.2$ / $50.9$ / $13.4$ / $4.5$ / $2.0$ head calls; $0.799$–$0.036$; $2039$–$14$\,s | `results/eval/paper1_iclr/e22_halo_sweep.csv` | `K_measured`, `cooccur_pearson_phi`, `prevalence_pearson`, `gen_wall_sec` | one row per `block`, `gen_seed = 0` throughout |
| $0.806$ at block $2$ | same | `cooccur_pearson_phi` | `block == 2` |
| codes/visit drift $10.78 \to 9.79$ | same | `mean_codes_syn` | first and last block |
| $3.7\times$ speedup | same | `gen_wall_sec` | $2039.3 / 548.0$ |
| block $8$ scores $0.767$ at $50.9$ head calls (the omitted-rows disclosure) | same | `cooccur_pearson_phi`, `K_measured` | `block == 8`. The file carries eight rows — blocks $1, 2, 4, 8, 32, 128, 1024, 100000$ — of which $1024$ and $100000$ are identical and print as one `1024 and above` entry. **All seven distinct block sizes are now listed in `app:rivals`**; the body quotes the endpoints ($0.799 \to 0.036$ and $0.989 \to 0.919$), the $425 \to 103$ speedup and the block-$2$ noise check, and carries no table of its own |

## Section 4.5 — what the budget does not fix

| number | file | column | aggregation |
|---|---|---|---|
| repetition $0.046 \to 0.055 \to 0.056$ against real $0.189$ | `results/eval/paper1_iclr/e26_e27_mimic.csv` | `code_recurrence_syn`, `code_recurrence_real` | **family-matched**, mean over seeds at $K = 1, 4, 39$. The file now carries a `family` column (`paper1/tools/e26_e27_temporal_fields.py` was dropping it from the cohort directory name); the labels reproduce the low-`code_recurrence_syn` triple earlier drafts had to infer |
| persistence $0.101 \to 0.119 \to 0.123$ against real $0.368$ | same | `chronic_persistence_syn`, `chronic_persistence_real` | **family-matched**, as above |
| both rises $\approx 9$ seed SD | same | as above | gap $K{=}39 - K{=}1$ over the larger of the two seed SDs: $0.0099/0.0010 = 9.6$ and $0.0216/0.0025 = 8.5$ |
| $3.4$–$4.1\times$ under-generated; age-gap KS $0.32$ | same | recurrence columns; `intervisit_gap_ks` | $0.1888/0.0457 = 4.13$ at $K{=}1$ and $0.1888/0.0556 = 3.40$ at $K{=}39$ |
| "rises about a fifth ... closing under a tenth of its distance to real" | same | recurrence and persistence columns | **two different denominators, which an earlier draft conflated.** Relative rise $(K_{39}-K_1)/K_1$ is $21.6\%$ and $21.4\%$ — the "about a fifth". Fraction of the gap to real closed, $(K_{39}-K_1)/(\text{real}-K_1)$, is $6.9\%$ and $8.1\%$ — the "under a tenth". The body previously said the rise *closed a fifth of the gap*, which is neither quantity |
| age KS $0.022$–$0.025$, gender $L_1$ $0.074$–$0.089$, expire-flag $L_1$ $0.116$–$0.123$ (printed in `app:gates` beside the density gate, not in the body) | same | `num_age_ks`, `cat_GENDER_l1`, `cat_EXPIRE_FLAG_l1` | **family-matched** range of per-$K$ means. Pooling families at $K{=}1$ narrows these to $0.021$–$0.025$, $0.074$–$0.081$, $0.116$–$0.120$ and is what made the earlier "no statistic moves by more than $0.010$" claim hold |
| codes per visit $11.41$–$11.45$ across the grid (the density confound) | `results/eval/paper1_iclr/rk_mimic_random_s*.csv` | `mean_codes_syn` | `family == categorical`, per-$K$ means |
| infilling lift $1.31/1.47/1.82$ at one step, $1.19/1.36/1.76$ at $39$ (now in `app:rivals`; the body carries only the direction) | `results/eval/paper1_iclr/e23_infilling_mimic.csv` | `lift_over_prior` | one row per (`reveal_frac`, `K`) |

## Section 4.6 — the domain limit

| number | file | column | aggregation |
|---|---|---|---|
| $19.98$ items/session, $17{,}061$ vocabulary | `results/eval/paper1_iclr/rk_movielens_random_s0.csv` | `mean_codes_real`, `n_real_visits` | corpus-level |
| $0.394 \to 0.987$; budget $21.75$ vs predicted $4.97$, $4.4\times$ | same, and `paper1/images/fig2_law_table.csv` (`source == non-EHR (MovieLens)`) | `cooccur_pearson_phi`, `K95` | **family-matched** curve endpoints (`family == categorical`); $21.75$ read off the fitted curve, prediction $1.38 \cdot 19.98^{0.43} = 4.97$. Pooling the two families at $K{=}1$ gives $0.401$, which earlier drafts printed; the Bernoulli one-shot arm alone is $0.409$ and is what `app:corpora`'s one-step column carries, as for every other corpus |

## Table `tab:box`

Every row restates a number already listed above. The only figures not repeated elsewhere in the
body are the round-up comparison — one step to two buys $0.30$ and four to eight buys $0.014$,
both from `rk_mimic_random_s*.csv`, `cooccur_pearson_phi`, differences of per-$K$ means over the
9 rows per $K$ — and the tail range $5.5$–$14.6$, from
`results/eval/paper1_iclr/e110_freqband_mimic_k95.csv` and its MIMIC-IV twin, column
**`K95_gain`** (the gain-corrected estimator, which is what every cell of Appendix D's table
uses; `K95_phi` disagrees violently on MIMIC-III's rarest band — $37.9$ against $8.52$ — and that
disagreement is why the appendix states the result in its weak form), minimum and maximum over
bands $1$–$4$ across both corpora.

## Appendix numbers corrected in this pass

| number | file | column | aggregation |
|---|---|---|---|
| $\lvert V\rvert = 6{,}519$ (`app:decode`) | `data/mimic/mimic.csv` + `data/mimic/train_patient_ids.txt` | `ICD9_CODE` | distinct codes over the **training split** (46,899 visits, 11.8211 codes/visit) — the model's actual vocabulary, and the figure §3 reports. The full corpus (48,205 visits) has $6{,}558$; `app:decode` previously quoted that one while describing a model trained on the split. The mean per-code rate is $0.0018$ and the threshold ratio $277\times$ either way |
| $11.41$–$11.45$ codes/visit (density gate, `app:gates`) | `results/eval/paper1_iclr/rk_mimic_random_s*.csv` | `mean_codes_syn` | per-$K$ means, both families. The gate previously printed $11.46$–$11.55$, which matches neither `mean_codes_syn` nor `mean_codes_syn_nonempty` in this file; §4.5 already used the correct range, so the two disagreed |

## Numbers deliberately *not* in the body

| number | why |
|---|---|
| the raw-vs-corrected disagreement $37.9$ vs $8.52$ on MIMIC-III's rarest band | appendix-only; the body's tail claim must not be stronger than `app:tail`, which reports the relation as non-monotone and interval-free |
| per-band step budgets other than the common-band separation | same reason |
| the category count read pooled across decode families ($0.0299$ at $K{=}1$) | mixes two arms; the body reports the family-matched $0.0319$ |
| the group prevalence pooled at $K{=}1$ ($0.976$) | same; the body and `fig:pairs` report the family-matched $0.961$ |
| the cross-visit statistics pooled at $K{=}1$ (recurrence $0.0535$, persistence $0.1165$) | same; pooling is what made these look flat in $K$. The body reports the matched $0.0457$ and $0.1010$ |
| the i.i.d. band bootstrap CI $[0.29, 0.58]$ | reported in `app:gates` only; the body prints the corpus-clustered $[0.22, 0.61]$, because 16 of the 28 bands share an institution |
| `assoc_rule_recall` pooled at $K{=}1$ ($0.767$) | same; the body reports $0.747$ |
| copy rate pooled at $K{=}1$ ($0.0023$) | same; `app:privacy` reports the family-matched $0.0024$ |

## Round-2 revision additions (plan5_reviews2, 2026-09-04)

Regenerate with:

```bash
E=results/eval/paper1_iclr
~/miniconda3/envs/longehr/bin/python paper1/scripts/refit_bands.py \
    --k95 $E/e13_mladder_{mimic,mimic_iv,eicu,synthea_covid_10k}_k95.csv \
    --ladders $E/e13_mladder_{mimic,mimic_iv,eicu,synthea_covid_10k}.csv --out $E/c8_band_refit.csv
~/miniconda3/envs/longehr/bin/python paper1/scripts/band_heterogeneity.py --exclude synthea_covid_10k \
    --out $E/c10_heterogeneity_clinical.csv
~/miniconda3/envs/longehr/bin/python paper1/tools/e16_e17_law.py --strata $E/e13_mladder_*_k95.csv \
    --rk "$E/rk_mimic_random_s*.csv" --exclude synthea_covid_10k --no-fig --out $E/e16_e17_law_clinical.json
```

`make_fig2_law.fit_law` now sorts the points before the bootstrap, so the band-resampled
interval is a property of the point set and every script prints the same one; the three
intervals the previous draft carried for one exponent ($[0.29, 0.56]$, $[0.29, 0.57]$,
$[0.29, 0.58]$) were the OLS $t$-interval, and two bootstrap draws over differently ordered
points. The paper now prints the band-resampled $[0.29, 0.57]$ only in `tab:threshold` and
`tab:bandsets`, and the corpus-clustered $[0.22, 0.61]$ everywhere else; the per-corpus rows
of `tab:slopes` and `tab:percorpus` are OLS $t$-intervals and their captions say so.

| number | file | column | aggregation |
|---|---|---|---|
| band-resampled interval $[0.29, 0.57]$ on the 28-band exponent (`tab:threshold`, `tab:bandsets`) | `results/eval/paper1_iclr/c7_threshold_refit.csv`, `c8_band_refit.csv`, `paper1/images/fig2_law_fit.json` | `b_lo`, `b_hi` / `b_ci` | 2000-resample i.i.d. bootstrap over the 28 bands, points sorted by $m$ first; all three files agree |
| clustered interval on the spendable-band exponent, $[0.31, 0.72]$ (`tab:slopes`, `tab:percorpus`) | `results/eval/paper1_iclr/c8_band_refit.json` | `cluster_ci_admissible_only` | 4000-resample bootstrap over the four corpora, on the 24 bands with $K_{95} \le$ largest realised $K_{\text{eff}}$ |
| clinical corpora only: $0.49$, band $[0.35, 0.62]$, clustered $[0.31, 0.61]$, rmse $0.293$, budget $4.04$ at $m = 11.82$ (`tab:bandsets`, §4.2, `app:gates`) | `results/eval/paper1_iclr/c8_band_refit.csv`, `.json` | rows `clinical corpora only (drop Synthea)` and `clinical corpora only, cluster bootstrap over 3 corpora`; `cluster_ci_clinical_only` | the 23 bands of MIMIC-III, MIMIC-IV and eICU |
| clinical-only common-slope test $F(4,17) = 2.82$, $p = 0.058$ (`app:gates`) | `results/eval/paper1_iclr/c10_heterogeneity_clinical.json` | `all_bands.F`, `all_bands.p` | nested-model $F$-test on the 23 bands |
| clinical-only leave-one-corpus-out: $0.363$ ($1.44\times$) / $0.448$ / $1.31$ against best constant $0.542$ (`tab:rules`, `app:gates`) | `results/eval/paper1_iclr/e16_e17_law_clinical.json` | `E1.7_loco` | each of the three hospital corpora held out in turn; $\exp(0.3634) = 1.438$ |
| constrained forms with $K_{95}(1) = 1$: $m^{b}$ gives $0.56$ $[0.52, 0.61]$, rmse $0.329$, budget $4.01$; $1 + a(m-1)^{b}$ gives $a = 0.82$, $b = 0.54$ $[0.30, 0.78]$, rmse $0.307$, budget $3.95$ (`tab:bandsets`, `app:gates`) | `results/eval/paper1_iclr/c8_band_refit.csv` | rows `constrained K95(1)=1: ...` | `refit_bands.constrained_fits`: least squares through the origin in log-log, and nonlinear least squares in log space; 2000-resample bootstrap over the 28 bands for the intervals |
| the pre-specified power form exceeds $m$ below $m = 1.76$ (`app:gates`) | `paper1/images/fig2_law_fit.json` | `a`, `b` | $1.38\,m^{0.43} = m \Leftrightarrow m = 1.38^{1/0.57} = 1.76$ |
| a one-shot generator with a per-visit latent: $0.639$--$0.660$ (three sampler variants), $0.534$ and $0.417$ (two ablations), per-code rate correlation $0.99$, $\sim$46k visits (§4.1, `app:decode`, Limitations) | `results/eval/paper1_iclr/e10_field_mimic.csv` | `cooccur_pearson_phi`, `prevalence_pearson`, `n_syn_visits` | `model == seqsyntab`, `variant in {fix_baseline, fix_flow_matching, fix_boost_contrastive}` for the range, `fix_pooled_latent` and `fix_no_contrastive` for the ablations; `e10_place_field.py` classifies every `fix_*` row as the count-matched `K=1` regime with the placement caveat. **Placed point, never an anchor**: the mean-field arm it is compared to is $0.546$ (`fig0_headline_b_table.csv`) at 46,899 visits |
| named associations shrink "two- to four-fold for most pairs, about threefold at the median" at one step (`fig:pairs` caption, `sec:pairs`) | `results/eval/paper1_iclr/e24_downstream_mimic_pairs.csv` | `phi_real`, `phi_syn` | `K == 1`, mean over generation seeds per pair, ratio `phi_real / phi_syn`: median $2.90$, interquartile roughly $1.7$--$4.8$, mean $\phi$ $0.145 \to 0.052$ |
| exponent range $0.35$--$0.56$ and budget range $3.87$--$4.04$ over `tab:bandsets` (`app:gates`) | `results/eval/paper1_iclr/c8_band_refit.csv` | `b`, `budget_at_m_11_82` | min/max over every row of the table, including the clinical-only and constrained rows |
| $43.3$\,s per $10{,}000$ patients, MIMIC-III (Limitations) | `results/eval/paper1_iclr/rk_mimic_random_s*.csv` | `gen_wall_sec`, `n_syn_patients` | $47.1 - 3.8$, the span between the $K{=}39$ and $K{=}1$ means |

### Round-2 experiments (A1 Tier 1, A5; plan5_reviews2)

Regenerate with:

```bash
CUDA_VISIBLE_DEVICES=2 ~/miniconda3/envs/longehr/bin/python paper1/tools/e29_medgan_pervisit.py   # medGAN, per-visit unit, 3 seeds
CUDA_VISIBLE_DEVICES=6 ~/miniconda3/envs/longehr/bin/python paper1/scripts/tstr_vs_k.py            # train-on-synthetic against K
```

| number | file | column | aggregation |
|---|---|---|---|
| medGAN retrained at the per-visit unit: rate correlation $0.43 \pm 0.14$, co-occurrence $0.07 \pm 0.03$ at the count-matched rank decode; over a thousand codes per visit under its own threshold or Bernoulli decode (`app:decode`) | `results/eval/paper1_iclr/e29_medgan_pervisit.json`; rows also in `e10_field_mimic.csv` | `variants.per_visit_rank.aggregate.{prevalence_pearson, cooccur_pearson_phi}`, `variants.per_visit_thresh.aggregate.mean_codes_syn` | `model == medgan`, mean and SD over training seeds $0$--$2$; PyHealth reference MedGAN at its reference settings (`ae_epochs 100`, `gan_epochs 200`, batch $512$), trained on the $46{,}899$ train-split visits, $46{,}899$ visits generated per seed. **Not placed on the axis**: the marginals do not fit, so the point would be a training failure, not a one-shot generator |
| train-on-synthetic mortality classifier: accuracy $0.768 / 0.778 / 0.785$ and AUROC $0.814 / 0.828 / 0.829$ at $1 / 4 / 39$ steps; real reference $0.824 / 0.883$; majority class $0.633$; generation-seed spreads $0.002$--$0.009$; "about a fifth of the gap to real" (§4.1, `sec:notfix`) | `results/eval/paper1_iclr/c13_tstr_vs_k_mimic.json` | `per_K.categorical.{1,4,39}.{acc_mean, acc_sd, auroc_mean, auroc_sd}`, `real_reference`, `majority_class_accuracy` | **family-matched** (categorical cohorts `K{1,4,39}_random_categorical_s{0,1,2}`), the small LSTM of `src/eval.py::train_lstm_model` at its defaults, three classifier seeds averaged per cohort, then mean and SD over the three generation seeds; tested on the $1{,}000$ held-out real patients. The fifth: $(0.778 - 0.768)/(0.824 - 0.768) = 0.18$ in accuracy, $(0.828 - 0.814)/(0.883 - 0.814) = 0.20$ in AUROC |

### Per-step fidelity table and the scored-vocabulary sensitivity (`tab:fidelity`, `app:gates`)

Regenerate with:

```bash
S=<scratch>   # the cohort cache; NOT results/cohorts
CUDA_VISIBLE_DEVICES=2 ~/miniconda3/envs/longehr/bin/python paper1/scripts/topk_sensitivity.py \
    --out results/eval/paper1_iclr/c12_topk_mimic.csv --cohort-dir $S/topk_cohorts
~/miniconda3/envs/longehr/bin/python paper1/scripts/make_fidelity_table.py \
    --cohort-dir $S/topk_cohorts --out results/eval/paper1_iclr/c14_fidelity_mimic.csv
```

| number | file | column | aggregation |
|---|---|---|---|
| `tab:fidelity` rates over all codes ($0.987 \to 0.992$), rates over $200$ codes ($0.979 \to 0.987$), co-occurrence ($0.546 \to 0.918$), codes per visit ($11.41$--$11.45$), at every $K$ of the grid | `results/eval/paper1_iclr/c14_fidelity_mimic_table.csv`, built from `rk_mimic_random_s{0,1,2}.csv` | `rate_patient` (= `prevalence_pearson`, patient-level over the union vocabulary), `rate_top_visit` (= `prevalence_pearson_topk_visit`), `cooccur` (= `cooccur_pearson_phi`), `codes_per_visit` (= `mean_codes_syn`) | **family-matched** (`family == categorical`, `decode_order == random`), mean over the 9 (train seed $\times$ gen seed) rows per $K$ --- the same pool as Table 1 and Figure 1(b), so the shared cells are identical by construction |
| `tab:fidelity` codes reached ($5{,}017 \to 5{,}621$ of $6{,}519$); "three quarters at one step to six sevenths from four steps on"; zero out-of-vocabulary codes; no empty visits (§4.1) | `results/eval/paper1_iclr/c14_fidelity_mimic.csv` | `codes_reached`, `vocab_size`, `out_of_vocab` | distinct codes generated per cohort, mean over the three generation seeds of train seed $0$ (the cohorts `topk_sensitivity.py` caches; the only MIMIC-III cohorts on disk at every $K$). $5017/6519 = 0.77$, $5554/6519 = 0.85$. `out_of_vocab` is asserted $0$ by the script |
| "codes per visit sit $3\%$ under real" (§4.1) | same as row 1 | `codes_per_visit`, `codes_per_visit_real` | $1 - 11.43/11.82 = 0.033$ |
| budgets on $100 / 200 / 500$ codes: $2.82 / 3.69 / 5.59$, per-seed spreads $0.12 / 0.08 / 0.21$; levels at full sequence $0.939 / 0.912 / 0.829$ ("the budget doubles", Limitations; `app:gates`) | `results/eval/paper1_iclr/c12_topk_mimic_k95.csv` | `K95_phi`, `K95_phi_perseed_sd`, `phi_Kmax` | train seed $0$, three generation seeds, full grid; budget read off the seed-mean curve with `refit_threshold.budget_from_fit` (the three pre-specified forms, winner `power` at every top-k), spread = SD of the per-seed budgets. The $3.69$ at $200$ codes is train seed $0$ alone; the paper's $3.74$ pools three training seeds |
| real-versus-real ceiling $0.941$ at $23{,}394$ visits (`app:gates`) | `results/eval/paper1_iclr/e10_field_mimic.csv` | `cooccur_pearson_phi`, `n_syn_visits` | `model == real`, `variant == train_half_vs_disjoint_half`: two disjoint halves of the real training split scored against each other, the honest finite-sample ceiling. **Not** compared with $0.918$ in any table (cohort sizes differ) |

## plan6 additions (2026-09-20): recovery tables, the exponent ladder, Figure 1 middle panel

All CSV-only; produced by `scripts/make_recovery_tables.py` (no GPU). $R(K) = (Q(K) - Q(1)) / (Q(K_{\max}) - Q(1))$ with $Q$ = `cooccur_pearson_phi`, `family == categorical`, `decode_order == random`, normalised by each cohort's own first and last grid points.

| Quantity in the paper | File | Column | Aggregation |
|---|---|---|---|
| `tab:recovery` cells (share recovered at 2, 3, 4, 8 steps per corpus) | `results/eval/paper1_iclr/rk_{synthea_covid_10k,eicu,mimic_iv,mimic,movielens}_random_s*.csv`, mirrored in `paper1/images/tab_recovery.csv` | `cooccur_pearson_phi` | family-matched mean over the (train seed × generation seed) rows per `K`, then $R(K)$ at the grid points 2, 3, 4, 8; codes/visit is `mean_codes_real`; the budget column is the fitted $K_{95}$ of `images/fig2_law_table.csv` (`source == cross-corpus`, MovieLens `non-EHR`) |
| `tab:bandrecovery` cells (share recovered at 2, 4, 8 steps per visit-length band, 24 bands) | `results/eval/paper1_iclr/e13_mladder_{synthea_covid_10k,eicu,mimic_iv,mimic}.csv`, mirrored in `paper1/images/tab_bandrecovery.csv` | `cooccur_pearson_phi` | per `band`, mean over `gen_seed` per `K`, then $R(K)$; codes/visit is `m_band_mean`; the four $1$–$2$ bands are omitted (nearly empty co-occurrence matrices, App. E); the dagger marks MIMIC-III $5$–$6$ (unspendable, $K_{95} > m$) |
| Figure 1, bottom middle (one $R(K)$ curve per corpus, MovieLens in grey) | `paper1/images/fig0_headline_m_table.csv` | `R` by `K` and `corpus` | the `tab:recovery` computation at every grid point; drawn by `scripts/make_fig0_headline.py::panel_middle` |
| `tab:slopes` lower block: exponent $0.32$ [0.21, 0.43] ($90\%$), $0.43$ [0.22, 0.61] ($95\%$), $0.69$ [0.47, 0.92] ($99\%$) | as `tab:threshold` (rows 1–3; the $95\%$ row prints the clustered interval of Table `tab:bandsets`) | — | copied, no new computation |
| `tab:slopes` lower block: likelihood exponent $0.85$ [0.73, 0.99] on $25$ bands | as App. E "Likelihood exponent" | — | copied, no new computation |
| `tab:slopes` lower block: MovieLens "no knee" | as `tab:corpora` MovieLens row ($K_{95} = 21.75$ at $19.98$ codes) and App. "Non-Clinical Control" | — | copied |
| `tab:box` "How does the budget move with visit length?": $2^{0.43} = 1.35$ | arithmetic on the printed rule's exponent | — | — |
| Body sentence "one re-conditioning recovers most of that gain" (abstract, Finding 1, §4.1, Conclusion) | `tab:recovery`, 2-step column | — | every clinical corpus $\ge 0.80$; MovieLens $0.21$ |
| Body sentence "rescaling step count by each corpus's fitted budget makes the curves agree less well" (§4.1) | `results/eval/paper1_iclr/e16_e17_law.json` | `E1.6_collapse.*.band_max_abs_dev` | $\pm 0.092$ unscaled, $\pm 0.132$ scaled by budget, $\pm 0.953$ scaled by $m$ (App. K, App. L) |

## plan6 pass 2 (2026-09-20): one budget-reading protocol

Every budget in the paper is now the **direct reading** of the seed-mean curve: score averaged over seeds per grid $K$, normalised by the curve's own first and last grid points, budget interpolated linearly in $\log K$ inside the first grid interval whose upper end reaches the target (`scripts/make_iclr_figs.py::k95_direct`; every producing script takes `--protocol {direct,fitted}` and defaults to `direct`). The pre-specified saturating-fit route (three forms, winner by fit error) survives only as the last two rows of `tab:bandsets` and the App. E "Budget reading" sentence. **Every row above this section that quotes a budget, or a quantity derived from one, describes the pre-specified route**; its files are kept as `results/eval/paper1_iclr/old_fitted/` and as the `*_k95_fitted.csv` / `c9_instrument_corpus_fitted.csv` twins. `check_readability.py` 14 and 16 were rewritten for the new protocol (no band exceeds its grid; every printed clinical budget equals the direct reading to two decimals; no saturating-fit corpus budget is printed).

Regenerate, in this order (CSV-only, no GPU; `P=~/miniconda3/envs/longehr/bin/python`, `E=results/eval/paper1_iclr`):

```bash
$P paper1/scripts/rederive_k95.py                                        # every *_k95.csv, + _fitted twins
$P paper1/scripts/refit_threshold.py --ladders "$E/e13_mladder_*.csv" --out $E/c7_threshold_refit.csv
$P paper1/scripts/refit_bands.py --k95 "$E/e13_mladder_*_k95.csv" --ladders "$E/e13_mladder_*.csv" --out $E/c8_band_refit.csv
$P paper1/scripts/refit_instrument.py --out $E/c9_instrument.csv
$P paper1/scripts/band_heterogeneity.py --out $E/c10_heterogeneity.csv
$P paper1/scripts/band_heterogeneity.py --exclude synthea_covid_10k --out $E/c10_heterogeneity_clinical.csv
$P paper1/scripts/training_seed_variance.py --k95 $E/e13_mladder_mimic_k95.csv $E/e13_mladder_mimic_ts{1,2}_k95.csv --out $E/c11_training_seed.json
$P paper1/tools/e16_e17_law.py --strata "$E/e13_mladder_*_k95.csv" --rk $E/rk_{mimic,mimic_iv,eicu,synthea_covid_10k}_random_s*.csv --out $E/e16_e17_law.json
$P paper1/tools/e16_e17_law.py --strata "$E/e13_mladder_*_k95.csv" --rk "$E/rk_*_random_s*.csv" --exclude synthea_covid_10k --no-fig --out $E/e16_e17_law_clinical.json
$P paper1/tools/e19_history_window.py --out $E/e19_e14_rollup.json
$P paper1/scripts/make_fig2_law.py --strata "$E/e13_mladder_*_k95.csv" --corpora "$E/rk_*_random_s*.csv" --outdir paper1/images
$P paper1/scripts/adaptive_baseline.py --sweeps "$E/e28_*.csv" --out $E/e28_summary.json
$P paper1/scripts/make_recovery_tables.py
$P paper1/scripts/make_iclr_figs.py --rk "$E/rk_mimic_random_s*.csv" --field $E/e10_field_placed_mimic.csv --cooccur $E/e10_field_mimic.csv --tier0 $E/tier0_gates_mimic.json --outdir paper1/images
$P paper1/scripts/make_fig0_headline.py
$P paper1/scripts/make_fig5_tail.py --k95 "$E/e110_freqband_*_k95.csv" --outdir paper1/images
$P paper1/scripts/make_fig_ladder.py
cp paper1/images/{fig0_headline_bc,fig2_law,fig5_tail,fig_collapse,fig_ladder}.pdf paper1/latex/images/
```

| Quantity in the paper | File | Column | Aggregation |
|---|---|---|---|
| the rule $K_{95} = 1.51\,m^{0.40}$, rmse$(\log)$ $0.220$; $4.06$ at $m = 11.82$ and $2.05$ at $2.14$ (§4.2, `tab:box`, F7) | `paper1/images/fig2_law_fit.json` | `a`, `b`, `rmse_log` | log-log least squares over the 28 bands' direct budgets (`e13_mladder_*_k95.csv`, `K95_phi`); unrounded $1.5129\,m^{0.4001}$ gives $4.064$ and $2.051$ |
| clustered interval $[0.28, 0.48]$ (the one the text quotes); band-resampled $[0.33, 0.48]$ | `results/eval/paper1_iclr/c8_band_refit.json` | `cluster_ci`; `subsets[0].b_lo/b_hi` | 4000-resample bootstrap over the four corpora; 2000 over bands |
| `tab:bandsets` (all rows); exponent range $0.40$–$0.57$ and budget range $4.05$–$4.16$ across the direct-reading rows ("under half its value", "a tenth of a step"; `tab:box` "between $4.05$ and $4.16$") | `results/eval/paper1_iclr/c8_band_refit.csv` | `a`, `b`, `b_lo`, `b_hi`, `rmse_log`, `budget_at_m_11_82` | `refit_bands.py --protocol direct`; the two `pre-specified saturating-fit route` rows are `refit_bands.fitted_route_bands` (three forms, winner by fit error, same 28 bands) and reproduce the old printed rule $1.38\,m^{0.43}$, $[0.22, 0.61]$, $3.97$ |
| the power form exceeds $m$ below $m = 1.99$ (`app:gates`) | `paper1/images/fig2_law_fit.json` | `a`, `b` | $1.51\,m^{0.40} = m \Leftrightarrow m = 1.51^{1/0.60} = 1.99$ |
| `tab:threshold`; budgets $3.04 / 4.06 / 7.91$ at $90/95/99\%$ (`tab:box`, check 13); "every one of the six settings excludes $0$ and $1$" | `results/eval/paper1_iclr/c7_threshold_refit.csv` | `a`, `b`, `b_lo`, `b_hi`, `rmse_log`, `budget_at_m_11_82` | `refit_threshold.py --protocol direct` on the four corpora's ladders (`_ts` re-runs excluded); RMSE column is the `phi` estimator's |
| `tab:slopes`, `tab:percorpus`; $F(6,20) = 2.87$, $p = 0.035$; RSS $1.35$ vs $0.73$; $0.81$–$1.13\times$ at corpus means, worst band $1.32\times$; band size $0.400 \to 0.390$ $[0.28, 0.50]$, $b(n) = -0.019$ $[-0.10, 0.06]$ | `results/eval/paper1_iclr/c10_heterogeneity.csv`, `.json` | `a`, `b`, `b_lo`, `b_hi`, `rmse_log`; `all_bands.F/p/rss_sep`, `all_bands.pooled.rss`, `practical_cost`, `worst_ratio`, `size_confound.*` | per-corpus log-log least squares with $t$-intervals over the direct budgets; `tab:slopes` pooled row prints `c8_band_refit.json::cluster_ci` |
| clinical-only common-slope test $F(4,17) = 2.84$, $p = 0.057$ | `results/eval/paper1_iclr/c10_heterogeneity_clinical.json` | `all_bands.F`, `all_bands.p` | `--exclude synthea_covid_10k` |
| training seeds: headline band $4.61 / 4.72 / 4.48$; longest band $7.68 / 8.89 / 15.80$; exponents $0.47 / 0.46 / 0.67$, SD $0.12$ against the $0.29$ per-corpus spread ("under half"); median across-band SD $0.25$ steps | `results/eval/paper1_iclr/c11_training_seed.json` | `per_band`, `exponent_per_seed`, `exponent_sd`, `median_sd_steps` | three MIMIC-III training runs through the same ladder, direct reading per run; spread $= 0.466 - 0.181$ from `c10_heterogeneity.json` |
| `tab:corpora` and `tab:recovery` budgets: co-occurrence $2.77 / 2.52 / 3.44 / 3.91 / 30.97$, likelihood $4.50 / 4.84 / 6.74 / 7.11 / 10.83$; ratios $1.6$–$2.0$ ("nearly twice"); MovieLens inverts | `results/eval/paper1_iclr/c9_instrument_corpus.csv` (mirrored in `paper1/images/tab_recovery.csv`) | `K95_phi`, `K95_nll`, `ratio` | `refit_instrument.py --protocol direct`, `family == categorical`, `decode_order == random`, mean over train seeds; `c9_instrument_corpus_fitted.csv` holds the pre-specified values for check 16 |
| `tab:width` budgets $4.43 / 4.07 / 3.85$ and $7.33 / 7.18 / 7.11$; gap $1.65$–$1.85\times$ | `results/eval/paper1_iclr/c9_instrument_width.csv` | `K95_phi`, `K95_nll`, `ratio` | two train seeds pooled per width |
| likelihood exponent $0.64$ (clustered $[0.60, 0.71]$) against $0.38$ ($[0.22, 0.45]$) on the 25 shared bands | `results/eval/paper1_iclr/c9_instrument_law.csv` | `b`, `b_lo_clustered`, `b_hi_clustered` | rows 2 and 3; both regressed against the co-occurrence ladder's `m_band_mean` |
| `tab:rules`: rule $0.247 / 0.368 / 1.08$; + dependence $0.281 / 0.360 / 0.93$; best constant $0.434 / 0.596 / 1.20$; always autoregress $0.957 / 1.121 / 2.58$; "below the best constant's on every corpus" | `results/eval/paper1_iclr/e16_e17_law.json`, `.csv` | `E1.7_loco`, `E1.7_per_corpus` | leave-one-corpus-out on the direct band budgets; `loco_rmse_log` is the mean over the four held-out corpora; $\exp(0.247) = 1.28$, about a step at four |
| `tab:rules` clinical-only row $0.265 / 0.355 / 1.20$ | `results/eval/paper1_iclr/e16_e17_law_clinical.json` | `E1.7_loco` | `--exclude synthea_covid_10k` |
| `tab:rules` adaptive rows: transferred $0.743 / 1.018 / 0.69$; tuned on target $0.169 / 0.322 / 0.93$; $\tau^\star = 0.020 / 0.025 / 0.060 / 0.300$ (fifteenfold); "within a tenth on the three hospital corpora and under-spends Synthea" | `results/eval/paper1_iclr/e28_summary.json` | `loco_row`, `oracle_row` | budgets read from `c9_instrument_corpus.csv` and the rule from `fig2_law_fit.json` (no longer hard-coded); candidate $\tau$ restricted to the thresholds every corpus swept; the oracle picks per corpus the arm nearest in $\log$ to its budget |
| `app:rivals` adaptive comparison: at the rule's spend $4.06$ (MIMIC-III) and $2.64$ (eICU), gaps $0.007$ and $0.003$ ($1.7\%$, $0.9\%$ of the axis ranges $0.39$, $0.36$); from the knee upward $-0.003$ and under $0.001$; sub-knee $+0.035$ at $1.19$ and $+0.173$ at $1.18$ steps | same | `at_rule_by_corpus`, `knee_by_corpus`, `matched_by_corpus` | fixed curve interpolated in $\log$ steps; "knee" is the corpus's direct budget |
| history-window budget shifts $0.32$ (MIMIC-III) and $0.13$ (MIMIC-IV) (`app:rivals`) | `results/eval/paper1_iclr/e19_e14_rollup.json` | `E1.9_history_window.*.K95` | max minus min over windows $\{0, 1, 2, \text{all}\}$, direct reading |
| out-of-sample ratios: code-type $1.06$; cross-corpus $0.91$–$1.35$; vocabulary ladder $0.78$–$1.01$; union $1.20$; MovieLens under-predicted $6.2\times$ (`tab:box`) | `results/eval/paper1_iclr/e19_e14_rollup.csv`, `c9_instrument_corpus.csv` against `fig2_law_fit.json` | `K95`, `m` | observed over $1.5129\,m^{0.4001}$; MovieLens $30.97 / 5.01$ |
| collapse band $\pm 0.092$ unscaled, $\pm 0.090$ over the budget, $\pm 0.953$ over $m$ ("equally tight"; §4.1 "leaves that agreement where it is") | `results/eval/paper1_iclr/e16_e17_law.json` | `E1.6_collapse.*.band_max_abs_dev` | four clinical corpora, corpus budgets read directly; the frozen scale is now `K/K95` by $0.002$, a tie the text reports as such |
| rule against the 28 bands: median miss $0.52$ steps, worst $3.05$ (MIMIC-III $5$–$6$, $6.05$ observed against $3.00$) | `results/eval/paper1_iclr/e13_mladder_*_k95.csv` | `m_band_mean`, `K95_phi` | residual against the unrounded fit |
| `fig:ladder` and its ribbon; exponents $0.14 / 0.27 / 0.40 / 0.59$ (co-occurrence) and $0.30 / 0.49 / 0.64 / 0.87$ (likelihood) at $80 / 90 / 95 / 99\%$ | `paper1/images/fig_ladder_table.csv` | `exponent`, `ci_bands_lo/hi`, `ci_corpora_lo/hi`, `rmse_log` | `make_fig_ladder.py`: targets $0.80$ to $0.99$ in steps of $0.005$, direct reading per band, one power form per target, 1000 bootstrap resamples of bands and of corpora (seed 0); the jag past $95\%$ is Synthea's `1-2` band (first crossing moves from the $1$–$2$ to the $4$–$5$ grid interval) |
| `app:tail` table: MIMIC-III $4.56 / 11.98 / 22.26 / 7.51 / 6.71$, MIMIC-IV $4.07 / 5.11 / 9.60 / 8.38 / 5.51$; `tab:box` "$5.1$–$22.3$"; both corpora peak at band $2$; MIMIC-III band $2$ moves $9.47 \to 22.26$ between protocols ("a factor of two") | `results/eval/paper1_iclr/e110_freqband_{mimic,mimic_iv}_k95.csv` (+ `_fitted`), mirrored in `paper1/images/fig5_tail_table.csv` | `K95_gain` | direct reading of `phi_gain_over_selfscramble`, seed-mean per band and $K$ |
| scored vocabulary: budgets $2.95 / 3.89 / 5.55$ at $100 / 200 / 500$ codes, per-seed spreads $0.12 / 0.03 / 0.25$ | `results/eval/paper1_iclr/c12_topk_mimic_k95.csv` | `K95_phi`, `K95_phi_perseed_sd` | direct reading of the seed-mean curve and of each generation seed's curve, train seed $0$ |
| Figure 1 bottom left, "Step budget: 3.9 steps"; `app:corpora` "saturating at a step budget of $3.91$" | `paper1/images/fig1_fit_mimic.json` | `K95` | `make_iclr_figs.py --protocol direct` on the three MIMIC-III training seeds |
| `tab:box`: $2^{0.40} = 1.32$; square root $3.44$ and $1.46$ against the rule's $4.06$ and $2.05$ | arithmetic on the printed rule | — | — |

## plan7 (2026-09-21): budgets at three targets in `tab:recovery`

| Quantity in the paper | File | Column | Aggregation |
|---|---|---|---|
| `tab:recovery` budgets at the 90%, 95% and 99% targets (Synthea 1.94/2.77/3.81; eICU 1.97/2.52/4.16; MIMIC-IV 2.53/3.44/6.89; MIMIC-III 2.85/3.91/7.95; MovieLens 23.68/30.97/38.02) | `paper1/images/tab_recovery.csv` | `K90`, `K95`, `K99` | `scripts/make_recovery_tables.py::direct` on the seed-mean count-matched categorical curve of `rk_<corpus>_random_s*.csv` (`family == categorical`, `decode_order == random`), normalised by its own first and last grid points; first grid interval reaching the target, interpolated in log K. `K95` is asserted equal to `fig2_law_table.csv` (cross-corpus rows) to two decimals. |

## plan6 pass 4 (2026-09-21): review response, the story-improving subset

| Quantity in the paper | File | Column | Aggregation |
|---|---|---|---|
| `tab:recovery` last row "Range, clinical" ($0.14 / 0.06 / 0.04 / 0.02$ at $2 / 3 / 4 / 8$ steps; $0.91 / 1.39 / 4.14$ at the $90 / 95 / 99\%$ targets); §4.1 "a small share of the gain from three steps on" | `paper1/images/tab_recovery.csv` (row `range_clinical`) | `R2`, `R3`, `R4`, `R8`, `K90`, `K95`, `K99` | `scripts/make_recovery_tables.py::range_row`: max minus min over Synthea, eICU, MIMIC-IV and MIMIC-III, computed from the unrounded per-corpus values before the two-decimal print |
| `tab:bandsets` row "Jackknife over corpora" ($1.51$, $0.40$ [$0.22$, $0.58$], $0.220$, $4.06$); App. E "thirty-five distinct resamples", "every leave-one-out exponent lies inside the clustered interval"; §4.2 "a jackknife over corpora keeps both exclusions" | `results/eval/paper1_iclr/c15_jackknife.json` | `leave_one_corpus_out` ($0.384 / 0.350 / 0.429 / 0.428$ dropping eICU / MIMIC-III / MIMIC-IV / Synthea), `jackknife.se` ($0.057$), `jackknife.ci95_t3`, `cluster_bootstrap.distinct_resamples` | `scripts/jackknife_corpora.py`: unweighted log-log fit on the 28 visit-length bands of `fig2_law_table.csv`, refit with each corpus left out, jackknife SE $\sqrt{(n-1)/n \sum (\theta_i - \bar\theta)^2}$, two-sided $95\%$ on $t(3)$; the normal interval [$0.29$, $0.51$] is in the same file |
| `tab:cohortsize` (patients $35{,}653 / 17{,}826 / 8{,}913$; visits $46{,}899 / 23{,}263 / 11{,}513$; agreement at $1 / 4 / 39$ steps $0.523 / 0.894 / 0.912$, $0.474 / 0.857 / 0.881$, $0.410 / 0.795 / 0.827$; four-step share $0.954 / 0.940 / 0.924$ with per-seed ranges); Setup, App. A, App. E, `tab:box` "falls as the cohort shrinks" | `results/eval/paper1_iclr/c16_cohort_size_mimic.csv`, `c16_cohort_size_mimic.json` | `cooccur_pearson_phi` by `n_patients` and `K`; `per_size.*.R4_seedmean`, `R4_per_seed` | `scripts/cohort_size_sensitivity.py`: nested subsamples (one fixed-seed shuffle, seed $0$) of the cached `results/cohorts/mimic/K{1,4,39}_random_categorical_s{0,1,2}` cohorts and of the real training split to the same patient count, fixed full-train top-$200$ code set, mean over the three generation seeds, share $= (\varphi_4 - \varphi_1)/(\varphi_{39} - \varphi_1)$ |
| Conclusion "moves by a fraction of a step" across widths and training seeds | `tab:width`, App. I training-seed detail | same | same |
| §4.2 "widening the scored vocabulary ... raises the budget" | `results/eval/paper1_iclr/c12_topk_mimic_k95.csv` | `K95_phi` | same rows as the plan7 section |
| App. A "scored sizes span two orders of magnitude" | `tab:bands` | scored visits | $750$ to $67{,}010$ |
