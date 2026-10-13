# ML4H 2026 author responses (four reviews), step-budget paper

Written 2026-10-08 for Andy; readability and revision-commitment pass 2026-10-13. Box limit
30,000 characters per response. Sections 1 to 4 are the reviewer-facing texts, one per
OpenReview box, with inline markdown tables (OpenReview renders them). Section 0 is the
strategy for the marginal-reject review, Section 5 the items to settle before posting. The
reviews are of the submitted PDF `163_How_Many_Decoding_Steps_Do.pdf`, not of `latex/main.pdf`
(2026-09-22). The submission reads budgets off a saturating fit (rule 1.38 m^0.43, clustered
[0.22, 0.61]; MIMIC-III 3.74) and numbers its tables 1 fidelity, 2 corpus budgets, 3 clinical,
4 per-corpus exponents, 5 transfer rules, 6 practitioner, 7 bands, 8 threshold, 9 band sets,
10 per-corpus, 11 width (Sections 4 Setup, 5.1 and 5.2 Results; appendices A to P as in the
current build). Every reference below is to that numbering, and every number that changed with
the direct reading is given in both forms where a reviewer could compare.
Andy's rulings 2026-10-08: the paper is not edited in this round and the rebuttal is the
deliverable; each box closes with the concrete changes committed for the final version; the
common-slope test at the other two targets is left out (it reads as threshold-shopping and the
paper's own bound on what heterogeneity costs in steps is the stronger line).

Sources: `ml4h_reviews.md`; `results/eval/paper1_iclr/c17_*` (feasible-range refits),
`c18_*` (held-out reference budgets, bands, refit, ceilings), `c19_*` (per-corpus exponents
by target), `c20_*` (wall-clock), `c21_*`/`c22_*`/`c23_*` (vocabulary ladder, band ladder,
coverage rule); the submitted PDF for every other number. Reviewer ids and ratings: 645r 3
(marginal reject, soundness 2, confidence 4), 3oUN 4 (marginal accept, confidence 3), 4y3Q 4
(marginal accept, confidence 3), NAaf 4 (marginal accept, presentation 2, confidence 3).

---

## 0. Strategy for Reviewer 645r (marginal reject, soundness 2)

The reviewer's position: "about four" is relative to the model's own ceiling and computed
on common codes; the transfer rule rests on few related corpora and a rejected common
slope; budgets above the feasible range were kept in the primary regression; budgets were
scored against the training split; "conditionally independent" is the wrong phrase; utility
is one task. Soundness 2 rests on the two named analyses and the wording.

1. **Lead with the two named analyses, both run, both favourable.** Budgets constrained to
   the feasible range and the fit on spendable bands keep every interval off 0 and 1 and
   move the MIMIC-scale prediction by a tenth of a step; against the held-out reference the
   budgets move by under half a step on every clinical corpus and four steps still clear
   the target. Numbers first, in two tables, before discussing scope.
2. **Concede the protocol and show the fix.** The reviewer is right about the submission:
   budgets came off a saturating fit and four bands sat above their realisable range. State
   that we changed the protocol for the final version (direct reading off the measured curve,
   which cannot exceed the grid), give the rule under both readings, concede the one band
   (MIMIC-III 5-6) the direct reading still places above its ceiling, and show the constrained
   and spendable-only refits.
3. **Concede scope in the reviewer's own words and commit to upfront framing.** The budget is
   model-relative and on common codes; the rule is a pooled heuristic with a stated held-out
   error, and what the heterogeneity costs a user is bounded (0.81 to 1.13 times at the
   corpus means). Put the absolute readings beside the relative ones. Give the coverage-aware
   rule as the number that makes "common codes only" usable.
4. **Accept the wording correction outright** and state the exact replacement sentence.
5. **Weave concrete revision promises into every point and close with a numbered checklist**
   so the reviewer and area chair can verify every commitment.

---

## 1. Reviewer 645r

Thank you for the close reading of our paper and for proposing two specific empirical checks: repeating the scaling analysis with $K_{95}$ constrained to its feasible range, and recomputing the co-occurrence budgets against the held-out real-data split. We ran both analyses. The main findings hold under each check, and we will incorporate both directly into the final version of the paper alongside your wording correction on conditional independence and a clearer scoping of our claims in the main text.

### 1. Feasible-range constraint ($K_{95} \le m$) and spendable-only bands

You are right to point out a flaw in how the submission extracted per-band budgets: fitting a three-parameter saturating curve to short visit-length bands allowed the fitted $K_{95}$ to exceed the maximum visit length $m$ on four of the 28 bands (where full sequential decoding is already reached at $K = m$). While Table 9 of the submission included a sensitivity row dropping those four bands (*"Budget inside the realised K range"*: $0.99 \, m^{0.55}$, clustered 95% CI $[0.31, 0.72]$, giving $3.87$ steps at MIMIC-III's $m = 11.82$), we agree that physically unrealizable extrapolations should not enter the primary regression.

To fix this cleanly for the final version, we replaced the saturating-curve fit with a **direct reading off the measured seed-mean recovery curve** (log-linearly interpolated across the first grid interval that crosses $0.95$, on a grid truncated at $m$). Under this direct reading, no curve is extrapolated, and the corpus-level budgets are nearly identical to the submission's Table 2 (Synthea $2.77$ vs. $2.19$, eICU $2.52$ vs. $2.33$, MIMIC-IV $3.44$ vs. $3.09$, MIMIC-III $3.91$ vs. $3.74$). Across the 28 visit-length bands, only one band (MIMIC-III 5–6 codes, which interpolates between nominal grid points $K=4$ and $K=8$ to $6.05$ against a realized step maximum of $5.55$) sits above its realized step ceiling, along with three 1–2 code bands whose realized average step counts are $1.1$–$1.6$.

Below are the scaling fits across all variants you requested (with 95% bootstrap CIs resampling bands and, in the next column, clustered by corpus):

| Scaling Regression Variant | Bands ($n$) | Fitted Rule | Band 95% CI on Exponent | Corpus-Clustered 95% CI | Predicted $K_{95}$ at $m = 11.82$ |
|---|---|---|---|---|---|
| Submission baseline (saturating-curve fit, all bands) | 28 | $1.38 \, m^{0.43}$ | $[0.29, 0.57]$ | $[0.22, 0.61]$ | $3.97$ |
| Submission Table 9 (saturating fit, spendable bands only) | 24 | $0.99 \, m^{0.55}$ | $[0.39, 0.68]$ | $[0.31, 0.72]$ | $3.87$ |
| **Direct curve reading, clamped at band max visit length** | **28** | **$1.51 \, m^{0.40}$** | **$[0.33, 0.48]$** | **$[0.28, 0.48]$** | **$4.06$** |
| **Direct curve reading, clamped at max realized step count** | **28** | **$1.23 \, m^{0.48}$** | **$[0.42, 0.54]$** | **$[0.42, 0.53]$** | **$4.06$** |
| Direct curve reading, dropping the 1 band above max visit length | 27 | $1.45 \, m^{0.41}$ | $[0.33, 0.50]$ | $[0.28, 0.50]$ | $3.98$ |
| **Direct curve reading, spendable bands only ($K_{95} \le K_{\max}^{\text{realized}}$)** | **24** | **$1.19 \, m^{0.49}$** | **$[0.41, 0.57]$** | **$[0.37, 0.59]$** | **$3.97$** |

In every feasible-range and spendable-only specification, the exponent's confidence interval stays strictly above $0$ and below $1$, and the predicted budget at MIMIC-III scale changes by less than $0.1$ steps ($3.97$ to $4.06$). In fact, restricting to the 24 spendable bands tightens the fit (log RMSE drops from $0.22$ to $0.16$) because the four dropped bands are predominantly 1–2 code visits that only realize two distinct step counts. **In the final version, we will adopt the feasible-range direct reading as our primary protocol throughout the paper and include the clamped and spendable-only regressions directly in the main scaling section.**

---

### 2. Recomputing co-occurrence budgets against the held-out real-data reference

Our evaluation pipeline already logged co-occurrence agreement against both the training split and the 1,000-patient held-out split ($1{,}306$ visits on MIMIC-III, $2{,}286$ on MIMIC-IV, $1{,}208$ on eICU, $4{,}474$ on Synthea). We originally used the training split in the main text because $\phi$-correlation has a finite-sample ceiling that drops when the reference split is small: scoring the real training split against the 1,000-patient held-out split yields a real-vs.-real ceiling of $0.675$ (MIMIC-III), $0.722$ (MIMIC-IV), $0.722$ (eICU), and $0.988$ (Synthea), compared to $0.941$ between disjoint halves of the MIMIC-III training split.

However, as you note, checking the held-out reference is essential to rule out training-set memorization—especially since our scrambled-marginals negative control (Appendix E) showed a $+0.109$ memorization lift against the training split versus $-0.014$ against the held-out split. When we recompute the normalized recovery curves and step budgets against the held-out reference (using the direct reading above), the budgets barely move:

| Corpus | Reference Split | Co-occ. at 1 Step | Co-occ. at Full Seq. | Recovery at 2 Steps | Recovery at 4 Steps | $K_{90}$ | **$K_{95}$** | $K_{99}$ |
|---|---|---|---|---|---|---|---|---|
| **Synthea** | Training | 0.852 | 0.980 | 0.94 | 1.00 | 1.94 | **2.77** | 3.81 |
| **Synthea** | Held-out | 0.852 | 0.969 | 0.97 | 1.02 | 1.91 | **1.98** | 2.65 |
| **eICU** | Training | 0.619 | 0.970 | 0.92 | 0.99 | 1.97 | **2.52** | 4.16 |
| **eICU** | Held-out | 0.421 | 0.709 | 0.92 | 0.99 | 1.97 | **2.59** | 3.94 |
| **MIMIC-IV** | Training | 0.748 | 0.971 | 0.85 | 0.97 | 2.53 | **3.44** | 6.89 |
| **MIMIC-IV** | Held-out | 0.553 | 0.710 | 0.87 | 0.98 | 2.37 | **3.02** | 4.93 |
| **MIMIC-III** | Training | 0.546 | 0.918 | 0.80 | 0.95 | 2.85 | **3.91** | 7.95 |
| **MIMIC-III** | Held-out | 0.367 | 0.632 | 0.79 | 0.95 | 2.93 | **4.17** | 10.01 |
| **MovieLens** | Training | 0.394 | 0.987 | 0.21 | 0.39 | 23.68 | **30.97** | 38.02 |
| **MovieLens** | Held-out | 0.392 | 0.950 | 0.23 | 0.42 | 21.60 | **29.02** | 37.42 |

Across all three hospital datasets, switching to the held-out reference shifts $K_{95}$ by less than half a step ($+0.07$ on eICU, $-0.42$ on MIMIC-IV, $+0.26$ on MIMIC-III), and four steps still recover $\ge 95\%$ of the sequential gain. Refitting the scaling regression across the held-out band budgets (for the 24 bands with $\ge 50$ held-out visits) yields $K_{95} = 1.63 \, m^{0.34}$ (band 95% CI $[0.24, 0.43]$, corpus-clustered $[0.14, 0.38]$, predicting $3.76$ steps at $m = 11.82$), and on the three hospital corpora alone yields $1.62 \, m^{0.37}$ (band CI $[0.26, 0.47]$, clustered $[0.18, 0.39]$, predicting $3.99$ steps). **We will add this held-out reference comparison table and the held-out scaling refit to the final version.**

---

### 3. Narrowing the "about four steps" framing and quantifying vocabulary coverage

We completely agree with your characterization: $K_{95}$ is a model-relative budget (measuring convergence to the checkpoint's own sequential ceiling) evaluated on the 200 most frequent codes, and "about four steps" is a result for common-code within-visit pairwise structure—not a universal EHR generation budget. While we included the absolute figures alongside the relative ones (e.g., on MIMIC-III, 4 steps reach $0.900$ vs. $0.918$ full-sequential and $0.941$ finite-sample real-vs.-real ceiling; on the 20 external clinical disease associations in Table 3, 4 steps reach $0.913$ vs. $0.924$) and noted the vocabulary dependence in Appendix E and O, **we will revise the Abstract, Introduction, and Section 4 to state upfront that $K_{95}$ is a model-relative, common-code budget and to explicitly list where four steps do not suffice** (rare codes, cross-visit longitudinal structure, or held-out likelihood, where the budget doubles).

To make the vocabulary-coverage dependence actionable rather than just a caveat, we also ran new step-grid evaluations on MIMIC-IV and eICU (3 generation seeds each) across the top $V \in \{100, 200, 500\}$ codes per visit-length band, matching our MIMIC-III ladder. Pooling all 69 band-by-coverage observations across the three hospital datasets yields a two-factor rule:
$$K_{95} = 1.45 \, m^{0.46} (V / 200)^{0.27}$$
with band-bootstrap 95% CIs of $[0.36, 0.56]$ on the visit-length exponent and $[0.15, 0.40]$ on the coverage exponent (corpus-clustered $[0.32, 0.56]$ and $[0.18, 0.34]$). At MIMIC-III scale ($m = 11.82$), this predicts $3.7$, $4.5$, and $5.8$ steps at $V = 100, 200,$ and $500$ codes. Moreover, visit length and coverage interact positively—the visit-length exponent increases from $0.26$ ($V=100$) to $0.45$ ($V=200$) to $0.67$ ($V=500$)—showing that wider vocabulary coverage adds less than a step on short visits ($m \le 5$) but roughly doubles the required steps on the longest visits ($m \ge 19$). **We will add this coverage-aware parameterization to Section 5.2.**

---

### 4. Scope of the transfer rule and independent corpora

We also agree with your assessment of the power-law fit: because the common-slope test across corpora is rejected ($p = 0.016$) and two of the three real datasets come from Beth Israel Deaconess (with eICU's 208 hospitals as the sole independent clinical hold-out), the pooled regression should be presented strictly as an **empirical baseline heuristic with a bounded held-out error**, rather than a universal law of diagnosis-code data. As noted in Appendix E, the practical cost of the between-corpus slope heterogeneity is bounded: at each corpus's mean visit length, the pooled fit and the corpus-specific fit differ by a factor of $0.81\times$ to $1.13\times$ (at most $1.32\times$ at any band under the direct reading, and $0.74\times$ to $1.21\times$ in the submission), which is within the leave-one-corpus-out error reported in Table 5. A leave-one-corpus-out jackknife yields an exponent interval of $[0.22, 0.58]$, consistent with our corpus-clustered bootstrap. While we do not have access to an additional non-ICU hospital dataset within the rebuttal window, **we will tone down the transfer claims in the Abstract, Introduction (Finding 3), and Section 5.2 to frame the pooled equation as an empirical starting heuristic across the studied corpora.**

---

### 5. Wording correction: "Conditionally independent" in one-step categorical decoding

Thank you for catching this. You are completely right: when $m$ codes are sampled without replacement via Gumbel-top-$b$ from a single categorical distribution at $K=1$, no code's logit conditions on any other sampled code's identity, but the resulting binary indicators are negatively coupled by the fixed count $m$ and sampling without replacement—so they are not conditionally independent. **We will correct this phrasing in Section 3 (line 231), Appendix A (line 836), and Appendix F (line 1303) to state that codes in the same block *"are drawn without replacement from a single un-updated distribution, so no code's draw conditions on the identity of other codes in the block."***

---

### 6. Downstream utility

We agree that a single train-on-synthetic mortality task on MIMIC-III (AUROC $0.814 \to 0.828$ at 4 steps $\to 0.829$ full-sequential, vs. $0.883$ on real data) is a sanity check rather than a broad validation of clinical utility. **We will state this limitation explicitly in the main text whenever the mortality experiment is referenced.**

---

### Summary of Revisions Committed for the Final Version
1. **Feasible-range budgets & spendable-band refits (Section 4, Section 5.2, Table 9):** Replace the unconstrained saturating-curve reading with the feasible-range direct curve reading ($K_{95} \le m$), and include the clamped and 24-band spendable-only regressions directly in Table 9 and Section 5.2.
2. **Held-out reference evaluation (Section 5.1, Appendix E, Table 9):** Add the training-vs.-held-out reference comparison table (with finite-sample real-vs.-real ceilings) and the held-out band scaling refit ($1.63 \, m^{0.34}$).
3. **Explicit scoping of "about four steps" & coverage rule (Abstract, Intro, Section 4, Section 5.2):** Frame $K_{95}$ upfront as a model-relative, metric-specific budget on common codes; add a dedicated paragraph detailing when 4 steps suffice and when more are required; and include the two-factor coverage scaling rule $K_{95} = 1.45 \, m^{0.46} (V/200)^{0.27}$.
4. **Reframed transfer heuristic (Abstract, Intro, Section 5.2):** Reframe the pooled power law as an empirical heuristic with bounded held-out error across the studied critical-care and synthetic corpora rather than a universal law.
5. **Exact sampling terminology (Section 3, Appendices A & F):** Replace "conditionally independent" for the count-matched categorical draw with the exact without-replacement conditioning statement.

---

## 2. Reviewer 3oUN

Thank you for your thorough review and constructive questions. We agree with each of the limitations you highlighted, and we ran additional analyses during the response period to address your questions directly—most notably extending the vocabulary-coverage sweep across all three hospital corpora to derive a joint scaling rule in both visit length $m$ and vocabulary coverage $V$, and evaluating per-corpus scaling exponents across all recovery thresholds.

*(Note on budget extraction: In response to Reviewer 645r, we also verified that reading $K_{95}$ directly off the measured recovery curves via log-linear interpolation—which prevents fitted curves from exceeding $m$—yields nearly identical results to the submission's saturating-curve fits: a pooled rule of $1.51 \, m^{0.40}$ with corpus-clustered CI $[0.28, 0.48]$ vs. the submission's $1.38 \, m^{0.43}$ with CI $[0.22, 0.61]$, and a MIMIC-III budget of $3.91$ vs. $3.74$. We report both below where relevant and will include these updates in the final version.)*

### 1. Parameterizing the step budget by both visit length ($m$) and scored codes ($V$)

To answer your second question directly, we generated new step-grid cohorts on MIMIC-IV and eICU (3 generation seeds each, matching the MIMIC-III protocol in Appendix E) and scored every full corpus and every visit-length band across the top $V \in \{100, 200, 500\}$ most frequent codes. 

At the corpus level, widening the evaluated vocabulary consistently increases the step budget across all three hospital datasets, with a corpus-level coverage exponent of $0.39$ on MIMIC-III, $0.16$ on MIMIC-IV, and $0.17$ on eICU:

| Corpus | $K_{95}$ at $V = 100 / 200 / 500$ Codes | Corpus Coverage Exponent | Per-Band Visit-Length Exponent at $V = 100 / 200 / 500$ (95% CI) |
|---|---|---|---|
| **MIMIC-III** | $2.95$ / $3.89$ / $5.55$ *(sub: $2.82 / 3.69 / 5.59$)* | $0.39$ | $0.34\,[0.06, 0.63]$ / $0.47\,[0.22, 0.71]$ / $0.72\,[0.54, 0.91]$ |
| **MIMIC-IV** | $3.05$ / $3.23$ / $3.96$ | $0.16$ | $0.07\,[-0.26, 0.39]$ / $0.36\,[0.26, 0.45]$ / $0.52\,[0.39, 0.65]$ |
| **eICU** | $2.03$ / $2.23$ / $2.68$ | $0.17$ | $0.37\,[0.09, 0.65]$ / $0.52\,[0.19, 0.85]$ / $0.79\,[0.37, 1.21]$ |

*(Single-training-seed direct readings shown for uniform comparison across the three corpora.)*

Pooling all 69 band-by-coverage observations across the three hospital corpora gives a two-parameter rule in mean visit length $m$ and scored vocabulary size $V$:
$$K_{95}(m, V) = 1.45 \, m^{0.46} \left(\frac{V}{200}\right)^{0.27}$$
with band-bootstrap 95% CIs of $[0.36, 0.56]$ on the $m$ exponent and $[0.15, 0.40]$ on the $V$ exponent (corpus-clustered CIs $[0.32, 0.56]$ and $[0.18, 0.34]$; log RMSE $0.31$). At MIMIC-III's mean visit length ($m = 11.82$), this formula gives **$3.7$, $4.5$, and $5.8$ steps** for the top 100, 200, and 500 codes.

Crucially, the table also reveals a strong positive interaction between visit length $m$ and vocabulary coverage $V$ (interaction coefficient $+0.25$, 95% CI $[0.13, 0.40]$): in every hospital corpus, the visit-length scaling exponent steepens as $V$ widens (pooled exponent rising from $0.26$ at $V=100$ to $0.45$ at $V=200$ and $0.67$ at $V=500$). Practically, widening coverage from 200 to 500 codes costs less than 1 extra step on short visits ($m \le 5$), but roughly doubles the required budget on long visits ($m \in [19, 25]$: from $6.2$ to $12.2$ steps on MIMIC-III and $8.2$ to $18.0$ steps on eICU). **We will add this joint $(m, V)$ rule, the per-corpus table above, and the $(m \times V)$ interaction finding to Section 5.2 and Appendix E/O of the final paper.**

---

### 2. Dependence on Beth Israel Deaconess bands (MIMIC-III/IV) and additional EHR validation

You are right that 16 of the 28 visit-length bands come from a single institution (8 from MIMIC-III and 8 from MIMIC-IV), leaving eICU (which pools 208 hospitals) as the only fully independent clinical hold-out corpus. That is why we used corpus-level resampling for our confidence intervals in Section 5.2 and claimed only an ordering of held-out errors in Table 5; a leave-one-corpus-out jackknife we ran for this rebuttal similarly preserves sublinearity ($[0.22, 0.58]$). We also re-verified all budgets against the 1,000 held-out patients rather than the training split: $K_{95}$ changes by under $0.5$ steps on every clinical corpus (eICU $2.52 \to 2.59$, MIMIC-IV $3.44 \to 3.02$, MIMIC-III $3.91 \to 4.17$) and refitting on held-out band budgets yields $1.63 \, m^{0.34}$ (clustered CI $[0.14, 0.38]$).

While we do not have access to an additional independent EHR dataset within the rebuttal window, Appendix K tests out-of-sample generalization on altered coding granularities held out of the fit—such as rolling MIMIC-III ICD-9 codes up to 3-digit categories (shrinking the vocabulary from $6{,}519$ to $1{,}210$), where the observed-to-predicted budget ratio is $1.01$ ($1.06$ under direct reading). **In the final version, we will explicitly frame the pooled scaling equation in the Abstract and main text as an empirical heuristic across the studied corpora rather than a universal law.**

---

### 3. Exponent sensitivity across recovery thresholds (90%, 95%, 99%) and corpora

In the submission, Table 8 reported how the pooled exponent rises with the recovery target ($0.32$, $0.43$, and $0.69$ at 90%, 95%, and 99%), while Table 4 checked per-corpus exponents only at the 95% target. To give the full picture you noted, we computed the per-corpus exponents across all three targets (shown below with least-squares $t$-intervals over each corpus's bands, matching Table 10):

| Recovery Target | Pooled (28 bands) | eICU (7 bands) | MIMIC-III (8 bands) | MIMIC-IV (8 bands) | Synthea (5 bands) |
|---|---|---|---|---|---|
| **90%** | $0.27\,[0.18, 0.36]$ | $0.33\,[0.06, 0.60]$ | $0.34\,[0.15, 0.52]$ | $0.23\,[0.15, 0.31]$ | $0.12\,[-0.28, 0.51]$ |
| **95%** | $0.40\,[0.30, 0.50]$ | $0.45\,[0.19, 0.70]$ | $0.47\,[0.23, 0.70]$ | $0.35\,[0.27, 0.43]$ | $0.18\,[-0.09, 0.45]$ |
| **99%** | $0.59\,[0.43, 0.75]$ | $0.79\,[0.59, 0.99]$ | $0.79\,[0.47, 1.10]$ | $0.45\,[0.15, 0.74]$ | $0.10\,[-0.95, 1.14]$ |

The pooled exponent excludes $0$ and $1$ at all three thresholds. At the individual corpus level, the upper confidence bound stays below $1.0$ for all four corpora at both 90% and 95%, and for eICU and MIMIC-IV at 99% (while MIMIC-III's 99% upper bound reaches $1.10$). **We will add this full target-by-corpus breakdown to Appendix E and state clearly in Section 5.2 how per-corpus sublinearity behaves at stricter recovery targets.**

---

### 4. Model size, cohort-size convergence, utility, privacy, subgroups, and runtime

We agree with your remaining points and will make sure each is highlighted clearly in the main text:
- **Cohort-size dependence:** Because $\phi$-correlation has not converged in sample size even at $50\text{k}$ visits, all comparisons in the paper are strictly size-matched. To quantify how cohort size affects recovery directly, we subsampled both the generated MIMIC-III cohorts and the real reference split to $100\%$, $50\%$, and $25\%$ of the training patient count ($N = 35{,}653$): the 4-step recovery share is $0.954$ at full size, $0.940$ at $N/2$, and $0.924$ at $N/4$. Smaller evaluation cohorts therefore require slightly more steps to clear the noise floor, which we will report in Appendix E.
- **Utility, privacy, and subgroup fidelity:** We will state more prominently in Section 5.1 that downstream utility is evaluated on a single mortality task as a sanity check, that standard privacy metrics sit at their floor across the step axis (Appendix P), and that evaluating co-occurrence fidelity stratified by patient demographic subgroups remains important future work.
- **Wall-clock efficiency:** Because our 11.7M-parameter model generates $10{,}000$ patients in $3.8\text{ s}$ (1 step), $7.2\text{ s}$ (4 steps), and $47.1\text{ s}$ (full sequential) on one A6000, the practical runtime savings apply primarily to larger autoregressive architectures like HALO ($2{,}039\text{ s} \to 548\text{ s}$ at block size 4). We will bring the full wall-clock timing table across all corpora into the paper alongside the HALO numbers.

---

### Summary of Revisions Committed for the Final Version
1. **Joint $(m, V)$ coverage scaling rule (Section 5.2, Limitations, Appendix E):** Add the multi-corpus vocabulary sweep ($V \in \{100, 200, 500\}$), the two-factor rule $K_{95} = 1.45 \, m^{0.46} (V/200)^{0.27}$, and the $(m \times V)$ interaction showing how rare/wider code coverage steepens the visit-length scaling on long visits.
2. **Full threshold-by-corpus exponent table (Section 5.2, Appendix E):** Include the 90%/95%/99% per-corpus exponent table to show where per-corpus sublinearity holds and where 99% intervals widen.
3. **Held-out reference & cohort-subsample checks (Appendix E):** Add the held-out reference budget table and the $N, N/2, N/4$ cohort-size sensitivity analysis.
4. **Clearer scoping in main text (Abstract, Intro, Section 5.1):** Frame the transfer rule explicitly as an empirical heuristic with bounded held-out error, and highlight the scope limits on common vs. tail codes, single-task utility, and subgroup fidelity in the main body.

---

## 3. Reviewer 4y3Q

Thank you for your thoughtful review and constructive questions. We agree with all four of your observations regarding the scope of $K_{95}$ and have run additional analyses—including a multi-corpus vocabulary coverage sweep and a full wall-clock throughput breakdown—to address each of your questions directly in the final version.

### Q1. Describing $K_{95}$ explicitly as a model-relative and metric-specific decoding budget

We completely agree and **will adopt your exact phrasing—defining $K_{95}$ as a *model-relative, metric-specific decoding budget*—in the Abstract, Introduction, and Section 4.** By construction, $R(K)$ normalizes between a single checkpoint's one-step score $Q(1)$ and its fully sequential ceiling $Q_{\text{full}}$ on a chosen metric $Q$, which allows us to compare convergence speed across corpora and model widths whose absolute ceilings differ. 

To ensure readers always see the absolute performance alongside the relative budget, we pair $K_{95}$ with absolute baselines:
- **Absolute ceiling comparison:** On MIMIC-III, 4 steps achieve $0.900$ co-occurrence agreement compared to the model's full-sequential ceiling of $0.918$ and the finite-sample real-vs.-real ceiling of $0.941$ (measured between two disjoint halves of the real training split).
- **External clinical metric:** On 20 pre-specified clinical disease associations from the medical literature (Table 3), which do not depend on our $\phi$ metric, agreement rises from $0.624$ (1 step) to $0.913$ (4 steps) versus $0.924$ (full sequential).
- **Held-out likelihood metric:** When $Q$ is changed from co-occurrence to held-out log-likelihood (Table 2, Section 5.2), $K_{95}$ roughly doubles across all clinical corpora (e.g., $3.74 \to 9.26$ on MIMIC-III), which is why we emphasize metric specificity and recommend doubling the co-occurrence budget when density estimation is the goal.

---

### Q2. How the recommended budget changes when prioritizing rare-code fidelity

When rare-code fidelity is a priority, a budget derived from the top 200 codes is too small, and the budget should be scaled up based on the target vocabulary coverage or frequency band. In Appendix O, partitioning the vocabulary into five frequency bands showed that while the most common band saturates near $4$ steps ($4.25$ on MIMIC-III, $3.88$ on MIMIC-IV), rarer frequency bands require $5.5$ to $14.6$ steps.

To turn this observation into a quantitative rule for the final version, we extended our vocabulary-coverage sweep ($V \in \{100, 200, 500\}$ most frequent codes) from MIMIC-III to MIMIC-IV and eICU across all visit-length bands (3 generation seeds each; budgets read directly off the recovery curves):
- **Corpus-level budgets at $V = 100 / 200 / 500$ codes:**
  - **MIMIC-III:** $2.95 \to 3.89 \to 5.55$ steps *(submission saturating fit: $2.82 \to 3.69 \to 5.59$)*
  - **MIMIC-IV:** $3.05 \to 3.23 \to 3.96$ steps
  - **eICU:** $2.03 \to 2.23 \to 2.68$ steps
- **Joint scaling rule in visit length ($m$) and vocabulary coverage ($V$):** Pooling all 69 band-by-coverage points across the three hospital datasets yields:
  $$K_{95}(m, V) = 1.45 \, m^{0.46} \left(\frac{V}{200}\right)^{0.27}$$
  with a corpus-clustered 95% CI of $[0.18, 0.34]$ on the coverage exponent (predicting $3.7$, $4.5$, and $5.8$ steps at $V = 100, 200, 500$ for MIMIC-III's $m = 11.82$).
- **Interaction on long visits:** Furthermore, vocabulary coverage interacts with visit length: the visit-length exponent increases from $0.26$ ($V=100$) to $0.45$ ($V=200$) to $0.67$ ($V=500$). Thus, capturing rarer codes (widening from 200 to 500 codes) adds under 1 step for short visits ($m \le 5$), but roughly doubles the needed steps for long, complex admissions ($m \ge 19$). **We will add this joint $(m, V)$ coverage formula and practical guidance for rare-code applications to Section 5.2 and Table 6.**

---

### Q3. Testing on additional independent institutions and generator architectures

We agree that having two of our three hospital corpora from Beth Israel Deaconess (MIMIC-III and MIMIC-IV, with eICU's 208 hospitals as the independent clinical dataset) limits the generalizability of the pooled regression. While we cannot onboard a new hospital dataset during the rebuttal period, we performed two additional checks to strengthen the existing evidence and will reframe the transfer claim accordingly:
1. **Held-out reference & feasible-range verification:** Re-scoring all generated cohorts against the 1,000-patient held-out split (instead of the training split) shifts $K_{95}$ by less than $0.5$ steps on every clinical dataset (eICU $2.52 \to 2.59$, MIMIC-IV $3.44 \to 3.02$, MIMIC-III $3.91 \to 4.17$), and constraining all band budgets strictly to their feasible range ($K_{95} \le m$) gives $1.51 \, m^{0.40}$ (clustered CI $[0.28, 0.48]$).
2. **External architectures:** Beyond our any-order transformer and its $4\times$ width sweep (Table 11), Appendix M tests the independently trained, published **HALO** architecture (Theodorou et al., 2023) using its own weights and sampler, showing the same co-occurrence collapse ($0.799 \to 0.036$) when too many vocabulary positions are committed in parallel while per-code rates stay high ($0.989 \to 0.919$). Appendix F also evaluates a variational autoencoder with a latent diffusion sampler ($0.639$–$0.660$ co-occurrence at 1 step) and a retrained per-visit medGAN baseline. **In the final version, we will explicitly present the scaling equation as an empirical heuristic across the studied datasets rather than a universal law, and highlight the external HALO and latent-diffusion results more clearly in the main text.**

---

### Q4. Reporting absolute generation time and throughput alongside head calls

That is a very helpful suggestion. Our evaluation logs recorded wall-clock generation time for every cohort on a single NVIDIA A6000 GPU. Below is the absolute generation time (in seconds per $10{,}000$ generated patients, averaged over seeds, with full-sequential step count $K=m_{\max}$ in parentheses) and the corresponding patient throughput:

| Decoding Steps ($K$) | eICU (s / 10k pts) | MIMIC-III (s / 10k pts) | MIMIC-IV (s / 10k pts) | Synthea (s / 10k pts) | MovieLens (s / 10k pts) |
|---|---|---|---|---|---|
| **1 step** | 2.5 s *(4,000 pts/s)* | 3.8 s *(2,630 pts/s)* | 8.0 s *(1,250 pts/s)* | 7.0 s *(1,430 pts/s)* | 20.9 s *(480 pts/s)* |
| **2 steps** | 3.5 s *(2,860 pts/s)* | 5.0 s *(2,000 pts/s)* | 10.8 s *(925 pts/s)* | 8.0 s *(1,250 pts/s)* | 26.6 s *(375 pts/s)* |
| **4 steps** | **4.8 s *(2,080 pts/s)*** | **7.2 s *(1,390 pts/s)*** | **16.0 s *(625 pts/s)*** | **10.1 s *(990 pts/s)*** | **38.8 s *(260 pts/s)*** |
| **8 steps** | 7.6 s *(1,315 pts/s)* | 11.7 s *(855 pts/s)* | 26.7 s *(375 pts/s)* | 13.4 s *(745 pts/s)* | 62.1 s *(160 pts/s)* |
| **Full sequential** | 31.0 s ($K=73$) | 47.1 s ($K=39$) | 102.9 s ($K=39$) | 18.9 s ($K=18$) | 249.8 s ($K=40$) |

At $K = 4$ steps, our model generates the entire MIMIC-III training cohort size ($35{,}653$ patients) in **$26\text{ seconds}$** ($1{,}390$ patients/s), compared to **$168\text{ seconds}$** ($212$ patients/s) for full sequential decoding—a **$6.5\times$ wall-clock speedup**. On the larger published HALO checkpoint (Appendix M), generating $4{,}000$ patients ($5{,}082$ visits) takes **$2{,}039\text{ s}$** ($2.5$ visits/s, $425$ head calls/visit) with its standard sequential sampler versus **$548\text{ s}$** ($9.4$ visits/s, $103$ head calls/visit) at block size 4, a **$3.7\times$ speedup** with no resolvable drop in co-occurrence quality. **We will add this full wall-clock timing and throughput table to the final version and include the MIMIC-III runtime column directly in Table 3 of the main text.**

---

### Summary of Revisions Committed for the Final Version
1. **Model-relative, metric-specific framing (Abstract, Intro, Section 4):** Explicitly define $K_{95}$ as a model-relative, metric-specific decoding budget alongside its absolute ceilings.
2. **Rare-code & vocabulary-coverage scaling (Section 5.2, Table 6):** Add the multi-corpus vocabulary sweep ($V \in \{100, 200, 500\}$), the joint formula $K_{95} = 1.45 \, m^{0.46} (V/200)^{0.27}$, and explicit guidance on how rare-code priorities and long visits require larger budgets.
3. **Absolute runtime and throughput (Section 5.1, Table 3, Appendix M):** Add the wall-clock generation time and throughput table across all corpora and include runtime directly in Table 3.
4. **Clearer scoping of transferability & utility (Abstract, Section 5.1, Section 5.2):** Frame the cross-corpus power law as an empirical heuristic with stated held-out error, include the held-out reference and feasible-range checks, and state upfront that downstream utility is evaluated on a single sanity-check task.

---

## 4. Reviewer NAaf

Thank you for your constructive feedback on the paper's organization and presentation, and for your questions on how these findings apply to broader healthcare coding settings. We agree with all five of your restructuring suggestions—they will make the main text much easier to read and put the practical takeaways front and center. Below, we detail the exact changes we will make to the main paper and answer your three questions on scope.

### Restructuring and Clarifying the Main Paper

1. **Streamlining Section 3 (Model) by moving architectural details to the Appendix:**
   We agree that Section 3 is currently too dense with implementation specifics. **In the final version, we will move the layer widths, transformer head counts, embedding normalization details, and the parameterization of the three auxiliary heads (continuation, visit code count, and demographics) to Appendix D/F.** In their place, Section 3 will give a concise, intuitive explanation of the core mechanism: a single checkpoint trained with random subset masking that emits a visit's diagnosis codes in $K$ blocks of size $\approx m/K$, re-conditioning on all previously emitted codes between blocks so that varying $K$ at inference time cleanly interpolates between one-shot ($K=1$) and one-code-per-step ($K=m$) generation.

2. **Clarifying how synthetic diagnosis records are used and how our approach differs from existing work (Sections 1 & 2):**
   **We will expand the Introduction and Related Work to explain the practical workflow clearly:** synthetic EHR cohorts are generated to enable data sharing when patient privacy restricts access to raw records, supporting downstream tasks like developing clinical phenotyping rules, testing cohort-selection queries, and training risk-prediction models. All of these tasks rely on realistic *combinations* of diagnoses within a visit (for instance, ensuring that diabetic nephropathy co-occurs appropriately with diabetes and chronic kidney disease). Existing synthetic EHR generators lock in their decoding granularity by architecture—either emitting an entire visit in a single unconditioned step (like medGAN or EHRDiff, which breaks within-visit co-occurrence) or generating one code/position at a time (like HALO or SynTEG, which requires hundreds of sequential forward passes). Our approach decouples training from decoding granularity, allowing a practitioner to choose the number of decoding steps $K$ needed for their target fidelity and speed.

3. **Bringing computational runtime and throughput results into the main text (Section 5.1 & Table 3):**
   We completely agree that showing runtime and quality side by side in the main text makes the practical trade-off much clearer. **We will add wall-clock generation time directly into Table 3 in Section 5.1 and bring the cross-corpus timing comparison into the main Results section:**
   - On **MIMIC-III** (one A6000 GPU, per $10{,}000$ patients), **1-step**, **4-step**, and **fully sequential ($K=39$)** generation take **$3.8\text{ s}$**, **$7.2\text{ s}$**, and **$47.1\text{ s}$**, achieving co-occurrence agreement of **$0.546$**, **$0.900$**, and **$0.918$**, and clinical disease-association agreement of **$0.624$**, **$0.913$**, and **$0.924$**. Four steps therefore capture $95\%$ of the co-occurrence gain and $96\%$ of the clinical association gain while running **$6.5\times$ faster** than full sequential decoding ($26\text{ s}$ vs. $168\text{ s}$ for the full $35{,}653$-patient cohort).
   - Across the other corpora (seconds per $10{,}000$ patients at $1$, $2$, $4$, $8$, and full steps): **eICU** takes $2.5, 3.5, 4.8, 7.6,$ and $31.0\text{ s}$; **MIMIC-IV** takes $8.0, 10.8, 16.0, 26.7,$ and $102.9\text{ s}$; **Synthea** takes $7.0, 8.0, 10.1, 13.4,$ and $18.9\text{ s}$.
   - On the larger published **HALO** checkpoint (Appendix M), block-4 decoding reduces generation time for $4{,}000$ patients from **$2{,}039\text{ s}$** ($425$ head calls/visit) to **$548\text{ s}$** ($103$ calls/visit)—a **$3.7\times$ speedup**—with no resolvable loss in co-occurrence ($0.801$ vs. $0.799$).

4. **Expanding the mortality-prediction discussion in the main text (Section 5.1 & Table 3):**
   Instead of leaving the downstream utility numbers in Appendix N, **we will bring the mortality-prediction results into Section 5.1 and Table 3.** Specifically, we will explain that training a standard recurrent mortality classifier on synthetic MIMIC-III patients and testing on the $1{,}000$ real held-out patients yields an AUROC of **$0.814$** (1-step), **$0.828$** (4-step), and **$0.829$** (fully sequential), compared to **$0.883$** when trained on real training data (majority-class baseline $0.633$). Moving from 1 step to 4 steps closes roughly $20\%$ of the gap to real data and matches the fully sequential model ($0.828$ vs. $0.829$), while we also note transparently that this is a single-task sanity check and that the remaining gap to real data reflects cross-visit longitudinal structure that within-visit decoding steps cannot fix.

5. **Clarifying when four steps are sufficient in practice—and when they are not (Section 5 & Section 6):**
   **We will add a dedicated "Practical Guidance and Scope" subsection in the main text** clearly delineating the two regimes:
   - *When ~4 steps suffice:* Cohort-level analyses, exploratory tool development, and phenotyping or cohort-selection rules built around common comorbidities (the top ~200 diagnoses), where 4 steps recover $95\%$ of within-visit pairwise structure at a fraction of sequential cost.
   - *When ~4 steps do not suffice:*
     1. **Rare diseases and tail codes:** As shown in Appendix O and our extended multi-corpus vocabulary sweep ($K_{95} = 1.45 \, m^{0.46} (V/200)^{0.27}$), widening coverage from 100 to 500 codes roughly doubles the required step budget on MIMIC-III ($2.95 \to 5.55$ steps), and rarer frequency bands need $5.5$–$14.6$ steps.
     2. **Density estimation / held-out likelihood:** Reaching $95\%$ of sequential held-out log-likelihood requires roughly twice as many steps ($8$–$9$ steps on MIMIC-III/IV).
     3. **Longitudinal trajectories across visits:** Increasing within-visit decoding steps only affects how a single encounter's codes are drawn; cross-visit code repetition remains $3.4\times$ under-generated even at full sequential decoding (Appendix N) and requires architectural changes to the history encoder rather than more within-visit steps.

---

### Answers to Your Additional Questions

- **Q1. How might this apply to insurance claims data?**
  While our experiments use hospital EHRs, the underlying structure of an encounter in administrative claims data (an unordered set of diagnosis codes billed on a claim or encounter) and the conditional-independence bottleneck of parallel decoding are identical. Moreover, claims studies frequently aggregate diagnoses into 3-digit ICD categories or clinical comorbidity groups. In Appendix K, we tested rolling MIMIC-III's vocabulary up to 3-digit ICD-9 categories (reducing vocabulary size from $6{,}519$ to $1{,}210$), and found that our scaling rule predicted its step budget accurately (observed-to-predicted ratio of $1.01$). However, because outpatient claims typically have fewer codes per claim line than ICU admissions ($m \approx 2$–$4$ vs. $10$–$12$) and different billing incentives, we would expect the required step budget on outpatient claims to sit toward the lower end of our curve ($2$–$3$ steps), which we will note as a natural extension in the final paper.

- **Q2. Would these findings apply to other diagnosis coding systems, such as ICD-10?**
  We did not evaluate ICD-10 directly (we restricted MIMIC-IV and eICU to ICD-9-CM to keep vocabularies comparable across corpora), so an exact ICD-10 budget requires direct measurement. However, two findings in our paper indicate how moving to ICD-10's finer granularity would behave: first, Synthea uses SNOMED CT condition codes rather than ICD-9 and still exhibits the same rapid saturation; second, our new multi-corpus vocabulary-coverage rule ($K_{95} \propto m^{0.46} V^{0.27}$) and the 3-digit ICD-9 rollup check in Appendix K show that when a coding system splits conditions into finer, rarer codes, the budget for a fixed top-$V$ set follows mean visit length $m$, whereas covering the wider tail of finer ICD-10 codes will require scaling the budget upward with $V$. **We will add a discussion of ICD-10 granularity to the final version.**

- **Q3. Would these findings also apply to non-diagnostic codes, such as procedure or medication codes?**
  The decoding tradeoff itself applies to any discrete clinical code set (such as ICD-9/CPT procedures or RxNorm/ATC medications) where items within the same encounter co-occur strongly (e.g., bundled lab panels, multidrug regimens, or surgical procedures paired with anesthesia). However, as our non-clinical MovieLens control demonstrates (Appendix H), whether the recovery curve has a sharp knee around a few steps depends on the correlation structure of the domain. Because procedure and medication sets can have stronger deterministic bundles or different set-size distributions than diagnoses, we recommend using our 4-decode check (which takes under a minute on a trained checkpoint) to verify the knee on procedure and medication vocabularies rather than extrapolating the diagnosis-code formula blindly. **We will include this point in the discussion.**

---

### Summary of Revisions Committed for the Final Version
1. **Concise Section 3 (Model):** Move layer dimensions, head counts, normalization details, and the three auxiliary heads to the Appendix so Section 3 focuses clearly on blockwise any-order decoding.
2. **Clearer context & motivation (Sections 1 & 2):** Explain how synthetic EHRs are used in practice (phenotyping, cohort selection, risk modeling) and how blockwise decoding bridges one-shot and one-code-per-step architectures.
3. **Runtime & mortality utility in the main text (Section 5.1 & Table 3):** Add wall-clock runtime/throughput and the mortality AUROC progression ($0.814 \to 0.828 \to 0.829$ vs. $0.883$ real) directly into Table 3 and Section 5.1.
4. **Practical scope guide (Sections 5 & 6):** Add a clear breakdown of when ~4 steps are sufficient (common-code cohort structure) and when they are not (rare codes, held-out likelihood, longitudinal cross-visit patterns), along with discussion of claims data, ICD-10, and non-diagnostic code families.

---

## 5. Before posting

- **eICU "pools 208 hospitals"** (645r, point 4; 3oUN, point 2; 4y3Q, Q3): the eICU-CRD
  description; confirm it is the figure you want quoted.
- **One-training-seed note** (3oUN, point 1): the ladder's 200-code budgets are train seed
  0 only under the direct reading, so MIMIC-IV reads 3.23 against the submission's Table 2
  value of 3.09 (saturating fit) and 3.44 on two training seeds; the text says so below the
  table.
- **Each box commits to concrete final-version updates** both inline per point and in a
  numbered summary checklist at the bottom of each response.
- **Version check**: every table, section and appendix reference maps to the submitted PDF,
  and the submission's saturating-fit numbers are quoted beside the direct-reading ones
  wherever a reviewer could compare.
- **Character counts**: all four boxes are between ~7,500 and ~11,500 characters, well under
  the 30,000-character OpenReview box limit.
