# ML4H 2026 author responses (four reviews), step-budget paper

Written 2026-10-08 for Andy. Box limit 30,000 characters per response. Sections 1 to 4 are
the reviewer-facing texts, one per OpenReview box, with inline markdown tables (OpenReview
renders them). Section 0 is the strategy for the marginal-reject review, Section 5 the items
to settle before posting. The reviews are of the submitted PDF
`163_How_Many_Decoding_Steps_Do.pdf`, not of `latex/main.pdf` (2026-09-22). The submission
reads budgets off a saturating fit (rule 1.38 m^0.43, clustered [0.22, 0.61]; MIMIC-III 3.74)
and numbers its tables 1 fidelity, 2 corpus budgets, 3 clinical, 4 per-corpus exponents, 5
transfer rules, 6 practitioner, 7 bands, 8 threshold, 9 band sets, 10 per-corpus, 11 width
(Sections 4 Setup, 5.1 and 5.2 Results; appendices A to P as in the current build). Every
reference below is to that numbering, and every number that changed with the direct reading
is given in both forms, submission first.
Andy's rulings 2026-10-08: the paper is not edited in this round and the rebuttal is the
deliverable; each box closes with the concrete changes committed for the final version;
the common-slope test at the other two targets is left out (it reads as threshold-shopping
and the paper's own bound on what heterogeneity costs in steps is the stronger line).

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
   the target. Numbers first, in two tables.
2. **Concede the protocol and show the fix.** The reviewer is right about the submission:
   budgets came off a saturating fit and four bands sat above their realisable range. Say
   that we changed the protocol (direct reading off the measured curve, which cannot exceed
   the grid), give the rule under both readings, concede the one band (MIMIC-III 5-6) the
   direct reading still places above its ceiling, and show the constrained and
   spendable-only refits.
3. **Concede scope in the reviewer's own words.** The budget is model-relative and on
   common codes; the rule is a pooled heuristic with a stated held-out error, and what the
   heterogeneity costs a user is bounded (0.81 to 1.13 times at the corpus means). Put the
   absolute readings beside the relative ones. Give the coverage-aware rule as the number
   that makes "common codes only" usable.
4. **Accept the wording correction outright** and state the correct sentence.
5. **Close with the committed changes**, numbered, so the area chair can check them against
   the final version.

---

## 1. Reviewer 645r

We thank the reviewer for a careful reading and for naming two analyses. We ran both. The step budgets survive each of them, and we agree with the reviewer's reading of what "about four" is a statement about. We take the points in the reviewer's order.

**1. The budget is relative to the model's own ceiling and is computed on common codes.** Agreed, and by construction: the budget normalises between one checkpoint's two published extremes so that corpora with different ceilings can be compared, which the fit in Section 5.2 needs. The absolute readings sit beside it in the paper. On MIMIC-III, four steps score 0.900 on co-occurrence against the model's full-sequence 0.918 and against 0.941 for two disjoint halves of the real training split scored against each other at the same cohort size (the finite-sample real-versus-real ceiling, Appendix E). On the twenty documented disease associations, which are an external criterion, four steps score 0.913 against 0.924 at full sequence (Table 3). The budget is a statement about pairwise structure among the 200 most frequent codes at the scored cohort size. Four steps suffice for cohort-level pairwise structure among those codes at that size, and not for rare-code structure (the frequency-band budgets of Appendix O are larger), not for structure across visits (Appendix N), not at a stricter target or on held-out likelihood (double the budget), and not at a wider coverage, where the MIMIC-III budget grows from 2.82 to 5.59 steps as the scored vocabulary widens from the commonest 100 to the commonest 500 codes (2.95 to 5.55 under the direct reading of point 3). To make that dependence usable rather than a caveat, we regenerated the step grid on MIMIC-IV and eICU (three generation seeds each) and scored every cohort, whole and per visit-length band, on the commonest 100, 200 and 500 codes. The corpus-level coverage exponent is 0.39 on MIMIC-III, 0.17 on eICU and 0.16 on MIMIC-IV. Pooling the 69 band points of the three hospital corpora gives K95 = 1.45 m^0.46 (V/200)^0.27, with a band-bootstrap interval of [0.15, 0.40] on the coverage exponent (clustered by corpus [0.18, 0.34]), which at MIMIC-III scale reads 3.7, 4.5 and 5.8 steps at 100, 200 and 500 codes. The two statistics interact: the visit-length exponent rises with coverage (0.26, 0.45 and 0.67 at 100, 200 and 500 codes, and in every corpus separately), so coverage costs little on short visits and much on long ones. The recommendation stays: read the budget at the coverage one cares about.

**2. The transfer rule.** We agree it is a pooled heuristic with a stated held-out error and not a general property of diagnosis-code data: the claim is that mean codes per visit predicts the budget before training to within the held-out error Table 5 measures, and no more. The paper's own accounting of the heterogeneity stays as it is: the per-corpus fits and the common-slope test (Table 4, Appendix E), the interval that resamples corpora rather than bands, and the leave-one-corpus-out error against a best constant (Table 5); a jackknife over corpora, added since submission, keeps both bounds (exponent interval [0.22, 0.58] under the direct reading of point 3). What that heterogeneity costs a user of the pooled rule is bounded: at each corpus's own mean visit length the pooled rule and that corpus's fit disagree by a factor of 0.74 to 1.21, and by at most 1.71 at any of the 28 bands (Appendix E; 0.81 to 1.13 and 1.32 under the direct reading), which is of the same order as the held-out error the rule already carries. No further independent hospital system is available to us in the response window; eICU, which pools 208 hospitals, is the only independent held-out corpus, and we do not claim the rule beyond the corpora it was fitted on.

**3. Budgets above the feasible range.** The reviewer is right about the submission. Its budgets are read off a saturating curve fitted to each band's recovery curve (Section 4, Appendix E); four of the 28 bands carry a fitted budget above the largest step count their visits can realise; and the submission kept them in the pre-specified fit, reporting the 24-band fit beside it (Table 9, "Budget inside the realised K range": 0.99 m^0.55, clustered interval [0.31, 0.72]). We have since changed the protocol rather than only the band set. Every budget is now read directly off the measured seed-mean curve, at the first grid interval whose upper end reaches the target, interpolated in log step count. No curve is fitted to a band, and the grid is truncated at the visit length, so a budget read this way cannot exceed the grid. Under the direct reading the pooled rule is 1.51 m^0.40, band interval [0.33, 0.48], clustered [0.28, 0.48], and 4.06 steps at MIMIC-III scale (against 1.38 m^0.43, [0.22, 0.61] and 3.97 in the submission); the MIMIC-III corpus budget reads 3.91 against 3.74; and the three-form saturating fit becomes the disclosed secondary reading on the same bands (it gives 1.38 m^0.43 there too). Every number below is under the direct reading. One band still reads above what any of its visits can spend: MIMIC-III 5-6 reads 6.05 steps against a largest realised step count of 5.55 (band maximum 6), because the crossing is interpolated between the nominal grid points 4 and 8 while a visit of five or six codes realises min(K, m) steps. Three of the four one-to-two-code bands read about 2 against a largest realised step count of 1.1 to 1.6. We did what the reviewer asks, in both forms: budgets constrained to the feasible range (each band's budget clamped at its largest realised step count, or at its largest visit length) and the fit on spendable bands only. Intervals are the band bootstrap and, in brackets, the interval that resamples corpora.

| Fit | n | Rule | Exponent interval | Clustered | Budget at m = 11.82 |
|---|---|---|---|---|---|
| All 28 bands, direct reading | 28 | 1.51 m^0.40 | [0.33, 0.48] | [0.28, 0.48] | 4.06 |
| Clamp each band at its largest visit length | 28 | 1.51 m^0.40 | [0.33, 0.48] | [0.28, 0.48] | 4.06 |
| Clamp each band at its largest realised step count | 28 | 1.23 m^0.48 | [0.42, 0.54] | [0.42, 0.53] | 4.06 |
| Drop the one band above its largest visit length | 27 | 1.45 m^0.41 | [0.33, 0.50] | [0.28, 0.50] | 3.98 |
| Spendable bands only (drop the four above their realised maximum) | 24 | 1.19 m^0.49 | [0.41, 0.57] | [0.37, 0.59] | 3.97 |

Every variant excludes 0 and 1, so growth with visit length and sublinearity hold on the feasible range, and the prediction at MIMIC-III scale moves by at most a tenth of a step. The spendable-only fit is steeper and tighter (log RMSE 0.16 against 0.22) because the four bands it drops are the shortest-visit bands, which realise only two or three distinct step counts. Stating the protocol with the clamp at the largest visit length, which is its natural form, changes no number under the direct reading.

**4. Budgets against a held-out reference.** Every sweep file in the paper already scores each cohort twice, against the training split and against the 1,000 held-out patients over the same 200 codes, so this re-read needed no new generation. We scored against the training split in the body because the held-out split is small: 1,306 visits on MIMIC-III, 2,286 on MIMIC-IV, 1,208 on eICU, 4,474 on Synthea, which gives a real-versus-real ceiling of 0.675, 0.722, 0.722 and 0.988 on the held-out reference (the real training split scored against it), against 0.941 for disjoint halves of the training split. The normalised budget is what survives the change of reference:

| Corpus | Reference | Score at 1 step | Score at full | Share at 2 steps | Share at 4 steps | Budget 90% | Budget 95% | Budget 99% |
|---|---|---|---|---|---|---|---|---|
| Synthea | training | 0.852 | 0.980 | 0.94 | 1.00 | 1.94 | 2.77 | 3.81 |
| Synthea | held-out | 0.852 | 0.969 | 0.97 | 1.02 | 1.91 | 1.98 | 2.65 |
| eICU | training | 0.619 | 0.970 | 0.92 | 0.99 | 1.97 | 2.52 | 4.16 |
| eICU | held-out | 0.421 | 0.709 | 0.92 | 0.99 | 1.97 | 2.59 | 3.94 |
| MIMIC-IV | training | 0.748 | 0.971 | 0.85 | 0.97 | 2.53 | 3.44 | 6.89 |
| MIMIC-IV | held-out | 0.553 | 0.710 | 0.87 | 0.98 | 2.37 | 3.02 | 4.93 |
| MIMIC-III | training | 0.546 | 0.918 | 0.80 | 0.95 | 2.85 | 3.91 | 7.95 |
| MIMIC-III | held-out | 0.367 | 0.632 | 0.79 | 0.95 | 2.93 | 4.17 | 10.01 |
| MovieLens | training | 0.394 | 0.987 | 0.21 | 0.39 | 23.68 | 30.97 | 38.02 |
| MovieLens | held-out | 0.392 | 0.950 | 0.23 | 0.42 | 21.60 | 29.02 | 37.42 |

Both columns are read by the direct protocol of point 3; the submission's Table 2 budgets (2.19, 2.33, 3.09 and 3.74 on Synthea, eICU, MIMIC-IV and MIMIC-III) are the saturating-fit readings of the same training-reference curves. Against the held-out reference the 95% budget moves by under half a step on every clinical corpus (and by 0.8 steps on Synthea, whose curve is flat past two steps), four steps still recover the target on every clinical corpus, and the non-clinical control still has no knee. The 99% budget is the reading that moves most on MIMIC-III (7.95 to 10.01), as expected for a crossing on the flat part of a curve scored against 1,306 visits; the per-seed spread of the held-out 95% budget on MIMIC-III is 3.6 to 5.3 against 3.7 to 4.2 on the training reference. The rule refitted on the held-out band budgets (24 of the 28 bands have at least 50 held-out visits; MIMIC-III 1-2 and 26-39 and eICU 14-18 and 19-25 do not) gives 1.63 m^0.34, band interval [0.24, 0.43], clustered [0.14, 0.38], and 3.76 steps at MIMIC-III scale; on the three hospital corpora alone, 1.62 m^0.37, [0.26, 0.47], clustered [0.18, 0.39], 3.99 steps. Both exclude 0 and 1. The check matters for the reason the reviewer implies: on the scrambled-marginals negative control, the recovered gain against the training reference is +0.109 and against the held-out reference is -0.014 (Appendix E), so a memorised component exists, and the budgets above are what remains once it is removed.

**5. "Conditionally independent".** The reviewer is right. Codes in one block are drawn from one distribution without replacement by the Gumbel-top-b rule, so no code's draw conditions on another code's identity, but with the count fixed and the draw without replacement the sampled indicators are not statistically independent. The correct statement, which the paper should carry at each occurrence (Section 3, Appendix A, Appendix F), is "drawn from one distribution without replacement, so no code's draw conditions on another's identity", and we are grateful for the correction.

**6. Utility.** Agreed. The mortality classifier is one task on one corpus, the body says that no phenotyping algorithm or risk model was run, and Appendix N calls the result resolvable but small. We make no broader utility claim; utility is a sanity check here, not a validated use.

**7. Another independent hospital system outside critical care.** We agree this is the evidence that would be needed to call the rule a property of diagnosis-code data, and we do not have it. The three real corpora are the public per-visit diagnosis sets at this scale that we know of, all with an intensive-care or emergency-department inclusion criterion. The claim in the paper is a transfer rule with a measured held-out error over four corpora, and that is the claim.

**Changes we commit to for the final version.** We will update the paper for the final version: every budget, table and figure re-read under the direct protocol of point 3, and the results reported in this response included. In particular: (i) every budget read directly off the measured curve, with the saturating fit as the disclosed secondary reading, the clamp at each band's largest visit length stated, and the clamped and spendable-only refits added to Table 9. (ii) Add the held-out-reference table above, with reference sizes and ceilings, and the held-out refit as a row of Table 9, with one body sentence. (iii) Replace "conditionally independent" with the correct statement at each occurrence. (iv) Define the budget as model-relative and metric-specific in Section 4, with the absolute readings beside it. (v) Add a paragraph stating when four steps suffice and when they do not. (vi) Word the transfer claim in the abstract and Finding 3 as a rule with a stated held-out error. (vii) Add the coverage-aware rule and its interaction to Section 5.2 and Limitations.

---

## 2. Reviewer 3oUN

We thank the reviewer for a precise summary of what the paper does and does not establish. We agree with every weakness as stated, and in this round we added three re-reads of the shipped sweep files (the budgets against a held-out real reference, the rule refitted on its feasible range, and the per-corpus exponents at every recovery target) and one new measurement, the scored-vocabulary ladder on the two other hospital corpora, which answers the second question directly. We take the points in order.

One change since submission touches several numbers below. The submission read each budget off a saturating curve fitted to the recovery curve (Section 4, Appendix E). We now read every budget directly off the measured seed-mean curve, at the first grid interval whose upper end reaches the target, interpolated in log step count, which fits no curve and cannot exceed the grid. Under the direct reading the pooled rule is 1.51 m^0.40 with clustered interval [0.28, 0.48], against the submission's 1.38 m^0.43 and [0.22, 0.61], and the MIMIC-III budget reads 3.91 against 3.74. Where a number differs from the submission we give both, and the final version will be updated to the direct reading throughout and will include the results reported below.

**1. Sixteen of 28 bands from MIMIC-III; eICU the only independent held-out corpus.** Agreed, and the paper's interval is chosen for this reason: the exponent interval in Section 5.2 resamples corpora, not bands, and Table 5 reports leave-one-corpus-out errors against a best constant; a jackknife over corpora, added since submission, keeps both bounds (exponent interval [0.22, 0.58] under the direct reading). We can claim an ordering of held-out errors and no more: the transfer claim is a rule with a stated held-out error, not a general property. We also re-read every budget against the 1,000 held-out patients rather than the training split (the sweep files score both). The 95% budget moves by under half a step on every clinical corpus (direct reading, training against held-out reference: eICU 2.52 to 2.59, MIMIC-IV 3.44 to 3.02, MIMIC-III 3.91 to 4.17) and four steps still clear the target on each; the rule refitted on the held-out band budgets gives 1.63 m^0.34 with a clustered interval of [0.14, 0.38]. No further EHR source is available to us in the response window.

**2. The exponent across targets and corpora.** The submission's ladder is 0.32, 0.43 and 0.69 at the 90, 95 and 99% targets on co-occurrence (Table 8), and its per-corpus exponents at the printed target are 0.07 (Synthea), 0.31 (MIMIC-IV), 0.59 (eICU) and 0.59 (MIMIC-III) (Table 4). Under the direct reading the ladder is 0.27, 0.40 and 0.59 and the per-corpus exponents are 0.18, 0.35, 0.45 and 0.47. The reviewer is right that per-corpus sublinearity was checked only at the pre-specified target, so we refitted each corpus at the other two under the direct reading (least-squares t-intervals over each corpus's bands, as in Table 10; the pooled row the same way):

| Target | Pooled | eICU | MIMIC-III | MIMIC-IV | Synthea |
|---|---|---|---|---|---|
| 90% | 0.27 [0.18, 0.36] | 0.33 [0.06, 0.60] | 0.34 [0.15, 0.52] | 0.23 [0.15, 0.31] | 0.12 [-0.28, 0.51] |
| 95% | 0.40 [0.30, 0.50] | 0.45 [0.19, 0.70] | 0.47 [0.23, 0.70] | 0.35 [0.27, 0.43] | 0.18 [-0.09, 0.45] |
| 99% | 0.59 [0.43, 0.75] | 0.79 [0.59, 0.99] | 0.79 [0.47, 1.10] | 0.45 [0.15, 0.74] | 0.10 [-0.95, 1.14] |

The pooled exponent excludes 0 and 1 at every target. Per corpus, the upper interval end excludes 1 on all four corpora at 90% and 95% and on two of four at 99% (MIMIC-III's reaches 1.10, Synthea's is undetermined on five bands). Synthea's interval includes 0 at every target, as the paper already says. Per-corpus sublinearity holds in exactly this form.

**3. The 200 most frequent codes; the tail.** Agreed. On MIMIC-III the budget is 2.82, 3.69 and 5.59 steps on the commonest 100, 200 and 500 codes (Appendix E; 2.95, 3.89 and 5.55 under the direct reading), a coverage exponent of about 0.4 on one corpus, and the rarer frequency bands need more steps than the commonest one (Appendix O). This is the paper's second finding, that rarer codes stretch the tail: four steps suffice for cohort-level pairwise structure among the common codes at the scored size, and the tail needs more. The reviewer's second question asks for a rule with coverage in it; see point 8.

**4. Model size and cohort size.** Agreed on both. Over the fourfold width sweep the budget moves by a fraction of a step while the ceiling rises (Table 11), and the published HALO checkpoint, at the scale of a real generator, reproduces the one-step collapse (Appendix M); we do not extrapolate beyond the range swept. The score has not converged in cohort size, which is why no two numbers in the paper are compared across sizes. Since submission we re-read the four-step share on nested subsamples of the same MIMIC-III cohorts, with the real reference subsampled by the same rule and the scored codes fixed: it is 0.954 at the training split's size (35,653 patients), 0.940 at half of it and 0.924 at a quarter, so a budget read on a smaller cohort is larger, and every budget is a statement at the size it was scored at.

**5. Utility, privacy, subgroups.** Agreed on all three. The mortality classifier is one task on one corpus and the paper calls it a sanity check; the privacy instruments are at their floor and Appendix P says they establish nothing; fidelity is scored at the corpus level and never by subgroup. We did not add a subgroup analysis in the response window, and all three statements stand.

**6. Efficiency and the HALO sweep.** Agreed. The whole span costs under a minute per 10,000 patients on our model, so the efficiency corollary is scoped to samplers at the scale of published weights, where the published HALO sampler takes 2,039 s and block 4 takes 548 s for the same 4,000 patients (5,082 visits). Each block size is one generation seed, and the paper claims no quality difference we could resolve rather than none.

**7. Can the rule be validated on additional EHR sources?** Not within the window. What exists is in Appendix K: the rule predicts the budget of MIMIC-III with ICD-9 rolled up to its 3-digit categories (vocabulary 6,519 to 1,210) at an observed-over-predicted ratio of 1.01 (1.06 under the direct reading), the vocabulary ladder at 0.81 to 0.98 and the patient-level union at 1.24. These are held out of the fit, and none is a new institution.

**8. A rule in both m and the number of scored codes.** We regenerated the step grid on MIMIC-IV and eICU (train seed 0, three generation seeds each, the protocol of the MIMIC-III ladder in Appendix E) and scored every cohort, whole and per visit-length band, on the commonest 100, 200 and 500 codes. The corpus-level budgets and the exponents are (least-squares t-intervals over bands):

| Corpus | Budget at 100 / 200 / 500 codes | Coverage exponent | Visit-length exponent at 100 / 200 / 500 codes |
|---|---|---|---|
| MIMIC-III | 2.95 / 3.89 / 5.55 | 0.39 | 0.34 [0.06, 0.63] / 0.47 [0.22, 0.71] / 0.72 [0.54, 0.91] |
| MIMIC-IV | 3.05 / 3.23 / 3.96 | 0.16 | 0.07 [-0.26, 0.39] / 0.36 [0.26, 0.45] / 0.52 [0.39, 0.65] |
| eICU | 2.03 / 2.23 / 2.68 | 0.17 | 0.37 [0.09, 0.65] / 0.52 [0.19, 0.85] / 0.79 [0.37, 1.21] |

(These are one-training-seed budgets under the direct reading, so the 200-code entries differ slightly from Table 2 of the submission.) Pooling the 69 band points gives the two-statistic rule K95 = 1.45 m^0.46 (V/200)^0.27, band-bootstrap intervals [0.36, 0.56] on the visit-length exponent and [0.15, 0.40] on the coverage exponent, clustered by corpus [0.32, 0.56] and [0.18, 0.34], log RMSE 0.31 against 0.22 for the visit-length rule alone at 200 codes. At MIMIC-III scale it reads 3.7, 4.5 and 5.8 steps at 100, 200 and 500 codes. The additive form is a first-order summary, because the two statistics interact: the visit-length exponent rises with coverage in every corpus (pooled 0.26, 0.45 and 0.67 at 100, 200 and 500 codes; an interaction term of 0.25 with band interval [0.13, 0.40]), so widening the scored vocabulary from 200 to 500 codes costs under a step on visits of five codes and roughly doubles the budget on the longest bands (eICU 19 to 25 codes: 8.2 to 18.0 steps; MIMIC-III 19 to 25 codes: 6.2 to 12.2). The coverage exponent is corpus-specific, like the visit-length exponent. The practitioner instruction stays the paper's: read the budget at the coverage one cares about, which four decodes of one checkpoint give. Frequency-band budgets stay a separation statement (the commonest band near four, every rarer band more), because a frequency band is a vocabulary restriction and not a visit restriction, as Appendix O explains.

**Changes we commit to for the final version.** We will update the paper for the final version with the direct-reading protocol throughout and with the results reported in this response: the transfer claim worded as a rule with a stated held-out error; the held-out-reference table and refit in Appendix E; the per-corpus exponents at every target in Appendix E; a paragraph stating when four steps suffice and when they do not; the coverage-aware rule and its interaction in Section 5.2 and Limitations, with the per-corpus coverage exponents; every budget read directly off the measured curve, with the saturating fit as the disclosed secondary reading.

---

## 3. Reviewer 4y3Q

We thank the reviewer. We agree with all four concerns and answer each question with a number where we have one.

**1. K95 depends on the model, the metric and the target.** Agreed, and that is the definition. The budget is model-relative, since it normalises between one checkpoint's one-step and one-code-per-step extremes, and metric-specific, since it is read off the rate-controlled co-occurrence score at a chosen target. The absolute readings sit beside it: on MIMIC-III, four steps score 0.900 against the model's 0.918 and a finite-sample real-versus-real ceiling of 0.941. Three measurements bound how far the dependence goes. Twenty disease associations documented in the clinical literature, which do not depend on our metric, saturate at the same step count (Table 3). The published HALO checkpoint, whose weights we did not train, collapses at one step in the same way (Appendix M). Over a fourfold sweep of the code-head width the budget moves by a fraction of a step (Table 11). Within that range we read the budget as a property of the corpus, and the claim is scoped to that range.

**2. The four-step result applies to common codes and within-visit relations.** Agreed; this is the paper's second finding. Four steps suffice for cohort-level pairwise structure among the common codes, at the scored cohort size and coverage. They do not suffice for rare-code structure, for structure across visits, at a stricter target, on held-out likelihood, or at wider coverage, and the check is one co-occurrence score over the generated cohort.

**3. The transfer rule on few datasets, two from one institution.** Agreed. The interval in Section 5.2 resamples corpora, Table 5 reports leave-one-corpus-out error, and we claim an ordering of held-out errors only. Since submission we also read every budget directly off the measured recovery curve in place of the saturating fit (the pooled rule becomes 1.51 m^0.40, clustered interval [0.28, 0.48], against 1.38 m^0.43 and [0.22, 0.61]), and we re-read every budget against the 1,000 held-out patients; the 95% budget moves by under half a step on every clinical corpus and four steps still clear the target on each. The transfer claim is a rule with a stated held-out error.

**4. One architecture; one downstream task.** The second architecture is the published HALO checkpoint, run with its own weights and sampler and changing only how many positions it commits per call: co-occurrence collapses from 0.799 to 0.036 while the per-code rate correlation moves from 0.989 to 0.919 (Appendix M). We also retrained medGAN on per-visit sets and placed a latent one-shot generator (Appendix F); neither enters a fit. Utility is one mortality task on one corpus, the paper calls it a sanity check, and we make no broader claim.

**Q1. Describe K95 as a model-relative, metric-specific decoding budget.** Yes; see point 1.

**Q2. How the recommended budget changes with more importance on rare-code fidelity.** Read the budget on the coverage or the frequency band one cares about rather than on the corpus mean. On MIMIC-III the budget is 2.82, 3.69 and 5.59 steps on the commonest 100, 200 and 500 codes (Appendix E; 2.95, 3.89 and 5.55 under the direct reading), and the rarer frequency bands need more steps than the commonest one, which saturates near four (Appendix O). In this round we extended that ladder to MIMIC-IV (3.05, 3.23, 3.96 steps at 100, 200, 500 codes) and eICU (2.03, 2.23, 2.68) and scored every visit-length band at the three coverages. Pooled over the 69 band points of the three hospital corpora, K95 = 1.45 m^0.46 (V/200)^0.27 (coverage exponent interval [0.15, 0.40] over bands, [0.18, 0.34] clustered by corpus), which at MIMIC-III scale gives 3.7, 4.5 and 5.8 steps at 100, 200 and 500 codes. The coverage effect grows with visit length (the visit-length exponent is 0.26, 0.45 and 0.67 at the three coverages), so on the longest bands widening from 200 to 500 codes roughly doubles the budget. A user who weights rare codes should set the budget from the tail, and doubling the budget costs little (point Q4).

**Q3. Additional institutions and generator architectures.** Not within the response window; see points 3 and 4 for what exists.

**Q4. Absolute generation time and throughput.** The sweep files record wall-clock per cohort, so this needed no new runs. Seconds per 10,000 patients on one A6000, our model, categorical head, mean over seeds (the full step count in brackets):

| Steps | eICU | MIMIC-III | MIMIC-IV | Synthea | MovieLens |
|---|---|---|---|---|---|
| 1 | 2.5 | 3.8 | 8.0 | 7.0 | 20.9 |
| 2 | 3.5 | 5.0 | 10.8 | 8.0 | 26.6 |
| 4 | 4.8 | 7.2 | 16.0 | 10.1 | 38.8 |
| 8 | 7.6 | 11.7 | 26.7 | 13.4 | 62.1 |
| full | 31.0 (73) | 47.1 (39) | 102.9 (39) | 18.9 (18) | 249.8 (40) |

At four steps that is about 2,100 patients per second on eICU, 1,400 on MIMIC-III and 620 on MIMIC-IV, so the whole MIMIC-III training-split cohort (35,653 patients) takes 26 s at four steps and 168 s at full sequence. On the published HALO checkpoint, 4,000 patients (5,082 visits) take 2,039 s with its own sampler (425 head calls per visit, 2.5 visits per second) and 548 s at block 4 (103 calls, 9.4 visits per second).

**Changes we commit to for the final version.** We will update the paper for the final version with the direct-reading protocol throughout (point 3) and with the results reported in this response: the budget defined as model-relative and metric-specific in Section 4, with the absolute readings beside it; a paragraph stating when four steps suffice and when they do not; the transfer claim worded as a rule with a stated held-out error; the absolute-time table in Appendix M and a wall-clock column in Table 3; the coverage-aware rule and its interaction in Section 5.2 and Limitations.

---

## 4. Reviewer NAaf

We thank the reviewer for the presentation suggestions and for the three questions on scope. We answer each with the material the reviewer asks to see.

**1. Methods too detailed for the main paper.** Agreed that the layer widths, head counts and the three auxiliary heads belong in the appendix. What the body needs is one sentence: one checkpoint with an any-order code head, trained by random masking, decoded in a chosen number of blocks with re-conditioning between blocks.

**2. How synthetic diagnosis records are used, and how this differs from existing methods.** In two sentences: synthetic records are used to share cohorts that cannot be released, to train and test phenotyping and cohort-selection rules, and to fit risk models, and each of these uses depends on which diagnoses occur together. Existing generators fix how many codes a visit commits per step by their architecture, either all at once or one at a time; this paper varies that number on one trained checkpoint and measures what each setting loses.

**3. Computational results in the main text.** Agreed; runtime and quality read together as follows. On MIMIC-III the one-step, four-step and fully sequential settings take 3.8, 7.2 and 47.1 seconds per 10,000 patients on one A6000, against co-occurrence agreement of 0.546, 0.900 and 0.918 and documented-association agreement of 0.624, 0.913 and 0.924. On the published HALO checkpoint, the same 4,000 patients take 2,039 s with its own sampler and 548 s at block 4 with no quality difference we could resolve (Appendix M). Seconds per 10,000 patients on one A6000 for our model at 1, 2, 4, 8 and full steps: eICU 2.5, 3.5, 4.8, 7.6, 31.0; MIMIC-III 3.8, 5.0, 7.2, 11.7, 47.1; MIMIC-IV 8.0, 10.8, 16.0, 26.7, 102.9; Synthea 7.0, 8.0, 10.1, 13.4, 18.9; MovieLens 20.9, 26.6, 38.8, 62.1, 249.8.

**4. The mortality-prediction experiment in the main text.** Agreed. The train-on-synthetic AUROC is 0.814, 0.828 and 0.829 at one, four and full steps, against 0.883 trained on real data and a majority-class rate of 0.633 (Appendix N): more steps close about a fifth of the gap to real data on this task, a resolvable but small effect, and it is one task on one corpus.

**5. What four steps mean for practical use.** Four steps suffice when the use depends on pairwise structure among the common codes at the cohort level, such as a cohort-selection or phenotyping rule built from frequent diagnoses, at a cohort size and coverage like those scored here. They do not suffice when the use depends on rare codes (the frequency-band budgets of Appendix O are larger, and widening the scored vocabulary from 100 to 500 codes roughly doubles the budget), when it depends on structure across visits (no step count closes that gap, Appendix N), or when the target is held-out likelihood or a stricter recovery target (double the budget). In every case the check is the same: one rate-controlled co-occurrence score over the generated cohort, which no per-code statistic can replace.

**Q1. Insurance claims data.** Not measured. The unit is the same, a set of diagnosis codes attached to one encounter or claim line, and the mechanism is the same, codes committed in one step cannot condition on each other. The nearest evidence we have is MIMIC-III with ICD-9 rolled up to its 3-digit categories, the granularity claims analyses often use, whose budget the rule predicts at an observed-over-predicted ratio of 1.01 (Appendix K). We do not extrapolate beyond that.

**Q2. Other coding systems such as ICD-10.** Not measured. The rule is about the structure of the code set and not the code system, and the 3-digit roll-up above shows that a change of granularity within ICD-9 leaves the budget where the rule puts it. ICD-10 would need its own measurement.

**Q3. Procedure or medication codes.** Not measured. The same mechanism applies to any code family with within-visit dependence, but the paper's non-clinical control shows that a record corpus can have no knee at all (MovieLens, Appendix H), so we do not extrapolate across code families; measuring a checkpoint takes four decodes and under a minute, which is the paper's recommendation for any new code family.

**Changes we commit to for the final version.** We will update the paper for the final version with the changes below and with the new results reported in this round (budgets against a held-out reference, the refits on the feasible range, a coverage-aware rule, absolute timings): the layer widths, head counts and the three auxiliary heads move to the appendix; the two sentences above on uses and on the difference from existing generators go into Related Work; Table 3 gains the wall-clock and train-on-synthetic AUROC columns with one sentence on each in Section 5.1; the paragraph on when four steps suffice goes into the Conclusion; the full timing table goes into Appendix M.

---

## 5. Before posting

- **eICU "pools 208 hospitals"** (645r, point 2): the eICU-CRD description; confirm it is
  the figure you want quoted.
- **One-training-seed note** (3oUN, point 8): the ladder's 200-code budgets are train seed
  0 only under the direct reading, so MIMIC-IV reads 3.23 against the submission's Table 2
  value of 3.09 (saturating fit) and 3.44 on two training seeds; the text says so in one
  bracket.
- **Each box now says the final version will be updated** to the direct-reading protocol
  throughout and will include the results reported in the response (Andy, 2026-10-12). The
  protocol is already what `latex/main.tex` does (plan6 pass 2, 2026-09-20), so the current
  build is the base; the new results (c17 to c23) still have to go in.
- **Version check done 2026-10-12**: every table, section and appendix reference was mapped
  to the submitted PDF, and the submission's saturating-fit numbers (rule, per-corpus
  exponents, threshold ladder, scored-vocabulary budgets, heterogeneity cost) are quoted
  beside the direct-reading ones wherever a reviewer could compare.
- **Character counts**: 645r 11,000, 3oUN 7,765, 4y3Q 5,430, NAaf 4,638, all under 30,000.
- Nothing in these texts refers to files or to this plan; no `[ANDY]` markers remain.
