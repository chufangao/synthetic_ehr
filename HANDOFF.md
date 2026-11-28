# Two synthetic-EHR papers: summaries and ML4H 2026 reviews

Written 2026-11-28. Both papers were submitted to ML4H 2026. A patient record here is a
sequence of visits, and a visit is a set of diagnosis codes.

## Code: two branches of the PyHealth fork

The library code for both papers lives in `github.com/chufangao/PyHealth`, one branch per
paper, each on top of upstream `sunlabuiuc/PyHealth` master so it can be merged by pull
request. No pull request is open yet. The older paper-era scripts remain in this repository
(`paper1/code`, `paper1/scripts`, `paper1/tools`, `paper2/code`).

| | Paper 1 (step budget) | Paper 2 (calibration) |
|---|---|---|
| Branch | `anyorder-step-budget` | `prevalence-control` |
| Model code | `pyhealth/models/generators/anyorder.py`: `AnyOrderEHR`, with `generate(num_samples, steps=K)` | `logit_bias` argument on `generate()` of HALO, GPT2, PromptEHR, MedGAN, CorGAN; `pyhealth/models/generators/prevalence/` |
| Methods | one model, decoded at any step count | `LogitBiasCalibrator` (the paper's method) and baselines: `ReferenceDecoding`, `StaticLogRatioBias`, `CGMCalibrator`, `ImportanceResampler`, `RejectionSampler`, `CodeThinning` |
| Metrics | `pyhealth/metrics/generative/step_budget.py`: `visit_cooccurrence_score`, `read_step_budget` | `pyhealth/metrics/generative/fidelity.py`: prevalence Jaccard, tail mass, co-occurrence, record shape |
| Example | `examples/anyorder_step_budget_mimic3.py` | `examples/prevalence_control_mimic3_gpt2.py` |
| Tests | `tests/core/test_anyorder.py` (22) | `tests/core/test_prevalence_control.py` (26), `tests/core/test_generative_fidelity.py` (6) |
| Checked against the paper | MIMIC-III, one training seed: co-occurrence 0.451, 0.931, 0.947 at one, four and full steps; budget 3.65. The submission reports 0.546, 0.900, 0.918 and 3.74. The gap is unexplained. | Matches `paper2/code` on identical toy inputs to within 2e-6. No stored paper result has been reproduced on a real checkpoint yet. |
| Not ported | age and categorical visit fields, Bernoulli one-step head, adaptive sampler, likelihood scoring | benchmark driver, table and figure scripts |

```bash
git clone https://github.com/chufangao/PyHealth.git && cd PyHealth
git checkout anyorder-step-budget      # or prevalence-control
pip install -e . && pytest tests/core/test_anyorder.py
```

Both examples run on the MIMIC-III demo files bundled with PyHealth
(`test-resources/core/mimic3demo`), so no credentials are needed to try them. New
experiments for either paper should be built on these branches, with paper-only scripts kept
on a separate `<branch>-paper` branch that is never sent upstream.

## Paper 1: How Many Decoding Steps Do Diagnosis Codes Need?

Summary of the submitted paper (`paper1/163_How_Many_Decoding_Steps_Do.pdf`). Reviews are in
`paper1/ml4h_reviews.md`.

**Question.** A generator emits a visit's codes over some number of decoding steps. Codes
committed in the same step cannot condition on each other, so committing too many at once
loses which diagnoses occur together. Published generators sit at the two extremes: all
codes at once (medGAN, EHRDiff) or one code per step (HALO, SynTEG). The paper measures the
space between.

**Model.** One network with an any-order code head trained by random masking, so it can
predict any subset of a visit's codes from the rest. One checkpoint therefore decodes a
visit of `m` codes in any number of blocks `K`, re-conditioning between blocks. `K = 1` is
one-shot and `K = m` is fully autoregressive. The model has 11.7M parameters.

**Measurement.**
- Co-occurrence score: for the 200 most frequent codes, the correlation between real and
  synthetic pairwise phi coefficients over visits. Phi removes each code's own rate.
- Step budget K95: the fewest steps that recover 95% of the gain from one step to one code
  per step. The submission reads it off a saturating curve fitted to the recovery curve.
- Corpora: MIMIC-III, MIMIC-IV, eICU, Synthea-COVID, and MovieLens-25M as a non-clinical
  control.

**Findings.**
1. Step budget. On MIMIC-III the co-occurrence score is 0.546 at one step, 0.900 at four
   and 0.918 fully sequential, while the per-code rate correlation stays near 0.99
   throughout. Budgets: Synthea 2.19, eICU 2.33, MIMIC-IV 3.09, MIMIC-III 3.74. MovieLens
   has no such knee (21.75). Twenty disease associations taken from the clinical literature
   saturate at the same step count (0.624, 0.913, 0.924 at one, four and full).
2. Sublinear scaling. Over 28 groups of visits by length, the budget follows
   K95 = 1.38 m^0.43, with a 95% interval on the exponent of [0.22, 0.61]. Per-corpus
   exponents differ (0.07 Synthea, 0.31 MIMIC-IV, 0.59 MIMIC-III, 0.59 eICU) and a common
   slope is rejected.
3. Transfer rule. Holding out one corpus at a time, the fitted rule has lower error than a
   best constant step count, always autoregressing, and a transferred confidence-adaptive
   sampler.
4. Other results. Model width barely moves the budget. Read off held-out likelihood, the
   budget is about twice as large. A train-on-synthetic mortality classifier reaches AUROC
   0.814, 0.828 and 0.829 at one, four and full steps, against 0.883 trained on real data.
   A published HALO checkpoint shows the same loss when too much is committed in parallel.

### Reviews (ratings 3, 4, 4, 4)

**645r, marginal reject, soundness 2, confidence 4**
- "About four steps" is narrower than it sounds: the budget is relative to the model's own
  ceiling and computed on the 200 commonest codes. From 100 to 500 codes the MIMIC-III
  budget goes from 2.82 to 5.59.
- The transfer rule rests on four corpora, two from one institution and one simulated, and
  a common slope is rejected. It is a heuristic, not a general property.
- Fitted budgets above the visit length (K95 > m) are kept in the main regression. These
  are artifacts of the curve fit and cannot be realised.
- Utility is one mortality task.
- Asks for: the scaling fit with K95 constrained to its feasible range and on spendable
  bands only; budgets recomputed against held-out real data; a correction of
  "conditionally independent" for the one-step draw; an independent hospital system
  outside critical care.

**3oUN, marginal accept, confidence 3**
- 16 of 28 bands come from MIMIC; eICU is the only independent held-out corpus.
- The exponent ranges from 0.32 to 0.69 across recovery targets and 0.07 to 0.59 across
  corpora.
- Only the 200 commonest codes; rarer bands need 5.5 to 14.6 steps, and the tail is where
  synthetic EHR is most used.
- Small models; the score has not converged in cohort size.
- One utility task, privacy metrics at their floor, no subgroup analysis.
- The efficiency gain is shown only on HALO, with one generation seed.
- Asks for: more EHR sources; a rule in both visit length and number of scored codes.

**4y3Q, marginal accept, confidence 3**
- K95 depends on the model, metric and target, so it is not a universal requirement.
- The four-step result covers common codes and within-visit structure only.
- The transfer rule is tested on few datasets, two from one institution.
- One architecture and one downstream task.
- Asks for: K95 described as a model-relative, metric-specific budget; the budget when rare
  codes matter; more institutions and architectures; absolute generation time and
  throughput.

**NAaf, marginal accept, presentation 2, confidence 3**
- The methods section is too detailed; move layer sizes and prediction heads to the
  appendix.
- Explain how synthetic diagnosis records are used and how this differs from existing
  methods.
- Bring runtime and the mortality experiment into the main text.
- Say when four steps suffice in practice and when they do not.
- Asks whether the findings apply to claims data, ICD-10, and procedure or medication
  codes.

## Paper 2: Training-Free Rare-Code Calibration for Synthetic EHR Generators

Summary from `paper2/latex/main.tex`. Reviews are in `paper2/ml4h_reviews.txt`.

**Problem.** Five generators (MedGAN, CorGAN, GPT-2, PromptEHR, HALO) on MIMIC-III,
MIMIC-IV and eICU all get the frequencies of rare diagnosis codes wrong, even when
aggregate prevalence metrics look good. The errors arise at the decoder: top-k and top-p
sampling deletes rare codes the model has learned, thresholding in the GANs removes the
tail, one saturated GAN inflates it, and per-code sigmoid decoding errs in both directions.

**Method.** Add one bias per code to the decoder logits and tune it after training with a
five-round loop: generate a small batch, count each code, and move the bias by the log
ratio of training frequency to generated frequency. There are no gradients, no retraining
and no auxiliary network.

**Claim.** For every generator whose decoder is not saturated, the loop restores rare-code
mass while leaving joint realism, privacy and downstream utility intact or improved.

### Reviews (ratings 1, 3, 4, 4)

**fkTd, strong reject, soundness 1, confidence 4**
- No distribution-free baseline. Rejection sampling or importance resampling might work as
  well; wants a cost comparison.
- Realism is not established ("This point MUST be addressed"). The bias may damage
  realism and selection might preserve it better; fixing the appearance rate alone can be
  gamed. Wants co-occurrence analysis.
- The LSTM discriminator shows near-perfect separation everywhere, so it proves nothing.
- Minor: try fine-tuning GPT-2; sweep sampling settings (top-k and top-p off) and state the
  values used; say how the generators were trained; describe the discriminator pipeline and
  report balanced accuracy and F1.

**Pyks, marginal reject, confidence 3**
- Related work and baselines omit methods built for rare events: RareSyn (Wang et al.
  2025, knowledge graph) and Lin et al. 2025 (reinforcement learning). Justify calibration
  over train-time methods.
- All three datasets are intensive care. Discuss other settings such as MOVER
  (post-operative) and All of Us (longitudinal).
- Figure 2 has unlabelled ticks and unnecessary italic notes.

**7L3i, marginal accept, confidence 4**
- Only marginal prevalence is calibrated; nothing shows rare codes land in the right
  patients. Wants co-occurrence or conditional prevalence.
- The abstract overclaims: some privacy and realism metrics get slightly worse and the
  deepest tail stays incomplete.
- For CorGAN the calibrated setting also switches thresholding to Bernoulli sampling.
  Wants a Bernoulli-only baseline.
- One training run per generator, so the uncertainty misses training variability.

**2pSG, marginal accept, confidence 4**
- Mainly marginal calibration; higher-order structure, temporal dynamics and rare
  co-occurrence are not established.
- Failure cases: saturated MedGAN, and an incomplete deepest tail for some models.
- Diagnosis codes only; wants medications, procedures or labs.
- Privacy evaluation gives no formal guarantee.
- Asks about: sensitivity to batch size, number of rounds and clamp; co-occurrence and
  temporal fidelity after calibration; transfer to other code types; how to trade tail mass
  against head correlation.

## Themes across both sets of reviews

- Every hospital corpus is critical care, and two of three share an institution.
- Claims in the abstract are broader than the evidence (common codes only for paper 1,
  joint realism for paper 2).
- Downstream utility is one mortality task.
- Code types other than diagnoses are untested.

The author responses are in `paper1/response_ml4h_reviews.md` and
`paper2/response_ml4h_reviews.md`.
