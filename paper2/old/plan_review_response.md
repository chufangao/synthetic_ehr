# Response plan: ML4H 2026 review of the calibration paper (paper2_old)

Written 2026-10-06 against `paper2/latex/main.tex` (18 pp build, body ends p.8 with
zero slack). The review text is reproduced verbatim in Section 9.


**Fact A. The discriminator is imbalanced, and that is what the reviewer smelled.**
`eval_lib.compute_discriminator_privacy` trains the LSTM on the *entire* real training
split versus 6,000 synthetic patients and reports plain accuracy at threshold 0.5 on a
patient-level 80/20 split (`eval_lib.py:711-732`, `:353-354`). From `metrics.json`
`n_real_subjects`: MIMIC-III 36,653 vs 6,000, MIMIC-IV 131,136 vs 6,000, eICU 118,728 vs
6,000. Majority-class accuracy is therefore 0.859, 0.956 and 0.952. The tables report
0.856 to 1.000 on MIMIC-III and 0.957 to 1.000 on MIMIC-IV: on MIMIC-IV every cell sits
within one point of "predict real for everyone". The metric has been measuring class
balance, not realism. This is the hidden cause of "near-perfect separation throughout" and
it has to be fixed whatever else we do. It also means the current discriminator column
cannot support contribution 1's "without regressing joint realism".

**Fact B. The compute profile makes most of the response post hoc.** Every cell saved its
`synth.csv` (reference and calibrated, 3 seeds, plus every ablation variant), so
resampling baselines and co-occurrence analyses need no generation. Generation cost per
6,000-patient cell (status.json): GPT-2 seconds, PromptEHR and both GANs minutes, HALO
1.7 to 4.7 h on the MIMIC vocabularies. Eval is about 7 min per cell, dominated by the
LSTM and NNAAR. Four of the eight A6000s are idle right now.

**Fact C. The structural answer to "why not rejection sampling" is already in our data.**
A selection method (rejection or importance resampling) can only reweight patients the
pool already contains. Under reference decoding GPT-2 and PromptEHR emit *exactly zero*
bottom-half mass on the MIMIC vocabularies (Table `ablation-sweeps`, reference rows bot 5%
and bot 25% = 0.000; Figure `hero` "emits nothing for the rarer half") and CorGAN's
threshold zeroes most of the vocabulary. No weighting of that pool restores a code it never
contains. Selection has a fair shot only where the decoder already has tail support: HALO
(over-emits severalfold), MedGAN (saturated), and the softmax models decoded *without*
truncation. So the baseline the reviewer wants is strongest when built on untruncated
pools, and we should build it there ourselves rather than let a reader do it.

**Assumption on the venue window.** I am assuming this is the ML4H proceedings-track author
response (roughly one week, text response, possibly one PDF page) with a camera-ready that
allows one extra body page. If this is instead a reject and we are planning a
resubmission, Tiers 2 and 3 below move into scope and the schedule relaxes. Confirm.

## 1. The reviewer's argument, restated, and our line

The two "central weaknesses" are one question. A per-code bias edits every sample the
generator produces. A selection method keeps each sample exactly as the generator made it
and only changes which ones are kept, so it ought to preserve per-sample realism and might
match the marginals just as well. The LSTM cannot adjudicate because it saturates. Hence:
does the bias buy marginal fidelity by spending realism, and would selection have been
cheaper?

Our line, three claims, each tied to an experiment:

1. **Selection cannot repair the dominant failure.** Zero support cannot be reweighted.
   E1 shows it on the saved reference pools: raking leaves the softmax and threshold
   models' bottom-half mass at exactly zero.
2. **Where selection can work it pays in effective sample size and generator draws; the
   bias pays a fixed K·n_cal.** E1's cost curve: fidelity against draws consumed, ESS and
   duplication among the 6,000 delivered patients.
3. **The bias does not spend joint structure.** E2 (balanced discriminator, AUROC,
   balanced accuracy, F1, a second discriminator family) and E3 (marginal-controlled
   φ-correlation, comorbidity log-odds ratio, P(B|A); real vs reference vs calibrated vs
   resampled vs thinned). The claim is stated as *non-regression of the generator's
   co-occurrence structure*, not realism. Results (iv) already says the loop "leaves
   co-occurrence structure unchanged" but offers no measurement; that missing measurement
   is exactly the gap the reviewer is pointing at.

Three concessions to make openly: (a) the discriminator imbalance; (b) contribution 1's
"joint realism" was supported only by a saturated metric; (c) the sampling-knob story was
buried in Appendix C.

## 2. Point-by-point map

| Reviewer point | Response | Evidence | Tier |
|---|---|---|---|
| 1. No distribution-free baseline; rejection/importance resampling; cost/efficiency | Add raking (importance resampling), rejection sampling and per-code thinning as post-hoc baselines on the same stack; cost curve | E1 | 1 |
| 2. Realism; bias vector may damage it; selection may be better | Balanced discriminator plus co-occurrence metrics, calibrated vs selection vs thinning | E2, E3 | 1 |
| 2a. Co-occurrence plots | φ heatmaps and log-OR scatter | E3 | 1 |
| 2b. LSTM near-perfect, not meaningful | Fix imbalance; report AUROC, balanced accuracy, F1; add a flat (multi-hot) discriminator | E2 | 1 |
| 3. Full fine-tuning of GPT-2 | Frequency-reweighted CE fine-tune and/or RLTF-style DPO on GPT-2, same stack | E5 | 3 |
| 4. Sweep sampling hyperparameters; clarify values used | State values now (top_k 50, top_p 0.95, temperature 1.0); promote the untruncated probe; run the sweep | T4, E4 | 1 (text), 2 (sweep) |
| 5. How generators were trained | Training-details table from PyHealth defaults and the bench config | T1 | 1 |
| 6. Discriminator pipeline and extra metrics | Pipeline paragraph; metrics from E2 | T2, E2 | 1 |

## 3. Experiments

### E1. Post-hoc selection baselines (the reviewer's baseline, built as strong as we can) [WITHDRAWN 2026-10-07, see Rulings in Section 7]

Methods, all operating on a pool of P reference-decoded patients:

- **Raking / importance resampling.** Solve for patient weights w on the pool such that the
  weighted per-code prevalence equals the training prevalence for every measurable code
  (iterative proportional fitting on patient weights, equivalently entropy balancing:
  for each code c, w_i ← w_i · π*_c / π̂^w_c for all i carrying c, renormalise, cycle until
  the weighted marginal converges). Use the same measurement floor as the controller
  (pooled band below 1/(2P)) so the two methods face the same unmeasurable tail. Deliver
  n_gen = 6,000 patients by sampling with replacement proportional to w.
- **Rejection sampling.** Accept patient i with probability w_i / max_j w_j; report the
  acceptance rate and the number of pool draws needed to reach 6,000 accepted.
- **Per-code thinning** (delete code c from a patient with probability 1 − min(1, π*_c/π̂_c)).
  This is the standard post-hoc marginal fixer for over-emitters and the natural
  "edit the samples" alternative to selection. Already implemented for paper2; port.

Pools:

- P = 6,000: the saved `vanilla__s{0,1,2}/synth.csv` of every cell. Zero GPU.
- P = 30,000 and 60,000 fresh reference draws for GPT-2, PromptEHR, CorGAN, MedGAN
  (minutes each).
- Untruncated pools for GPT-2 and PromptEHR (`vanilla_notrunc__s0`, 6,000 saved; add 30,000
  fresh). These are the only softmax pools with tail support, so this is where selection
  is strongest and where the comparison must be made.
- HALO MIMIC-III, P = 18,000 (about 14 GPU-h at the measured 4.7 h per 6,000). Optional;
  decision 3 below. HALO is the one real over-emitter with full support, so it is the
  cell where selection can genuinely compete on marginals.

Readouts per variant: prevalence Pearson, R², weighted Jaccard against held-out test; tail
mass by stratum; ESS = (Σw)²/Σw² and ESS/P; number of unique patients among the 6,000
delivered and the largest single-patient share; balanced discriminator and AUROC (E2);
φ-correlation and log-OR (E3); NNAAR and MIA (duplication of synthetic patients cannot leak
more about real patients, but it will move NNAAR and should be shown); cost in generator
draws consumed (P, versus K·n_cal + n_gen = 16,000 on the MIMIC datasets and 26,000 on
eICU) and wall-clock.

Figure for the response (the cost/efficiency analysis the reviewer invited): bottom-half
mass ratio and prevalence R² against generator draws, calibration as a point and selection
as a curve over P, for untruncated GPT-2 (MIMIC-III and MIMIC-IV) and HALO MIMIC-III if the
pool is run.

Expected outcome, stated honestly:

- Reference-pool raking does nothing for GPT-2, PromptEHR and CorGAN's tail: the bottom
  half stays at exactly zero. This is the decisive panel for claim 1.
- HALO MIMIC-III: raking at P = 6,000 pulls every stratum toward 1.0 but rare codes carried
  by a handful of patients force large weights, so ESS will be a small fraction of 6,000 and
  the delivered set will be heavily duplicated. P = 18,000 helps; we show how much.
- Untruncated GPT-2 at P = 30,000: raking will likely match calibrated marginals with ESS
  somewhere in the tens of percent. This is the one place the reviewer may be right about
  realism, and we say so. The controller's edge there is draws (16,000 against 30,000 or
  more), no duplication, and that it is the same actuator for all five decoders. If raking
  also wins on the balanced discriminator there, we report it, and the Discussion sentence
  "no earlier method restores rare-code prevalence across sigmoid, softmax, and threshold
  decoders without retraining" (L663) stays true while the realism framing softens.

Implementation: new `ehr_calibration/code/resample_baseline.py`, GPU-free, reads a pool's
`synth.csv` plus the frozen train split, writes `synth.csv` into new variant directories
(`rake_p6000__s{0,1,2}`, `reject_p6000__s*`, `thin__s*`, `rake_notrunc_p30000__s0`, ...)
so `eval_lib.py --variants` scores them unchanged. Pool generation reuses
`run_ml4h_bench.py --stage generate` with a pool variant name and n_gen override (check
that the CLI exposes n_gen; `N_GEN_DEFAULT` is a module constant). About one day of coding;
3 to 6 GPU-h of eval without the HALO pool.

### E2. Fix the discriminator and report the metrics the reviewer asked for

- In `compute_discriminator_privacy`: subsample the real training patients to n_syn
  (seeded) before the 80/20 patient split, so the task is balanced. Have
  `train_lstm_model` return the test probabilities, and report accuracy, balanced
  accuracy, AUROC and F1 (threshold 0.5), plus the majority-class rate in the caption.
- Add a second discriminator family on the flat multi-hot vector (logistic regression and
  a gradient-boosted tree; `train_sklearn_model` already exists with RF). A weaker,
  non-sequential classifier answers "LSTM is not meaningful" directly and is more sensitive
  to the marginal-level changes calibration makes. About one minute per cell.
- Also fix the ML-utility mismatch while in there: Section 3.2 (L344) says "absolute AUROC
  gap" but `compute_tstr` uses `accuracy_score` (`eval_lib.py:354, 381`). Either compute
  AUROC from the same probabilities or rename the metric. Computing it is the better fix
  and costs nothing once probabilities are returned.
- Rerun `eval_lib.py --metrics-subset utility` for the 30 main cells × 3 seeds and the
  ablation variants (about 100 cells × 3 min ≈ 5 GPU-h). Tables regenerate through
  `make_tables.py`; the `% BEGIN tables/...` markers in `main.tex` take the paste.
- Expected: balanced accuracy falls well below the current column (MIMIC-IV cells from
  about 0.96 to somewhere in 0.7 to 0.9), the metric becomes informative, and the sign of
  the calibrated-minus-reference delta may change in some cells. GPT-2 on MIMIC-III already
  worsens under the current metric (0.885 → 0.920); expect that to persist. We report
  whatever comes out and size it.

### E3. Joint structure beyond marginals (the co-occurrence analysis the reviewer asked for)

- Port `paper2/figures/cooccur_eval.py` (raw co-occurrence and marginal-controlled
  φ-correlation over the top-K codes) and `paper2/figures/cohort_estimand.py` (comorbidity
  log-odds ratio and P(B|A) over frequent pairs, scored against held-out test) to the ML4H
  result layout. The `synth.csv` format is the same stringified-list long format, so the
  port is mostly path plumbing. GPU-free; runs on every saved cell and every E1 variant.
- Readouts: Pearson between the upper triangles of the real and synthetic φ matrices
  (top 200 codes by train prevalence) and mean |φ|; log-OR MAE over the top-40 code pairs;
  P(B|A) MAE. The independence baseline (release the marginal, assume independence) has
  log-OR ≡ 0 and anchors the scale.
- Figures: (a) φ heatmap triplet real / reference / calibrated for HALO and GPT-2 on
  MIMIC-III, top 50 codes; (b) real-vs-synthetic log-OR scatter, one panel per method
  including raking and thinning, MAE in the panel.
- Expected: calibrated φ-correlation close to reference (the measurement behind Results
  (iv)); thinning collapses toward independence; raking at P = 6,000 on HALO attenuates
  through duplication; a small real regression on some cells is possible (the identical
  mechanism on MDLM MIMIC-IV in paper2 moved φ-corr from about 0.75 to 0.70). The reviewer
  expects this analysis to "disprove" us; our prior from paper2 is that the bias leaves
  dependence intact. If it does not here, the honest fix is to state the regression and
  its size, which is still a far better position than a saturated discriminator.

### E4. Sampling hyperparameter sweep (GPT-2, PromptEHR)

- State the values now (T4): reference decoding is HuggingFace `generate` with top_k = 50,
  top_p = 0.95, temperature 1.0 (`pyhealth_patches/gpt2.py.diff`, `promptehr.py.diff`);
  HALO samples each Bernoulli at temperature 1; GANs threshold at 0.5; the bias is applied
  before truncation.
- Sweep on seed 0, MIMIC-III and MIMIC-IV: top_k ∈ {0, 50, 200, 1000} × top_p ∈ {0.9, 0.95,
  1.0} × temperature ∈ {0.8, 1.0, 1.2}, reference and calibrated. GPT-2 generation is
  seconds per cell, so 36 settings × 2 decodings × 2 datasets is trivial to generate; eval
  restricted to prevalence, tail mass and the balanced discriminator is about 2 GPU-h.
  PromptEHR on a subset (top_k 0/50 × top_p 0.95/1.0, temperature 1.0).
- The anchor already exists in Appendix C: on MIMIC-IV GPT-2 the bottom-half mass ratio goes
  from 0.005 (reference) to 0.650 untruncated to 0.861 calibrated untruncated; on MIMIC-III
  untruncated alone overshoots the deepest stratum by about a third and the two compose.
  Promote this to the body as the direct answer to "would turning off top-k fix it": mostly,
  for GPT-2; partly, for PromptEHR; the knob does not exist for HALO, CorGAN or MedGAN; and
  calibration composes with it. Prediction for temperature above 1: over-emits the tail and
  damages the head, mirroring the toy ladder in paper2.
- Realism check already in hand: untruncated GPT-2 on MIMIC-III scores *lower* on the
  current discriminator than reference (0.855 vs 0.885), consistent with the thesis that
  truncation deletes real events. Re-score with E2.

### E5. Fine-tune GPT-2 to fix calibration (Tier 3)

- Two variants from the trained checkpoint: (a) frequency-reweighted or logit-adjusted
  cross-entropy fine-tune (class-balanced loss in the Menon et al. sense; one epoch, minutes
  to an hour); (b) RLTF-style DPO on the under-emitted codes (paper2 has `dpo_baseline.py`
  for HALO and MDLM; port). Score on the full stack including E2 and E3.
- Expected from paper2: a fine-tune moves the marginal but trails the controller (HALO: held-
  out PJ 0.702 vs 0.720), costs a retrain per model and per target, and the frequency-
  reweighted retrain damaged the joint. GPT-2 may behave differently; we report what we get.
- Recommendation: out of the response window, in for camera-ready only if the AC asks. In
  the response, answer in one paragraph: the paper's claim is one actuator across five
  decoders with no weights touched; a fine-tune is a per-model, per-target intervention and
  is the comparison a companion study makes on HALO.

## 4. Text changes (no GPU)

- **T1. Training details table (Appendix B).** One row per generator: architecture dims,
  epochs, learning rate, batch size, max length, 5% validation split (seed 42), best-
  validation checkpoint, one training run per cell (`TRAIN_SEED = 0`). From PyHealth
  defaults and the bench config: GPT-2 embed 512, 8 heads, 8 layers, max_len 512, batch 64,
  50 epochs, lr 1e-4; PromptEHR embed 256, 8 heads, 6 layers, max_len 512, batch 16, 50
  epochs, lr 1e-4; HALO 12 layers, 12 heads, batch 48, lr 1e-4 (epochs: verify in
  `halo.py`); MedGAN and CorGAN latent 128, hidden 128, discriminator hidden 256, linear
  autoencoder (`ae_epochs`, `gan_epochs`: verify). Wall-clock already in Appendix B.
- **T2. Discriminator pipeline paragraph (Section 3.2 and Appendix B).** Real side,
  synthetic side, balanced subsample, patient-level 80/20 split, LSTM (embed 16, hidden 16,
  3 epochs, Adam 1e-3, BCE), metrics reported, majority-class rate.
- **T3. ML utility metric name.** Make L344 and the code agree (E2).
- **T4. Decoding settings sentence (Section 3.2 Protocol).** Values from E4.
- **T5. Reframe contribution 1 and Results (iv).** "without regressing joint realism" →
  "without regressing the generator's co-occurrence structure, privacy, or ML utility";
  Results (iv) carries the φ and log-OR measurement; Limitations says plainly that
  calibration is not a realism method and the discriminator still separates every cell.
- **T6. New Results paragraphs "Post-hoc selection" and "Joint structure" with one table**
  (balanced discriminator, AUROC, φ-corr, log-OR MAE, ESS, draws; rows reference /
  calibrated / raked / rejection / thinned for the viable cells). The body has zero slack,
  so the page comes from the camera-ready allowance, or from moving the step-schedule and
  rounds paragraphs of Section 5 into Appendix C. House style rules in `plan_ml4h.md`
  apply (no raw result numbers in prose, short heads, no dashes).

## 5. Response text skeleton

Target: the usual ML4H response length (roughly 800 words plus one PDF page of tables and
figures if permitted).

1. Thanks; the two central weaknesses are one question (does the bias buy marginals by
   spending realism, and would selection be cheaper); list of what we ran.
2. **Point 1.** Selection baselines added on the same stack (raking, rejection, thinning).
   The support argument in one sentence with the zero-mass numbers. Cost curve: draws,
   ESS, duplication. Concede where selection matches (untruncated GPT-2 at large pools) and
   state the controller's remaining edge (draws, no duplication, one actuator for all five
   decoders).
3. **Point 2.** Open with the discriminator imbalance and the corrected numbers. Then the
   co-occurrence metrics and figures. On "adversarially addressed": agree that marginal
   matching alone is gameable, which is why we now report dependence measures that
   independent deletion or reweighting cannot game, and show that calibration preserves
   the generator's dependence structure where thinning collapses it.
4. **LSTM.** Balanced accuracy, AUROC, F1, plus the flat discriminator.
5. **Fine-tuning.** The scope paragraph (or E5 numbers if run).
6. **Sampling sweep.** Values stated; the sweep; untruncated decoding recovers most of
   GPT-2's tail and the two compose; the knob does not exist for three of the five models.
7. **Training details and discriminator pipeline.** Pointers to the new table and paragraph.
8. Close with the list of changes committed for camera-ready.

## 6. Schedule and budget (assuming a 7-day window and 4 free A6000s)

- **Day 1.** E2 code change and rerun in the background (≈5 GPU-h). E3 port and run on all
  saved cells (CPU). Draft T1 to T4.
- **Day 2.** E1 code. Raking, rejection and thinning on all saved P = 6,000 pools (CPU).
  Eval the new variants in the background (≈3 GPU-h).
- **Day 3.** E1 large pools for the cheap models and the untruncated softmax pools. E4 GPT-2
  sweep (≈2 GPU-h). Decide on the HALO 18,000 pool; if yes, start it now (≈14 GPU-h).
- **Day 4.** Figures: cost curve, φ heatmaps, log-OR scatter. Assemble the numbers.
- **Day 5.** Write the response and the PDF page. Draft T5 and T6 in `main.tex` on a copy
  (`old/` snapshot first, per house practice); not merged until you approve.
- **Day 6.** Buffer. E5 only if days 1 to 4 finished early.

Total GPU: about 15 h without the HALO pool, about 30 h with it.

## 7. Decisions I need from you

1. Venue window: author response or resubmission? Are new numbers and a PDF page allowed?
2. Replace the discriminator column in all three main tables with the balanced metrics
   (my recommendation: yes; the current numbers are not wrong but they are uninformative),
   or add the new columns alongside?
3. Run the HALO 18,000 pool (≈14 GPU-h)? Recommendation: yes if the window is at least five
   days. It is the only strong over-emitter with full support, so it is where selection can
   genuinely compete and where our answer is most credible.
4. E5 fine-tune: in or out for the response? Recommendation: out; scope paragraph instead.
5. Where the body page for T6 comes from (camera-ready allowance vs. demoting the schedule
   and rounds paragraphs to Appendix C).

### Rulings so far

- 2026-10-06: run the experiments now; response window one week (Andy).
- 2026-10-07: "don't make the baselines so strong. make them exactly as described by
  reviewer" (Andy). E1 as specified above (IPF raking to the margins with a weight cap,
  pools five times the delivery, untruncated pools, per-code thinning) is withdrawn from the
  response. The baseline is now the literal one: one-shot importance weights equal to the
  training-to-generated density ratio under a product-of-marginals model on the generator's
  own reference-decoded samples, resampled with replacement (`imp_p<P>`), and rejection
  sampling with the same weights (`rej_p<P>`); `code/run_resample_plain.sh`,
  `code/score_plain.sh`. The strong variants stay on disk (`rake_*`, `reject_*`, `thin_*`)
  and the response built on them is archived in `response/old_strong_baselines/`.

## 8. Risks

- The balanced discriminator may show calibration worsening separability in more cells
  than the current column does. Then the claim becomes "a small, sized regression in
  separability with dependence structure intact (φ, log-OR)". Do not hide it.
- Raking on untruncated GPT-2 may equal calibration on marginals and joint. Then the
  comparison rests on cost, duplication and generality across decoders; the Discussion's
  "no earlier method" sentence survives but the realism framing softens.
- The reviewer may want the LSTM replaced rather than supplemented. We do both.
- HALO is the bottleneck for anything that needs new HALO draws; nothing in Tier 1 needs
  them.
- The 2026-09-09 rescoring moved prevalence metrics to the held-out test reference; all new
  variants must be scored by the same `eval_lib.py` so the columns stay comparable.

## 9. The review, verbatim

> 2 central weaknesses which I think strongly hinder the impact of paper
>
> Lack of other distribution free baseline. Rejection/importance (re)sampling might work
> just as well to just favor samples. This may lead to a cost/efficiency analysis which
> would also be interesting
>
> Lack of realism assessment, although it is somewhat claimed in 3.2. Arguably the biggest
> challenge in generative models is how to ensure realism. I'm really concerned about the
> bias vector messing up realism, and I believe rejection sampling may be significantly
> better in that lens. Otherwise you're just fixing the appearance rate, which can be
> adversarially addressed. This point MUST be addressed
>
> Perhaps co-occurrence plots/analysis may provide some elements (probably only
> disproving), but this needs to be strengthened significantly
>
> I dont fully agree that the joint realism test with LSTM is meaningfully proving your
> point, as observed by near-perfect separation throughout.
>
> Other less important comments
>
> Related to 1, you may consider full tuning of say GPT to fix the calibration
>
> It would be interesting to see a sweep sampling hyperparameters, say of gpt, whether that
> may fix representation – typically turning off topk/topp sampling. Also clarify what
> values were currently used in paper
>
> Lacking clarity on how the generators were initially trained (when relevant)
>
> Lacking details on how the discriminator accuracy is calculated and what the
> training/eval pipeline was. Report additional balanced accuracy, A1c, F1…
