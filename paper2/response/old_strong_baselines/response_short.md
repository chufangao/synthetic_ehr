# Author response, short form (for a character-limited response box)

DRAFT for Andy; about 4,900 characters. Numbers as in response_draft.md.

We thank the reviewer. The two central points are one question: does the per-code bias
buy marginal fidelity by spending realism, and would selecting among the generator's own
samples be cheaper and safer? We ran both comparisons on all five generators and three
datasets (three seeds), fixed a flaw in our realism metric, and attach a PDF with figures
and a table.

**Selection baselines and cost.** We added importance resampling (patient weights raked to
the training prevalence, deliverable drawn with replacement), rejection sampling with the
same weights, and per-code thinning, on pools of 6k to 36k reference-decoded patients and
on 30k untruncated pools for the softmax models. Selection is bounded by the pool. It
cannot create absent codes: truncated GPT-2 emits 5,215 of 6,520 MIMIC-III codes in none
of 6,000 patients, so raking leaves the bottom-half prevalence mass at zero (calibration:
1.0) with 848 distinct records among 6,000 delivered. It cannot deflate a uniform
over-emitter: for HALO the weights collapse (effective sample size below 1 percent at every
pool size, discriminator 0.99, 8 million rejection draws), while calibration reaches PJ
0.70 and bottom-half mass 1.26 from 16,000 draws. Where the pool has tail support the
reviewer is right: on the untruncated GPT-2 pool raking matches the marginal (PJ 0.74,
bottom-half mass 0.81) and is indistinguishable from real data (balanced accuracy 0.50), at
30,000 draws and 19 percent duplicated records; calibrated untruncated GPT-2 reaches PJ
0.72 and bottom-half mass 1.0 with no duplication at discriminator 0.59, equal to
untruncated reference decoding. Thinning is the right fix for one generator we had written
off: MedGAN's saturated decoder cannot be moved by a bounded bias, and thinning takes its
PJ from 0.02 to 0.74. All three baselines go into the paper with these statements.

**Realism.** Our LSTM discriminator was trained on the entire real training split against
6,000 synthetic patients and scored by accuracy, so its majority-class rate was 0.86 to
0.96 and the column mostly measured imbalance. We rebuilt it (real subsampled to the
synthetic count, 80/20 patient split, balanced accuracy, AUROC, F1, plus logistic-regression
and random-forest checks) and replace the column everywhere. Calibration lowers
separability for HALO on all datasets (0.99 to 0.90, 0.94 to 0.74, 0.78 to 0.54), CorGAN on
all (0.76 to 0.62, 0.84 to 0.76, 0.75 to 0.63) and PromptEHR on MIMIC-III (0.86 to 0.79);
it raises GPT-2 slightly on MIMIC-III (0.80 to 0.83) and leaves it unchanged elsewhere.
GPT-2's realism lever is truncation (0.80 to 0.60 when removed); calibration on top holds
it. The flat discriminators agree with the LSTM on direction in 14 of 15 cells.

**Co-occurrence.** Because a marginal match is gameable, we now measure dependence beyond
the marginals: the code-code phi correlation over the 200 most prevalent codes and the
comorbidity log-odds ratio over the 40 most prevalent codes, against real held-out
patients. Calibration leaves GPT-2's phi correlation unchanged (0.574 to 0.574; ceiling
0.66), moves it within 0.02 on the other datasets, lowers HALO's from 0.53 to 0.48 and 0.58
to 0.54, raises PromptEHR's, and lowers the conditional-prevalence error in every cell but
one. Two regressions, which we name in the paper: PromptEHR on MIMIC-IV (log-odds error
1.02 to 1.16) and HALO on eICU (0.70 to 0.85), where boosting a per-code sigmoid inflates
co-occurrence. The same metrics expose the alternatives: low-ESS raking collapses the joint
(HALO phi correlation 0.21 to 0.29 against 0.53) and thinning deletes it (MedGAN 0.19 to
0.07) even while the discriminator calls those samples realistic. Contribution 1 becomes
"without regressing co-occurrence structure, privacy, or utility", with the exceptions
named, and Limitations states that calibration is not a realism method.

**Fine-tuning GPT-2.** Not run in the window; the claim is one actuator for five decoders
without touching weights. A companion HALO study found a DPO-style fine-tune below the
training-free controller; we cite it and list the GPT-2 fine-tune as future work.

**Sampling hyperparameters.** Reference decoding is top-k 50, top-p 0.95, temperature 1
(HuggingFace defaults); HALO Bernoulli at temperature 1; GANs threshold 0.5. We ran the
sweep (top-k off/50/1000, top-p 0.95/1, temperature 0.8/1/1.2, both arms). Removing
truncation restores most of GPT-2's bottom-half mass (0.001 to 1.04); temperature 1.2
over-emits it four-fold and moves the mortality rate from 0.78 to 0.42 (real 0.39);
calibration lifts it at all 18 settings, fully when truncation is off and part way under
top-k 50, and holds PJ within 0.66 to 0.72 across the untruncated settings where reference
decoding ranges from 0.53 to 0.70. The knob does not exist for HALO, CorGAN or MedGAN.

**Training and discriminator details.** A table of architecture, epochs, optimiser, batch
size, validation split and checkpoint selection (PyHealth defaults) and a pipeline
paragraph for the discriminator go into Appendix B and Section 3.2; the ML-utility column
becomes the AUROC gap the text promises.
