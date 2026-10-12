# Author response, short form (for a character-limited response box)

DRAFT for Andy. Numbers as in response_draft.md; the companion PDF holds the figures and table.

We thank the reviewer. The two central points are one question: does the per-code bias
buy marginal fidelity by spending realism, and would selecting among the generator's own
samples be the cheaper and safer fix? We ran both comparisons on all five generators and
three datasets (three seeds) and fixed a flaw in our realism metric.

**Distribution-free baselines and cost.** We implemented importance resampling and
rejection sampling on the generator's own reference-decoded samples. Each patient is
weighted by the ratio of the training to the generated distribution, the product over
codes of the per-code prevalence ratio for codes present and of the complementary ratio for
codes absent; importance resampling draws the 6,000 deliverable patients with replacement
proportional to the weight, and rejection sampling accepts a patient with probability equal
to its weight over the maximum. Pools run from the paper's 6,000 reference patients to
36,000. In every generator-dataset cell the weights collapse, because the ratio is a product
over thousands of per-code terms and a handful of patients carry almost all of it. The
effective sample size is 1 to 5 patients in 13 of 15 cells (40 to 63 for HALO on MIMIC-IV,
535 for MedGAN on eICU); the delivered 6,000 contain a few dozen distinct records in most
cells; prevalence Jaccard falls below unweighted reference decoding (0.01 to 0.13 against
0.24 to 0.72, with HALO on MIMIC-IV at 0.25 against 0.53); the rebuilt discriminator
separates the result at 0.99 to 1.00; and rejection sampling needs 6 to 180 million
generator draws to accept 6,000 patients. Pools of 18k to 36k move these figures by at most
0.06. Calibration reaches prevalence Jaccard 0.39 to 0.79 with 6,000 distinct records from
a fixed 16k draws (26k on eICU) and beats both baselines on every metric in every cell
where either method moves the marginal at all; MedGAN on the MIMIC vocabularies, whose
saturated decoder emits almost every code in almost every patient, is beyond both. Both
baselines, their effective sample sizes and their draw counts go into the paper as a table
and a cost figure.

**Realism.** Our LSTM discriminator was trained on the entire real training split against
6,000 synthetic patients and scored by accuracy, so its majority-class rate was 0.86 to
0.96 and the column mostly measured imbalance. We rebuilt it (real subsampled to the
synthetic count, 80/20 patient split, balanced accuracy, AUROC, F1, plus logistic-regression
and random-forest checks) and replace the column everywhere. Calibration lowers
separability for HALO on all datasets (0.99 to 0.90, 0.94 to 0.74, 0.78 to 0.54), CorGAN on
all (0.76 to 0.62, 0.84 to 0.76, 0.75 to 0.63) and PromptEHR on MIMIC-III (0.86 to 0.79);
it raises GPT-2 slightly on MIMIC-III (0.80 to 0.83) and leaves it unchanged elsewhere.
GPT-2's realism lever is truncation (0.80 to 0.60 when removed); calibration on top holds
it. The flat discriminators agree with the LSTM on direction in 14 of 15 cells. The
resampled baselines, built from a few records, are separable at 0.99 to 1.00.

**Co-occurrence.** Because a marginal match is gameable, we now measure dependence beyond
the marginals: the code-code phi correlation over the 200 most prevalent codes and the
comorbidity log-odds ratio over the 40 most prevalent codes, against real held-out
patients. Calibration leaves GPT-2's phi correlation unchanged (0.574 to 0.574; ceiling
0.66), moves it within 0.02 on the other datasets, lowers HALO's from 0.53 to 0.48 and 0.58
to 0.54, raises PromptEHR's, and lowers the conditional-prevalence error in every cell but
one. Three regressions, which we name in the paper: PromptEHR on MIMIC-IV (log-odds error
1.02 to 1.16) and HALO on eICU (0.70 to 0.85), where boosting a per-code sigmoid inflates
co-occurrence, and CorGAN on eICU (phi correlation 0.66 to 0.45). The resampled baselines
lose the dependence entirely (phi correlation below 0.25 against 0.37 to 0.66 for reference
decoding). Contribution 1 becomes "without regressing co-occurrence structure, privacy, or
utility", with the exceptions named, and Limitations states that calibration is not a
realism method.

**Fine-tuning GPT-2.** Not run in the window; the claim is one actuator for five decoders
without touching weights. A companion HALO study found a DPO-style fine-tune below the
training-free controller; we cite it and list the GPT-2 fine-tune as future work.

**Sampling hyperparameters.** Reference decoding is top-k 50, top-p 0.95, temperature 1
(HuggingFace defaults); HALO Bernoulli at temperature 1; GANs threshold 0.5. We ran the
sweep (top-k off/50/1000, top-p 0.95/1, temperature 0.8/1/1.2, both arms, MIMIC-III and
MIMIC-IV). Removing truncation restores most of GPT-2's bottom-half mass (0.001 to 1.04);
temperature 1.2 over-emits it more than four-fold and moves the mortality rate from 0.78 to
0.42 (real 0.39); calibration lifts the tail at all 18 settings, fully when truncation is
off and part way under top-k 50, and holds PJ within 0.66 to 0.72 across the untruncated
settings where reference decoding ranges from 0.53 to 0.70. The knob does not exist for
HALO, CorGAN or MedGAN.

**Training and discriminator details.** A table of architecture, epochs, optimiser, batch
size, validation split and checkpoint selection (PyHealth defaults) and a pipeline
paragraph for the discriminator go into Appendix B and Section 3.2; the ML-utility column
becomes the AUROC gap the text promises.
