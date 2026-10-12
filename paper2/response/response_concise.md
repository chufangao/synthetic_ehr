# Author response (concise)

We thank the reviewer. We ran the requested baselines and realism analyses on all five
generators, three datasets and three seeds, rebuilt our discriminator, and attach a
companion PDF with figures and a summary table.

**Distribution-free baselines and cost.** We implemented the two methods the reviewer
names on the generator's own reference-decoded samples. Importance resampling weights each
patient by the ratio of the training to the generated distribution, the product over codes
of the per-code prevalence ratio for codes present and of the complementary ratio for codes
absent, and draws the 6,000 deliverable patients with replacement. Rejection sampling
accepts a patient with probability equal to that weight over its maximum. In every cell the
weights collapse: the ratio is a product over thousands of per-code terms, so a handful of
patients carry almost all the weight. The effective sample size is 1 to 5 patients in 13 of
15 cells (40 to 63 for HALO on MIMIC-IV, 535 for MedGAN on eICU), the delivered 6,000
contain a few dozen distinct records in most cells, prevalence Jaccard falls below
unweighted reference decoding (0.01 to 0.13 against 0.24 to 0.72), the rebuilt
discriminator separates the result at 0.99 to 1.00, and rejection sampling needs 6 to 180
million generator draws to accept 6,000 patients. Pools of 18k to 36k move these figures by
at most 0.06. Calibration reaches prevalence Jaccard 0.39 to 0.79 with 6,000 distinct
records from a fixed 16k draws and beats both baselines on every metric in every cell where
either method moves the marginal at all; MedGAN on the MIMIC vocabularies is beyond both.
Both baselines, their effective sample sizes and their draw counts go into the paper as a
table and a cost figure.

**Realism.** Our discriminator trained on the full real split against 6k synthetic
patients and reported accuracy, so its majority rate was 0.86 to 0.96. We rebuilt it
(balanced classes, patient split, balanced accuracy, AUROC, F1, flat-model checks) and
replace the column. Calibration lowers separability for HALO and CorGAN on every dataset
and PromptEHR on MIMIC-III, raises GPT-2 on MIMIC-III by 0.03, and moves the rest within
0.02. The resampled baselines, built from a few records, are separable at 0.99 to 1.00. A
new co-occurrence analysis (phi correlation over the top 200 codes and comorbidity log-odds
over the top 40, against held-out patients) shows calibration leaves GPT-2's dependence
unchanged and HALO's within 0.05, and regresses it in three cells the paper will name
(PromptEHR on MIMIC-IV, HALO on eICU, CorGAN on eICU); the resampled sets lose it entirely
(phi correlation below 0.25 against 0.37 to 0.66 for reference decoding). Limitations will
state that calibration is not a realism method.

**Sampling hyperparameters.** Reference decoding is top-k 50, top-p 0.95, temperature 1;
we will state it. For GPT-2 the point is major: removing truncation alone lifts prevalence
Jaccard from 0.57 to 0.70 and restores most of the tail. Calibration composes with it and
removes the sensitivity: calibrated prevalence Jaccard stays within 0.66 to 0.72 across all
untruncated settings where reference decoding ranges from 0.53 to 0.70 and over-emits the
tail up to five-fold at temperature 1.2. The sweep goes into the appendix.

**Fine-tuning GPT-2.** Not run. The claim is one actuator for five decoders without
touching weights; a companion HALO study found a DPO-style fine-tune below the
training-free controller, which we cite, and we list the GPT-2 fine-tune as future work.

**Details.** Appendix B gains a training table (architecture, epochs, optimiser, batch,
validation split, checkpoint rule, wall-clock), Section 3.2 a discriminator pipeline
paragraph, and the ML-utility column becomes the AUROC gap the text promises.
