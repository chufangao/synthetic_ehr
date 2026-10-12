# Author response (concise)

We thank the reviewer. We ran the requested baselines and realism analyses on all five
generators, three datasets and three seeds, rebuilt our discriminator, and attach a
companion PDF with figures and a summary table.

**Selection baselines and cost.** We added importance resampling (patient weights raked to
the training prevalence on 6k to 36k pools), rejection sampling with the same weights, and
per-code thinning. The result is split and the paper will say so. Against the best
selection baseline in each of 15 generator-dataset cells, calibration wins bottom-half
prevalence mass in 11 and code-code correlation in 10, but prevalence Jaccard in only 4 and
the balanced discriminator in 7. The split is structural. Selection cannot create codes the
pool lacks (truncated GPT-2 emits four fifths of MIMIC-III's codes in no patient) and cannot
deflate a uniform over-emitter (HALO on MIMIC: effective sample size under 1 percent, four
in five delivered records duplicated, 7 million rejection draws). Where the pool already
holds the tail, selection wins on PJ and the discriminator: three of five generators on
eICU's 940-code vocabulary, and untruncated GPT-2, at the cost of a pool five times the
delivery and a fifth to a third of the delivered records duplicated. Thinning, not calibration, repairs a saturated GAN decoder (MedGAN PJ 0.02 to
0.74) and deletes its dependence. Calibration costs a fixed 16k draws on MIMIC with no pool and no
duplication. All three baselines, this scorecard and a cost figure go into the paper, and
Contribution 1 becomes: restores tail prevalence for any decoder exposing logits, without
a pool, duplication or training, with the cells where selection wins named.

**Realism.** Our discriminator trained on the full real split against 6k synthetic
patients and reported accuracy, so its majority rate was 0.86 to 0.96. We rebuilt it
(balanced classes, patient split, balanced accuracy, AUROC, F1, flat-model checks) and
replace the column. Calibration lowers separability for HALO and CorGAN everywhere and
PromptEHR on MIMIC-III, raises GPT-2 on MIMIC-III by 0.03, and moves the rest within 0.02.
A new co-occurrence analysis (phi correlation over the top 200 codes, comorbidity log-odds
over the top 40, against held-out patients) shows calibration leaves GPT-2's dependence
unchanged and HALO's within 0.05, and regresses it in three cells the paper will name
(PromptEHR on MIMIC-IV, HALO on eICU, CorGAN on eICU). Low-ESS raking collapses dependence
(HALO phi 0.53 to 0.29). Limitations will state that calibration is not a realism method.

**Sampling hyperparameters.** Reference decoding is top-k 50, top-p 0.95, temperature 1;
we will state it. For GPT-2 the point is major: removing truncation alone lifts PJ from
0.57 to 0.70 and restores most of the tail. Calibration composes with it and removes the
sensitivity: calibrated PJ stays within 0.66 to 0.72 across all untruncated settings where
reference decoding ranges from 0.53 to 0.70 and over-emits the tail up to five-fold at
temperature 1.2. The sweep goes into the appendix.

**Fine-tuning GPT-2.** Not run. The claim is one actuator for five decoders without
touching weights; a companion HALO study found a DPO-style fine-tune below the
training-free controller, which we cite, and we list the GPT-2 fine-tune as future work.

**Details.** Appendix B gains a training table (architecture, epochs, optimiser, batch,
validation split, checkpoint rule, wall-clock), Section 3.2 a discriminator pipeline
paragraph, and the ML-utility column becomes the AUROC gap the text promises.
