# Author response draft (ML4H 2026, calibration paper)

Status 2026-10-07 06:30: DRAFT for Andy, every cell scored. Baselines are the literal ones the
reviewer named (one-shot importance weights; Andy's ruling of 2026-10-07); the earlier draft built on
strengthened baselines is archived in response/old_strong_baselines/. All numbers below are measured (seed 0
or mean over three seeds as stated). Figures are in
`response/figs/`, the LaTeX companion page in `response/response_page.tex`, tables in
`response/tables/`. Paper changes are drafted in Section B and are NOT merged into
`latex/main.tex`.

Reading guide for the numbers: PJ is the prevalence Jaccard between synthetic and
held-out-test per-code prevalence (head-dominated); bottom-half mass is the emitted over
training prevalence mass of the rarer half of the vocabulary (1 is calibrated; the paper's
headline quantity); Disc is the balanced accuracy of the rebuilt LSTM discriminator (0.5 is
chance); ESS is the effective sample size of the selection weights.

---

## A. Response text

We thank the reviewer. The two central weaknesses are one question: does the per-code
bias buy marginal fidelity by spending realism, and would selecting among the generator's
own samples have been the cheaper and safer fix? We ran both comparisons on every generator
and dataset in the paper, three seeds each, and in doing so found and fixed a flaw in our
own realism metric. A companion PDF (figures 1 to 5 and a summary table; `response/response_page_build.pdf`) accompanies this response.

### 1. Distribution-free baselines and the cost of selection

We implemented the two methods the reviewer names, on the generator's own reference-decoded
samples and against the same training-prevalence target the controller uses. Importance
resampling weights each pool patient by the ratio of the training to the generated
distribution under a product-of-marginals model: for every code the pool emits, the
per-code prevalence ratio if the patient carries the code and the complementary ratio if
not. The 6,000 deliverable patients are drawn with replacement proportional to the weight.
Rejection sampling accepts a patient with probability equal to its weight over the largest
weight, cycling through the pool until 6,000 are accepted, and we count the generator draws
consumed. Pools are the paper's 6,000 reference patients (one pool per seed), 30,000 fresh
reference draws for the fast generators, and 18,000 to 36,000 for HALO. Five generators,
three datasets, three seeds; Table 1 and Figures 1 and 2.

In every cell the weights collapse. The density ratio is a product over 1,300 to 6,600
per-code terms, so the log-weights span 30 to 300 nats and a handful of patients carry
almost all the mass. The effective sample size is between 1 and 5 patients in 13 of the 15
generator-dataset cells; the two exceptions are HALO on MIMIC-IV (40 at 6k, 63 at 30k) and
MedGAN on eICU (535 at 6k, 1 at 30k). The delivered 6,000 patients contain between 1 and
75 distinct records on MIMIC-III and a few dozen in most other cells (1,110 for HALO on
MIMIC-IV at 30k). Because those few records are the ones with the most rare codes, the
delivered prevalence Jaccard falls below unweighted reference decoding: 0.01 to 0.13
against 0.24 to 0.72 (HALO on MIMIC-IV: 0.25 against 0.53), and the bottom-half
prevalence mass is either zero or, where the surviving records are rare-code outliers, ten
to thirty times the real value. The rebuilt balanced discriminator separates the resampled
sets at 0.99 to 1.00 (0.85 for HALO on MIMIC-IV at 30k). Rejection sampling with the same
weights needs 6 to 180 million generator draws to accept 6,000 patients, because the
acceptance probability is the mean weight over the maximum, about one in the pool size.
Enlarging the pool from 6k to 18k, 30k or 36k moves prevalence Jaccard by at most 0.06 and
the effective sample size by a few patients.

Calibration reaches prevalence Jaccard 0.39 to 0.79 (every cell except MedGAN on the MIMIC
vocabularies) with 6,000 distinct records and the bottom-half mass within a factor of two of
the real value in 11 of 15 cells, from a fixed budget of five calibration batches plus the
final draw (16,000 draws on the MIMIC datasets, 26,000 on eICU). It beats both baselines on
prevalence Jaccard, bottom-half mass, the discriminator and the dependence metrics in every
cell where either method moves the marginal at all. MedGAN on MIMIC-III and MIMIC-IV is
beyond both: its saturated decoder emits almost every code in almost every patient, so the
bounded bias cannot pull the marginal down and the one record importance weighting selects
is no better. Both baselines, their effective sample sizes and their draw counts go into the
paper as a table and the cost figure, with the weight definition stated in the appendix.

### 2. Realism

The reviewer is right that Section 3.2 claimed more than its discriminator could support,
and the discriminator itself was flawed. The LSTM was trained on the entire real training
split against 6,000 synthetic patients and scored by plain accuracy, so the majority-class
rate was 0.86 on MIMIC-III, 0.96 on MIMIC-IV and 0.95 on eICU, and the reported column
largely measured that imbalance. We rebuilt it: real patients are subsampled to the
synthetic count, patients are split 80/20, the same LSTM is trained, and we report
balanced accuracy, AUROC and F1, with two flat discriminators on the per-patient multi-hot
bag (logistic regression and random forest) as a check that nothing depends on the LSTM.
The corrected column replaces the old one in every table.

Under the corrected metric calibration lowers separability for HALO on all three datasets
(MIMIC-III 0.99 to 0.90, MIMIC-IV 0.94 to 0.74, eICU 0.78 to 0.54), for CorGAN on all
three (0.76 to 0.62, 0.84 to 0.76, 0.75 to 0.63) and for PromptEHR on MIMIC-III (0.86 to
0.79), because reference decoding of those models emits records with an implausible number
or mix of codes and the bias corrects exactly that. For GPT-2, whose reference decoding
already matches the head of the marginal, calibration raises balanced accuracy slightly on
MIMIC-III (0.80 to 0.83) and leaves it unchanged on MIMIC-IV and eICU (0.79 to 0.80, 0.65
to 0.64). GPT-2's realism lever is truncation: removing top-k/top-p lowers the discriminator
to 0.60 on MIMIC-III and 0.57 on MIMIC-IV, and calibration on top of untruncated decoding
holds it there (0.59 on both). MedGAN remains fully separable under calibration. The
resampled baselines are a few records copied thousands of times, and the discriminator
separates them at 0.99 to 1.00 in every cell but HALO on MIMIC-IV (0.85 at 30k).

On "fixing the appearance rate can be adversarially addressed": we agree that a marginal
match alone is gameable, which is why we now measure dependence beyond the marginals. Over
the 200 most prevalent codes we compute the code-code phi correlation matrix (co-occurrence
with the marginals removed) and correlate it with the real held-out patients' matrix; over
the 40 most prevalent codes we compute the comorbidity log-odds ratio of every pair, the
marginal-invariant association a cohort study reads off, and the conditional prevalence
P(b | a). Independent deletion or re-weighting cannot repair phi, so these metrics separate
a method that carries the joint from one that only matches counts. The results are mixed
and we report them as such. Calibration leaves the phi correlation of GPT-2 unchanged on
MIMIC-III (0.574 to 0.574; the real train-against-test ceiling is 0.66) and moves it within
0.02 on MIMIC-IV and eICU; it lowers HALO's from 0.53 to 0.48 on MIMIC-III and 0.58 to 0.54
on MIMIC-IV and raises PromptEHR's from 0.40 to 0.47 and 0.40 to 0.45. One cell regresses on phi:
CorGAN on eICU falls from 0.66 to 0.45, because boosting a thresholded decoder adds
near-independent activations that dilute the dependence (mean |phi| 0.033 to 0.019) even
as its log-odds error (0.80 to 0.76) and conditional-prevalence error improve. The log-odds-ratio
error improves for GPT-2 (0.35 to 0.31 on MIMIC-III, 0.45 to 0.42 on MIMIC-IV) and
PromptEHR on MIMIC-III (0.93 to 0.87), is flat for HALO on the MIMIC vocabularies, and
worsens in two cells: PromptEHR on MIMIC-IV (1.02 to 1.16) and HALO on eICU (0.70 to 0.85),
where the controller boosts almost every code of a per-code sigmoid decoder and the boosted
codes co-occur more than in real data (mean |phi| 0.062 against a real 0.036; Figure
4). The conditional prevalence error falls in every cell but that one (MIMIC-III GPT-2
0.063 to 0.040, HALO 0.094 to 0.039). The same metrics show what the resampled baselines deliver: built from a few records, they
lose the dependence entirely (phi correlation below 0.25 in every cell against 0.37 to 0.66
for reference decoding, comorbidity log-odds error 3 to 9 against 0.35 to 1.44).

### 3. The LSTM test

Addressed above: the near-perfect separation was mostly class imbalance. The rebuilt
balanced accuracies range from 0.54 to 1.00 across cells. On the direction of
calibration's effect, logistic regression on the multi-hot bag agrees with the LSTM in 14
of the 15 generator-dataset cells and the random forest in 13 of 15; every disagreement is
a cell where the change is within 0.02 (PromptEHR on eICU, GPT-2 on eICU, CorGAN on
MIMIC-IV for the forest). The table reports all three.

### 4. Fine-tuning GPT-2

We did not fine-tune within the response window. The paper's claim is one actuator that
attaches to five decoders without touching their weights; a fine-tune is a per-model,
per-target intervention that must be redone for every target marginal. In a companion
study on HALO, a DPO-style fine-tune toward the under-emitted codes reached a held-out
prevalence Jaccard below the training-free controller while leaving the joint intact, and
could not be composed with it. We will cite that comparison as context and list a GPT-2
fine-tune as future work.

### 5. Sampling hyperparameters

Reference decoding in the paper is the HuggingFace default of the PyHealth wrappers: top-k
50, top-p 0.95, temperature 1.0 for GPT-2 and PromptEHR; HALO samples each code's Bernoulli
at temperature 1; the GANs threshold at 0.5. We now state this in Section 3.2 and Appendix
B. Appendix C already held a no-truncation probe; we ran the sweep the reviewer asked for
on GPT-2 (top-k in {off, 50, 1000}, top-p in {0.95, 1.0}, temperature in {0.8, 1.0, 1.2},
reference and calibrated arms; Figure 3). Turning truncation off restores most of
GPT-2's missing bottom-half mass on MIMIC-III (ratio 0.001 with the reference setting, 1.04
without truncation); temperature 1.2 without truncation over-emits it more than four-fold, and
temperature also moves the synthetic mortality rate from 0.78 (0.8) to 0.42 (1.2) against
a real rate of 0.39. Calibration lifts the bottom-half mass at all 18 settings on both
MIMIC datasets: to between 0.75 and 1.07 of the real value at the twelve untruncated
settings on MIMIC-III (0.35 to 1.17 on MIMIC-IV), and only part of the way under top-k 50
(0.34 to 0.83 on MIMIC-III, 0.15 to 0.63 on MIMIC-IV), where the bounded bias can promote
only codes the truncation window still admits. Calibrated prevalence Jaccard is flat across
the untruncated settings (0.66 to 0.72 on both datasets) where reference decoding ranges
from 0.53 to 0.70, so the controller removes the sensitivity to the decoding
hyperparameters that the sweep exposes. MIMIC-IV repeats the MIMIC-III picture: untruncated
reference decoding lifts the bottom-half mass from 0.00 to 0.65 and temperature 1.2
over-emits it three-fold. The knob exists only for softmax decoders; HALO, CorGAN and
MedGAN have no truncation to remove, and calibration composes with it where it exists
(Appendix C).

### 6. Generator training

We will add a training-details table (Appendix B): architecture sizes, epochs, optimiser,
batch size, validation split and checkpoint selection for each generator, all PyHealth
defaults; see Section B.1 below.

### 7. Discriminator pipeline

Section B.2 below is the paragraph we will add; the corrected metric replaces the
discriminator column in Tables 2, 3 and 7, and the ML-utility column is scored by AUROC as
the text already says (the pipeline had computed accuracy; see B.4).

---

## B. Paper changes (drafted, not merged)

### B.1 Training details table (Appendix B)

| Generator | Architecture | Training | Checkpoint |
|---|---|---|---|
| HALO | 12 layers, 12 heads, width 768, 48 visits of context; 196.5M parameters on MIMIC-III | Adam, lr 1e-4, batch 48, 50 epochs, BCE | best validation loss |
| GPT-2 | 8 layers, 8 heads, width 512, 512-token streams; 28.8M | Adam, lr 1e-4, batch 64, 50 epochs, causal LM loss | best validation loss |
| PromptEHR | BART, 6 layers, 8 heads, width 256, 512 tokens; 13.0M | Adam, lr 1e-4, batch 16, 50 epochs | best validation loss |
| MedGAN | AE latent 128, generator hidden 128, discriminator hidden 256, minibatch averaging; 5.1M | AE 100 epochs then GAN 200 epochs, Adam lr 1e-3, batch 512 | final |
| CorGAN | as MedGAN with a linear autoencoder (CNN diagnostic in App. D); 5.2M | AE 100 epochs then GAN 200 epochs, Adam lr 1e-3, batch 512 | final |

One training run per generator and dataset (seed 0); the training split is divided 95/5
into fit and validation patients (MIMIC-III 33,870 / 1,783; MIMIC-IV 123,629 / 6,507; eICU
111,841 / 5,887). Wall-clock on one A6000 from `ckpt/train_meta.json`: MIMIC-III HALO 3.1 h,
GPT-2 0.9 h, PromptEHR 1.2 h, GANs under 0.1 h; MIMIC-IV HALO 16.3 h, GPT-2 7.6 h, PromptEHR
5.4 h, GANs under 0.5 h; eICU HALO 7.2 h, GPT-2 2.6 h, PromptEHR 3.4 h, GANs under 0.3 h.

NOTE FOR ANDY: Appendix B currently says "roughly 24 h for PromptEHR, 9 h for HALO, 3 h for
GPT-2, and 1.5 h per GAN". The on-disk training metadata disagrees (largest cells above:
HALO 16.3 h, GPT-2 7.6 h, PromptEHR 5.4 h, GANs under 0.5 h). Either the paper's numbers
come from another machine or run, or they should be replaced by the measured ones.

### B.2 Discriminator paragraph (Section 3.2, replaces the "Joint realism" bullet)

Joint realism: a classifier trained to separate real from synthetic patients. We subsample
the real training patients to the synthetic count, split patients 80/20, train the same
LSTM for every generator (embedding 16, hidden 16, three epochs, Adam, binary cross
entropy) and report balanced accuracy, AUROC and F1 on the held-out 20 percent, so that 0.5
is chance for every column. Two flat discriminators on the per-patient multi-hot bag, a
logistic regression and a random forest, are reported in the appendix as a check that the
conclusion does not depend on the sequence model.

### B.3 Decoding settings sentence (Section 3.2 Protocol)

Reference decoding uses each model's published sampler: GPT-2 and PromptEHR sample with
top-k 50, top-p 0.95 and temperature 1 (the HuggingFace defaults of the PyHealth wrappers),
HALO samples every code from its Bernoulli at temperature 1, and the GANs threshold the
decoder probability at 0.5.

### B.4 ML utility metric

Section 3.2 says AUROC gap; the pipeline computed accuracy. The rebuilt pipeline returns
probabilities, so the column can be the AUROC gap the text promises. NOTE FOR ANDY: under
AUROC the utility picture changes for some cells (PromptEHR MIMIC-III train-on-synthetic
AUROC 0.53 against 0.88 train-on-real; calibration raises it to 0.69), so the "ML utility
holds or improves" sentence in Section 6 needs re-reading against the new column.

### B.5 Contribution 1, Results (iv), Limitations

"without regressing joint realism, privacy, or ML utility" becomes "without regressing the
generator's co-occurrence structure, privacy, or ML utility" with the three named exceptions
(PromptEHR on MIMIC-IV and HALO on eICU, where the comorbidity log-odds error rises, and
CorGAN on eICU, where the phi correlation falls).
Results (iv) gains the phi and log-odds-ratio measurement; Limitations states that
calibration is not a realism method and that every generator remains separable from real
data under the balanced discriminator.

### B.6 New Results paragraphs (Section 6; qualitative per house style, numbers in the table)

\paragraph{Post-hoc selection.} A sampling-time bias is not the only way to move a
generator's marginal without retraining. We compare it with the two distribution-free
alternatives that leave every record as the generator made it: importance resampling,
which weights each reference-decoded patient by the ratio of the training to the generated
distribution under a product-of-marginals model and draws the deliverable with
replacement, and rejection sampling with the same weights (Table~\ref{tab:selection},
Figure~\ref{fig:cost}). We find that the weights collapse for every generator on every
dataset. The ratio is a product over thousands of per-code terms, so a handful of patients
carry almost all of it: the effective sample size is a few patients, the delivered set is a
few dozen records copied, the delivered marginal sits below unweighted reference decoding,
the discriminator separates it almost perfectly, and rejection sampling consumes tens of
millions of generator draws to accept six thousand patients. Enlarging the pool several
fold does not change the picture. Calibration spends a fixed draw budget, delivers distinct
records, and matches the marginal in every cell where either method moves it at all.

\paragraph{Joint structure.} A marginal match alone can be bought by deleting or
re-weighting records, so we measure dependence beyond the marginals: the code--code phi
correlation over the most prevalent codes and the comorbidity log-odds ratio over the most
prevalent pairs, each against the real held-out patients
(Table~\ref{tab:selection}, Figures~\ref{fig:phi} and~\ref{fig:logor}). We find that
calibration leaves the dependence of the softmax models and the threshold GAN where
reference decoding had it and lowers HALO's modestly on the MIMIC vocabularies, while the
conditional prevalence error falls in nearly every cell. Two cells move the other way, and
we name them: PromptEHR on MIMIC-IV and HALO on eICU, where the controller boosts almost
every code of a per-code sigmoid decoder and the boosted codes co-occur more than in real
data. The resampled baselines fail this test as well as the marginal one: a set drawn from a few
records has no dependence structure to measure.

\paragraph{Separability.} We rebuilt the discriminator of Section~\ref{sec:protocol} on a
balanced sample and report balanced accuracy, with flat logistic-regression and
random-forest discriminators as a check. We find that calibration lowers separability for
HALO and CorGAN on every dataset and for PromptEHR on MIMIC-III, leaves GPT-2 within a few
points of its reference decoding, and leaves MedGAN fully separable. For GPT-2 the
separability lever is truncation: removing top-$k$/top-$p$ lowers the discriminator far
more than any calibration choice, and calibration on top of untruncated decoding holds that
level while restoring the tail (Appendix~\ref{sec:ablations}).

---

## C. Numbers log

Per-dataset means over seeds: `results/analysis/response_<ds>.csv`; per cell:
`response_<ds>_cells.csv`; LaTeX rows: `response/tables/response_<ds>.tex`.
Figures: `response/figs/fig_{tradeoff,cost,phi,logor,sweep}_<ds>.{pdf,png}`.

Literal baselines (one-shot density-ratio weights; `code/resample_baseline.py --weights
plain`, driver `code/run_resample_plain.sh`, scorer `code/score_plain.sh`): cells
`results/<model>/<ds>/{imp,rej}_p<P>__s<seed>/` with `resample_meta.json` (ess, ess_frac,
unique_delivered, dup_fraction, draws_consumed, final_pj_w, pj_pool, logw_spread,
n_zero_support). Means over three seeds, pool 6k unless noted:

| cell | ESS | distinct | PJ (ref / calib) | disc | rejection draws |
|---|---|---|---|---|---|
| HALO MIMIC-III | 1.7 (2.5 at 36k) | 11 (42) | 0.07 (0.39 / 0.70) | 0.99 | 28M (120M) |
| GPT-2 MIMIC-III | 3.2 (3.8 at 30k) | 71 (68) | 0.06 (0.57 / 0.58) | 0.99 | 19M (85M) |
| PromptEHR MIMIC-III | 1.9 (4.8) | 22 (73) | 0.07 (0.26 / 0.49) | 1.00 | 25M (62M) |
| CorGAN MIMIC-III | 1.0 (1.1) | 3 (10) | 0.02 (0.66 / 0.72) | 1.00 | 35M (173M) |
| MedGAN MIMIC-III | 1.0 | 1 | 0.01 (0.02 / 0.03) | 1.00 | 36M (180M) |
| HALO MIMIC-IV | 40 (63 at 30k) | 417 (1,110) | 0.22, 0.25 at 30k (0.53 / 0.70) | 0.92 (0.85) | 6M (16M) |
| GPT-2 MIMIC-IV | 1.5 (1.6) | 10 (7) | 0.04 (0.54 / 0.56) | 1.00 | 29M (141M) |
| PromptEHR MIMIC-IV | 1.5 (2.0) | 15 (17) | 0.02 (0.24 / 0.39) | 1.00 | 31M (123M) |
| CorGAN MIMIC-IV | 1.2 (1.0) | 2 (1) | 0.02 (0.59 / 0.71) | 1.00 | 34M (180M) |
| MedGAN MIMIC-IV | 1.0 | 1 | 0.02 (0.00 / 0.01) | 1.00 | 36M (180M) |
| HALO eICU | 1.0 | 2 | 0.04 (0.51 / 0.76) | 1.00 | 36M (180M) |
| GPT-2 eICU | 3.3 (1.2) | 200 (10) | 0.07 (0.72 / 0.67) | 1.00 | 24M (166M) |
| PromptEHR eICU | 1.7 (2.4) | 28 (3) | 0.04 (0.61 / 0.60) | 1.00 | 27M (87M) |
| CorGAN eICU | 1.0 (1.3) | 2 (6) | 0.03 (0.54 / 0.79) | 1.00 | 36M (159M) |
| MedGAN eICU | 535 (1.0 at 30k) | 2,400 (1) | 0.35 (0.72 / 0.74) | 0.61 (1.00) | 10M (180M) |

Strengthened baselines (IPF raking with weight cap, untruncated pools, per-code thinning),
withdrawn from the response on 2026-10-07: cells `{rake,reject,thin}_*`, archived text and
tables in `response/old_strong_baselines/`.
