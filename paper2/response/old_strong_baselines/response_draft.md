# Author response draft (ML4H 2026, calibration paper)

Status 2026-10-07 04:30: DRAFT for Andy, every cell scored. All numbers below are measured (seed 0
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

We added three post-hoc selection baselines on the paper's evaluation stack. Importance
resampling rakes patient weights on a pool of reference-decoded patients until the weighted
per-code prevalence matches the training prevalence (iterative proportional fitting on
patient weights, one code margin at a time, with the controller's measurement floor), then
draws the deliverable 6,000 patients with replacement. Rejection sampling accepts each pool
patient with probability proportional to the same weight. Per-code thinning deletes each
code with probability one minus the target-to-emitted prevalence ratio. Pools are the
saved reference sample (6k), 18k to 36k for HALO (36k on MIMIC-III, 30k on MIMIC-IV and
eICU), 30k for the fast generators, and 30k untruncated pools for the two softmax models.

Two facts about selection decide most cells. First, it can only re-weight patients the
pool contains. Under reference decoding GPT-2 emits 5,215 of MIMIC-III's 6,520 codes in
none of 6,000 patients, and CorGAN's threshold decoder emits none of the rarer half; no
weighting creates a code that is absent. Raking the truncated GPT-2 pool lifts PJ from 0.57
to 0.63 (0.67 with a 30k pool) while the bottom-half prevalence mass stays at zero, and the
6,000 delivered patients contain 848 distinct records (ESS 7 percent). Calibration lifts
the bottom-half mass from 0.001 to 1.0 at the same PJ (0.58) with 6,000 distinct records.
Second, a decoder that over-emits every stratum, as HALO does on both MIMIC vocabularies,
makes the code margins jointly infeasible for selection: every patient carries excess codes,
so the weights collapse onto the few sparse ones. On MIMIC-III HALO raking reaches PJ 0.42
to 0.46 at pool sizes from 6k to 36k with an effective sample size below one percent (770
to 1,280 distinct patients), and the discriminator separates the result at 0.99; rejection
sampling with the same weights consumes about 8 million draws. Calibration reaches PJ 0.70,
bottom-half mass 1.26, and discriminator 0.90 from 16,000 draws. MIMIC-IV repeats the
pattern more weakly: raking a 30k pool reaches PJ 0.64 and bottom-half mass 0.73 at ESS 0.3
percent, with 1,470 distinct patients among the 6,000 delivered and discriminator 0.78,
against 0.70, 1.79 and 0.74 for calibration, and rejection sampling consumes 6 million draws.

Where the pool has tail support, selection works, and we say so. On the untruncated GPT-2
pool of 30,000 patients, raking matches the training marginal almost exactly (weighted
Jaccard 0.997 before sampling), delivers PJ 0.74 and bottom-half mass 0.81 at ESS 41
percent with 19 percent duplicated records, and the balanced discriminator cannot tell the
result from real patients (0.50). Calibration on untruncated decoding reaches PJ 0.72 and
bottom-half mass 1.00 with no duplication, at discriminator 0.59, the same as untruncated
reference decoding (0.60). The cost comparison is Figure 2: the controller spends a
fixed five batches of 2,000 plus the final 6,000 draws (16,000 on the MIMIC datasets,
26,000 on eICU); raking spends the pool (30,000 here) and returns a duplicated sample;
rejection sampling with the same weights needs 132,000 draws to accept 6,000 patients. On
eICU, whose 941-code vocabulary is mostly head codes and where HALO under-emits, raking
also reaches a higher PJ than calibration for HALO (0.79 vs 0.76 at ESS 18 percent) while
leaving the bottom-half mass at 0.67 against 1.05. Per-code thinning is the right tool for
one generator we had written off: MedGAN's saturated decoder cannot be moved by a bounded
bias, but deleting codes to the target ratio brings its PJ from 0.02 to 0.74 and its
bottom-half mass to 0.98 on MIMIC-III (0.73 and 1.0 on MIMIC-IV), with the discriminator
falling from 1.00 to 0.64. On eICU the same holds for GPT-2, PromptEHR and MedGAN: raking a 30k pool beats
calibration on PJ (0.80, 0.78 and 0.81 against 0.67, 0.60 and 0.74) and on the discriminator
(0.52, 0.63 and 0.61 against 0.64, 0.74 and 0.64) at effective sample sizes of 8 to 37
percent, while calibration keeps the bottom-half mass nearer the real value (1.11, 0.52 and
0.96 against 0.28, 0.10 and 0.75). Scored cell by cell against the best selection baseline,
calibration wins the bottom-half mass in 11 of 15 cells and the phi correlation in 10 (4
ties), and wins PJ in 4 and the balanced discriminator in 7; its losses on PJ are GPT-2 on
every dataset, the three eICU cells above, MedGAN on the MIMIC vocabularies, and three
cells within 0.04. We will add all three baselines to the paper, with this table and this
scorecard, and state plainly where each one wins.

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
holds it there (0.59 on both). MedGAN remains fully separable under calibration and only
thinning moves it. The selection baselines are no less realistic per record than the pool
they select from, by construction; their cost is duplication, visible as the pool-size
labels in Figure 1.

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
0.063 to 0.040, HALO 0.094 to 0.039). The same metrics expose the post-hoc baselines:
selection with a small effective sample size collapses the joint through duplication (HALO
raking on MIMIC-III: phi correlation 0.21 to 0.29 against 0.53 for reference decoding,
log-odds error 0.54 to 0.77 against 0.35; GPT-2 raking on the truncated pool 0.44 against
0.57), and per-code thinning matches the marginal while deleting the dependence (HALO 0.53
to 0.44; MedGAN 0.19 to 0.07, the same sample the discriminator finds most realistic).
Raking the untruncated GPT-2 pool is the one selection baseline that keeps the joint (phi
correlation 0.56 against 0.59 for calibrated untruncated decoding). We will restate contribution 1 as "without regressing
the generator's co-occurrence structure, privacy, or utility" with these measurements in
Section 6 and the two regressions named, and the Limitations will say that calibration is
not a realism method and that every generator remains separable from real data.

### 3. The LSTM test

Addressed above: the near-perfect separation was mostly class imbalance. The rebuilt
balanced accuracies range from 0.50 to 1.00 across cells. On the direction of
calibration's effect, logistic regression on the multi-hot bag agrees with the LSTM in 14
of the 15 generator-dataset cells and the random forest in 13 of 15; every disagreement is
a cell where the change is within 0.02 (PromptEHR on eICU, GPT-2 on eICU, CorGAN on
MIMIC-IV for the forest). The one place the two views split sharply is thinned HALO, where
the linear bag model is at chance and the sequence model is not; the table reports both.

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
generator's co-occurrence structure, privacy, or ML utility" with the two named exceptions
(PromptEHR on MIMIC-IV and HALO on eICU, where the comorbidity log-odds error rises).
Results (iv) gains the phi and log-odds-ratio measurement; Limitations states that
calibration is not a realism method and that every generator remains separable from real
data under the balanced discriminator.

### B.6 New Results paragraphs (Section 6; qualitative per house style, numbers in the table)

\paragraph{Post-hoc selection.} A sampling-time bias is not the only way to move a
generator's marginal without retraining. We compare it with three post-hoc alternatives
that leave every record as the generator made it: importance resampling, which rakes
patient weights on a pool of reference-decoded records until the weighted prevalence
matches the training prevalence and then draws the deliverable with replacement, rejection
sampling with the same weights, and per-code thinning (Table~\ref{tab:selection}). We find
that selection is bounded by the pool. It cannot create a code the pool never emits, so
under truncated softmax or threshold decoding the rarer half of the vocabulary stays at
zero however large the pool, and it cannot deflate a decoder that over-emits every stratum,
so for HALO the weights collapse onto a few sparse records and the effective sample size
stays below one percent of the pool. Where the pool has tail support, as for the softmax
models decoded without truncation, raking matches the marginal as closely as calibration
and is the least separable sample we produce, at the price of a pool several times the
deliverable and a delivered set with duplicated records. Thinning is the right tool for
one generator the bias cannot reach: MedGAN's saturated decoder sits beyond the clamp, and
deleting codes to the target ratio restores its marginal and most of its tail mass.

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
data. The post-hoc alternatives fail this test where they pass the marginal one: raking with
a small effective sample size collapses the dependence through duplication, and thinning
deletes it, most visibly for MedGAN, whose thinned sample the discriminator finds realistic
and whose phi correlation falls to a fraction of the reference value.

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
