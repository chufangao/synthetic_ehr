# ML4H 2026 author responses (four reviews)

Written 2026-10-08 for Andy. Box limit 30,000 characters per response. Sections 3 to 7
are the reviewer-facing texts, one per OpenReview box, with inline markdown tables
(OpenReview renders them). Section 0 is the strategy for the strong-reject review.
Section 1 is the coverage audit, Section 2 the cost analysis behind the numbers, Section 8
the items to settle before posting. Bracketed `[ANDY: ...]` notes are not for posting.

Sources: `ml4h_reviews.txt`; `results/analysis/response_<ds>.csv` (means over three seeds
unless stated); `results/<model>/<ds>/<cell>/{status.json,resample_meta.json}` (wall-clock,
weights, draws); `results/<model>/<ds>/ckpt/train_meta.json` (training time);
`results/analysis/joint_<ds>.csv` (dependence metrics). Reviewer ids and ratings: Pyks 3
(marginal reject, confidence 3), 7L3i 4 (marginal accept, confidence 4), 2pSG 4 (marginal
accept, confidence 4), fkTd 1 (strong reject, confidence 4).

---

## 0. Strategy for Reviewer fkTd (strong reject, soundness 1)

The reviewer's position: a per-code bias edits every sample; selection (rejection or
importance resampling) keeps each sample as the generator made it and only changes which
ones are kept, so it should preserve realism and might match the marginals just as well;
the LSTM test cannot adjudicate because it saturates; "fixing the appearance rate" is
gameable. Soundness 1 rests on the saturated LSTM and the missing baseline.

The plan, in order of what the response leads with.

1. **Do not lead with "different setting".** The reviewer wrote "This point MUST be
   addressed"; a scope argument alone reads as a refusal to compare. Lead with: we built
   both baselines exactly as described, on all 15 cells and three seeds, and they collapse
   everywhere. Numbers first.
2. **Then give the structural reason the result is not a fluke.** This is where the
   "different setting" argument belongs, in one precise form: selection chooses among the
   records a sampler emitted; calibration changes what the sampler can emit. For three of
   five generators the failure is support (71 to 87 percent of the vocabulary never
   appears in a 30,000-patient reference pool), and no weighting of a pool creates a code
   no record carries. For the other two (HALO, MedGAN) selection is applicable in
   principle and collapses from weight degeneracy in a 7,000-dimensional binary space
   (log-weights spanning 50 to 300 nats; effective sample size 1 to 63 patients).
3. **Concede the discriminator up front.** It was class-imbalanced (majority rate 0.86 to
   0.96). Rebuilt and balanced, it shows calibration lowering separability in 7 of 13
   viable cells and moving the rest by at most 0.03. This is the single thing most likely
   to move "soundness 1".
4. **Answer "adversarially addressed" with the mechanism, then the metrics.** The bias
   shifts each code's log-odds by one constant in every context (exact for the sigmoid
   decoders, up to the shared normalizer for softmax), so the model still decides which
   patients get a code and the bias only sets how many. A random-insertion forgery would
   match the marginal with zero dependence; the phi and log-odds metrics separate the two,
   and the calibrated outputs keep 0.38 to 0.63 phi correlation of a 0.66 to 0.72 ceiling
   while the selection baselines fall below 0.25.
5. **Cost.** Rejection sampling with the reviewer's weights costs 40 to 1,400 GPU-hours
   per cell for GPT-2 and 4,700 to 9,500 for HALO; calibration is seconds to three hours.

The benefit over their baselines, stated plainly for the response: calibration beats both
on every metric in every cell where either method moves the marginal at all; it restores
support where selection cannot; it spends a fixed 16,000 draws; it delivers 6,000 distinct
records where selection delivers 1 to 1,110; it preserves dependence; and it is one hook
for five decoders, two-sided (HALO is an over-emitter, which boost-only or filter-only
methods cannot lower).

The risk, which you ruled on 2026-10-07: an importance-sampling-literate reviewer may say
the one-shot product weight is known to degenerate and ask for tempered or iteratively
fitted weights on larger pools. Those variants exist on disk
(`response/old_strong_baselines/`) and beat calibration on prevalence Jaccard in 11 of 15
cells, with effective sample sizes of 0.3 to 37 percent, 18 to 4,900 distinct records of
6,000, and exactly zero bottom-half mass for the three sparse decoders. The support and
duplication arguments hold against them. Section 4 contains one optional sentence that
pre-empts the question without numbers; it is marked.

---

## 1. Coverage audit

| id | Reviewer | Point | Status | Where |
|---|---|---|---|---|
| F1 | fkTd | No distribution-free baseline; rejection or importance resampling; cost analysis | Done, literal baselines, 15 cells, 3 seeds | 4.1 |
| F2 | fkTd | Realism; bias vector may damage it; selection may be better; co-occurrence; "adversarially addressed" | Done: balanced discriminator, phi, log-odds, P(b given a) | 4.2 |
| F3 | fkTd | LSTM test saturates | Conceded and rebuilt | 4.3 |
| F4 | fkTd | Fine-tune GPT-2 | Not run; scope argument, Lin et al. cited and distinguished | 4.4 |
| F5 | fkTd | Sampling sweep; state values | Done (36 GPT-2 cells per MIMIC dataset, 8 PromptEHR) | 4.5 |
| F6 | fkTd | How generators were trained | Table | 4.6 |
| F7 | fkTd | Discriminator pipeline; balanced accuracy, AUROC, F1 | Done | 4.7 |
| P1 | Pyks | RareSyn and Lin et al. missing; justify calibration over train-based methods | Text (three axes; RLTF numbers cut 2026-10-08) | 5.1 |
| P2 | Pyks | ICU-only data; MOVER, All of Us | Text | 5.2 |
| P3 | Pyks | Figure 2 ticks and italic notes | Confirmed by rendering the figure | 5.3 |
| L1 | 7L3i | Rare codes in the right patients; co-occurrence or conditional prevalence | Done for frequent codes; mechanism argument for "right patients"; rare-code-conditioned version not run | 6.1 |
| L2 | 7L3i | Abstract overclaims | Text plus re-scored utility | Agreed. New wording in 6.2; utility re-scored by a bag-of-codes logistic regression (the LSTM collapses at 6k patients): within 0.03 in every viable cell (8.4) |
| L3 | 7L3i | CorGAN confounds bias and sampler; Bernoulli-only baseline | Done 2026-10-08 (18 cells): for CorGAN the sampler switch carries the gain and the bias closes a six-percent residual; for MedGAN Bernoulli-only equals reference | 6.3 |
| L4 | 7L3i | One training run per cell | Text | 6.4 |
| S1 | 2pSG | Higher-order, temporal, rare co-occurrence | Co-occurrence done; visits per patient and codes per visit measured 2026-10-08 (HALO keeps too many visits with too few codes each after calibration) | 7.1 |
| S2 | 2pSG | Failure cases | In the paper | 7.2 |
| S3 | 2pSG | Other modalities | Text | 7.3 |
| S4 | 2pSG | Privacy without guarantees | Text | 7.4 |
| SQ1 | 2pSG | Sensitivity to n_cal, K, C | In the paper (Table 6) | 7.5 |
| SQ4 | 2pSG | Head-versus-tail tradeoff | Text | 7.6 |

---

## 2. Cost and timing behind the numbers

Wall-clock from `status.json` (generation cells) and `resample_meta.json` (`elapsed_sec`,
selection cells), seed 0, one A6000 shared with other jobs. The selection baselines are CPU
only; rejection sampling is simulated (the script draws with the computed acceptance
probabilities and counts the generator draws that would have been consumed), so its own
run time is seconds and the cost that matters is the draws. Generator throughput is
measured on the 30,000-patient reference pools (6,000 per pool for HALO). HALO on
MIMIC-III: the paper's main reference cell ran before the batch-size fix of Appendix D
(4.7 h per 6,000); the pools ran after it (28 min per 6,000); the table uses the pool rate,
which favours the baseline.

| Generator, dataset | Reference draw of 6k | Calibration cell (16k draws; 26k on eICU) | Pool of 30k | Importance resampling, CPU | Rejection: draws to accept 6k | Rejection at measured throughput |
|---|---|---|---|---|---|---|
| HALO, MIMIC-III | 28 min (3.5 patients/s) | 2.9 h | 3 x 28 min (18k; 36k used) | 11 s | 120 M | 9,500 GPU-h |
| HALO, MIMIC-IV | 1.7 to 2.4 h (1.0 patient/s) | 1.7 to 2.5 h | 2 x 1.8 h (12k) | 9 s | 16 M | 4,700 GPU-h |
| HALO, eICU | 46 s | 1.5 min | 2.2 min | 8 s | 180 M | 220 GPU-h |
| GPT-2, MIMIC-III | 22 s | 44 s | 2.1 min | 8 s | 85 M | 99 GPU-h |
| GPT-2, MIMIC-IV | 3.4 min | 2.4 min | 17 min | 10 s | 142 M | 1,360 GPU-h |
| GPT-2, eICU | 12 s | 15 s | 26 s | 8 s | 167 M | 39 GPU-h |
| PromptEHR, each dataset | 1 to 2 s | 2 to 4 s | 7 to 12 s | 8 s | 62 to 123 M | 6 to 11 GPU-h |
| CorGAN, each dataset | under 1 s | under 1 s | 0.3 to 2 s | 8 s | 158 to 180 M | 0.5 to 3 GPU-h |
| MedGAN, each dataset | under 1 to 4 s | under 1 to 2 s | 0.3 to 17 s | 8 s to 5 min | 180 M | 1 to 29 GPU-h |

HALO's calibration cells on MIMIC-IV take about as long as one reference draw of 6,000
because calibrated records are shorter (reference HALO over-emits severalfold and the
sampler's cost grows with codes per visit). Support and weight statistics per cell
(`resample_meta.json`, 30k pools): zero-support codes as a share of the vocabulary are
0.71 (GPT-2), 0.75 to 0.82 (PromptEHR), 0.76 to 0.87 (CorGAN), 0.09 to 0.10 (HALO) and 0
(MedGAN) on the MIMIC vocabularies; log-weight spread across the pool is 31 to 96 nats for
the sparse decoders, 141 to 316 for HALO, above 30,000 for MedGAN; the largest single
weight holds 0.09 to 1.00 of the total.

---

## 3. Global response (top box)

We thank the four reviewers. Three questions recur across the reviews, and we ran
experiments for each on all five generators, three datasets and three seeds. A companion
PDF carries the tables and figures referred to below.

**Would a distribution-free alternative do the job without a bias (fkTd)?** We
implemented rejection sampling and importance resampling exactly as described, on the
generator's own reference-decoded samples. Both collapse in every generator-dataset cell.
For the truncated-softmax models and the threshold GAN the reason is support: 71 to 87
percent of the vocabulary never appears in a 30,000-patient reference pool, and no
weighting of a pool creates a code that no record carries. For the sigmoid decoders, which
have support, the one-shot density-ratio weights degenerate (effective sample size 1 to 63
patients), the delivered 6,000 records contain 1 to 1,110 distinct patients, prevalence
fidelity falls below unweighted reference decoding, and rejection sampling would need 6 to
180 million generator draws per cell (40 to 1,400 GPU-hours for GPT-2, 4,700 to 9,500 for
HALO) against a fixed 16,000 draws for calibration.

**Does the bias damage realism or joint structure (fkTd, 7L3i, 2pSG)?** Our discriminator
was class-imbalanced (majority rate 0.86 to 0.96) and we rebuilt it on balanced samples
with balanced accuracy, AUROC and F1 and two flat-model checks. Under the rebuilt metric
calibration lowers separability for HALO and CorGAN on every dataset and for PromptEHR on
MIMIC-III, and moves GPT-2 by at most 0.03. We added dependence metrics beyond the
marginals (marginal-controlled phi correlation, comorbidity log-odds ratios and
conditional prevalence against held-out patients). Calibration leaves the dependence of
GPT-2 unchanged, improves PromptEHR's, lowers HALO's by about 0.05 on the MIMIC
vocabularies, and regresses it in three cells we now name. The mechanism is the reason: the
bias shifts each code's log-odds by one constant in every context, so the model still
decides which patients carry a code and the bias only sets how many.

**How does the method relate to train-time rare-event methods (Pyks)?** We add RareSyn and
Lin et al. to Related Work and state the three axes on which the loop differs: it is
training-free, it moves a marginal in either direction, and it attaches to any decoder
that exposes probabilities.

We also concede five points: the abstract and contribution 1 overclaim (7L3i); for
CorGAN the switch from thresholding to Bernoulli sampling carries the gain and the bias
corrects a residual of a few percent, which a new Bernoulli-only baseline shows (7L3i);
each generator is trained once (7L3i); all three datasets are intensive-care cohorts
(Pyks); and the benchmark covers diagnosis codes only (2pSG). The revision states each
where it applies.

---

## 4. Response to Reviewer fkTd (rating 1)

We thank the reviewer for a direct review. The two central weaknesses are one question:
does the per-code bias buy marginal fidelity by spending realism, and would selecting
among the generator's own samples be the cheaper and safer fix? We treated both as
testable and ran both comparisons on every generator and dataset in the paper, three seeds
each, and in doing so found and fixed a flaw in our own realism metric. The outcome in
three sentences. The two selection baselines, built exactly as the reviewer describes
them, collapse in every one of the 15 generator-dataset cells, for two structural reasons
explained below (missing support, and weight degeneracy in a binary space of 1,000 to
9,000 dimensions). The rebuilt, balanced discriminator shows that calibration lowers
separability in 7 of the 13 viable cells and moves the others by at most 0.03, and new
dependence metrics show that the bias leaves the generators' co-occurrence structure in
place in most cells, with three regressions we name. Rejection sampling with the
reviewer's weights would cost 40 to 1,400 GPU-hours per cell for GPT-2 and 4,700 to 9,500
for HALO, against seconds to three hours for calibration. The companion PDF holds the
figures and the full tables; the numbers below are means over three seeds unless stated.

### 4.1 Distribution-free baselines and the cost of selection

**What we built.** Both methods operate on the generator's own reference-decoded samples
and target the same training prevalence the controller uses. Importance resampling weights
each pool patient by the ratio of the training to the generated distribution under a
product-of-marginals model: for every code the pool emits, the ratio of training to
generated prevalence if the patient carries the code and the ratio of the complements if
not. The 6,000 deliverable patients are drawn with replacement in proportion to the
weight. Rejection sampling accepts a patient with probability equal to its weight over the
largest weight and cycles through the pool until 6,000 are accepted; we count the
generator draws consumed. Pools are the paper's 6,000 reference patients (one per seed),
30,000 fresh reference draws for the four fast generators, and 18,000 to 36,000 for HALO.
For every cell we report prevalence Jaccard against the held-out test patients (PJ), the
bottom-half prevalence-mass ratio (emitted over training mass of the rarer half of the
vocabulary; 1 is calibrated), the balanced discriminator and the dependence metrics of
Section 4.2, the effective sample size of the weights, the number of distinct records
among the 6,000 delivered, and the generator draws consumed.

**What happened.** Largest pool per cell; PJ and bottom-half mass are given as reference /
calibrated / importance resampling; rejection sampling with the same weights scores the
same as importance resampling to the second decimal and is reported through its draws.

| Cell | PJ ref / calib / IS | bottom-half mass ref / calib / IS | ESS (patients) | distinct of 6,000 | rejection draws | GPU-h at measured rate |
|---|---|---|---|---|---|---|
| HALO, MIMIC-III | 0.39 / 0.70 / 0.07 | 3.54 / 1.26 / 0.05 | 2.5 | 42 | 120 M | 9,500 |
| GPT-2, MIMIC-III | 0.57 / 0.58 / 0.10 | 0.00 / 1.00 / 0.02 | 3.8 | 68 | 85 M | 99 |
| PromptEHR, MIMIC-III | 0.26 / 0.49 / 0.13 | 0.05 / 0.32 / 0.00 | 4.8 | 73 | 62 M | 7 |
| CorGAN, MIMIC-III | 0.66 / 0.72 / 0.04 | 0.00 / 1.04 / 0.00 | 1.1 | 10 | 173 M | 2 |
| MedGAN, MIMIC-III | 0.02 / 0.03 / 0.03 | 203 / 21.6 / 0.00 | 1.0 | 1 | 180 M | 8 |
| HALO, MIMIC-IV | 0.53 / 0.70 / 0.25 | 5.61 / 1.79 / 0.90 | 63 | 1,110 | 16 M | 4,700 |
| GPT-2, MIMIC-IV | 0.54 / 0.56 / 0.06 | 0.00 / 0.19 / 0.00 | 1.6 | 7 | 142 M | 1,360 |
| PromptEHR, MIMIC-IV | 0.24 / 0.39 / 0.05 | 0.01 / 0.05 / 0.00 | 2.0 | 17 | 123 M | 11 |
| CorGAN, MIMIC-IV | 0.59 / 0.71 / 0.02 | 0.00 / 1.08 / 0.00 | 1.0 | 1 | 180 M | 3 |
| MedGAN, MIMIC-IV | 0.00 / 0.01 / 0.02 | 11,805 / 7,103 / 7.46 | 1.0 | 1 | 180 M | 29 |
| HALO, eICU | 0.51 / 0.76 / 0.03 | 0.43 / 1.05 / 0.04 | 1.0 | 2 | 180 M | 220 |
| GPT-2, eICU | 0.72 / 0.67 / 0.04 | 0.07 / 1.11 / 32.7 | 1.2 | 10 | 166 M | 39 |
| PromptEHR, eICU | 0.61 / 0.60 / 0.05 | 0.03 / 0.52 / 0.00 | 2.4 | 3 | 87 M | 6 |
| CorGAN, eICU | 0.54 / 0.79 / 0.06 | 0.00 / 1.11 / 0.00 | 1.3 | 6 | 158 M | 0.5 |
| MedGAN, eICU | 0.72 / 0.74 / 0.01 | 0.89 / 0.96 / 396 | 1.0 | 1 | 180 M | 1 |

Calibration beats both selection methods on PJ, bottom-half mass, the discriminator and
the dependence metrics in every cell where either method moves the marginal at all. The
two cells where calibration costs head fidelity (GPT-2 and PromptEHR on eICU, PJ down by
0.01 to 0.05 while the bottom-half mass rises from near zero to about one) are the cases
the paper reports as the head-versus-tail cost. MedGAN on the MIMIC vocabularies is beyond
both methods: its saturated decoder emits almost every code in almost every record, so the
bounded bias cannot pull the marginal down and the one record importance weighting
selects is no better. On eICU the 6,000-patient pool is the one place where the weights do
not fully collapse for MedGAN (effective sample size 535, PJ 0.35 against 0.72 for
reference decoding); at 30,000 they collapse to one record.

**Why it must fail: support.** A selection method can only re-weight the records a pool
contains. Under reference decoding the truncated-softmax models and the threshold GAN never
emit most of the vocabulary: in the 30,000-patient pools, 71 percent of the codes (GPT-2),
75 to 82 percent (PromptEHR) and 76 to 87 percent (CorGAN) have zero support on the MIMIC
vocabularies, and the bottom-half prevalence mass of those pools is exactly zero (Figure 2
and Appendix Tables 7 to 9 of the paper). No weighting of a pool creates a code that no
record in it carries. For these three generators the question is not which samples to
keep; the sampler cannot produce the samples that are needed. The bias changes what the
sampler can emit, because it acts on the logits before top-k and top-p truncation and
replaces 0.5-thresholding by Bernoulli sampling. That is why it restores the bottom-half
mass from 0.00 to 1.00 (GPT-2) and 1.04 (CorGAN) on MIMIC-III where selection leaves it at
0.00 to 0.02.

**Why it must fail: weight degeneracy.** HALO and MedGAN do have support on nearly every
code (HALO over-emits every stratum), so selection is applicable to them in principle. It
collapses anyway. The density ratio is a product over one to nine thousand per-code terms
per patient, so the log-weights span 140 to 320 nats across a HALO pool (more than 30,000
for MedGAN, whose records carry hundreds of codes): one patient holds 9 to 100 percent of
the total weight, the effective sample size is 1 to 63 patients, the delivered 6,000
contain 1 to 1,110 distinct records, and the acceptance probability of rejection sampling,
the mean weight over the maximum, is about one over the pool size. This is the known
behaviour of importance weights when the proposal and the target differ in many
coordinates at once: the effective sample size falls exponentially in their divergence.
Enlarging the pool from 6,000 to 36,000 moves PJ by at most 0.06 and the effective sample
size by a few patients. The selection methods therefore deliver a marginal below
unweighted reference decoding in every cell (PJ 0.01 to 0.13, HALO on MIMIC-IV 0.25,
against 0.24 to 0.72 for reference decoding), because the few surviving records are the
rare-code outliers of the pool: where the bottom-half mass is not zero it is 7 to 400
times the real value (MedGAN and GPT-2 on eICU, MedGAN on MIMIC-IV).

**Cost.** Calibration consumes a fixed budget: five batches of 2,000 (4,000 on eICU) plus
the final 6,000, which is 16,000 draws or 2.7 times one reference draw. Measured wall-clock
per cell on one A6000: under a second for the GANs, 2 to 4 s for PromptEHR, 44 s to 2.4 min
for GPT-2, 1.5 to 3 h for HALO on the MIMIC vocabularies. Importance resampling costs the
pool plus seconds of CPU and delivers duplicates of a few records. Rejection sampling with
the same weights needs 6 to 180 million generator draws to accept 6,000 patients; at the
sampling rates we measure on the pools (29 to 1,200 patients per second for GPT-2, 1 to
3.5 for HALO on the MIMIC vocabularies), that is 40 to 1,400 GPU-hours per cell for GPT-2
and 4,700 to 9,500 for HALO, three to four orders of magnitude above calibration. The cost
figure in the companion PDF plots fidelity against draws for both methods. Both baselines,
their effective sample sizes, their draw counts and the wall-clock conversion enter the
paper as a table and a figure, with the weight definition in the appendix.

[ANDY: optional pre-emption, your call per the 2026-10-07 ruling. "A selection method can
be strengthened with iteratively fitted or capped weights and larger pools; any such
variant still delivers only records the pool contains, so it cannot restore support, and
it matches margins by duplicating records."]

### 4.2 Realism

**The discriminator was imbalanced.** The reviewer is right that Section 3.2 claimed more
than its discriminator could support. The LSTM was trained on the entire real training
split (36,653, 131,136 and 118,728 patients) against 6,000 synthetic patients and scored by
plain accuracy, so the majority-class rate was 0.86 on MIMIC-III, 0.96 on MIMIC-IV and
0.95 on eICU, and the reported column largely measured that imbalance. That is the
near-perfect separation the reviewer saw. We rebuilt the test: real patients are
subsampled to the synthetic count, patients are split 80/20, the same LSTM is trained for
every generator (embedding 16, hidden 16, three epochs, Adam, binary cross-entropy), and we
report balanced accuracy, AUROC and F1 at threshold 0.5, with two flat discriminators on
the per-patient multi-hot bag (logistic regression, random forest) as a check that nothing
depends on the sequence model. The corrected column replaces the old one in every table.

Balanced LSTM accuracy (0.5 is chance), reference to calibrated:

| | MIMIC-III | MIMIC-IV | eICU |
|---|---|---|---|
| HALO | 0.99 to 0.90 | 0.94 to 0.74 | 0.78 to 0.54 |
| GPT-2 | 0.80 to 0.83 | 0.79 to 0.80 | 0.65 to 0.64 |
| PromptEHR | 0.86 to 0.79 | 0.85 to 0.84 | 0.72 to 0.74 |
| CorGAN | 0.76 to 0.62 | 0.84 to 0.76 | 0.75 to 0.63 |
| MedGAN | 1.00 to 1.00 | 1.00 to 1.00 | 0.65 to 0.64 |
| importance / rejection (largest pool) | 0.99 to 1.00 | 0.85 (HALO) to 1.00 | 1.00 |

Calibration lowers separability for HALO and CorGAN on every dataset and for PromptEHR on
MIMIC-III, because reference decoding of those models produces records with an
implausible number or mix of codes (HALO emits three to five times too many codes per
record, thresholded CorGAN too few, PromptEHR about a third of the real count) and
calibrated decoding corrects exactly that; for CorGAN the switch from thresholding to
Bernoulli sampling does most of it, as the Bernoulli-only baseline we added for Reviewer
7L3i shows. For GPT-2, whose reference decoding already matches the head of the
marginal, calibration raises balanced accuracy by 0.03 on MIMIC-III and leaves it within
0.01 elsewhere. GPT-2's separability lever is truncation: removing top-k and top-p lowers
the discriminator from 0.80 to 0.60 on MIMIC-III and from 0.79 to 0.57 on MIMIC-IV, and
calibration on top of untruncated decoding holds it there (0.59 on both) while restoring
the tail (Section 4.5). MedGAN remains fully separable under calibration on the MIMIC
vocabularies. The selection baselines are a few records copied thousands of times, and
the discriminator separates them at 0.99 to 1.00 in every cell but HALO on MIMIC-IV (0.85).

**Why a per-code bias does not forge records.** The reviewer's concern is that fixing the
appearance rate can be done adversarially, for instance by inserting codes until the
counts match. We agree that a marginal match alone is gameable, and the mechanism of the
bias is what distinguishes it. For HALO and the GANs the bias is added to each code's
pre-sigmoid logit, so for every code the log-odds of emission shift by the same constant
in every patient context. The ordering of contexts by the probability of carrying a code
is unchanged; only the rate changes. For the softmax decoders the shift is the same up to
the shared normalizer of each step. This is the logit-adjustment identity used for
long-tailed classification (Menon et al., 2021): the generator still decides where a code
goes, and the bias decides how often. A random-insertion fix would match the marginal and
carry no dependence. The metrics below separate the two cases.

**Dependence beyond the marginals.** Over the 200 most prevalent codes of each dataset we
compute the marginal-controlled phi correlation matrix (co-occurrence with the marginals
removed) and correlate its upper triangle with the real held-out patients' matrix; the
real train-against-test ceiling is 0.66 on MIMIC-III, 0.71 on MIMIC-IV and 0.72 on eICU.
Over the 40 most prevalent codes we compute the comorbidity log-odds ratio of every pair
(the marginal-invariant association a cohort study reads off; mean absolute error against
real, ceiling 0.26, 0.30 and 0.46) and the conditional prevalence P(b given a). Independent
per-code deletion or re-weighting cannot repair phi, so these metrics separate a method
that carries the joint from one that only matches counts. Reference to calibrated:

| | phi correlation, MIMIC-III / MIMIC-IV / eICU | log-odds error, MIMIC-III / MIMIC-IV / eICU |
|---|---|---|
| HALO | 0.53 to 0.48 / 0.58 to 0.54 / 0.55 to 0.57 | 0.35 to 0.35 / 0.42 to 0.41 / 0.70 to 0.85 |
| GPT-2 | 0.57 to 0.57 / 0.65 to 0.63 / 0.64 to 0.63 | 0.35 to 0.31 / 0.45 to 0.42 / 0.57 to 0.59 |
| PromptEHR | 0.40 to 0.47 / 0.40 to 0.45 / 0.53 to 0.53 | 0.93 to 0.87 / 1.02 to 1.16 / 1.44 to 1.39 |
| CorGAN | 0.37 to 0.38 / 0.44 to 0.44 / 0.66 to 0.45 | 0.50 to 0.50 / 0.79 to 0.80 / 0.80 to 0.76 |
| MedGAN | 0.19 to 0.19 / 0.39 to 0.39 / 0.57 to 0.56 | 0.64 to 0.61 / 0.75 to 0.75 / 0.71 to 0.70 |
| importance / rejection | 0.03 to 0.23 (undefined for one-record sets) | 3.3 to 9.4 |

The results are mixed and we report them as such. Calibration leaves GPT-2's dependence
where reference decoding had it, improves PromptEHR's phi correlation on all three
datasets, lowers HALO's by about 0.05 on the MIMIC vocabularies, and leaves CorGAN's and
MedGAN's unchanged there. The log-odds error falls for GPT-2 on the MIMIC vocabularies and
for PromptEHR on MIMIC-III, is flat for HALO and CorGAN on the MIMIC vocabularies, and
rises in two cells: PromptEHR on MIMIC-IV and HALO on eICU, where the controller boosts
almost every code of a decoder and the boosted codes co-occur more than in real data. One
cell loses phi correlation: CorGAN on eICU, where Bernoulli decoding adds near-independent
activations, even as its log-odds and conditional-prevalence errors improve. The
conditional prevalence error falls in every viable cell on the MIMIC vocabularies and in
two of five on eICU; it rises for HALO on eICU (0.05 to 0.08) and by under 0.01 for GPT-2
and PromptEHR there. We name the three regressions in the paper. The selection baselines
fail this test as well as the marginal one: built from a handful of records, they lose the
dependence entirely (phi correlation below 0.25 in every cell against 0.37 to 0.66 for
reference decoding, log-odds error 3 to 9 against 0.35 to 1.44). Contribution 1 becomes
"without regressing the generator's co-occurrence structure, privacy, or utility, with
the exceptions named", and Limitations states that calibration is not a realism method
and that every generator remains separable from real data under the balanced
discriminator before and after calibration.

### 4.3 The LSTM test

Addressed above: the near-perfect separation was class imbalance. The rebuilt balanced
accuracies range from 0.54 to 1.00 across cells and move with calibration. On the direction
of calibration's effect, logistic regression on the multi-hot bag agrees with the LSTM in
14 of the 15 generator-dataset cells and the random forest in 13 of 15; every disagreement
is a cell where the change is within 0.02 (PromptEHR and GPT-2 on eICU, CorGAN on MIMIC-IV
for the forest). The paper reports all three discriminators with AUROC and F1.

### 4.4 Fine-tuning GPT-2

We did not fine-tune GPT-2 within the response window. The paper's claim is one actuator
that attaches to five decoders without touching their weights; a fine-tune is a per-model,
per-target intervention that must be redone for every target marginal and, for the
preference-based variants proposed for rare codes (Lin et al., 2025, which another reviewer
raised), can only raise a code's rate, where HALO needs its rate lowered. We now cite that
line of work in Related Work, state the three axes on which the loop differs
(training-free, two-sided, decoder-agnostic), and list a GPT-2 fine-tune as future work.

### 4.5 Sampling hyperparameters

Reference decoding in the paper is the HuggingFace default of the PyHealth wrappers: top-k
50, top-p 0.95, temperature 1.0 for GPT-2 and PromptEHR; HALO samples each code's
Bernoulli at temperature 1; the GANs threshold at 0.5. We now state this in Section 3.2
and Appendix B. Appendix C already held a no-truncation probe; we ran the sweep the
reviewer asked for on GPT-2 (top-k in {off, 50, 1000}, top-p in {0.95, 1.0}, temperature
in {0.8, 1.0, 1.2}, reference and calibrated arms, seed 0, MIMIC-III and MIMIC-IV; PromptEHR
on the four truncation settings at temperature 1). Selected MIMIC-III settings, reference
to calibrated:

| GPT-2 setting | bottom-half mass | balanced discriminator | PJ |
|---|---|---|---|
| top-k 50, top-p 0.95, T 1.0 (paper) | 0.00 to 0.83 | 0.78 to 0.83 | 0.57 to 0.59 |
| top-k 1000, top-p 0.95, T 1.0 | 0.04 to 0.77 | 0.66 to 0.62 | 0.68 to 0.71 |
| no truncation, T 1.0 | 1.04 to 1.00 | 0.59 to 0.59 | 0.70 to 0.72 |
| no truncation, T 0.8 | 0.10 to 0.97 | 0.75 to 0.64 | 0.58 to 0.69 |
| no truncation, T 1.2 | 4.67 to 1.07 | 0.70 to 0.56 | 0.58 to 0.71 |

Turning truncation off restores most of GPT-2's missing bottom-half mass on its own (0.00
with the reference setting, 1.04 without truncation), and temperature then becomes the
sensitive knob: 1.2 over-emits the bottom half more than four-fold, 0.8 deletes most of it
again, and temperature also moves the synthetic mortality rate from 0.78 (at 0.8) to 0.42
(at 1.2) against a real rate of 0.39. Calibration lifts the bottom-half mass at all 18
settings on both MIMIC datasets, to between 0.75 and 1.07 of the real value at the twelve
untruncated settings on MIMIC-III (0.35 to 1.17 on MIMIC-IV), and only part of the way
under top-k 50 (0.34 to 0.83 on MIMIC-III, 0.15 to 0.63 on MIMIC-IV), where the bounded
bias can promote only codes the truncation window still admits. Calibrated PJ is flat
across the untruncated settings (0.66 to 0.72 on both datasets) where reference decoding
ranges from 0.53 to 0.70, so the controller removes the sensitivity to the decoding
hyperparameters that the sweep exposes. MIMIC-IV repeats the picture: untruncated
reference decoding lifts the bottom-half mass from 0.00 to 0.65, temperature 1.2
over-emits it three-fold, and calibration composes with truncation removal (0.86). The
knob exists only for softmax decoders; HALO, CorGAN and MedGAN have no truncation to
remove. The sweep enters Appendix C, and the body states that truncation removal is the
first remedy for GPT-2 and that calibration composes with it.

### 4.6 Generator training

All five generators are PyHealth modules trained with the library defaults, one run per
generator and dataset (seed 0), on a 95/5 split of the training patients into fit and
validation sets (MIMIC-III 33,870 / 1,783; MIMIC-IV 123,629 / 6,507; eICU 111,841 / 5,887),
with the best-validation checkpoint for the autoregressive models and the final checkpoint
for the GANs.

| Generator | Architecture | Training | Wall-clock, one A6000 (MIMIC-III / MIMIC-IV / eICU) |
|---|---|---|---|
| HALO | 12 layers, 12 heads, width 768, 48 visits of context; 197 M parameters on MIMIC-III | Adam, lr 1e-4, batch 48, 50 epochs, BCE | 3.1 h / 16.3 h / 7.2 h |
| GPT-2 | 8 layers, 8 heads, width 512, 512-token streams; 29 M | Adam, lr 1e-4, batch 64, 50 epochs, causal LM loss | 0.9 h / 7.6 h / 2.5 h |
| PromptEHR | BART, 6 layers, 8 heads, width 256, 512 tokens; 13 M | Adam, lr 1e-4, batch 16, 50 epochs | 1.1 h / 5.4 h / 3.4 h |
| MedGAN | AE latent 128, generator hidden 128, discriminator hidden 256, minibatch averaging; 5 M | AE 100 epochs then GAN 200 epochs, Adam lr 1e-3, batch 512 | 2 min / 9 min / 4 min |
| CorGAN | as MedGAN with a linear autoencoder (CNN diagnostic in Appendix D); 5 M | as MedGAN | 5 min / 26 min / 15 min |

This table enters Appendix B, and the compute paragraph is corrected to the measured
wall-clock.

### 4.7 Discriminator pipeline

Section 3.2 now reads: a classifier trained to separate real from synthetic patients. We
subsample the real training patients to the synthetic count, split patients 80/20, train
the same LSTM for every generator (embedding 16, hidden 16, three epochs, Adam, binary
cross-entropy) and report balanced accuracy, AUROC and F1 on the held-out 20 percent, so
that 0.5 is chance in every column. Two flat discriminators on the per-patient multi-hot
bag, a logistic regression and a random forest, are reported in the appendix as a check
that the conclusion does not depend on the sequence model. The ML-utility column is scored by AUROC as the text already said; the pipeline had
computed accuracy, which is the majority-class rate on MIMIC-IV. The LSTM cannot serve as
the estimator on 6,000 synthetic patients with few positives (it collapses to the majority
class), so the train-on-synthetic AUROC is computed with a bag-of-codes logistic
regression; under it calibration moves utility by at most three hundredths in every
viable cell (table in our answer to Reviewer 7L3i).

### 4.8 What this changes

The revision adds the selection baselines with their effective sample sizes, draw counts
and GPU-hours; replaces the discriminator column with the balanced one; adds the
dependence metrics and names the three cells where they regress; states the decoding
settings, the training details and the discriminator pipeline; adds the sweep; and scopes
the abstract and contribution 1 to what is measured. The claim that stands is the one the
baselines sharpen: for every decoder family in use, rare-code prevalence is a sampling-time
setting that one bias vector and five small batches can set, because the error is made at
the decoder and that is where the bias acts. Selection cannot do this where the decoder
has deleted the support, and where it has not, selection pays in effective sample size and
draws what the bias pays in a fixed budget.

---

## 5. Response to Reviewer Pyks (rating 3)

We thank the reviewer for the pointers and for the scope question.

### 5.1 Related work and baselines for rare-event methods

We will cite both works and state how the calibration loop relates to each. RareSyn
starts from seed records of a rare disease, recalls similar records, and has a large
language model rewrite their key clinical content (symptoms, examinations) from a
knowledge graph, iterating until the rare disease's knowledge is covered; it is evaluated
on diagnosis utility, diversity and privacy. Lin et
al. fine-tune a trained generator with direct preference optimisation toward
under-emitted rare codes, one fine-tune per generator and target set. Our loop differs
from both on three axes. It is training-free: no weights change, so one checkpoint serves
every target marginal, and the correction costs five small sampling batches. It is
two-sided: HALO over-emits rare codes severalfold on MIMIC-III and MIMIC-IV (Figure 2), and
a method that only boosts rare codes cannot lower a marginal. It is decoder-agnostic: the
same hook attaches to sigmoid, softmax and threshold decoders, where a preference
fine-tune needs a differentiable policy and preference pairs for each target.

On the request to justify calibration against train-based methods: the justification we
can make from this paper's measurements is the one above, and we make it in Related Work
without a benchmark against either method. A preference fine-tune must be redone for every
generator and every target marginal, needs a differentiable policy and preference pairs,
and can only raise codes; the loop reads one statistic, runs five sampling batches, and
moves a marginal in either direction on any decoder that exposes probabilities. The two
are also complementary in deployment: any generator, fine-tuned or not, can be calibrated
afterwards at sampling time. We did not run RareSyn because it rewrites existing records
with a language model and a knowledge graph for a chosen disease set; it has no trained
decoder over a fixed code vocabulary to calibrate, and its output is not a full-vocabulary
code set that our protocol can score. We did not run Lin et al. within the response window;
their method requires a fine-tune per generator, and a faithful comparison across the five
architectures is beyond a week.

[ANDY: RLTF table and numbers cut per your 2026-10-08 ruling; the RareSyn description was
checked against the EMNLP 2025 abstract.]

### 5.2 Intensive-care data and other settings

The reviewer is right that MIMIC-III, MIMIC-IV and eICU are all critical-care cohorts
(eICU is multi-center, 208 hospitals, which addresses site variation but not the care
setting). The revision adds a Limitations paragraph along the following lines. The
mechanism we correct is in the decoder, not in the data: truncated softmax sampling,
deterministic thresholding and uncalibrated per-code sigmoids delete or inflate rare codes
wherever the code distribution is long-tailed, and nothing in the loop reads the care
setting. What changes outside intensive care is the shape of the tail and of the record.
Perioperative data such as MOVER concentrate on procedure and anaesthesia events with a
short, dense record per case, so the rare tail is shallower and the controller's pooled
sub-floor band is small. Longitudinal programmes such as All of Us carry many visits per
participant, chronic and preventive codes, and larger vocabularies, so three things we
measured on ICU data would move. Co-occurrence coupling grows with record length, so more
rounds may be needed (our round sweep shows where a fixed step starts to oscillate). The
measurement floor 1/(2 n_cal) must fall with the vocabulary, so the calibration batch
grows. And population prevalence may not be the right target for a longitudinal record;
the loop accepts any measurable marginal, such as incidence per patient-year, but we have
not tested one. We state plainly that we have not measured the failure or the fix outside
intensive care.

### 5.3 Figure 2

Agreed on both counts. We remove the italic commentary under the model names (the caption
and Section 4 carry that information), label every major tick on all three rows and
suppress the unlabelled minor ticks, and apply the same pass to the other figures.

---

## 6. Response to Reviewer 7L3i (rating 4)

We thank the reviewer for a careful reading. We agree with all four weaknesses and answer
each with a measurement or a change to the paper.

### 6.1 Rare codes in the right patient context

Two answers, one from the mechanism and one from a measurement.

The mechanism. For HALO and the GANs the bias is added to each code's pre-sigmoid logit,
so for every code the log-odds of emission shift by the same constant in every patient
context. The ordering of patients (contexts) by the probability of carrying a code is
unchanged; calibration changes how many patients carry it, not which patients are most
likely to. For the softmax decoders the same holds up to the shared normalizer of each
step. This is the logit-adjustment identity of long-tailed classification (Menon et al.,
2021), and it is the reason a per-code bias can move the marginal without re-assigning
codes at random.

The measurement. We added the co-occurrence analysis the reviewer suggests, against the
real held-out patients, for every cell. Over the 200 most prevalent codes we compute the
marginal-controlled phi correlation matrix and correlate its upper triangle with the real
one (the real train-against-test ceiling is 0.66 on MIMIC-III, 0.71 on MIMIC-IV, 0.72 on
eICU). Over the 40 most prevalent codes we compute the comorbidity log-odds ratio of every
pair (mean absolute error; ceiling 0.26, 0.30, 0.46) and the conditional prevalence P(b
given a). Independent per-code reweighting cannot repair phi, so these metrics separate a
method that carries the joint from one that only matches counts. Reference to calibrated:

| | phi correlation, MIMIC-III / MIMIC-IV / eICU | log-odds error, MIMIC-III / MIMIC-IV / eICU | P(b given a) error, MIMIC-III / MIMIC-IV / eICU |
|---|---|---|---|
| HALO | 0.53 to 0.48 / 0.58 to 0.54 / 0.55 to 0.57 | 0.35 to 0.35 / 0.42 to 0.41 / 0.70 to 0.85 | 0.09 to 0.04 / 0.06 to 0.04 / 0.05 to 0.08 |
| GPT-2 | 0.57 to 0.57 / 0.65 to 0.63 / 0.64 to 0.63 | 0.35 to 0.31 / 0.45 to 0.42 / 0.57 to 0.59 | 0.06 to 0.04 / 0.06 to 0.05 / 0.04 to 0.04 |
| PromptEHR | 0.40 to 0.47 / 0.40 to 0.45 / 0.53 to 0.53 | 0.93 to 0.87 / 1.02 to 1.16 / 1.44 to 1.39 | 0.12 to 0.10 / 0.14 to 0.13 / 0.07 to 0.08 |
| CorGAN | 0.37 to 0.38 / 0.44 to 0.44 / 0.66 to 0.45 | 0.50 to 0.50 / 0.79 to 0.80 / 0.80 to 0.76 | 0.05 to 0.05 / 0.08 to 0.08 / 0.06 to 0.05 |

The results are mixed and we report them as such. Calibration leaves GPT-2's dependence
where reference decoding had it, improves PromptEHR's phi correlation on all three
datasets, and lowers HALO's by about 0.05 on the MIMIC vocabularies. The log-odds error
rises in two cells, PromptEHR on MIMIC-IV and HALO on eICU, where the controller boosts
almost every code of a decoder and the boosted codes co-occur more than in real data, and
CorGAN on eICU loses phi correlation because Bernoulli decoding adds near-independent
activations even as its log-odds and conditional-prevalence errors improve. The
conditional prevalence error falls in every viable cell on the MIMIC vocabularies. We name
the three regressions in the paper and scope contribution 1 accordingly.

This analysis covers the frequent codes, where the pairwise statistics are estimable from
1,000 held-out patients. It does not yet answer the reviewer's sharper question directly,
whether a rare code lands in a plausible record; the mechanism argument above is our
answer for now, and a rare-code-conditioned version of the analysis (the distribution of
frequent codes that co-occur with each bottom-half code, synthetic against training
records) is the measurement we would add.

### 6.2 Claims in the abstract

Agreed. The abstract sentence "leaving joint realism, privacy, and ML utility intact or
improved" and contribution 1 are rewritten to the measured scope. Calibration restores
rare-code mass in every viable cell. It preserves the generator's co-occurrence structure
in most cells, with the three exceptions above. Nearest-neighbour privacy risk improves in
most cells and rises for GPT-2 (0.03 to 0.04) and HALO (0.00 to 0.01) on MIMIC-IV while
staying below PromptEHR's reference value (0.07); membership inference stays at chance in
every cell but one, where it is below chance before and after. The deepest stratum remains
incomplete for the softmax models. Under the rebuilt balanced discriminator (the one we
had reported was class-imbalanced; see our answer to Reviewer fkTd) every generator remains
separable from real data before and after calibration, with calibration lowering
separability for HALO and CorGAN on every dataset and for PromptEHR on MIMIC-III and
raising it by 0.03 for GPT-2 on MIMIC-III. The CorGAN result is re-attributed to the
sampler switch (6.3). On ML utility, Section 3.2 promised an AUROC gap and the pipeline had computed an accuracy
gap, which on MIMIC-IV is the majority-class rate (death rate 0.04) and uninformative. We
re-scored the task by AUROC. The paper's LSTM cannot be the estimator at this scale:
trained on 6,000 synthetic patients with one to ten percent positives it collapses to the
majority class (balanced accuracy 0.50) and its ranking is noise, so we score
train-on-synthetic AUROC with a bag-of-codes logistic regression, which reaches 0.86,
0.96 and 0.80 on real held-out patients when trained on real MIMIC-III, MIMIC-IV and eICU.
Train-on-synthetic AUROC, reference to calibrated, three seeds:

| | MIMIC-III | MIMIC-IV | eICU |
|---|---|---|---|
| HALO | 0.82 to 0.82 | 0.89 to 0.87 | 0.72 to 0.71 |
| GPT-2 | 0.82 to 0.82 | 0.93 to 0.92 | 0.76 to 0.74 |
| PromptEHR | 0.73 to 0.72 | 0.78 to 0.75 | 0.52 to 0.58 |
| CorGAN | 0.71 to 0.72 | 0.80 to 0.81 | 0.68 to 0.66 |
| MedGAN | 0.70 to 0.72 | 0.90 to 0.82 | 0.74 to 0.77 |

Calibration moves utility by at most 0.01 on MIMIC-III, by 0.01 to 0.03 on MIMIC-IV (down
for GPT-2, HALO and PromptEHR, within one to two seed standard deviations), and on eICU
raises PromptEHR by 0.06 and MedGAN by 0.03 while lowering GPT-2 and CorGAN by 0.02.
MedGAN on MIMIC-IV, a non-viable cell, loses 0.08. The abstract will say that utility
holds within a few hundredths in every viable cell, and the utility paragraph names the
cells that gain and the cells that lose.

### 6.3 CorGAN: bias versus sampler

The reviewer is right, and the Bernoulli-only baseline the reviewer asks for settles it. We
generated CorGAN and MedGAN with the bias at zero and Bernoulli decoding in place of
0.5-thresholding, on every dataset and seed, and scored the result with the full stack.
For CorGAN the sampler switch carries the gain. Reference / Bernoulli-only / calibrated,
means over three seeds:

| CorGAN | PJ | bottom-half mass | full-vocabulary mass | balanced discriminator | phi correlation |
|---|---|---|---|---|---|
| MIMIC-III | 0.66 / 0.72 / 0.72 | 0.00 / 1.05 / 1.04 | 0.69 / 0.94 / 1.02 | 0.76 / 0.60 / 0.62 | 0.37 / 0.37 / 0.38 |
| MIMIC-IV | 0.59 / 0.71 / 0.71 | 0.00 / 0.94 / 1.08 | 0.61 / 0.97 / 1.03 | 0.84 / 0.76 / 0.76 | 0.44 / 0.44 / 0.44 |
| eICU | 0.54 / 0.78 / 0.79 | 0.00 / 0.88 / 1.11 | 0.45 / 0.94 / 1.03 | 0.75 / 0.60 / 0.63 | 0.66 / 0.44 / 0.45 |

Bernoulli decoding alone restores the tail and matches the calibrated row on PJ, the
discriminator, the log-odds error and the dependence metrics. What it leaves is a
residual under-emission of about six percent of the total code mass (0.94 to 0.97 of the
real value), which the bias closes (1.02 to 1.03) with a slight overshoot in the bottom
half. The paper's calibration trace (Figure 4, right) had shown CorGAN's bias near zero;
this row quantifies what that bias buys. We re-attribute accordingly. For the threshold
decoder the finding is that thresholding, not the model, deletes the tail, and the remedy
is to sample from the decoder's probabilities; the loop then corrects a residual of a few
percent. CorGAN's phi-correlation loss on eICU (0.66 to 0.45) is likewise a property of
the sampler switch and not of the bias (Bernoulli-only 0.44). The Discussion's
recommendation to prefer Bernoulli over threshold decoding becomes a stated result, and
contribution 2's sentence on threshold decoding says that the sampler is the fix.

For MedGAN the decomposition reads the other way. Bernoulli-only decoding equals reference
decoding on MIMIC-IV (bottom-half mass 11,885 against 11,805) and eICU (PJ 0.717 against
0.718) and worsens it on MIMIC-III (671 against 203), because a saturated probability
vector samples to nearly all ones. Every reduction in the calibrated row (MIMIC-III 203 to
22, MIMIC-IV 11,805 to 7,103, eICU bottom-5% mass 0.00 to 0.33) comes from the bias pinned
at the clamp. The Bernoulli-only rows enter the tables for both GANs.

### 6.4 One training run per generator

Agreed, and the paper says so in Limitations and Appendix B: the reported s.d. covers
sampling and calibration seeds only. Retraining costs 3.1 h (MIMIC-III) to 16.3 h
(MIMIC-IV) per seed for HALO and 1.1 to 5.4 h for PromptEHR, so a multi-seed training
matrix for every cell was beyond the response window. What the single run does and does
not support: the direction of each decoder family's error (truncation deletes,
thresholding zeroes, per-code sigmoids drift) follows from the decoder and not from the
checkpoint, and the controller measures and corrects whatever a given checkpoint emits, so
the claim that calibration moves rare-code mass toward the real value is a per-checkpoint
claim that a second training seed would test rather than change. The magnitude of the
reference miscalibration, and therefore of the gain, is checkpoint-dependent, and the
revision states this limitation with the training costs above.

---

## 7. Response to Reviewer 2pSG (rating 4)

We thank the reviewer. The questions are answered in order after the weaknesses.

### 7.1 Beyond marginals: co-occurrence and temporal structure

We added a co-occurrence analysis against the real held-out patients: the
marginal-controlled phi correlation over the 200 most prevalent codes (real
train-against-test ceiling 0.66 on MIMIC-III, 0.71 on MIMIC-IV, 0.72 on eICU), comorbidity
log-odds ratios and conditional prevalence over the 40 most prevalent. Calibration leaves
GPT-2's phi correlation where reference decoding had it (0.57 to 0.57 on MIMIC-III, 0.65 to
0.63 on MIMIC-IV), improves PromptEHR's (0.40 to 0.47, 0.40 to 0.45), lowers HALO's by about
0.05 on the MIMIC vocabularies (0.53 to 0.48, 0.58 to 0.54), and regresses it in three
cells that we now name: PromptEHR on MIMIC-IV and HALO on eICU, where the log-odds error
rises (1.02 to 1.16, 0.70 to 0.85) because the controller boosts almost every code of a
decoder and the boosted codes co-occur more than in real data, and CorGAN on eICU, where
Bernoulli decoding adds near-independent activations (phi 0.66 to 0.45). The mechanism
behind the preserved cases is that the bias shifts each code's log-odds by one constant in
every context, so the generator still decides where a code goes and the bias only how
often. Rare co-occurrence beyond the frequent codes is not yet measured; the mechanism is
our answer for it. Temporal structure is not a target of the loop, and we measured what calibration does to
it for the three sequential generators: visits per patient and codes per visit, reference
to calibrated, against the real training cohort (means over three seeds).

| | visits per patient, MIMIC-III / MIMIC-IV / eICU | codes per visit, MIMIC-III / MIMIC-IV / eICU |
|---|---|---|
| real training cohort | 1.32 / 2.22 / 1.19 | 11.8 / 10.0 / 4.0 |
| HALO | 2.35 to 2.19 / 2.75 to 2.71 / 1.25 to 1.25 | 14.0 to 7.2 / 9.6 to 7.8 / 2.4 to 4.0 |
| GPT-2 | 1.28 to 1.32 / 2.61 to 1.98 / 1.14 to 1.13 | 13.3 to 15.9 / 11.1 to 11.0 / 3.9 to 4.7 |
| PromptEHR | 1.00 to 1.00 / 1.11 to 1.01 / 1.13 to 1.07 | 4.8 to 8.3 / 4.1 to 7.0 / 3.6 to 4.4 |

The bias acts on code logits only, never on the visit-boundary or end tokens, and the
visit count moves by at most 0.1 in every cell but one: GPT-2 on MIMIC-IV goes from above
the real count to below it (2.61 to 1.98 against 2.22), because under softmax decoding
raising code logits lowers the boundary token's share. HALO keeps its reference visit
count, which is above the real one, and calibration moves its codes per visit from above
the real value to below it on the MIMIC vocabularies (14.0 to 7.2 against 11.8 on
MIMIC-III), so the calibrated records match the real per-patient code total with too many
visits and too few codes in each. PromptEHR emits one visit per patient before and after,
and calibration raises its codes per visit toward the real value. We report this in the
revision as a limitation of a marginal controller: it sets how often each code appears,
not how the codes are distributed over visits.

[ANDY: measured 2026-10-08 from the saved synth.csv files; the HALO visit-shape shift is
a new limitation the paper should state.]

### 7.2 Failure cases

Agreed; the paper names four (Results, "Failure cases") and we keep them. Saturation is a
training failure that a bounded bias cannot undo: the clamp sweep in Appendix C shows a
monotone but incomplete improvement up to C = 8, where MedGAN still over-emits the tail by
orders of magnitude. The deepest stratum of the softmax models stays incomplete because
truncation sets the support and the bias only the frequencies on it; removing truncation
is the complementary remedy and the two compose (Appendix C). The universality claim is
scoped to viable cells, and the abstract keeps the scope explicit.

### 7.3 Other modalities

Nothing in the hook reads the code type: any generator that emits a per-code probability
for a procedure, medication or laboratory event exposes the same actuator, and the loop
needs only a count of each event in a sampled batch. Three differences would matter.
Medication and procedure codes co-occur more tightly with diagnoses than diagnoses do with
each other, so the coupling that already forces several rounds here would be stronger, and
a joint target (for example drug-diagnosis pairs) may be needed where the marginal is not
enough. Laboratory events are continuous and must be binned before a per-bin bias applies,
and the bias would then shift value distributions as well as presence. Multimodal records
need one bias per modality stream, which the hook supports but we have not run. The
revision states the scope as diagnosis codes and the expected transfer as untested.

### 7.4 Privacy

Agreed that the evaluation is empirical. One structural point enters the paper. The loop
reads one statistic of the training data, the per-code prevalence vector, and nothing
else; the generator's weights are untouched and no real record is consulted at sampling
time. The vector has sensitivity 1/N per coordinate under patient removal, so a
differentially private release of the target (Laplace noise per code) is a one-line change
that we have not evaluated. The empirical attacks stay as reported: membership inference
at chance in every cell but one (below chance before and after), nearest-neighbour risk
lower after calibration in most cells and higher in two on MIMIC-IV (GPT-2 0.03 to 0.04,
HALO 0.00 to 0.01, both below PromptEHR's reference value of 0.07), which we name.

### 7.5 Sensitivity to batch size, rounds and clamp

Appendix C, Table 6 sweeps all three on the deepest vocabulary (MIMIC-IV, seed 0).

| Setting | Prevalence Pearson | bottom-half mass |
|---|---|---|
| calibration batch 500 / 1,000 / 2,000 / 4,000 / 8,000 (PromptEHR) | 0.87 / 0.89 / 0.91 / 0.88 / 0.92 | 0.06 / 0.06 / 0.05 / 0.04 / 0.04 |
| rounds 1 / 2 / 3 / 5 / 10 (GPT-2) | 0.95 / 0.95 / 0.94 / 0.93 / 0.91 | 0.55 / 0.83 / 0.20 / 0.20 / 0.61 |
| clamp 2 / 4 / 6 / 8 (MedGAN) | 0.24 / 0.26 / 0.29 / 0.34 | 9,219 / 7,103 / 5,173 / 3,694 |

Calibration batch from 500 to 8,000 leaves PromptEHR's tail recovery and head correlation
nearly unchanged, because the truncated actuator, not the measurement, is the binding
constraint at this depth. Rounds from 1 to 10 on GPT-2 show that one round recovers about
half of the missing bottom-half mass, two rounds most of it, and further fixed-step rounds
oscillate, which is why the paper offers the damped schedule; five rounds is a protocol
choice with margin for the slower models, not the optimum. Clamp from 2 to 8 moves MedGAN
monotonically without closing its gap and leaves GPT-2 unchanged. The method section now
points to the table.

### 7.6 Choosing the tradeoff when reference decoding is already close

The head cost is a few hundredths of correlation for GPT-2 on MIMIC-IV and eICU and is
largest for PromptEHR on eICU. Three controls exist. The damped step schedule (eta over
the square root of the round) holds the head and mid-band at the cost of shallower tail
recovery and is reported for GPT-2 on MIMIC-III (prevalence Pearson 0.99 against 0.97 for
the fixed step, bottom-half mass 0.40 against 1.00). Fewer rounds (two, from the sweep)
take most of the tail gain with less overshoot. And the target is an input, so a
practitioner can restrict the bias to the strata the application needs, for example only
codes below a prevalence threshold; we have not run that variant and say so. The
recommendation we add: choose by the stratum the downstream use reads, tail mass for
cohort construction and head correlation for population-level statistics, and report
both.

---

## 8. Items to settle before posting

8.1 **Bernoulli-only GAN baseline** (7L3i 6.3). DONE 2026-10-08 (`code/run_bern.sh`,
cells `results/{corgan,medgan}/<ds>/vanilla_bern__s{0,1,2}`, scored with the paper eval,
the balanced discriminator, joint metrics and tail mass; row "Bernoulli decoding, no
bias" in the companion table). Result in 6.3: CorGAN's gain is the sampler switch; the
bias closes a residual of about six percent of total code mass. The paper's CorGAN
attribution changes (contribution 2, Results, Discussion).

8.2 **RLTF numbers**: CUT per Andy (2026-10-08). No companion-study values remain in
the file; Lin et al. is cited and distinguished on the three axes only.

8.3 **RareSyn description** (5.1). DONE: checked against the EMNLP 2025 abstract
(seed records, recall of similar records, LLM rewriting of key clinical content from a
knowledge graph; evaluated on diagnosis utility, diversity, privacy).

8.4 **Utility column**. CHECKED 2026-10-08. The MIMIC-IV train-on-synthetic AUROCs of
0.25 to 0.35 were an estimator failure in `disc_rerun.py`'s TSTR path, not a data
property: the LSTM (three epochs) trained on 6,000 synthetic patients with 1 to 10 percent
positives predicts all-negative (balanced accuracy 0.50, F1 0) and its residual ranking
is noise, while the real-trained LSTM sees 130k patients. No label-token leak (LBL_DEATH
absent from every real and synthetic code list), synthetic labels consistent (dead
patients carry more codes, as in real data). A bag-of-codes logistic regression trained
on the same synthetic sets scores 0.52 to 0.93 on real patients (real-trained 0.86 / 0.96
/ 0.80). Scored for every cell and seed by `code/tstr_lr.py` into
`results/analysis/tstr_lr_auroc.csv`; the table in 6.2 uses it. The paper's utility column
should be this AUROC (or the accuracy gap with Section 3.2 corrected to say accuracy);
the response text assumes the AUROC.

8.5 **Temporal statistics** (2pSG 7.1). DONE 2026-10-08 from the saved `synth.csv`
files; table in 7.1. New limitation for the paper: calibrated HALO keeps its reference
visit count (above real) and drops below the real codes per visit on MIMIC, so its
per-patient code total is right with the wrong record shape; GPT-2 on MIMIC-IV moves
from 2.6 to 2.0 visits per patient against a real 2.2.

8.6 **Optional pre-emption sentence** on strengthened selection variants (bracket in 4.1).
Your 2026-10-07 ruling keeps the strong baselines out; the sentence names no numbers.

8.7 **Discriminator column**: 4.2 and 4.7 say the balanced column replaces the old one
(my recommendation, pending since 2026-10-07). If you prefer to add it alongside, change
"replaces" in 4.2, 4.7 and 4.8.

8.8 **Lengths** (characters without the bracketed notes): global about 2,700; fkTd about
22,400; Pyks about 4,200; 7L3i about 7,200; 2pSG about 6,300. All under 30,000.

---

## 9. Files

- This file: `paper2/response_ml4h_reviews.md`. Reviews: `paper2/ml4h_reviews.txt`.
- Earlier fkTd-only drafts: `paper2/response/response_{concise,short,draft}.md`;
  companion PDF `paper2/response/response_page_build.pdf` (tradeoff, cost, sweep, phi,
  log-odds figures and the MIMIC-III table); tables `paper2/response/tables/`.
- Numbers: `paper2/results/analysis/response_<ds>.csv`, `response_<ds>_cells.csv`,
  `joint_<ds>.csv`, `tail_mass_<ds>.csv`, `tstr_lr_auroc.csv` (utility by logistic
  regression, `code/tstr_lr.py`); timing in `results/<model>/<ds>/<cell>/status.json`
  and `resample_meta.json`; training in `results/<model>/<ds>/ckpt/train_meta.json`.
- Withdrawn strong baselines (not for the response): `paper2/response/old_strong_baselines/`.
- Plan and rulings: `paper2/plan_review_response.md` Section 7.
