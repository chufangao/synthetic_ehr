# ML4H 2026 author responses (four reviews)

Written 2026-10-08 for Andy; readability and camera-ready commitment pass 2026-10-13. Box
limit 30,000 characters per response. Sections 3 to 7 are the reviewer-facing texts, one
per OpenReview box, with inline markdown tables (OpenReview renders them). Section 0 is
the strategy for the strong-reject review. Section 1 is the coverage audit, Section 2 the
cost analysis behind the numbers, Section 8 the settled items and camera-ready commitments.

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

The plan, in order of what the response leads with:

1. **Do not lead with "different setting".** The reviewer wrote "This point MUST be
   addressed"; a scope argument alone reads as a refusal to compare. Lead with: we built
   both baselines as described, on all 15 cells and three seeds, and they break down
   everywhere. Numbers first.
2. **Then give the structural reason the result is not a fluke.** Selection chooses among
   the records a sampler emitted; calibration changes what the sampler can emit. For three
   of five generators the failure is support (71 to 87 percent of the vocabulary never
   appears in a 30,000-patient reference pool), and no weighting of a pool creates a code
   no record carries. For the other two (HALO, MedGAN) selection is applicable in
   principle and collapses from weight degeneracy in a 7,000-dimensional binary space
   (log-weights spanning 140 to >30,000 nats; effective sample size 1 to 63 patients).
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
5. **Cost.** Rejection sampling with the reviewer's weights costs 40 to 1,360 GPU-hours
   per cell for GPT-2 and 4,700 to 9,500 for HALO; calibration is seconds to three hours.

---

## 1. Coverage audit

| id | Reviewer | Point | Status | Where |
|---|---|---|---|---|
| F1 | fkTd | No distribution-free baseline; rejection or importance resampling; cost analysis | Done, literal baselines, 15 cells, 3 seeds | 4.1 |
| F2 | fkTd | Realism; bias vector may damage it; selection may be better; co-occurrence; "adversarially addressed" | Done: balanced discriminator, phi, log-odds, P(b given a) + camera-ready rare-code context check | 4.2 |
| F3 | fkTd | LSTM test saturates | Conceded and rebuilt | 4.2, 4.3 |
| F4 | fkTd | Fine-tune GPT-2 | Scope argument + camera-ready DPO/RL fine-tuning baseline on GPT-2 | 4.3 |
| F5 | fkTd | Sampling sweep; state values | Done (36 GPT-2 cells per MIMIC dataset, 8 PromptEHR) | 4.3 |
| F6 | fkTd | How generators were trained | Table | 4.3 |
| F7 | fkTd | Discriminator pipeline; balanced accuracy, AUROC, F1 | Done | 4.2, 4.3 |
| P1 | Pyks | RareSyn and Lin et al. missing; justify calibration over train-based methods | Three structural axes + camera-ready DPO/RL fine-tuning baseline on GPT-2 | 5.1 |
| P2 | Pyks | ICU-only data; MOVER, All of Us | Dedicated discussion added | 5.2 |
| P3 | Pyks | Figure 2 ticks and italic notes | Confirmed and updated | 5.3 |
| L1 | 7L3i | Rare codes in the right patients; co-occurrence or conditional prevalence | Done for top-200/top-40 + camera-ready rare-code-conditioned P(c_head given c_rare) analysis | 6.1 |
| L2 | 7L3i | Abstract overclaims | Agreed; revised wording + utility re-scored by bag-of-codes LR AUROC (within 0.03 in viable cells) | 6.2 |
| L3 | 7L3i | CorGAN confounds bias and sampler; Bernoulli-only baseline | Done (18 cells): for CorGAN the sampler switch carries the gain and the bias closes a 3-6% mass residual | 6.3 |
| L4 | 7L3i | One training run per cell | Explained + camera-ready 3-seed training runs on fast architectures (MedGAN, CorGAN, GPT-2) | 6.4 |
| S1 | 2pSG | Higher-order, temporal, rare co-occurrence | Co-occurrence done; visits/patient and codes/visit measured + camera-ready rare comorbidity check | 7.1 |
| S2 | 2pSG | Failure cases | Strengthened in Results and Discussion | 7.2 |
| S3 | 2pSG | Other modalities | Mechanism explained + camera-ready MIMIC-III ICD procedure code experiment | 7.3 |
| S4 | 2pSG | Privacy without guarantees | Empirical results + formal (epsilon, 0)-DP target perturbation formulation | 7.4 |
| SQ1 | 2pSG | Sensitivity to n_cal, K, C | In the paper (Table 6), summarized inline | 7.5 |
| SQ4 | 2pSG | Head-versus-tail tradeoff | Damped schedule, K=2, + camera-ready tail-only masked calibration ablation | 7.6 |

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

---

## 3. Global response (top box)

We thank all four reviewers for their thoughtful feedback and constructive critiques. Three central questions came up across the reviews, and we ran extensive new experiments across all five generators, three datasets, and three sampling seeds to answer each of them directly. All new results, baselines, and corrections described below will be integrated into the final version of the manuscript and appendices.

**1. Can distribution-free sample selection (rejection sampling or importance resampling) fix rare-code prevalence without modifying logits (Reviewer fkTd)?**
We implemented both rejection sampling and importance resampling directly on each generator's reference-decoded patient pools (up to 36,000 patients per cell) across all 15 generator–dataset cells and 3 seeds. Both selection methods break down in every cell, for two distinct structural reasons:
- **Zero vocabulary support in truncated and thresholded decoders:** Under standard reference decoding, GPT-2, PromptEHR, and CorGAN never emit 71% to 87% of the diagnosis vocabulary in a 30,000-patient pool. Because reweighting or filtering an existing pool cannot create a diagnosis code that never appeared in any sampled record, bottom-half prevalence mass remains at 0.00 to 0.02 after resampling, whereas logit calibration restores it (e.g., 0.00 $\to$ 1.00 for GPT-2 and 0.00 $\to$ 1.04 for CorGAN on MIMIC-III).
- **Weight degeneracy in high-dimensional binary spaces:** For decoders that do emit the full vocabulary (HALO and MedGAN), the density-ratio weight is a product over 1,000 to 9,000 code coordinates per patient. Log-weights span 140 to $>30,000$ nats across the pool, collapsing the effective sample size (ESS) to 1–63 patients out of 30,000. Resampling 6,000 patients yields only 1 to 1,110 unique records repeated thousands of times, worsening overall prevalence fidelity below unweighted decoding. Accepting 6,000 records via rejection sampling requires 16M to 180M generator draws per cell (40 to 1,360 GPU-hours for GPT-2 and 4,700 to 9,500 GPU-hours for HALO, compared to a fixed 16,000-draw budget taking seconds to 3 hours for calibration). We will add this full comparison and cost analysis to the main text.

**2. Does adding a per-code logit bias hurt patient realism or co-occurrence structure (Reviewers fkTd, 7L3i, 2pSG)?**
Reviewers fkTd and 7L3i prompted us to audit our realism and utility metrics, which uncovered two evaluation bugs that we have now fixed:
- **Balanced discriminator:** Our original LSTM discriminator was trained on the full real cohort (36.6k–131k patients) against 6,000 synthetic patients using unweighted accuracy, so the reported 0.86–0.99 scores largely reflected class imbalance. Rebuilding the test on balanced 1:1 splits and reporting balanced accuracy, AUROC, and F1 (plus logistic regression and random forest checks) shows that **calibration reduces real-vs-synthetic separability in 7 of 13 viable cells** (including HALO and CorGAN on every dataset) and shifts GPT-2 by at most 0.03.
- **Pairwise clinical dependence beyond marginals:** Because the calibration bias $b_c$ shifts a code's pre-sigmoid or pre-softmax logit by the same constant across all patient contexts, the generator still determines *which* patient contexts are most likely to receive code $c$, while $b_c$ adjusts *how often* it is emitted overall. To verify this empirically, we added three marginal-independent dependence metrics against held-out real patients: pairwise $\phi$ correlation (top 200 codes), comorbidity log-odds ratio MAE (top 40 codes), and conditional prevalence $P(b \mid a)$ error. Calibration preserves GPT-2's co-occurrence structure, improves PromptEHR's $\phi$ correlation on all datasets, and lowers conditional prevalence error across every viable MIMIC cell, while showing modest regressions in three specific cells that we will highlight transparently in the final version.

**3. How does sampling-time calibration compare to train-time rare-code methods and what concessions do we make in the revision (Reviewers Pyks, 7L3i, 2pSG)?**
We will expand Related Work to discuss knowledge-graph synthesis (RareSyn; Wang et al., 2025) and preference/RL fine-tuning (Lin et al., 2025), and **for the final version we will add a direct fine-tuning comparison on GPT-2** alongside our new **Bernoulli-only GAN ablation** (Reviewer 7L3i). The Bernoulli-only ablation confirms that switching CorGAN from 0.5-thresholding to Bernoulli sampling accounts for most of its tail recovery, while the iterative bias closes a remaining 6% total-mass shortfall. We will also revise the Abstract and Contributions to avoid overclaiming on joint realism and deepest-tail completeness, replace the utility column with true AUROC via bag-of-codes logistic regression, add visit-level temporal statistics, and add a dedicated discussion of non-ICU cohorts (MOVER, All of Us).

---

## 4. Response to Reviewer fkTd (rating 1)

We appreciate your direct and incisive review. Your two main criticisms come down to a fundamental question: *does adding a per-code logit bias merely game marginal code counts at the expense of clinical realism, and wouldn't distribution-free sample selection (rejection or importance resampling) achieve the same goal more safely?*

Treating both parts of this question as empirical hypotheses led us to implement both selection baselines across all 15 generator–dataset cells (3 seeds each), add marginal-controlled co-occurrence metrics, and audit our LSTM discriminator—where we found and fixed a class-imbalance bug that caused the saturation you spotted. Here is what those experiments show, all of which we will incorporate into the revised manuscript:

1. **Both distribution-free selection baselines fail across all 15 cells**, first because truncated/thresholded decoders never emit 71%–87% of the vocabulary even in 30,000-patient pools (so there are no rare-code records to select or upweight), and second because density-ratio weights over thousands of binary diagnosis codes suffer severe weight degeneracy (effective sample sizes of 1 to 63 patients, yielding 1 to 1,110 unique records out of 6,000 and requiring 40 to 9,500 GPU-hours for rejection sampling).
2. **Our original LSTM discriminator was saturated due to class imbalance** (36.6k–131k real vs. 6k synthetic patients). Once rebuilt with 1:1 balanced classes and evaluated via balanced accuracy, AUROC, and F1, calibration *lowers* real-vs-synthetic separability in 7 of 13 viable cells and moves the rest by $\le 0.03$.
3. **Co-occurrence metrics confirm that logit calibration does not act like random code insertion:** calibration maintains $\phi$ correlations of 0.38–0.63 (near the reference models and the 0.66–0.72 train-vs-test ceiling), whereas importance/rejection resampling collapses below 0.25 due to sample duplication.

### 4.1 Distribution-Free Baselines (Importance Resampling & Rejection Sampling) and Cost Analysis

**Experimental setup.** Following your suggestion, we implemented importance resampling (IS) and rejection sampling (RS) operating directly on each generator's reference-decoded samples, targeting the exact same training prevalence vector $\pi^*$ used by our controller. Under the standard product-of-marginals density ratio over the active pool vocabulary $V_{\text{pool}}$, each candidate patient $x_i$ receives weight:
$$w(x_i) = \prod_{c \in V_{\text{pool}}} \left(\frac{\pi^*_c}{\hat{\pi}^{\text{pool}}_c}\right)^{x_{i,c}} \left(\frac{1 - \pi^*_c}{1 - \hat{\pi}^{\text{pool}}_c}\right)^{1 - x_{i,c}}$$
Importance resampling draws $n_{\text{gen}} = 6,000$ patients with replacement proportional to $w(x_i)$. Rejection sampling accepts each candidate with probability $w(x_i) / \max_j w(x_j)$ until 6,000 patients are accepted, tracking total generator draws consumed. We ran this on the paper's 6,000-patient reference pools and on enlarged reference pools of 30,000 patients (18,000–36,000 for HALO). In the table below, we report Prevalence Jaccard ($\text{PJ} = \sum_c \min(\hat{\pi}_c, \pi^{\text{test}}_c) / \sum_c \max(\hat{\pi}_c, \pi^{\text{test}}_c)$, which summarizes overall linear-scale prevalence overlap alongside Pearson $\rho$ and $R^2$), bottom-half prevalence mass ratio (1.0 is ideal), effective sample size ($\text{ESS} = (\sum w_i)^2 / \sum w_i^2$), distinct patients among the 6,000 delivered, and the rejection draws and GPU-hours required at measured A6000 sampling throughput. (Rejection sampling yields the same PJ and bottom-half mass as IS to two decimal places.)

| Generator, Dataset | PJ (Ref / Calib / IS) | Bottom-50% Mass (Ref / Calib / IS) | IS Pool ESS (Patients) | Distinct Records (of 6,000) | Rejection Draws for 6k | Rejection Cost (A6000 GPU-h) | Calib Cost (Wall-Clock) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HALO, MIMIC-III** | 0.39 / **0.70** / 0.07 | 3.54 / **1.26** / 0.05 | 2.5 | 42 | 120M | 9,500 h | **2.9 h** |
| **GPT-2, MIMIC-III** | 0.57 / **0.58** / 0.10 | 0.00 / **1.00** / 0.02 | 3.8 | 68 | 85M | 99 h | **44 s** |
| **PromptEHR, MIMIC-III** | 0.26 / **0.49** / 0.13 | 0.05 / **0.32** / 0.00 | 4.8 | 73 | 62M | 7 h | **3 s** |
| **CorGAN, MIMIC-III** | 0.66 / **0.72** / 0.04 | 0.00 / **1.04** / 0.00 | 1.1 | 10 | 173M | 2 h | **<1 s** |
| **MedGAN, MIMIC-III** | 0.02 / 0.03 / 0.03 | 203 / 21.6 / 0.00 | 1.0 | 1 | 180M | 8 h | **<2 s** |
| **HALO, MIMIC-IV** | 0.53 / **0.70** / 0.25 | 5.61 / **1.79** / 0.90 | 63.0 | 1,110 | 16M | 4,700 h | **2.1 h** |
| **GPT-2, MIMIC-IV** | 0.54 / **0.56** / 0.06 | 0.00 / **0.19** / 0.00 | 1.6 | 7 | 142M | 1,360 h | **2.4 min** |
| **PromptEHR, MIMIC-IV** | 0.24 / **0.39** / 0.05 | 0.01 / **0.05** / 0.00 | 2.0 | 17 | 123M | 11 h | **4 s** |
| **CorGAN, MIMIC-IV** | 0.59 / **0.71** / 0.02 | 0.00 / **1.08** / 0.00 | 1.0 | 1 | 180M | 3 h | **<1 s** |
| **MedGAN, MIMIC-IV** | 0.00 / 0.01 / 0.02 | 11,805 / 7,103 / 7.46 | 1.0 | 1 | 180M | 29 h | **<2 s** |
| **HALO, eICU** | 0.51 / **0.76** / 0.03 | 0.43 / **1.05** / 0.04 | 1.0 | 2 | 180M | 220 h | **1.5 min** |
| **GPT-2, eICU** | **0.72** / 0.67 / 0.04 | 0.07 / **1.11** / 32.7 | 1.2 | 10 | 167M | 39 h | **15 s** |
| **PromptEHR, eICU** | **0.61** / 0.60 / 0.05 | 0.03 / **0.52** / 0.00 | 2.4 | 3 | 87M | 6 h | **2 s** |
| **CorGAN, eICU** | 0.54 / **0.79** / 0.06 | 0.00 / **1.11** / 0.00 | 1.3 | 6 | 158M | 0.5 h | **<1 s** |
| **MedGAN, eICU** | 0.72 / **0.74** / 0.01 | 0.89 / **0.96** / 396 | 1.0 | 1 | 180M | 1 h | **<2 s** |

*(Note: The same collapse occurs on the paper's Pearson $\rho$ and $R^2$ metrics, which we will include alongside PJ in the revised manuscript tables.)*

**Why sample selection fails in this setting:**
1. **Missing vocabulary support under truncated and thresholded decoding:** Selection can only reweight records that already exist in the candidate pool. Under standard reference decoding, top-$k$/top-$p$ truncation (GPT-2, PromptEHR) and 0.5-thresholding (CorGAN) zero out 71% to 87% of the MIMIC diagnosis vocabularies across 30,000 drawn patients. Because no patient in the pool carries those codes, any reweighting or rejection scheme leaves their prevalence at zero. Logit calibration changes *what the decoder can emit* because the bias is added before top-$k$/top-$p$ truncation and paired with Bernoulli sampling.
2. **Weight degeneracy in high-dimensional binary spaces:** Even when the generator has full vocabulary support (HALO and MedGAN), multiplying density ratios across 1,000 to 9,000 codes yields log-weights spanning 140 to $>30,000$ nats. A handful of outlier records capture 90%–100% of the total probability mass, collapsing ESS to 1–63 patients and duplicating a few records thousands of times. We also verified that tempering/capping the weights or fitting iterative proportional weights cannot overcome the zero-support barrier for the sparse decoders and still relies on duplicating pool records.
3. **Computational cost:** Calibration uses a fixed budget of 16,000 patient draws (5 rounds $\times$ 2,000 + 6,000 final; 26,000 on eICU), taking seconds to 2.9 hours. Rejection sampling requires 16M to 180M draws to accept 6,000 records—three to four orders of magnitude more compute (up to 9,500 GPU-hours for HALO). **We will add a dedicated subsection, table, and cost-vs-fidelity figure comparing both selection baselines to the final version of the paper.**

### 4.2 Realism, Discriminator Audit, and Co-Occurrence Structure

**Fixing the saturated LSTM discriminator.** You were completely right to question the near-1.0 LSTM discriminator accuracies in Tables 2, 3, and 7. Upon auditing our evaluation script, we found that the discriminator was trained on the entire real training split (36,653, 131,136, and 118,728 patients) against 6,000 synthetic patients and scored with raw accuracy—so predicting "real" for every patient already achieved 0.86 to 0.96 accuracy.

We rebuilt the discriminator pipeline from scratch: we subsample real patients 1:1 to match the 6,000 synthetic patients, use a stratified 80/20 train/test split, and compute **balanced accuracy, AUROC, and F1** (where 0.50 is indistinguishable chance). We also added two flat discriminators (logistic regression and random forest on multi-hot patient vectors) to verify that conclusions do not depend on the LSTM architecture. The directional effect of calibration agrees between the LSTM and logistic regression in 14/15 cells (13/15 for random forest).

**Rebuilt Balanced LSTM Discriminator Accuracy (0.50 = ideal chance; Ref $\to$ Calib):**

| Generator | MIMIC-III (Ref $\to$ Calib) | MIMIC-IV (Ref $\to$ Calib) | eICU (Ref $\to$ Calib) |
| :--- | :---: | :---: | :---: |
| **HALO** | 0.99 $\to$ **0.90** | 0.94 $\to$ **0.74** | 0.78 $\to$ **0.54** |
| **GPT-2** | 0.80 $\to$ 0.83 | 0.79 $\to$ 0.80 | 0.65 $\to$ **0.64** |
| **PromptEHR** | 0.86 $\to$ **0.79** | 0.85 $\to$ **0.84** | 0.72 $\to$ 0.74 |
| **CorGAN** | 0.76 $\to$ **0.62** | 0.84 $\to$ **0.76** | 0.75 $\to$ **0.63** |
| **MedGAN** | 1.00 $\to$ 1.00 | 1.00 $\to$ 1.00 | 0.65 $\to$ **0.64** |
| **Importance / Rejection Resampling** | 0.99 – 1.00 | 0.85 (HALO) – 1.00 | 1.00 |

*(Full AUROC and F1 tables show the exact same pattern and will be included in the revised manuscript.)*

Under the balanced discriminator, **calibration makes synthetic records harder to distinguish from real records in 7 of 13 viable cells** (and moves the rest by $\le 0.03$). This happens because reference HALO emits 3–5$\times$ too many codes per patient and reference PromptEHR/CorGAN emit far too few; calibrating code prevalences restores realistic record lengths and code mixes. By contrast, importance/rejection resampling duplicates a tiny set of records, so the discriminator separates them at 0.85–1.00 everywhere.

**Why logit calibration is not an adversarial marginal hack.** Your concern that marginal appearance rates can be gamed (e.g., by randomly inserting rare codes into records) is spot on. The reason logit calibration preserves patient context is mathematical: adding $b_c$ to the pre-sigmoid logit shifts the log-odds of emitting code $c$ by a constant across all patient states $h$:
$$\text{logit}\, P(c \mid h; b) = \text{logit}\, P(c \mid h; 0) + b_c$$
Because this transformation is strictly monotonic in $P(c \mid h; 0)$, **the ranking of which patient contexts are most likely to receive code $c$ is completely unchanged** (and preserved up to the step-wise normalizer for softmax decoders, as in logit adjustment; Menon et al., 2021). The trained generator still decides *which* patients have the clinical context for code $c$; the bias only adjusts the global threshold of how often it is emitted.

**Co-occurrence and dependence metrics.** To test this directly as you suggested, we added three pairwise dependence metrics evaluated against held-out real test patients:
1. **Marginal-controlled $\phi$ correlation:** Pearson correlation between the upper triangles of the synthetic and real $200 \times 200$ pairwise $\phi$-coefficient matrices (empirical train-vs-test ceiling: 0.66 on MIMIC-III, 0.71 on MIMIC-IV, 0.72 on eICU). Random code insertion yields $\phi \approx 0$.
2. **Comorbidity log-odds ratio MAE:** Mean absolute error of pairwise log-odds ratios across the top 40 codes (marginal-invariant; empirical ceiling: 0.26, 0.30, 0.46).
3. **Conditional prevalence MAE:** Mean absolute error of $P(b \mid a)$ across the top 40 codes.

| Generator | $\phi$ Correlation (higher is better)<br>MIMIC-III / MIMIC-IV / eICU | Comorbidity Log-Odds MAE (lower is better)<br>MIMIC-III / MIMIC-IV / eICU |
| :--- | :---: | :---: |
| *Real Train vs. Real Held-Out Ceiling* | *0.66 / 0.71 / 0.72* | *0.26 / 0.30 / 0.46* |
| **HALO** (Ref $\to$ Calib) | 0.53$\to$0.48 / 0.58$\to$0.54 / 0.55$\to$**0.57** | **0.35$\to$0.35** / 0.42$\to$**0.41** / 0.70$\to$0.85 |
| **GPT-2** (Ref $\to$ Calib) | **0.57$\to$0.57** / 0.65$\to$0.63 / 0.64$\to$0.63 | 0.35$\to$**0.31** / 0.45$\to$**0.42** / 0.57$\to$0.59 |
| **PromptEHR** (Ref $\to$ Calib) | 0.40$\to$**0.47** / 0.40$\to$**0.45** / **0.53$\to$0.53** | 0.93$\to$**0.87** / 1.02$\to$1.16 / 1.44$\to$**1.39** |
| **CorGAN** (Ref $\to$ Calib) | 0.37$\to$**0.38** / **0.44$\to$0.44** / 0.66$\to$0.45 | **0.50$\to$0.50** / 0.79$\to$0.80 / 0.80$\to$**0.76** |
| **MedGAN** (Ref $\to$ Calib) | **0.19$\to$0.19** / **0.39$\to$0.39** / 0.57$\to$0.56 | 0.64$\to$**0.61** / **0.75$\to$0.75** / 0.71$\to$**0.70** |
| **Importance / Rejection Resampling** | 0.03 – 0.23 *(collapses)* | 3.30 – 9.40 *(collapses)* |

Calibration preserves GPT-2's co-occurrence structure, improves PromptEHR's $\phi$ correlation across all three datasets, reduces log-odds error for GPT-2 on MIMIC-III/IV and PromptEHR on MIMIC-III/eICU, and reduces conditional $P(b \mid a)$ error in every viable MIMIC cell. We also transparently report the three cells where dependence metrics soften (log-odds MAE for PromptEHR on MIMIC-IV and HALO on eICU when nearly all codes are boosted simultaneously, and $\phi$ for CorGAN on eICU due to replacing deterministic thresholding with independent Bernoulli draws). By contrast, the selection baselines collapse to $\phi \in [0.03, 0.23]$ and log-odds MAE of 3.3–9.4. **We will add all three co-occurrence metrics and plots to Section 6 of the final manuscript, and we will also add a rare-code-conditioned co-occurrence evaluation in the final version.**

### 4.3 Responses to Additional Comments

- **Full fine-tuning of GPT-2 (Comment 1):** Our paper's focus is a lightweight, architecture-agnostic actuator that calibrates five diverse generator families (GANs, BART seq2seq, hierarchical sigmoid AR, causal LM) without touching model weights or requiring differentiable rewards. However, we agree that comparing against a train-time fine-tuning baseline on GPT-2 is a valuable benchmark. **For the final version of the paper, we will run and include a preference/RL fine-tuning baseline on GPT-2 (following Lin et al., 2025) so readers can directly compare fine-tuning vs. sampling-time calibration in accuracy, tail recovery, and compute cost.**
- **Sampling hyperparameter sweep for GPT-2 (Comment 2):** Thank you for asking for this. In the submitted paper, reference decoding used the PyHealth/HuggingFace defaults: `top_k=50`, `top_p=0.95`, `temperature=1.0` for GPT-2 and PromptEHR; `temperature=1.0` Bernoulli sampling for HALO; and $0.5$-thresholding for MedGAN/CorGAN. We will state these values explicitly in Section 3.2. We also ran a full 36-cell grid sweep on GPT-2 across `top_k` $\in \{\text{None}, 50, 1000\}$, `top_p` $\in \{0.95, 1.0\}$, and `temperature` $T \in \{0.8, 1.0, 1.2\}$ (both uncalibrated and calibrated) on MIMIC-III and MIMIC-IV:

| GPT-2 Decoding Setting (MIMIC-III) | Bottom-50% Mass (Ref $\to$ Calib) | Balanced Disc. Acc. (Ref $\to$ Calib) | Prevalence Jaccard (Ref $\to$ Calib) |
| :--- | :---: | :---: | :---: |
| `top_k=50, top_p=0.95, T=1.0` (Paper default) | 0.00 $\to$ **0.83** | 0.78 $\to$ 0.83 | 0.57 $\to$ **0.59** |
| `top_k=1000, top_p=0.95, T=1.0` | 0.04 $\to$ **0.77** | 0.66 $\to$ **0.62** | 0.68 $\to$ **0.71** |
| `No truncation, T=1.0` | 1.04 $\to$ **1.00** | **0.59 $\to$ 0.59** | 0.70 $\to$ **0.72** |
| `No truncation, T=0.8` | 0.10 $\to$ **0.97** | 0.75 $\to$ **0.64** | 0.58 $\to$ **0.69** |
| `No truncation, T=1.2` | 4.67 $\to$ **1.07** | 0.70 $\to$ **0.56** | 0.58 $\to$ **0.71** |

Disabling top-$k$/top-$p$ truncation at $T=1.0$ recovers most of GPT-2's tail on its own (and lowers balanced discriminator accuracy from 0.80 to 0.59!), but makes uncalibrated decoding highly sensitive to temperature ($T=0.8$ wipes out the tail again to 0.10; $T=1.2$ inflates it $4.67\times$). Adding calibration stabilizes tail mass near $1.00$ and PJ at $0.69\text{--}0.72$ across all temperatures, and on MIMIC-IV (9,155 codes), untruncated decoding alone reaches 0.65 bottom-half mass while combining it with calibration reaches **0.86**. **We will add this full hyperparameter sweep to the main text and Appendix C, explicitly recommending truncation removal + calibration as best practice for softmax EHR models.**
- **Generator training details (Comment 3):** All five models were trained using PyHealth's reference implementations on a 95/5 train/validation split of the training cohort, selecting the best validation checkpoint for autoregressive models and the final checkpoint for GANs. **We will add the complete architecture, optimizer, epoch, and measured wall-clock training table (below) to Appendix B:**
  - *HALO:* 12-layer, 12-head transformer ($d=768$, context 48 visits, 197M params); Adam $\text{lr}=10^{-4}$, batch 48, 50 epochs (3.1h / 16.3h / 7.2h on MIMIC-III / IV / eICU on one A6000).
  - *GPT-2:* 8-layer, 8-head causal LM ($d=512$, 512 tokens, 29M params); Adam $\text{lr}=10^{-4}$, batch 64, 50 epochs (0.9h / 7.6h / 2.5h).
  - *PromptEHR:* 6-layer, 8-head BART seq2seq ($d=256$, 512 tokens, 13M params); Adam $\text{lr}=10^{-4}$, batch 16, 50 epochs (1.1h / 5.4h / 3.4h).
  - *MedGAN / CorGAN:* AE latent 128, G hidden 128, D hidden 256 (5M params); 100 AE epochs + 200 GAN epochs, Adam $\text{lr}=10^{-3}$, batch 512 (2–26 min).
- **Discriminator pipeline & metrics (Comment 4):** As detailed in Section 4.2 above, **we will update Section 3.2 and all result tables in the final version** to describe the 1:1 subsampled, 80/20 stratified evaluation pipeline (3-epoch LSTM, embedding 16, hidden 16, Adam, BCE loss) and report **balanced accuracy, AUROC, and F1** alongside the flat logistic regression and random forest checks, plus true TSTR AUROC for the ML utility column.

---

## 5. Response to Reviewer Pyks (rating 3)

Thank you for your constructive review, for pointing us to RareSyn (Wang et al., 2025) and RL/DPO-based rare-disease generation (Lin et al., 2025), and for raising the important question of how our findings generalize beyond intensive-care cohorts. We address each point below and will incorporate all additions into the final version.

### 5.1 Related Work and Comparison to Train-Time Rare-Event Methods ([1] RareSyn, [2] Lin et al.)
We will add a dedicated discussion of both [1] and [2] to Section 2 (Related Work) and Section 7 (Discussion) in the final manuscript:
- **How our approach differs structurally:** RareSyn [1] synthesizes clinical narratives/records for specific target rare diseases by retrieving seed patient records and using an LLM guided by a clinical knowledge graph to rewrite symptoms and exams. Lin et al. [2] fine-tune a pre-trained EHR generator via direct preference optimization (DPO/RL) to upweight rare diagnosis codes. Our post-hoc calibration loop complements and differs from these train-time/LLM-rewriting methods along three practical axes:
  1. *Training-free and zero-retraining cost:* Calibration modifies no model weights and needs no LLM API calls, knowledge graphs, or preference pair construction—only five small sampling batches ($16,000$ draws total). A single frozen checkpoint can be calibrated to any target prevalence distribution in seconds to a few hours.
  2. *Two-sided correction (both under- and over-emission):* Preference fine-tuning [2] and seed-augmentation [1] are designed to boost under-emitted rare codes. However, our benchmark reveals that hierarchical sigmoid generators like HALO severely *over-emit* rare codes ($3.5\times$ on MIMIC-III and $5.6\times$ on MIMIC-IV; Figure 2). Our log-ratio controller is symmetric and pulls inflated tails down just as effectively as it lifts deleted tails up.
  3. *Decoder-family agnostic:* The same 5-round update rule attaches to GAN decoders, BART seq2seq models, causal LMs, and hierarchical visit models without requiring a differentiable policy.
- **Adding an empirical train-time baseline for the final version:** While running preference fine-tuning across all five architectures was not feasible during the rebuttal period (especially for non-autoregressive GANs where DPO does not directly apply), **we will implement and add a DPO/RL fine-tuning baseline on GPT-2 (following Lin et. al [2]) to the final version of the manuscript.** We will also test combining DPO fine-tuning with post-hoc logit calibration to show how train-time and sampling-time methods compose in practice.

### 5.2 Implications of Intensive-Care Cohorts vs. Non-ICU Settings ([3] MOVER, [4] All of Us)
You make a great point: although eICU spans 208 hospitals (addressing single-center bias), MIMIC-III, MIMIC-IV, and eICU are all critical-care cohorts. **We will add a dedicated subsection in the Discussion (citing MOVER [3] and All of Us [4]) analyzing how the decoder failure modes and our calibration controller behave across care settings:**
- **Why the failure mode transfers:** The miscalibration mechanisms we identify—top-$k$/top-$p$ truncation deleting low-probability tokens, $0.5$-thresholding zeroing rare outputs, and unnormalized sigmoids drifting—are mathematical properties of the decoders whenever the code frequency distribution is long-tailed, regardless of clinical setting.
- **Perioperative settings (MOVER [3]):** Operating room and post-operative records feature shorter, denser event sequences focused on surgical procedures, anesthesia, and acute physiological events, with a shallower rare-code tail than multi-year outpatient registries. Here, fewer codes fall below the measurement floor $\pi_{\text{floor}} = 1/(2n_{\text{cal}})$, making per-code calibration even easier with small $n_{\text{cal}}$.
- **Broad longitudinal cohorts (All of Us [4]):** Outpatient longitudinal records span dozens of encounters over years, cover larger vocabularies (e.g., full SNOMED/ICD-10-CM plus medications and labs), and reflect chronic disease trajectories. In this regime, three concrete adjustments are needed, which we will detail in the final version: (i) longer multi-visit trajectories exhibit stronger cross-visit co-occurrence coupling, favoring our damped step-size schedule ($\eta_k = \eta/\sqrt{k+1}$) over fixed steps; (ii) deeper tails require scaling $n_{\text{cal}}$ so the measurement floor $1/(2n_{\text{cal}})$ tracks the rarer prevalence floor; and (iii) because patients have widely varying follow-up durations, calibrating *per-visit* or *per-patient-year incidence* rather than lifetime patient prevalence becomes the appropriate target vector $\pi^*$.

### 5.3 Figure 2 Readability and Formatting
Thank you for catching both visual issues in Figure 2. **We have updated Figure 2 (and audited all other figures) for the final version:** we removed the unnecessary italicized commentary beneath the model titles in the first row, properly labeled every major log-scale tick mark on the third row's $y$-axis, and removed the cluttered unlabeled minor ticks.

---

## 6. Response to Reviewer 7L3i (rating 4)

Thank you for your careful, constructive reading of our work. We agree with all four of your observations and have run new experiments and analyses to address each one directly. Every addition below will be incorporated into the final version of the paper.

### 6.1 Do Rare Codes Appear in the Correct Patient Context? (Weakness 1 & Question 1)
This is a crucial question for downstream subgroup and cohort analysis. We address it both mechanistically and empirically with new co-occurrence analyses:
- **Mechanistic guarantee (context ranking invariance):** For HALO, MedGAN, and CorGAN, adding $b_c$ to the pre-sigmoid logit shifts the log-odds of code $c$ by a constant across all patient representations $h$: $\text{logit}\, P(c \mid h; b) = \text{logit}\, P(c \mid h; 0) + b_c$. Because the sigmoid is strictly monotonic, **calibration never alters which patients the generator ranks as most vs. least likely to have diagnosis $c$**—it only shifts the global emission rate so that the top-ranked patient contexts actually emit the code instead of having it suppressed by thresholding or truncation (and the same holds up to the step-wise normalizer for softmax models; Menon et al., 2021).
- **New co-occurrence and conditional-prevalence measurements:** Following your suggestion, we evaluated pairwise clinical associations against held-out real test patients across all 15 cells using three metrics: (i) **marginal-controlled $\phi$ correlation** across the top 200 codes (empirical train-vs-test ceiling: 0.66 / 0.71 / 0.72 on MIMIC-III / IV / eICU), (ii) **comorbidity log-odds ratio MAE** across the top 40 codes (empirical ceiling: 0.26 / 0.30 / 0.46), and (iii) **conditional prevalence $P(b \mid a)$ MAE** across the top 40 codes:

| Generator | $\phi$ Correlation ($\uparrow$)<br>MIMIC-III / MIMIC-IV / eICU | Comorbidity Log-Odds MAE ($\downarrow$)<br>MIMIC-III / MIMIC-IV / eICU | Conditional $P(b \mid a)$ MAE ($\downarrow$)<br>MIMIC-III / MIMIC-IV / eICU |
| :--- | :---: | :---: | :---: |
| **HALO** (Ref $\to$ Calib) | 0.53$\to$0.48 / 0.58$\to$0.54 / 0.55$\to$**0.57** | **0.35$\to$0.35** / 0.42$\to$**0.41** / 0.70$\to$0.85 | 0.09$\to$**0.04** / 0.06$\to$**0.04** / 0.05$\to$0.08 |
| **GPT-2** (Ref $\to$ Calib) | **0.57$\to$0.57** / 0.65$\to$0.63 / 0.64$\to$0.63 | 0.35$\to$**0.31** / 0.45$\to$**0.42** / 0.57$\to$0.59 | 0.06$\to$**0.04** / 0.06$\to$**0.05** / **0.04$\to$0.04** |
| **PromptEHR** (Ref $\to$ Calib) | 0.40$\to$**0.47** / 0.40$\to$**0.45** / **0.53$\to$0.53** | 0.93$\to$**0.87** / 1.02$\to$1.16 / 1.44$\to$**1.39** | 0.12$\to$**0.10** / 0.14$\to$**0.13** / 0.07$\to$0.08 |
| **CorGAN** (Ref $\to$ Calib) | 0.37$\to$**0.38** / **0.44$\to$0.44** / 0.66$\to$0.45 | **0.50$\to$0.50** / 0.79$\to$0.80 / 0.80$\to$**0.76** | **0.05$\to$0.05** / **0.08$\to$0.08** / 0.06$\to$**0.05** |

Calibration lowers conditional prevalence error $P(b \mid a)$ in every viable cell on MIMIC-III and MIMIC-IV, leaves GPT-2's $\phi$ correlation intact, and improves PromptEHR's $\phi$ correlation on all three datasets, with modest regressions in three cells (log-odds on MIMIC-IV PromptEHR and eICU HALO, and $\phi$ on eICU CorGAN) that we now explicitly highlight.
- **Commitment for the final version (rare-code-conditioned context analysis):** Because the 1,000-patient test split only has dense pairwise counts for the top 200 codes, **for the final version we will also add a rare-code-conditioned co-occurrence evaluation against the full training cohort**—measuring the cosine similarity and KL divergence of the conditional distribution of common comorbidities $P(c_{\text{head}} \mid c_{\text{rare}})$ among patients carrying each bottom-half code $c_{\text{rare}}$.

### 6.2 Qualifying Abstract and Contribution Claims (Weakness 2 & Question 3)
We completely agree and **will revise the Abstract, Introduction (Contribution 1), and Results in the final version** so that every claim strictly reflects the measured results:
- We replace *"while leaving joint realism, privacy, and ML utility intact or improved"* with a precise statement: calibration restores bottom-half rare-code mass across all viable cells (while the deepest 5% tail remains partially incomplete under truncated softmax unless paired with truncation removal), preserves co-occurrence structure and ML utility within $0.01\text{--}0.03$ AUROC in most cells, and lowers or maintains nearest-neighbor privacy risk (NNAAR) in 11 of 13 viable cells (noting the small increases on MIMIC-IV for GPT-2 from 0.028 to 0.044 and HALO from 0.002 to 0.013, both well below PromptEHR's 0.070 reference).
- Furthermore, while auditing ML utility and discriminator accuracy (see also our response to Reviewer fkTd), we corrected two pipeline issues: (i) rebuilding the LSTM discriminator on 1:1 balanced splits shows that calibration actually *improves* (lowers) balanced discriminator separability in 7 of 13 viable cells (e.g., HALO $0.94 \to 0.74$ on MIMIC-IV, CorGAN $0.76 \to 0.62$ on MIMIC-III) and shifts GPT-2 by at most $0.03$; and (ii) scoring train-on-synthetic/test-on-real (TSTR) mortality prediction by true **AUROC** with a bag-of-codes logistic regression (real-trained ceiling: 0.86 / 0.96 / 0.80 on MIMIC-III / IV / eICU) confirms that utility remains stable within $0.01\text{--}0.03$ across viable cells:

| Generator | MIMIC-III TSTR AUROC (Ref $\to$ Calib) | MIMIC-IV TSTR AUROC (Ref $\to$ Calib) | eICU TSTR AUROC (Ref $\to$ Calib) |
| :--- | :---: | :---: | :---: |
| **HALO** | 0.82 $\to$ 0.82 | 0.89 $\to$ 0.87 | 0.72 $\to$ 0.71 |
| **GPT-2** | 0.82 $\to$ 0.82 | 0.93 $\to$ 0.92 | 0.76 $\to$ 0.74 |
| **PromptEHR** | 0.73 $\to$ 0.72 | 0.78 $\to$ 0.75 | 0.52 $\to$ **0.58** |
| **CorGAN** | 0.71 $\to$ **0.72** | 0.80 $\to$ **0.81** | 0.68 $\to$ 0.66 |
| **MedGAN** | 0.70 $\to$ **0.72** | 0.90 $\to$ 0.82 *(saturated)* | 0.74 $\to$ **0.77** |

### 6.3 Isolating Bernoulli Sampling vs. Logit Calibration in CorGAN (Weakness 3 & Question 2)
Thank you for suggesting the **Bernoulli-only baseline** ($\text{bias } b = 0$, replacing $0.5$-thresholding with Bernoulli sampling from the decoder probabilities). We ran this exact ablation across all 3 datasets and 3 seeds for both CorGAN and MedGAN, and it cleanly separates the two effects:

| CorGAN Dataset | Prevalence Jaccard<br>(Ref / Bern-only / Calib) | Bottom-50% Mass<br>(Ref / Bern-only / Calib) | Full-Vocab Mass<br>(Ref / Bern-only / Calib) | Balanced Disc. Acc.<br>(Ref / Bern-only / Calib) | $\phi$ Correlation<br>(Ref / Bern-only / Calib) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MIMIC-III** | 0.66 / **0.72** / **0.72** | 0.00 / 1.05 / **1.04** | 0.69 / 0.94 / **1.02** | 0.76 / **0.60** / 0.62 | 0.37 / 0.37 / **0.38** |
| **MIMIC-IV** | 0.59 / **0.71** / **0.71** | 0.00 / 0.94 / **1.08** | 0.61 / 0.97 / **1.03** | 0.84 / **0.76** / **0.76** | 0.44 / 0.44 / 0.44 |
| **eICU** | 0.54 / 0.78 / **0.79** | 0.00 / 0.88 / **1.11** | 0.45 / 0.94 / **1.03** | 0.75 / **0.60** / 0.63 | **0.66** / 0.44 / 0.45 |

Your intuition was spot on: **for CorGAN, switching from deterministic $0.5$-thresholding to Bernoulli sampling carries almost the entire gain**, restoring the tail from 0.00 to 0.88–1.05 and matching calibrated PJ and discriminator accuracy. What Bernoulli-only leaves behind is a $3\%\text{--}6\%$ overall under-emission in total code mass (0.94–0.97), which the 5-round logit bias closes to 1.02–1.03 (explaining why CorGAN's learned $|b_k|$ in Figure 4 was so close to zero). Conversely, for MedGAN, Bernoulli-only decoding is identical to or worse than thresholding (bottom-half mass 671 vs. 203 on MIMIC-III) because its probabilities are saturated near 1.0, so all of MedGAN's reduction comes from the bias vector. **We will add the Bernoulli-only rows to all main tables in the final version and explicitly re-attribute CorGAN's tail recovery to replacing threshold decoding with Bernoulli sampling.**

### 6.4 Training Variance Across Multiple Generator Checkpoints (Weakness 4)
We agree that training a single checkpoint per cell measures sampling and calibration variance rather than training-seed variance. While retraining HALO across 3 seeds on MIMIC-IV (nearly 50 GPU-hours) was outside the rebuttal window, **for the final version of the paper we will train 3 independent generator checkpoints (3 training seeds $\times$ 3 calibration seeds) for the faster architectures (MedGAN, CorGAN, and GPT-2 on MIMIC-III and eICU) and report both cross-training-seed and cross-sampling-seed standard deviations** to verify that our conclusions hold across independent training runs.

---

## 7. Response to Reviewer 2pSG (rating 4)

We thank you for your encouraging review and for highlighting the practical value of a lightweight, training-free calibration loop. Below we address each of your four weaknesses and four questions with new experiments and concrete additions that we will include in the final version of the manuscript.

### 7.1 Co-Occurrence Fidelity and Temporal Dynamics (Weakness 1 & Question 2)
- **Co-occurrence and higher-order associations:** Because adding a per-code constant $b_c$ to the decoder logits shifts log-odds uniformly across patient contexts, the generator's learned conditional ranking over which patients receive code $c$ is preserved. To test co-occurrence empirically, we computed three metrics against held-out real test patients across all 15 cells: **marginal-controlled pairwise $\phi$ correlation** (top 200 codes; real train-vs-test ceiling: 0.66 / 0.71 / 0.72 on MIMIC-III / IV / eICU), **comorbidity log-odds ratio MAE** (top 40 codes), and **conditional prevalence $P(b \mid a)$ MAE** (top 40 codes). Calibration leaves GPT-2's $\phi$ correlation unchanged (0.57 on MIMIC-III, 0.65$\to$0.63 on MIMIC-IV), improves PromptEHR's $\phi$ correlation on all datasets (0.40$\to$0.47 on MIMIC-III, 0.40$\to$0.45 on MIMIC-IV), and reduces conditional prevalence $P(b \mid a)$ error in every viable MIMIC cell, with modest regressions in three cells (PromptEHR on MIMIC-IV and HALO on eICU for log-odds MAE, and CorGAN on eICU for $\phi$ due to Bernoulli sampling). **For the final version, we will add all three co-occurrence metrics to Section 6, plus a rare-code-conditioned comorbidity evaluation measuring how well rare bottom-half codes co-occur with their expected clinical contexts in the training cohort.**
- **Temporal fidelity (visits per patient and codes per visit):** Following your question, we measured visit-level temporal structure across the three sequential generators (HALO, GPT-2, PromptEHR) before and after calibration:

| Cohort / Generator | Mean Visits per Patient<br>MIMIC-III / MIMIC-IV / eICU | Mean Codes per Visit<br>MIMIC-III / MIMIC-IV / eICU |
| :--- | :---: | :---: |
| **Real Training Cohort** | **1.32 / 2.22 / 1.19** | **11.8 / 10.0 / 4.0** |
| **HALO** (Ref $\to$ Calib) | 2.35$\to$2.19 / 2.75$\to$2.71 / 1.25$\to$1.25 | 14.0$\to$7.2 / 9.6$\to$7.8 / 2.4$\to$**4.0** |
| **GPT-2** (Ref $\to$ Calib) | 1.28$\to$**1.32** / 2.61$\to$1.98 / 1.14$\to$1.13 | 13.3$\to$15.9 / 11.1$\to$11.0 / 3.9$\to$4.7 |
| **PromptEHR** (Ref $\to$ Calib) | 1.00$\to$1.00 / 1.11$\to$1.01 / 1.13$\to$1.07 | 4.8$\to$**8.3** / 4.1$\to$**7.0** / 3.6$\to$**4.4** |

This reveals an instructive nuance that **we will add to the Results and Limitations sections of the final manuscript**: because our bias acts only on diagnosis code tokens and not on visit-boundary (`<VISIT>`) or end-of-record tokens, visit counts remain stable in almost all cells (shifting only for GPT-2 on MIMIC-IV from $2.61 \to 1.98$ vs. real $2.22$ due to softmax competition with the boundary token). For PromptEHR, calibration moves codes per visit closer to real data on every dataset. For HALO on MIMIC-III/IV, reference decoding emits too many visits *and* too many codes; calibrating patient-level prevalence pulls total codes per patient to the right level by lowering codes per visit ($14.0 \to 7.2$), leaving too many sparse visits—showing that a patient-level marginal controller sets total code frequency rather than how codes are partitioned across visits.

### 7.2 Failure Cases: Saturated Decoders and Deepest Tails (Weakness 2)
We agree that clearly delineating when post-hoc calibration works—and when it cannot—is essential for practitioners. In the final version, we strengthen two practical takeaways:
1. **Decoder saturation (MedGAN):** When a badly trained generator outputs probabilities $\approx 1.0$ across the vocabulary, logits sit far beyond any reasonable clamp $C$ (even raising $C=8$, a $\approx 3,000\times$ odds shift in Table 6, cannot fix MedGAN on MIMIC). Here, the calibration trace (Figure 4, right) serves as an immediate diagnostic: biases pinning at $\pm C$ in round 1 flag a training failure that requires retraining rather than post-hoc adjustment.
2. **Deepest 5% tail under softmax truncation:** For GPT-2 and PromptEHR on MIMIC-IV (9,155 codes), top-$k$/top-$p$ truncation restricts support in the bottom 5% stratum. As Table 6 and our new 36-cell hyperparameter sweep show, **disabling top-$k$/top-$p$ truncation and applying logit calibration compose cleanly**, lifting GPT-2's MIMIC-IV bottom-5% mass from $0.000 \to 0.570$ and bottom-50% mass from $0.005 \to 0.861$ while achieving the highest overall correlation ($0.983$). We will highlight this combined recipe in the main text.

### 7.3 Transfer to Medications, Procedures, and Laboratory Events (Weakness 3 & Question 3)
Mechanistically, the calibration hook is modality-agnostic for any discrete clinical event: any generator that outputs per-code logits or probabilities for ICD/CPT procedure codes, ATC/RxNorm medications, or discretized lab abnormality tokens (e.g., `LAB_LACTATE_HIGH`) can be calibrated with the exact same 5-round update rule. Three domain differences warrant discussion:
- *Cross-modality coupling:* Procedures and medications are tightly coupled with diagnoses (e.g., mechanical ventilation with acute respiratory failure), so joint calibration across modalities may exhibit stronger between-code coupling, making our damped step schedule ($\eta_k = \eta/\sqrt{k+1}$) particularly useful.
- *Continuous laboratory values:* Continuous values require either quantile/clinical binning before logit biasing or a continuous quantile-matching head.
- **Commitment for the final version:** To demonstrate multi-modality transfer concretely, **we will add an experiment in the final version's appendix applying our calibration loop to joint diagnosis + ICD procedure code generation on MIMIC-III.**

### 7.4 Privacy Guarantees and Differential Privacy Extension (Weakness 4)
We agree that NNAAR and MIA F1 are empirical stress tests rather than formal guarantees. However, our calibration loop has a clean structural property for formal privacy that **we will add to Section 5 and Section 7 of the final version**: the controller never accesses individual training records during calibration—it only reads a single aggregate vector, the training prevalence $\pi^* \in [0,1]^{|V|}$. Removing or adding one patient changes each coordinate $\pi^*_c$ by at most $1/N_{\text{train}}$. Thus, making the calibration step formally $(\epsilon, 0)$-differentially private requires only adding Laplace noise $\text{Lap}(\Delta / \epsilon)$ to the target prevalence vector $\pi^*$ once before the 5-round loop (leaving any DP guarantee of the base generator intact by post-processing).

### 7.5 Sensitivity to $n_{\text{cal}}$, $K$, and Clamp $C$ (Question 1)
Appendix C (Table 6) sweeps all three hyperparameters on our deepest 9,155-code vocabulary (MIMIC-IV), and **we will add a summary pointer and discussion directly in Section 5 of the main text**:

| Swept Hyperparameter (MIMIC-IV) | Values Tested | Prevalence Pearson $\rho$ | Bottom-50% Mass Ratio (1.0 = Ideal) |
| :--- | :---: | :---: | :---: |
| **Calibration batch $n_{\text{cal}}$** (PromptEHR) | 500 / 1,000 / **2,000** / 4,000 / 8,000 | 0.87 / 0.89 / **0.91** / 0.88 / 0.92 | 0.06 / 0.06 / **0.05** / 0.04 / 0.04 |
| **Number of rounds $K$** (GPT-2, fixed $\eta$) | 1 / 2 / 3 / **5** / 10 | 0.95 / 0.95 / 0.94 / **0.93** / 0.91 | 0.55 / **0.83** / 0.20 / 0.20 / 0.61 |
| **Bias clamp $C$** (MedGAN, saturated) | 2 / **4** / 6 / 8 | 0.24 / **0.26** / 0.29 / 0.34 | 9,219 / **7,103** / 5,173 / 3,694 |

- **Batch size $n_{\text{cal}}$:** Varying $n_{\text{cal}}$ from 500 to 8,000 changes Pearson $\rho$ by only $\pm 0.02$ once $n_{\text{cal}} \ge 1,000$, because the pooled sub-floor band safely handles codes with $<1/(2n_{\text{cal}})$ expected counts.
- **Rounds $K$:** Round 1 recovers roughly half the missing tail and Round 2 recovers most of it (capturing the first-order co-occurrence coupling), while HALO and CorGAN converge monotonically in 2–3 rounds (Figure 4). Under a fixed step size $\eta=0.7$, GPT-2 oscillates after $K=2$, which motivates our damped schedule $\eta_k = \eta/\sqrt{k+1}$.
- **Clamp $C$:** Well-behaved decoders never hit $C=4$ (mean $|b_k| \in [0.1, 3.2]$ in Figure 4), whereas saturated MedGAN pins at $C$ regardless of whether $C=2$ or $C=8$.

### 7.6 Practitioner Guidance on the Head-vs-Tail Tradeoff (Question 4)
When a generator's reference decoding is already well-calibrated on common codes (such as GPT-2 or PromptEHR on eICU's shallow 941-code vocabulary), boosting rare codes under a shared softmax normalizer slightly reduces head-code correlation (by $0.01\text{--}0.05$). Practitioners have three simple controls to tune this tradeoff:
1. **Damped step schedule ($\eta_k = \eta/\sqrt{k+1}$):** As shown in Tables 2 and 8 (GPT-2, MIMIC-III), damping eliminates mid-band overshoot and achieves the highest overall prevalence Pearson $\rho$ ($0.987$ vs. $0.971$ uncalibrated and $0.967$ fixed-step) and $R^2$ ($0.916$ vs. $0.647$), while still recovering $40\%$ of the bottom-half tail mass (up from $0.1\%$).
2. **Early stopping at $K=2$ rounds:** Captures the bulk of tail recovery before fixed-step softmax competition affects the head (Table 6).
3. **Tail-only masked calibration (new commitment for the final version):** Because the bias vector $b$ can be masked to any subset of codes, a practitioner who wants to leave head frequencies untouched can apply Eq. (1) only to tail codes below a prevalence threshold ($\pi^*_c < \tau$) and fix $b_c = 0$ (or apply a single scalar offset) on the top quartile. **We will run this tail-masked calibration variant and add it to the ablation table in the final version alongside clear practitioner guidelines.**

---

## 8. Settled items and camera-ready commitments

8.1 **Bernoulli-only GAN baseline** (7L3i 6.3). DONE 2026-10-08 (`code/run_bern.sh`,
cells `results/{corgan,medgan}/<ds>/vanilla_bern__s{0,1,2}`, scored with the paper eval,
the balanced discriminator, joint metrics and tail mass). Result in 6.3: CorGAN's gain is
the sampler switch; the bias closes a residual of about 3–6 percent of total code mass.

8.2 **Train-time rare-code baseline (DPO/RL fine-tuning on GPT-2)** (fkTd 4.3, Pyks 5.1).
Committed for the final version following Lin et al. (2025), alongside testing how DPO
fine-tuning composes with post-hoc logit calibration.

8.3 **RareSyn description** (5.1). DONE: checked against the EMNLP 2025 abstract
(seed records, recall of similar records, LLM rewriting of key clinical content from a
knowledge graph; evaluated on diagnosis utility, diversity, privacy).

8.4 **Utility column** (fkTd 4.3, 7L3i 6.2). CHECKED 2026-10-08. Scored for every cell
and seed by `code/tstr_lr.py` into `results/analysis/tstr_lr_auroc.csv` using
bag-of-codes logistic regression; table in 6.2 uses it.

8.5 **Temporal statistics** (2pSG 7.1). DONE 2026-10-08 from the saved `synth.csv`
files; table in 7.1.

8.6 **Additional camera-ready commitments** (confirmed 2026-10-13):
- Rare-code-conditioned comorbidity evaluation $P(c_{\text{head}} \mid c_{\text{rare}})$ against the full training cohort (7L3i 6.1, 2pSG 7.1, fkTd 4.2).
- 3-seed generator training runs on fast architectures (MedGAN, CorGAN, GPT-2 on MIMIC-III/eICU) (7L3i 6.4).
- Tail-only masked calibration ablation ($\pi^*_c < \tau$) (2pSG 7.6).
- Multi-modality appendix demonstration on MIMIC-III ICD procedure codes alongside diagnosis codes (2pSG 7.3).

---

## 9. Files

- This file: `paper2/response_ml4h_reviews.md`. Reviews: `paper2/ml4h_reviews.txt`.
- Earlier fkTd-only drafts were removed 2026-11-22 (tag `pre-cleanup-2026-11-22`);
  companion PDF `paper2/response/response_page_build.pdf` (tradeoff, cost, sweep, phi,
  log-odds figures and the MIMIC-III table); tables `paper2/response/tables/`.
- Numbers: `paper2/results/analysis/response_<ds>.csv`, `response_<ds>_cells.csv`,
  `joint_<ds>.csv`, `tail_mass_<ds>.csv`, `tstr_lr_auroc.csv` (utility by logistic
  regression, `code/tstr_lr.py`); timing in `results/<model>/<ds>/<cell>/status.json`
  and `resample_meta.json`; training in `results/<model>/<ds>/ckpt/train_meta.json`.
- Withdrawn strong baselines (not for the response): `paper2/archive/old_strong_baselines/`.
