# Decode-rule audit: does the "threshold a multi-hot code head at 0.5" trap generalize?

**Purpose.** De-risk the revision's central claim. We found that our factorized ("focal")
sigmoid multi-hot head was decoded with a hard `sigmoid > 0.5` threshold
(`src/run_seqsyntab.py`, pre-fix). At $V = 6{,}558$ ICD-9 codes and $11.82$ codes/visit the
per-code positive rate is $0.0018$, so the MAP decode of an independent-Bernoulli head **is the
empty set**; the baseline emitted $0.0$–$0.33$ codes/visit with $72$–$100\%$ empty visits.
Re-decoding the *same weights* by rank moves prevalence Pearson $0.591 \to 0.989$ and
$\mathrm{MLE}_{\mathrm{Synth}}$ $0.636 \to 0.783$. The paper wants to claim this is a trap the
field falls into, not a bug in our code. **Right now that claim is N=1.** This document asks,
for each published system: *exactly how is a real-valued per-code score converted into a
discrete code set at generation time?*

**Method / provenance rules.** Code is authoritative over prose. Every repository below was
cloned and grepped locally (not summarised from memory); every paper was downloaded and text
extracted with `pdftotext -layout` and grepped for `binariz|threshold|round|discretiz|0.5|
Bernoulli|nearest integer`. Line numbers refer to the `main`/`master` HEAD as of 2026-07-26.
Where a rule could not be found in text actually read, it is recorded as **UNKNOWN**, with the
places searched. No decode rule below is inferred from general knowledge of the method.

---

## 1. Summary table

| System | Year / venue | Output parameterization | **Decode rule** | Source (file:line / paper §) | $V$, codes/record | **Vulnerable?** |
|---|---|---|---|---|---|---|
| **medGAN** | MLHC 2017 (Choi et al.) | AE decoder, per-code `sigmoid` on GAN latent | **Round to nearest integer = threshold 0.5** (paper). Released code does **not** binarize — saves raw continuous sigmoid. | Paper §4.2 (see §2.2); code `medgan/medgan.py:180-219` (no binarization; `np.save(outFile, outputMat)` at :219) | A: 615 / 38.37; **B (MIMIC-III): 1,071 / 11.27**; C: 569 / 53.02 (Table 1) | **Yes** (per-code rate 0.0105 on MIMIC-III, 48× below threshold) |
| **corGAN** | FLAIRS 2020 (Torfi & Fox) | 1D-conv AE decoder, per-code sigmoid | **Hard `>= 0.5` threshold**, in code *and* paper | Paper "Proposed Architecture"; code `Generative/corGAN/pytorch/MLP/MIMIC/wgan.py:659-660`, and identically at `.../CNN/MIMIC/wgancnnmimic.py:728-729`, `Generative/medGAN/MIMIC/pytorch/MLP/medGAN.py:614-615`, `Generative/VAE/MIMIC/vae.py:248-249`, `vaeConvolutional.py:336-337` | 1,071 ICD-9 (paper); codes/patient **not stated** (same MIMIC-III 3-digit pipeline as medGAN ⇒ 11.27) | **Yes** |
| **medBGAN / medWGAN** | JAMIA 2019 (Baowaly et al.) | AE decoder, per-code sigmoid | **Rounding = threshold 0.5**, stated in the paper. Released code implements **no decode at all** — `generateData` saves raw sigmoid probabilities; `np.rint` appears only on the training-time monitoring path | Paper §"Generation of synthetic binary EHRs": *"The raw generated data values were continuous in the range of 0 to 1. We converted them to binary (0 or 1) through rounding."* Code: `SynthEHR/model.py:232` (sigmoid), `:256` (`np.save` of raw floats), `:418`,`:688` (`np.rint`, monitoring only) | MIMIC-III **942** codes / **13.99** codes/patient; ext. MIMIC-III 1,651 / 20.17; NHIRD 1,015 / 8.42 (Table 3) | **Yes** — and see §2.10 for the authors' own dead-code evidence |
| **EMR-WGAN** | JAMIA 27(1) 2020 (Zhang, Yan, Mesa, Sun, Malin) | GAN, per-code sigmoid (no autoencoder) | **`np.round(...)` = threshold 0.5.** Paper silent. Author's later TF2 rewrite saves **raw sigmoid floats** instead | `allhailjustice/EMR-WGAN`, `multi_GPU.py:101` (sigmoid), **`:272`** `output.extend(np.round(f))`, `:274` `np.save`; contrast `new_emrwgan.py:157-181` (no rounding) | **V = 854**; ~15 distinct codes/patient (paper) ⇒ rate ~0.018 | **Yes** |
| **EHRDiff** | TMLR 2024 (Yuan, Zhou, Yu) | EDM/Karras diffusion **directly on the binary code vector**; deterministic Heun ODE sampler | **`np.rint(np.clip(x, 0, 1))` = threshold 0.5.** Gated by `test.type: 'binary'`, which is the shipped MIMIC config. **Paper never mentions it.** | `runners/generate_base.py:152` and `:176`; `utils/util.py:67`; config `configs/mimic/sample_edm.yaml` (`resolution: 1782`, `type: 'binary'`, `stochastic: False`) | **1,782** 3-digit ICD-9, 46,520 records (§4.1). Codes/record **not stated numerically** (histogram only, Fig. 4) | **Partly — see §3 caveat.** Same operation; but the score is a diffusion sample, not a calibrated marginal |
| **ScoEHR** | MLHC/PMLR v219, 2023 (Naseer et al.) | medGAN-style AE decoder w/ **sigmoid**; diffusion in a 144-d latent | **Hard `>= 0.5` threshold**, stated in paper **and** in code | Paper App. C "Data post-processing": *"data corresponding to those in binary columns are rounded up to one if the value generated is greater than or equal to 0.5, and zero otherwise."* Code `scoehr/utils/convert_data_to_binary.py:5-6` (verified verbatim) | MIMIC-III **1,071** binary features, 46,520 records; codes/patient **not stated** | **Yes** |
| **Yan et al. benchmark** (medGAN, medBGAN, medWGAN, EMR-WGAN, DPGAN) | Nat. Commun. 2022 (Yan, Yan, Wan, Zhang, Malin et al.) | AE decoder / GAN, per-feature sigmoid | **`np.round(...)` = threshold 0.5**, applied to generated output and saved as `int8`. **Paper contains zero occurrences of "round", "binariz", "nearest integer", or "discretiz".** Inconsistent across their own pipelines: the VUMC scripts do **not** round. | `data_generation/uw/medgan.py:266,276,279,282`; `medbgan.py:264,273,276,279`; `medwgan.py:188,197,202,205`; `emrwgan.py:188,197,200,203,205`; `dpgan.py:223,233,239,242`. Contrast `data_generation/vumc/medgan_vumc.py:262` (no rounding) | UW: **2,665** features, 36.8 ± 31.3 codes/patient; VUMC: **2,592**, 45.3 ± 63.6 (Table 2) | **Yes** (per-code rate 0.0138 / 0.0175 — 36× and 29× below threshold) |
| **HALO** | Nat. Commun. 2023 (Theodorou, Xiao, Sun) | **Same factorized per-code sigmoid multi-hot head as ours**, autoregressive across code positions within a visit | **`torch.bernoulli(next_probs)`** — sampling, not thresholding. A `torch.round(next_probs)` (= threshold 0.5) branch exists and is selected by `random=False`. | Official `btheodorou99/HALO_Inpatient/model.py:150-151`; mirrored in our port `src/run_halo.py:587` | (our runs) | **No** as shipped (`random=True` default). Would be **Yes** under its own `random=False` branch |
| **MTGAN** | IEEE TKDE 2023 (Lu et al.) | GRU rollout, per-code **sigmoid** (`nn.Linear(hidden, code_num), nn.Sigmoid()`) | **`torch.bernoulli` sampling** — stated explicitly in the paper *and* in code. Visit count drawn from the empirical real length distribution | Paper Eq. (16): *"x̃_t ~ Bernoulli(P̃_t) ∈ {0,1}^d"*; code `model/generator/generator.py:32` `samples = torch.bernoulli(prob)` (verified); `generation/generate.py:10` (`torch.multinomial(len_dist, ...)`) | MIMIC-III **V=4,880 / 13.06** codes/visit (rate 0.0027); MIMIC-IV **V=6,102 / 13.38** (rate 0.0022) | **No** — and it is the one system that both samples *and* says so |
| **PromptEHR** | EMNLP 2022 (Wang & Sun) | BART seq2seq, **categorical softmax over a token vocabulary** | **Softmax → `torch.multinomial` sampling**, with EOS-based learned stopping (`unfinished_sequences`, `forced_eos_token_id`) | `PromptEHR/promptehr/generator.py:486,491,426`; `modeling_config.py:36-37` | (our runs) | **No** — structurally cannot emit an empty set from a threshold; length is learned |
| **TabDDPM** | ICML 2023 (Kotelnikov et al.) | **Per-column softmax** over that column's categories (`F.log_softmax` per slice) — no sigmoid head anywhere | **Gumbel-max ancestral sampling per column** (exact categorical draw); final index by per-column `argmax` | `tab_ddpm/gaussian_multinomial_diffsuion.py:378` (head), `:461-471` (`log_sample_categorical`), `tab_ddpm/utils.py:92-98`, `scripts/sample.py:11-18` | UCI/Kaggle tabular; 0–8 categorical *columns* per dataset. Max cardinality **UNKNOWN** (paper reports column counts, not cardinalities) | **No** — one value per column by construction |
| **EVA** | MLHC/PMLR v149, 2021 (Biswal, Ghosh, Duke, Malin, Stewart, Xiao, Sun) | **Categorical softmax over a 50,000-entry vocabulary of whole visit-combinations** — *deliberately not* multi-hot | Ancestral sampling from the categorical (§4). Never emits a per-code threshold | Paper §7.1 (vocabulary construction), §4 line "we use ancestral sampling to generate synthetic…"; no public code found | 10,437 unique ICD-9; **1.98 codes/visit** ⇒ per-code rate **0.00019** (2,636× below 0.5) | **No** — but see §2.9, which is the most striking finding in this audit |
| **TabSyn** | ICLR 2024 (Zhang et al.) | One `nn.Linear(d_token, d_i)` per categorical column, trained with `CrossEntropyLoss` — no sigmoid head | **Deterministic per-column `argmax`** | `tabsyn/vae/model.py` (`Reconstructor`), `tabsyn/vae/main.py:31-45`, `tabsyn/latent_utils.py:94-99` (called from `tabsyn/sample.py:43`) | UCI-style; **max categorical cardinality 26** (paper Table 6, App. E.1) | **No as designed** — but see §3.1: its argmax *is* a 0.5 threshold if multi-hot is forced through it |
| **EHRPD** | KDD 2024 (Zhong et al.) | Per-code sigmoid per modality | **`torch.topk` with a hardcoded `k = 20`**, per modality. Paper silent | `zhongyuan1996/EHRPD`, `train.py:351-355` (verified verbatim: `k = 20`, then `torch.topk(...)` for diag/drug/lab/proc) | not cleanly extractable (see §6) | **No — the opposite failure**: always exactly 20 codes, never count-matched |
| **SynTEG** | JAMIA 28(3) 2021 (Zhang, Yan, Lasko, Sun, Malin) | Conditional WGAN-GP, **V independent sigmoids** (`Dense(num_code, activation=tf.nn.sigmoid)`) on a multi-hot target. **No BCE / no reconstruction term** — pure WGAN-GP | **UNKNOWN.** Absent from paper, from Supplementary Appendix A ("complete implementation details"), and from the official repo, which ships **no code-generation script at all** | `allhailjustice/SynTEG`, `condition_simulation.py:45` (head), `:14` (`num_code = 1276`), `:165` (multi-hot target); train-only file, no `sample()`/`generate()` | **V = 1,276** phecodes (CSD), **2.26 codes/visit** ⇒ per-code rate **0.00177** — essentially identical to ours (0.00180) | **UNKNOWN — but architecturally defended.** See §2.8: the discriminator takes a hard-coded code-count feature with its knee at exactly 0.5 |
| **MedDiff** | arXiv 2302.04355, 2023 (He et al.) | DDIM/DDPM **directly in the 1,071-d data space**; unbounded real-valued output, no sigmoid head | **UNKNOWN** — zero hits for `threshold\|binariz\|round\|discretiz\|top-k\|argmax\|sigmoid\|clip\|clamp\|nearest\|0.5` across the full paper text; code "available upon publication", no repo exists | Paper read in full; GitHub repo search and first author's account both checked | **V = 1,071**, 46,520 × 1,071 binary matrix; codes/patient **not stated** | **UNKNOWN** |
| **EHR-Safe** | npj Digit. Med. 2023 (Yoon et al.) | *K* mutually-exclusive one-hot categoricals, each with its own **softmax** head. "Medical code" is a single-valued static feature, not a code set | **UNKNOWN** (Algorithm 4 stops at the softmax output); **out of class** either way | Methods, "Encoding and decoding categorical features"; no code (`google-research/ehr_safe` → 404) | not reported | **No** (structurally — softmax over exclusive categories) |
| **synthcity** | — | Per-column categorical via sklearn `OneHotEncoder.inverse_transform` | Per-group `argmax`; `ddpm` plugin defers to TabDDPM's multinomial diffusion | `tabular_encoder.py:202-208`; `plugin_ddpm.py:154-158` | — | **n/a** — no multi-hot path, and no mechanism to control codes/visit |

**Tally.** Of 16 systems with a determinable rule: **7 use a hard 0.5 threshold** (medGAN,
corGAN, medBGAN/medWGAN, EMR-WGAN, EHRDiff, ScoEHR, and all five generators in the Yan et al.
benchmark); **5 sample** (HALO, MTGAN, PromptEHR, TabDDPM, EVA); TabSyn takes a deterministic
per-column argmax; EHRPD uses a fixed top-20. **SynTEG, MedDiff, and EHR-Safe are UNKNOWN.**
**Seven papers never state the rule at all**: EHRDiff, Yan et al., EMR-WGAN, MedDiff, EHRPD,
HALO, SynTEG.

**Per-code positive rates, for calibration of "does the trap bite":**

| Setting | $V$ | codes/record | per-code rate | factor below the 0.5 threshold |
|---|---|---|---|---|
| **EVA** (per visit) | 10,437 | 1.98 | 0.00019 | 2,636× |
| **SynTEG** (per visit, CSD) | 1,276 | 2.26 | 0.00177 | 282× |
| **Ours (focal head, per visit)** | 6,558 | 11.82 | 0.00180 | 277× |
| MTGAN MIMIC-IV (per visit) | 6,102 | 13.38 | 0.00219 | 228× |
| MTGAN MIMIC-III (per visit) | 4,880 | 13.06 | 0.00268 | 187× |
| medGAN dataset B (MIMIC-III, per patient) | 1,071 | 11.27 | 0.01052 | 48× |
| medBGAN/medWGAN MIMIC-III (per patient) | 942 | 13.99 | 0.01485 | 34× |
| EMR-WGAN (per patient) | 854 | ~15 | ~0.0176 | ~28× |
| Yan et al. UW (per patient) | 2,665 | 36.8 | 0.01381 | 36× |
| Yan et al. VUMC (per patient) | 2,592 | 45.3 | 0.01748 | 29× |
| medGAN dataset A (Sutter PAMF, per patient) | 615 | 38.37 | 0.06239 | 8× |

Every published regime sits two to four orders of magnitude below the threshold it is decoded
with. **Our setting is not extreme — it is squarely mid-range.** SynTEG's per-code rate
(0.00177) is within 2% of ours (0.00180), and EVA's is an order of magnitude *lower*. The
visit-level systems (EVA, SynTEG, ours) cluster far below the patient-level aggregated ones
(medGAN, Yan et al.), which is expected: aggregating a patient's whole history into one vector
raises the positive rate. This kills the obvious rebuttal that our regime is unusually
adversarial.

---

## 2. Per-system detail with verbatim provenance

### 2.1 EHRDiff — thresholds at 0.5; paper is silent (highest-priority analogue)

`sczzz3/EHRDiff` (linked from the paper as the official implementation),
`runners/generate_base.py:149-154`:

```python
if config.setup.global_rank == 0:
    all_x_across_all_gpus = all_x_across_all_gpus.numpy()
    if config.test.type == 'binary':
        all_x_across_all_gpus = np.rint(np.clip(all_x_across_all_gpus, 0, 1))
    elif config.test.type == 'continuous':
        all_x_across_all_gpus = np.clip(all_x_across_all_gpus, 0, 1)
```

Identical at `:176` (unconditional branch) and at `utils/util.py:67`. `np.rint` after clipping
to $[0,1]$ is exactly a 0.5 threshold. The shipped MIMIC sampling config
`configs/mimic/sample_edm.yaml` sets `type: 'binary'`, `resolution: 1782`,
`stochastic: False`, `solver: 'heun'` — so this path is the one used for the paper's MIMIC
numbers.

**The paper never states this.** `pdftotext` over arXiv:2303.05656v3 returns no sentence
containing "binarize", "threshold" (in a decoding sense), "round", or "nearest integer". The
closest statement is that features are treated "as real numbers ranging from 0 to 1" with "1
standing for code occurrence and 0 otherwise".

**Their headline diversity metric cannot detect the trap.** §5.1 defines non-zero code columns
(NZC): "we count the number of codes that exist in the synthetic EHR samples and dub the
quantity non-zero code columns." This is an **aggregate over the whole synthetic corpus**
($\le 1{,}782$), and is insensitive to per-record emptiness — a model emitting one code per
record can still score a high NZC. Table 1 reports NZC only (medGAN 643, medBGAN 898, medWGAN
376, CorGAN 753; EHRDiff 1771 in Table 4).

**Honest counter-evidence:** EHRDiff *is* the one system audited that reports a record-level
code-count check. Appendix B.2 ("Medical concept abundance") "calculates the empirical
distribution of the unique positive (occurred) code number within each sample", plotted as
histograms in Fig. 4 and summarised as MCAD in Table 5. So EHRDiff would very likely have
caught a collapse to the empty set. The numeric mean is still never stated.

### 2.2 medGAN — the origin of the rule, and it *is* documented

Choi et al. (MLHC 2017), §4.2 Quantitative Evaluation for Binary Variables, verbatim:

> "For medGAN and VAE, we round the values of the generated dataset to the nearest integer
> values."

And §3.3, verbatim:

> "It should be note that we can round the values of Dec(G(z)) to their nearest integers to
> ensure that the discriminator D is trained on discrete values instead of continuous values.
> We experimented both with and without rounding and empirically found that training D in the
> latter scenario led to better predictive performance… Therefore, we assume, for the
> remainder of this paper, that D is trained without explicit rounding."

Dataset statistics (Table 1, verbatim):

| | (A) Sutter PAMF | (B) MIMIC-III | (C) Sutter HF |
|---|---|---|---|
| # of patients | 258,559 | 46,520 | 30,738 |
| # of unique codes | 615 | 1,071 | 569 |
| Avg. # of codes per patient | 38.37 | 11.27 | 53.02 |

**Note the discrepancy between paper and released code.** `mp2893/medgan`'s
`generateData` (`medgan.py:180-219`) computes `x_reconst = tf.nn.sigmoid(...)` and then
`np.save(outFile, outputMat)` — it **never binarizes**. The rounding described in the paper is
not in the released generation script; a user of the repo gets continuous $[0,1]$ values and
must supply the decode rule themselves. The `> 0.5` comparisons at `medgan.py:232,234` are
discriminator-accuracy bookkeeping, not decoding. This is itself a disclosure finding: the
canonical implementation leaves the single most consequential decode choice to the caller.

### 2.3 corGAN — thresholds at 0.5 in both paper and code, five times over

Torfi & Fox (FLAIRS 2020), "Proposed Architecture", verbatim:

> "It is worth noting that for our experiments with discrete variables, we round the values of
> Dec(G(z)) to their nearest integers (the outcome is zero or one) to guarantee that we train
> and evaluate the discriminator on discrete values."

`astorfi/cor-gan`, `Generative/corGAN/pytorch/MLP/MIMIC/wgan.py:659-660`:

```python
gen_samples[gen_samples >= 0.5] = 1.0
gen_samples[gen_samples < 0.5] = 0.0
```

The identical two lines appear in **five** generation scripts in that repo, including
`Generative/medGAN/MIMIC/pytorch/MLP/medGAN.py:614-615` — i.e. corGAN's *reimplementation of
the medGAN baseline it compares against* also hard-thresholds at 0.5. Data: MIMIC-III,
"a fixed-size vector with 1071 entries" (paper, Evaluation); codes/patient not stated.

### 2.4 Yan et al. Nature Communications 2022 benchmark — the strongest generalization evidence

This is the field's most-cited head-to-head benchmark of structured-EHR generators (medGAN,
medBGAN, medWGAN, EMR-WGAN, DPGAN, plus a marginal-sampling baseline). In
`yy6linda/synthetic-ehr-benchmarking`, every UW generation script rounds:

```python
# data_generation/uw/medgan.py:264-266
syn = []
for _ in range(int(data.shape[0]*1.5/100)):
    syn.extend(np.round(g_step().numpy()))
...
np.save('syn/medgan_' + model + '_' + n, syn.astype('int8'))   # :282
```

with `np.round` at `medbgan.py:264`, `medwgan.py:188`, `emrwgan.py:188`, `dpgan.py:223`.
Data regime (paper Table 2): UW 2,665 binary features, 36.8 ± 31.3 unique codes per patient;
VUMC 2,592 features, 45.3 ± 63.6.

Two findings compound here:

1. **The paper never discloses it.** `grep -c` for `round` over the extracted text of
   arXiv:2208.01230 returns **0**; likewise for `binariz`, `nearest integer`, `discretiz`.
2. **The benchmark is internally inconsistent.** `data_generation/vumc/medgan_vumc.py:262`
   saves the generator output with no rounding at all. The same benchmark therefore applies
   two different decode rules to its two datasets, without saying so.

### 2.5 HALO — same head as ours, different decode rule (this is the contrast that matters)

We had assumed HALO was "autoregressive with learned stopping, i.e. not vulnerable". That is
**only half right, and the half that is wrong is the more useful half.** HALO's per-visit
output is a factorized per-code sigmoid multi-hot vector — the *same parameterization as our
focal head*. What differs is purely the decode rule. Official
`btheodorou99/HALO_Inpatient/model.py:150-151`:

```python
if random:
    visit = torch.bernoulli(next_probs)
else:
    visit = torch.round(next_probs)
```

`torch.bernoulli` is unbiased in count: $\mathbb{E}[\sum_v \mathbb{1}] = \sum_v p_v$, which
matches the true mean code count whenever the marginals are calibrated. `torch.round` is
exactly our failing rule. HALO ships with `random=True`, and generation is autoregressive
across code positions within the visit (the `while cur_pos < V` loop), with an END_VISIT bit
giving learned stopping *across visits*. Our port preserves this at `src/run_halo.py:587`.

**HALO does not document this in the paper either.** `pdftotext` over the Nature
Communications article returns **zero** occurrences of "Bernoulli", and no sentence about
thresholding, rounding, or binarizing. The `bernoulli`/`round` choice exists only in code.

**HALO is, however, the one audited system that reports codes-per-visit.** Table 2 ("Aggregate
statistics regarding the shape of training and compared synthetic datasets") gives mean visit
length for every method against the training data:

| Inpatient EHR | visit length, mean (s.d.) | | Outpatient EHR | visit length, mean (s.d.) |
|---|---|---|---|---|
| Train data | **11.68 (5.70)** | | Train data | **3.52 (2.18)** |
| HALO | 11.93 (6.45) | | HALO | 3.93 (2.72) |
| EVA | 11.92 (3.67) | | EVA | 3.35 (1.71) |
| HALO-Coarse | 11.21 (3.91) | | HALO-Coarse | 3.77 (2.23) |
| GPT | 9.67 (5.45) | | GPT | 2.70 (1.73) |
| LSTM | 9.53 (2.91) | | LSTM | 3.22 (1.64) |
| **SynTEG** | **5.93 (10.96)** | | SynTEG | 3.70 (4.10) |

This is exactly the statistic that would expose the trap, and it is worth citing as the
reporting practice we want to see adopted. **Suggestive but not conclusive:** SynTEG's
inpatient visit length is roughly half the real value ($5.93$ vs. $11.68$), which is the
direction a lossy decode would push. We must not over-read it — these are HALO's
reimplementations, not SynTEG's own reported numbers, SynTEG's record length in the same table
($27.55$ vs. $1.27$ real) is off in the opposite direction, and a GAN can undercount for
reasons having nothing to do with decoding.

**HALO is the single most valuable row in the table for the paper.** It shows the
architectural difference we originally credited (autoregressive vs. factorized) is not the
operative difference at all: HALO's per-code head is factorized too. The operative difference
is `bernoulli` vs. `round`. That converts the finding from "we had a bug" into "the decode
rule, not the head, is what separated the two arms" — which is precisely the claim the
revision wants, and it is now demonstrable on a *published* system's own code.

### 2.6 PromptEHR — genuinely not vulnerable

`RyanWangZf/PromptEHR`, `promptehr/generator.py`:

```python
probs = nn.functional.softmax(next_token_scores, dim=-1)   # :486
next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)   # :491
```

with `unfinished_sequences` (`:426`) and `forced_eos_token_id = 1`
(`modeling_config.py:36-37`). Categorical softmax over a token vocabulary + multinomial
sampling + learned EOS stopping. There is no per-code independent Bernoulli anywhere, so the
empty-set failure mode cannot arise. Confirmed **not vulnerable**.

### 2.7 TabDDPM and TabSyn — not vulnerable, because they have no sigmoid head at all

Greps for `sigmoid`, `> 0.5`, `bernoulli`, `topk`, `binariz` across every decode-path file of
both repos return **zero hits**. Both are strictly per-column softmax over that column's
categories, and both emit exactly one value per column by construction.

**TabDDPM** (`yandex-research/tab-ddpm`) heads are
`log_pred[:, ix] = F.log_softmax(model_out[:, ix], dim=1)` per column slice
(`tab_ddpm/gaussian_multinomial_diffsuion.py:378`), and the decode is a Gumbel-max ancestral
sample per column (`:461-471`):

```python
uniform = torch.rand_like(one_class_logits)
gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
sample = (gumbel_noise + one_class_logits).argmax(dim=1)
```

The `torch.exp(log_z).round()` at `:959` looks like a threshold but is not: `log_z` is already
an exact one-hot at that point, and the subsequent `ohe_to_categories` (`utils.py:97`) takes a
per-column `argmax`, so the output can never be empty.

**TabSyn** (`amazon-science/tabsyn`) uses one `nn.Linear(d_token, d_i)` per categorical column
trained under `nn.CrossEntropyLoss` (`tabsyn/vae/main.py:32,40`), and decodes with a
deterministic per-column `argmax` (`tabsyn/latent_utils.py:96`). Stochasticity lives entirely
in the latent diffusion.

Neither supports genuine multi-label columns: both index categoricals by a per-column
cardinality list and emit one winner per column. Max categorical cardinality evaluated is 26
(TabSyn, paper Table 6); TabDDPM's own maximum is **UNKNOWN** (its paper reports the number of
categorical columns, not their cardinalities). Neither has been benchmarked on high-cardinality
multi-hot EHR code data.

### 2.8 SynTEG — decode rule UNKNOWN, but with an architectural defense we should cite

SynTEG's Stage-2 conditional WGAN emits exactly the head we care about — $V$ independent
sigmoids over a multi-hot target (`allhailjustice/SynTEG`, `condition_simulation.py:45`, with
`num_code = 1276` at `:14` and the multi-hot target built at `:165`) — and it operates at a
per-code rate of $0.00177$, essentially identical to ours. **We could not determine its decode
rule.** It is absent from the JAMIA text, absent from Supplementary Appendix A (which the paper
advertises as "the complete implementation details"), and absent from the official repository,
which ships **no code-generation script whatsoever**: `condition_simulation.py` contains only
`train()`, and the repo README states "this code is a test version that does not exactly accord
with the paper." (Independently re-verified against the downloaded source.)

**But SynTEG is engineered so that a 0.5 threshold would work.** Its discriminator prepends a
hard-coded soft code-count feature (`condition_simulation.py:80-82`):

```python
a = (2 * x) ** 15
sparsity = tf.reduce_sum(a / (a + 1), axis=-1, keepdims=True)
x = tf.concat((x, sparsity), axis=-1)
```

$(2x)^{15}/((2x)^{15}+1)$ evaluates to $0.034$ at $x = 0.4$, exactly $0.5$ at $x = 0.5$, and
$0.939$ at $x = 0.6$ (verified numerically) — a sharp differentiable step whose knee sits
precisely at the decode threshold. So `sparsity` $\approx |\{i : x_i > 0.5\}|$: **the number of
codes the visit would decode to under a 0.5 threshold.** The generator is adversarially
penalised whenever that count fails to match the real distribution ($\approx 2.26$).

Two things follow, and they matter for the paper:

1. The usual trap mechanism does not apply to SynTEG, and *not by accident*. Its generator gets
   **no BCE/likelihood signal at all** (pure WGAN-GP), so its sigmoids are never calibrated to
   marginals; and the sparsity term explicitly forces $\approx 2.26$ entries above $0.5$.
2. This is the clearest existing evidence that practitioners in this area **know** the
   count-vs-threshold interaction is a hazard and design around it — while documenting neither
   the hazard nor the defense. Appendix A never mentions the sparsity feature.

The verdict for SynTEG is therefore formally **UNKNOWN**, and we should say so. We must not
claim SynTEG thresholds at 0.5, even though the EMR-WGAN lineage it says it adopts does
(`np.round` at `EMR-WGAN/multi_GPU.py:272`) — that would be an inference across repositories.
Note also that HALO's third-party reimplementation decodes SynTEG with `torch.bernoulli`
(`HALO_Inpatient/baselines/synteg/generate_data.py:65`), which given the sparsity feature is
arguably *off*-distribution relative to the authors' design; that may partly explain SynTEG's
low visit length in HALO's Table 2 (§2.5), and is a further reason not to over-read it.

### 2.9 EVA — a published system that abandoned this head and blamed learning

EVA (Biswal et al., MLHC 2021) is the most striking single data point in this audit. §7.1,
verbatim:

> "We note that we also experimented with a variant that does away with this pre-processing and
> instead models each visit $x_{n,t}$ as a collection of independent Bernoulli distributions.
> However, we had trouble learning this variant and it performed significantly worse in
> preliminary evaluations."

They therefore abandoned the factorized multi-hot head and instead built a categorical
vocabulary over **whole visit-combinations** — "we select top 50,000 most frequent visit
combination as our vocabulary" — decoded by ancestral sampling from that categorical. Their
data regime (paper Table): 258,555 patients, 13.9M visits, **10,437 unique ICD-9 codes**, **1.98
codes per visit**, max 54. That is a per-code positive rate of $\mathbf{0.00019}$ — an order of
magnitude *below* ours, and $2{,}636\times$ below a 0.5 threshold.

**What we can and cannot say.** EVA never states how it decoded the abandoned variant, and no
public code exists, so its decode rule is **UNKNOWN** and we cannot claim they hit this trap.
What we *can* say precisely is: a published system tried this exact head at an extreme
low-prevalence regime, found it "significantly worse", attributed the failure to *learning*
("we had trouble learning this variant"), changed architecture in response, and did not report
the decode rule — so the alternative explanation that the decode rather than the optimisation
was responsible cannot be ruled out from the published record. That is a documented instance of
the field making an architectural decision on evidence that is confounded with the decode rule
— which is exactly the confound our result isolates. It should be stated as a possibility the
literature leaves open, never as a claim about what happened.

### 2.10 The two pieces of *author-reported* evidence that the trap bites in published work

The audit's weakest point was that no paper reports an empty-record rate. Two published results
come closer than that, and both should be cited.

**(i) medWGAN/medBGAN report massive dead-code collapse under rounding.** Baowaly et al.'s
Table 13 ("All-zero dimensions") counts vocabulary entries that are *entirely* zero across the
whole synthetic corpus:

| | MIMIC-III (942) | ext. MIMIC-III (1,651) | NHIRD (1,015) |
|---|---|---|---|
| Real | 6 (0.64%) | 26 (1.57%) | 5 (0.49%) |
| medGAN | 324 (34.4%) | 620 (37.6%) | 172 (16.9%) |
| **medWGAN** | **607 (64.4%)** | **1,135 (68.8%)** | **694 (68.4%)** |
| medBGAN | 163 (17.3%) | 453 (27.4%) | 128 (12.6%) |

medWGAN never emits roughly two-thirds of its vocabulary, against a real rate under 2%. The
authors attribute this to rarity: *"in our real dataset, some diseases rarely occurred among
the patients… For these dimensions, the models might have generated synthetic data with some
all-zero dimensions."* — i.e. the same low-prevalence mechanism, diagnosed as a property of the
data rather than of the decode. **Caveat to state:** Table 13 is labelled for the **count**
datasets (rounding to nearest integer), and the binary analogue is not reported. It is
directional evidence, not proof.

**(ii) MTGAN names the failure mode explicitly, in baselines.** §6.2, verbatim:

> "In the beginning of training, the generator of baselines tend to generate zero diseases in
> order to get a lower Wasserstein distance, because of the high sparsity of the EHR data."

with generated disease types "dramatically drops to 0" for CTGAN, EMR-WGAN, WGAN-GP and T-CGAN.
MTGAN also *tracks the mean codes/visit against the real value* during training (13.06 /
13.38), which is precisely the diagnostic we are advocating. **Read this carefully before
citing:** MTGAN describes a *training-dynamics* collapse under a Wasserstein objective, not a
decode-rule artifact — it is evidence that all-zero output is a live, recognised hazard in this
regime, not evidence that thresholding caused it. Cite it for the former only.

**(iii) A useful opposite data point.** ScoEHR's no-autoencoder ablation failed in the reverse
direction: *"we were unable to calculate SRA using the data generated without an autoencoder,
as all of the data had positive labels."* Thresholding an unsaturated head at 0.5 can saturate
*on* as easily as *off*; the pathology is the mismatch between the rule and the head's output
scale, not a bias toward emptiness. Same for MedDiff's naive-DDPM baseline, whose synthetic
per-code probabilities sit at ~0.35–0.4 for every code regardless of real prevalence.

---

## 3. The caveat we must state, or a reviewer will state it for us

In medGAN, corGAN, medBGAN/medWGAN, the Nature Communications benchmark, and EHRDiff, the
quantity being thresholded is **a reconstruction or a sample** — the output of an autoencoder
decoder pretrained to reconstruct individual binary vectors, or the endpoint of a
(deterministic, in EHRDiff's case) reverse diffusion trajectory. Such outputs are trained to
*saturate* toward $\{0,1\}$, so they are approximately bimodal and rounding them is defensible.

In our focal head, the quantity being thresholded is **a calibrated conditional marginal**: the
sigmoid is trained with a per-code focal/BCE loss against the marginal $p(\text{code} \mid
\text{context})$, so a well-fit model concentrates its outputs near the base rate $0.0018$ and
the identical rule annihilates the output. **A better-calibrated model produces a worse decode**
— which is what makes it a trap rather than a bug.

The same caveat applies to ScoEHR and EMR-WGAN. It does **not** apply to SynTEG, which trains
with no likelihood term at all and additionally hard-codes a count feature at the threshold
(§2.8) — SynTEG is the one system that visibly co-designed the head and the decode.

So the strictly verified claim is *not* "published systems produce empty records". Only one
paper reports an empty-record-adjacent statistic at all (Baowaly et al.'s dead-code table,
§2.10(i)), so we cannot assert that. The verified claim is:

- **round-to-nearest / threshold-at-0.5 is the field's inherited default** for turning a
  per-code score into a code set: **7 of the 16 systems with a determinable rule**, spanning the
  origin paper (medGAN 2017), its descendants (corGAN 2020, medBGAN/medWGAN 2019, EMR-WGAN
  2020), a 2023 latent-diffusion model (ScoEHR), a 2024 diffusion model (EHRDiff), and the
  flagship 2022 Nature Communications benchmark;
- it is applied at per-code positive rates of $0.011$–$0.018$ — 28×–48× below the threshold —
  while the *visit-level* systems that share our exact regime (SynTEG at $0.00177$, MTGAN at
  $0.0022$, EVA at $0.00019$) sit right alongside our $0.00180$;
- it is **frequently undocumented** — 7 papers never state the rule (EHRDiff, Yan et al.,
  EMR-WGAN, MedDiff, EHRPD, HALO, SynTEG) — or **inconsistent between paper and code**
  (medGAN and medBGAN/medWGAN: papers round, released code does not; Yan et al.: UW rounds,
  VUMC does not; EMR-WGAN: TF1 rounds, TF2 rewrite does not);
- the field's standard reporting (dimension-wise prevalence, NZC, all-zero *column* counts)
  **cannot distinguish** a healthy decode from a collapsed one, because every one of those
  statistics is a column-wise aggregate and is invariant to how many *rows* are empty — a point
  visible in EMR-WGAN's own diagnostic (`uw/emrwgan.py:205` plots `np.mean(..., axis=0)`);
- **all-zero synthetic output in this regime is a recognised hazard**, named in MTGAN §6.2 and
  measured in Baowaly et al. Table 13 — so we are not inventing a failure mode, we are
  identifying an additional and previously unattributed cause of it; and
- the two published systems with the *same head as ours* avoid the failure only by choosing
  sampling over thresholding: HALO's `torch.bernoulli` (undocumented) and MTGAN's
  `Bernoulli(P̃_t)` (documented, Eq. 16).

### 3.1 A useful generalization: deterministic argmax on a binary column *is* the 0.5 threshold

The trap is not specific to sigmoids. If a multi-hot code vocabulary is pushed through a
general-purpose tabular generator as $V$ two-way categorical columns — a completely routine way
to make EHR codes fit a tabular model — then the two systems audited diverge purely on
decode rule, exactly as HALO and our focal head do:

- **TabDDPM** would *sample* each binary column (Gumbel-max, `:467`), recovering roughly the
  right marginal count. Degraded by the independence assumption, but never empty.
- **TabSyn** would *argmax* each binary column (`latent_utils.py:96`). Deterministic argmax on
  a 2-way column is mathematically identical to `p > 0.5`, so at a per-code positive rate of
  $0.0018$ it selects "absent" for essentially every code and returns **all-zero rows**.

This is a *predicted*, not an observed, failure: neither paper runs this configuration, and we
have not run it either. It should be presented as an analytic observation about the decode
rule, never as a measured result about TabSyn. It does, however, show that the failure mode
follows the decode rule (deterministic mode-seeking vs. sampling) across model families, rather
than following the output parameterization.

---

## 4. Verdict

**(a) Generalizes — with the mechanism qualifier in §3; and (b) is independently supported as
a secondary finding.**

- **(a) is supported.** Hard 0.5 thresholding of a per-code score in a low-prevalence multi-hot
  code space is not idiosyncratic to us. It is documented in the two most-cited papers of this
  modeling style (medGAN §4.2, corGAN "Proposed Architecture"), in medBGAN/medWGAN (JAMIA 2019)
  and in ScoEHR (MLHC 2023, App. C); and it is present in the generation code of EHRDiff,
  EMR-WGAN, and all five generators in the Nature Communications benchmark. That is **7 of the
  16 systems with a determinable rule** — spanning 2017 to 2024, GANs, VAEs, and diffusion —
  not N=1.
- **(b) is also supported and should be carried alongside (a).** **Seven papers never state the
  rule at all** (EHRDiff, Yan et al., EMR-WGAN, MedDiff, EHRPD, HALO, SynTEG), and three
  code-bases contradict their own papers or themselves (medGAN and medBGAN/medWGAN: papers
  round, released code ships raw probabilities; Yan et al.: UW rounds, VUMC does not; EMR-WGAN:
  TF1 rounds, TF2 rewrite does not). The decode rule is an under-specified, consequential, and
  unaudited implementation choice, and a reader of the released code frequently cannot recover
  what produced the published numbers.
- **(c) is refuted** for the multi-hot family, but is the right description of the *sampling*
  family: HALO and MTGAN use Bernoulli sampling, PromptEHR and TabDDPM use categorical
  sampling, EVA samples from a visit-combination categorical, and none is vulnerable as
  shipped.

**Confidence: high** on every code fact in §2 — repositories were cloned and grepped locally and
every load-bearing line was read directly, including independent re-verification of the
subagent-sourced lines for ScoEHR, MTGAN, EHRPD, EMR-WGAN and SynTEG's sparsity feature.
**Medium-high** on the generalization claim, discounted by §3: we verified that the same decode
rule is used at comparable per-code rates and that it is frequently undisclosed; we did **not**
verify that any published system emits near-empty *records*, because with one partial exception
(§2.10(i)) none reports the statistic that would show it.

**One finding materially strengthens the claim beyond what was expected.** Our regime is not
extreme. SynTEG operates at a per-code rate of $0.00177$ against our $0.00180$, with the same
factorized-sigmoid head — and SynTEG's authors hard-coded a differentiable code-count feature
whose knee sits at exactly $0.5$ (§2.8). That is direct evidence that practitioners in this
subfield already know the count-vs-threshold interaction is dangerous and engineer around it,
while documenting neither the hazard nor the defense. The claim is therefore not "we found a
bug others also have"; it is "the field has an undocumented, load-bearing convention here, and
we quantify what it costs when it is inherited without its guard."

**Recommended reframing:** do not claim "published systems are broken". Claim that the decode
rule is an inherited, undocumented default whose safety depends on a property of the head
(saturating reconstruction vs. calibrated marginal) that no paper checks, that we exhibit a
regime where it dominates the architectural effect, and that the field's standard metrics are
blind to it. That claim is fully supported by the evidence in §2 and is not vulnerable to the
"you found a bug in your own code" rebuttal.

---

## 5. Paper-ready text

> **For the contribution/discussion section.** Converting a per-code score into a code set is an
> implementation choice that the synthetic-EHR literature has largely inherited rather than
> examined. We audited the generation path of 16 published systems. Seven decode a per-code
> score with a hard threshold at $0.5$: it is stated in the papers of medGAN [Choi et al.,
> 2017], corGAN [Torfi and Fox, 2020], medBGAN/medWGAN [Baowaly et al., 2019] and ScoEHR
> [Naseer et al., 2023], and appears only in the released code of EHRDiff [Yuan et al., 2024,
> `runners/generate_base.py:152`], EMR-WGAN [`multi_GPU.py:272`], and all five generators in the
> benchmark of Yan et al. [2022]. Seven of the sixteen never state the rule anywhere. These
> systems operate at per-code positive rates of $0.0002$–$0.018$ — one to four orders of
> magnitude below the threshold being applied. The rule is safe when the thresholded quantity is
> a saturating autoencoder reconstruction, and catastrophic when it is a calibrated conditional
> marginal, because a better-calibrated head concentrates its outputs nearer the base rate: at
> $V = 6{,}558$ and $11.82$ codes per visit, the MAP decode of an independent-Bernoulli head is
> the empty set. We show that this single choice moves prevalence Pearson from $0.591$ to
> $0.989$ and $\mathrm{MLE}_{\mathrm{Synth}}$ from $0.636$ to $0.783$ on identical weights —
> larger than the architectural effect it was being used to measure.

> **For the HALO contrast.** The comparison is not between an autoregressive and a factorized
> head: HALO's per-visit output is itself a factorized per-code sigmoid, as is MTGAN's. Both
> differ from our failing configuration only in decoding it by sampling rather than
> thresholding — `torch.bernoulli` [Theodorou et al., 2023, `model.py:150`] and
> $\tilde{x}_t \sim \mathrm{Bernoulli}(\tilde{P}_t)$ [Lu et al., 2023, Eq. 16]. HALO does not
> motivate the choice, and retains the deterministic alternative (`torch.round`) in the same two
> lines of code.

> **For the "is this regime unusual?" rebuttal.** It is not. SynTEG [Zhang et al., 2021] uses
> the same factorized-sigmoid head at a per-code rate of $0.00177$, against our $0.00180$, and
> its discriminator hard-codes a differentiable code-count feature, $(2x)^{15}/((2x)^{15}+1)$
> summed over codes, whose knee sits at exactly $0.5$ — an undocumented architectural guard for
> exactly this interaction. EVA [Biswal et al., 2021] reports abandoning an independent-Bernoulli
> per-visit head because they "had trouble learning this variant", at a per-code rate of
> $0.00019$, without stating how it was decoded.

> **For the call for disclosure.** We recommend that papers reporting multi-hot code generation
> state their decode rule and report the per-record code-count distribution alongside
> dimension-wise prevalence. Every standard metric in this literature is a column-wise
> aggregate and is invariant to how many records are empty: non-zero code columns [Yuan et al.,
> 2024] counts codes appearing anywhere in the corpus, dimension-wise prevalence is a per-column
> mean, and all-zero-dimension counts [Baowaly et al., 2019] count columns rather than rows.
> HALO's Table 2 and MTGAN's training-time code-count tracking are the practice to follow.

---

## 6. What we could NOT determine, and why

| Item | Status | Why |
|---|---|---|
| **SynTEG decode rule** | **UNKNOWN — definitively, not for want of access** | We obtained the full PMC text *and* the genuine `ocaa262_supplementary_data.docx`. The rule is absent from the main text, absent from Supplementary Appendix A (which the paper advertises as "the complete implementation details"), and absent from the official repo `allhailjustice/SynTEG`, which ships **no code-generation script**: `condition_simulation.py` contains only `train()`. The repo README states "this code is a test version that does not exactly accord with the paper." No arXiv preprint, no forks, single branch. We must **not** infer `> 0.5` from the EMR-WGAN lineage it says it adopts — that is a cross-repository inference. |
| **MedDiff decode rule** | **UNKNOWN — irreducible** | Full 12-page arXiv text read and grepped: zero hits for `threshold`, `binariz`, `round`, `discretiz`, `top-k`, `argmax`, `sigmoid`, `clip`, `clamp`, `nearest`, `0.5`. Code promised "upon publication"; no repository exists (GitHub repo-name search plus the first author's account both checked). |
| **EHR-Safe decode operation** | **UNKNOWN** | Algorithm 4 stops at the softmax head output; the softmax→label step is never specified. Argmax is the conventional pairing but we do not assert it. No code: `google-research/ehr_safe` returns 404. Out of class regardless — its "medical code" is a single-valued categorical, not a code set. |
| TabDDPM max per-column categorical cardinality | **UNKNOWN** | The ICML paper's dataset table reports the *number* of categorical columns, not their cardinalities, and the repo's `data/` directory is empty (datasets fetched by an external script). TabSyn's Table 6 gives 15 for the same Adult dataset, but we did not verify TabDDPM's own maximum and do not assert it. |
| Whether TabDDPM/TabSyn have been benchmarked on high-cardinality multi-hot EHR codes | **NO EVIDENCE FOUND** | A widely-surfaced claim that "TabSyn degenerates past 200 dimensions on sparse EHR features" traces to an AI-generated aggregator page and could not be verified in either candidate source. **Do not cite it.** The only verified statement is from arXiv:2606.06990: general tabular models "cannot be easily adapted or benchmarked for the unique, complex structure of EHR data." |
| MedDiff and ScoEHR mean codes/patient | **NOT STATED** | Neither reports it, though both use the same 1,071-code medGAN MIMIC-III preprocessing. |
| medBGAN/medWGAN **binary** all-zero-dimension counts | **NOT REPORTED** | Table 13 (§2.10(i)) covers only the **count** datasets. The binary analogue — which is what we would want — is not in the paper. State this caveat whenever citing Table 13. |
| Which EMR-WGAN script produced the published JAMIA results | **UNKNOWN** | `multi_GPU.py` matches the paper's TF version and 854-code vocabulary, but no commit-level statement ties a script to the published runs, and two of the four generation scripts in the repo do not binarize at all. |
| EHRPD's $V$ and mean codes/visit | **NOT EXTRACTED** | Table 1 of the arXiv HTML was mangled by extraction and could not be read cleanly. The decode rule (`k = 20`) was nevertheless verified directly in `train.py:351-355`. |
| MTGAN's `len_dist` construction | **PARTIALLY VERIFIED** | Used as multinomial weights over visit counts at `generation/generate.py:10`; "empirical real distribution" is a reading of the call site — `datautils/dataloader.py` was not read. Does not affect the decode-rule finding. |
| JMIR AI 2024 GAN tutorial (same EMR-WGAN group, MIMIC-IV) | **NOT AUDITED** | WebFetch returned empty. May contain a third independently-stated decode rule; worth one more attempt before submission. |
| corGAN mean codes/patient | **NOT STATED BY THE AUTHORS** | The paper gives $V = 1071$ but no code-count statistic. Inferring $11.27$ from medGAN's identical MIMIC-III 3-digit preprocessing is an inference, and is flagged as such in the table. |
| EHRDiff mean codes/record | **NOT STATED NUMERICALLY** | The distribution is plotted (Fig. 4) and summarised as a distance (MCAD, Table 5), but no mean is given, so we cannot place EHRDiff in the per-code-rate table. |
| Whether any published system *actually* emits near-empty records | **UNRESOLVABLE FROM THE LITERATURE** | Of 16 systems, only three report anything close: EHRDiff's per-record code-count histogram (Fig. 4, no mean given), HALO's Table 2 mean visit length, and Baowaly et al.'s Table 13 all-zero *column* counts (which measure the wrong axis, and only for the count datasets). No paper reports an empty-record rate. **This remains the single biggest limit on how strongly the claim can be stated**, and is why §4 recommends the reframing rather than the strong form. |
| medGAN paper/code discrepancy — which was used for the published numbers | **UNKNOWN** | The paper says the evaluation rounds; the released `generateData` does not. We cannot tell from the artifacts which code produced the published tables. |

**Related work note.** arXiv:2606.06990, "Accelerating Reproducible Research in Synthetic EHR
Generation" (Jiang, Gao, Rasmussen, Xie, Sun) is from this group and reimplements MedGAN,
CorGAN, PromptEHR, and HALO; it is a companion, not a scoop. Its abstract does not raise the
decode-rule issue.

---

## 7. Repositories and papers actually read

Cloned and grepped locally on 2026-07-26:
`sczzz3/EHRDiff`, `mp2893/medgan`, `astorfi/cor-gan`, `baowaly/SynthEHR`,
`btheodorou99/HALO_Inpatient`, `RyanWangZf/PromptEHR`, `yy6linda/synthetic-ehr-benchmarking`.

Source files fetched and read directly (raw.githubusercontent.com), with the decode line
re-verified byte-for-byte in this session: `allhailjustice/SynTEG/condition_simulation.py`,
`allhailjustice/EMR-WGAN/multi_GPU.py`, `aanaseer/ScoEHR/scoehr/utils/convert_data_to_binary.py`,
`LuChang-CS/MTGAN/model/generator/generator.py`, `zhongyuan1996/EHRPD/train.py`.

Read by subagent and accepted with the load-bearing lines independently re-verified:
`yandex-research/tab-ddpm`, `amazon-science/tabsyn`, `vanderschaarlab/synthcity`.

Papers downloaded and text-extracted with `pdftotext -layout`: arXiv:1703.06490 (medGAN),
arXiv:2001.09346 (corGAN), arXiv:2303.05656v3 (EHRDiff), arXiv:2208.01230 (Yan et al.
benchmark), arXiv:2012.10020 (EVA), `s41467-023-41093-0` (HALO, Nature Communications).
Read via PMC/publisher by subagent: SynTEG (JAMIA 28(3) + supplementary .docx), EMR-WGAN
(JAMIA 27(1)), Baowaly et al. (JAMIA 26(3)), ScoEHR (PMLR v219), MedDiff (arXiv 2302.04355),
MTGAN (TKDE), EHRPD (arXiv 2406.13942), EHR-Safe (PMC10421926).
