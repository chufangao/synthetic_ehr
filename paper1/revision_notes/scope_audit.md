# R13 scope audit + R11a family coverage

Two linked deliverables: (1) every generality claim in the submitted title/abstract/intro,
quoted verbatim, with a proposed rescoped rewrite; (2) the models × families × datasets
coverage matrix that answers reviewer **uabk Q1** directly.

---

## Part A — R11a: family coverage matrix

### A.1 What is on disk (verified 2026-07-26)

Enumerated from `src/run_benchmark.py::MODELS` and the actual contents of `results/`.
`Y` = at least one successful run directory with `synth.csv` + a row in
`results/eval/aggregate_metrics.csv`.

| model | family | Libras | FM | EPI | AWR | Syn1 | Syn2 | Syn3 | Syn4 | MIMIC-III | Synthea |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TVAE | VAE | Y | Y | Y | Y | Y | Y | Y | Y | — | — |
| TabDDPM | end-to-end diffusion | Y | Y | Y | Y | Y | Y | Y | Y | — | — |
| TimeGAN | GAN | Y | Y | Y | Y | Y | Y | Y | Y | — | — |
| TabSyn | latent diffusion (flat latent) | Y | Y | Y | Y | Y | Y | Y | Y | — | — |
| FFlows | normalizing flow | fail\* | Y | Y | Y | Y | Y | Y | Y | — | — |
| HALO | AR transformer over codes | Y | Y | Y | Y | Y | Y | Y | Y | **Y** | **Y** |
| PromptEHR | AR transformer (BART LM) | Y | Y | Y | Y | Y | Y | Y | Y | **Y** | **Y** |
| SeqSynTab (ours) | two-stage latent diffusion / FM | Y | Y | Y | Y | Y | Y | Y | Y | **Y** (13 variants) | **Y** (13 variants) |

\* `results/fflows/Libras/baseline/status.json` = `failure`, `RuntimeError: shape '[-1, 45, 37]'
is invalid for input of size 218880` (a reshape bug in `run_fflows.py::_postprocess_output`).
7/8 small-scale datasets succeed.

### A.2 The exclusion is enforced in code, not incidental

`src/run_benchmark.py::MODELS` carries `"excludes"` and `"multicat"` per model:

| model | `excludes` | `multicat` |
|---|---|---|
| `seqsyntab` | `[]` | `True` |
| `halo` | `[]` | `True` |
| `promptehr` | `[]` | `True` |
| `tabsyn` | `["mimic", "synthea_covid_10k"]` | `False` |
| `ddpm` | `["mimic", "synthea_covid_10k"]` | `False` |
| `tvae` | `["mimic", "synthea_covid_10k"]` | `False` |
| `fflows` | `["mimic", "synthea_covid_10k"]` | `False` |
| `timegan` | `["mimic", "synthea_covid_10k"]` | `False` |

and `main()` skips at `run_benchmark.py:603` (`if ds in spec["excludes"]: continue`).
`multicat: False` additionally means `call_model()` *drops* the multi-hot columns
(`run_benchmark.py:525-526`) — i.e. even if the exclude list were removed, those five
runners have no code path that accepts the 6,956-way `ICD9_CODE` column at all. The
family gap is a hard architectural fact of the harness, not an oversight in a sweep.

### A.3 Quantified answer to uabk Q1

- Family coverage on the **8 small-scale** benchmarks: **6 distinct families / 8 models**
  (GAN, end-to-end diffusion, flat-latent diffusion, normalizing flow, VAE, AR transformer ×2,
  two-stage latent diffusion/FM). Every family uabk names is present.
- Family coverage on the **2 EHR corpora**: **2 families / 3 models** — AR transformer
  (HALO, PromptEHR) and two-stage latent diffusion/FM (SeqSynTab). **Zero** GAN, **zero**
  end-to-end diffusion, **zero** normalizing flow, **zero** VAE-only, **zero** non-two-stage
  latent model.
- So 63% of the model×dataset grid (63/80 non-EHR cells) carries the family diversity, and
  the headline regime — high-cardinality MIMIC, where the paper's central claim lives —
  carries the least.
- The submitted paper never states either number. Table 5 silently omits FFlows entirely
  (7 successful small-scale runs exist in the CSV and are simply not reported), so the
  submission actually **under-reports** its own family coverage.

### A.4 LaTeX-ready table for the setup section

```latex
\begin{table}[t]
\centering
\caption{Model $\times$ architecture-family $\times$ dataset coverage. \checkmark{} denotes a
completed run; \xmark{} denotes a family that the harness cannot instantiate on the EHR corpora
(the five small-scale runners have no multi-hot code path and are excluded in
\texttt{run\_benchmark.MODELS}); $\dagger$ denotes a run that failed with a shape error.
Family diversity is complete on the small-scale benchmarks and, in the submitted version,
absent from the EHR corpora --- exactly the regime our headline claim concerns. Closing this
gap is the subject of \S\ref{sec:ehr_family_baselines}.\label{tab:family_coverage}}
\small
\begin{tabular}{llcc}
\toprule
\textbf{Model} & \textbf{Architecture family} & \textbf{Small-scale (8)} & \textbf{EHR (MIMIC-III, Synthea)} \\
\midrule
TVAE      & VAE                                   & 8/8 & \xmark \\
TabDDPM   & End-to-end diffusion                  & 8/8 & \xmark \\
TimeGAN   & GAN                                   & 8/8 & \xmark \\
TabSyn    & Latent diffusion (flat latent)        & 8/8 & \xmark \\
FFlows    & Normalizing flow                      & 7/8$^\dagger$ & \xmark \\
\midrule
HALO      & AR transformer over codes             & 8/8 & \checkmark\ \checkmark \\
PromptEHR & AR transformer (BART LM)              & 8/8 & \checkmark\ \checkmark \\
\midrule
SeqSynTab & Two-stage latent diffusion / flow matching & 8/8 & \checkmark\ \checkmark\ (13 variants each) \\
\midrule
\multicolumn{2}{l}{\textit{Distinct families represented}} & \textbf{6} & \textbf{2} \\
\bottomrule
\end{tabular}
\end{table}
```

### A.5 Exactly what the paper should say (draft text for the setup section)

> **Family coverage and its asymmetry.** Table~\ref{tab:family_coverage} states, per
> architecture family, where a comparison exists. On the eight small-scale sequential
> benchmarks we compare six families — GAN (TimeGAN), end-to-end diffusion (TabDDPM),
> flat-latent diffusion (TabSyn), normalizing flow (FFlows), VAE (TVAE), and AR transformers
> over codes (HALO, PromptEHR) — against our two-stage latent pipeline. On the two EHR
> corpora only two families appear: AR transformers and our latent pipeline.
>
> This asymmetry is structural, and we state it plainly rather than leave it implicit. The
> five non-EHR runners operate on fixed-width numerical/categorical rows and have no code
> path for a 6,956-way multi-hot ICD column; adapting them is a modelling contribution in
> its own right, not a configuration change. The consequence for our claims is precise: the
> **latent-geometry and sampler axes are internal to two-stage latent pipelines and are only
> shown for one such pipeline**, whereas the **decoder-head axis is a property of any
> generator that emits a per-visit code set** — which is why we transfer it to a second
> architecture family in \S\ref{sec:head_transfer} rather than asserting generality.
>
> We do not claim the small-scale family comparison licenses conclusions about the EHR
> regime. It licenses the opposite conclusion, and we report it as such: different families
> win on different small-scale datasets (TabSyn leads on AWR, TimeGAN on EPI and Syn4,
> SeqSynTab on Libras/FM/AWR-Shape/Syn3), which is direct evidence *for* the
> regime-dependence thesis and against any single-architecture design rule.

**Verification gate for R11a** (per the review-response plan): the family-coverage table must
have no empty EHR column for the GAN / end-to-end-diffusion families — each cell must be a
number or a *documented failure with the adaptation attempted*. As of today every such cell is
`\xmark` with a code-level justification but **no attempted adaptation**. R11b must supply at
least one (TabSyn-on-MIMIC is the cheapest; the runner already exists).

---

## Part B — R13: generality claims, verbatim, with rescoped rewrites

The shown design space is **two-stage latent pipelines instantiated in one architecture
(SeqSynTab)**, evaluated on one high-cardinality corpus and one low-cardinality corpus. Every
claim below overreaches that.

### B.1 Title

> **"Elucidating the Design Space of Sequential EHR Generators"**

*Problem:* "the design space of sequential EHR generators" spans GAN, end-to-end diffusion,
AR transformers, latent pipelines. The paper ablates three knobs inside one latent pipeline.
The title also borrows the "Elucidating the Design Space" formula from Karras et al. (2022),
which surveyed a whole family; readers will apply that standard.

*Rewrite (regime-map framing, N1-compatible):*
> **"Which Design Choice Binds? A Controlled Study of Decoder, Latent Geometry, and Sampler
> in Two-Stage Latent EHR Generators"**

*Minimal alternative if the N1 reframe is not adopted:*
> "Elucidating the Latent-Pipeline Design Space for Sequential EHR Generation"

### B.2 Abstract

**Claim (framing).**
> "Latent-space diffusion and flow matching are now standard tools for this regime, but the
> relative contributions of decoder head, latent geometry, and sampler have not been
> disentangled."

*Problem:* fine as written, but it sets up the reader to expect a claim about latent methods
in general; the study covers one.
*Rewrite:* "…have not been disentangled **within a single, otherwise-fixed pipeline**."

**Claim (i).**
> "the decoder-head swap is the dominant axis of variation on MIMIC-III's high-cardinality
> ICD-9 vocabulary"

*Status:* **supported** by traceable cells (focal cluster MLE 0.529–0.658 vs AR cluster
0.747–0.778; Pearson 0.427–0.649 vs 0.976–0.977) — this is the one claim the real data
carries cleanly, and it is the claim to lead with.
*Rewrite:* keep, but scope the "dominant" to the compared set:
"…is the dominant axis **among the three we vary**, on MIMIC-III's…".

**Claim (ii).**
> "flow matching produces a small but consistent improvement over diffusion under both
> decoder heads"

*Status:* **NOT SUPPORTED.** The bolded FM winner rows do not exist as runs
(`traceability_audit.md` §3 rows 9, 16). On the traceable data: focal `flow_matching` 0.625 vs
`baseline` 0.529 (+0.096, confounded — the focal default is at the plateau); AR `ar_mh_fm`
0.769 vs `ar_mh` 0.747 (+0.022 on a single seed with no dispersion estimate).
*Rewrite (pending R9's step-budget sweep):*
"flow matching is at worst neutral and at best marginally better than diffusion in this
pipeline; on a single seed the AR-head gap is +0.02 MLE\_Synth, which we do not treat as a
recommendation."
*If R9 shows the edge is step-budget-dependent, demote further or drop.*

**Claim (iii).**
> "sequential latents substantially outperform pooled latents under both decoder heads"

*Status:* **CONTRADICTED BY THE DATA.** Submission-era CSV: focal `pooled_latent` = 0.658
MLE / 0.624 Pearson — the **best** focal variant, above the focal default (0.529); AR
`ar_mh_pooled_latent` = 0.763 / 0.977, statistically indistinguishable from `ar_mh`
(0.747 / 0.976). The claim rests entirely on fabricated cells.
*Rewrite:*
"latent geometry is **not** a binding axis on MIMIC-III once the decoder head is fixed:
pooled and sequential latents land within [Δ] of each other under the AR head, and under the
focal head the pooled latent is if anything slightly better. The one place geometry matters
is the small-scale synthetic benchmarks, where pooling costs [x] MLE (Table 6)."
*This is a claim reversal, not a hedge. It must be reflected in §4, the conclusion, and the
contribution list.*

**Claim (iv).**
> "the contrastive InfoNCE term is helpful for EHR generation but less so for general, smaller
> datasets, indicating a regularization-strength sweet spot"

*Status:* **partially supported, and the supporting rows are mislabelled.** The λ=0 and λ=1
rows are swapped in both EHR tables. λ=5 (`boost_contrastive` 0.650, `ar_mh_boost_contrastive`
0.778) is genuinely the best in its block, but there is no dispersion estimate to call the
λ=0/λ=1 difference "seed noise".
*Rewrite:* "λ=5 is the best setting we tried under both heads; we do not have replication
sufficient to distinguish λ=0 from λ=1 and therefore make no claim about the shape of the
λ-response."

**Claim (v) + closing.**
> "bottlenecks differ by cardinality regime … a good EHR generator is not necessarily a good
> general sequential-tabular generator. Together, these observations provide **concrete
> guidance for decoder, latent-geometry, and sampler choice in sequential-tabular and EHR
> generation**."

*Problem:* the closing sentence claims guidance for "sequential-tabular and EHR generation"
in general, from one architecture. This is the sentence uabk quotes back ("the guidance
provided are weak and the generality appears over claimed").
*Rewrite:*
"Together these observations give a **regime map** rather than a design rule: which axis binds
is a property of the data (multi-hot cardinality), and the only axis we show to transfer
across architectures is the decoder head."

### B.3 Introduction

**Claim.**
> "Despite the ubiquity and importance of sequential tabular data, there is a **scarcity of
> dedicated, general-purpose modeling frameworks**…"

*Problem:* false as stated, and 36gt explicitly calls it out alongside the missing related
work (SynTEG, DoppelGANger, Diffusion-TS).
*Rewrite:* delete the scarcity framing. Replace with:
"A number of dedicated frameworks exist (SynTEG, DoppelGANger, Diffusion-TS, TabSyn,
HALO, PromptEHR); what is scarce is a **controlled comparison** that holds the encoder,
data, and evaluation fixed while varying one design axis at a time."

**Claim (contributions ¶).**
> "First, we conduct a controlled empirical study isolating decoder head …, latent geometry …,
> and sampler … **on a fixed VAE backbone**"

*Status:* accurate and appropriately scoped — this sentence is the honest version of the
title. Promote it.

**Claim (contributions ¶).**
> "we show the latent design choice that dominates EHRs is largely irrelevant on small-scale
> sequential tabular data synthesis"

*Problem:* the small-scale runs never exercise the AR head at all. `results/seqsyntab/<small>/`
contains exactly 8 focal variants (`baseline, boost_contrastive, flow_matching, fm_pooled,
no_col_encoder, no_contrastive, no_fft, pooled_latent`) on all 8 datasets and **no `ar_mh*`
variant on any of them**; the same 8 are the only small-scale `seqsyntab` variants in the CSV.
"Irrelevant" is untested; the correct statement is "not exercised".
*Rewrite:* "…the axis that dominates on MIMIC-III is not exercised at all on the small-scale
benchmarks, whose multi-hot vocabularies are trivial; we therefore report the small-scale
grid as a *different regime* rather than as a negative result on the same axis."

**Claim (positioning ¶).**
> "setting the decoder to a single-step focal sigmoid head and the latent geometry to pooled
> per-patient **recovers a flat-latent diffusion EHR generator directly comparable to** …
> EHRDiff"

*Problem:* an unvalidated equivalence claim used to stand in for a missing baseline. EHRDiff
was never run.
*Rewrite:* "…is *structurally analogous to* the diffusion-on-binary-codes setup of EHRDiff,
though we do not claim numerical comparability: EHRDiff was not run under our harness."

### B.4 Turn the TabSyn-on-AWR inconsistency into evidence (uabk's own example)

uabk writes: *"The small-scale results (Tables 5-6) actually show that different architectures
dominate different datasets (e.g., TabSyn beats SeqSynTab on AWR), which undermines rather than
supports the claim of general guidance."*

Under the rescoped (regime-map) framing this is **confirmatory**, and the paper should say so
explicitly rather than leave it unremarked:

> **Different families win in different regimes — and that is the finding.** On the small-scale
> benchmarks no single architecture dominates: TabSyn leads MLE on AWR (0.67) and EPI (1.68),
> TimeGAN leads Shape on EPI (0.80) and Syn4 (0.80), PromptEHR leads Shape on Syn2 (0.87),
> SeqSynTab leads Shape on Libras/FM/AWR/Syn3. On MIMIC-III the ordering is different again.
> A reader looking for "use architecture X" will not find it here, and we argue that is the
> correct outcome: the operative question is *which axis binds in this regime*, and the answer
> — decoder head at high multi-hot cardinality, none of the three at low cardinality — is the
> guidance we can actually defend.

### B.5 Claims that survive unchanged

- The controlled-comparison methodology description (encoder/data/eval held fixed).
- The latent-seed diagnostic and its conclusion (bottleneck is post-encoder). Traces cleanly
  to `results/old/stale_no_fft_seeds/`.
- The small-scale cross-method comparison (Table 5, 112/112 cells trace).
- "A good EHR generator is not necessarily a good general sequential-tabular generator",
  supported by HALO's small-scale Shape range (0.28–0.78) vs its MIMIC dominance.

---
---

# APPENDIX C — Rescoping after the 2026-07-26 measurements

*Added 2026-07-26, after Parts A/B were written. Parts A and B are unchanged and remain
correct as written except where §C.4 marks a numeric correction. This appendix records three
findings that post-date them and that change the scope of claims Part B judged "supported".
Companions: `contribution.md` (the rewritten prescriptions), `novelty.md` (the positioning),
`limitations.md` (L2, L5 — both partly superseded here).*

## C.1 The one claim Part B called cleanly supported is now metric-conditional

Part B §B.2 judged abstract claim (i) — *"the decoder-head swap is the dominant axis of
variation on MIMIC-III's high-cardinality ICD-9 vocabulary"* — **supported**, calling it "the
one claim the real data carries cleanly, and the claim to lead with", on the basis of the
focal cluster (MLE 0.529–0.658, Pearson 0.427–0.649) versus the AR cluster (0.747–0.778,
0.976–0.977).

**That comparison was against a mis-decoded focal baseline and must be re-scoped.** The
published focal variants decoded a factorized sigmoid head at a hard `sigmoid > 0.5`
threshold. At $V = 6{,}558$ with 11.82 codes/visit the per-code positive rate is 0.0018, so
the MAP decode of an independent-Bernoulli head is the empty set; measured, the seven focal
variants emit 0.0–0.33 codes/visit at 72.1–100% empty visits
(`results/eval/cooccur_metrics.csv`, columns `mean_codes_syn` / `frac_empty_syn`). Re-decoding
the **identical published `no_fft` weights** by rank (`multihot_decode="topk_matched"`) gives:

| | published decode (`no_fft`) | rank decode (`fix_no_fft`) |
|---|---|---|
| codes/visit | 0.12 | 11.83 |
| empty visits | 89.3% | 0.0% |
| Prevalence Pearson | 0.591 | **0.989** |
| MLE_Synth | 0.636 | **0.783** |
| nnaar | 0.304 | **0.002** |
| co-occurrence $\phi$ | 0.558 | 0.563 |
| co-occurrence, raw | 0.248 | 0.939 |

**Rescoped claim (i).** Against a competently decoded factorized head the head axis is:

- **not** dominant on marginal fidelity or downstream utility: MLE_Synth 0.783 (fixed focal)
  vs 0.790 (`ar_mh`) vs 0.801 (HALO), i.e. a gap of **0.007**; Prevalence Pearson 0.989 vs
  0.996, a gap of **0.007**;
- **dominant, by a wide margin, on joint structure**: $\phi$ 0.563 vs 0.873–0.884 across all
  five AR variants and 0.912 for HALO, against a finite-sample ceiling of 0.941
  (`real/train_half_vs_disjoint_half`) — a gap of **0.31**, versus a spread of 0.011 for the
  geometry, sampler and $\lambda$ axes combined inside the AR block.

**Consequences for Part B.** §B.2's advice to "keep, but scope the 'dominant' to the compared
set" is no longer sufficient — the word "dominant" is false on the metrics the sentence names
(ML Accuracy and prevalence Pearson) and true only on a metric the submitted paper does not
report. The abstract cannot be edited; it must be rewritten from the joint-structure result.
Draft replacement in `novelty.md` §6.

**Consequence for `limitations.md` §L2.** L2 pre-committed two outcomes for the focal-head
competence audit ("if competently trained, the claim stands at full strength; if degenerate,
restate against the repaired head"). **The second branch is the one that occurred, and by a
mechanism L2 did not anticipate**: the focal head was not mis-*trained*, it was mis-*decoded*,
so no retraining is required and the same checkpoint supplies the repaired numbers. L2's
sentence "the more parsimonious reading is that the focal head … collapses onto a small set of
dense bags-of-codes that sit unusually close to training records" should be replaced: nnaar
0.304 → 0.002 on identical weights shows the privacy anomaly 36gt flagged was a consequence of
near-empty synthetic visits, not of memorisation.

**Consequence for Part B §B.5** ("claims that survive unchanged"): the entry *"The latent-seed
diagnostic and its conclusion (bottleneck is post-encoder). Traces cleanly to
`results/old/stale_no_fft_seeds/`"* must be qualified. Those runs are the `no_fft` **focal**
checkpoint under the 0.5-threshold decode, so the observed flat plateau is guaranteed by the
decode rule regardless of the latent. The weak conclusion (*the bottleneck is post-latent*)
survives — the decode rule is post-latent — but the strong conclusion the paper drew (*the
decoder's factorized family is the bottleneck*) does not follow from that experiment as run.
Re-running the sweep under `topk_matched` is sampling-time only; see `novelty.md` §3 for the
three-arm design that turns it into a validated protocol.

## C.2 The two-statistic regime map does not identify from the corpora we have

`review_response_plan.md` R8/N4 assumed that a within-visit dependence statistic would order
the corpora the same way the AR-advantage does, making $(V, \text{dependence})$ a
two-dimensional regime map. **Measured, it does not.** From
`results/eval/data_diagnostics.csv` (top-500 codes, Miller–Madow corrected):

| corpus | $V$ | $V_{\mathrm{eff}}$ | codes/visit | $\mathrm{TC}_{\mathrm{CL}}$ (bits) | $\mathrm{TC}_{\mathrm{norm}}$ | bits/visit @99% cov |
|---|---|---|---|---|---|---|
| MIMIC-III | 6,558 | 659 | 11.82 | 4.75 | **0.082** | 7.75 |
| MIMIC-IV | 9,155 | 743 | 9.99 | 4.99 | **0.099** | 7.99 |
| eICU | 941 | 168 | 4.04 | 4.43 | **0.165** | 4.43 |
| Synthea COVID-10k | 178 | 53 | 2.14 | 4.46 | **0.346** | 4.44 |
| 8 small-scale benchmarks | 0 | — | — | — | undefined | — |

$\mathrm{TC}_{\mathrm{norm}}$ orders the corpora **backwards** relative to where the head axis
is known to matter: the small-vocabulary corpora carry the *most concentrated* dependence.
The absolute bound (bits/visit) does order correctly, but is partly a restatement of $V$. The
two proposed axes are therefore anti-correlated across all four corpora, and **no
two-dimensional regime map is identifiable from them** — any surface fitted to these four
points is discriminating on $V$ alone.

**Three scope corrections follow.**

1. **The paper may claim the negative screen only.** $\mathrm{TC}(c) \approx 0$ certifies that
   no decoder can be the bottleneck; the converse is unsupported. `THEORY.md` §3 already
   states this asymmetry correctly and `data_diagnostic.py` emits `knee_calibrated: False` on
   every record. No text may describe a "knee", a threshold $V^\star$, or a decision rule.
2. **eICU is not a second high-cardinality corpus** ($V = 941$, 4.04 codes/visit — closer to
   Synthea than to MIMIC-III). Both f6nx (W3) and 36gt (Q4) name eICU, and
   `review_response_plan.md` R2 adopted it as "the stronger choice". **That is wrong and the
   resubmission should say so explicitly**, because correcting a reviewer's own suggestion
   with a measurement is worth more than silently substituting. **MIMIC-IV ($V = 9{,}155$) is
   the correct R2 target.** eICU remains valuable as a *low*-cardinality, non-Synthea point.
3. **The R7 ladder is the only identification instrument, its data exists, and its runs do
   not.** `data/mimic_v{32,128,512,2048}/` are built and diagnosed
   (`results/eval/data_diagnostics.csv`): $V \in \{32, 128, 512, 2048, 6558\}$ with
   $\mathrm{TC}_{\mathrm{norm}} = \{0.055, 0.075, 0.082, 0.082, 0.082\}$ — i.e. dependence
   intensity is **flat above $V = 512$** while $V$ sweeps two orders of magnitude. This
   confirms the ladder decouples the two axes as intended and is a valid identification
   design. What is missing is the models: `results/seqsyntab/` contains no `mimic_v*`
   directory, so **zero ladder runs have been executed.** Until they are, every regime-map
   sentence in the paper is PENDING on R7.

## C.3 The published head-swap comparison varies two things, and the corrected pairing changes the reference row

`limitations.md` §L5 established that every `ar_mh*` variant sets `use_fft: False` while the
seven published focal variants inherit `use_fft: True` from the `run()` default, so the
submitted focal-vs-AR contrast changed decoder head **and** the FFT encoder/decoder branch
simultaneously. Two additions from this session:

1. **The matched pair is `ar_mh` vs `no_fft` (published decode) or `ar_mh` vs `fix_no_fft`
   (corrected decode).** `baseline` must not be used as the focal reference row on the EHR
   corpora under any framing. Every effect size quoted in the abstract, §1 and §4 must be
   recomputed against `fix_no_fft`.
2. **The confound and the decode bug compound in the same direction and their magnitudes are
   now separable.** Using the corrected pairing and the corrected decode, the reported
   head-swap effect on MLE_Synth decomposes as: `baseline` 0.673 → `no_fft` 0.636 (FFT removal,
   $-0.037$ under the broken decode) → `fix_no_fft` 0.783 (decode fix, $+0.147$) → `ar_mh`
   0.790 (head swap, $+0.007$). **The head swap is 4% of the interval the submitted paper
   attributed to it on this metric.** State the decomposition; it is the honest version of
   the headline and it is more interesting than the claim it replaces.

The `fix_*` runs for the remaining focal variants (`fix_baseline`, `fix_boost_contrastive`,
`fix_flow_matching`, `fix_fm_pooled`, `fix_no_contrastive`, `fix_pooled_latent`) are on disk at
`results/seqsyntab/mimic/` with **no `metrics.json` and no CSV rows yet**. Until they are
evaluated, the focal-side geometry and sampler comparisons — which Part B §B.2 already flagged
as contradicted or fabricated for claims (ii) and (iii) — have no valid measurement at all,
broken or otherwise. They are PENDING, not withdrawn-with-evidence, and the difference matters
for how §4 is written.

## C.4 Numeric correction to Part A

Part A §A.2 and §A.5 describe MIMIC-III's multi-hot column as **"6,956-way"**. The correct
value is **$V = 6{,}558$** (`results/eval/data_diagnostics.csv`, `mimic` row; paper2's
artifacts agree). The 6,956 figure is a stale comment at `src/run_benchmark.py:296` and
`src/run_seqsyntab.py:1497`, and the submitted paper repeats it. Part A's *argument* is
unaffected — the five non-EHR runners have no multi-hot code path at any $V$ — but the number
must be corrected in both Part A quotes, in the LaTeX table caption of §A.4, and in the source
comments. Also worth reporting alongside it, since it is the more decision-relevant quantity:
$V_{\mathrm{eff}} = 659$, i.e. effective cardinality is 10% of raw cardinality
(`THEORY.md` §6, reading 2).

## C.5 Net effect on Part B's verdicts

| Part B claim | Part B verdict | Verdict after C.1–C.3 |
|---|---|---|
| (i) head swap dominant on MIMIC-III | supported; "the claim to lead with" | **metric-conditional**: 0.007 on MLE/Pearson, 0.31 on $\phi$. Lead with the $\phi$ version and report the decomposition in C.3. |
| (ii) FM > diffusion | not supported (rows never existed) | unchanged; additionally the focal-side FM rows are pre-decode-fix, so R9 must run on `fix_*` |
| (iii) sequential ≫ pooled | contradicted | unchanged; `fix_pooled_latent` unevaluated, so the corrected comparison does not yet exist |
| (iv) λ sweet spot | partially supported, rows mislabelled | unchanged; focal-side λ rows are pre-decode-fix |
| (v) regime-dependence / closing "concrete guidance" | over-claimed; rewrite as a regime map | **stronger rewrite needed**: the regime map itself is unidentifiable (C.2). Rewrite as a *negative* result plus the metric and decode contributions. |
| §B.3 "scarcity of frameworks" | delete | unchanged; replacement text in `related_work.md` §2 |
| §B.4 TabSyn-on-AWR as confirmatory | keep | **strengthened**: all 8 small-scale corpora have $V = 0$, so the head axis is undefined there by construction, not merely small |
| §B.5 latent-seed diagnostic survives unchanged | survives | **qualified** — see C.1, final paragraph |
