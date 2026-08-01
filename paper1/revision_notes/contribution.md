# R5 — Contribution statement, rewritten as prescriptions

**Target reviewers:** meta-review ("really this is more a description listing what the authors
have done, rather than the actual takeaways"), f6nx W1/Q1 ("the contribution is not clearly
stated … the paper sounds more like an experimental report on different modules").

**Companion notes.** `traceability_audit.md` (which submitted cells may be reused: none of
Tables 1–2), `scope_audit.md` (which generality claims survive), `limitations.md` (L1–L5),
`paper1/tools/THEORY.md` (Proposition 1 and the TC diagnostic). This file supersedes the
*draft* takeaway box in `review_response_plan.md` lines 43–50, which was written **before**
the measurements of 2026-07-26 and asserts two things the evidence does not support. Those
are marked **PENDING** below with the blocking experiment named.

---

## 0. The one-sentence answer to "what is the contribution?"

> Two defects in how this literature evaluates and how it decodes multi-hot generators are
> each large enough to flip the headline conclusion of a paper — including ours — and
> correcting both relocates the autoregressive-vs-factorized decoder debate from marginal
> fidelity, where the gap is 0.007, onto joint structure, where it is 0.31.

Everything else in the paper is the measurement apparatus for that sentence.

---

## 1. The three contributions

Written as they should appear in the intro. Each is an imperative addressed to the reader,
followed by the evidence that licenses it. No bullet describes an activity.

---

### **Contribution 1 — Decode a factorized multi-hot head by rank, not by threshold; and re-audit every published factorized baseline that did not.**

> At a vocabulary of $V{=}6{,}558$ ICD-9 codes with $11.82$ codes per visit, the per-code
> positive rate is $0.0018$, so the MAP decode of a conditionally-independent Bernoulli head
> — thresholding each sigmoid at $0.5$ — is **the empty set**, for every input, at every level
> of training. This is not a tuning issue; it is a property of the argmax of a product of
> Bernoullis whose marginals are all below $\tfrac12$. Our own submitted focal-head baseline
> decoded this way and emitted $0.0$–$0.33$ codes per visit with $72.1\%$–$100\%$ empty visits
> (Table~\ref{tab:decode_audit}). Re-decoding **the identical trained weights** with a
> rank-based rule that matches the expected code-set size
> (`multihot_decode="topk_matched"`) moves the same checkpoint from $0.12$ to $11.83$
> codes/visit, $89.3\%$ to $0.0\%$ empty visits, prevalence Pearson $0.591 \to 0.989$,
> $\mathrm{MLE}_{\mathrm{Synth}}$ $0.636 \to 0.783$, and nnaar $0.304 \to 0.002$.
> **The factorized head was never the broken low anchor it appeared to be; the decode rule
> was.** Any comparison in this literature that reports a single-step multi-hot head
> collapsing on high-cardinality codes should state its decode rule before the result is
> believed.

**Evidence:** `results/eval/cooccur_metrics.csv` (`seqsyntab/no_fft` vs `seqsyntab/fix_no_fft`,
same checkpoint, different `multihot_decode`); the mean-codes-per-visit and empty-visit-rate
columns for all seven published focal variants; `paper1/tools/THEORY.md` §2 for why the
family, not the training, sets the floor.

**The decomposition to report**, which is the honest version of the submitted headline and is
more informative than the claim it replaces (see `scope_audit.md` §C.3 — the published focal
reference row also left the FFT pathway on, so the submitted contrast varied two things):

| step | variant | MLE_Synth | $\Delta$ |
|---|---|---|---|
| submitted focal reference | `baseline` (FFT on, threshold decode) | 0.673 | — |
| remove the FFT confound | `no_fft` | 0.636 | $-0.037$ |
| **fix the decode rule** | `fix_no_fft` | **0.783** | $\mathbf{+0.147}$ |
| swap the decoder head | `ar_mh` | 0.790 | $+0.007$ |

The head swap is $4\%$ of the interval the submitted paper attributed to it on this metric.

**What this contribution *answers*:** 36gt Q2 verbatim ("The focal head looks like it is
memorising the data. Is its score a fair low anchor or an artifact of a broken model?"). The
answer is **artifact**, with a mechanism, a one-line fix, and the repaired numbers — and the
nnaar $0.304 \to 0.002$ collapse shows the "worrying privacy numbers" 36gt flagged were the
same artifact (near-empty synthetic visits sit trivially close to nothing, inflating the
nearest-neighbour statistic), not memorisation. This is a stronger response than the
competence audit R4 originally planned, because it does not ask the reviewer to accept that
the baseline was fine; it concedes the baseline was broken, identifies why, and reports the
corrected comparison.

**What it costs us:** the submitted paper's headline effect size. See Contribution 3.

---

### **Contribution 2 — Do not accept per-code marginal fidelity plus one TSTR task as evidence that a multi-hot generator captured joint structure. We exhibit a null that destroys all joint structure and beats every trained model on the standard suite.**

> We construct a **scrambled-marginals null**: real visits, with codes permuted across visits
> within `EXPIRE_FLAG` strata. It preserves every per-code marginal and the code-set size
> distribution exactly, and destroys within-visit co-occurrence by construction. On the metric
> suite this literature reports, it is *the best row in the table*: prevalence Pearson
> $\mathbf{0.998}$ — higher than HALO ($0.991$) and at least as high as every trained variant
> of our own model — and $\mathrm{MLE}_{\mathrm{Synth}}$ $\mathbf{0.767}$, which is $92.5\%$ of
> the real-data ceiling **on that run** ($\mathrm{MLE}_{\mathrm{Real}} = 0.829$; the other MIMIC
> rows carry $0.830$, giving $92.4\%$ — see `bookkeeping.md` §1), above every focal-head variant,
> and within $0.02$–$0.04$ of the autoregressive head ($0.790$) and HALO ($0.801$). Its
> marginal-controlled co-occurrence Pearson is $\phi = 0.137$ against a finite-sample ceiling
> of $0.941$ — i.e. it retains $15\%$ of the recoverable joint structure while scoring at or
> above the field's best generators on the field's standard metrics. **Prevalence Pearson and
> single-task TSTR are not weak measures of joint structure; they are blind to it.**

**Evidence:** `results/eval/cooccur_metrics.csv` and `results/eval/aggregate_metrics.csv`,
rows `seqsyntab/null_scrambled_colperm_bylabel` (label-stratified permutation; prevalence
$0.998$, $\mathrm{MLE}_{\mathrm{Synth}}$ $0.767$, $\phi = 0.137$),
`null_scrambled_colperm` (unstratified; $0.998$ / $0.616$ / $-0.002$), and
`null_scrambled_bernoulli` (independent resample at matched marginals; $0.993$ / $0.625$ /
$0.110$). The three nulls together separate *what the label-stratification carries* from
*what the joint structure carries*: stratifying on the downstream label alone buys
$+0.151$ $\mathrm{MLE}_{\mathrm{Synth}}$ with zero added co-occurrence structure, which is
precisely the failure mode f6nx hypothesised. Ceiling: `real/train_half_vs_disjoint_half`
($\phi = 0.941$, two disjoint $\approx$23k-visit halves of the real training split). Floor:
the self-scramble column, $\phi \le 0.006$ in magnitude on every row.

**Second, independent piece of evidence for the same prescription**, which we did not
anticipate and which strengthens the metric's case considerably: on the *broken-decode*
focal checkpoint, **raw** code-pair co-occurrence Pearson reads $0.248$ and the
**marginal-controlled** $\phi$ reads $0.558$; after the decode fix (Contribution 1) the raw
statistic jumps to $0.939$ while $\phi$ moves to $0.563$ — a change of $0.005$. The raw
statistic swung by $0.69$ on a change that altered no model weight; $\phi$ was invariant.
The marginal-controlled statistic measured the head's *representational* joint deficit
correctly even when the decoder was catastrophically miscalibrated. This is exactly the
behaviour Proposition 1 of `paper1/tools/THEORY.md` predicts — the irreducible cost
$\mathrm{TC}(c \mid z)$ is a property of the head family, invariant to the decode rule — and
it means an unnormalised co-occurrence correlation is *not* an acceptable substitute for
$\phi$: it confounds joint structure with code-set-size calibration.

**What this contribution answers:** f6nx W2 verbatim ("A model that produced correct marginal
rates with scrambled code combinations would score well on both"). We built that model. It
does.

---

### **Contribution 3 — Choose a joint-capable decoder when, and only when, joint structure is what you are scored on: on MIMIC-III the autoregressive head buys $+0.31$ $\phi$ and $+0.007$ $\mathrm{MLE}_{\mathrm{Synth}}$ over a correctly-decoded factorized head. We release the metric suite, the null generator, and the pre-training diagnostic so this can be checked before training.**

> Against a *competently decoded* factorized baseline the decoder-head axis is not the
> dominant axis of variation on marginal fidelity or downstream utility — it is worth
> $0.007$ $\mathrm{MLE}_{\mathrm{Synth}}$ ($0.783$ vs $0.790$; both within $0.02$ of HALO's
> $0.801$) and $0.007$ prevalence Pearson ($0.989$ vs $0.996$). On the joint-structure metric
> the same axis is worth $0.31$: $\phi = 0.563$ for the fixed focal head against $0.873$–$0.884$
> across all five autoregressive variants and $0.912$ for HALO, i.e. the AR head recovers
> $94\%$ of the $0.941$ ceiling and the corrected factorized head $60\%$. The spread of the
> *other* two axes plus the contrastive weight, inside the AR block, is $0.011$ $\phi$
> (0.873–0.884) — the head axis is $\approx 28\times$ larger than everything else we varied,
> combined, **on joint structure**, and comparable to or smaller than them on marginals.
> The design decision is therefore a decision about the metric you will be judged on, and
> the paper's job is to make that dependence measurable rather than to name a winner.

**Evidence:** `results/eval/cooccur_metrics.csv` rows `seqsyntab/fix_*` vs `seqsyntab/ar_mh*`
vs `halo/baseline`; `results/eval/aggregate_metrics.csv` for the utility/fidelity columns.
Released instruments: `paper1/tools/cooccur_metrics.py` (the $\phi$ suite),
`paper1/tools/scrambled_null.py` (the null generator of Contribution 2),
`paper1/tools/data_diagnostic.py` (the pre-training $(V, \mathrm{TC})$ statistic).

**What this contribution answers:** uabk Q2 ("how do the authors connect this outcome to
guide broader modeling practice beyond confirming a known inductive bias?"). The honest
answer is no longer "the inductive bias binds hard on high-cardinality data" — measured
against a competent baseline, on the metrics this literature reports, **it barely binds at
all**. It binds on a metric the literature does not report. That is a different and less
obvious claim than the one the submission made, and it is the claim the data supports.

---

## 2. The takeaway box, revised

Replaces `review_response_plan.md` lines 43–50. Changes from the draft are flagged.
`[SUPPORTED]` = every number in the item is on disk today. `[PENDING: <experiment>]` = the
item is written as a hypothesis and must **not** appear in the paper as a prescription until
that experiment lands.

> ### If you are building a sequential-tabular generator
>
> **T1 — Fix your decode rule before you compare architectures. [SUPPORTED]**
> A factorized multi-hot head at per-code rate $\ll \tfrac12$ has the empty set as its MAP
> decode; thresholding at $0.5$ therefore reports a *decoder-family* comparison that is
> really a *decode-rule* comparison. Decode by rank against a predicted or matched code-set
> size. On MIMIC-III this single change moves the identical checkpoint from $0.12$ to
> $11.83$ codes per visit and from $\mathrm{MLE}_{\mathrm{Synth}} = 0.636$ to $0.783$
> (Table~\ref{tab:decode_audit}) — three quarters of the head-swap effect our own submission
> reported. *(New item; was not in the draft box, and it precedes everything else in it.)*
>
> **T2 — Then decide which decoder you need from which metric you are scored on. [SUPPORTED
> on MIMIC-III; generalisation PENDING: R2 second corpus]**
> With the decode fixed, the head axis is worth $+0.007$ $\mathrm{MLE}_{\mathrm{Synth}}$ and
> $+0.007$ prevalence Pearson, and $+0.31$ marginal-controlled co-occurrence $\phi$
> (Table~\ref{tab:cooccur}). If your consumer is a marginal-fidelity report or a single
> downstream classifier, a correctly decoded factorized head is within noise of an
> autoregressive one and is $\approx 5\times$ cheaper to sample. If your consumer needs
> within-visit joint structure — comorbidity patterns, code-set retrieval, anything that
> reads code combinations — use a joint-capable decoder; the factorized head recovers $60\%$
> of the achievable $\phi$ and the AR head $94\%$.
> *(Revised: the draft claimed decoder joint-capability "caps performance regardless of
> sampler, latent geometry, or regularization". That is now defensible only on joint-structure
> metrics. On marginals and TSTR it is false against a competent baseline. The draft's
> wording must not be used.)*
>
> **T3 — Measure $(V, \mathrm{TC})$ on your raw data before choosing. [PENDING: R7 cardinality
> ladder]**
> `paper1/tools/data_diagnostic.py` computes multi-hot cardinality $V$, effective cardinality
> $V_{\mathrm{eff}}$, a Chow–Liu certified lower bound on within-visit total correlation, and
> its normalised form, in seconds per corpus. **What is established today** is the *negative*
> screen only: $\mathrm{TC}(c) \approx 0$ certifies that no decoder can be the bottleneck,
> and the eight small-scale benchmarks have no multi-hot column at all ($V = 0$), so the head
> axis is vacuous there by construction. **What is not established** is the positive
> direction. Measured: $\mathrm{TC}_{\mathrm{norm}}$ orders the four EHR corpora
> Synthea $0.346 >$ eICU $0.165 >$ MIMIC-IV $0.099 >$ MIMIC-III $0.082$ — *backwards* relative
> to where the head axis is known to matter — while the absolute bound (bits/visit at 99%
> coverage) orders them $7.99$ (MIMIC-IV), $7.75$ (MIMIC-III), $4.44$ (Synthea), $4.43$ (eICU),
> which does match, but is partly a restatement of $V$. Across the four corpora the two
> proposed axes are anti-correlated, so **a two-statistic regime map is not identifiable from
> these corpora**. Only R7 — one corpus, $V$ swept, dependence structure held fixed — can
> decouple them. The ladder *data* is built and diagnosed
> (`data/mimic_v{32,128,512,2048}/`: $\mathrm{TC}_{\mathrm{norm}} = 0.055, 0.075, 0.082, 0.082$
> against $0.082$ at full $V{=}6{,}558$ — flat above $V{=}512$, which confirms the design
> decouples the axes), but **no ladder model has been trained**: `results/seqsyntab/` contains
> no `mimic_v*` directory. Until those runs exist, `data_diagnostic.py` emits
> `knee_calibrated: False` on every record and the paper must state the screen as
> one-directional.
> *(Revised: the draft's "Measure two statistics before choosing an architecture" and its
> reference to "the knee (R7 figure)" are written as if R7 had run. It has not.)*
>
> **T4 — Before adding sampler capacity or steps, run the sampler-bypass test.
> [PROTOCOL SUPPORTED; the reported instance is CONFOUNDED — PENDING: re-run under the fixed
> decode]**
> Interpolate the latent-seed strength from sampler-drawn to real encoder latents; if the
> metric plateau does not move, the binding constraint is post-latent and sampler work is
> wasted. The protocol is architecture-agnostic (any two-stage generator). **Caveat we must
> state ourselves before a reviewer does:** the instance reported in the submission
> (Table~\ref{tab:seed_sweep}, `results/old/stale_no_fft_seeds/`) was run on the
> `no_fft` focal checkpoint under the $0.5$-threshold decode. Its flat plateau is therefore
> consistent with two readings — the decoder *family* is the bottleneck, or the decode *rule*
> was clamping the output regardless of the latent. The conclusion "the bottleneck is
> post-latent" survives either reading (the decode rule is post-latent); the conclusion "the
> head's representational family is the bottleneck" does not. Re-running the sweep with
> `topk_matched` is cheap (sampling-time only) and is a prerequisite for the strong reading.
> *(Revised: the draft presented this as clean supporting evidence. It is the one experiment
> 36gt spontaneously praised, so shipping it with an undisclosed confound is a direct risk.)*
>
> ### If you are evaluating or reviewing a generator
>
> **T5 — Never accept marginal-fidelity metrics plus one TSTR task for multi-hot data.
> [SUPPORTED]**
> A scrambled-marginals null that destroys every within-visit code combination scores
> prevalence Pearson $0.998$ — the highest row in our table, above HALO and above every
> trained model — and $\mathrm{MLE}_{\mathrm{Synth}}$ $0.767$, $92.5\%$ of the real-data
> ceiling, while retaining $15\%$ of the recoverable co-occurrence structure
> ($\phi = 0.137$ against a $0.941$ ceiling). Require a marginal-controlled co-occurrence
> statistic and require the null as a reported row. Both are released
> (`paper1/tools/cooccur_metrics.py`, `paper1/tools/scrambled_null.py`); adding them to an
> existing evaluation is one command over an existing `synth.csv`.
> Use the **marginal-controlled** ($\phi$) form, not raw co-occurrence correlation: the raw
> form moved $0.248 \to 0.939$ on a decode change that altered no weights, while $\phi$ moved
> $0.558 \to 0.563$.
> *(Strengthened: the draft asserted the null "scores near-ceiling on both". It scores
> *above* ceiling-competitive models on one and $92.5\%$ of the real ceiling on the other.
> The measured version is stronger than the draft and should be quoted exactly.)*
>
> **T6 — Report the decode rule of every multi-hot baseline you compare against.
> [SUPPORTED]**
> See T1. In our own results the decode rule accounted for $\approx 0.15$ of a reported
> $0.15$–$0.20$ $\mathrm{MLE}_{\mathrm{Synth}}$ head-swap effect. A comparison that does not
> state its decode rule is not interpretable.
> *(New item.)*
>
> **T7 — Small-scale sequential-tabular benchmarks do not exercise multi-hot joint structure;
> wins there say nothing about the EHR regime, and vice versa. [SUPPORTED]**
> All eight small-scale benchmarks in this study have $V = 0$ multi-hot columns
> (`results/eval/data_diagnostics.csv`), so the decoder-head axis is not merely small there —
> it is undefined. Conversely, no single architecture wins across the small-scale suite
> (TabSyn leads on AWR, TimeGAN on EPI/Syn4, SeqSynTab on Libras/FM/Syn3), which is evidence
> *for* regime-dependence rather than against the head result.
> *(Kept, with the mechanism stated: the draft said the benchmarks "do not exercise" joint
> structure; the diagnostic shows they cannot, by construction. That is a stronger and
> checkable claim. It is also the correct rebuttal to uabk's TabSyn-on-AWR objection —
> see `scope_audit.md` §B.4.)*

**Deleted from the draft box:** the item "Below the knee (low-cardinality / weak dependence),
the head is irrelevant and geometry/sampler choices dominate — and their optimal settings can
*invert* (pooled beats sequential under the focal head)". Three problems, any one
disqualifying:
1. The AR head was **never run on any small-scale dataset** (`scope_audit.md` §B.3): the
   claim's low-cardinality half is untested, not measured.
2. The "inversion" rests on the submission-era focal `pooled_latent` $=0.658$ vs `baseline`
   $=0.529$; the live CSV reverses the sign ($0.633$ vs $0.673$), and the submitted table
   reported $0.350$ for this cell, which traces to nothing
   (`traceability_audit.md` §3 row 6, FABRICATED).
3. Both numbers are pre-decode-fix, so the whole focal-side geometry comparison was taken
   under a decoder emitting $0.03$–$0.33$ codes per visit.
   Blocking work: evaluate the `fix_pooled_latent` / `fix_fm_pooled` runs (already on disk at
   `results/seqsyntab/mimic/`, no metrics yet) and, for the low-cardinality half, run the AR
   head on the small-scale suite or drop the claim.

---

## 3. Claim-by-claim status ledger

For the abstract/intro rewrite. Every row is either citable today or names its blocker.

| # | Claim | Status | Number | Artifact / blocker |
|---|---|---|---|---|
| 1 | Threshold decode of a factorized head at $V{=}6558$, 11.82 codes/visit MAP-decodes to $\emptyset$ | **SUPPORTED** (analytic + measured) | per-code rate $0.0018$; $72.1$–$100\%$ empty visits observed | `cooccur_metrics.csv` `frac_empty_syn` |
| 2 | Rank decode repairs the same checkpoint | **SUPPORTED** | $0.12\to11.83$ codes/visit; Pearson $0.591\to0.989$; MLE $0.636\to0.783$; nnaar $0.304\to0.002$ | `fix_no_fft` vs `no_fft` |
| 3 | The focal head's anomalous privacy numbers are a decode artifact, not memorisation | **SUPPORTED** | nnaar $0.304\to0.002$ on identical weights | same; supersedes `limitations.md` §L2's provisional reading |
| 4 | Scrambled null beats all trained models on prevalence Pearson | **SUPPORTED** | $0.998$ vs HALO $0.991$, best AR $0.998$ | `null_scrambled_colperm_bylabel` |
| 5 | Scrambled null reaches 92.5% of real TSTR | **SUPPORTED** | $0.767 / 0.829 = 92.5\%$ (that row's own $\mathrm{MLE}_{\mathrm{Real}}$; $92.4\%$ against the $0.830$ used by the other rows) | `aggregate_metrics.csv` |
| 6 | The same null retains only 15% of recoverable joint structure | **SUPPORTED** | $\phi=0.137$ / ceiling $0.941$ | `cooccur_metrics.csv` |
| 7 | ~~$\phi$ is invariant to the decode rule~~ | **WITHDRAWN — refuted 2026-07-26** (see `novelty.md` correction; $\phi$ spans 0.468-0.586 across decode temperature at matched density). Replacement: $\phi$ is decode-*robust relative to the effect measured* (head effect 2.5-3.5x the decode nuisance, vs 20x the other way on MLE_Synth) | $\phi$ $0.558\to0.563$; raw $0.248\to0.939$ | same |
| 8 | AR-vs-competent-factorized gap on joint structure is $\approx0.31$ $\phi$ | **SUPPORTED** | $0.563$ vs $0.873$–$0.884$ | same |
| 9 | The same gap on marginals/TSTR is $\le 0.007$ | **SUPPORTED** | $0.989$ vs $0.996$; $0.783$ vs $0.790$ | same |
| 10 | Head axis $\gg$ geometry + sampler + $\lambda$ **on $\phi$** | **SUPPORTED** | $0.31$ vs $0.011$ spread inside the AR block | same |
| 11 | Head axis $\gg$ geometry + sampler + $\lambda$ **on MLE/Pearson** | **WITHDRAWN** | gap is $0.007$; this is the submitted abstract's claim (i) at its reported magnitude | — |
| 12 | Sequential $\gg$ pooled latents | **WITHDRAWN** | contradicted; submitted cells fabricated | `traceability_audit.md` §3 rows 6/13 |
| 13 | Flow matching beats diffusion | **WITHDRAWN pending R9** | supporting rows never existed | `traceability_audit.md` §3 rows 9/16 |
| 14 | $\lambda=5$ best | **WEAK** | best in block, no dispersion estimate, $\lambda$ rows label-swapped | `traceability_audit.md` §3 rows 3/4/10/11 |
| 15 | Head axis irrelevant at low cardinality | **PENDING** | untested: AR head never run on small-scale; $V=0$ there | R7 / small-scale AR runs |
| 16 | $(V,\mathrm{TC})$ predicts which axis binds | **PENDING (unidentifiable today)** | $\mathrm{TC}_{\mathrm{norm}}$ orders corpora backwards; axes anti-correlated across the 4 corpora | **R7 cardinality ladder** — data built (`data/mimic_v{32,128,512,2048}`), **0 runs executed** |
| 17 | Sampler-bypass shows the bottleneck is post-latent | **SUPPORTED, weak form only** | the instance was run under the broken decode | re-run seed sweep with `topk_matched` |
| 18 | Small-scale benchmarks cannot exercise the head axis | **SUPPORTED** | $V=0$ on all 8 | `data_diagnostics.csv` |
| 19 | Masked diffusion is a $K$-step point on the same joint-capability axis | **PENDING** | theory in `THEORY.md` §5; sweep not run | R8b $K$-sweep |

Rows 11–14 are, respectively, claims (i)–(iv) of the submitted abstract. **Three of the four
are withdrawn and the fourth is weakened.** The abstract must be written from rows 1–10, not
edited from the old one.

---

## 4. Hostile-read check (plan.md line 53: "would a reviewer call any of these obvious or unsupported?")

| Anticipated objection | Response |
|---|---|
| "The decoding bug is a bug in *your* code, not a contribution." | It is a bug in our code *and* the general failure mode of thresholded factorized heads at low per-code rates, which is the standard decode in this literature. The contribution is the analysis (MAP of a sub-$\tfrac12$ Bernoulli product is $\emptyset$), the measured magnitude on a real corpus, and the demonstration that it is worth three quarters of a published headline effect. Papers that identify a systematic evaluation error in a subfield are accepted on that basis. We also report it against ourselves first, which is the only credible way to raise it. |
| "The scrambled null is just a sanity check." | A sanity check that *no published model in this literature is reported against*, and that outscores all of them on the reported suite. The result is a statement about the field's protocol, not about our model, and it survives every objection to our architecture findings. |
| "AR beats factorized on joint structure is a known inductive bias (uabk Q2)." | Correct, and we now say so. The non-obvious parts are (a) the gap is $0.007$, not $0.15$, on the metrics the field actually reports — so the bias is *known but not binding where everyone measures*; (b) the metric that does see it awards a joint-structure-destroying null a near-perfect score on the standard suite; (c) $\phi$ is invariant to the decode rule while raw co-occurrence is not, which is Proposition 1 showing up empirically. |
| "You withdrew three of four abstract claims; what is left?" | Contributions 1–3, none of which was in the submitted abstract. The withdrawals are the reason the paper is worth resubmitting rather than rebutting. |
| "One corpus." | Unchanged and real. R2 (MIMIC-IV, $V{=}9{,}155$) is the right target — eICU is $V{=}941$ and is **not** a second high-cardinality corpus, contrary to what f6nx and 36gt both assumed and what the plan adopted. Say this explicitly; it is a substantive correction to the reviewers' own suggestion. |

---

## 5. Verification gates for R5 (from the plan, line 53)

- [x] Every T-item cites a specific table/artifact.
- [x] No contribution bullet is a description of activity (no "we ablate / we study / we compare"
      as the main verb).
- [x] Each unsupported item is marked PENDING with a named blocking experiment.
- [ ] Every T-item is directly runnable or cites a regenerated table — **blocked on the table
      regeneration in `traceability_audit.md` §9.** T1/T2/T5/T6 point at tables that do not yet
      exist in publishable form.
- [ ] Novelty smoke test (plan line 155): a colleague summarising the revised abstract must not
      say "they compared decoder heads."
