# R12 — Explicit limitations upgrades

> **CORRECTION (2026-07-26, applied after the R4 focal-head fix landed).** The draft text in
> L1 below justifies the decoder-head claim with "≈ +0.2 MLE\_Synth, ≈ +0.5 Pearson … exceeds
> the total spread of all other axes combined by more than an order of magnitude". **Those
> effect sizes are measured against the degenerate focal baseline and are no longer valid.**
> Against a competently-decoded focal head the gap on those metrics is +0.007 MLE\_Synth and
> +0.007 prevalence Pearson. The decoder-head claim survives only on the joint-structure
> metric (co-occurrence φ 0.563 vs 0.884, ceiling 0.941). Every effect size in this file must
> be re-derived from the wave-1 `fix_*` results before any of it is pasted into the paper.

36gt's request: *"I'd ask only that the additivity-assumption caveat and the focal head
degeneracy be promoted from implicit to explicit, since both bear on the headline claim."*

The submitted §A Limitations covers only the *philosophical* limitations of synthetic EHR
(privacy–utility frontier, surrogate metrics, temporal staleness, modality coverage,
consent) plus the α-precision/β-recall featurization complaint. **None of the three
methodological limitations below appear anywhere.** They belong in a new
`\subsection{Methodological scope}` placed *first* in the limitations appendix, and each
needs a one-line pointer from the main text.

---

## L1 — The additivity / one-at-a-time assumption (36gt Q1)

**What the paper currently says (main text, variant-naming ¶, verbatim):**
> "Each non-Default row in Table 1 changes a *single* attribute from Default … We ablate one
> axis at a time from the default to attribute each axis's contribution **under the
> additivity assumption**."

That is the entire treatment: an unexplained clause with no caveat, no test, and no
consequence drawn. Meanwhile §4 asserts an interaction in the same breath — "The contrastive
boost provides a clear gain *only* when paired with the AR head", "the FM advantage is only
readable once the decoder no longer caps performance" — which is precisely the situation in
which one-at-a-time attribution is invalid.

**Additional facts that must be disclosed:**

- The design is a one-at-a-time star, not a factorial. Of the $2\times2\times3 = 12$
  head × geometry × λ cells per sampler ($24$ total per corpus), **10** were run per corpus
  (the 5 focal + 5 AR variants in `run_benchmark.MODELS`, plus `fm_pooled` on the focal side).
  The submitted table nonetheless presents a 7-row × 2-head grid as if the factorial were
  complete; three of those rows correspond to configurations that were never run
  (`ar_mh_fm_pooled`, `ar_mh_fm_boost_contrastive`, `fm_boost_contrastive` — see
  `traceability_audit.md`).
- The paper's own §4 states "The AR×FM×pooled cell of the sampler–geometry grid was not run",
  contradicting its own Table 1.

**Draft text:**

> **Additivity is assumed, not tested — and the paper reports evidence against it.** Our
> design varies one axis at a time from a single Default configuration, which identifies main
> effects only under an additivity assumption. Three of our own observations violate it: the
> InfoNCE boost helps materially under the AR head and marginally under the focal head; the
> flow-matching edge is measurable only once the decoder is no longer the binding constraint;
> and the sign of the latent-geometry effect differs between heads. Where main effects and
> interactions are confounded in this way, one-at-a-time attribution is not safe, and the
> per-axis "contributions" we report should be read as *conditional on the Default setting of
> the other two axes*. The only claim we make that does not depend on additivity is the
> decoder-head claim, because it is the axis whose effect (≈ +0.2 MLE\_Synth, ≈ +0.5 Pearson)
> exceeds the total spread of all other axes combined by more than an order of magnitude.
> §[R3] reports the completed $2\times2\times3$ factorial with an ANOVA decomposition; until
> then, the [k] untested cells of the grid are listed in Table [X] and no number is reported
> for them.

**Superseded by R3** (the full factorial). Once R3 lands, replace the above with a pointer to
the factorial and keep only the "the submitted version assumed additivity" sentence.

---

## L2 — Focal-head competence: is it a fair low anchor? (36gt Q2)

**Reviewer's exact objection:**
> "The focal head baseline shows worrying privacy numbers that suggest it is memorising the
> training data, so its scores may come from a broken model rather than a fair low anchor,
> which weakens the central comparison."

**The reviewer is reading a real signal.** Submission-era MIMIC `nnaar` for the focal-head
variants is 0.30–0.38 (live CSV: 0.245–0.499) against 0.002–0.003 for every AR-head variant
and 0.003 for HALO — a **two-orders-of-magnitude** gap on the memorisation metric. The paper's
§4 reads this as a *virtue of the AR head* ("The AR head fixes privacy as well as utility"),
which is exactly backwards as an argument: a baseline that both under-performs on utility and
memorises heavily is more likely mis-trained than informative.

**Further evidence the focal-head block is not uniformly healthy:**

- `results/eval/seqsyntab/mimic/no_contrastive/metrics.json` in the current sweep records
  `MLE_Synth = 0.000`, `Prevalence_Pearson = 0.000`, `nnaar = 0.000` — a **collapsed run**
  that is silently present as a row in the live CSV. Any table regenerated from that CSV
  today would report zeros. This is a live, unflagged failure.
- Focal-head MIMIC runs use `multihot_loss_weight = 5.0` (the `run()` default) while every
  AR-head run uses `1.0`. The paper explains the AR retune ("CE ≈106/visit vs focal ≈70/visit")
  but never asks whether 5.0 is the right weight *for the focal head at V ≈ 7000* — i.e. the
  loss weighting was tuned for one arm of the comparison and inherited by the other.
- No focal-head learning curves, reconstruction losses, or convergence checks exist on disk.

**Draft text:**

> **The focal-head baseline is under-audited, and its privacy numbers are a warning sign.**
> Focal-head variants on MIMIC-III show $|\text{nnaar}|$ two orders of magnitude above every
> AR-head variant and above both external baselines. We originally read this as the AR head
> improving privacy; the more parsimonious reading is that the focal head, unable to represent
> within-visit code co-occurrence at $V\approx7000$, collapses onto a small set of dense
> bags-of-codes that sit unusually close to training records. Under that reading the focal
> head is a *degenerate* anchor rather than a *competent low* anchor, and the size of the
> head-swap effect is inflated. We also note that the multi-hot loss weight was retuned for
> the AR head ($5.0 \to 1.0$) but not re-examined for the focal head, so the two arms are not
> equally tuned. §[R4] reports the competence audit — reconstruction loss curves, held-out
> multi-hot F1, and a loss-weight sweep for the focal head — and we treat the magnitude (not
> the sign) of the head-swap effect as provisional until that audit is complete.

**Answered by R4** (the focal-head competence audit). Two possible outcomes must be
pre-committed: if the focal head is competently trained, the claim stands at full strength;
if it is degenerate, the headline effect size must be restated against the *repaired* focal
head, and the privacy story must be rewritten as "the focal head's privacy numbers reflect
mode collapse, not a property of single-step heads in general."

---

## L3 — Single-architecture scope for the geometry and sampler axes

**The fact:** all three axes are varied inside one pipeline (SeqSynTab). Two of the three
axes are *definitionally* internal to two-stage latent pipelines:

- **Latent geometry** (per-timestep sequential vs. pooled per-patient) presupposes a latent
  space. A GAN, an end-to-end diffusion model over multi-hot codes, and an AR transformer over
  codes have no such knob.
- **Sampler** (EDM diffusion vs. CFM) presupposes a continuous latent to sample in.
- **Decoder head** (factorized single-step vs. autoregressive over codes) is the one axis that
  is architecture-agnostic: it is a property of *any* generator that must emit a set of codes
  per visit, and it is instantiated in HALO (AR), PromptEHR (AR-over-tokens), and — at the
  other pole — in EHRDiff-style binary-matrix diffusion (factorized).

Compounding this: on the two EHR corpora the harness compares **two architecture families**
(AR transformer, two-stage latent), because the other five runners are excluded in code
(`run_benchmark.MODELS` `excludes` + `multicat: False`). See `scope_audit.md` §A.

**Draft text:**

> **Two of our three axes exist only inside two-stage latent pipelines.** Latent geometry and
> sampler choice are not design decisions that a GAN, an end-to-end diffusion model, or an
> AR-over-codes transformer faces; they are internal to the latent-pipeline family, and we
> demonstrate them in a single member of that family. We therefore make no claim that our
> geometry or sampler findings transfer to other architectures — indeed we expect them not to,
> since they are statements about *where in a two-stage pipeline capacity should be spent*.
> The decoder-head axis is different in kind: it is a property of any generator that emits a
> per-visit code set, and it is the only axis for which we attempt a transfer test
> (§[R6], where the head swap is applied to [second architecture]). Readers should take the
> paper's guidance as: *decoder head transfers; geometry and sampler are latent-pipeline-local
> and, in our data, second-order.*

**Supported by R6** (transplanting the head axis into a second architecture). Until R6 lands,
the "elucidating the design space" framing in the title and abstract must be replaced —
see `scope_audit.md` Part B.

---

## L4 — Additional limitations that must be added (not in 36gt's list, but disqualifying if omitted)

These follow directly from the audits and are non-negotiable for a resubmission:

1. **Single seed.** Every run in the paper uses `random_state=0`; there is no replication.
   The submitted error bars were placeholder random numbers and the reproducibility-checklist
   claim of "n ≥ 3 seeds" was incorrect. State plainly what dispersion, if any, the
   resubmission reports. (`traceability_audit.md` §8.)
2. **Baseline training budgets are not matched.** HALO on MIMIC ran 2 epochs / 3.1 h;
   PromptEHR ran 0.2 h; SeqSynTab AR variants ran 7.9–10.4 h. Any comparison to the baselines
   is a comparison at unequal compute. (`r10_parity.md` §1.2.)
3. **Both EHR baselines are reimplementations**, only one of which was disclosed, and
   PromptEHR was trained from scratch without the pretrained BART weights its method
   depends on. (`r10_parity.md` §1.1.)
4. **A single, easy, patient-constant downstream label.** `MLE_Synth` on MIMIC is
   in-hospital mortality (`EXPIRE_FLAG`) with a 1-layer/32-unit LSTM, and Synthea has no
   label at all, so the cross-regime claim rests on prevalence and privacy only.
   (`r10_parity.md` §2.1.)
5. **Incomplete grid.** [k] of the 24 head × geometry × sampler × λ cells per corpus were
   never run; the submitted table presented three of them as if they had been.
6. **`no_contrastive` on MIMIC is a collapsed run** in the current results
   (`MLE_Synth = Pearson = 0.000`) and must be re-run or excluded with an explicit note before
   any table is regenerated.
7. **The focal→AR comparison is confounded by the FFT pathway** — see L5.

---

## L5 — The headline focal→AR comparison changes two things, not one

**The paper states (§2, verbatim):**
> "The encoder backbone is shared across all regimes with one exception: an optional FFT
> pathway is active for the small-scale sequential tabular benchmarks and **disabled for the
> MIMIC-III and Synthea-COVID-10k EHR experiments**."

**This is false of the focal-head runs.** From `results/seqsyntab/{mimic,synthea_covid_10k}/*/config.json`:

| variant | `use_fft` in kwargs | effective |
|---|---|---|
| `baseline`, `boost_contrastive`, `flow_matching`, `fm_pooled`, `no_col_encoder`, `no_contrastive`, `pooled_latent` | *absent* | **True** (`run()` default) |
| `no_fft` | `False` | False |
| `ar_mh`, `ar_mh_no_contrastive`, `ar_mh_boost_contrastive`, `ar_mh_pooled_latent`, `ar_mh_fm` | `False` | **False** |

`run_seqsyntab.py:1033` gates it as `self.use_fft = use_fft and d_numerical > 0`; MIMIC has
`num_cols = ["age"]`, so `d_numerical = 1` and the pathway is genuinely **active** in all seven
focal-head EHR runs. Every `ar_mh*` variant in `run_benchmark.MODELS` sets `use_fft: False`.

Consequence: the paper's central comparison — focal-head block vs AR-head block on MIMIC —
varies **decoder head *and* the presence of the FFT encoder/decoder branch simultaneously**.
It is not the single-axis swap the paper describes, and the §2 methodological statement is
contradicted by the runs.

Mitigating evidence, which should be reported rather than relied on silently: the `no_fft`
variant (focal head, FFT disabled) is on disk and its submission-era numbers place it at the
**top** of the focal cluster (MLE 0.644, Pearson 0.669 per
`results/old/stale_no_fft_seeds/`), i.e. removing FFT *helps* the focal head slightly. So the
confound works **against** the focal arm in the reported table, and correcting it would
*shrink* the head-swap effect by roughly the focal `baseline`→`no_fft` gap
(+0.115 MLE, +0.242 Pearson) — a non-trivial fraction of the headline delta.

**Required fix:** make `no_fft` (not `baseline`) the focal-head reference row on the EHR
corpora, or re-run the focal variants with `use_fft=False`, and correct the §2 sentence.
Either way the head-swap effect size in the abstract must be recomputed.
