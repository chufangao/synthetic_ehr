# R5b / N1–N5 — Novelty positioning, stress-tested

**Target reviewers:** all three Originality:2 scores. 36gt ("Every part is taken from prior
work, and the contribution is the controlled comparison itself"), uabk ("The primary findings
are intuitive such as AR > independent prediction for high-cardinality sets" / Q2 "beyond
confirming a known inductive bias"), f6nx (Originality 2, no prose).

**Method:** the plan (`review_response_plan.md` §R5b) proposed five candidate novel objects
N1–N5. This note re-ranks them against the 2026-07-26 measurements, which post-date the plan
and invalidate its top-ranked choice. Companions: `contribution.md` (the prescriptions),
`paper1/tools/THEORY.md` (Proposition 1), `traceability_audit.md`, `scope_audit.md`.

---

## 1. Verdict on the proposed positioning

The positioning put to me was:

> The strongest surviving novel object is not the regime map (N1) but the evaluation-blindness
> result (N3) plus the decoding-competence finding — the field's standard metric suite cannot
> distinguish a joint-structure-destroying null from a good generator, AND the standard
> factorized-head baseline in this literature is typically decoded in a way that makes it look
> far worse than it is; both defects point the same direction, and correcting them relocates
> the entire AR-vs-factorized debate onto joint-structure metrics.

**Verdict: agree on the ranking, agree on the two objects, and disagree with the connective
tissue — "both defects point the same direction" is the weakest sentence in the pitch and a
reviewer will pull on it.** Three corrections, one of which materially strengthens the claim
and one of which is a live risk that must be closed before submission.

### 1.1 Agree — N3 outranks N1, decisively

N1 (the regime map) is **not merely under-powered, it is unidentifiable from the corpora we
have.** `results/eval/data_diagnostics.csv`: $\mathrm{TC}_{\mathrm{norm}}$ orders the four EHR
corpora Synthea $0.346$ > eICU $0.165$ > MIMIC-IV $0.099$ > MIMIC-III $0.082$, i.e. exactly
backwards relative to where the decoder-head axis is known to matter, while $V$ orders them
$9{,}155$ > $6{,}558$ > $941$ > $178$. The two proposed axes of the map are **anti-correlated
across every corpus we have**, so no two-statistic surface is identifiable; the conjunctive
rule currently shipped in `data_diagnostic.py` is discriminating on $V$ alone. A regime map
built on these four points would be a map with one axis, drawn as if it had two — precisely
the kind of overreach the meta-review is already penalising. N1 cannot be the headline.
It also cannot be *rescued* by R2 (a second corpus adds a point, not an axis); only R7 (one
corpus, $V$ swept, dependence held fixed) decouples them.

N3 has the opposite profile: it is fully measured today, it needs no further experiment, and
it is a statement about *the field's protocol* rather than about our model — so it survives
every objection that can be raised against our architecture, our single corpus, or our
single seed. It is also, uniquely among our results, **something a reviewer can be made to
feel**: f6nx wrote down the hypothetical ("a model that produced correct marginal rates with
scrambled code combinations would score well on both") and we built it, and it came first.

### 1.2 Agree — the decoding finding belongs in the headline, and it does specific work

It converts 36gt Q2 — the single most dangerous objection in the review set, because it
attacks the low anchor on which the headline contrast rests — from a weakness into a result,
with a closed-form mechanism (the MAP of a product of Bernoullis all below $\tfrac12$ is
$\emptyset$; at $V{=}6{,}558$ and $11.82$ codes/visit the per-code rate is $0.0018$), a
one-line fix, and a measured magnitude on identical weights ($0.12 \to 11.83$ codes/visit;
$\mathrm{MLE}_{\mathrm{Synth}}$ $0.636 \to 0.783$; nnaar $0.304 \to 0.002$). Crucially it also
**dissolves 36gt's memorisation hypothesis with data**: the anomalous nnaar was a consequence
of near-empty synthetic visits, not of memorisation, and it vanishes when the same weights are
decoded correctly.

### 1.3 Disagree — "both defects point the same direction" is wrong as stated, and the correct statement is stronger

The two defects do *not* push the same way:

- The **metric** defect makes a joint-structure-destroying null look *better* than it is
  ($\phi = 0.137$, prevalence Pearson $0.998$).
- The **decode** defect made a competent factorized head look *worse* than it is, and it did
  so **on the marginal metrics themselves** (prevalence Pearson $0.591 \to 0.989$) — not on
  joint-structure metrics.

Stated as "same direction" a reviewer will observe, correctly, that one inflates and one
deflates. The unifying claim is not about direction; it is about **what the marginal suite is
sensitive to**:

> The autoregressive-vs-factorized debate in this literature has been conducted on a metric
> axis that is (i) **blind** to the property the debate is nominally about — a null with zero
> within-visit structure scores $0.998$ prevalence Pearson and $92.5\%$ of the real-data TSTR
> ceiling — and (ii) **hypersensitive** to a decode-rule implementation detail that has nothing
> to do with architecture: the same weights move $0.591 \to 0.989$ prevalence Pearson under a
> change of thresholding rule. A marginal-controlled co-occurrence statistic fixes both at
> once. It separates the null from real generators ($\phi = 0.137$ vs $0.873$–$0.912$), and it
> is **invariant to the decode rule**: on the same checkpoint the decode fix moved raw
> co-occurrence Pearson $0.248 \to 0.939$ while $\phi$ moved $0.558 \to 0.563$, a change of
> $0.005$.

That $\phi$-invariance measurement is the keystone and it is not in the plan anywhere — it was
not anticipated. It is what makes the two defects one finding rather than two anecdotes, and
it is the empirical appearance of Proposition 1 (`THEORY.md` §2): the irreducible cost
$\mathrm{TC}(c \mid z)$ is a property of the head *family*, so a statistic that measures it
should not move when only the decode rule changes. It did not. **Lead with this.**

It also yields a concrete, checkable prescription that no prior work states: report
$\phi$, not raw co-occurrence correlation, because the raw form confounds joint structure
with code-set-size calibration by a factor larger than the entire architecture effect.

### 1.4 Live risk — the decoding finding is currently N=1, on our own code

As written, "the standard factorized-head baseline in this literature is *typically* decoded
in a way that makes it look far worse than it is" is **not supported**. We have demonstrated
it in one implementation: ours. A hostile reviewer's one-line rebuttal is "you found a bug in
your own code and called it a contribution," and at present that rebuttal is correct about the
scope of the evidence.

**Blocking work (cheap, text + code reading, no GPU):** audit the binarisation/decode rule of
the published factorized multi-hot generators and report it as a table. The specific targets:

| System | What to check | Status |
|---|---|---|
| EHRDiff | how the continuous per-code output is binarised into a code set | **PENDING** |
| medGAN / SynTEG-lineage binary-code generators | rounding rule at output | **PENDING** |
| TabDDPM / TabSyn multi-category heads | argmax vs threshold; whether a multi-hot path exists at all | **PENDING**; note `run_benchmark.MODELS` marks both `multicat: False` in our harness |
| Our own submitted focal head | `sigmoid > 0.5` | **CONFIRMED** |

Outcome rule, pre-committed: if $\ge 2$ external systems threshold at a fixed cutoff, the
claim is field-level and goes in the abstract. If none do, the claim must be narrowed to
"we identify a decode failure mode that is analytically generic to thresholded factorized
heads at low per-code rates, and demonstrate its magnitude" — still publishable (the analysis
and the magnitude are the content), but it cannot be phrased as an indictment of others'
baselines. **Do not write the strong version until this table is filled.**

### 1.5 One more object the proposed positioning omits

The **negative result on the regime map** is worth a subsection in its own right, stated as a
finding rather than buried as a failure: *the natural two-statistic screen (cardinality,
normalised within-visit dependence) does not identify from real EHR corpora, because
small-vocabulary corpora carry the most concentrated dependence* (Synthea
$\mathrm{TC}_{\mathrm{norm}} = 0.346$ vs MIMIC-III $0.082$) *while the absolute bound in bits
orders the other way* ($7.75$ vs $4.44$ bits/visit) *and is partly a restatement of $V$.
Anyone attempting this screen will hit the same wall.* Publishing the wall, with the released
diagnostic and the `calibrated: False` flag, is a small honest contribution and it inoculates
against a reviewer who says "you should have built a regime map." It costs one paragraph.

---

## 2. The five candidate objects, re-ranked

| | Object | Plan's rank | Revised rank | Status |
|---|---|---|---|---|
| **N3** | Evaluation-blindness: scrambled-marginals null beats all trained models on the standard suite | mandatory | **#1 — headline** | **Fully measured.** No further experiment. |
| **NEW** | Decode-rule finding: thresholded factorized heads MAP-decode to $\emptyset$; $\phi$ is invariant to the decode rule while marginal metrics are not | not in plan | **#2 — headline** | Measured on our system; **external-prevalence audit PENDING** (§1.4) |
| **N5** | Released tools | "cheap insurance" | **#3** | 3 tools on disk: `cooccur_metrics.py`, `scrambled_null.py`, `data_diagnostic.py` + `README.md` + `THEORY.md` |
| **N2** | Sampler-bypass as a named bottleneck-localisation protocol | mandatory | **#4** | Protocol sound; **the reported instance is confounded** (§4) |
| **N4** | Pre-training $(V,\mathrm{TC})$ diagnostic | "the differentiator" | **#5, demoted** | Negative screen only; positive direction unidentifiable (§1.1) |
| **N1** | Regime map as a fitted, validated law | "retitle around it" | **cut as headline; keep as a negative result** | Unidentifiable from 4 corpora; blocked on R7 |

---

## 3. N2 — the sampler-bypass protocol, restated (and its confound disclosed)

36gt spontaneously praised this experiment ("a strong piece of evidence that places the
bottleneck after the encoder"), so it must be promoted — and it must be shipped with its
caveat, because a reviewer who reads the config will find it otherwise.

**The protocol, stated architecture-agnostically.** For any two-stage generator with an
encoder $E$ and a latent sampler $S$: draw a latent $z_\alpha = (1-\alpha)\,S(\epsilon) +
\alpha\,E(x)$ for $\alpha \in [0,1]$, decode, and plot the evaluation metric against $\alpha$.
$\alpha{=}0$ is the deployed generator; $\alpha{=}1$ bypasses the sampler entirely and feeds
the decoder real encoder latents. A **flat** curve certifies that the binding constraint lies
*after* the latent, and that additional sampler capacity, steps, or schedule tuning cannot
move the metric. A **rising** curve upper-bounds what sampler work can buy. One sampling-time
sweep; no retraining.

**Confound in the reported instance, which we must state ourselves.** The submitted sweep
(Table~\ref{tab:seed_sweep}, `results/old/stale_no_fft_seeds/eval_no_fft_seed{25,50,75,100}/`)
was run on the `no_fft` focal checkpoint under the $0.5$-threshold decode. Under that decode
the output is near-$\emptyset$ regardless of the latent, so a flat plateau is *guaranteed*
and carries no information about the head's representational family. The weak conclusion —
"the bottleneck is post-latent" — survives, because the decode rule *is* post-latent. The
strong conclusion the paper drew — that the decoder's factorized family is the bottleneck —
does not follow from this experiment as run.

**This is recoverable and the fix upgrades the protocol.** Re-run the sweep at three settings
with known-different answers, which turns the diagnostic into a validated instrument rather
than a single anecdote:

| Arm | Expected curve | What it establishes |
|---|---|---|
| focal head, threshold decode | flat, at the floor | positive control: a *post-latent* bottleneck the protocol must detect |
| focal head, `topk_matched` decode | flat, at $\phi \approx 0.56$ | the head family, not the decode, binds — the claim the paper wants |
| AR head | flat at $\phi \approx 0.88$, or rising | negative control: if this also plateaus, the residual $0.88 \to 0.941$ gap is decoder-side too |

Cost: sampling only, no retraining. This is the cheapest item on the whole revision list and
it is what lets N2 be claimed as a *protocol* rather than a *finding about one checkpoint*.

---

## 4. N5 — released artifacts

Three tools, one directory, one README, one theory note. Named in the contributions and in the
abstract's last sentence.

| Tool | Does | Used for |
|---|---|---|
| `paper1/tools/cooccur_metrics.py` | marginal-controlled code-pair $\phi$ Pearson, set-size KL, Jaccard-to-nearest-real, with a per-row self-scramble floor | N3, Contribution 2/3 |
| `paper1/tools/scrambled_null.py` | three nulls: column permutation, label-stratified column permutation, marginal-matched Bernoulli | N3 |
| `paper1/tools/data_diagnostic.py` | $V$, $V_{\mathrm{eff}}$, Chow–Liu certified TC lower bound, $\mathrm{TC}_{\mathrm{norm}}$, bits/visit, permutation null, `--selftest` | N4 (negative screen only) |

Two properties worth stating in the paper because they are unusual and cheap to claim:
every `data_diagnostic.py` record carries `knee_calibrated: False` until R7 lands, so stale
claims are self-flagging; and `cooccur_metrics.py` reports a per-row self-scramble floor
(measured $|\phi| \le 0.006$ on every row), so a reader can see the metric's own noise level
without trusting our ceiling.

---

## 5. Recommended title

**Primary:**

> **Scrambled but Convincing: How Marginal Metrics and Miscalibrated Decoding Distort the
> Decoder-Head Debate in Synthetic EHR Generation**

Names both defects, names the debate they distort, claims no regime map, and the first two
words are the citable object. Passes the plan's smoke test (line 155): a colleague cannot
summarise this as "they compared decoder heads."

**Alternatives:**

- Conservative: *"Marginal Metrics Cannot See Joint Structure: Re-measuring Decoder Choice in
  Sequential EHR Generation"* — safer, loses the decode finding from the title.
- If the external decode audit (§1.4) comes back strong: *"Your Factorized Baseline Is Not
  Broken, Its Decoder Is: Re-measuring the Autoregressive Advantage in Synthetic EHR
  Generation"* — highest punch, **only** licensable with $\ge 2$ external confirmations.

**Do not use** the submitted title or the plan's proposed replacements: "Elucidating the
Design Space…" invites the Karras-et-al. standard the paper cannot meet (`scope_audit.md`
§B.1), and "Which Design Choice Binds?" presupposes the regime map that does not identify.

---

## 6. Recommended abstract (146 words)

> A synthetic electronic health record that preserves every per-code marginal but destroys
> every within-visit code combination scores 0.998 prevalence Pearson on MIMIC-III, the
> highest value in our table and above HALO's 0.991, and reaches 92.5% of real-data accuracy
> on the standard train-on-synthetic downstream task. We construct this scrambled-marginals
> null and show that the metric suite used throughout the synthetic-EHR literature is blind to
> the joint structure the autoregressive-versus-factorized decoder debate is nominally about.
> A second defect compounds it: a factorized multi-hot head decoded by the usual 0.5 threshold
> MAP-decodes to the empty set at 6,558 codes and 11.8 codes per visit. Re-decoding published
> weights by rank moves prevalence Pearson 0.591 to 0.989 and downstream accuracy 0.636 to
> 0.783. On a marginal-controlled co-occurrence statistic, invariant to the decode rule, the
> decoder-head gap is 0.31 rather than 0.007. We release the metrics, the null, and a
> pre-training diagnostic.

**Compliance checks (plan line 68):** the main verb of the contribution is *construct* /
*show* / *release*, not "ablate/study/compare". Every number is on disk. No claim of a regime
map, a knee, a design rule, or generality beyond MIMIC-III.

**One honesty flag to carry into the body.** "The highest value in our table" is literally
true ($0.99775$ for `null_scrambled_colperm_bylabel`) but its margin over the best trained
variant (`ar_mh_boost_contrastive`, $0.99752$) is $0.0002$ — a tie, not a win. The
non-tied comparisons are the ones to lean on in §4: the null is above HALO ($0.991$) by
$0.007$, and above **every** focal-head variant by $0.30$–$0.47$. State the tie explicitly in
the results section; do not let a reviewer discover that the "highest row" margin is
$2\times10^{-4}$.

---

## 7. What each reviewer gets, in one line

| Reviewer | Their objection | The answer this positioning gives |
|---|---|---|
| f6nx W1 / meta | "the contribution is not clearly stated … an experimental report" | Two named defects in the field's protocol, each with a measured magnitude, plus released instruments. Contribution 1–3 in `contribution.md`. |
| f6nx W2 | "a model with correct marginals and scrambled combinations would score well on both" | We built it. Prevalence Pearson $0.998$, TSTR $0.767$, $\phi = 0.137$. Your hypothetical is a measured row in our table. |
| f6nx W3 | second high-cardinality corpus | R2 → **MIMIC-IV** ($V{=}9{,}155$). We must also correct the reviewer: eICU is $V{=}941$ and is not a high-cardinality corpus. |
| uabk W1/Q1 | one architecture, no latent analysis on GAN/diffusion/AR | `scope_audit.md` §A: 6 families on small-scale, 2 on EHR, stated as a table. Both headline results are *architecture-independent* — a metric defect and a decode rule — which is the strongest available answer to "your findings are one-architecture." |
| uabk Q2 | "beyond confirming a known inductive bias" | The bias is known; what is new is that against a competently decoded baseline it is worth $0.007$ on the metrics the field reports, and $0.31$ on a metric the field does not report. The interesting object is the mismatch, not the bias. |
| uabk W3 | "unsupported by deeper theoretical insight" | Proposition 1 (`THEORY.md` §2) predicts a decode-invariant, family-level cost; the measured $\phi$ invariance ($0.558 \to 0.563$ across a decode change that moved raw co-occurrence by $0.69$) is that prediction confirmed. Theory that predicted a measurement, not scaffolding. |
| 36gt Originality | "every part is taken from prior work" | The null, the $\phi$ suite, the decode analysis, and the diagnostic are constructed here; none is borrowed. |
| 36gt Q2 | focal head memorising / broken low anchor | Confirmed broken, mechanism identified, repaired, nnaar $0.304 \to 0.002$ on identical weights. The reviewer was right and we say so. |

---

## 8. Risks to this positioning, ranked

1. **"You are publishing your own bug."** Mitigation: §1.4 external audit; lead with the
   analysis (MAP of sub-$\tfrac12$ Bernoulli product) rather than the incident; report the
   $\phi$-invariance result, which is a positive claim about the metric and does not depend on
   whose code had the bug.
2. **"The null is obvious once stated."** Mitigation: it is obvious *and no paper in this
   literature reports it*, and f6nx — an expert reviewer — raised it as a hypothetical rather
   than as a known result. Also lead with the magnitude ($0.998$, higher than HALO; $92.5\%$
   of TRTR), which is not obvious: a reasonable prior is that a scrambled null loses several
   points of TSTR accuracy, not $0.06$.
3. **"Everything is one corpus, one seed."** Unchanged. Both headline results are corpus-level
   claims about metrics, which weakens but does not remove the objection. R2 (MIMIC-IV) is the
   fix; the null and the decode analysis both port there at near-zero cost.
4. **The withdrawn claims.** Three of four submitted abstract claims are withdrawn
   (`contribution.md` §3, rows 11–14). This must be surfaced in a "Changes from the previous
   submission" note, not discovered by a reviewer who kept the old PDF.

---

# ⚠ CORRECTION (2026-07-26, post-dating this note) — §1.3's keystone is retracted

§1.3 above identifies as "the strongest thing I found" and recommends leading with:

> the decode fix moved raw co-occurrence Pearson 0.248 → 0.939 while φ moved 0.558 → 0.563.
> φ is invariant to the decode rule; raw co-occurrence is not.

**This was tested directly and it is false.** Five decodes of the *same* checkpoint at matched
density (all 11.82 codes/visit, 0% empty), varying only the decode temperature — artifacts in
`results/eval/cooccur_decode_invariance.csv`:

| τ | φ | raw co-occur | prevalence Pearson | Jaccard-NN |
|---|---|---|---|---|
| 0.0 | 0.546 | 0.841 | 0.912 | 0.499 |
| 0.1 | 0.560 | 0.864 | 0.925 | 0.479 |
| 0.2 | **0.586** | 0.907 | 0.957 | 0.410 |
| 0.35 | 0.564 | 0.941 | 0.990 | 0.285 |
| 0.5 | 0.468 | 0.932 | 0.979 | 0.203 |

φ spans 0.468–0.586 (spread 0.118) across the decode rule — *larger* than raw co-occurrence's
spread of 0.100 over the same sweep, and non-monotonic. The original 0.558 → 0.563 agreement
was a coincidence between a tuned decode and a degenerate endpoint whose own self-scramble
floor was +0.021 ± 0.148, i.e. pure noise.

**The defensible replacement claim** is about signal-to-nuisance, not invariance:

> The head effect is 0.30–0.42 on φ against 0.118 of decode-induced variation (2.5–3.5×),
> whereas on MLE_Synth the head effect is 0.007 against 0.147 of decode-induced variation
> (20× the other way). Relative to the effect being measured, φ is far more decode-robust
> than the marginal suite — which is why the comparison belongs on φ.

This still supports leading with φ. It does not support calling φ invariant, and
`contribution.md` §3 row 7 must be changed from SUPPORTED to WITHDRAWN.

Also disclose: τ=0.35 was tuned on prevalence Pearson (optimal there, 0.990), not on φ (optimal
at τ=0.2, 0.586); and Jaccard-NN is strongly decode-sensitive (0.499 at τ=0 versus a 0.332
real-vs-real baseline — which would read as copying — down to 0.203 at τ=0.5), so R4's privacy
conclusion holds for the reported decode and is not a property of the head.
