# Paper 1 — pivot plan

*2026-08-05, audited and cut 2026-08-05. Supersedes the emptied draft (whose takeaway box is
replaced by `revision_notes/contribution.md` §2). Companions: `revision_notes/contribution.md`
(prescriptions + claim ledger), `revision_notes/novelty.md` (N1–N5 + the 2026-07-26 retraction),
`revision_notes/scope_audit.md`, `revision_notes/traceability_audit.md`, `tools/THEORY.md`
(Prop. 1; §5 the K-spectrum).*

> **Backbone decision, 2026-08-05 (supersedes every "on our own backbone" reference below).**
> The two-stage SeqSynTab VAE (`src/run_seqsyntab.py`) is **dropped**. Paper 1 is measured on a
> fresh minimal any-order transformer in `paper1/code/`: a causal transformer over the patient's
> visit stream supplying the context, and an any-order masked head over the within-visit code
> set carrying the K axis. It reuses paper 2's *token layout and preprocessing* so the corpora
> are encoded identically, but has **separate weights and a separate training script** — the two
> papers share an encoding, not a checkpoint.
>
> Consequence that propagates everywhere: **there is no latent $z$.** The conditioning variable
> is the patient history, so every $\mathrm{TC}(c\mid z)$ in `THEORY.md` and below becomes
> $\mathrm{TC}(c_t \mid c_{<t})$ — the within-visit code dependence *not already explained by the
> patient's own history*. This is a strict improvement: it dissolves Risk 4 (latent capacity as a
> rival explanation), retires the §0 scope note that was the plan's own stated review liability,
> and turns E1.5's intercept into a clinically meaningful number rather than an artifact of a
> bottleneck we chose. It costs the continuity of every φ band on disk (§1), which is why
> **E0.7 (re-anchoring) is new and blocking**.

---

## 0. The central framing

> **Joint structure is bought in refinement steps, not in decoder parameters — and the data
> tells you in advance how many steps you need.**

Everything in the paper is one clause. Each clause is one experiment with a falsifier. **The
word "decoder" is load-bearing** — see the scope note below; the earlier phrasing ("cannot buy
with parameters") is not what Prop. 1 says and must not be used.

| Clause | Licensed by | Falsified if |
|---|---|---|
| *bought in refinement steps* | `THEORY.md` Eq. 6: a masked-diffusion step factorizes *within* the step, so **K=1 is the sigmoid head and K=m is autoregressive**; the K-sweep must traverse φ 0.563 → the AR band 0.873–0.884 on one backbone | non-monotone in K, or the endpoints miss the plateau/band → report the spectrum, drop the rate law |
| *not in decoder parameters* | Prop. 1: at a fixed context the factorized head's cost is an **equality** (TC(c_t\|c_<t)), so code-head width cannot recover it | the deficit falls with **code-head** width beyond the nuisance band → Prop. 1 is empirically wrong, and the paper has no spine |
| *the data tells you in advance* | K_min = ⌈TC/ε⌉ (Eq. 9) with **ε calibrated on MIMIC-III and the prediction tested held-out on eICU and Synthea** | the held-out K_min misses → demote to a fitted description ("how many you *needed*"), which is a weaker paper but still a paper |

**Scope note that must survive into the paper** (rewritten for the no-VAE backbone).
TC(c_t | c_<t) is a property of the head family *at a given context*. A richer context shrinks
it — in the limit where the history determines the visit, a factorized head is exact. The honest
claim is therefore: **decoder** capacity cannot buy within-visit joint structure; *context*
capacity can, and steps can, and E1.5 measures the exchange rate (what fraction of the corpus's
TC the patient's own history already absorbs).

The no-VAE backbone makes this note far easier to defend than the latent version did. The
context is now an observable — previous visits — not a learned bottleneck whose width we chose,
so "a richer context would shrink it" is a statement about *how much history you condition on*,
which is itself measurable (sweep the history window; report it). A capacity sweep that widens
the **history encoder** is still not a test of Prop. 1; the **code-head-only** sweep is (§4.7).
Conflating the two remains the fastest way to lose this paper in review.

**Deliberately omitted from the sentence.** The evaluation finding (φ, the null) is its
*precondition*, not part of it — none of this is visible on prevalence Pearson or TSTR, which is
why the instrument gets a methods section and not the headline. And nothing about regimes or
design spaces, which is what sank the submitted framing.

Title = the first two clauses: ***Joint Structure Is Bought in Steps, Not Parameters***.

**Floor result** (what ships even if the rate law is messy): the axis identity itself — K=1 ≡
factorized and K=m ≡ AR, measured on one backbone with one set of weights — plus the intercept
test and the instrument. That is a paper. The rate law is the upgrade, not the foundation.

---

## 1. Where we stand

**Every number in this section was measured on the dropped SeqSynTab VAE backbone.** Under the
2026-08-05 decision they are no longer *our* numbers — they are cross-backbone reference bands
carrying exactly the parity caveat §4.1 was written to retire. They keep three uses: (a) the
decode-rule finding is a fact about a *decoding rule*, not a backbone, and survives intact as
methods hygiene; (b) the scrambled null is a property of the *metric*, and survives intact;
(c) the φ bands are demoted to an appendix comparison until **E0.7** re-establishes them
natively. Nothing in Tiers 1–3 may cite a band from this table as its own anchor.

**Measured on the retired VAE backbone** (all in `revision_notes/`, all on disk):

| Object | Number |
|---|---|
| Threshold decode MAP-decodes to ∅ at V=6,558, m=11.82 (per-code rate 0.0018) | 72–100% empty visits |
| Rank decode repairs the *same* checkpoint | MLE 0.636→0.783, Pearson 0.591→0.989, nnaar 0.304→0.002 |
| Scrambled-marginals null vs the reported suite | Pearson **0.998** (above HALO 0.991), MLE 0.767 (92.5% of real), φ **0.137** |
| Head axis vs a *competent* factorized baseline, on the reported suite | **+0.007** MLE, **+0.007** Pearson |
| Head axis on marginal-controlled co-occurrence φ | **+0.31** (0.563 → 0.873–0.884; HALO **0.912**; real-vs-real ceiling 0.941) |
| Spread of sampler + geometry + λ *inside* the AR block, on φ | 0.011 |
| φ is **not** decode-invariant (retracted 2026-07-26) | φ spans 0.468–0.586 across decode τ |
| (V, TC_norm) regime map across 4 corpora | axes anti-correlated → **unidentifiable** |

Withdrawn: three of four submitted abstract claims (head dominates on MLE/Pearson; sequential ≫
pooled; FM > diffusion); the fourth (λ=5) weakened past usefulness and is dropped from the story.

---

## 2. The decision

**Do:** the refinement-step law on our own backbone (§4), with the K-step decoder it implies as
the constructive payoff, the φ-suite + scrambled null demoted to the instrument section, and the
decode-rule finding kept as the methods hygiene that licenses a competent low anchor (and
delivers the self-correction 36gt asked for). **That reordering is the pivot: the corrections
become the reason the measurement is trustworthy instead of being the result.**

**Rejected, and why:** the post-hoc retrofit of frozen external checkpoints — highest-variance
item available, judged against HALO's φ = 0.912 rather than our own baseline, and it doubles the
implementation surface for a claim the law does not need. The regime map as a headline —
unidentifiable from every corpus we have or can get (`novelty.md` §1.1); the cardinality ladder
survives only as one identification figure inside the law. A pure re-scoring/reality-check paper
— still a negation, and running five external systems multiplies the parity exposure 36gt
already flagged.

**Also rejected, 2026-08-05: the SeqSynTab VAE itself.** Its two-stage latent-diffusion structure
bought nothing the K axis needs and cost a great deal it does not want — a learned bottleneck
standing between the data and the head, which is precisely the rival explanation Risk 4 names.
Replacement and its consequences are in the box at the top of this file.

Costs: the 7.5–10.4 h/GPU figure in `results/seqsyntab/mimic/*/status.json` is a **VAE** number
and no longer applies. The new backbone is smaller (no second-stage diffusion, no FFT branch, no
contrastive term) and must be **re-timed on a single MIMIC run before any wave is launched** —
that timing is a deliverable of E0.1, not an assumption. Hardware: **8× RTX A6000 (48 GB)**, of
which **GPU 2 is occupied by another user** (`optuna_.py`, running 63 d); plan on **7 usable
GPUs**, not the 4 assumed throughout the previous draft.

Generality claim to make, and its exact limit: **one axis measured on one backbone**, with HALO
and PromptEHR as external anchors at the K=m end. Not "three architectures" — the any-order head
*emulates* the endpoints; it does not test someone else's implementation of them.

### 2.1 Positioning — what is ours and what is already ARDM's

This is the most under-defended part of the plan and the likeliest source of a reject. The
**axis is not new.** It is standard equipment in the discrete-diffusion literature, and a
reviewer from that community will know it cold:

| Prior work | What it already established |
|---|---|
| NADE / DeepNADE (Uria et al.); XLNet (2019) | order-agnostic / permutation AR training — one network, many orders |
| **ARDM** (Hoogeboom et al., ICLR'22) | order-agnostic ARDMs **and "parallelized ARDMs"** that decode in K < m steps, with the cost of parallelism derived and a DP schedule minimizing it |
| D3PM (2021), SEDD, **MDLM** (Sahoo et al.), MD4 | absorbing-state masked diffusion; MDLM/MD4's ELBO **is** an order-averaged any-order AR likelihood |
| **BD3-LM** (Arriola et al., ICLR'25) | "block diffusion" explicitly interpolating AR ↔ diffusion by block size — our K axis, reparameterized |
| Gu et al. (ICLR'18), NAT-MT | the "multimodality problem": a conditionally-independent decoder cannot represent a multi-modal joint output |

So the sentence *"K=1 is factorized and K=m is autoregressive, and quality rises in between"* is
**not a contribution**, and claiming it as one is how this paper dies. Concede it in related
work, in our own voice, before a reviewer does.

What is actually ours, in descending order of defensibility:

1. **K_min predicted from a pre-training data statistic** (clause 3; K_min = ⌈TC/ε⌉). Nobody sets
   the step budget *before training* from TC measured on the corpus. This is the paper. It is
   also the fragile clause — E3.2 + E1.2 + E4.3 are load-bearing and must not be softened.
2. **The intercept as an equality.** ARDM bounds the parallelism cost; Prop. 1 *names* it —
   G(1) = TC(c_t|c_<t) exactly, testable with no free parameters (E1.5).
   ⚠️ **Priority is unverified.** The identity "a fully factorized decoder pays the output total
   correlation" is exactly the kind of result the NAT / knowledge-distillation literature may
   already contain (Zhou et al. 2020 on multimodality and distillation is the first place to
   look). **Action: a literature pass before the intro is drafted** — new checklist item E5.6.
   If it exists, we cite it and the contribution becomes the *measurement*, not the identity.
3. **The set structure.** EHR visits are unordered *sets* with m ≈ 2–12, so order-averaging is
   principled rather than a workaround, and — unlike text — the axis is traversable **all the way
   to K = m**. You cannot reach the AR endpoint on a 1024-token sequence. This is why the corpus
   choice is load-bearing rather than incidental, and it is the cleanest answer to "why not just
   run BD3-LM?"

---

## 3. "Why not always autoregress?" — the section the paper must contain

First question any reviewer asks. The four regimes answer it and demonstrate the budget rule
better than any table of ours.

| Corpus | m | TC bits/visit | K_min at ε=1 | Prescription | Status |
|---|---|---|---|---|---|
| eICU | 4.04 | 4.43 | 4 = m | **yes, fully AR** | prediction — **tested by E4.3** |
| MIMIC-III | 11.82 | 7.75 | 8 | partial refinement | ε calibrated here |
| MIMIC-IV | 9.99 | 7.99 | 8 | partial refinement | prediction, optional |
| Synthea | 2.14 | 4.44 | 1 | don't bother | prediction — **tested by E1.2** |
| 8 small-scale | — | V = 0 | — | undefined by construction | settled |

Caution on the Synthea row: the submitted tables show the AR head giving a small but consistent
gain there *on marginals*. "Don't bother" is a claim about **φ**, and must be stated on φ or it
will be read as contradicted by our own prior table.

Five reasons AR is not a free default: (i) against a competently decoded factorized head the AR
advantage on the metrics most consumers use is **0.007** — you pay multiples of decode cost for
less than seed noise unless something downstream reads code *combinations*; (ii) AR imposes an
order on an unordered set — the E0.7 anchor arm canonicalizes by sorting, and **our K=m arm does
not have to**, which is the cleanest demonstration of the point — buying exposure bias and a
documented tail pathology, since truncated/low-temperature AR decoders **under-emit** the rare
tail (paper 2 measures this) while masked decoding is order-agnostic; (iii) AR conditions on
prefixes only, so partial-visit infilling and code-conditioned generation are out of reach;
(iv) AR does not reach the ceiling anyway (0.873–0.884 vs 0.941 on the retired backbone; re-measure
natively in E0.7), so the step axis saturates and the residual is **history-encoder-side**;
(v) cost scales with m, which matters at full problem lists and whole-patient generation even if
it is cheap at m ≈ 2–12.

**Framing consequence.** The payload is *not* "AR is too expensive" — thin at m ≈ 2–12, and a
reviewer will say so. It is: **the step axis is the only one that pays, so stop spending on the
axes this literature (our own submission included) ablates** — decoder capacity, sampler, latent
geometry, contrastive weight, whose combined spread inside the AR block is 0.011 φ against the
head axis's 0.31.

**Attribution of that 0.011, post-pivot.** It was measured on the retired VAE backbone, and two
of the four axes it covers (latent geometry, contrastive weight) *do not exist* in the new
model — which is itself part of the argument, since we dropped them for exactly this reason. So
state it as what it is: **"on a backbone that had all four axes, their combined spread was 0.011
φ; we removed two of them and measure the third (decoder capacity) natively in Tier 2."** Do not
present it as a measurement on the new backbone. E5.2 exists only to make this sentence honest.

---

## 4. How to measure it (two-tier design)

### 4.0 The backbone (new — replaces the SeqSynTab VAE)

`paper1/code/`, three parts, ~350 lines, no latent variable anywhere:

1. **Visit embedder** — a visit is (discretized numerics, categoricals, code *set*). The code set
   enters as a permutation-invariant bag of code embeddings, so nothing about visit encoding
   presumes an order.
2. **History encoder** — a strictly causal transformer over visit vectors. The context for visit
   *t* is `h_t = f(visit_1 … visit_{t−1})`, plus visit *t*'s own numerics/categoricals, which are
   emitted first by their own heads. The within-visit factorization is fixed:
   `p(visit_t) = p(num, cat | h_t) · p(codes | num, cat, h_t)`. **The K axis touches only the
   second factor**, which is what makes G(K) a clean measurement of within-visit joint structure.
3. **Any-order code head** — given the context and a revealed subset R of the visit's codes,
   emits a single categorical `q(· | R, ctx)` over the V codes. Permutation-invariant in R (one
   MASK query slot, no positional encodings on revealed slots), so R enters as a *set*.

Why this shape and not paper 2's flat token stream: masking a flat stream mixes within-visit code
dependence together with cross-visit and code-vs-covariate dependence, and G(K) would then be a
blend of all three. Separating history (fixed, causal) from the code set (the K axis) is the
whole reason the measurement is interpretable.

**Per-visit code count.** m is emitted by its own head, K-independent, so **every K arm is density
matched by construction** — this discharges the §4.6 density-matching control at the architecture
level rather than as a post-hoc correction, and removes the "injected count distribution" caveat
that `topk_matched` carried on the VAE backbone.

### 4.1 Train once, sweep at evaluation time

An **any-order masked head trained with random masking contains the whole axis**: at K=1 it *is*
the factorized head, at K=m it *is* autoregressive. One checkpoint per corpus gives both
endpoints and everything between with identical weights, context, and eval — retiring the parity
caveat now attached to paper 2's checkpoint (`scripts/make_ksweep_fig.py` docstring). ~3
training runs, not ~30.

The one thing this buys that the retired backbone could not: **decode is a single rule across the
whole axis.** At each step, take the current predictive distribution, exclude already-emitted
codes, and draw the block by Gumbel-top-b (= sampling without replacement). At K=1 with b=m that
*is* the count-matched factorized decode; at K=m it is ordinary sequential sampling. No arm gets
a different decoding rule, which is what made the 0.118 φ nuisance band unavoidable before.

### 4.2 Estimate the deficit in nats on held-out data, not in φ on samples

Teacher-force it: condition on the real patient's history (and the real visit's covariates),
apply a K-block schedule to the real visit's code set, sum the per-step conditional NLL of the
*real* codes, and take `G(K) = E[NLL_K] − E[NLL_m]` under the same weights.

- Batched forward passes only — no synthesis, no sampler, no eval harness.
- **Free of the decode rule**, whose nuisance band (0.118 φ) is currently comparable to the
  effect being measured.
- Error bars from per-visit variance over tens of thousands of held-out visits, not 3 seeds.
- It is the quantity the theory predicts, so Eq. 8 is tested rather than proxied.
- State the scope plainly: order-averaged NLL at K=m is an upper bound on the joint NLL, so G(K)
  is the *schedule* cost this model pays — not the true TC(c_t|c_<t).

**Two implementation facts that make this cheap, and both belong in the methods section.**

*The set/sequence constant cancels.* Scoring an unordered set through an ordered chain rule
carries a −log(m!) term. It is identical for every K at fixed m, so it **cancels in
G(K) = NLL_K − NLL_m** and never has to be estimated. Report this; a careful reader will check.

*Every K is free once one order is scored.* For a fixed random order σ, the block boundaries of
**every** K land on prefixes of the *same* nested chain R_0 ⊂ R_1 ⊂ … ⊂ R_{m−1}. So computing the
m × m matrix `L[t, j] = log q(c_σ(j) | R_t, ctx)` once per (visit, order) yields every K on the
grid by re-summation:

```
NLL_K = − Σ_k Σ_{j ∈ block k} L[start_k, j],    start_k = Σ_{k'<k} b_{k'}
```

This is not merely an optimization: it makes the pairing in §4.3 **exact by construction** rather
than approximate. Same visit, same context, same order, same weights across all K — the only
thing that varies is which prefix each code is charged against.

**Then confirm on φ at three K only** (1, K_min, m): cheap dense estimator for the shape,
expensive metric for external validity.

### 4.3 Estimator design

| Choice | Why |
|---|---|
| Paired / common random numbers (same visits, z, order seeds across K) | the deficit is a within-visit difference; pairing removes most variance |
| Average over several random unmask orders per visit (antithetic/stratified) | G(K) in the theory is order-averaged |
| **Stratify by set size m**, fit within strata | the prediction is `(m/K−1)/(m−1)`, not `1/K`; MIMIC's m spans ~1–39 and pooling biases α. The budget rule must likewise be stated over the m-distribution, not the mean |
| Geometric K, more replicates at small K | that is where the curvature is and where 1/K separates from the alternatives |
| Report random *and* confidence-ordered schedules | their gap is a robustness row, not a second headline |

### 4.4 Fit the right thing — and get the intercept for free

Fit `G(K)/G(1)` against `(m/K−1)/(m−1)` per stratum; report α in `G(K) ∝ K^−α` with CIs;
pre-register α≈1 (uniform), α<1 (concentrated blocks), α>1 (schedule exploits structure).

The intercept needs no fitting and is the strongest single number available: **Prop. 1 says
G(1) = TC(c_t | c_<t)**. Comparing measured G(1) against the pre-training bound (7.75 bits/visit
on MIMIC-III) tests the proposition *and* quantifies how much within-visit dependence **the
patient's own history** already absorbs — the exchange rate the scope note in §0 promises.

Under the no-VAE backbone this number is worth more than it was. On the retired backbone the
absorbed fraction was a property of a bottleneck we chose, and a reviewer could dismiss any value
of it by pointing at d_embed. Now it is a property of the *corpus*: how much of a visit's code
co-occurrence is predictable from that patient's previous visits. That is a finding a clinician
can read, and it is reportable whatever it comes out to.

**Units.** The estimator returns nats/visit; `THEORY.md` states TC in bits. Convert once, at the
point of comparison, and say so in the caption. A silent nats/bits mismatch is a factor of 1.44
— large enough to make or break the E1.5 comparison and trivially caught by a referee.

### 4.5 Cheap points on the corpus axis

**Sub-vocabulary evaluation on one checkpoint** is the highest points-per-GPU-hour idea
available: restrict evaluation to code subsets (frequency band, chapter, ladder cutoff), each
with its own measurable TC and m, yielding a controlled family of (TC, m, G) points from a single
trained model. The built V-ladder (`data/mimic_v{32,128,512,2048}`) then *confirms* the trend
with dependence held fixed rather than carrying it alone.

### 4.6 Controls

Four controls, each guarding a **different** way the result could be fake. They are not
interchangeable and none of them substitutes for another — this table is the part of the plan
that was previously too terse to act on.

| Control | The specific failure it catches | Pass condition |
|---|---|---|
| **Negative** — G(K) on the scrambled null | The estimator is picking up **set-size or slot artifacts** rather than code dependence. The scrambled null (`null_scrambled_colperm*`) preserves every code's marginal and destroys the joint, so a real deficit there means G is not measuring what its name says. | flat at ≈0 for every K, within the per-visit CI |
| **Ground truth** — synthesize from a Chow–Liu tree / Ising model with closed-form TC | An **implementation bug that produces a smooth, plausible, wrong curve**. This is the only control with an externally-known right answer, which is why it **blocks Tier 1**: a monotone decreasing G(K) looks equally convincing whether or not the code is correct. Extend `tools/data_diagnostic.py --selftest`. | recovers known TC within 5% |
| **Axis identity** — K=1 on the natively-trained factorized arm, K=m on the natively-trained AR arm | This one guards the **claim**, not the estimator. The entire pitch is "one checkpoint, one set of weights, both endpoints." If order-agnostic training moves the endpoints relative to arms trained *directly* at those endpoints, then K is confounded with the training objective and the claim degrades from "one axis" to "one family". | K=1 within the factorized arm's band and K=m within the AR arm's band, density-matched, **both bands measured on the new backbone (E0.7)** |
| **Density matching** — every K arm decoded at matched codes/visit | φ is set-size sensitive. If K=1 emits 8 codes/visit and K=m emits 12, part of the measured φ gap is **set-size calibration, not joint structure** — and it is the first thing a referee will ask about. | identical count distribution across arms |

Two of these change status under the new backbone. **Density matching is now structural, not
procedural**: the count head is K-independent (§4.0), so all arms share one count distribution by
construction and there is nothing to correct after the fact. **Axis identity gets harder and more
honest**: the 0.563 / 0.873–0.884 bands were measured on the retired VAE backbone and cannot be
used as the target, so E0.7 must produce native bands first. That is the real cost of the pivot
and it is worth paying — a K=1 arm compared against a factorized band from a *different model* is
not an identity test at all, which is a weakness the previous draft did not acknowledge.

### 4.7 Capacity axis — code-head-only, and sharper than a downstream metric

Sweep **the any-order code head's width at a fixed history encoder** (this is the Prop. 1 test; a
whole-backbone sweep is not). Matched training **tokens**, not steps. The sharp evidence is
per-checkpoint and free: decompose held-out NLL into the marginal term and the TC term — capacity
should move the marginal term and leave the TC term flat. Far stronger than a flat downstream
metric, which always reads as "under-trained" to a skeptic.

The no-VAE backbone makes this sweep unambiguous in a way the old one was not. Previously
"decoder" had to mean "the head, but not the latent, and not the row decoder", and the boundary
was a matter of interpretation that a hostile reviewer could relitigate. Now the model has
exactly two parameterized parts and the cut is architectural: **history encoder frozen in width,
code head swept.** Report both parameter counts per rung so the cut is auditable.

**Companion sweep, cheap and worth having: the history window.** Because context is now an
observable, "a richer context shrinks TC" is testable rather than conceded — restrict the history
encoder to the last *w* visits for w ∈ {0, 1, 2, all} and report G(1) at each. w=0 gives the
unconditional within-visit TC, which brackets the E1.5 comparison from above. Eval-time only if
the encoder is trained with random history truncation; otherwise ~3 extra runs. This is the
strongest available answer to "your claim only holds because your context is weak."

### 4.8 Compute accounting

Isolate axes (decoder params, tokens, K, sampling FLOPs); report the frontier of φ (and G)
against sampling FLOPs with AR as one point on it. **State ourselves** that our AR head decodes
one-shot without a KV cache, so its measured cost overstates a competent AR implementation.

---

## 5. Experiment checklist

Every item names its artifact and its pass condition; nothing is "done" until the artifact is on
disk. **Tier 0 is blocking** — a failure there invalidates Tiers 1–3 rather than delaying them.

### Tier 0 — instruments and validity gates (blocking)

- [ ] **E0.1** New backbone in `paper1/code/`: visit embedder + causal history encoder +
  any-order code head (§4.0), with `order_mode ∈ {random, sorted}` and `train_K1` so the two
  anchor arms of E0.7 are the *same* module under restricted training. Ships with a measured
  **wall-clock per MIMIC run** — every wave estimate below is blocked on that number.
  → *pass* (unit, no training): (a) with all slots masked the head's loss equals the factorized
  loss computed directly; (b) the m-step chain-rule sum equals an independent slow reference
  implementation to float tolerance; (c) `q(·|R)` is invariant to permutations of R.
  → ~3 d human.
- [ ] **E0.2** `tools/gk_estimator.py`: teacher-forced per-step NLL under a block schedule,
  paired across K **by shared-prefix construction** (§4.2), order-averaged, stratified by m →
  `results/eval/gk_curve.csv`. → ~2 d.
- [ ] **E0.3** Estimator self-test against computable ground truth (Chow–Liu / Ising); extend
  `data_diagnostic.py --selftest`. → *pass*: recovers known TC within 5%. **Blocks Tier 1.**
- [ ] **E0.4** Negative control: G(K) on `null_scrambled_colperm*` flat at ≈0 for every K.
- [ ] **E0.5** **Axis identity**: K=1 on the factorized band, K=m in the AR band, density-matched
  — **against the native bands from E0.7, not the retired VAE bands.** → *fail* ⇒ disclose the
  training-objective confound; the claim weakens from "one axis" to "one family".
- [ ] **E0.6** FLOP/latency accounting per arm, with the no-KV-cache caveat stated.
- [ ] **E0.7** **Re-anchor the endpoint bands on the new backbone** (new, blocking for E0.5):
  train a natively-factorized arm (`train_K1`) and a natively-AR arm (`order_mode=sorted`,
  K=m) on MIMIC-III, and score φ on both. These replace 0.563 and 0.873–0.884 as the targets.
  → 2 runs. *Without this, E0.5 compares our K=1 against a band from a model we no longer use,
  which is not an identity test.*

### Tier 1 — the rate law (spine)

- [ ] **E1.1** Train the any-order backbone, MIMIC-III, 2 seeds. → wall-clock **TBD from E0.1**;
  the old ~8 h/run was the retired VAE's and must not be used to schedule a wave.
- [ ] **E1.2** Train the any-order backbone, Synthea, 2 seeds — also the **held-out test of the
  K_min=1 prediction**, stated on φ. → wall-clock TBD from E0.1.
- [ ] **E1.3** G(K) grid K ∈ {1,2,4,8,16,32,64,128,m}, both schedules, stratified by m, paired.
  → eval only.
- [ ] **E1.4** Fit α per stratum per corpus with CIs against `(m/K−1)/(m−1)`; pre-registered
  readings. **Rate gate**: monotone in K.
- [ ] **E1.5** Intercept test: measured G(1) vs the pre-training bound (7.75 MIMIC-III, 4.44
  Synthea); report the fraction of within-visit dependence **absorbed by the patient history**.
  *No free parameters — the direct test of Prop. 1, and the exchange rate promised in §0.*
  Convert nats → bits at the comparison and say so.
- [ ] **E1.6** Sub-vocabulary family: ≥6 code subsets per corpus → (TC, m, G(1), α) points from
  one checkpoint; ordering test of slope vs TC.
- [ ] **E1.7** History-window sweep (new, §4.7): G(1) at w ∈ {0, 1, 2, all} previous visits.
  w=0 brackets E1.5 from above with the unconditional within-visit TC. Eval-only if the encoder
  trains with random history truncation — **decide that at E0.1, not later**, because retrofitting
  it costs a full retrain of every Tier 1 arm.

### Tier 2 — the dissociation (decoder capacity is flat)

- [ ] **E2.1** **Code-head-only** width ladder at a fixed history encoder: 3 widths ×
  {factorized, AR} × 2 seeds, matched tokens. Report both parameter counts per rung so the
  encoder/head cut is auditable. → 12 runs; wall-clock pending the E0.1 timing.
- [ ] **E2.2** Per-checkpoint held-out NLL decomposition into marginal + TC terms (free).
  **Dissociation gate**: marginal term improves with width, TC term flat.
- [ ] **E2.3** Re-measure the decode-nuisance band per width (τ sweep) so "flat" is quantified
  against the measured 0.118, not asserted.

### Tier 3 — confirmation and the efficiency claim

- [ ] **E3.1** φ at K ∈ {1, K_min, m}, **density-matched across arms**, scored with
  `tools/cooccur_metrics.py`. → ~9 min/cell.
- [ ] **E3.2** Calibrate ε on MIMIC-III only (the K where φ first enters the AR band); the
  held-out predictions live in E1.2 / E4.3. *Calibrating and testing on the same corpus is
  circular and will be caught.*
- [ ] **E3.3** Frontier figure: φ (and G) vs sampling FLOPs; arms = factorized, K-step, AR, HALO.
  **Efficiency gate**: K=8 within 0.02 φ of the AR band.

### Tier 4 — generality

- [ ] **E4.3** **eICU** — the K_min = m regime, where the rule says "fully AR". The only corpus
  where the budget rule makes a *qualitatively* different prediction, so it is the held-out test
  that makes clause 3 a prediction rather than a fit. → 2–3 runs. **Required, not optional.**
- [ ] **E4.1** MIMIC-IV (`data/mimic_iv` exists): third high-cardinality point and the best
  answer to "one corpus". → 3 runs ≈ 8 h. Optional if the deadline bites.
- [ ] **E4.2** V-ladder `data/mimic_v{32,128,512,2048}` (built, **0 runs**): confirms the
  sub-vocabulary trend with dependence held fixed. → 8 runs. Optional.

### Tier 5 — debt and hygiene (no GPU; blocking for submission)

- [ ] **E5.1** Re-run the sampler-bypass sweep under `topk_matched`, 3 arms (focal/threshold as
  positive control, focal/top-k, AR) → closes the confound `novelty.md` §3 discloses on the one
  experiment 36gt praised. → sampling only. **Retired-backbone work**: it closes a confound in a
  result we still cite as context, not in a Tier 1–3 number.
- [ ] **E5.2** Evaluate `fix_pooled_latent` / `fix_fm_pooled` (on disk, no metrics) — needed only
  to state the "other axes are within 0.011 φ" claim honestly under the fixed decode, and now
  *only* in the attributed form set out at the end of §3. If that sentence is cut from the paper,
  **cut E5.2 with it** — it is the one Tier 5 item the pivot can make unnecessary.
- [ ] **E5.3** State the decode rule for every baseline we actually run (HALO, PromptEHR) and for
  EHRDiff as the closest published factorized EHR generator. One paragraph — **not** a
  field-wide audit; the decode finding is hygiene in this framing and does not carry an
  indictment.
- [ ] **E5.4** Regenerate every table from CSV; close `traceability_audit.md` §9; remove the
  fabricated cells. **No cell ships without a CSV row.**
- [ ] **E5.5** "Changes from the previous submission" note listing the withdrawn claims **and the
  backbone change**. A reviewer holding the old PDF will see a different model; say why in two
  sentences (the VAE's latent was a rival explanation for the very effect being measured) rather
  than letting it read as an unexplained swap.
- [ ] **E5.6** **Priority pass on the TC identity** (§2.1 item 2, no GPU): search the NAT /
  knowledge-distillation and any-order-AR literature for "factorized decoder pays the output
  total correlation". If it exists, cite it and demote our contribution from *identity* to
  *measurement*. **Do this before the intro is drafted**, not after review. → ~half a day.

**Minimum viable submission** = Tier 0 (now including E0.7) + Tier 1 + Tier 2 + E3.1–E3.3 + E4.3
+ Tier 5 ≈ **20 training runs**, on **7 usable GPUs** (GPU 2 is another user's). Wall-clock is
**deliberately not stated**: the 7.5–10.4 h/run figure was the retired VAE's, and the new
backbone must be timed by E0.1 before any wave is scheduled. Human time ≈ 1 week for E0.1–E0.2
plus ~2 weeks of writing, unchanged.

---

## 6. Risks

1. **The rate is messy.** Most likely failure. Pre-registered readings make any α reportable;
   the floor result (§0) still ships.
2. **ε circularity.** If ε is calibrated and tested on the same corpus, clause 3 is a fit wearing
   a prediction's clothes. E3.2 + E1.2 + E4.3 are the fix; do not soften them.
3. **Decoder-capacity flatness read as under-training.** Matched tokens, ≥2 seeds, nuisance band
   drawn on the same axes, plus the NLL decomposition. This is 36gt's competence objection
   returning through the back door.
4. ~~**Latent capacity is a live alternative explanation.**~~ **Dissolved by the no-VAE pivot** —
   there is no latent to blame. Its replacement is weaker and testable: *context* capacity. If
   E1.5 shows the patient history already absorbs most of the corpus TC, the deficit is small and
   the axis compresses. Difference from the old risk: history is an observable, so E1.7 measures
   the dependence on it directly instead of conceding it. Report the absorbed fraction whatever
   it is; it is the honest scope of the claim.
5. **HALO outranks us on our own instrument** (φ 0.912 vs the retired backbone's 0.873–0.884, and
   the new backbone's number is not yet known). Say it first: HALO is the external K=m anchor,
   the gap is backbone-side, and the paper claims a law, not SOTA.
6. **Paper 2 collision — now the sharpest risk, because the pivot removed the architectural
   separation.** Both papers are masked-diffusion EHR generators over the same corpora with a
   shared token layout. Delineation for both papers: **paper 2 controls the marginal at inference
   time on a frozen sampler; paper 1 asks what sets the joint-structure ceiling any such
   controller inherits.** Enforcement is now a *discipline*, not a fact about the code: separate
   weights, separate training script, separate results tree, and one explicit sentence in each
   paper. Cite paper 2 as concurrent. If one reviewer draws both, the shared encoding must read
   as deliberate reuse rather than a split submission.
7. **Table-regeneration debt.** `traceability_audit.md` records fabricated cells. Budget it;
   don't discover it in the final week.
8. **"This is parallelized ARDM / block diffusion."** (New, §2.1.) The axis is prior art and a
   discrete-diffusion reviewer will say so within one paragraph. Mitigation is entirely in the
   framing: concede the axis in our own voice in related work, put the weight on the *predictive*
   clause (K_min from a pre-training statistic) and the set structure that makes K=m reachable,
   and run E5.6 before the intro is written so the intercept's priority is settled rather than
   assumed.
9. **Backbone risk from the pivot itself.** The new model is unvalidated: no measured wall-clock,
   no known φ level, no evidence it trains stably on eICU/Synthea. E0.1 must produce a timing and
   E0.7 a native band *before* any multi-seed wave is launched. The failure mode is discovering
   at wave time that the backbone underfits and that every band is uninterpretably low.

---

## 7. What not to do

- **Don't claim the K axis as a contribution.** It is parallelized ARDM / block diffusion (§2.1).
  Claiming it invites a one-line reject. Concede it first, in our own voice.
- **Don't say "capacity cannot buy joint structure" unqualified.** Prop. 1 is about the decoder
  family at a fixed context. A richer context can buy it; that is a measurement (E1.5/E1.7), not
  an embarrassment — but the unqualified sentence is false and a theory-literate reviewer will
  say so.
- **Don't cite a retired-backbone number as a native anchor.** The 0.563 / 0.873–0.884 bands
  belong to the dropped VAE. Until E0.7 lands they are appendix reference lines with a parity
  caveat, and E0.5 cannot be evaluated against them.
- **Don't let paper 1 and paper 2 share a checkpoint.** The shared token layout is deliberate and
  defensible; a shared checkpoint is not (Risk 6).
- **Don't rebut and resubmit.** Three of four abstract claims are withdrawn; a rebuttal-shaped
  revision hands a reviewer the old PDF and the new one.
- **Don't headline the regime map.** Unidentifiable from any corpus we have or can get. One
  paragraph, published as a wall.
- **Don't headline "we found a bug in our own code."** Necessary hygiene, credible
  self-correction; as a headline it is one hostile sentence from dismissal.
- **Don't restore the old title.** "Elucidating the Design Space…" invites the Karras standard
  (`scope_audit.md` §B.1).
- **Don't claim φ is decode-invariant.** Retracted; the defensible form is signal-to-nuisance
  (head effect 0.30–0.42 vs 0.118 decode variation on φ; 0.007 vs 0.147 the other way on
  MLE_Synth).
