# Paper 1 — plan_iclr3: sharpening the takeaway

## The takeaway

Everything in this plan is tested against one sentence. If a change does not serve a clause of
it, the change does not go in.

> **Emitting a set in one shot gets every marginal right and every combination wrong — and every
> metric the field reports is blind to the difference (T1). The number of steps that fixes it is
> small, grows sublinearly with set size, and can be predicted before training (T2). One pairwise
> check tells you whether you spent enough (T3).**

No domain words, no metric names, no symbols. A general ML researcher can repeat it after one
reading, and a clinical researcher can act on it. Every item below carries its clause tag.

Two rules that follow from having a takeaway at all:

- **Plain language is a requirement, not a polish pass.** No quantity appears in the body under
  its internal name, and every quantity gets a plain-English gloss within one sentence of first
  use. The translation table is in *Language* below; the gloss rule is checked mechanically.
- **A result that only lands for one of the two audiences gets one clause, not one subsection.**
  The paper's own Conclusion says the measurement rather than the domain is the contribution.
  Additions that make that false are the ones to cut.

Length and float placement are handled outside this plan. The build is against
`neurips_2026.sty`; the file name is historical.

> **Status, 2026-08-15.** Parts 0–2 are discharged: the retitle, the three-finding list, the
> near-number-free abstract and C1–C7 are all in `latex/example_paper.tex`. The build is clean
> (18 pages, body ends on 9, zero undefined references, zero overfull boxes) and
> `scripts/check_readability.py` passes all 19 checks. **Part 4 supersedes Parts 0–2 as the live
> worklist.** Part 3 is unchanged and its item 1 still outranks everything in Part 4.

## Positioning

**Mostly ML, with a clinical payload.** This is an ML measurement paper for an ML venue. Health
records are the *instrument* — the set-valued domain where ground truth for "did the joint
structure survive" exists independently of any model — not the subject. The clinical content
earns its place twice: it is what makes the measurement possible at all, and it gives a second
audience one thing to do. Anything clinical that does neither comes out.

The allocation, which the writing should not drift from:

| surface | whose |
|---|---|
| title, abstract, findings list, conclusion | **ML only.** Health records named as the instrument, never as the subject |
| the demonstration of T1 (§4.1) | general statement first, one clinical instance as the worked example |
| the box (§C2) | ML decisions as the questions, clinical measurements as the answers |
| scope, corpora citations, limitations | clinical, cheap, credibility only |
| anything else clinical | cut unless it serves T1, T2 or T3 |

The test: **a general ML reader should get through the paper without needing a clinical fact, and
a clinical reader should find one paragraph and one box addressed to them.** If the clinical
material grows past that, the Conclusion's own claim — that the measurement rather than the
domain is the contribution — stops being true.

---

## Part 0 — Where the takeaway lives

The takeaway is carried by the title, the abstract and the Findings list. All three are currently
untouched by this plan's predecessors, which is why the paper reads as a collection of measured
things rather than as one claim. Fix these first; everything in Parts 1–2 is detail by comparison.

**Title — retitle.** *"How Many Decoding Steps Does a Synthetic Health Record Need?"* names the
instrument as the subject, so a general ML researcher reads "domain paper" and skips it. The
Conclusion argues the exact opposite — "which is what makes the measurement, rather than the
domain, the contribution" — and under the positioning above, the Conclusion is right and the
title is wrong. Retitle around the general object: how many decoding steps a *set* needs, what
the step budget of a generative task is. Health records move to the subtitle or the abstract's
second sentence, as the reason the question is answerable.

**Abstract — ML throughout, one clinical clause.** It carries T1 and T2 today, nothing of T3, and
no signal that a clinical reader will find anything actionable. Add one clause on the check (T3)
and one on what the budget does *not* fix. Health records appear as the instrument — the domain
where the answer can be measured rather than estimated — which is the sentence that already
exists and should stay. That is the whole clinical allowance at this surface; the rest is ML.
Keep it near-number-free.

**Findings list.** Five equal-weight bullets means no takeaway. Findings 1 and 2 are T1 and T2;
findings 3 (steps beat width), 4 (external weights) and 5 (domain limit) are support for them.
Restructure as two findings with their support nested, or as three matching T1/T2/T3. Five flat
bullets is the format that made the area chair write "really this is more a description listing
what the authors have done, rather than the actual takeaways."

---

## Part 1 — What the paper delivers today

### A. Story gaps — the takeaway is proved but not delivered

**A1. T3 is proved and never stated as an instruction.** The paper demonstrates across five
experiments that marginal statistics cannot see joint structure, then never tells anyone what to
measure instead. "The field validates on per-code statistics" is also unfalsifiable as written —
it names no suite. The multifaceted benchmark of \citet{yan2022multifaceted} and the
general-purpose suites \citep{qian2023synthcity} are already cited in Related Work. Naming which
suite misses this, and what one check to add, converts a complaint into a contribution. **This is
the actionable half of the takeaway and it is currently one sentence.**

**A2. T2 is a number with no instruction attached.** The paper gives $1.38\,m^{0.43}$ and never
tells a practitioner what to type. There is no "if you are doing X, use Y steps" anywhere.

**A3. The two most actionable results are filed as an apology and an appendix.**

- *What more steps will not fix* is a Limitations paragraph. Repetition across visits: real
  $0.189$, generated $0.054$; whether a chronic condition still appears at the next visit: real
  $0.368$, generated $0.119$. Both are flat in the step count. Stated as scope this is a
  boundary on T2 and it is useful; stated as a confession it is ignored.
- *Rare items need a bigger budget than the mean implies* is Appendix D. The most common band
  saturates at $\approx 4$ steps; rarer bands run $5.5$–$14.6$. Generating rare cases is one of
  the top stated reasons to generate synthetic data at all.

### B. Honesty gaps — claims that exceed what was measured

**B1. Damage that was never measured.** §4.1 and the Introduction both assert the blindness
"breaks phenotyping, risk modelling, cohort selection and rare-disease augmentation." What was
measured is how many known associations survive, how strong those associations are, and (unused)
a category count. **No phenotyping task and no risk model was run.** Softening §4.1 alone leaves
the Introduction — the version a reviewer quotes — untouched.

**B2. The headline law rests on three stacked choices the reader must accept on faith.** "Grows
with the square root of items per set" sounds like a property of the data. It is a property of:
a $95\%$ threshold chosen by the authors; an estimator for that threshold (the stratum files
carry two, `K95_phi` and `K95_gain`, and Appendix D already reports them disagreeing $37.9$
against $8.52$ on one band); and a saturating curve form selected per stratum. The pre-registered
collapse gate also shows the curves agreeing to $\pm 0.092$ *unscaled* — better than any
rescaling — so the variation the exponent explains is modest. A skeptical general reader distrusts
T2 first, and this is why.

**B3. Scope the paper does not state.** Diagnoses only — no procedures, medications or labs.
Three of four corpora are critical care and the fourth is simulated.

### C. Credibility gaps — cheap, and currently open

**C-i. The paper cites none of its datasets.** MIMIC-III, PhysioNet and Synthea sit in the `.bib`
and are never `\cite`d; eICU, MIMIC-IV and MovieLens-25M have no entry at all. The corpora
paragraph contains zero citations and there is no statement of credentialed access or data-use
terms. The build check counts `undefined` in the log, and an *uncited* entry emits no warning, so
this passes clean today.

**C-ii. The four corpora are not four independent units, and the fit assumes they are.** The $28$
fitted strata are $8$ MIMIC-III $+$ $8$ MIMIC-IV $+$ $7$ eICU $+$ $5$ Synthea, so $16$ of $28$
points come from one hospital over overlapping years. The reported interval on the exponent and
the held-out error treat them as independent; dropping MIMIC-III leaves MIMIC-IV in the fit and
vice versa, so two of four folds are not the transfer test they are sold as. One corpus is
simulated and two are one hospital, leaving eICU as the only genuinely independent real held-out
corpus.

**C-iii. No subgroup fidelity anywhere.** The strata that exist are set-size and item-frequency.
Nothing reports fidelity by patient age or sex, though the fields are on disk. The moment the
paper tells people to use this for selecting cohorts, that question is mandatory.

### D. One unused result on disk

`results/eval/paper1_iclr/e24_downstream_mimic.csv` carries a column the paper never cites: a
count, per patient, of how many distinct disease categories they carry. It orders the generators
backwards. See C1 below — read family-matched, and read as a clause of T1, not as a finding of
its own.

---

## Language

No item in the body uses the left column. The rule is checked mechanically (Verification 2).

| internal / clinical term | what the body says |
|---|---|
| comorbidity index / count | how many distinct disease categories a patient carries |
| Elixhauser, Charlson, van Walraven | "a standard grouping of diagnoses into about thirty categories", cited, defined once in an appendix |
| step budget, $K_{95}$ | the number of steps at which quality stops improving |
| $\varphi$, joint-structure score | how well the model reproduces which items co-occur |
| named-pair association, association-rule recall | disease pairs the clinical literature established / how many known associations survive |
| chronic-code persistence, code recurrence | whether a condition still appears at the patient's next visit / how often items repeat across visits |
| rare-combination copy rate | how often a generated record is an exact copy of a training one |
| `MLE_Synth_Accuracy` | **rename it.** In a paper about likelihood models this reads as maximum likelihood estimation. It is train-on-synthetic, test-on-real accuracy — call it that everywhere, including in code |
| scrambled-marginals null, self-scramble | real data with every combination destroyed and every rate preserved |
| `e22`, `e24`, `e13`, LOCO, strata, rollup | never in the body; name the experiment by what it measures |

---

## Part 2 — What to add

### C1 · serves T1 — a statistic that is provably blind, and the field reports it
The general statement first, the clinical instance as the example. Add to §4.1 immediately after
the scrambled-null paragraph, as prose:

> Any statistic that is a linear function of the per-item rates is blind to combinations by
> construction, and a count of how many categories an item carries is one --- as is any weighted
> sum of those categories. This is what the standard summary of a patient's disease burden is.
> On the same generated cohorts, it matches real data best for the one-shot generator that
> destroys every combination and worst for the fully sequential one, while agreement on which
> diagnoses co-occur moves $0.62 \to 0.92$ over the same arms. The margin is small --- about two
> standard deviations across generation seeds, with one seed of three inverting between the two
> closest arms --- and every arm sits below the real mean of $3.00$ categories per patient, the
> four-step setting by $5\%$. We report the ordering as evidence that the statistic is
> uninformative here, not as evidence that one-shot decoding is better.

Why this framing and not the clinical one: it is one line, needs no domain vocabulary, generalises
to any set-generation task, and **subsumes the obvious objection** — weighted or unweighted, a sum
over per-category indicators is linear in the marginals, so both are blind. The clinical instance
is then a clause, not a section.

Three constraints:

1. **This is the third demonstration of T1**, after the scrambled null (which scores $0.998$ and
   beats the best published generator, and needs no domain knowledge) and the named disease
   pairs. It earns a paragraph as "and here it is in the currency the domain actually reports",
   not a table and a headline.
2. **Label it post-hoc.** The paper's credibility rests on pre-registration — six pre-registered
   controls, three pre-registered curve forms, a pre-registered second predictor whose stated
   fallback was honoured. This column was found after the fact. One clause protects the rest.
3. **Compute both definitions before printing either.** The number on disk is a per-visit maximum
   over a patient's visits, not a union over their record, and the model under-generates
   cross-visit repetition. The union definition is where the ordering could flip.

Numbers, provenance and the family-matching requirement: see *Numbers* at the end.

### C2 · serves T2 and T3 — one box, organised by the question being asked
At the end of §4 or opening the Conclusion. Rows are questions a reader has, not roles a reader
occupies; the clinical specifics live inside the answers.

| the question | the answer |
|---|---|
| how many steps? | $1.38\,m^{0.43}$ for $m$ items per set — about four at MIMIC scale. Print the rule with its prefactor, never "the square root of $m$": on MIMIC-III the rule gives $3.99$ and $\sqrt{m}$ gives $3.44$; on the smallest corpus $1.91$ against $1.46$, measured $2.19$ |
| what if I'm unsure? | **round up.** One step to two buys $0.28$ in agreement; four to eight buys $0.014$. The whole span costs $4.2$s to $44.7$s per $10{,}000$ patients, so under-spending is catastrophic and over-spending is nearly free |
| does my domain have a knee at all? | four decodes of one checkpoint locate it, with no retraining. On non-clinical set data there is no knee and the rule under-predicts $4.4\times$ |
| how do I know it worked? | one pairwise co-occurrence check, controlled for the rates. Per-item rates cannot detect this failure and neither can category counts |
| what will more steps not fix? | anything across items — repetition, persistence, sequence. Longitudinal repetition is under-generated $3.4\times$ at every step count |
| I already run a sequential generator | on published external weights, $425$ head calls drop to $103$ for a measured $3.7\times$ speedup with no measurable quality change at this cohort size, and no retraining |
| I care about rare items | the mean-derived budget under-serves the tail; rarer frequency bands saturate at $5.5$–$14.6$ steps, read as a separation from the most common band rather than as a per-band number |

Every question in the left column is an ML decision; the clinical measurements are what answer
them. That is the ratio the box should keep — a reader who has never seen a diagnosis code can
use rows one through five unchanged, and the last two carry the clinical payload.

The round-up row is the most useful line in the box, it is already measured, and it blunts the
adaptive-schedule objection: if over-spending is nearly free, a cleverer schedule is worth less.
The third row is the general reader's row and is not optional — without it the box is an applied
appendix and the Conclusion's claim about the measurement being the contribution is false.

Two wordings that must not appear: "same quality" for the external-weights row (it rests on one
generation seed) and any tail number stronger than the appendix it points at.

### C3 · serves T2 — promote the boundary from limitation to scope
Move "what the step budget does not fix" out of Limitations and into §4.5, retitled **"What the
step budget does and does not fix."** Same numbers, same honesty, framed as the boundary of the
claim. Limitations keeps a one-line pointer.

§4.5 currently *is* the domain-limit result. Decide which claim owns the section — "where the rule
stops transferring" and "where our model is unfaithful" are different boundaries, and merging them
under one heading demotes a headline finding by accident.

### C4 · serves T3 — name the check and name the suite
One sentence in §4.1, and the sentence that makes T3 actionable:

> Adding a single pairwise co-occurrence correlation, controlled for the item rates, separates
> one-shot decoding from any multi-step decode by more than twenty seed standard deviations and
> resolves the axis up to the knee; it costs one pass over the generated cohort. The multifaceted
> benchmark and the general-purpose suites score item rates and set sizes and would not see it.

**The claim is not that the check separates every arm.** Above the knee the instrument is flat by
construction — that is what saturation means, and claiming otherwise contradicts the paper's own
headline. The separability table is in *Numbers*.

Give this the weight A1 says it deserves: it is the half of the takeaway a reader can act on
tomorrow, and it currently gets less space than a caveat.

### C5 · serves credibility — state the scope, cite the corpora
Two sentences in the corpora paragraph: diagnoses only (no procedures, medications, labs), and
three of four corpora are critical care with the fourth simulated. Plus citations for all five
corpora and PhysioNet, the three missing `.bib` entries, and one sentence on credentialed access
and data-use terms. Cheapest credibility item in the paper.

### C6 · serves credibility — three sentences the audit forces into Limitations
- **Cluster dependence.** "The strata are drawn from four corpora, two of which are the same
  institution over overlapping years, so the interval on the exponent is optimistic and two of the
  four held-out folds are not fully independent."
- **Subgroup fidelity unmeasured.** "We measure fidelity at the corpus level and not by patient
  subgroup; anyone selecting a cohort from generated records should verify fidelity within it."
- **Privacy.** A one-line pointer, not a body paragraph. The measured statement is that copying of
  rare combinations rises with the step count, stays below the rate at which real held-out records
  reproduce unique training combinations, and that the instruments are at their floor. That is
  three hedges and a non-result; in the body it reassures nobody and invites the question it is
  trying to pre-empt. Keep the full treatment in Appendix E and point at it.

### C7 · serves T2 — show the exponent survives its own definition
One sentence and one appendix row, answering B2. Refit the exponent at a second threshold (90% and
99%) and with the second estimator already on disk, and report that the exponent is stable — or
report that it is not, which you need to know before C2 prints the formula. Without this, the
paper's second headline finding is a number a reader has to take on faith through three
definitional choices.

---

## Part 3 — Gaps this plan does not close

Ordered by how likely each is to decide the outcome.

1. **The two owed baselines are not implemented.** A post-hoc dynamic-programming schedule
   \citep{hoogeboom2022ardm} and confidence- or entropy-adaptive unmasking. For a paper whose
   contribution is how to choose the step count, this is the top technical objection — and §4.1
   already reports that a confidence-ordered reveal reaches full-sequential quality at $5$–$16$
   steps, a $3.6$–$6.5\times$ exchange rate, i.e. a live competitor to the fixed rule C2 prints in
   a box. C2's round-up row blunts this; it does not answer it. **Highest-value remaining
   experiment.**
2. **The prior panel's objection is unreconciled, and it is an ML objection.** `reviews.txt`: the
   area chair cites limited-scope guidance and modest novelty; one reviewer voted reject on "one
   architecture, no evidence it generalizes." The answer is still external weights alone, and
   Limitations concedes five of seven generators could not be scored. Under the positioning
   above this is the second-most likely reason the paper fails, because it attacks T2's
   generality directly. State the bet if you are not going to close it.
3. **No downstream task was run.** Either (a) soften §4.1's *and* the Introduction's damage claim
   to what was measured, or (b) run one train-on-synthetic / test-on-real classifier at 1, 4 and
   39 steps. **(a) is mandatory regardless** — it is an honesty fix, not a clinical one, and costs
   two sentences. (b) is the clinical payload's credibility and ranks below items 1 and 2 for an
   ML venue, but it is cheap: [src/eval.py:663](../src/eval.py#L663) already implements it
   (`compute_mle`, to be renamed per *Language*), and the only numbers on disk are from the
   retired backbone, so it is a harness invocation on existing cohorts rather than a new
   experiment.
4. **C1 is one corpus and three grid points.** Cohorts exist for mimic only, at
   $K \in \{1, 3, 4, 39\}$. Replicating the ordering on a second corpus — the first thing a
   reviewer asks of a $0.006$ effect — is not zero-compute.
5. **The external-weights row rests on one generation seed.** Two more seeds at three block sizes
   is roughly half an hour for the most prescriptive claim in the box, and turns "no measurable
   change" into a statement with an interval.
6. **Code completion does not benefit from more steps.** Lift over a frequency prior is
   $1.31/1.47/1.82$ at one step and $1.19/1.36/1.76$ at 39 — it decreases. Already in Limitations;
   worth a clause in C2's "what more steps will not fix" row, since imputation is a real use case
   and the answer is "train any-order, don't spend steps."
7. **No paper checklist.** `neurips_2026.sty` defines the checklist macros (line 377ff) and the
   appendix has no checklist section. Mandatory at submission, and it is where the data-use and
   privacy claims get adjudicated.

---

## Part 4 — What the 2026-08-15 audit found in the revised paper

Everything below was recomputed from the CSVs. The refit reproduces the paper's headline fit
exactly ($a = 1.3833$, $b = 0.4271$, CI $[0.2894, 0.5804]$, rmse$(\log) = 0.2996$), so the
sensitivity numbers here sit on the same footing as the ones already in the paper.

Four items change what the paper *says*. Three of the four make it stronger. Everything after
C11 changes only what it prints.

### C8 · serves T2 — the prediction is invariant, the exponent is not. Lead with the prediction.

The paper defends its fragile quantity and gives away its robust one. Refitting the same $28$
bands under every defensible variation:

| fit | $n$ | $b$ | $95\%$ CI | $K_{95}$ at $m = 11.82$ |
|---|---|---|---|---|
| all $28$ bands (as printed) | 28 | 0.427 | $[0.29, 0.58]$ | 3.97 |
| drop the four `1-2` bands | 24 | 0.472 | $[0.29, 0.64]$ | 3.99 |
| drop every band with $\bar m < 4$ | 20 | 0.500 | $[0.19, 0.77]$ | 3.96 |
| power-form winners only | 22 | 0.354 | $[0.21, 0.61]$ | 4.02 |
| **cluster bootstrap over the four corpora** | 28 | 0.427 | $\mathbf{[0.22, 0.61]}$ | 3.97 |

The exponent moves $0.35$–$0.50$ across band subsets and $0.32$–$0.69$ across thresholds. **The
prediction does not move at all: $3.96$–$4.02$ under every one of them.** Three consequences:

1. **Retitle §4.2 around the prediction.** ``The step budget grows with the square root of codes
   per visit'' names the quantity that survives none of the above. Sub-linear growth is the
   property, the exponent is a reading, and the prediction is the deliverable.
2. **Report the cluster-robust interval in the boxed equation.** Limitations already concedes the
   clustering; printing the i.i.d.\ CI two pages earlier is the paper arguing against itself. The
   cluster CI is $[0.22, 0.61]$ and still excludes $0$ and $1$, so nothing is lost.
3. **Put the threshold into Table~1's first row, not just into the exponent discussion.**
   `c7_threshold_refit.csv` gives the budget at $m = 11.82$ as $2.90 / 3.97 / 8.18$ at
   $90/95/99\%$. §4.2 and Appendix C run the sensitivity on the exponent — the paper's aesthetic
   result — and never on the budget, which is the thing a practitioner types. A reader who wants
   $99\%$ of achievable quality currently reads ``about four'' and is wrong by $2\times$.

Drop the ``brackets $\nicefrac{1}{2}$'' sentence with the title. It is true only at the threshold
that was pre-registered, and C8 is the argument that this no longer needs to carry any weight.

### C9 · serves T2 and T3 — cross-visit structure is not flat, and the real statement is better

§4.5 asserts that the step count is a loop bound over the within-visit factor, so ``everything
across sets has to be invariant to it, and is''. Family-matched, it is not:

| | $K{=}1$ | $K{=}4$ | $K{=}39$ | real | separation |
|---|---|---|---|---|---|
| code recurrence | 0.0457 | 0.0545 | 0.0556 | 0.1888 | $9.6$ seed SD, $+22\%$ |
| chronic persistence | 0.1010 | 0.1194 | 0.1226 | 0.3683 | $8.5$ seed SD, $+21\%$ |

Monotone, and not a density artifact — codes per visit is flat at $11.41$–$11.45$ across the
whole grid, which is the density gate already in Appendix C. The claim only looks flat because
the $K{=}1$ endpoint pools the two decode families ($0.0612$ Bernoulli against $0.0457$
categorical); *Numbers* warned about this exact endpoint and the revision did not heed it.

**Rewrite the section's opening around the mechanism, which is more interesting than the
invariance.** Better within-visit sets feed a better history encoder, so about a fifth of the
cross-visit gap closes as a spillover and then stops. The boundary claim is untouched —
under-generation is $4.1\times$ at one step and $3.4\times$ at full sequence, so ``roughly
$3.5\times$ at every step count'' becomes ``$3.4$–$4.1\times$ across the axis'' — but it is a
claim about a ceiling, not about invariance. This is the only place in the paper where the two
factors of the model interact, and it is currently written as a non-event.

Consequences elsewhere: the abstract's **``More steps buy nothing across sets''** is false and
must go; so must Finding 3's ``flat in the step count''; Table~1's ``what will more steps not
fix'' row keeps its point but loses the word *flat*.

### C10 · serves T1 — split C1's proof from C1's measurement

C1's argument is that a statistic linear in the per-code rates is blind by construction. That is
a proof about the **mean** category count. The number reported one sentence later is a **KS
distance between distributions**, and the distribution of a sum of dependent indicators is
joint-sensitive, so the proof does not reach it. As written, a reader who notices reads the
paragraph as a $2.0$-seed-SD negative result wearing a theorem's clothes — and the flagship new
paragraph of the revision inverts.

Both halves are already measured, so the fix is free:

> The mean is provably blind and every arm undershoots the real $3.00$ by $4$–$6\%$ with no
> ordering; the distribution is *empirically* uninformative, ordering the arms backwards at
> $2.0$ seed SD under one definition and $4.7$ under the other.

Two claims, two kinds of support, no gap between them. Keep the post-hoc label and keep the
refusal to read the ordering as evidence for one-shot decoding.

### C11 · serves credibility — the premise's baseline is a field of one, and Appendix B says why

`e10_field_mimic.csv` contains two published generators: HALO ($\varphi = 0.912$, rates $0.991$
at $45{,}027$ visits) and PromptEHR, which emits $84\%$ empty visits ($\varphi = 0.033$, rates
$0.159$). So ``the best published generator'' in §4.1 and the Introduction ranges over $n = 1$,
and the paper never says so; Limitations concedes the scoring failure three sections away and
Appendix B explains its cause three sections further still.

**Connect the three and the premise gets stronger.** The reason five of seven could not be scored
*is* Appendix B's finding — they threshold a per-code sigmoid at $0.5$ on a vocabulary whose mean
rate is $277\times$ below it, so the MAP decode is the empty set. The sentence to write is:

> Of seven published generators we set out to re-score, five are undeployable as published, one
> emits degenerate visits, and the survivor is beaten on the field's own rate metric by a
> permutation null.

That is an indictment of the field rather than an apology for a small baseline table.

### C12 · four one-clause corrections, because pre-registration is the paper's spine

None of these changes a result. All four are the kind a hostile reviewer finds first and then
stops trusting the rest.

- §3 says **three** pre-registered functional forms; §4.6 says exponential is ``the fourth of the
  four''. Three is right — the ladder files carry power ($22$), coverage ($4$), exponential ($2$).
- `e04_null.json` records `"pass": false` with `"pass_holdout_ref": true`. §3 says the six
  controls ``all pass'' unqualified. Appendix C already explains the training-reference failure;
  the body needs to inherit the qualifier.
- The Introduction welds the $0.998$ null to the ``recovers essentially none'' null. They are
  different nulls: $0.998$ recovers $0.137$, and the one recovering $-0.002$ scores $0.9975$.
  §4.1 gets this right.
- Figure~5's caption claims the copy rate ``stays below the held-out real-data null at every
  $K$''. Appendix F's own binomial interval on that null, $[0.003, 0.013]$, contains all three
  synthetic rates. Say ``below the point estimate of a null estimated on $1{,}306$ visits''.

### C13 · bookkeeping — fix silently, do not restructure around any of it

- **Three family-pooled numbers survive** because `check_readability.py`'s F5 covers only the
  category-count and privacy tables. §4.3's and Figure~4's group prevalence $0.976$ is pooled;
  matched it is $0.961$ (Bernoulli alone is $0.992$), and `scripts/traceability.md` labels that
  row *family-matched*, which is false. The §4.5 ranges of C9 are the second. The third is the
  $0.584$ one-step anchor: `images/fig0_headline_b_table.csv` — the table behind
  Figure~1(b) — carries $0.5463$ at $K{=}1$, so the text and its own figure disagree.
  The Bernoulli lead is a deliberate choice; it has to be stated where it is used, and
  Appendix H's per-corpus row currently welds a Bernoulli endpoint to a categorically-anchored
  budget with no note.
- **Two `traceability.md` provenance rows point at the wrong file.** The $0.991 / 0.912$ pair and
  the $0.998 / 0.137$ null pair are both in `e10_field_mimic.csv`, not `e22_halo_sweep.csv` and
  `e04_null.csv`. An auditor following the table lands on $0.989 / 0.799$ — numbers that also
  appear in the paper, in §4.4 — and concludes the body's are invented. The null rows are
  additionally labelled `model = seqsyntab`, the withdrawn backbone, while Appendix A promises no
  number from it is cited; they are genuine permutation nulls (visit count and codes per visit
  identical to real) but nothing in the artifact says so.
- **Drop Synthea's `1-2` band from the fit.** $\bar m = 1.121$, every visit capped at $m \le 2$,
  only two realised effective step counts ($1.00$ and $1.09$), $\varphi$ a flat scatter after the
  first point — and a fitted $K_{95}$ of $2.479$, a budget no visit in the band can spend. The
  Grid-discipline gate says a $K$ grid with $K > m$ is undefined. eICU's `1-2` band is the same
  shape ($K_{95} = 1.486$ against a maximum realised $K_{\text{eff}}$ of $1.44$) and MIMIC-III's
  never leaves $\varphi < 0.18$ at any $K$. C8 shows dropping them costs nothing.
- Appendix D's table is `K95_gain` while the body's law is `K95_phi`, disclosed only obliquely
  via the $37.9$-against-$8.52$ sentence — say it in the caption.
- The external sweep table omits blocks $2$ and $8$ of seven measured rows without saying so, and
  block $2$ is the row the text uses to argue the top three are inside noise.

### Not worth a line of a nine-page paper

Raised and deliberately dropped: the mixed bolding in the held-out table; the estimator agreement
being $0.0156$ where the text says $0.015$; the two CIs printed for the same fit (disclosed and
correctly explained already); the width-ladder family mixing (it is conservative — matching takes
$7.1\times$ to $8.2\times$); the absence of intervals on individual $K_{95}$ values.

### Ordering

C8 and C9 are rewrites and rank first. C10 and C11 are paragraphs. C12 and C13 are clauses and
table cells. **None of them changes an accept/reject, and Part 3 item 1 does** — the
confidence-ordered reveal at $5$–$16$ steps is already measured and sitting in Appendix G as the
competitor's exchange rate. Making it a real sampler and putting it in the held-out table is the
difference between proposing a rule and proposing a rule that beats the obvious alternative.

## Files to touch

- [example_paper.tex](example_paper.tex) — title and abstract and Findings list (Part 0); §4.1
  (C1, C4); §4.5 (C3); §3 corpora (C5); the box (C2); Limitations (C6); the Introduction's
  unmeasured damage claim (Part 3 item 2a)
- [example_paper.bib](example_paper.bib) — entries for MIMIC-IV, eICU, MovieLens-25M
- **new** `scripts/make_clinical_table.py` → family-matched per-$K$ aggregates from
  `e24_downstream_mimic.csv`, per-seed values, and both index definitions (per-visit maximum and
  record union); run with `~/miniconda3/envs/longehr/bin/python` from the repo root
- **new** `scripts/refit_threshold.py` → the exponent at 90/95/99% and under both estimators (C7)
- **new** `scripts/traceability.md` → one row per number in the body: file, column, aggregation.
  The previous submission carried `revision_notes/traceability_audit.md`; it is under `old/` with
  no replacement.
- [scripts/check_readability.py](scripts/check_readability.py) — extend per Verification
- `src/eval.py` and downstream consumers — rename the train-on-synthetic metric

The paper moved to `latex/` after this list was written; the two links above resolve from
`paper1/latex/`. For Part 4:

- [latex/example_paper.tex](latex/example_paper.tex) — §4.2 title, boxed equation and threshold
  paragraph, and Table 1 row 1 (C8); §4.5 opening, the abstract's ``buy nothing across sets'' and
  Finding 3 (C9); §4.1's C1 paragraph (C10); §4.1 premise and the Introduction (C11); the four
  clauses of C12; the cells of C13
- **new** `scripts/refit_bands.py` → the C8 table: the fit under each band subset and the cluster
  bootstrap over corpora, from `e13_mladder_*_k95.csv`. Reuse `refit_threshold.py`'s fitter so the
  two sensitivity analyses cannot drift apart
- [scripts/traceability.md](scripts/traceability.md) — repair the two wrong provenance rows, drop
  the false *family-matched* label on the $0.976$ row, and record the Bernoulli anchor where the
  body uses it rather than only in the row for the figure table

## Verification

1. Build resolves every citation and reference.
2. **Language.** No term from the left column of *Language* appears in the body, and every
   quantity has a plain-English gloss within one sentence of first use. Extend the existing purge
   check with the full left column, and add a check that every `.bib` key naming a corpus is cited
   in the body — an uncited entry raises no build warning, which is how C5's problem survived.
3. **Takeaway trace.** Every added passage is tagged T1, T2 or T3 in the plan and traceable to a
   clause of the takeaway sentence. Anything untaggable does not go in.
4. **Traceability.** Every number added to the body appears in `scripts/traceability.md` with its
   source file, column and aggregation.
5. **Family matching.** No per-$K$ aggregate mixes decode families: assert that the set of
   `(decode_order, family)` values contributing to each $K$ is identical across $K$, or state the
   composition in the caption. Applies to the privacy table as well as C1.
6. **Contradiction check.** Every new body claim is checked against the appendix paragraph it
   summarises — in particular that no body sentence is stronger than the appendix it points at.
7. **Formula check.** Any rule printed in the body is the fitted rule with its prefactor, not a
   mnemonic, spot-checked at both ends of the corpus range ($m = 2.14$ and $m = 11.82$).
8. **Measured-outcomes check.** Grep "phenotyping" and "risk modelling" across the whole body,
   Introduction included; each must appear with a measurement or inside an explicitly hypothetical
   clause.
9. **Two-reader test, at the intended ratio.** Give a general ML researcher the title, abstract
   and box, and a clinical researcher the same three. The general reader must state the claim
   without using a clinical fact and without describing the paper as being about health records;
   the clinical reader must name one concrete change to their pipeline. If the general reader
   needs the domain to explain the contribution, Part 0 has failed; if the clinical reader finds
   nothing to do, C2 has failed. Both failures are recoverable, but they are recovered in
   opposite directions, so run this before the final trim rather than after.

Five more, added after the 2026-08-15 audit. Items 10–12 exist because item 5 passed while three
family-pooled numbers stayed in the body: the check was written against the two tables the plan
named, not against the rule the plan stated.

10. **Family matching, exhaustively.** Extend F5 from the category-count and privacy tables to
    *every* per-$K$ number in the body. Mechanically: for each quoted value, assert that the set
    of `(decode_order, family)` rows behind it is constant across $K$, or that the body states the
    exception at the point of use. The three that currently fail are §4.3's group prevalence
    ($0.976$ pooled against $0.961$ matched), §4.5's cross-visit and field ranges, and the
    $0.584$ one-step anchor.
11. **Provenance round-trip.** For every row of `scripts/traceability.md`, load the named file,
    apply the named aggregation, and assert the result matches the number printed in the body.
    Both wrong rows found by the audit would have failed this on the first run, and the check is
    cheaper to write than the table it validates.
12. **Figure/text agreement.** Every number the body quotes from a figure must equal the value in
    that figure's `_table.csv`. This is what separates the deliberate Bernoulli lead from a typo.
13. **Prescription sensitivity, not just exponent sensitivity.** Any budget the body prescribes is
    reported at all three thresholds. The exponent's sensitivity is already in Appendix C; the
    budget's ($2.90 / 3.97 / 8.18$ at $m = 11.82$) is nowhere, and the budget is what the box
    tells people to type.
14. **Band admissibility.** No band enters the fit whose fitted $K_{95}$ exceeds the largest
    effective step count realised in it, and none whose endpoint range fails the noise-floor ratio
    the corpus curves are held to. Synthea's `1-2` band fails the first ($2.479$ against $1.09$)
    and MIMIC-III's fails the second.

---

## Numbers

Provenance for everything quoted above, and the traps in the source files.

**The category-count result must be read family-matched.** `e24_downstream_mimic.csv` has six rows
at $K{=}1$ and three each at $K{=}4$ and $K{=}39$: the extra rows are the second decode family
(`e25_privacy_mimic.csv` labels them `bernoulli` / `categorical`; the higher $K$ arms exist only
as `categorical`). Averaging all six mixes two arms the paper reports separately on purpose, and
it is the same class of confound the paper is built to remove.

| decoding steps | count KS vs real | co-occurrence agreement | mean categories |
|---|---|---|---|
| 1 (one shot, matched family) | **0.0319** ← best | 0.624 | 2.91 |
| 4 | 0.0341 | 0.913 | 2.85 |
| 39 (fully sequential) | 0.0376 ← worst | 0.924 | 2.82 |
| *1 (other decode family, off-axis)* | *0.0279* | *0.715* | *3.03* |

Real mean $3.00$. Matched gap $0.0057$, about $2.0$ seed SD (seed SD at $K{=}39$ is $0.0028$).
Seed 1 inverts: $0.0334$ at one step against $0.0325$ at four. It is the off-axis family that is
best on all three seeds. The index on disk is `groupby("pid").n.max()` — a per-visit maximum, not
a record union.

**Separability of the pairwise check** (from `rk_mimic_random_s{0,1,2}.csv`; these seed SDs
reproduce the paper's stated $0.030$ at one step and $0.0062$ at full sequence exactly):

| steps | mean agreement | seed SD | gap to previous | gap / SD |
|---|---|---|---|---|
| 1 | 0.5652 | 0.0301 | — | — |
| 2 | 0.8429 | 0.0118 | 0.2777 | **23.6** |
| 3 | 0.8860 | 0.0098 | 0.0431 | **4.4** |
| 4 | 0.9001 | 0.0074 | 0.0141 | 1.9 |
| 5 | 0.9064 | 0.0069 | 0.0064 | 0.9 |
| 6 | 0.9102 | 0.0067 | 0.0037 | 0.6 |
| 7 | 0.9125 | 0.0064 | 0.0023 | 0.4 |
| 8 | 0.9139 | 0.0055 | 0.0014 | 0.3 |
| 16 | 0.9173 | 0.0059 | 0.0034 | 0.6 |
| 32 | 0.9175 | 0.0057 | 0.0003 | 0.05 |
| 39 | 0.9175 | 0.0062 | 0.0000 | 0.0 |

Every adjacent gap from five steps up is under one seed SD. The check resolves the axis below the
knee and is flat above it.

**External weights** (`e22_halo_sweep.csv`): one row per block size, `gen_seed=0` throughout.
Block 2 scores $0.8056$ against block 1's $0.7993$ and block 4's $0.8009$ — the published sampler
being beaten by an intermediate arm is the tell that the three are inside run-to-run noise. Items
per visit drift $10.78 \to 9.79$ across the sweep. Hence "no measurable change at this cohort
size", never "same quality" and never "statistically indistinguishable".

**Cross-visit statistics** (`e26_e27_mimic.csv`): repetition real $0.189$ against $0.054$;
next-visit persistence real $0.368$ against $0.119$. Flat across the axis at $0.0535 \to 0.0556$,
but that one-step endpoint again pools two families whose values are $0.0612$ and $0.0457$ — a
spread three times wider than the range it illustrates. Quote it family-matched.

**Copying** (`e25_privacy_mimic.csv`): $0.0023 \to 0.0043 \to 0.0047$ against a held-out real-data
rate of $0.0069$. The rise is not noise — the largest one-step row is $0.00257$ and the smallest
four-step row is $0.00412$. Never write that copying did not increase; write that it increased and
stayed below the real-data rate, on instruments at their floor.

**Rare-item bands** (Appendix D): $5.5$–$14.6$, in the appendix's weak form — non-monotone in
rarity, different peak bands on the two corpora, no bootstrap intervals, and a raw-versus-corrected
estimator disagreement of $37.9$ against $8.52$ on the rarest band.

**Strata composition** (for C-ii): $8$ MIMIC-III $+$ $8$ MIMIC-IV $+$ $7$ eICU $+$ $5$ Synthea
$= 28$.

### Added by the 2026-08-15 audit (Part 4)

Everything here was recomputed from the CSVs with `~/miniconda3/envs/longehr/bin/python` from the
repo root. The baseline refit matches `images/fig2_law_fit.json` to five decimals, which is what
licenses the rest.

**Band-subset and cluster refits** (C8), from `e13_mladder_*_k95.csv`, `K95_phi`, log-log least
squares with a $2000$-resample bootstrap: see the table in C8. The cluster bootstrap resamples the
four corpora with replacement rather than the $28$ bands. Point estimate is unchanged at $0.427$;
the interval widens from $[0.29, 0.58]$ to $[0.22, 0.61]$.

**Prescription across thresholds** (C8), from `c7_threshold_refit.csv`, columns
`budget_at_m_11_82` and `budget_at_m_2_14`:

| threshold | $m = 2.14$ | $m = 11.82$ |
|---|---|---|
| $90\%$ | 1.68 | 2.90 |
| $95\%$ | 1.91 | 3.97 |
| $99\%$ | 2.54 | 8.18 |

**Cross-visit statistics, family-matched** (C9), from `e26_e27_mimic.csv`. The file has no
`family` column; the $K{=}1$ categorical arm is the low-`code_recurrence_syn` triple, which
matches the split `e25_privacy_mimic.csv` labels explicitly. Values and seed SDs are in C9's
table. The density confound is discharged by `rk_mimic_random_s*.csv`: codes per visit is
$11.41$–$11.45$ across the whole $K$ grid, so the rise is not an emission-density artifact.
Pooled, the largest span across $K$ of any statistic in the file is $0.0100$ — which is how the
body's ``no more than $0.010$'' came to be exactly at its own bound.

**Group prevalence, pooled against matched** (C13), from `c1_clinical_mimic.csv`,
`group_prevalence_pearson` at $K{=}1$: pooled $0.9761$, categorical $0.9605$, Bernoulli $0.9918$.
The body and Figure 4 print the pooled value.

**The field table** (C11), `e10_field_mimic.csv`: HALO at $45{,}027$ visits scores
$\varphi = 0.9117$ and rates $0.9905$ — this is the body's $0.912 / 0.991$, *not*
`e22_halo_sweep.csv`, whose block-1 row is $0.7993 / 0.9894$ at $\sim$5{,}100 visits. PromptEHR
scores $\varphi = 0.0334$, rates $0.1590$, $83.6\%$ empty visits. The three scrambled nulls are
rows $52$–$54$ of the same file: $(0.9926, 0.1098)$, $(0.9975, -0.0023)$, $(0.9978, 0.1372)$.

**Low-$m$ band pathology** (C13), from `e13_mladder_{synthea_covid_10k,eicu,mimic}.csv`, column
`K_eff`:

| corpus / band | $\bar m$ | realised $K_{\text{eff}}$ | fitted $K_{95}$ | $\varphi$ across the sweep |
|---|---|---|---|---|
| Synthea `1-2` | 1.121 | $\{1.00,\ 1.09\}$ | **2.479** | $0.556$, then flat scatter $0.905$–$0.961$ |
| eICU `1-2` | 1.441 | $\{1.00,\ 1.43\}$ | 1.486 | $0.152$, then flat $\approx 0.984$ |
| eICU `3-4` | 3.409 | $\{1, 2, 3, 3.40\}$ | 1.792 | $0.151 \to 0.959$, then flat |
| MIMIC-III `1-2` | 1.724 | $\{1.00,\ 1.72\}$ | 1.067 | never leaves $0.006$–$0.180$ |

The first two report a budget above the largest step count the band ever realises; Synthea's is
above the hard per-visit cap of $m \le 2$ as well.

**Curve-form winners across the $28$ bands** (C12): power $22$, coverage $4$, exponential $2$.
Three forms, which is what §3 says and what §4.6 contradicts.
