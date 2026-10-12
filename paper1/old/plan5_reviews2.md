# Reviews of `paper1/latex/main.pdf` — ML4H 2026 Proceedings Track (round 2)

**Reviewed:** `main.pdf` compiled 2026-09-04 02:15, 22 pp (8 pp body, 2 pp references, 12 pp appendices A–O).
**Stance:** harsh but fair. Every criticism below is tied to a line number (Lnnn), table or figure of this PDF.
**Format:** two simulated reviewer personas in the ML4H review form, then an AC-style synthesis and a
line-level nit table. The two personas exist because this paper will be read by both an ML methods
reviewer and a clinical-ML reviewer, and they will object to different things.

---

## Review A — methodological reviewer (generative modelling, evaluation)

### Summary

A generator that emits a set of diagnosis codes must decide how many chunks to emit them in; codes in the
same chunk cannot condition on each other. The paper trains one any-order masked code head (history encoder
+ code head, 11.7M parameters, L236–264) so that the number of decoding steps `K` becomes a decode-time
setting on a single checkpoint, then measures quality along the whole axis from `K=1` (mean-field) to
`K=m` (one code per step). Quality is a rate-controlled pairwise co-occurrence correlation over the 200 most
frequent codes (Eq. 1); the *step budget* `K95` is the fewest steps recovering 95% of the one-shot to
fully-sequential gap (Eq. 2). On MIMIC-III, MIMIC-IV, eICU and Synthea-COVID, with MovieLens as a
non-clinical control, the paper reports: (1) the budget is about four at MIMIC scale and grows sub-linearly
with codes per visit, `K95 = 1.38 m^0.43` fitted on 28 visit-length bands (Eq. 3), with corpus-specific
exponents and a leave-one-corpus-out error of about 1.43×; (2) per-code-rate metrics cannot see any of this,
and a column-permuted null outscores every published generator on prevalence correlation; (3) one pairwise
co-occurrence check separates one-shot from multi-step decoding. On held-out likelihood the budget roughly
doubles. Sublinearity fails on MovieLens.

### Contribution type

General (empirical measurement / evaluation methodology). No new architecture, task or clinical application.

### Strengths

1. **The measurement design is the right one and it is the paper's real contribution.** One checkpoint,
   `K` chosen at decode time (L96–100, L246–247), removes the architecture/seed/training-budget confound that
   every previous one-shot-versus-autoregressive comparison of record generators carries. Figure 1(a) states
   it cleanly.
2. **Pre-specified analysis discipline.** Six gates including an exactly-solvable Ising self-test
   (max |R_model − R_exact| = 0.0066, L989–998), a negative control that fails against the training reference
   and passes against held-out (L999–1010), three functional forms chosen by fit error (L211–218), and
   sensitivity tables that vary threshold, estimator and band set end to end (Tables 4–6). The band-size
   confound is tested by adjustment rather than waved away (L1125–1144).
3. **The paper reports against itself.** Common slope rejected (F(6,20)=3.46, p=0.016, L423–425); eICU's
   spendable-band interval includes 1 (Table 2); an adaptive sampler tuned on the target corpus beats the rule
   on every column (Table 7 last row, L545–549); privacy instruments are at their floor (L604–612); MovieLens
   has no knee (Section 4.3).
4. **The external check on documented clinical associations** (Appendix J, Figure 4, Table 1), fixed before
   any cohort was scored, is the most convincing evidence that the collapse is real and not a property of
   the authors' own metric.
5. **Held-out prediction is leave-one-corpus-out**, not interpolation (L499–509), and the direct rival
   (confidence-adaptive sampling) was built and run rather than dismissed (L519–544).

### Weaknesses (major first)

**W1. The one-shot end of the axis is a mean-field head, and no published one-shot generator is ever
scored on co-occurrence.** The abstract (L12–13) says one-shot emission "gets every marginal right and every
combination wrong" and the intro (L90–94, bold) says every published generator sits at one of the two ends
of *this* axis. But the backbone has "no latent variable" (L236–237). medGAN, EHRDiff, MedDiff and EHR-Safe
emit in one shot *conditioned on a per-record latent*: codes are independent given `z`, not marginally
independent, and the mixture over `z` can carry arbitrary pairwise structure. Those models are therefore not
at the `K=1` point of this paper's axis; the paper's own `K=1` arm already recovers 0.546 of pairwise
structure through history conditioning alone (Table 1), which is itself a counterexample to "every
combination wrong". Empirically, Appendix D (L954–965) shows that the only published model that received a
co-occurrence score is one scoring 0.912 — an autoregressive model (HALO, L1199–1208) — and the five
one-shot generators were declared "not deployable" because of the 0.5 threshold. Appendix D also gives the
one-line repair (rank decoding, L942–946). Apply it and report co-occurrence for at least medGAN and
EHRDiff. Until then, the claim about *published* one-shot generators is an inference from the authors' own
factorised head.

Related: the "trap" (L322–329 bold; Appendix D L966–986). Those generators were published for
patient-level aggregated records where per-code rates are far above 0.0018; scoring them on per-visit sets
and calling them "not deployable as published" is a unit mismatch, not a defect of the published work. State
the unit each was published for, and phrase this as a warning about transfer rather than an indictment.

**W2. "Predicting" rests on four corpora, two of which cannot distinguish a budget from full
autoregression.** Synthea has 2.14 codes per visit and a budget of 2.19; eICU has 4.04 and 2.33 (Table 8).
With `K` clamped to `min(K, m)` (L1042–1048), those budgets are within about one step of one-code-per-step
for most visits. The sub-linear trend is carried by MIMIC-III and MIMIC-IV: 16 of 28 bands, one institution
(L582–586). The common-slope test rejects pooling; Synthea's exponent interval includes 0 and eICU's spendable
interval includes 1 (Table 2); the leave-one-corpus-out comparison "wins on three of four" with n=4 and no
test (L504–509). The boxed Equation 3 and the title word "Predicting" promise more than this supports. The
hedges (L421–441, L582–594) are honest, but a boxed law and a paragraph explaining why it is not a law sit in
the same section and the reader is left to adjudicate.

Three further points on the fit itself:

- *The power form does not respect `K ≤ m`.* `1.38 m^0.43 > m` for `m < 1.76`, so the rule prescribes an
  unspendable budget on exactly the bands the paper calls unspendable (L1072–1082). A form with `K95(1) = 1`,
  or an explicit clamp, is the principled choice; at minimum discuss why the pre-specified form ignores a
  hard constraint the schedule itself enforces.
- *The clustered interval resamples four clusters.* A cluster bootstrap over 4 corpora has at most 35
  distinct resamples; the interval `[0.22, 0.61]` the body quotes (L404, Table 2) has unknown coverage. Say
  so, or use a method with known small-cluster behaviour (wild cluster bootstrap, or report the four
  per-corpus fits and stop).
- *"Confound-free" bands (L107; Fig. 1c and Fig. 2 captions).* Visit length is not randomly assigned. Long
  visits are sicker patients with longer histories, so the conditioning regime is not fixed across bands, and
  coding practice changes with length of stay. "Single-corpus" is the defensible word. Bands of visits with
  1–2 codes also contain almost no pairs, so the low-`m` end of the fit is scored on nearly empty
  co-occurrence matrices.

**W3. Synthea is a rule-based simulator, not clinical data.** Its co-occurrence structure is whatever the
Synthea modules encode. Including it as one of "four clinical corpora" in a fit whose justification is that
clinical associations are "documented independently of any generative model" (L64–71) is inconsistent.
Report the pooled fit and Table 7 without Synthea, or move it to the control role MovieLens plays.

**W4. Practical significance is small, and the paper concedes it.** Full autoregression costs 43.3 s per
10,000 patients (L602–604); the whole span is 3.8–47.1 s (Table 3). For this model a practitioner should
simply autoregress. The efficiency case is deferred to models "one to three orders of magnitude larger"
(L576–578) that were not run, and the 4× width sweep shows the budget *falling* with capacity (4.31 → 3.63,
Table 9), so the extrapolation runs against the rule mattering more at scale. The HALO speed-up
(2039 s → 548 s, L1211–1213) is one seed on 5,100 visits with an admitted quality-resolution problem
(L1213–1216). The scientific content — how much within-set structure needs sequential decoding — is real.
The practitioner framing of Table 3 and the abstract oversells it.

**W5. The held-out likelihood instrument is never defined.** Budgets are "read off held-out likelihood"
(L474–498; Table 8 last column) but nowhere is it stated how the likelihood of a set under a `K`-block
schedule is computed: which codes go in which block, whether the within-block probability is a product of
renormalised categoricals (order-dependent), whether it is averaged over random partitions, and whether the
quantity is an exact likelihood or a bound. Half of the paper's numbers rest on this instrument. Give the
formula.

**W6. "Pre-registered" (18 occurrences) with no registration.** No OSF/AsPredicted link, timestamp or hash
appears anywhere in the paper. Without one the word means "pre-specified by the authors", which is what
should be written. Claiming pre-registration without a registry damages the credibility of everything
else, including the genuinely careful gates in Appendix E.

**W7. Related work misses the literatures that already measured this axis.** Non-autoregressive MT named
"items committed together cannot condition on each other" the multimodality problem (Gu et al. 2018), and
Mask-Predict (Ghazvininejad et al. 2019) and MaskGIT (Chang et al. 2022) plotted quality against the number
of parallel-decoding iterations and found small budgets; MaskGIT's confidence-ordered reveal *is* the
"confidence-adaptive sampler" of L519–544 and is not cited. In multi-label learning, binary relevance versus
(probabilistic) classifier chains (Read et al. 2011; Dembczyński et al. 2010) is exactly one-shot versus
sequential set emission. The metric "belongs to the pairwise-correlation-difference family" (L914–916), yet
L370–372 claims "no existing benchmark suite contains it"; pairwise correlation difference (Goncalves et al.
2020) is standard and Yan et al. 2022's suite carries a column-wise correlation metric, both differing from
Eq. 1 only in aggregation. State precisely what is new (Pearson over pairs of phi coefficients, rate
control, count matching, the gain-over-null form) or drop the novelty sentence. "Nobody noticed" (L79) is
unfair to medGAN's dimension-wise prediction metric and to Yan et al. 2022, whom the paper itself credits
with the observation two pages later (L171–173).

**W8. The metric scores only the 200 most frequent codes (L186).** MIMIC-III has 6,519. Appendix I shows
rarer frequency bands need 5.5–14.6 steps on the other estimator (L1267–1268, Fig. 3), and the two estimators
disagree by 4.4× on the rarest band (37.9 vs 8.52, L1280–1282), which says `K95` is ill-conditioned where the
curve is flat, not merely noisy. So "about four" is a statement about the head of the vocabulary. The
abstract and Finding 1 do not say so, and rare-code combinations are where identifiability and clinical
interest live by the paper's own account (L1354–1359).

**W9. Clarity is well below what this content needs.** The body carries 33 bold spans (80 in the whole paper), most of them sentence
fragments, section titles that are full sentences (4.1 is fourteen words), and aphorisms in place of claims
("Health records are the instrument, not the subject", L16–17; "the measurement is the contribution",
L636; "priced error", L11). The abstract never says "diagnosis codes" or "EHR" until sentence 7 and never
gives the held-out error. Two decode families share tables with different anchors (Table 8's one-step column
is Bernoulli, its budgets categorical), which is why Appendix M has to exist. `m` is codes per visit in Eq. 3
and "one code per step" in `Q(m)` of Eq. 2; for a band, `m` varies per visit. The Setup section (L177–264)
is the clearest part of the paper; the rest should be written the same way.

**W10. Reproducibility gaps.** Band construction (edges, quantiles, why 5/8/8/7 bands per corpus) is never
defined. Preprocessing is absent: MIMIC-IV mixes ICD-9 and ICD-10 (vocabulary 9,144 — mapped or not?), eICU
has free-text diagnosis strings and an ICD-9 column, Synthea's 178-code vocabulary is unspecified. How the
200 most frequent codes are chosen (real or synthetic frequency) and how `phi_jk` is handled when a code
never appears in the synthetic cohort is not stated. Training seed is 1 everywhere except MIMIC-III (3).

### Scores

- Quality: 3 (good) — careful, but W1 and W5 are holes in the evidence, not the prose.
- Clarity: 2 (not good)
- Significance: 2 (not good) — for the venue; see W4 and Review B.
- Originality: 2 (not good) — the protocol is a clean instantiation of an existing axis; the metric is a
  variant of an existing family.

### Questions for the authors

1. Re-score medGAN and EHRDiff with the rank decoding of Appendix D and report co-occurrence at matched
   cohort size. Does any published one-shot generator score near 0.55, or near 0.137?
2. What are the pooled exponent, its interval, and Table 7 without Synthea?
3. Write out the held-out likelihood at `K` blocks. Is it exact, a bound, or an average over partitions?
4. Is there a public registration for the "pre-registered" gates? If not, will you change the word?
5. Why does the one-step Bernoulli score *fall* with head width (0.624 → 0.619 → 0.587, Table 9)? A wider
   head being worse at one step is unexpected and is not discussed.
6. What corpus property explains the exponent? The Chow–Liu statistic failed (L510–514). Have you tried the
   fraction of within-visit mutual information explained by history, or the conditional entropy of the set
   given history?
7. Does the top-200 restriction or the cohort-size non-convergence (L296–300) move `K95`, not just the
   level? Show `K95` at 100/200/500 codes and at 10k/25k/47k visits on MIMIC-III.
8. Your `K=m` ceiling is 0.918 against real data at 1.0. How much of that gap is finite-sample bias of
   `phi` at this cohort size, versus the model? Score real-versus-real at the same cohort size.

### Limitations

Section 5 is candid on scope. It omits: the top-200 restriction; the mean-field `K=1` end versus
latent-variable one-shot models; single training seed outside MIMIC-III; the four-cluster bootstrap; and the
pre-registration wording.

### Rating

**4: Borderline accept.** The protocol and the self-reporting discipline are worth having in the
proceedings. The paper as written overclaims in its framing (W1, W2, W6, W7) and is hard to read (W9). All
of that is fixable in a revision without new training; W1 needs one re-scoring experiment.

**Confidence:** 4.
**Ethical concerns:** none.
**Formatting concerns:** Appendix A "Changes from the previous submission" (L841–866) references an earlier
submission and withdrawn claims; check venue policy on referring to prior submissions and on anonymity, and
in any case reviewers should not be asked to read it. Figure 2 legend and annotation are unreadable at print
size; Figure 7 uses code identifiers as series labels; Figure 5 duplicates the Appendix K table.

---

## Review B — applied / clinical-ML reviewer

### Summary

The paper asks how many decoding steps a synthetic-EHR generator needs to reproduce which diagnosis codes
co-occur within a visit, shows that the per-code metrics the field uses cannot detect the answer, and finds
that about four steps suffice at MIMIC scale, with a rule of thumb that grows with codes per visit. The
authors present health records as the measuring instrument rather than the subject.

### Strengths

1. The disease-association check (Figure 4, Table 1) is the kind of evidence a clinical reader trusts:
   twenty Elixhauser/Charlson pairs, fixed before scoring, collapsing at one step and recovering by four.
2. Table 3 (Appendix C) is the right deliverable: a question-and-answer list a practitioner can act on.
3. The authors are honest about what did not work (Section 5, Appendix K, Section 4.3).

### Weaknesses

1. **Why ML4H?** The abstract says health records "are the instrument, not the subject" (L16–17) and the
   conclusion repeats it (L634–636). The health contribution is real but hidden: synthetic-EHR generators are
   being validated with metrics that a column-shuffled null beats (L313–329), and the paper supplies the
   fix. Lead with that. As framed, an AC will ask why this is not at a general ML venue.
2. **Readability.** Sentences a clinical reader cannot parse on first pass: abstract L8–11 ("grows
   sublinearly early with set size, so one corpus statistic anticipates it before training with a priced
   error"); L120–123; L442–451; L454–460. Bold is used on fragments, not claims. Section headings are
   sentences. Most paragraphs open with a slogan and close with a qualification, so the reader learns the
   claim and its retraction in the same breath and cannot tell which the authors mean.
3. **Headline number versus recommendation.** The abstract and Finding 1 say "about four"; Table 3 says
   "round up — doubling is the rule, not a hedge" and the likelihood budget is 9.26 at MIMIC-III scale
   (Table 8). If the recommendation is eight, the abstract should say eight. A reader who stops at the
   abstract leaves with half the paper's own advice.
4. **No utility.** No phenotyping, no risk model, no train-on-synthetic task (L356–359 states this). For a
   health venue, one utility curve against `K` (e.g. train-on-synthetic mortality or comorbidity-index
   AUROC on real test data) would show whether the co-occurrence gap at one step changes anything a
   clinician uses. Without it, the finding is that a fidelity metric moves; the paper's own privacy
   instruments have no dynamic range (L1379–1387), so the fidelity–privacy trade-off promised at L1354–1360
   is not measured either.
5. **The accusation against published generators** (L322–329; Appendix D) reads as "published methods are
   broken". They were built for per-patient records; on that unit the 0.5 threshold is not a trap. Rephrase
   as a transfer warning.
6. **Structure.** Table 3 is the most useful object in the paper and it is in an appendix; Table 7 (the
   held-out prediction, the paper's "Predicting" claim) is also in an appendix. Table 2 or the boxed
   equation could go the other way.
7. **Figures.** Figure 1 is good. Figure 2 is unreadable at print size and its annotation says "square
   root" where the body says not to use the square root. Figure 3's y-axis label says "K95 for that band"
   while L1277–1279 say it is not a per-band step budget. Figure 4's caption says associations "collapse
   toward zero" while Table 1 says 0.747 of the strongest survive at one step and the points show a 2–4×
   shrinkage; the verb outruns the number.

### Scores

Quality 3 · Clarity 1 (poor) · Significance 2 · Originality 2

### Questions

1. What does a clinician or a data-sharing office do differently after reading this? One paragraph, no
   numbers.
2. Does any downstream model trained on the `K=1` cohort perform worse than one trained on the `K=4`
   cohort?
3. Which of the four corpora would you tell a hospital with 6 codes per visit to trust: the rule (2.98), a
   constant 4, or 8?

### Rating

**3: Borderline reject.** Technically careful, but for this venue the health payoff is understated by
design, the practical stakes are seconds of compute (L602–604), and the writing will lose most of the
audience before page 3.

**Confidence:** 3.
**Ethical concerns:** none.

---

## AC-style synthesis

**Consensus.** The measurement protocol (one checkpoint, `K` at decode time) is sound and the analysis
discipline is above the venue norm. The paper is overwritten and overclaims in its framing. The "predicting"
leg is thin (n=4 corpora, two of them near full autoregression, pooling rejected). No published one-shot
generator is actually scored on the paper's own metric. The likelihood instrument is undefined in the text.

**What would flip the decision, ranked by value per hour:**

1. **Re-score two published one-shot generators on co-occurrence with rank decoding** (Appendix D's own
   repair). No training. Closes W1 either way: if they score near 0.14 the intro claim stands on published
   models; if they score near 0.55 or higher the intro claim must change to "mean-field heads".
2. **Rewrite the framing sentences.** Remove "nobody noticed" (L79), "every combination wrong" (L12–13),
   "confound-free" (L107 and captions), and change "pre-registered" to "pre-specified" throughout unless a
   registration exists. Unbox Eq. 3 or box it with its clustered interval and held-out error. Put the
   doubling recommendation and the top-200 scope into the abstract.
3. **Report the pooled fit and Table 7 without Synthea.** One regression.
4. **Define the likelihood at `K` blocks, the band construction and the preprocessing.** Half a page of
   appendix.
5. **Add the missing related work** (non-autoregressive MT / Mask-Predict / MaskGIT; classifier chains;
   pairwise correlation difference) and reconcile L370–372 with L914–916.
6. **Cut bold to claims only, and turn section titles into noun phrases.** This is the change that moves
   Review B from 3 to 4.
7. *(stretch)* One utility curve against `K` on MIMIC-III.

**If only items 1, 2 and 4 are done, the likely outcome is accept; if none are, the likely outcome is
reject on framing with the protocol praised in the meta-review.**

---

## Line-level nits and internal inconsistencies

| Where | Issue |
|---|---|
| Fig. 1(b) "3.7", Table 8 and L1524 "3.74", Table 5 and L1447 "3.97", Table 3 "3.99" | Four values for the MIMIC-III budget. 3.99 is `1.38·11.82^0.43` with rounded coefficients; 3.97 with unrounded. Pick one and say which is measured and which is predicted. |
| Table 2 and Table 6 `[0.29, 0.56]`; Table 4 `[0.29, 0.57]`; Table 5 and Fig. 2 `[0.29, 0.58]` | Three intervals for the same pooled exponent. Fix the bootstrap seed or explain. |
| Fig. 1(c) legend "square-root growth"; Fig. 2 annotation "grows as the square root" | Contradict L446–449 and Table 3 ("use the fitted rule, not the square root of m"). |
| Fig. 3 y-axis "K95 for that band" | Contradicts L1277–1279 ("not a per-band step budget"). Band-0 annotations "366k/2319k" overlap. |
| Fig. 4 caption "collapse toward zero" | Table 1: 0.747 of the strongest survive at one step; points show 2–4× shrinkage. |
| Fig. 5 | Three points; duplicates the table at L1361. Drop one. |
| Fig. 7 legend | `synthea_covid_10k`, `mimic_iv`: code identifiers as labels. |
| Table 9 one-step column | Bernoulli arm, decreasing with width; L1167–1169 quotes 0.546 (categorical) which is not in the table. |
| L296–300 vs L1130 | "No two numbers compared across cohort sizes", yet bands of 750–67,010 visits enter one regression. The adjustment at L1133–1139 is the answer; say so in the body. |
| L602–604 "43.3 s per 10,000 patients" vs Table 3 and L1535 "3.8–47.1 s" | Name the corpus for 43.3 s. |
| Eq. 2 `Q(m)` | `m` is per-visit code count elsewhere; here it means the fully-sequential arm. Use `Q(∞)` or `Q_full`. |
| L186 "200 most frequent codes" | Frequency in real or synthetic data? What happens to `phi_jk` when `p_j^syn = 0`? |
| L1206–1208 "only moves 0.989 → 0.919" | A 0.07 drop is ten times the three-seed spread quoted elsewhere (0.006, L1532); "only" is relative to the 0.76 collapse and should say so. |
| Table 7 "+ a corpus dependence statistic … Spearman −1" | Interesting and unexplained: a second statistic that ranks corpora exactly backwards. One sentence on why. |
| L32–52 Data and IRB statements | Both required by the template; fine. The IRB paragraph need not re-list the corpora. |
| References | "Mimic-iii" (Johnson 2016), "circulation" (Goldberger 2000), "Best Paper Award" and "Oral" inside bib entries (Lou 2024; Nie 2025), venue capitalisation inconsistent. |
| Appendix A | References a prior submission and withdrawn claims. Anonymity and venue-policy risk; not reviewer-facing. |
| Section 4.1 title | Fourteen words. |
| L219–221 "11 codes into 3 blocks gives [4, 4, 3]" | Fine, but state which codes go in which block: the block is a size, not a partition of a set, and the text reads as if it were the latter. |

---
---

# Part II — Rebuttal and revision plan

> **Status, 2026-09-04 (applied in `latex/main.tex`; backup at `latex/old/main_2026-09-04_pre_plan5r2.{tex,pdf}`).**
> Body ends p. 8, 25 pp total, 0 overfull, `scripts/check_readability.py` all green.
> Done: A1 Tier 0 (latent one-shot point in App. D, §4.1, Limitations); A1 Tier 1 run — medGAN retrained
> at the per-visit unit does **not** fit the marginals (rate correlation 0.43 ± 0.14, co-occurrence
> 0.07 ± 0.03 at rank decode; its own decode emits >1,000 codes/visit), reported in App. D as a failed
> transfer, not placed on the axis; A2 (clinical-only refit: exponent 0.49, clustered [0.31, 0.61],
> LOCO 0.363, F(4,17) = 2.82, p = 0.058 — Table 5, Table 7, §4.2, App. E); A3 (constrained forms 0.56
> [0.52, 0.61] and 0.54 [0.30, 0.78] — Table 5, App. E); A5 (TSTR mortality: 0.768 → 0.778 → 0.785
> accuracy, 0.814 → 0.828 → 0.829 AUROC at 1/4/39 steps vs 0.824/0.883 real — §4.1, App. H);
> B1–B16 all applied (abstract 170 words / 1 decimal; "pre-registered" → "pre-specified"; Appendix A
> removed to `latex/old/app_changes_removed_2026-09-04.tex`; new preprocessing/bands appendix; six bib
> entries; one exponent interval per estimator — band-resampled [0.29, 0.57] only in Tables 4–5,
> clustered [0.22, 0.61] elsewhere, via a sorted bootstrap in `make_fig2_law.fit_law`; Figures 1(b,c),
> 2, 3, 7 regenerated, Figure 5 dropped). A4 (top-k 100/200/500, `scripts/topk_sensitivity.py`,
> c12 files): the budget **grows with the scored vocabulary** — 2.82 / 3.69 / 5.59 steps, per-seed
> spreads 0.12 / 0.08 / 0.21 — so Limitations now states it as a measured limit ("scored on 100 to
> 500 codes the budget doubles") and App. E carries the paragraph plus the 0.941 real-vs-real ceiling
> at 23k visits (Q8). Added at the user's request the same day: a per-step fidelity table in §4.1
> (`tab:fidelity`, `scripts/make_fidelity_table.py`, c14 files) — rates over all codes and over the
> 200 scored codes, co-occurrence, distinct codes reached (5,017 → 5,621 of 6,519), codes per visit
> (3% under real), zero out-of-vocabulary codes — with its rate/co-occurrence columns read from the
> same nine-run pool as Table 1 and Figure 1(b). Table 1's caption was wrong about its own rate
> metric (patient-level over the whole vocabulary, not top-200) and is fixed.
>
> **Part C integrated, 2026-09-04** (the track has no author response, so the arguments went into
> the text). W4: Limitations now states that the result is how much within-set structure needs
> sequential decoding, measured on one checkpoint, with the efficiency corollary scoped to samplers
> at the scale of published weights (3.7×, App. HALO). W2: Limitations says the three real corpora
> are, to our knowledge, the public de-identified hospital datasets with per-visit diagnosis sets at
> this scale; §4.2 now calls the pooled fit "a transfer rule with a stated error rather than a law".
> Q8: §4.1 points to the finite-sample ceiling paragraph in App. E. W3, A-W1 and B-4 were already in
> the text through A2, A1 Tier 1 and A5; B-6 has no text counterpart. Paid for by cutting duplicates
> only: the conclusion's restatement of Finding 2, the four-clusters remark repeated from §4.2, the
> §4.3 aside in Limitations, and the rival paragraph's closing aphorism (a B11 item). Body still ends
> p. 8, 25 pp, 0 overfull, 0 undefined, check script green (built with `module load texlive/2024`);
> backup `latex/old/main_2026-09-04_pre_partC.{tex,pdf}`.

**Written 2026-09-04 against the reviews above. Deadline 2026-09-10.** Everything below was checked
against the repo: which CSVs, checkpoints and scripts already exist decides what is free, what is an
afternoon, and what is out of reach this week.

## Ground rules

1. **The trend stays the headline.** Finding 1, the abstract and Section 4.2 keep the sub-linear budget as
   the result; wording softens, nothing demotes (user decision, 2026-09-04). Every change below serves
   that, or serves credibility of everything else.
2. **Body gate is 8 pages** (the check script allows 9; the submission gate is 8, camera-ready gets +1).
   Every body line added is paid for in the same subsection. Appendix space is free.
3. **`scripts/check_readability.py` binds.** Abstract ≤ 170 words and ≤ 3 decimal numbers (check 6); a
   budget phrase must precede any blindness phrase in the abstract, Finding 1 and the Figure 1 caption
   (check 17); the body must print the boxed rule as `K_{95} = a · m^{b}` and quote 1.91 and 3.99 at the
   two ends (check F7); the bare square root must never be printed as the rule (F7b); the body may not
   contain the PURGE words (Elixhauser, Charlson, comorbidity index, nnaar, LOCO, MLE, seqsyntab, e13,
   …); "phenotyping" and "risk model" need a hedge within 700 characters (F8). Draft wording below
   respects all of these; re-run the script after every edit.
4. **No number is compared across cohort sizes** (L296–300). New placed points carry their cohort size and
   a placement caveat, as `tools/e10_place_field.py` already enforces.
5. **Compute available:** GPUs 2, 4 and 5 are idle A6000s. Nothing below needs more than one for an
   afternoon.

## Triage: every review point, its disposition

| # | Point | Disposition | Cost | Where |
|---|---|---|---|---|
| A-W1 | No published one-shot generator scored on co-occurrence; mean-field K=1 end | **Run** (Tier 0 free, Tier 1 half day) + **change** wording | see A1 | App. D, §4.1, abstract, intro |
| A-W2 | "Predicting" on n=4; boxed law; K ≤ m; 4-cluster bootstrap; "confound-free" | **Change** wording; **run** two CSV-only refits | 1 h | §4.2, Tables 5–6, captions |
| A-W3 | Synthea is a simulator | **Run** clinical-only refit as a robustness row; **argue** | 30 min | Table 5, §5 |
| A-W4 | Practical significance is seconds | **Argue**; one sentence in §5 already says it | 0 | rebuttal |
| A-W5 | Likelihood at K undefined | **Change**: one body sentence + formula in appendix (it exists in `code/_schedule.py`) | 20 min | §3, App. E |
| A-W6 | "Pre-registered" without registry | **Change** to "pre-specified" everywhere | 20 min | global |
| A-W7 | Missing NAT / Mask-Predict / MaskGIT / classifier chains / PCD; L370–372 | **Change**: 6 bib entries, 2 body lines, 1 appendix paragraph | 1 h | §2, App. B, §4.1, §4.2 |
| A-W8 | Top-200 scope | **Change** wording; **run** top-k sensitivity (CPU) | 1 h | Finding 1, abstract, §5, App. E |
| A-W9 | Clarity | **Change**: bold diet, headings, aphorisms | 3 h | body |
| A-W10 | Bands, preprocessing, phi edge cases | **Change**: new appendix | 1 h | new App. |
| A-Q5 | One-step score falls with width | **Change**: one hypothesis sentence | 10 min | App. N |
| A-Q8 | Ceiling 0.918 vs 1.0 | **Argue** with existing real-vs-real rows | 0 | rebuttal, App. E |
| B-1 | Why ML4H | **Change**: two sentences | 15 min | §1, §6 |
| B-3 | Headline "four" vs recommendation "double" | **Change**: abstract carries both | in B1 | abstract |
| B-4 | No utility | **Run** train-on-synthetic against K on the K1/K4/K39 cohorts already on disk (labels present) | 2 h | App. H or new |
| B-5 | "Not deployable" accusation | **Change**: unit sentence | 10 min | §4.1, App. D |
| B-6 | Table 3 / Table 7 in appendix | **Keep** (page gate); pull back at camera-ready | 0 | — |
| B-7 | Figures | **Change**: regenerate four figures, drop one | 1 h | Fig. 1c, 2, 3, 4, 5, 7 |
| nits | Four budget values, three CIs, 43.3 s, Q(m), Appendix A, refs | **Change** | 1 h | see B15–B16 |

## A. Experiments, ranked by value per hour

### A1. A one-shot generator on the paper's own metric (answers W1; changes the intro wording)

**Tier 0, zero compute, do first.** `results/eval/paper1_iclr/e10_field_mimic.csv` already holds a
*latent-variable* one-shot generator competently decoded: the retired backbone's `fix_*` rows are a
VAE + latent-diffusion/flow-matching model with a one-shot multi-hot head and the count-matched top-k
decode, scored at ~46k visits against real. Co-occurrence: `fix_boost_contrastive` 0.660,
`fix_flow_matching` 0.642, `fix_baseline` 0.639, `fix_pooled_latent` 0.534, `fix_no_contrastive` 0.417,
all at prevalence correlation 0.99. Appendix A forbids citing the old backbone *as an anchor*; citing it
*as a placed point* under `e10_place_field.py`'s placement caveat is exactly what that tool was written
for. The finding either way is good for the paper: a per-visit latent buys about 0.1 of co-occurrence over
the mean-field arm (0.546) and leaves 0.26 to the sequential ceiling (0.918).

- Add to Appendix D after L946: "A one-shot generator *with* a per-visit latent (a VAE with a latent
  diffusion sampler and a one-shot multi-hot head, our earlier backbone), rank-decoded at matched count
  and scored at the same cohort size, reaches 0.64–0.66: a latent recovers about a tenth of the axis
  above the mean-field one-step arm and leaves the rest to steps. It is a placed point, not a controlled
  arm."
- Add one clause to §4.1 body (L322–329) and cut "not deployable as published" (see B3).
- Rewrite the abstract and L12–13 / L90–94 accordingly (B1, B2): the claim becomes "one-shot emission
  loses most of the pairwise structure", not "every combination".

**Tier 1, half a day on one GPU: medGAN (and corGAN if time) at per-visit unit with rank decoding.**
`paper2_old/code/run_ml4h_bench.py` trains medGAN in ~115 s on 35,653 patient-level union bags
(`data_to_pyhealth.py` L180–183). What is needed:

1. A per-visit bag builder for the multi-hot family (one row per visit, same patient-level split), ~30
   lines next to `build_nested_samples`.
2. Train `--model medgan --dataset mimic --stage train` on it; three seeds.
3. Decode with the paper's own K=1 rule: draw `m` from the real count distribution, Gumbel-top-`m` over
   the decoder probabilities (reuse `paper1/code/_schedule.py`), not the 0.5 threshold and not Bernoulli.
   Generate 46,899 visits per seed.
4. Score with `cooccur_metrics.py` (the tool that wrote `e10_field_mimic.csv`), append rows with
   `model == medgan`, `variant == per_visit_rank_s{0,1,2}`, run `e10_place_field.py`.
5. Report in Appendix D as one table row per model and one sentence in §4.1. Add a `traceability.md` row.

Expected reading: either near the latent point (0.5–0.65: "latents help, steps finish the job") or
below the mean-field arm ("published one-shot generators sit at or below K=1"). Both support Finding 2
better than the current inference from our own head does. If only Tier 0 lands by Sep 8, the rebuttal
uses Tier 0 and promises Tier 1 for camera-ready.

### A2. Clinical-corpora-only refit (answers W3; 30 minutes, CSV only)

- `scripts/refit_bands.py`: add `summarise(bands, "clinical corpora only (drop Synthea)",
  bands.corpus != "synthea_covid_10k")` to the list at L134–138; rerun; the row goes into Table 5.
- `scripts/band_heterogeneity.py`: rerun with the Synthea `k95` file excluded from the glob; report
  the three-corpus F-test in Appendix E.
- `tools/e16_e17_law.py`: add `--exclude` (filter `df.dataset` before L138); rerun leave-one-corpus-out
  on three corpora; add a row to Table 7 labelled "clinical corpora only (n = 3)".
- Text: one sentence in §4.2 after L441 and one in §5 L582–594: "Dropping the simulated corpus moves the
  pooled exponent to X [lo, hi] and the held-out error to Y; Synthea enters the pre-specified set as a
  low-`m` anchor, not as clinical evidence." Do **not** replace the headline fit: the pre-specified set is
  the headline, this is robustness.

### A3. A form that respects K ≤ m (answers W2's constraint point; 20 minutes, CSV only)

In `refit_bands.py`, add a constrained fit `K95 = m^b` (prefactor fixed at 1, so `K95(1) = 1`) and,
if quick, `K95 = 1 + a (m − 1)^b`. One row each in Table 5 ("constrained, `K95(1)=1`"). Text in
Appendix E L1072–1082: "The pre-specified form is unconstrained and exceeds `m` below `m = 1.76`, which is
why four bands are unspendable; a form with `K95(1) = 1` fitted to the same 28 bands gives exponent X
[lo, hi]." If X also excludes 0 and 1, say so in §4.2 in half a line.

### A4. Top-k sensitivity and the ceiling (answers W8 and Q7–Q8; under an hour, CPU)

- `cooccur_metrics.py` already carries a `top_k` column. Generation of the whole MIMIC-III grid costs
  about 3.5 minutes for 47k visits (43.3 s per 10k patients, L602–604), so regenerate the grid at three
  seeds (`results/cohorts/mimic/` holds only K1, K4 and K39; the intermediate points must be
  regenerated), score at `top_k ∈ {100, 200, 500}`, refit `K95` per `top_k` with
  `refit_threshold.budget_from_fit`. One row in Table 4 or a three-line table in Appendix E: "`K95` at
  100/200/500 codes: a / b / c". If the budget moves by less than the seed spread, Finding 1 gets "on the
  common codes" and nothing else changes; if it grows with `top_k`, Appendix I's tail result moves into
  §5 as a stated limit.
- The ceiling: the same CSV has real-versus-real rows: disjoint real halves score 0.941 at 23,394 visits;
  held-out patients versus training score 0.675 at 1,306. Cite the first in Appendix E's noise-floor
  paragraph as the metric's finite-sample reference at that size, with its size, and in the rebuttal
  for Q8. Do not put it beside 0.918 in a table (rule 4).

### A5. Stretch: train-on-synthetic against K (answers B-4)

`results/cohorts/mimic/K{1,4,39}_random_categorical_s{0,1,2}` exist at three seeds, their `synth.csv`
carries `EXPIRE_FLAG`, `GENDER` and `age`, and `src/eval.py::compute_tstr` exists, so this is a firm
two-hour item: train the same small mortality classifier on each cohort and test on real, three seeds. Report as
one line in Appendix H with the F8 hedge: "a train-on-synthetic mortality classifier, one task we did
run, moves by Δ from one step to four". Report the number whatever its sign; a null result is still the answer to B-4.

## B. Text changes, by location, each paid for

### B1. Abstract (≤ 170 words, ≤ 3 decimals, budget phrase first)

Draft (164 words by `split()`, one decimal, budget phrase first; checked against the rules of check 6 and 17 on 2026-09-04):

> A generator that emits a set, here the diagnosis codes of one hospital visit, must choose how many
> chunks to emit it in; codes committed together cannot condition on each other. We measure how many
> steps a set needs, the fewest that recover 95% of one-code-at-a-time decoding on a joint-structure
> criterion, with one any-order checkpoint spanning the axis. At hospital scale the budget is about four
> steps on co-occurrence of common codes and about eight on held-out likelihood, so double it. Across 28
> visit-length bands of four corpora the budget grows sub-linearly with codes per visit; the exponent is
> corpus-specific, and the pooled rule transfers to a held-out corpus with a typical error of 1.4×. The
> per-code statistics the field validates on cannot see this: a null keeping every rate and destroying
> every combination outscores every published generator we re-scored. One rate-controlled pairwise
> co-occurrence check over a generated cohort says whether the budget was spent; documented disease
> associations saturate at the same four steps.

What this changes: names the data in sentence 1 (B-1), carries the doubling recommendation (B-3), the
held-out error (W2), "common codes" (W8), drops "every combination wrong" (W1) and "instrument, not the
subject" (W9). "Fewest that recover" precedes any blindness phrase (check 17). MovieLens leaves the
abstract; §4.3 keeps it.

### B2. Introduction (net −3 lines)

- L79 heading "Nobody noticed, because the standard metrics cannot see it" → "The standard metrics
  cannot see it". Body: add "(a limit Yan et al. 2022 stated and medGAN's dimension-wise prediction was
  designed around)" and cut the last sentence "A generator behaving like that passes review."
- L90–94: "Every published record generator sits at one of those two extremes" → "Published record
  generators sit at the two ends: one shot, with or without a per-record latent, or one code per step".
- Finding 1 (L103–119): "28 confound-free visit-length bands" → "28 single-corpus visit-length bands";
  "pre-registered" → "pre-specified"; add "on the 200 most frequent codes" after "co-occurrence". Cut
  "with an error we price" (the number is now in the abstract).
- Finding 2 (L120–139): "blind to what one-shot emission destroys" → "blind to the pairwise structure
  one-shot emission loses"; "recovering a seventh of the joint structure or none of it" stays.
- Add one sentence at the end of the first intro paragraph (B-1): "For synthetic health records the
  consequence is direct: the metrics generators are accepted on cannot tell a one-shot decode from a
  sequential one."

### B3. Section 4.1 (net 0)

- L322–329: replace "five of the seven we set out to re-score are not deployable as published: they
  threshold a per-code sigmoid at 0.5 on a vocabulary whose mean rate sits hundreds of times below it"
  with "five of the seven were published for patient-level records, and the 0.5 threshold their code
  ships decodes per-visit sets to the empty set (Appendix D); rank-decoded at matched count, a
  latent-variable one-shot generator reaches 0.64–0.66 (Appendix D)". Same length.
- L370–372: "no existing benchmark suite contains it" → "existing suites carry a pairwise-correlation
  difference (Goncalves et al. 2020; Yan et al. 2022); ours adds rate control, count matching and a
  null-corrected form, and none has been used to set a step budget". +1 line, paid by cutting "It costs
  one pass over the generated cohort and no retraining" (already in Finding 3).
- Heading L310–312 → "One-shot decoding loses combinations; per-code metrics cannot tell" (−1 line).
- Appendix D "The trap is not ours alone" (L966–986): add "Every one of the seven was published for
  patient-level aggregated records, where per-code rates are one to two orders of magnitude higher and
  the threshold bites less; the trap is in the transfer to per-visit sets, not in the published work."

### B4. Section 4.2 (net 0)

- Eq. 3: keep the box and the exact `K_{95} \;=\; 1.38 \cdot m^{0.43}` form (check F7), and put the
  clustered interval and held-out error inside it: `b ∈ [0.22, 0.61] (clustered), held-out error 1.43×`.
- L404–413: after "resamples the four corpora", add "which, with four clusters, is a coarse interval;
  the four per-corpus fits in Table 2 are the primary evidence". Pay: cut L442–451 "The exponent is a
  reading; the prediction is the result" by three lines (the sensitivity numbers are in Table 4).
- L452–473 heading "The budget is a property of the corpus, not of the checkpoint or the training run
  that measured it, over the range we swept" → "Over a 4× width range the budget moves by 0.7 steps,
  less than the between-corpus spread". Body unchanged (check 18 wants the range in the paragraph; it is).
- Fig. 1(c) and Fig. 2 captions: "confound-free" → "single-corpus".
- Add half a line pointing to the constrained-form row (A3) and the clinical-only row (A2) in Table 5.
- L519–544: "so we built one" → "so we built one, the confidence-ordered reveal of MaskGIT (Chang et al.
  2022) with a threshold".

### B5. Setup: define the second instrument and the bands (+3 body lines, paid in B4)

- After Eq. 2 (L207–218): "The second instrument is the teacher-forced block likelihood: for a held-out
  visit, draw one random ordering of its codes, cut it into the same blocks, and score every code in
  block `j` against the head's distribution given the codes revealed before that block; this is the
  any-order bound of Uria et al. 2016 and Hoogeboom et al. 2022 up to a `K`-independent constant
  (Appendix E)."
- Appendix E, new paragraph "The likelihood at `K` blocks": the formula from `code/_schedule.py`,
  `NLL_K(S) = −Σ_j Σ_{s ∈ B_j} log q(s | R_{j−1})` over one ordering σ, with
  `log p(S) ≥ log m! + E_σ[−NLL_K]`; the `log m!` cancels in `R_NLL(K)`; at `K=m` it is the ARDM bound,
  at `K=1` the factorised score. State that it is a bound, not an exact likelihood.
- Protocol (L289–308): "the 28 bands are eight fixed visit-length intervals, 1–2, 3–4, 5–6, 7–9, 10–13,
  14–18, 19–25 and 26–39 codes, the same on every corpus and kept where a corpus has visits in them (5,
  7, 8 and 8 bands), holding 750 to 67,010 visits (Appendix E)". Body gets the first clause; Appendix E
  gets the rest with the per-band means from `e13_mladder_*_k95.csv`.

### B6. New appendix: corpora and preprocessing (half a page, appendix space)

Per corpus: source table, code column, ICD version handling (for MIMIC-IV state whether ICD-9 and
ICD-10 codes were mapped or kept as distinct vocabulary entries; the 9,144 vocabulary must be explained
either way), eICU diagnosis-string handling, Synthea's 178-code vocabulary, MovieLens session rule,
patient-level split (seed, sizes), the 200-code selection rule (real-corpus frequency), and what
`phi_jk` does when a code never appears in the synthetic cohort. Read these off the data build scripts;
do not write from memory.

### B7. "Pre-registered" → "pre-specified" (18 occurrences, plus Appendix E's title and Table 5–6 captions)

Appendix E opening sentence: "The gates, the three functional forms, the 95% threshold and the band set
were fixed in the analysis plan and in the gate script before any curve was fitted, and ship with the
code; no public registry was used." Git carries no dated record (five commits, none touching the gate
scripts), so no stronger claim is available.

### B8. Related work (+2 body lines, paid in B2; full paragraph in Appendix B)

Bib entries to add: Gu et al. 2018 (non-autoregressive NMT, the multimodality problem);
Ghazvininejad et al. 2019 (Mask-Predict); Chang et al. 2022 (MaskGIT); Read et al. 2011 (classifier
chains); Dembczyński et al. 2010 (probabilistic classifier chains); Goncalves et al. 2020 (pairwise
correlation difference). Check `latex/old/example_paper_full.bib` first. Body sentence: "Parallel
decoding in translation and image synthesis measured quality against iteration count on sequences and
grids (Gu et al. 2018; Ghazvininejad et al. 2019; Chang et al. 2022); multi-label learning names the two
ends binary relevance and classifier chains (Read et al. 2011); neither sets a budget on a set with a
documented joint structure."

### B9. Limitations (+4 lines, paid by cutting L601–621 "Instruments and baselines still owed" to its
first and last sentences)

Add: the 200-code scope with the Appendix I pointer; the mean-field `K=1` end versus latent one-shot
generators, with the placed point; single training seed outside MIMIC-III; the four-cluster interval.

### B10. Conclusion and B-1

Cut "the measurement is the contribution" (L636). Replace with: "For synthetic health records the
actionable part is the check: one rate-controlled co-occurrence correlation, run once over the generated
cohort, catches what the metrics the field accepts on cannot."

### B11. Bold and heading diet (W9; 3 hours; no page cost, likely a gain)

Rule: bold only the three findings, the decode-rule sentence (L224–229), and at most one claim per
subsection. That takes the body from 33 bold spans to about 12. Every `\paragraph{}` title longer than
eight words becomes a noun phrase. Cut the aphorisms: L16–17, L636, "priced error" (twice), "the trend is
what neither gives" (L550–551). Do not touch the Setup section, which reads well.

### B12. Appendix N, Q5

After Table 9: "The one-step Bernoulli score falls with width (0.624 → 0.587), a spread above the
two-seed pooling; our reading is that early stopping on held-out likelihood, which the sequential regime
dominates, stops wider heads at a point where the empty-context marginal is less calibrated. We did not
test this."

### B13. Figures (1 hour; scripts named)

| Figure | Change | Script |
|---|---|---|
| Fig. 1(c) | legend "square-root growth" → "fitted rule, exponent 0.43"; annotation in (b) "saturates at 3.7 steps" → "measured budget 3.7 steps" | `scripts/make_fig0_headline.py` |
| Fig. 2 | annotation → "sub-linear fit, exponent 0.43, clustered 95% CI [0.22, 0.61]"; legend font ≥ 7 pt at print size; "confound-free" out of the caption | `scripts/make_fig2_law.py` |
| Fig. 3 | y-label → "K95 of the whole-visit decode, scored on that band"; fix the overlapping band-0 counts | `scripts/make_fig5_tail.py` |
| Fig. 4 | caption "collapse toward zero" → "shrink two- to four-fold" | caption only |
| Fig. 5 | drop; the Appendix K table carries the three rows | remove `\includegraphics` |
| Fig. 7 | legend labels → corpus names | the collapse-gate script |

### B14. Numeric consistency (1 hour)

1. **MIMIC-III budget.** 3.74 is the measured `K95` (Table 8, Fig. 1b, App. M); 3.99 is the rule at
   `m = 11.82` with the printed two-decimal coefficients (check F7 requires 3.99). Table 5's `K95(11.82)`
   column and L1447 print 3.97 from unrounded coefficients: either recompute that column from the
   printed coefficients or add "(unrounded fit)" to the caption, and change L1447 to 3.99. Say once, in
   Table 3's first row, "3.74 measured, 3.99 predicted".
2. **Three intervals for one exponent.** Tables 2 and 6 print [0.29, 0.56], Table 4 [0.29, 0.57], Table 5
   and Fig. 2 [0.29, 0.58]: different bootstrap draws. Fix one seed, write one JSON that
   `update_paper_tables.py` and the figure scripts both read, and print the band-resampled interval
   only in Table 4; everywhere else print the clustered one the body quotes.
3. **43.3 s** (L602–604): "on MIMIC-III".
4. **Eq. 2** `Q(m)` → `Q_{\text{full}}` with one clause: "the fully sequential arm".
5. **Table 7 two-statistic row, Spearman −1:** one sentence in Appendix L on why the second statistic
   ranks corpora backwards, or drop the row.

### B15. Appendix A

Remove from the submission. It names an earlier submission and its withdrawn claims, which is an
anonymity risk and not reviewer-facing; keep the text for a cover letter or a resubmission field if the
venue has one. Saves half a page of appendix.

### B16. References

Capitalise "MIMIC-III" and "Circulation"; strip "Best Paper Award" and "Oral" from the Lou 2024 and Nie
2025 entries; make venue capitalisation consistent.

## C. Rebuttal arguments for points the paper does not change

- **W4, practical significance.** The finding is what fraction of within-set structure needs sequential
  decoding, measured without an architecture confound; the efficiency corollary is scoped to
  HALO-scale samplers (3.7× on published weights) and §5 says the absolute cost here is seconds. Table 3
  is a checklist, not a speed pitch.
- **W2, four corpora.** We claim a transfer rule with a priced error, not a law; the per-corpus fits,
  the F-test and the clustered interval are all printed, and the four corpora are the public
  de-identified hospital corpora with per-visit diagnosis sets at this scale. The wording changes in B4
  are the response. The trend is the finding; sub-linearity holds in each corpus at the pre-specified
  bands, and that is what the paper stands on.
- **W3, Synthea.** It enters the pre-specified band set as the low-`m` anchor; the clinical-only refit
  (A2) is now reported and the headline does not depend on it.
- **Q8, the 0.918 ceiling.** Real disjoint halves score 0.941 at 23k visits; the metric's own
  real-versus-real reading at finite cohort size is below 1, so the gap to 1.0 is mostly finite-sample,
  and no number in the paper is compared across cohort sizes.
- **B-4, utility.** If A5 runs, report it; if not, say the paper claims fidelity of diagnosis-code
  structure only, and that F8's hedge is deliberate.
- **B-6, appendix tables.** Page limit; both come back at camera-ready (+1 page), Table 7 first.
- **A-W1 if Tier 1 does not land.** Cite the placed latent one-shot point (Tier 0) and promise the
  per-visit medGAN row for camera-ready.

## D. Schedule, 2026-09-04 → 09-10

| Day | Work |
|---|---|
| Sep 4–5 | A2, A3, A4 (CSV/CPU); B7, B14, B13 figure regeneration; B1–B3 text. Rebuild, run the check script, confirm p. 8. |
| Sep 5–6 | A1 Tier 0 sentence; A1 Tier 1 per-visit medGAN (one GPU, background); B5, B6, B8 with bib entries. |
| Sep 6–7 | B11 bold and heading diet; B9, B10, B12, B15, B16. Rebuild; page gate; check script. |
| Sep 7–8 | A5; fold A1 Tier 1 rows into Appendix D; `traceability.md` rows for every new number (A1–A5, B14). |
| Sep 9 | Freeze. Re-read the abstract and Finding 1 cold. Back up to `latex/old/main_2026-09-09_pre_submit.{tex,pdf}`. |
| Sep 10 | Submit. |

## E. Page accounting for the body

Additions: likelihood sentence (+2), bands clause (+1), related work (+2), unit sentence (+0, same
length), latent-point clause (+1), "common codes" (+0), interval in the box (+1), ML4H sentences
(+2), cluster caveat (+1), constrained-form pointer (+1), Limitations (+4). Total about +15 lines.

Cuts: "Nobody noticed" trims (−3), "The exponent is a reading" (−3), L636 (−1), §4.1 heading (−1),
"Instruments and baselines still owed" (−6), aphorisms and bold lead-ins (−3). Total about −17 lines.

Net ≤ 0; the 8-page gate is checked after every rebuild, and B11 usually recovers more than it costs.

## F. Do not

- Demote the trend, unbox the rule, or move Table 2 out of the body.
- Add an architecture, a text corpus, or another non-clinical control.
- Compare any co-occurrence number across cohort sizes, including the new medGAN rows.
- Re-tune the Synthea exponent or drop Synthea from the pre-specified set; report the clinical-only
  refit beside it.
- Spend GPU time on anything in this plan other than A1 Tier 1 and A5.
