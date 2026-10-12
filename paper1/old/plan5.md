# Paper 1 — plan5 (merged 2026-09-09): editing instructions for `latex/main.tex`

**What this file is.** The single working plan for the ML4H 2026 submission *How Many Decoding
Steps Does a Set Need?* It merges the old `plan5.md` (Parts 0–9, 2026-09-03 → 09-09) with
`plan5_reviews2.md` Part II (the rebuttal and revision plan written against the round-2 reviews).
Part I of `plan5_reviews2.md` (the two simulated reviews, the AC synthesis and the nit table) is
kept there as reference text and is not repeated here. The old plan is backed up at
`old/plan5_2026-09-09_pre_merge.md`.

**Where the paper stands.** Every experiment and text change from both plans is applied (ledger
in §1). `main.pdf` built 2026-09-09 19:02 under the official ML4H class: 24 pp, body ends p. 8,
abstract 167 words with no digits, `scripts/check_readability.py` all green, house-style audit
greps clean (§4.3). **What is open** is one text pass (§2–§3): refocus the paper on diagnosis
codes as the object and the contribution, with the set-decoding axis as the tool, plus the
house-style rules that pass must respect (§4) and the audit that closes it (§5).

**Deadline 2026-09-10.** The refocus pass is half a day of text, no compute.

**Status 2026-09-09 (refocus pass applied, §3 closed).** Backup at
`old/main_2026-09-09_pre_refocus.tex` (figure at `old/fig0_headline_bc_2026-09-09_pre_refocus.pdf`).
Every §3.1–3.10 edit is in `main.tex`; `main.pdf` rebuilt under texlive/2024: 24 pp, body ends
p. 8 with about a dozen lines of slack, 0 errors / 0 overfull / 0 undefined, abstract 168 words
and digit-free, `check_readability.py` all green. §5.1 and §5.2 greps clean; the one body
"set" left outside the §3.11 exceptions is the definitional "its set of diagnosis codes" in
Introduction ¶1 (the §3.4 draft's own wording). §5.4 cold re-read done on pp. 1, 2, 8, 13.
Beyond the listed items: `scripts/make_fig0_headline.py` right panel retitled "Longer visits
need more steps, but far fewer than one per code" / "visits of a given length" alongside the
optional x-axis relabel, and regenerated. One residual to weigh before freezing: Introduction
¶2 and `\paragraph{The decoding axis.}` now both say record generators sit at the two ends
(the §3.4 draft added the sentence; §3.4 kept the paragraph). Open: §2 item 4, freeze and submit.

**Figure 1 pass (user request, 2026-09-09 late).** Caption cut from 14 to 8 lines: the arc and
block explanation and the generator names (medGAN, EHRDiff, HALO, SynTEG, now cited there) moved
into `\paragraph{The decoding axis.}`, the bottom-right marker definitions into the §4.2
opening sentence, and the metric explanation was already §3. Top TikZ panel: the bounding box
was pinned at 152.4mm (old pmlr width) and is now `++(\linewidth,44.7mm)` from x = -7.5, with
the block rows widened to 110mm and the right labels shortened to One-shot / This paper /
Autoregressive, so the diagram is centred on the 6.5in line. Rebuilt clean, gate green, body
still ends p. 8.
Then, per user request, the panel emphasises that this paper is the missing row: the two
published ends are drawn in `inkmuted` grey (fill `black!4`), the four-step row keeps the `cstep`
blue with a bold "This paper" label and a muted "the space between" subline, the caption says
"Published generators sit at the two grey ends, and the blue row between them is the one this
paper instantiates and measures", and `\paragraph{The decoding axis.}` calls the space between
"the middle row of Figure 1". Rebuilt clean, gate green, body ends p. 8.

**End-of-body restructure (user request, 2026-09-09 late).** Conclusion now precedes
Limitations and runs four paragraphs (headline; the measurement and the criterion are new, with
the documented-association anchor; the rule and its transfer; the check, the sequential-generator
speedup, the visit boundary and the tail), digit-free and under the §4 rules. Limitations is one
body paragraph of one-sentence points ending in `\label{sec:endofbody}`, and the five former
paragraphs moved verbatim to `\section{Limitations in Detail}` (`app:limitations`, last appendix).
Rebuilt clean: 25 pp, body ends p. 8 with about five lines of slack, References start on p. 8,
gate green, style greps empty.
Superseded the same evening: the body Limitations section is gone, the appendix section is
plainly `\section{Limitations}` (`app:limitations`, last appendix, the five former paragraphs
verbatim), the Conclusion's practical paragraph ends with a pointer to it, and the Conclusion
closes on a contribution paragraph ("What this paper adds ... is a step budget where none
existed. To our knowledge it is the first work to instantiate the whole decoding axis for
diagnosis codes with one checkpoint ...") carrying `\label{sec:endofbody}`. 24 pp, body ends
p. 8, gate green.

**Figure 2 into the body (user request, 2026-09-09 late).** `fig:law` (images/fig2_law.pdf) now
sits in §4.2 after the boxed-rule paragraph at `width=0.72\linewidth` with a four-line caption
(fitted on the 28 bands only, interval shaded, every other marker held out, dashed line one code
per step); the §4.2 opening sentence points at it, and Figure 1's caption "Bottom right" sentence
was trimmed to the rule and the diagonal with "(detail in Figure 2)". Appendix D lost the float
only; its two `\ref{fig:law}` mentions still resolve. Body carries 2 figures and 3 tables (check 2
allows 4 and 5). 24 pp, body ends p. 8 with a few lines of slack, gate green. Open question for
Andy: Figure 1's bottom-right panel now duplicates Figure 2 in summary form.

**Figure 2 full width (user request, 2026-09-09 late).** `scripts/make_fig2_law.py` gained
`--width/--height/--legend {below,right}/--name` (defaults unchanged); the body float is
`images/fig2_law_wide.pdf` from `--width 6.3 --height 1.8 --legend right --name fig2_law_wide`
(same fit, a=1.3834, b=0.4271; copy to latex/images by hand). It is a `figure*` at `\textwidth`
issued in the source just before `\paragraph{Documented disease associations.}` so the two-column
float lands at the top of p. 6, where §4.2 starts. Paid for with: Figure 1 caption "Bottom left"
sentence shortened, the §4.2 roadmap sentence ("This section fits the trend ...") cut, the
adaptive paragraph's closing sentence shortened, and "Whether the exponent moves depends on which
bands are admitted." cut from the likelihood paragraph. 24 pp, body ends p. 8 with a few lines of
slack, gate green, style greps empty.

**Figure 2 reverted to Appendix D (user decision, 2026-09-09 late).** Andy noticed it is the same
plot as Figure 1's bottom-right panel (same 28 bands, rule and diagonal; only the marker encoding
differs), so `fig:law` is back in Appendix D in its original single-column form and caption, the
§4.2 opening again reads Figure 1 (bottom right), the roadmap sentence, the adaptive paragraph's
closing sentence and "Whether the exponent moves ..." are restored, and the fig2_law_wide files
are deleted (the script keeps the --width/--height/--legend/--name options). Kept from the
episode: Figure 1's shorter "Bottom left" sentence and "Bottom right ... (detail in Figure 2)".
24 pp, body ends p. 8 with about a third of a column of slack, gate green.

**Two appendix tables into the body (user decision, 2026-09-09 late).** Backup
`old/main_2026-09-09_pre_tables_move.tex`. `tab:corpora` (per-corpus endpoints and budgets) is now
Table 3 in §4.1 before `\paragraph{The axis.}`, single column, `\scriptsize`, tabcolsep 1.5pt,
headline "The knee moves with the corpus, and held-out likelihood asks for two to three times the
steps"; `tab:rules` (leave-one-corpus-out) is Table 5 in §4.2 before the LOCO paragraph, single
column, two-line header, short row labels, no duplicate formula, headline "Held out corpus by
corpus, the fitted rule carries the lowest error of any transferred rule". The 155-word caption's
two-statistic explanation (Spearman −1, reviews2 B14) now lives in App. L as
`\paragraph{Corpus dependence statistic.}` with the Chow-Liu citation. Paid for with: the LOCO
paragraph's Chow-Liu sentence and "does not win every column", "Restricting to spendable bands
makes the spread wider" (Table 4 shows it), "These are fidelity statements ...", the Related
Work lineage sentence (restated in §4.1 "One check."), a shorter Sensitivity paragraph and
Conclusion pointer. Body now holds 1 figure and 5 tables (the gate's table limit). 24 pp, body
ends p. 8 with a few lines of slack, 0 overfull, gate green. Camera-ready candidates left in the
appendix: `fig:collapse`, `tab:box`.
Lesson: never write `\\ref` inside a Python `re.sub` replacement string (`\r` becomes a carriage
return); use `str.replace` or a raw-string lambda.

**Qualitative pass on result readings (user request, 2026-09-09 late).** Backup
`old/main_2026-09-09_pre_qualitative_pass.tex`. Body prose (Introduction to Conclusion, captions
included) no longer reads fractions or multiples off the tables: "a seventh of the joint
structure" (twice), "a tenth of the axis", "a fifth of its gap", "a few hundredths" (twice), "a
band a hundredth wide", "three quarters ... six sevenths", "an order of magnitude" (four times),
"about a tenth", "half a unit", "roughly tripling", "two thirds of a step", "a third of a step, a
sixth of the spread", "between two and three" (now "about a factor of two", matching the
abstract's doubling), "roughly doubles", "within a tenth", "three of four corpora", "more than
double", "eleven ... within a quarter", "under two percent", and Table 3's headline ("about
twice"). Kept as vital: "about four", doubling on likelihood, the boxed exponent bounds and
held-out error, "excludes 0 / 1" per corpus, the fit-error sentence under the box, and all
protocol constants and dataset facts. Appendix untouched (edits were applied to the body slice
only). Rebuilt clean, body ends p. 8, gate green.

**Appendix style pass (user, 2026-09-09 late).** Backup `old/main_2026-09-09_pre_appendix_style.tex`.
Twelve run-in heads cut to two or three words ("Record generators.", "Parallel decoding.", "Latent
one-shot generator.", "medGAN per visit.", "Published decode rules.", "Scored vocabulary.", "Budget
definition.", "Band set.", "Undefined pairs.", "Category-count blindness.", "Privacy sensitivity.",
"Substitution rate."; the check-12 anchor kept); "most precisely determined" → "best-determined";
ten table re-reads made qualitative (threshold-table exponent run, constrained-form and clinical-only
refit values, per-corpus exponent pairs, spendable-band shifts, band-set summary and rmse, LOCO rmse,
width-sweep arithmetic, association-strength values, tail band budgets, Bernoulli anchors, width
one-step run); about thirty punchline colons recast as sentences or "since/because/where" clauses,
including three practitioner-table cells. Sole-record numbers (F tests, seed SDs, out-of-sample
ratios, privacy floors, HALO sweep, per-step separations) untouched. Rebuilt clean, gate green.

**Figure 2 into the body (user request, 2026-09-09 late).** `fig:law` (`images/fig2_law.pdf`)
moved from Appendix D into §4.2, placed before `tab:slopes` at `0.8\linewidth` with a claim
headline ("The step budget grows sublinearly with codes per visit.") and a four-line caption; the
§4.2 opening now points at Figure 2 instead of re-describing Figure 1's right panel. Paid for by
cutting "The fit error belongs next to the fit." and the Conclusion's one-shot-cannot-fix sentence
(a repeat of Finding 3). Body carries 2 figures + 3 tables; ends p. 8 with a few lines of slack,
so the next body addition needs a matching cut. Rule 2's `\includegraphics` budget: 3 of 4 used
(one is a preamble comment).

**Intro and Conclusion follow the abstract (user request, 2026-09-10).** Backup
`old/main_2026-09-10_pre_intro_conclusion.tex`. The abstract now runs mechanism, gap, one model
(any-order head, one checkpoint at any step count), instrument (rate-controlled co-occurrence,
budget = fewest steps recovering 95% of the gain), about four steps, sublinear growth, prediction
before training and transfer, closing on "This rule can guide the design of future synthetic record
generators." Introduction now mirrors it: ¶2 ends on the gap and the clinical-literature anchor (the
"metrics cannot tell one-shot from sequential" sentence moved), `\paragraph{Instrument.}` (was
"Per-code metrics.") keeps the blindness and null sentences as the reason for the score and states
the budget definition, `\paragraph{One model.}` (was "The decoding axis.") opens on the any-order
head predicting any subset from the rest, and `\paragraph{Findings.}` carries the abstract's three
result clauses as Step budget / Sublinear scaling / Transfer rule (the old Per-code blindness and
One check items are folded into Instrument and the last sentence of item 3), followed by a
one-sentence design-guidance close. Conclusion keeps five paragraphs: headline (now "eICU,
MIMIC-III and MIMIC-IV", "mean codes per visit anticipates it"), the one-model measurement with the
instrument and the documented-association anchor, the rule, a new design-guidance paragraph
("The rule can guide the design of future synthetic record generators": one-shot loses structure
capacity does not restore, App. N; one code per step overspends, App. G; a few re-conditioning
blocks sit at the knee; visit boundary App. H; tail App. I; the check; Limitations pointer), and
the unchanged contribution paragraph with `sec:endofbody`. "Held-out likelihood asks for about
twice the steps" was cut from Finding 1 for slack. Rebuilt clean: 24 pp, body ends p. 8 with two
or three lines of slack, 0 overfull, gate green, style greps clean. Ordering review delivered and then
applied the same night (user: "limitations should be first in the appendix, otherwise just
completely reorder the appendix", "and fix the body errors"; backup
`old/main_2026-09-10_pre_appendix_reorder.tex`). Body: §3 now runs Backbone, Decode rule,
Co-occurrence metric, The step budget, Likelihood instrument, Corpora, Protocol, with the
"Write $m$ ... and $K$ ..." definition moved from the budget paragraph into the decode rule where
the symbols are first used; §4.1 now opens on `\paragraph{The axis.}` (floats issued first, so
`tab:fidelity` is Table 1, `tab:corpora` Table 2, `tab:clinical` Table 3), then Documented disease
associations, One check, Rate-preserving nulls, Linear statistics; §4.2 runs box, `tab:slopes`,
Per-corpus exponents, `tab:rules`, Leave-one-corpus-out, Confidence-adaptive, Sensitivity, Capacity
and seeds, Likelihood budget. Appendix order is now A Limitations, B Extended Related Work,
C Practitioner Summary, D Datasets and Preprocessing, E Controls and Sensitivity, F One-Shot Decode
Rules, G Per-Corpus Results, H Disease-Category Grouping (absorbs the old "Documented disease
associations" paragraph as `\paragraph{Documented associations.}`, carries `sec:pairs`), I Code-Head
Width Ablation (absorbs "Steps versus capacity", carries `sec:steps-vs-size`), J Alternative
Explanations, K Curve Collapse, L Published HALO Checkpoint (absorbs "External sweep"; "Every row of
the sweep follows."), M Cross-Visit Structure and Utility, N Budgets by Code Frequency, O Privacy
Evaluation. The old "Capacity and Score Ablations" section is gone. Rebuilt clean: 24 pp, body ends
p. 8 with a few lines of slack, 0 overfull, 0 undefined, gate green, style greps clean. Appendix
letters quoted elsewhere in this plan (App. D gates, App. L rivals, App. N width, and so on) predate
this reorder; the tex uses `\ref` throughout, so only the notes are stale.

---

## 0. Ground rules (binding on every edit)

1. **The trend stays the headline.** Finding 1, the abstract and §4.2 keep the sublinear budget as
   the result; wording softens, nothing demotes (user decision 2026-09-04). The boxed rule
   $K_{95} = 1.38\,m^{0.43}$ stays boxed, with its clustered interval and held-out error inside
   the box (reviews2 B4). It is the one place body prose prints a result value (§4, rule 1).
2. **Body gate is 8 pages.** `check_readability.py` allows 9 (check 2b), the submission gate is 8,
   camera-ready gets +1. Every body line added is paid for in the same subsection. Appendix space
   is free. Body carries at most 4 `\includegraphics` and 5 `tabular` (check 2).
3. **`scripts/check_readability.py` binds.** Run it with the `longehr` env python from `paper1/`
   after a full build. The gates an edit can trip:
   - check 4: no bare `$m$`, `$K$`, `K_{95}`, `\varphi` in the abstract, in any
     `\section`/`\subsection` title, or in a caption's first sentence.
   - check 6: abstract ≤ 170 words (`split()`) and ≤ 3 decimal numbers.
   - check 7b: the word "diffusion" appears nowhere in the abstract or in Introduction prose
     (captions exempt); `ou2025radd` stays cited in Related Work.
   - check 17: a budget phrase (`sublinear`, `step budget`, `fewest that recover`,
     `fewest steps`, `predictable before training`) precedes any blindness phrase (`blind`,
     `every combination wrong`) in the abstract and in Finding 1, and Figure 1's caption headline
     (the first `\caption{\textbf{...}}` in the body) contains a budget phrase.
   - check 18: the `\paragraph{Capacity and seeds.}` paragraph contains "three widths",
     "one corpus" and "two generation seeds".
   - check 12: `\paragraph{The axis.}` or `\paragraph{The per-step separations ...}` quotes
     Figure 1's endpoints `$0.546$` and `$0.918$` (the appendix paragraph does).
   - F7: the tex prints `K_{95} \;=\; 1.38 \cdot m^{0.43}` and quotes 1.91 and 3.99 somewhere
     (the practitioner table does); F7b: no `\sqrt{m}` printed as the budget rule.
   - check 13: 2.90 / 3.97 / 8.18 appear in the tex (practitioner table).
   - F8: every "phenotyping" and "risk model" in the body sits within 700 characters of a hedge
     (`stated purposes`, `we ran no`, `fitted no risk model`, `motivates`, `would`, ...).
   - check 3 (PURGE): the body never prints Elixhauser, Charlson, comorbidity index/count,
     nnaar, LOCO, MLE, strata, rollup, e13/e22/e24, seqsyntab, `m_{\max}`.
   - T0: the `\paragraph{Findings.}` list has exactly three `\item`s.
   - **Anchors that must keep their exact wording**: `\paragraph{Findings.}`,
     `\paragraph{The axis.}`, `\paragraph{Capacity and seeds.}`,
     `\paragraph{The per-step separations behind Section~\ref{sec:premise}.}` (appendix),
     and `\label{sec:endofbody}` at the last line of the Conclusion (the last body section;
   Limitations lives in the appendix since 2026-09-09).
4. **No number is compared across cohort sizes.** Placed points carry their cohort size and a
   placement caveat (`tools/e10_place_field.py` enforces it).
5. **Back up before editing**: `cp latex/main.tex old/main_<date>_pre_<pass>.tex` (the
   `latex/old/` directory named in older notes no longer exists; use `paper1/old/`).
6. **Build**: in `latex/`, `module load texlive/2024; pdflatex → bibtex → pdflatex ×3`
   (lineno + hyperref want the extra pass). Confirm 0 errors, 0 overfull, 0 undefined, and
   `\label{sec:endofbody}` on p. 8 in `main.aux`.
7. **Do not spend GPU time.** Nothing open needs compute.

---

## 1. Ledger: what both plans ordered, and where it now lives in `main.tex`

Compact record so the next pass does not redo closed work. Line numbers are as of 2026-09-09.

| Item (source) | Disposition | Where in `main.tex` |
|---|---|---|
| Drop the masked-diffusion frame; keep the RADD reduction as a citation (plan5 Part 0–1) | done | abstract L100–112 clean of it; Related Work L294–299 cites `ou2025radd`; check 7b guards it |
| Define $\varphi$, the gain-over-null estimator, the three forms (plan5 E5.1) | done | Eq. 1 L321–335; forms L352–355 |
| Band-size confound by adjustment (plan5 E5.2; reviews2 nit L296 vs L1130) | done | L414–416 body pointer; App. "Band size" L1149–1159 |
| Training-seed variance of $K_{95}$ on MIMIC-III (plan5 E5.3) | done | "Capacity and seeds" L609–618; App. "Training-seed detail" L1678–1684 |
| Without-replacement coupling stated; 7.1× vs 8.3× exchange rate (plan5 Part 2) | done | L369–371; App. L1267–1274 |
| Per-corpus exponents, common-slope F-test, "transfer rule" recast (plan5 Part 3; reviews2 W2) | done | `tab:slopes` L565–588; "Per-corpus exponents" L590–601; App. L1098–1147 |
| Confidence-adaptive sampler (plan5 Part 4; reviews2 W7 MaskGIT) | done | L642–658; `tab:rules` L1491–1519; App. L1547–1559 |
| Latent one-shot placed point, Tier 0 (reviews2 A1) | done | L438–440; App. L869–878; Limitations L684–688 |
| medGAN retrained per visit, Tier 1 (reviews2 A1) | done, reported as failed transfer | App. L880–891 |
| Clinical-only refit, no Synthea (reviews2 A2, W3) | done | L561–563; `tab:bandsets` L1090–1091; `tab:rules` L1510; App. L1062–1068 |
| Constrained forms with $K_{95}(1)=1$ (reviews2 A3) | done | `tab:bandsets` L1092–1093; App. L1059–1062 |
| Top-k 100/200/500 sensitivity and the 0.941 real-vs-real ceiling (reviews2 A4, W8, Q7–Q8) | done | Limitations L675–678; App. L961–976 |
| TSTR mortality against $K$ (reviews2 A5, B-4) | done | L510–513; App. "Utility task" L1328–1335 |
| Per-step fidelity table (user request 2026-09-04) | done | `tab:fidelity` L471–502 |
| Abstract rewrite: data named in s1, doubling, held-out error, common codes (reviews2 B1) | done, superseded by §3.2 below | L100–112 |
| "Nobody noticed" cut; Yan 2022 / medGAN credited (reviews2 B2, W7) | done | L245–251 |
| "Not deployable" → unit mismatch / transfer warning (reviews2 B3, B-5) | done | L435–438; App. L909–914 |
| Likelihood at $K$ blocks defined; bands defined (reviews2 B5, W5, W10) | done | L357–360; App. Eq. `eq:nllk` L924–941; App. bands L1230–1261 |
| Preprocessing appendix (reviews2 B6, W10) | done | App. `app:preproc` L1178–1236 |
| "pre-registered" → "pre-specified" (reviews2 B7, W6) | done | App. L919–922 states no registry |
| Six bib entries + Related Work sentence (reviews2 B8) | done | L299–303; App. L776–784 |
| Limitations: top-200, mean-field anchor, single seed, four clusters (reviews2 B9) | done | L674–712 |
| Conclusion: "the measurement is the contribution" cut; ML4H sentence (reviews2 B10, B-1) | done | L717–722 |
| Bold and heading diet (reviews2 B11, W9) | done | body: 3 bold finding labels + table bold only; headings ≤ 4 words |
| Bernoulli one-step falls with width, hypothesis (reviews2 B12, Q5) | done | App. L1668–1671 |
| Figures 1(b,c), 2, 3, 7 regenerated; Fig. 5 dropped; captions fixed (reviews2 B13, B-7) | done | `fig:headline`, `fig:law`, `fig:tail`, `fig:pairs`, `fig:collapse` |
| One MIMIC-III budget (3.74 measured / 3.99 rule), one interval per estimator, 43.3 s named, $Q_{\text{full}}$, Spearman −1 explained (reviews2 B14) | done | `tab:box` L805–806; `tab:bandsets` caption L1074; `tab:rules` caption L1495–1500 |
| Appendix A removed; references cleaned (reviews2 B15–B16) | done | — |
| ML4H class, two-column, statements, anonymity (plan5 Part 8) | done | preamble L1–132 |
| House-style pass and Figure 1 redesign (plan5 Part 9) | done | whole body; `scripts/make_fig0_headline.py` |
| Practitioner table and LOCO table back into the body (reviews2 B-6) | **deferred to camera-ready** (+1 page) | App. `tab:box`, `tab:rules` |
| MDLM held-out-NLL ladder on a public checkpoint (plan5 Part 6) | **not scheduled**; costed at ~55 GPU-min + 1–2 days engineering; exponent ≥ 1 is a live downside | — |
| ARDM post-hoc dynamic-programming schedule (plan5 Part 4 optional) | **not run**, disclosed | Limitations L709–711 |

Rebuttal arguments for points the paper does not change (reviews2 Part C: W4 practical
significance, W2 four corpora, W3 Synthea, Q8 ceiling, B-6 appendix tables) are already in the
text at L703–712, L690–697, L406–407, App. L961–965. The track has no author response.

---

## 2. Open work, in order

| # | Item | Cost | Section |
|---|---|---|---|
| 1 | ~~Back up `main.tex`; refocus pass on diagnosis codes (title, abstract, intro, findings, headings, vocabulary)~~ done 2026-09-09 | half a day, no GPU | §3 |
| 2 | ~~Re-run the house-style audit greps and the readability gate; rebuild; body ends p. 8~~ done 2026-09-09 | 30 min | §5 |
| 3 | ~~Cold re-read of title, abstract, Finding 1 and Conclusion as a clinical-ML reviewer (reviews2 B-1: "Why ML4H?")~~ done 2026-09-09 | 30 min | §5.4 |
| 4 | Freeze: `old/main_2026-09-10_pre_submit.tex`; submit 2026-09-10 | — | — |
| — | Camera-ready only: pull `tab:box` and `tab:rules` into the body; `\finaltrue`; real authors; acks | — | §1 |

---

## 3. Refocus pass: diagnosis codes are the object, the axis is the tool

**Why.** Both reviewers read the paper as a general set-decoding paper that happens to use
health records. Review B asked "Why ML4H?"; Review A noted the abstract never said "diagnosis
codes" until sentence seven; the old plan5 Part 0 itself called "health records are the
instrument, not the subject" a false framing. The user's decision (2026-09-09): the
contribution is the step budget of *diagnosis-code* generation for synthetic health records.
The set-decoding axis, the metric and the rule are the tools. Every framing sentence should name
the object (a hospital visit's diagnosis codes) before the mechanism (a set emitted in chunks).

**Measured baseline (body L135–723, 2026-09-09).** Thirty lines use "set", "sets", "set size",
"set-valued" or "items" as the object; two lines mention ICD (`tab:fidelity` caption L477 and the
axis paragraph L530); "diagnosis" appears twelve times. After the pass the ratio should invert:
"set" survives only where the mechanism is generic (§3.11), and the code system is named once in
the Introduction and once in §3.

**Code-system fact to respect.** The three hospital corpora are ICD-9-CM throughout (MIMIC-IV
restricted to `icd_version = 9`; eICU's ICD-10 tokens dropped; App. `app:preproc`). Synthea-COVID
emits SNOMED CT condition codes (L1205). So the printed term for the object is **"diagnosis
codes"**; **"ICD-9-CM"** is named where the hospital corpora are introduced (Introduction ¶1, §3
Corpora) and nowhere is the whole study called "ICD" without that qualifier. Dataset facts are
exempt from the no-numbers rule (§4, rule 5), so the code system may be named inline.

### 3.1 Title (L93–94)

Recommended:

```latex
\title[How Many Decoding Steps Do Diagnosis Codes Need?]{How Many Decoding Steps
Do Diagnosis Codes Need?\\The Step Budget of Synthetic Health Records}
```

The question keeps the paper's voice; "Diagnosis Codes" replaces "a Set"; the subtitle names the
field. The old subtitle "Measuring, Predicting and Checking the Step Budget" is a formulaic
triad (§4, rule 3) and goes. Alternatives if the user prefers: "How Many Decoding Steps Does a
Hospital Visit Need?" (same subtitle), or keep "a Set" (the old plan5 Part 1 decision, now
superseded by the 2026-09-09 instruction). Update the short title in `[...]` to match.

### 3.2 Abstract (L100–112)

Draft, 168 words by `split()`, zero decimals, "fewest that recover" and "sublinearly" precede
any blindness phrase (there is none), no "diffusion", no bare symbols:

> Synthetic health records are built one visit at a time, and a visit is a set of diagnosis
> codes that a generator must emit in chunks, since codes committed together cannot condition
> on each other. We measure how many decoding steps a visit's codes need, the fewest that
> recover nearly all of one-code-at-a-time decoding on which codes co-occur, from one any-order
> checkpoint decoded at every step count. At hospital scale the budget is about four steps on
> the common codes and about twice that on held-out likelihood, so we recommend doubling.
> Across four corpora the budget grows sublinearly with codes per visit. The exponent is
> corpus-specific, and the pooled rule transfers to an unseen corpus with about one step of
> error. Per-code statistics cannot detect this loss, and a null that keeps every rate and
> destroys every combination outscores every published generator we re-scored. One
> rate-controlled co-occurrence check over a generated cohort tells whether the budget was
> spent, and documented disease associations saturate at the same four steps.

What changes against the current abstract: the subject of sentence one is the health record
and its visit, with "set" as the predicate; "set size" becomes "codes per visit"; the one-shot
versus sequential extremes move to the Introduction (they were never in the abstract's word
budget); everything reviews2 B1 put in (doubling, held-out error, common codes, the null) stays.
Re-run check 6 after pasting.

### 3.3 Keywords (L114–116)

`synthetic EHR, diagnosis codes, decoding steps, any-order autoregression, evaluation`.
"discrete diffusion" goes with the frame plan5 Part 0 dropped.

### 3.4 Introduction (L138–153, net 0 lines)

Replace the two opening paragraphs. The current order is mechanism → health records as
instrument; the new order is object → why combinations matter → mechanism → what is missing.
Draft (keeps "the stated purposes" within 700 characters of "phenotyping" and "risk modelling"
for F8; no "diffusion"; no colon punchlines):

> Synthetic health records are generated one visit at a time, and the core of a visit is its
> set of diagnosis codes, ICD-9-CM codes on the hospital corpora used here. Which diagnoses
> occur together is what makes a synthetic patient useful. A patient with diabetes and kidney
> disease is a real object, and a patient with diabetes and a second diagnosis drawn at the
> right population rate is a statistical artifact. The generator papers of
> Section~\ref{sec:related} motivate generation by uses that depend on such combinations,
> namely phenotyping, cohort selection and risk modelling, the stated purposes of that
> literature. We measure combinations directly and run none of those tasks.
>
> A generator emitting a visit's codes must decide how many to commit at once. Codes
> committed together cannot condition on each other, so committing too many at once degrades
> which codes co-occur, and published record generators sit at the two extremes, the whole
> visit in one shot or one code per step. What is missing is a measurement of how many steps
> a visit needs. Health records are where that measurement can be made, because which
> diagnoses co-occur is documented in the clinical literature independently of any generative
> model. The metrics synthetic-record generators are accepted on cannot tell a one-shot decode
> from a sequential one.

Then in the three run-in paragraphs after Figure 1:

- L245 `\paragraph{Per-code metrics.}`: "set-size distributions" (L246) → "visit-length
  distributions"; otherwise unchanged (already EHR-specific).
- L253–260 `\paragraph{The decoding axis.}`: "On set-valued data the space between has not
  been instantiated" → "For diagnosis-code generators the space between has not been
  instantiated". Keep "We traverse all of it with one set of weights" (that "set" is weights).
- L262 `\paragraph{Findings.}` (anchor; do not rename):
  - Finding 1: "where a set holds twelve codes" → "where a visit holds about twelve diagnosis
    codes"; "grows sublinearly with set size" → "grows sublinearly with codes per visit";
    "groups of one corpus's visits by set size (visit-length bands)" → "groups of one corpus's
    visits by visit length (visit-length bands)"; "on non-clinical set-valued data there is no
    knee" → "on a non-clinical record corpus there is no knee". "sublinearly" must still
    precede any "blind" in the item (check 17).
  - Finding 2: unchanged.
  - Finding 3: "controlled for the item rates" → "controlled for the per-code rates"; "More
    steps do not buy structure across sets" → "More steps do not buy structure across visits".

### 3.5 Figure 1 (L155–243)

- Caption headline L225–226: "grows sublinearly with set size" → "grows sublinearly with codes
  per visit" (keeps the budget phrase check 17 needs).
- Caption body: "Bottom right: step budget against set size, log-log" → "against codes per
  visit, log-log". Everything else already says "visit", "codes", "diagnosis codes".
- TikZ row labels already name EHR generators (medGAN, EHRDiff, HALO, SynTEG). No change.
- Optional, figure script only: right-panel x-axis label "Set size (codes per visit)" →
  "Codes per visit" in `scripts/make_fig0_headline.py`; regenerate and copy the PDF to
  `latex/images/`. Skip if the day is short; the caption carries the reading.

### 3.6 Related Work (L294–310, net 0)

Swap the two "facts" so the record-generator fact leads: first, discrete record generators sit
at the two ends of the axis and prior work observed that per-code metrics pass while joint
structure fails; second, the axis predates this work (RADD reduction, ARDM, block diffusion,
parallel decoding, classifier chains). `ou2025radd` stays cited (check 7b). No wording change
beyond the reorder and the connective "First/Second" swap.

### 3.7 Experimental Setup (L316–421)

- L391–401 `\paragraph{Corpora.}`: "A visit is one hospital encounter and a code is one
  diagnosis recorded for it." → "A visit is one hospital admission and a code is one ICD-9-CM
  diagnosis recorded for it; Synthea emits SNOMED CT condition codes." Split into two sentences
  if the semicolon reads as a pivot.
- L403–407 scope statements: unchanged (already "diagnosis codes only").
- L339–355 `\paragraph{The step budget.}`, L362–371 `\paragraph{Decode rule.}`,
  L373–389 `\paragraph{Backbone.}`: unchanged. "a visit being a set" (L370) and "the code set as
  a permutation-invariant bag" (L375) are the mechanism and stay.

### 3.8 Results (L424–668)

- §4.1 body: unchanged except L520–521 "controlled for the per-code rates" is already right.
  `tab:fidelity` caption L472 "The generated code sets are realistic" may stay ("code sets" is
  the ICD object).
- L538 `\subsection{Scaling with Set Size}` → `\subsection{Scaling with Visit Length}` (four
  words, matches "visit-length bands" used throughout; no bare symbol, check 4).
- L541–544: "how the budget grows with the size of the set" → "how the budget grows with the
  number of codes in a visit".
- Box L545–550: unchanged (F7).
- L660–668 `\subsection{A Non-Clinical Domain}`: keep as the control. Final sentence: "The rule
  is therefore not universal, and four decodes..." → "The rule is a property of diagnosis-code
  data, and four decodes of one checkpoint locate a domain's knee with no new training
  (Table~\ref{tab:box})."

### 3.9 Limitations and Conclusion (L671–723)

- L703–707 "The result is how much within-set structure needs sequential decoding" → "how much
  within-visit structure".
- L717–722 Conclusion: "How many steps a set needs is small and grows sublinearly with set
  size: about four at hospital scale on the common codes" → "The number of decoding steps a
  visit's diagnosis codes need is small and grows sublinearly with codes per visit. At
  hospital scale it is about four on the common codes, and about twice that on held-out
  likelihood." Keep the closing two sentences (measure and round up; the check). Keep
  `\label{sec:endofbody}` on the last line.

### 3.10 Practitioner table, App. `tab:box` (L792–853; reader-facing, so it follows the pass)

- L805 "for $m$ items per set" → "for $m$ codes per visit".
- L826–827 "controlled for the item rates" → "controlled for the per-code rates"; "No per-item
  rate detects this failure" → "No per-code rate detects this failure".
- L847 "I care about rare items" → "I care about rare codes".

### 3.11 Vocabulary table

| Current | Replace with | Where "set" stays |
|---|---|---|
| set size | codes per visit (prose), visit length (bands, §4.2 heading) | — |
| a set / the set (as the object) | a visit's diagnosis codes / a visit | Eq. 2 definition, decode rule ("a visit being a set"), backbone ("code set as a bag"), scope statement ("the set of diagnoses recorded for an encounter", L404), nulls paragraph ("decodes per-visit sets to the empty set", L437), adaptive paragraph ("the true code set"), Limitations "per-visit diagnosis sets" |
| items / item rates | codes / per-code rates | Related Work's "conditionally independent items" (generic mechanism, L297) |
| set-valued data | diagnosis-code data, or "a non-clinical record corpus" for MovieLens | App. related work, once |
| across sets | across visits | — |
| hospital encounter | hospital admission | — |

### 3.12 What the pass must not touch

The four gate anchors (§0.3), the boxed equation, `tab:clinical`/`tab:fidelity`/`tab:slopes`
numbers, every appendix number, the Findings item count, the caption headline's budget phrase,
and the "three widths / one corpus / two generation seeds" sentence in "Capacity and seeds".

---

## 4. House styling guidelines (NeurIPS-oral register; user, 2026-09-03, extended 09-08/09)

Canonical copy: `paper2_old/plan_ml4h.md` §"HOUSE STYLING GUIDELINES". Applies to all prose,
captions included, **appendix included** (user, 2026-09-09 late; the earlier body-only scope is
withdrawn). In the appendix, rule 1 means prose does not re-read a value that sits in a table;
values that exist only in appendix prose are the record and stay, as do the values the gate
mandates (check 12's 0.546/0.918, check 13's 3.97, F7's 1.91/3.99, check 10's matched triple and
group prevalence). Paper1-specific notes are marked *(p1)*.

1. **Trends over digits** (hardened 2026-09-09: "always defer to general observations rather
   than citing raw numbers"; hardened again 2026-09-09 late: "all analysis of results should
   NOT refer to the actual numbers in the tables, only qualitative observations unless it's
   VITAL to the discussion, and this should be absolutely minimal"). Analysis prose cites NO
   raw result values and reads no fractions, multiples or counts off a table either: not "a
   seventh of the joint structure", "an order of magnitude more", "three of four corpora",
   "roughly triples", "two thirds of a step". Say "a small share", "far more than", "all but
   one corpus", "several-fold", "a fraction of a step", and point at the table, figure or
   appendix that carries the exact value. Exact values live in the auto-generated tables and,
   where no table holds them, in appendix prose (rule 11). State claims at the honest scope:
   "across the viable cells", never "all fifteen cells" when one cell moves the other way.
   *(p1)* The vital exceptions, kept absolutely minimal: "about four" at hospital scale, the
   doubling rule on held-out likelihood, the boxed rule with its interval and held-out error
   (which `check_readability.py` F7 requires), the per-corpus "excludes 0 / 1" statements that
   carry sublinearity, and the one fit-error sentence under the box. Protocol constants and
   dataset facts are not results (rule 5): 95%, 200 codes, 28 bands, 0.5 threshold, the 90% and
   99% thresholds, the five percent test level, model size, corpus sizes.
2. **No numbers in the abstract.** *(p1)* Abstract is digit-free at 167 words; the §3.2 draft
   keeps it digit-free at 168. Check 6 caps it at 170.
3. **Kill the LLM tells.** No stacked em-dash appositives with punchline asides; no intensifier
   crust ("crucially", "precisely", "critically", "importantly", "substantially",
   "meaningfully", "comfortably"); no formulaic triads ("Three practices follow."); no
   cute-clever paragraph heads ("Honest failures" → "Failure cases"); no colloquial tells
   ("turns out", "in the first place", "cure-all", "beyond repair", "collateral damage",
   "first-class", "payload"); no punchline colons; no colourful metaphors for data. Plain
   confident topic sentences; flowing sentences over fragment chains. *(p1)* The old subtitle
   "Measuring, Predicting and Checking" is a triad and goes with §3.1.
4. **Own the work.** Claim contributions directly ("We use a stochastic-approximation
   controller"); no deferrals to external or concurrent theory.
5. **Dataset facts** (vocabulary sizes, patient counts, protocol constants, code system) are not
   "numbers" under rule 1 and may appear inline where they define the setup (§3, captions,
   appendix). *(p1)* This is what licenses "ICD-9-CM" and "about twelve diagnosis codes" in the
   Introduction.
6. **Headings read like a NeurIPS paper.** Short noun phrases only. Sections at most four words;
   `\paragraph` run-in heads two or three words ("Marginal fidelity.", "Failure cases."). No
   colon subtitles, no sentence-claims, no "Role of the ...", "X as a Y", "... on MIMIC-IV"
   tails. Contribution labels one or two words. *(p1)* Body and appendix headings comply
   since 2026-09-09 late (twelve appendix run-in heads were cut to two or three words). The
   one tolerated exception is check 12's anchor, "The per-step separations behind
   Section~\ref{sec:premise}.", which must not be shortened.
7. **No dash punctuation, no coined hyphen phrases.** No em-dashes (`---`), no en-dashes as
   sentence punctuation, no spaced hyphens (` - `). The only `--` allowed are numeric ranges
   (`25--75\%`), cross-reference ranges and CLI flags. Standard technical compounds stay
   (rare-code, training-free, per-code, held-out, top-$k$, log-log, sub-floor, any-order,
   one-shot, count-matched, rate-controlled); coined compounds go ("measure-and-nudge",
   "plug-and-play"). Name pairs are plain words with a single hyphen ("Robbins-Monro",
   "Chow-Liu").
8. **No contrast framing.** No "it's not X, it's Y", "not X but Y", "X rather than Y", "not
   merely X", "whereas" pivots, or "not X; Y". State the mechanism, the evidence or the
   consequence as a direct positive claim, one idea per sentence. Rhetorical `\emph{}` is out;
   structural and definitional `\emph{}` ((i)/(ii), sweep sub-labels, table group labels, the
   first use of a defined term such as *step budget*) stays. *(p1)* The current "is a real
   object. ... is a statistical artifact." pair passes this rule; the §3.4 draft joins the two
   sentences with "and" for flow only.
9. **Figures.** No (a)/(b)/(c) panel letters. Each panel gets a short plain-word title, thin
   rules separate panels, captions and prose refer to Top/Bottom left/Bottom right. A figure
   must tell its part of the story in plain words, and the binning or axis must show the effect
   claimed. *(p1)* Figure 1 complies (plan5 Part 9); keep one colour and marker per corpus
   everywhere (MIMIC-III blue ○, MIMIC-IV aqua △, eICU violet □, Synthea orange ◇).
10. **Audit before declaring a pass done** (§5.1 below). Then rebuild and confirm the body still
    ends on p. 8.
11. **The guidelines apply to the appendix** (user, 2026-09-09 late: "the style guidelines also
    apply to the appendix"). Rules 1, 3, 6, 7 and 8 bind appendix prose and captions exactly as
    they bind the body, and the practitioner table's cells too. Rule 1 in the appendix: prose
    must not re-read a value that sits in a table anywhere in the paper (say "the exponent
    rises steadily as the threshold tightens", not "runs 0.32 → 0.43 → 0.69"). Two kinds of
    number stay: values that exist only in appendix prose, which are the record (F tests and
    p-values, training-seed standard deviations, out-of-sample observed-over-predicted ratios,
    privacy floors, the HALO head-call sweep, the per-step separations, the pooled-rule band
    misses), and values the gate mandates (check 12's 0.546 and 0.918, check 13's 3.97, F7's
    1.91 and 3.99, check 10's matched cross-visit triple and group prevalence). Definitional
    and list colons ("MIMIC-III: one row per admission", "Observed over predicted: ...") are
    fine; punchline colons are recast with "since", "because", "where" or a full stop. Apply
    edits to the appendix slice of the file only, so a phrase shared with the body is not
    changed twice.

---

## 5. Verification

### 5.1 House-style audit (run in `latex/`)

```bash
grep -n -- '---\|[a-zA-Z]--[a-zA-Z]\| - ' main.tex            # expect only comments, math, numeric ranges
grep -n -i 'rather than\|, not \|not merely\|whereas\|in principle\|substantially\|meaningfully\|comfortably\|crucial\|importantly\|genuinely\|actually\|let alone\|turns out' main.tex   # expect empty
grep -n '\\emph{' main.tex                                     # structural / definitional only
grep -n '\\section{\|\\subsection{\|\\paragraph{' main.tex | sed 's/\\label.*//' \
  | awk -F'{' '{t=$2; sub(/}.*/,"",t); n=split(t,w," "); if (n>4) print NR": "$0}'   # whole file: only the check-12 anchor
awk 'NR>=135 && NR<=723' main.tex | grep -n "0\.[0-9][0-9]" | grep -v ' & '          # box + constants only
```

State on 2026-09-09 before the refocus pass: dashes clean, contrast/intensifier grep empty,
`\emph` structural only, no body heading over four words, body decimals = Eq. 2 threshold and
the box.

### 5.2 Refocus audit (run in `latex/`)

```bash
awk 'NR>=135 && NR<=723' main.tex | grep -n -i 'set size\|set-valued\|\bitems\?\b\|across sets\|hospital encounter'   # expect empty
awk 'NR>=135 && NR<=723' main.tex | grep -n -i '\bsets\?\b' | grep -v 'band set\|pre-specified set\|training set\|revealed set\|subset\|set of weights\|being a set\|code set\|diagnosis sets\|set a step budget\|set of diagnoses\|set out\|empty set\|per-visit sets'   # expect empty; 2026-09-09 baseline: 20 lines, all covered by §3.4–3.9
awk 'NR>=135 && NR<=723' main.tex | grep -n 'ICD-9-CM\|SNOMED'   # expect Introduction ¶1 and §3 Corpora
grep -n -i 'diffusion' main.tex | awk -F: '$1>=100 && $1<=290'   # expect empty after §3.3 (today: the keywords line only; check 7b exempts it)
```

### 5.3 Gate and build

```bash
cd latex && module load texlive/2024 && pdflatex main && bibtex main && pdflatex main && pdflatex main && pdflatex main
grep -c 'Overfull' main.log; grep -c 'undefined' main.log        # 0 and 0
grep 'sec:endofbody' main.aux                                    # page 8
cd .. && <longehr python> scripts/check_readability.py           # all checks passed
```

### 5.4 Cold re-read

Read the title, abstract, Introduction ¶1–2, Finding 1 and the Conclusion in the PDF as
Review B's clinical-ML reader. Each must name diagnosis codes or health records before it names
a set, a chunk or an axis. Then read `tab:box` as a data-sharing officer: every row should
answer in terms of codes and visits.

---

## 6. Do not

- Demote the trend, unbox the rule, or move `tab:slopes` out of the body.
- Rename any of the four gate anchors or the `sec:endofbody` label.
- Write "ICD codes" for the whole study; Synthea is SNOMED CT. Say "diagnosis codes" and name
  ICD-9-CM where the hospital corpora are introduced.
- Reintroduce "diffusion" into the abstract or Introduction prose, or drop `ou2025radd` from
  Related Work.
- Add an architecture, a text corpus, or another non-clinical control; run the MDLM ladder
  before the deadline.
- Compare any co-occurrence number across cohort sizes.
- Re-tune the Synthea exponent or drop Synthea from the pre-specified set; the clinical-only
  refit sits beside it.
- Spend GPU time on anything in this plan.
