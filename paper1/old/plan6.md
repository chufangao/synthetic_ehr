# Paper 1 — plan6 (2026-09-20): the shared-curve framing, then one budget-reading protocol

**What this file is.** The working plan for the next version of `latex/main.tex` ("How Many
Decoding Steps Do Diagnosis Codes Need?"). It supersedes `plan5.md`, which stays as the record
of everything closed before submission (its §1 ledger, its status log and its refocus pass are
not repeated here). §4 house style and §5.1/§5.3 verification are copied from plan5 verbatim;
§0 ground rules are carried with the amendments marked **(plan6)**; §1 to §3 and §5.2/§5.4 are
the first pass (the framing, executed 2026-09-20); **§8 is the second pass (one budget-reading
protocol, Andy's decision of 2026-09-20 evening, executed the same day)**. Nothing in this plan
spends GPU time.

**Where the paper stands.** `latex/main.tex` last edited 2026-09-10 22:26 (111,511 bytes), the
frozen submission: 24 pp under the official ML4H class, body ends p. 8 with zero slack,
abstract 169 words by `split()` and digit-free, body carries 1 figure (Figure 1, TikZ + two
plotted panels) and 5 tables (`tab:fidelity`, `tab:corpora`, `tab:clinical`, `tab:slopes`,
`tab:rules`, the gate's table cap), body prose 4,126 words. `latex/main.aux` and `main.log` were
absent on 2026-09-20 03:40 while `main.tex` and `main.pdf` were untouched, so another session may
be working in the folder: **rebuild and re-check `main.tex`'s mtime before the first edit**
(memory: parallel sessions edit paper1 and paper2_old concurrently).

**The decision (Andy, 2026-09-20).** Reframe the paper around one mechanism: the recovery curve
is nearly the same in raw steps on every clinical corpus, and visit length, code rarity and the
recovery target stretch only its tail. The sublinear rule stays, printed with its interval and
held-out error, as the tail's consequence and as the transfer rule. Every other result keeps
its place under that mechanism. The pass also shortens the body by about a seventh.

**Target version.** Camera-ready if the submission is accepted, the next venue otherwise. Either
way this pass is text and CSV-only scripts, no experiments. No deadline is set.

**Execution status (2026-09-20, same day).** §2 items 0 to 6 are applied to `latex/main.tex`
(backup `old/main_2026-09-20_pre_plan6.tex`; figure script backup
`old/make_fig0_headline_2026-09-20_pre_plan6.py`). New: `scripts/make_recovery_tables.py`,
`images/tab_recovery.csv`, `images/tab_bandrecovery.csv`, `images/fig0_headline_m_table.csv`;
Figure 1's bottom row is three panels at 6.5 × 2.5 in; `tab:fidelity` is in App. G with
`tab:bandrecovery` (24 bands, the four 1–2 bands omitted as nearly empty, MIMIC-III 5–6
daggered as unspendable); `tab:slopes` carries the lower block; traceability rows appended.
Build: 25 pp, body ends p. 8 with about half a column before References, 0 overfull, 0
undefined, gate all green, §5.1/§5.2 greps clean. Body prose 3,859 → see §3.0 note. Item 7
(cold re-read) and item 8 (freeze) are done; the freeze is `old/main_2026-09-20_plan6_done.tex`.

**Pass 2 decision (Andy, 2026-09-20 evening).** "A scaling law should just be one curve,
analyzed." The paper reads each band's budget off a saturating curve fitted to that band, then
fits a power law across the fitted budgets: two fits. Pass 2 removes the first. Every budget is
read where the measured seed-mean recovery curve crosses the target, interpolating in log step
count between the two grid points that bracket the crossing, and one power law is fitted across
the 28 bands. On the existing data this is also the better analysis (fit error 0.22 against
0.30, held-out error 0.26 against 0.36, corpus-resampled interval [0.28, 0.48] against
[0.22, 0.61]) and every headline survives. The pre-specified saturating-fit route stays as one
appendix paragraph and one table row; the joint-surface alternative (a single fit of the
unrecovered share as a power law in both step count and visit length, exponent 0.42 as a ratio
of slopes) is recorded in §8.2 and not used. The ladder (exponent against recovery target) is
drawn as one curve, `fig:ladder`, in place of `tab:slopes`'s lower block (Andy, 2026-09-20
late: "yes do it"). Instructions in §8; §0.3's gate list is amended there.

**Pass 2 execution status (2026-09-20, later the same day).** §8 is applied. Backups
`old/main_2026-09-20_pre_plan6_pass2.tex`, `old/check_readability_2026-09-20_pre_plan6_pass2.py`,
`old/images_pre_pass2/`, and every overwritten result file in
`results/eval/paper1_iclr/old_fitted/`. New: `scripts/rederive_k95.py`, `scripts/make_fig_ladder.py`,
`make_iclr_figs.k95_direct` / `read_budget`, a `--protocol {direct,fitted}` flag (default `direct`)
on every budget-producing script, `*_k95_fitted.csv` and `c9_instrument_corpus_fitted.csv` twins
for the appendix row and for check 16. The audit found six edits §8.3 did not list, all applied:
`adaptive_baseline.py` had the fitted corpus budgets and the old rule hard-coded (both `tab:rules`
adaptive rows and the App. J at-rule numbers regenerate; the oracle row is now computed by the
script); "Fitting the transfer rule." said two fits; check 15 anchored on `1.38`; App. G and the
non-clinical section still named the three forms; `tab:recovery` and `tab:bandrecovery` captions
and the dagger; the training-seed sentences ("a small fraction" became "under half", since the
seed SD is 0.12 against a between-corpus spread of 0.29). Two findings changed sign or size and
are reported as measured: the budget-scaled collapse now ties the unscaled one (±0.090 against
±0.092; §4.1 says "leaves that agreement where it is", App. K and App. J follow), and the ladder
curve has a jag just past the 95% target (Synthea's two-code band, named in the caption; "at every
target we read" was dropped from "The tail."). `fig:ladder` sits in the body (p. 7); build 25 pp,
body ends p. 8 with slack, 0 overfull, 0 undefined, gate all green, §5.1/§5.2 greps clean.
Traceability: `scripts/traceability.md` "plan6 pass 2" section. Freeze:
`old/main_2026-09-20_plan6_pass2_done.tex`.

**Pass 3 (plan7, Andy 2026-09-21, executed the same day; audited and merged here as §9).**
"ONLY the analysis of the story as detailed in the abstract + direct supporting evidence. no
secondary curve fits or weird, complex analysis." The body now holds the abstract's sentences
and their direct evidence; the likelihood instrument, the ladder, per-corpus exponents, the
adaptive sampler, the width sweep, the collapse statistic and the utility task are appendix
material. Body ends p. 7, 25 pp, gate all green, 1 figure and 3 body tables. Backup
`old/main_2026-09-21_pre_plan7.tex`, freeze `old/main_2026-09-21_plan7_done.tex`.

**Pass 4 (from the 2026-09-21 review; audited and merged here as §10; executed 2026-09-21, see §10.6).** The
story-improving subset of the review response: the clinical budget range and a quantified
"nearly coincide" in §4.1 and Table 1, the "property of the data" claim scoped, vocabulary
width as tail evidence, a jackknife over corpora beside the clustered interval, Limitations
on Synthea's interval and the unweighted fit, and one CPU re-read of the four-step share at
three cohort sizes. The adaptive sampler, the utility task and the likelihood instrument stay
out of the body (rebuttal only), with one Conclusion clause on doubling pending Andy's yes.

**Pass 5 (Andy, 2026-09-22: "why is there only 7 pages? ... it should be 8"; executed the same
day, see §11).** The plan7 cut had left the body ending a third of the way down p. 7. Andy's
instruction is to use the 8-page budget, so the body material plan7 moved to the appendix came
back in order of how directly it supports the abstract: `tab:corpora` and `fig:ladder` into the
body, the likelihood instrument into Setup, the ladder and doubling sentences into "The tail",
"Per-corpus exponents", the 7-row `tab:rules`, "Adaptive decoding" and "Capacity and seeds" into
§4.2, the collapse and utility sentences into §4.1, and Findings 2/3 and Conclusion ¶3 back to
their pass 2 wording. Every pass 4 edit stays. Body ends p. 8, 26 pp, gate all green. This
supersedes §9.4 and the pass 3 "Do not" bullet in §6. Freeze `old/main_2026-09-22_body8_done.tex`.

**What the pasted framing (2026-09-20) got right and what the paper must not inherit.** Keep:
"rule" not "law"; the doubling reading; the block-size reading; the three qualifiers (measured
range, per-corpus exponents, common codes). Correct before use: the block-size table overstates
the long end (at thirty codes the pooled rule says six blocks of five while MIMIC-III measured
nine blocks of about three and MIMIC-IV five blocks of six; the rule's worst band miss, over
three steps, is there); the doubling factor is specific to the 95% target (the exponent runs
0.32 to 0.69 across targets); the rule is trustworthy from about five codes, since the one-to-two
code bands score nearly empty co-occurrence matrices; the square-root argument is against the
bare square root only (with a fitted prefactor it transfers held-out as well as the power form),
and the stronger reason to avoid it is that an exponent near one half is a coincidence of the
95% target; the cluster conjecture is not for the paper. `main.tex` itself still says
"power-law form" (L593) and "the power law above" (L673): both go.

---

## 0. Ground rules (binding on every edit; carried from plan5 §0 with plan6 amendments)

1. **(plan6) The headline is the shared curve and its tail.** Finding 1, the abstract, Figure 1's
   caption headline and the Conclusion lead on: one re-conditioning recovers most of the
   co-occurrence gain on every clinical corpus, about four steps recover the target on the
   common codes, and the four clinical curves nearly coincide in raw steps. Sublinear scaling
   with codes per visit stays a stated finding (Finding 2, §4.2) as what the tail does under
   the 95% target. The printed rule $K_{95} = 1.38 \cdot m^{0.43}$ stays in §4.2 with its
   clustered interval and held-out error (gate F7); it is called the fitted rule or the transfer
   rule, never a law (plan5 ground rule 1, "the trend stays the headline", is amended by this
   item and by nothing else). **(pass 2)** After §8 the printed rule is the one fitted on
   directly read budgets, $K_{95} = 1.51 \cdot m^{0.40}$ with interval [0.28, 0.48], and the
   paper carries one budget-reading protocol everywhere.
2. **Body gate is 8 pages.** `check_readability.py` allows 9 (check 2b), the submission gate is 8,
   camera-ready gets +1. **(plan6)** Concision target: body prose from 4,126 to about 3,500 words
   (per-section targets in §3.0), body ending on p. 8 with at least a third of a column of
   slack. Body carries at most 4 `\includegraphics` and 5 `tabular` (check 2); after this pass
   it carries 1 figure with three plotted panels and 5 tables (§3.9, §3.10). **(pass 3)** After §9 the body carries 1 figure and 3 tables
   (`tab:recovery`, `tab:clinical`, `tab:rules`) and ends on p. 7.
3. **`scripts/check_readability.py` binds.** Run it with the `longehr` env python from `paper1/`
   after a full build. Gates this pass touches, with the required outcome:
   - check 17: a budget phrase (`sublinear`, `step budget`, `fewest that recover`,
     `fewest steps`, `predictable before training`) precedes any blindness phrase in the
     abstract and in Finding 1, and Figure 1's caption headline contains one. The new headline
     (§3.5) says "step budget"; the new Finding 1 opens on "Step budget".
   - T0: `\paragraph{Findings.}` has exactly three `\item`s (§3.4 keeps three).
   - F7 / F7b: the tex prints `K_{95} \;=\; 1.38 \cdot m^{0.43}` and quotes 1.91 and 3.99
     (practitioner table); no `\sqrt{m}` printed as the rule.
   - check 13: 2.90 / 3.97 / 8.18 stay in the practitioner table.
   - check 12: `\paragraph{The axis.}` or the appendix anchor quotes 0.546 and 0.918 (the
     appendix anchor does; the body paragraph is rewritten in §3.9 and need not).
   - check 18: `\paragraph{Capacity and seeds.}` keeps "three widths", "one corpus", "two
     generation seeds" (§3.10 shortens around them). **(pass 3)** The paragraph is in App. I
     and check 18 scans the whole file.
   - check 4: no bare `$m$`, `$K$`, `K_{95}`, `\varphi` in the abstract, any heading, or a
     caption's first sentence (the new table captions in §3.9/§3.10 comply).
   - check 6: abstract ≤ 170 words, ≤ 3 decimals (§3.2 draft: digit-free).
   - check 2: `tab:fidelity` leaves the body and `tab:recovery` enters; the exponent ladder is a
     second block of `tab:slopes`, so the body stays at 5 tables. **(pass 3)** `tab:slopes` is
     deleted, the body holds 3 tables and `fig:ladder` is in App. E.
   - **Anchors that keep their exact wording**: `\paragraph{Findings.}`, `\paragraph{The axis.}`,
     `\paragraph{Capacity and seeds.}`, `\paragraph{The per-step separations behind
     Section~\ref{sec:premise}.}` (appendix), `\label{sec:endofbody}` on the Conclusion's last
     line. Renaming any of them means editing `check_readability.py` in the same pass.
4. **No number is compared across cohort sizes.** The new recovery tables normalise within one
   cohort per row and compare nothing across rows' cohort sizes; per-band rows carry their
   scored-visit counts (`tab:bands`).
5. **Back up before editing**: `cp latex/main.tex old/main_2026-09-20_pre_plan6.tex`, and the
   figure script `cp scripts/make_fig0_headline.py old/make_fig0_headline_2026-09-20_pre_plan6.py`.
6. **Build**: in `latex/`, `module load texlive/2024; pdflatex → bibtex → pdflatex ×3`.
   Confirm 0 errors, 0 overfull, 0 undefined, `\label{sec:endofbody}` on p. 8 in `main.aux`.
7. **No GPU time.** Every new number in this plan is read from existing result files with
   CSV-only scripts (precedent: reviews2 A2/A3 refits). The files: `results/eval/paper1_iclr/
   rk_{mimic,mimic_iv,eicu,synthea_covid_10k,movielens}_random_s*.csv` (per-corpus sweeps) and
   `results/eval/paper1_iclr/e13_mladder_{mimic,mimic_iv,eicu,synthea_covid_10k}.csv` (per-band
   sweeps). Every new printed value gets a row in `scripts/traceability.md`. **(pass 4)** §10 C3 re-scores
   cached cohorts on CPU; regenerating cohorts is not scheduled.
8. **(plan6) Parallel sessions.** Check `stat latex/main.tex` before every write; exact-match,
   all-or-nothing edits only; touch nothing under `paper2_old/` or `thesis/`.

---

## 1. The framing

### 1.1 The claim, number-free (the register the body must use)

One re-conditioning recovers most of the co-occurrence structure that one-code-per-step decoding
buys, on every clinical corpus we measured. Plotted against raw step count, the recovery curves
of four corpora spanning a fivefold range in codes per visit nearly coincide, and the
non-clinical control does not. Visit length, code rarity and the recovery target stretch only
the tail of that curve. Read at the 95% target on the common codes, the tail gives a budget of
about four steps at hospital scale that grows sublinearly with codes per visit; read at a
stricter target or on held-out likelihood, the same tail gives a larger budget and a steeper
exponent. Mean codes per visit predicts the 95% budget before training, with a stated held-out
error.

### 1.2 What it unifies

The submitted paper states five results side by side: about four steps; sublinear growth;
likelihood asks for twice the steps; rare codes need more; MovieLens has no knee. Under the
mechanism they are one curve read at different depths:

| Reading | Where the reading sits on the curve | Exponent (95% CI) | Budget at MIMIC-III scale |
|---|---|---|---|
| 90% target, co-occurrence | early tail | 0.32 [0.21, 0.43], band-resampled | 2.90 |
| **95% target, co-occurrence (pre-specified)** | tail | **0.43 [0.22, 0.61], clustered** | **3.97** |
| 99% target, co-occurrence | deep tail | 0.69 [0.47, 0.92], band-resampled | 8.18 |
| Held-out likelihood (95%) | deeper still | 0.85 [0.73, 0.99], clustered, 25 bands | 9.26 |
| MovieLens, co-occurrence | no knee | budget above visit length | 21.75 at 19.98 codes |

Every value already sits in the paper (`tab:threshold`, App. E "Likelihood exponent",
`tab:corpora`, `tab:box`). The ordering of the rows is the new statement, and it is what §4.2
opens on. Corpus heterogeneity reads the same way: MIMIC-IV's long visits keep a short tail
and eICU's do not, which is what a spread of exponents means. The frequency-band appendix is the
same tail seen by code rarity in place of visit length.

### 1.3 The three evidence pillars (numbers for the plan; the body states them qualitatively)

**Pillar A, the shared curve.** Share of the one-step to one-code-per-step co-occurrence gain
recovered at each step count, count-matched categorical head, random reveal, mean over the
train × generation seeds in each corpus's `rk_*_random_s*.csv`:

| Corpus | Codes per visit | 2 steps | 3 steps | 4 steps | 8 steps | Budget (fit) |
|---|---|---|---|---|---|---|
| Synthea-COVID | 2.14 | 0.94 | 0.95 | 1.00 | 1.01 | 2.19 |
| eICU | 4.04 | 0.92 | 0.97 | 0.99 | 1.00 | 2.33 |
| MIMIC-IV | 9.99 | 0.85 | 0.93 | 0.97 | 0.99 | 3.09 |
| MIMIC-III | 11.82 | 0.80 | 0.92 | 0.95 | 0.99 | 3.74 |
| MovieLens | 19.98 | 0.21 | 0.31 | 0.39 | 0.62 | 21.75 |

The collapse appendix already holds the summary statistic and uses it only to corroborate
sublinearity: curves in raw steps agree to within ±0.092, curves rescaled by the fitted budget
only to ±0.132, curves rescaled by visit length to ±0.953 (`e16_e17_law.json`,
`E1.6_collapse.*.band_max_abs_dev`). Rescaling by the budget makes the collapse worse. That is
the sentence the body has been missing.

**Pillar B, the tail within a corpus.** The same share per visit-length band
(`e13_mladder_*.csv`, `cooccur_pearson_phi`, mean over generation seeds per band and K):

| Corpus, band | Codes | 2 steps | 4 steps | 8 steps |
|---|---|---|---|---|
| eICU 5–6 | 5.4 | 0.95 | 0.99 | 1.00 |
| eICU 19–25 (longest) | 21.3 | 0.60 | 0.84 | 0.95 |
| MIMIC-IV 5–6 | 5.5 | 0.88 | 0.96 | 1.00 |
| MIMIC-IV 26–39 (longest) | 30.2 | 0.74 | 0.92 | 0.96 |
| MIMIC-III 5–6 | 5.5 | 0.69 | 0.90 | 0.97 |
| MIMIC-III 26–39 (longest) | 30.1 | 0.60 | 0.86 | 0.97 |

Within every corpus the second step's share falls slowly with visit length, four steps hold
above nine tenths on the thirty-code bands of MIMIC-IV and above six sevenths on MIMIC-III's,
and eight steps clear the target on every band from five codes up. The one-to-two-code bands
(MIMIC-III full-sequence agreement 0.107, band recovery at four steps 1.56) are noise and are
not quoted anywhere; the paper already calls them unspendable.

**Pillar C, the ladder** (§1.2 table): the exponent orders the readings by depth.

### 1.4 What does not change

The fitted rule and its interval; the leave-one-corpus-out comparison (`tab:rules`); the
documented clinical associations (`tab:clinical`); the HALO checkpoint sweep; the tail by
frequency band; the rate-preserving nulls; the width sweep; the likelihood instrument; every
appendix number. The block-size and doubling readings enter the practitioner table only (§3.12).

### 1.5 Vocabulary

| Use | Do not use |
|---|---|
| the fitted rule, the transfer rule, the power form | law, scaling law, power law, universal |
| the shared curve, the four curves nearly coincide | universal curve, master curve (body; App. K may keep "master curve" as the collapse term) |
| re-conditioning (defined once in §3: a decode of $K$ steps re-conditions $K-1$ times) | round, pass, iteration |
| the tail of the recovery curve; the recovery target; the instrument | reading depth, dial, knob, lens (thesis rule 20) |
| the knee (already defined in §4.1) | elbow, plateau |
| about four steps at hospital scale on the common codes | "about four" unqualified |

**Optional, Andy's call (not in the default pass).** A two-parameter affine form
$K_{95} \approx 1.7 + m/5.4$ fits the 28 bands as well as the power form (RMSE log 0.294 vs
0.300) and transfers held-out as well (pooled 0.344 vs 0.364); the square root with a fitted
prefactor transfers best of all (0.333). One appendix sentence in "Band set" saying the bands do
not separate the forms, plus one `tab:bandsets` row, would pre-empt the objection. It is a new
CSV-only fit, so it is listed here and not scheduled; the body never prints it either way.

---

## 2. Open work, in order

| # | Item | Cost | Section |
|---|---|---|---|
| 0 | Rebuild the frozen tex; confirm 24 pp, body ends p. 8, gate green; check `main.tex` mtime; back up | 15 min | §0.5, §0.6 |
| 1 | `scripts/make_recovery_tables.py` (new, CSV-only): `tab:recovery` (per corpus) and `tab:bandrecovery` (per band) as `latex/tables_generated/*.tex` or pasted tabulars; traceability rows | 1 h | §3.9, §3.13 |
| 2 | `scripts/make_fig0_headline.py`: bottom row becomes three panels (MIMIC-III curve with rates; the four clinical curves plus MovieLens in raw steps; budget against codes per visit with the rule); regenerate; copy to `latex/images/` | 1.5 h | §3.5 |
| 3 | Body text pass §3.2 to §3.11 with the §3.0 word targets; `tab:fidelity` to App. G; `tab:slopes` gains the ladder block | half a day | §3 |
| 4 | Appendix pass §3.13 (collapse interpretation, per-band table, "power law" wording, practitioner rows) | 1 h | §3.12, §3.13 |
| 5 | `check_readability.py`: confirm every gate in §0.3 still resolves (check 12's figure/table agreement now reads `tab:recovery` for Figure 1's middle panel if the check names the table; edit the check only if it names `tab:fidelity`) | 30 min | §0.3 |
| 6 | Audit greps §5.1, §5.2; rebuild; gate | 30 min | §5 |
| 7 | Cold re-read §5.4 | 30 min | §5.4 |
| 8 | Freeze `old/main_2026-09-2x_plan6_done.tex` | — | — |

---

## 3. Editing instructions

**(pass 3 note.)** §3.4 Findings items 2 and 3, §3.8 "Likelihood instrument", §3.10's
paragraph order and its "Per-corpus exponents", "Adaptive decoding" and "Capacity and seeds"
paragraphs, §3.11 Conclusion ¶3, and every `tab:slopes` sentence below are superseded by §9.1.
The rest of §3 stands as executed.

### 3.0 Word budget (body prose, tables and equations excluded; baseline 2026-09-20)

| Section | Now | Target | How |
|---|---|---|---|
| Introduction | 574 | 500 | "One model." trimmed (generator names live in Related Work); Findings rewritten at the same length |
| Related Work | 162 | 120 | one sentence per literature, citations kept |
| Model | 764 | 600 | architecture stays in full (Andy, 2026-09-10); training objective and decoding each lose their second explanation |
| Experimental Setup | 713 | 600 | metric lineage sentences to Related Work; controls paragraph to a pointer; "re-conditioning" defined here |
| §4.1 Structure Along the Axis | 465 | 380 | "The axis." rewritten on the shared curve; "The check." and "Rate-preserving nulls." merged to one short paragraph |
| §4.2 Scaling with Visit Length | 1,061 | 780 | opens on "The tail."; "Sensitivity." and "Likelihood budget." fold into it; "Fitting the transfer rule." and "Adaptive decoding." cut by a third |
| Conclusion | 387 | 300 | rewritten around the mechanism |
| **Total** | **4,126** | **3,280–3,500** | applied 2026-09-20: 3,8xx (see the execution status line); Model kept at full length by Andy's architecture rule, the remaining gap is in §4.2 and the Conclusion and is not pursued while p. 8 holds half a column of slack |

### 3.1 Title (L93–94)

Keep: "How Many Decoding Steps Do Diagnosis Codes Need?". The question still names the object
and the quantity, and the answer the paper now gives ("few, and the same few on every clinical
corpus") fits it better than before.

### 3.2 Abstract (L100–112)

Draft, digit-free, 167 words by `split()`, "step budget" precedes any blindness phrase (there
is none), no bare symbols, no "diffusion", no "law":

> Synthetic health records are generated one visit at a time, each visit's diagnosis codes
> emitted over some number of decoding steps. Codes committed in the same step cannot condition
> on each other, so committing too many loses which diagnoses co-occur. Published generators
> emit all codes at once or one code at a time. We generate several codes per step from one
> model whose any-order code head decodes at any step count, and we score each step count by
> rate-controlled co-occurrence agreement with real data. The step budget is the fewest steps
> that recover ninety-five percent of the gain from one-step to one-code-per-step decoding. On
> eICU, MIMIC-III and MIMIC-IV, one re-conditioning recovers most of that gain and about four
> steps recover the target on the common codes, along a curve that is nearly the same on every
> clinical corpus. Longer visits, rarer codes and stricter targets stretch only its tail. The
> budget therefore grows sublinearly with codes per visit, and mean codes per visit predicts it
> before training.

Re-run check 6 after pasting. What changed against the frozen abstract: the "any subset of a
visit's codes from the rest" clause is gone (Model says it), the shared curve and the tail are
in, "generally transfers" is gone (the LOCO result is in Finding 3 and §4.2).

### 3.3 Keywords (L114–116)

Unchanged.

### 3.4 Introduction (L133–279)

- ¶1 and ¶2 (L136–147): unchanged except the last sentence of ¶2, "The number of steps a visit
  needs has not been measured.", which stays as the gap.
- `\paragraph{One model.}` (L243–255): cut to about 90 words. Keep the any-order head, the
  "one checkpoint, block count chosen at decode time" sentence, the $\times$ explanation, and
  the sentence that the space between has not been instantiated for diagnosis-code generators.
  Drop the medGAN/EHRDiff/HALO/SynTEG sentence (Related Work has it with the same citations;
  L2b needs corpus citations, not generator citations, in the body).
- `\paragraph{Findings.}` (anchor; do not rename). Three items, drafts:

```latex
\item \textbf{Step budget.} One re-conditioning recovers most of the gain from one-step to
      one-code-per-step decoding on every clinical corpus, and about four steps recover $95\%$
      of it on the $200$ most frequent codes of eICU, MIMIC-III and MIMIC-IV. Plotted against
      raw step count, the recovery curves of the four clinical corpora nearly coincide, and the
      non-clinical control does not (Section~\ref{sec:axis}). Twenty disease associations named
      by the clinical literature saturate at the same step count (Table~\ref{tab:clinical}), and
      the one-step collapse reappears on a published external checkpoint
      (Appendix~\ref{sec:halo}).
\item \textbf{The tail.} Visit length, code rarity and the recovery target stretch only the
      tail of that curve. Read at the $95\%$ target, the budget grows sublinearly with codes per
      visit across $28$ visit-length bands of four corpora, with a corpus-specific exponent.
      Read at a stricter target or on held-out likelihood, the exponent rises
      (Section~\ref{sec:law}). Rarer codes need more steps than the common ones
      (Appendix~\ref{app:tail}).
\item \textbf{Transfer rule.} Mean codes per visit predicts the budget before any checkpoint
      exists. Held out corpus by corpus, the fitted rule beats a best constant, always
      autoregressing and a transferred confidence-adaptive sampler (Section~\ref{sec:law}). One
      rate-controlled co-occurrence check over a generated cohort then shows how much joint
      structure the decode kept, at the cost of one pass (Section~\ref{sec:axis}).
```

  The closing sentence after the list stays: the rule tells the designer how many steps to
  build for before training, and the check informs that choice on the generated cohort.
  Check 17: "Step budget" opens item 1; no blindness phrase appears in the list.

### 3.5 Figure 1 (L155–231; `scripts/make_fig0_headline.py`)

- Top TikZ panel: unchanged.
- Bottom row becomes three panels at full text width, each with a plain-word title and thin
  rules between them (house rule 9), one colour and marker per corpus as everywhere:
  - **Bottom left** (as now): MIMIC-III co-occurrence and per-code rates against decoding steps,
    budget dashed. Title stays "Joint structure saturates after a few steps".
  - **Bottom middle** (new): the share of the gain recovered, $R(K)$, against raw step count on
    a log axis, for Synthea, eICU, MIMIC-IV and MIMIC-III, with MovieLens in grey as the control
    and the 95% target as a dashed line. Data: the per-corpus `rk_*_random_s*.csv` sweeps,
    `family == categorical`, `decode_order == random`, mean over seeds per K, normalised by each
    corpus's own one-step and full-sequence endpoints (the same computation as
    `tools/e16_e17_law.py::load_curves`). Title: "The same curve on every clinical corpus".
    Subtitle: "share of the one-step to one-code-per-step gain recovered".
  - **Bottom right** (the current right panel, narrowed): step budget against codes per visit,
    log-log, 28 bands, the fitted rule solid, one code per step dashed. Title stays "Longer visits
    need more steps, but far fewer than one per code".
- Caption, headline first (check 17 needs a budget phrase in it):

```latex
\caption{\textbf{One re-conditioning recovers most of the co-occurrence gain on every clinical
corpus, and the step budget that remains grows only with the tail.} Top: one trained
checkpoint decoded at one, four and twelve steps, with arcs showing what conditions on what.
Published generators sit at the two grey ends, and the blue row between them is the one this
paper instantiates and measures. Bottom left: agreement with real MIMIC-III data against
decoding steps, on co-occurrence (Equation~\ref{eq:phi}) and on per-code rates, with the budget
(Equation~\ref{eq:rk}) dashed. Bottom middle: the share of the one-step to one-code-per-step
gain recovered against step count, one curve per corpus, the non-clinical control in grey.
Bottom right: step budget against codes per visit, log-log, with the fitted rule of
Section~\ref{sec:law} solid and one code per step dashed (detail in Figure~\ref{fig:law}).}
```

- If three panels do not read at print size (legend font under 7 pt was a round-2 nit), fall
  back to two panels (left and middle) and move `fig:law` from App. E into §4.2 at
  `0.8\linewidth`; the body figure count allows it, the page budget must be paid in §4.2 prose.

### 3.6 Related Work (L281–304)

Cut to about 120 words in two paragraphs: (i) discrete record generators sit at the two ends,
one sentence each for the autoregressive and one-shot families with their citations, and
\citet{yan2022multifaceted} on per-code metrics passing while joint structure fails; (ii) the
axis predates this work, one sentence listing the any-order, blockwise and masked-diffusion
lineage with `ou2025radd` kept (check 7b), one sentence for parallel decoding and classifier
chains, then the gap sentence unchanged: that literature establishes the axis, does not say
where a corpus's budget falls, and gives no rule that predicts it before training.

### 3.7 Model (L306–369)

- `\paragraph{Architecture.}`: unchanged (Andy's rule: the architecture stays in the main text).
- `\paragraph{Training objective.}`: keep the masking recipe and the any-order likelihood
  sentence with its two citations; cut "Because $|R|$ takes every value ... This is what lets one
  checkpoint decode at every step count." to one sentence ("The head therefore learns to predict
  any subset of a visit's codes from any other subset, which is what lets one checkpoint decode
  at every step count."). Keep the Bernoulli-head and the other-heads sentences.
- `\paragraph{Decoding.}`: keep the definitions of $m$ and $K$, block sizes, the Gumbel-top-$b$
  draw, the two ends, and "Everything else is identical at every $K$". Add the definition the new
  framing needs: "A decode of $K$ steps re-conditions $K-1$ times, once after each block but the
  last." Cut the two Bernoulli sentences at the end to one ("At one step we also report the
  Bernoulli head, the sigmoid multi-hot family of one-shot generators; every per-step comparison
  and every budget uses the categorical head.").

### 3.8 Experimental Setup (L371–456)

- `\paragraph{Co-occurrence metric.}`: keep through the gain-over-null definition and the
  per-code rate comparison. Cut the closing lineage ("The co-occurrence score is ours. It belongs
  to ... null-corrected form.") to one sentence and point at App. B, which already carries the
  full statement.
- `\paragraph{The step budget.}`: keep the two citations and Equation 2. Cut the diffusion and
  parallel-decoder precedent sentence (App. B "Budget metrics" has it). Keep the normalisation
  sentence and the saturating-fit sentence.
- `\paragraph{Likelihood instrument.}`, `\paragraph{Corpora.}`, `\paragraph{Scope.}`: unchanged.
- `\paragraph{Protocol.}`: keep early stopping, cohort size, the non-convergence sentence, the
  bands sentence. Cut the six-controls sentences to one: "Six pre-specified controls were run
  before anything was fitted and all pass, with one qualification set out in
  Appendix~\ref{app:gates}."

### 3.9 Results §4.1 (L458–584)

- Floats: `tab:fidelity` moves to App. G (Per-Corpus Results) unchanged; it stays the source of
  Figure 1's left panel (check 12 reads the appendix anchor). `tab:recovery` enters in its place,
  single column, `\scriptsize`:

```latex
\begin{table}[t]
\caption{\textbf{Share of the co-occurrence gain recovered by step count, by corpus.} The gain
is from one-step to one-code-per-step decoding on the count-matched categorical head,
Equation~\ref{eq:rk}, mean over seeds. MovieLens is the non-clinical control. The budget is read
off the saturating fit of Section~\ref{sec:measurement}.}
\label{tab:recovery}
\centering \scriptsize \setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrr}
\toprule
Corpus & Codes/visit & 2 steps & 3 steps & 4 steps & 8 steps & Budget \\
\midrule
Synthea   & 2.14  & 0.94 & 0.95 & 1.00 & 1.01 & 2.19 \\
eICU      & 4.04  & 0.92 & 0.97 & 0.99 & 1.00 & 2.33 \\
MIMIC-IV  & 9.99  & 0.85 & 0.93 & 0.97 & 0.99 & 3.09 \\
MIMIC-III & 11.82 & 0.80 & 0.92 & 0.95 & 0.99 & 3.74 \\
MovieLens & 19.98 & 0.21 & 0.31 & 0.39 & 0.62 & 21.75 \\
\bottomrule
\end{tabular}
\end{table}
```

  Values above 1 at 8 steps are seed noise past the ceiling; print them as measured and say so in
  App. G. `tab:corpora` and `tab:clinical` stay.
- `\paragraph{The axis.}` (anchor name kept; body rewritten, about 150 words):

> Figure~\ref{fig:headline} (bottom left) is the central measurement, the count-matched
> categorical head on MIMIC-III. We find that co-occurrence agreement climbs steeply over the
> first few steps and saturates at a step budget under four, and that the second step alone
> recovers most of the gain between one-step and one-code-per-step decoding
> (Table~\ref{tab:recovery}). Over the same range the per-code rate correlation barely moves.
> The same holds on every clinical corpus. Plotted against raw step count, the recovery
> curves of the four corpora nearly coincide
> (Figure~\ref{fig:headline}, bottom middle). Rescaling step count by each corpus's fitted budget
> makes the curves agree less well, and rescaling by visit length makes them disagree
> (Appendix~\ref{app:collapse}). The non-clinical control climbs slowly across the whole range
> and never saturates. Every generated code is a real ICD-9 code, and codes per visit sit
> slightly under the real value at every step count (Appendix~\ref{app:corpora}). Neither history
> length nor reveal order explains the climb (Appendix~\ref{app:rivals}).

- `\paragraph{Clinical associations.}`: keep, trimmed to about 110 words (drop "We ran no
  phenotyping algorithm and fitted no risk model." only if F8's hedge window still covers the
  Introduction's "phenotyping"; otherwise keep it).
- `\paragraph{The check.}` and `\paragraph{Rate-preserving nulls.}` merge into
  `\paragraph{One check.}`, about 60 words: a single pairwise co-occurrence correlation,
  controlled for the per-code rates, separates one-step decoding from every multi-step decode
  by many seed standard deviations and resolves the successive step counts up to the knee;
  three rate-preserving nulls built from real visits score near the ceiling on the per-code rate
  correlation generators are validated on and recover a small share of the joint structure
  (Appendix~\ref{app:decode}). The "any statistic linear in the per-code rates" sentence stays.

### 3.10 Results §4.2 Scaling with Visit Length (L586–724)

Heading unchanged (four words). Order after the pass: `\paragraph{The tail.}` → `tab:slopes`
(two blocks) → `\paragraph{Fitted rule.}` with the equation → `\paragraph{Per-corpus
exponents.}` → `tab:rules` → `\paragraph{Fitting the transfer rule.}` → `\paragraph{Adaptive
decoding.}` → `\paragraph{Capacity and seeds.}`.

- `\paragraph{The tail.}` (new, about 130 words; absorbs "Sensitivity." and "Likelihood
  budget."):

> What visit length changes is the tail of the recovery curve. Within each corpus, the share of
> the gain the second step recovers falls slowly as visits lengthen, four steps stay near the
> target on the longest bands, and eight steps clear it on every band from five codes up
> (Appendix~\ref{app:corpora}, Table~\ref{tab:bandrecovery}). A stricter target reads the budget
> further along that tail. We find that the exponent of the fitted rule rises with the recovery
> target and is larger again on held-out likelihood, the stricter instrument
> (Table~\ref{tab:slopes}, lower block). The non-clinical control, whose curve has no knee, ends
> that ordering. The budget read off held-out likelihood is about twice the co-occurrence
> budget on every corpus, so we recommend doubling when likelihood is the target. Varying the
> estimator, the saturating form and the band set moves the exponent by about half its value
> and the predicted budget by a fraction of a step, with every setting excluding zero and one
> (Appendix~\ref{app:gates}).

- `tab:slopes` gains a lower block. Caption: "\textbf{Scaling exponent by corpus, and by recovery
  target and instrument.} Upper block: fitted per corpus on the visit-length bands of the pooled
  rule at the 95% target, least-squares $t$-intervals. Lower block: pooled over the 28 bands at
  each target and on held-out likelihood over the 25 bands that carry it, with the interval the
  text quotes. Spendable bands are those whose budget lies inside the step counts the band can
  realise." Lower block rows: 90% target 0.32 [0.21, 0.43]; 95% target 0.43 [0.22, 0.61]
  (bold, pre-specified); 99% target 0.69 [0.47, 0.92]; held-out likelihood 0.85 [0.73, 0.99];
  a last row "MovieLens" with "no knee" in the exponent column. All values already print in
  `tab:threshold` and App. E; the table carries them into the body so the prose can stay
  qualitative (house rule 1).
- `\paragraph{Fitted rule.}` (the current section opening, cut to about 110 words): one
  measurement costs four decodes and under a minute per ten thousand patients; one point per
  band; the equation; the interval excludes zero and one; the held-out error sentence; the
  clinical-only and constrained-form refits move the exponent slightly (pointer to
  `tab:bandsets`). Replace "Fitting a power-law form over those bands gives" with "Fitting a
  power form over those bands gives", and "which gives the power law above" (L673) with "which
  gives the rule above".
- `\paragraph{Per-corpus exponents.}` (about 80 words): the common-slope test rejects pooling;
  the four exponents spread and every one excludes one; Synthea's includes zero; the spread is
  the corpora's tails, since re-training MIMIC-III moves its exponent by a small fraction of the
  between-corpus spread (App. E); the cost of using the pooled rule on a corpus with its own
  exponent is of the order of the held-out error the rule already carries.
- `\paragraph{Fitting the transfer rule.}` (285 → about 180 words): keep the two-fits
  explanation in two sentences, the regression, the clustered bootstrap reason, the LOCO
  protocol, the best-constant and always-autoregress definitions, "we attach no $p$-value to
  four points", and the "we find that" result sentence. Cut the observed-over-predicted sentence
  (App. J has it).
- `\paragraph{Adaptive decoding.}` (149 → about 80 words): the MaskGIT sampler, ties at matched
  step count, recovers more below the knee, threshold is a per-corpus parameter so transferred
  it does worse than a constant and tuned on the target it beats the rule; "with a checkpoint
  and a minute available, measuring is the better choice. The rule is for when neither is
  available."
- `\paragraph{Capacity and seeds.}` (anchor; 133 → about 90 words, keeping "three widths",
  "one corpus" and "two generation seeds" for check 18).
- `\paragraph{Sensitivity.}` and `\paragraph{Likelihood budget.}`: deleted; their content is in
  "The tail." and the practitioner table.

### 3.11 Conclusion (L726–758)

Four paragraphs, about 300 words, digit-free, `\label{sec:endofbody}` on the last line:

> The number of decoding steps a visit's diagnosis codes need is small, and it is nearly the
> same on every clinical corpus we measured. One re-conditioning recovers most of the
> co-occurrence structure that one-code-per-step decoding buys, and about four steps recover
> the target on the common codes of eICU, MIMIC-III and MIMIC-IV. Visit length, code rarity and
> the recovery target stretch only the tail of that curve. Where a checkpoint exists, measure
> it and round up. Where none does, mean codes per visit predicts the budget to within a stated
> error.
>
> [the one-model paragraph, unchanged but for "covers the space between" → "covers the space
> between one-shot and one-code-per-step generation with one set of weights"; the
> documented-association sentence stays]
>
> Read at the ninety-five percent target, the tail gives a budget that grows as a power of
> visit length with an exponent below one in every corpus, and the exponent is corpus-specific.
> Read at a stricter target or on held-out likelihood, the same tail gives a larger budget and a
> steeper exponent, and on a non-clinical record corpus the curve has no knee. The pooled fit is
> a transfer rule with a stated held-out error. Held out corpus by corpus, it beats a best
> constant, always autoregressing, and a transferred confidence-adaptive sampler.
>
> [the design-guidance paragraph, unchanged, then the contribution paragraph unchanged with
> `\label{sec:endofbody}`]

### 3.12 Practitioner table, App. C `tab:box`

- Row 1 "How many steps, and to recover what?": unchanged (F7, check 13 anchors).
- New row after it, "How much does the first re-conditioning buy?": "Most of the gain. On the
  three hospital corpora the second step recovers most of the one-step to
  one-code-per-step gain and the fourth step recovers the target (Table~\ref{tab:recovery}).
  On the longest visits the second step's share is smaller and eight steps clear the target
  (Table~\ref{tab:bandrecovery})."
- New row "How does the budget move with visit length?": "Slowly. At the $95\%$ target, doubling a visit's codes multiplies the fitted budget by
  $2^{0.43} = 1.35$, and the codes committed per block grow with the visit
  (Table~\ref{tab:bands}, Figure~\ref{fig:law}); at thirty codes the corpora differ most. The
  rule is measured from about two to thirty codes per visit and is best determined from five
  up."
- Row "What if I am unsure?": unchanged.
- "Use the fitted rule in place of the square root of $m$" sentence: keep, add "an exponent
  near one half is specific to the $95\%$ target (Table~\ref{tab:slopes})".

### 3.13 Appendix

- App. E "Budget definition" paragraph after `tab:threshold`: add one sentence, "Read together
  with the likelihood exponent below and the non-clinical control, the exponent orders the
  readings by how far along the tail each is taken (Table~\ref{tab:slopes})."
- App. E "Likelihood exponent": unchanged.
- App. G Per-Corpus Results: receives `tab:fidelity` unchanged; receives `tab:bandrecovery`
  (per-band recovery at 2, 4, 8 steps, the 24 bands from three codes up, scored visits in
  `tab:bands`; caption "\textbf{Share
  of the co-occurrence gain recovered at two, four and eight steps, per visit-length band.}");
  one sentence that values above one are seed noise past the ceiling and that the one-to-two
  code bands are omitted as nearly empty (App. E); MIMIC-III 5–6 is daggered as unspendable.
- App. K Curve Collapse: add the interpretation paragraph, "The unscaled collapse is the
  tightest of the three. Dividing step count by each corpus's fitted budget widens the band,
  and dividing by visit length widens it several times over. The budget is therefore
  first-order the same across corpora and second-order a function of visit length, which is
  the ordering Section~\ref{sec:law} reports." Caption unchanged.
- App. A Limitations, "Corpus dependence": add "The 28 bands do not separate the power form
  from other two-parameter forms; the power form is the pre-specified one." (only if the
  optional §1.5 refit is run; otherwise no sentence).
- Whole file: `grep -n 'power law\|power-law'` must return nothing; `law` survives only in
  `\label{sec:law}`, `\ref{sec:law}`, `\label{fig:law}`, `\ref{fig:law}`.

### 3.14 What the pass must not touch

The four gate anchors (§0.3), the printed rule and its interval, `tab:clinical`, `tab:corpora`,
`tab:rules` and every appendix number, the Findings item count, the "three widths / one corpus /
two generation seeds" sentence, the Data and Code and IRB statements, the preamble.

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


**(plan6) Rules 14 to 22 of `thesis/plan_committee_revision.md` §13 (Andy, 2026-09-20) bind
this pass too**: say it in one move; no hedges on measured results; no signposting; no
connective openers ("However", "Therefore", "Moreover" and the rest) and no concession openers;
plain verbs and plain quantities; no evaluative adjectives on the work; no framing by analogy
(no "dial", "lens", "picture", "story"); no "by" passives, no bare "This", no rhetorical
questions in body text, no "respectively", no "both X and Y"; evidence named in the same
sentence or the next, nothing announced twice. The grep in §5.2 covers the words these rules
name. Every draft in §3 was written under them; re-read each once more before pasting.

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

### 5.2 Framing audit (run in `latex/`)

```bash
grep -n -i 'power law\|power-law\|scaling law\|universal\|master curve' main.tex | grep -v 'app:collapse\|fig_collapse'   # expect empty (App. K may keep "master curve")
grep -n -i '\blaw\b' main.tex | grep -v 'sec:law\|fig:law'                                   # expect empty
grep -n -i 'dial\|knob\|lens\|picture\|story\|narrative\|landscape\|journey\|shed light\|bridge the gap\|fill the gap' main.tex   # expect empty
grep -n -i '^\s*\(However\|Moreover\|Furthermore\|Therefore\|Thus\|Hence\|Notably\|Interestingly\|Overall\|In summary\|Taken together\)' main.tex   # expect empty
grep -n -i '\bmay\b\|\bmight\b\|\bcould\b\|potentially\|arguably\|somewhat\|relatively\|largely\|essentially' main.tex | awk -F: '$1>=135 && $1<=760'   # read each; results sentences must have none
grep -n -i 'respectively\|both .* and\|as well as\|It is clear\|There is\|There are\|^This ' main.tex | awk -F: '$1>=135 && $1<=760'   # read each
grep -n 're-condition' main.tex | head -3                                                     # first hit must be the §3 Decoding definition
grep -c 'tab:recovery\|tab:bandrecovery' main.tex                                            # both labels defined and referenced
awk '/\\begin\{abstract\}/{f=1;next}/\\end\{abstract\}/{f=0}f' main.tex | wc -w              # ≤ 170
awk '/\\begin\{abstract\}/{f=1;next}/\\end\{abstract\}/{f=0}f' main.tex | grep -c '[0-9]'   # 0
```

Baseline on the frozen tex (2026-09-20): "power-law" L593, "power law" L673; no "universal";
no "dial/knob/lens"; abstract 169 words, digit-free.

### 5.3 Gate and build

```bash
cd latex && module load texlive/2024 && pdflatex main && bibtex main && pdflatex main && pdflatex main && pdflatex main
grep -c 'Overfull' main.log; grep -c 'undefined' main.log        # 0 and 0
grep 'sec:endofbody' main.aux                                    # page 8
cd .. && <longehr python> scripts/check_readability.py           # all checks passed
```

### 5.4 Cold re-read

Read the abstract, Introduction ¶1–2, the three Findings, Figure 1 and its caption, `tab:recovery`,
"The axis.", "The tail.", `tab:slopes` and the Conclusion twice. Once as the round-2
methodological reviewer who wrote W9 ("clarity is well below what this content needs") and W2
("a boxed law and a paragraph explaining why it is not a law"): every claim sentence must name
its evidence, no sentence may describe the text, and the rule must read as a consequence of the
tail. Once as the clinical-ML reviewer who asked "Why ML4H?": each of those units must name
diagnosis codes or health records before it names a curve, a band or an axis. Then read
`tab:box` as a data-sharing officer: every row answers in terms of codes, visits and steps.

---

## 6. Do not

- Demote the shared-curve headline, unprint the fitted rule, or move `tab:recovery`,
  `tab:clinical` or `tab:rules` out of the body. **(pass 3)** `tab:slopes` is deleted.
- Write "law", "scaling law", "universal" or "master curve" in the body; write "power law"
  anywhere.
- Print the bare square root as the rule (F7b), or print the optional affine form in the body.
- Rename any of the four gate anchors or the `sec:endofbody` label without editing
  `check_readability.py` in the same pass.
- Re-tune the Synthea exponent, drop Synthea from the pre-specified set, or refit the rule on
  a new band set; the clinical-only and constrained refits already sit in `tab:bandsets`.
- Quote the one-to-two-code bands' recovery values anywhere; they are unspendable.
- Compare any co-occurrence number across cohort sizes (the per-band table normalises within
  each band's own cohort and carries the scored-visit count).
- Reintroduce "diffusion" into the abstract or Introduction prose, or drop `ou2025radd`.
- Spend GPU time; add an architecture, a text corpus or another non-clinical control.
- Touch `paper2_old/` or `thesis/`, or edit `main.tex` while its mtime differs from the one
  read at the start of the session.
- **(pass 2)** Print a fitted budget anywhere in the body once §8 is applied, mix the two
  reading protocols in one table, or drop the pre-specified route from the appendix without its
  numbers; call the direct reading "pre-specified" (it is not; §8.6 has the disclosure).
- **(pass 3, superseded by pass 5)** The plan7 rule that the body carries only the abstract's
  sentences was lifted by Andy on 2026-09-22 ("it should be 8"): the likelihood instrument, the
  ladder, per-corpus exponents, the adaptive sampler, the width sweep, the collapse sentence and
  the utility sentence are back in the body (§11). Do not cut them again without an instruction.
- **(pass 4)** Regenerate cohorts for the cohort-size check (§10.3 C3 is CPU-only).
- **(pass 5)** Let the body spill to p. 9: after §11 the body ends about nine tenths of the way
  down p. 8, so any further body addition must be paid for by a cut of the same size.

---

## 7. Numbers behind this plan, and how they were produced (2026-09-20)

All from existing files; nothing was trained or decoded. Python is the `longehr` env
(`~/miniconda3/envs/longehr/bin/python`).

**Per-corpus recovery (§1.3 Pillar A).** For each corpus, concatenate
`results/eval/paper1_iclr/rk_<corpus>_random_s*.csv`, keep `family == categorical` and
`decode_order == random`, take the mean of `cooccur_pearson_phi` per `K`, and normalise by the
first and last grid points: $R(K) = (Q(K) - Q(1)) / (Q(K_{\max}) - Q(1))$. This is
`tools/e16_e17_law.py::load_curves` without the fit. Endpoints: eICU 0.619 → 0.970 (12 grid
points, $K_{\max} = 73$), MIMIC-IV 0.748 → 0.971 (11, 39), MIMIC-III 0.546 → 0.918 (11, 39),
Synthea 0.852 → 0.980 (10, 18), MovieLens 0.394 → 0.987 (11, 40). The categorical one-step
anchors differ from `tab:corpora`'s Bernoulli one-step column by design (App. G says so).

**Per-band recovery (§1.3 Pillar B).** `results/eval/paper1_iclr/e13_mladder_<corpus>.csv`,
group by `band`, mean of `cooccur_pearson_phi` per `K` over `gen_seed`, same normalisation;
`m_band_mean` is the band's codes per visit. Bands 1–2 on every corpus and MIMIC-III 3–4 have
full-sequence agreement under 0.3 and are not to be quoted.

**Alternative forms on the 28 bands (§1.5 optional).** From `images/fig2_law_table.csv`,
`source == visit-length strata`. Unweighted least squares; leave-one-corpus-out pooled RMSE on
the log scale:

| Form | Coefficients | RMSE log, in-sample | RMSE log, held out |
|---|---|---|---|
| Power $a\,m^{b}$ (pre-specified) | $a = 1.38$, $b = 0.43$ | 0.300 | 0.364 |
| Affine $a + b\,m$ | $a = 1.73$, $b = 0.185$ | 0.294 | 0.344 |
| Square root $a\,\sqrt{m}$ | $a = 1.20$ | 0.307 | 0.333 |
| Log-linear $a + b \ln m$ | $a = 0.64$, $b = 1.52$ | 0.371 | 0.521 |
| Best constant (geometric mean) | 3.23 | 0.490 | 0.497 |

**Per-corpus power fits on the same bands** (matches `tab:percorpus`): eICU $a = 0.91$,
$b = 0.59$; MIMIC-III $a = 1.17$, $b = 0.59$; MIMIC-IV $a = 1.59$, $b = 0.31$; Synthea
$a = 2.47$, $b = 0.07$. Codes per block at the longest band: eICU 21 codes in 8.3 steps (2.6
per block), MIMIC-III 30 codes in 9.0 steps (3.3), MIMIC-IV 30 codes in 5.1 steps (5.9).

**Pooled-rule arithmetic used in `tab:box` (§3.12).** $2^{0.43} = 1.35$ (a doubling adds about
a third); $2^{0.22} = 1.17$ and $2^{0.61} = 1.53$ at the clustered interval's ends; at the 90%
and 99% targets $2^{0.32} = 1.25$ and $2^{0.69} = 1.61$. Codes per block under the rule: 1.1 at
2 codes, 1.6 at 4, 2.4 at 8, 3.0 at 12, 4.0 at 20, 5.0 at 30. Increments per doubling of $m$
from 2 to 32 codes: 0.65, 0.87, 1.17, 1.58 steps.

**Traceability rows to add** (`scripts/traceability.md`): `tab:recovery` cells →
`rk_*_random_s*.csv`, `cooccur_pearson_phi`, family-matched mean over seeds, normalised per
corpus; `tab:bandrecovery` cells → `e13_mladder_*.csv`, same column, per band; the
`tab:slopes` lower block → `tab:threshold` (rows 1–3), App. E likelihood exponent (row 4),
`tab:corpora` MovieLens (row 5); Figure 1 middle panel → the `tab:recovery` computation.

---

## 8. Pass 2: one budget-reading protocol (decided 2026-09-20 evening; executed the same day, see the execution status above)

### 8.1 The protocol

**The whole scaling analysis, in one breath.** For each of the 28 visit-length bands, decode
once at every step count and measure the share of the co-occurrence gain recovered. Read off
each measured curve the step count at which it crosses the target. Plot the 28 readings against
codes per visit on log-log axes and fit one line; its slope is the exponent. Reading the same
curves at every target from eighty to ninety-nine percent, and on held-out likelihood, gives the
exponent as a function of reading depth, which is the ladder, drawn as one curve
(Figure~`fig:ladder`, §8.3). That is the entire analysis; the paragraphs below are its details.

For every cohort, band or instrument, the budget at target $\tau$ is read off the measured
recovery curve: average the score over seeds at each grid step count, normalise by the curve's
own first and last grid points (Equation~2), find the first grid interval whose upper end
reaches $\tau$, and interpolate linearly in $\log K$ inside it. No saturating form, no winner
selection, no per-band fit. Across the 28 visit-length bands, one power law is fitted by
unweighted least squares of $\log K_{95}$ on $\log m$, with the same two bootstraps as before.
A crossing read off the grid can never exceed the grid, so the "unspendable band" category is
gone; the four bands whose visits hold at most two codes read a budget of about two, which is
one code per step for them, and they stay in the pre-specified band set.

**Numbers the protocol produces** (all from files on disk; script in §8.5):

| Quantity | Two fits (printed now) | One fit (pass 2) |
|---|---|---|
| Rule | $1.38\,m^{0.43}$ | $1.51\,m^{0.40}$ |
| Exponent interval, resampling corpora | [0.22, 0.61] | [0.28, 0.48] |
| Exponent interval, resampling bands | [0.29, 0.57] | [0.34, 0.48] |
| Fit error, log | 0.300 | 0.220 |
| Held-out error, log (pooled; per corpus) | 0.364 (0.36, 0.33, 0.27, 0.47) | 0.259 (0.23, 0.24, 0.15, 0.37) |
| Rule at $m = 11.82$ / $2.14$ | 3.97 / 1.91 | 4.06 / 2.05 |
| Budgets at 90 / 95 / 99 % from the rule at 11.82 | 2.90 / 3.97 / 8.18 | 3.04 / 4.06 / 7.91 |
| Exponent at 90 / 95 / 99 % | 0.32 / 0.43 / 0.69 | 0.27 / 0.40 / 0.59 |
| Likelihood exponent, 25 bands (co-occurrence on the same bands) | 0.85 (0.36) | 0.64 (0.38) |
| Per-corpus exponents Synthea / eICU / MIMIC-IV / MIMIC-III | 0.07 / 0.59 / 0.31 / 0.59 | 0.18 / 0.45 / 0.35 / 0.47 |
| Training-seed SD of the MIMIC-III exponent (3 runs) | 0.09 | 0.12 |
| Corpus budgets, co-occurrence: Synthea / eICU / MIMIC-IV / MIMIC-III / MovieLens | 2.19 / 2.33 / 3.09 / 3.74 / 21.75 | 2.77 / 2.52 / 3.44 / 3.91 / 30.97 |
| Corpus budgets, likelihood | 4.83 / 5.52 / 8.41 / 9.26 / 11.48 | 4.50 / 4.84 / 6.74 / 7.11 / 10.83 |
| Width sweep 64 / 128 / 256 | 4.31 / 3.91 / 3.63 | 4.43 / 4.07 / 3.85 |
| Scored vocabulary 100 / 200 / 500 codes | 2.82 / 3.69 / 5.59 | 2.95 / 3.89 / 5.55 |
| Frequency bands 0–4, MIMIC-III (gain-over-null) | 4.25 / 10.9 / 9.5 / 7.9 / 8.5 | 4.6 / 12.0 / 22.3 / 7.5 / 6.7 |
| Frequency bands 0–4, MIMIC-IV (gain-over-null) | 3.9 / 5.5 / 14.6 / 6.3 / 6.2 | 4.1 / 5.1 / 9.6 / 8.4 / 5.5 |

Every claim the body makes survives: about four at hospital scale, likelihood about twice,
capacity moves the budget by a fraction of a step, every per-corpus exponent below one with
Synthea's near zero, the exponent ladder ordered by reading depth (0.27 < 0.40 < 0.59 < 0.64,
MovieLens above one code per step), the commonest frequency band near four with every rarer
band above it, the seed spread of the exponent below the between-corpus spread. The largest
single changes are eICU's longest band (8.3 fitted, 5.7 read) and MIMIC-III's shortest (1.07
fitted, 1.75 read), which is where the saturating fit was extrapolating.

**The ladder as one curve** (28 bands, direct reading, 1,000 bootstrap resamples; likelihood
on the 25 bands that carry it):

| Target | Exponent, co-occurrence | Bands CI | Corpora CI | Fit error, log | Exponent, likelihood |
|---|---|---|---|---|---|
| 80 % | 0.14 | [0.08, 0.20] | [0.06, 0.20] | 0.14 | 0.30 |
| 85 % | 0.19 | [0.12, 0.26] | [0.10, 0.25] | 0.18 | 0.36 |
| 90 % | 0.27 | [0.20, 0.35] | [0.18, 0.35] | 0.20 | 0.49 |
| 92.5 % | 0.33 | [0.26, 0.43] | [0.22, 0.42] | 0.23 | 0.56 |
| **95 %** | **0.40** | [0.33, 0.48] | [0.28, 0.48] | 0.22 | 0.64 |
| 97.5 % | 0.45 | [0.28, 0.63] | [0.13, 0.64] | 0.33 | 0.76 |
| 99 % | 0.59 | [0.39, 0.83] | [0.36, 0.79] | 0.37 | 0.87 |

The exponent rises monotonically with the target on both instruments, likelihood sits above
co-occurrence at every target, and the intervals are tight up to the pre-specified target and
widen past it. Per corpus, eICU and MIMIC-III rise steeply (0.19 to 0.79 and 0.18 to 0.79
from 80 to 99 %), MIMIC-IV gently (0.09 to 0.45) and Synthea stays near zero at every target;
per-corpus values above 95 % are noise and are not drawn.

**Top-rung caveat to carry into the text.** A crossing at ninety-nine percent sits on the flat
part of every curve, so the top of the ladder is the least determined reading; the body says
so in one sentence (§8.3, "The tail.") and the figure's ribbon shows it.

**Interval caveat to carry into the text.** The bootstrap over bands now gives a narrower
interval than the bootstrap over corpora on the low side and the same on the high side; the
text keeps quoting the corpus-resampled interval, and the caption of `tab:bandsets` keeps
printing both.

### 8.2 The alternative not taken

A single surface, $1 - R = c\, m^{\beta} K^{-\alpha}$, fitted once over the 116 band points
with $K \ge 2$ and $K \le m$, gives $\alpha = 1.72$, $\beta = 0.73$, exponent
$\beta/\alpha = 0.42$ (bootstrap over bands [0.18, 0.65], over corpora [0.19, 0.75]),
explaining about seven tenths of the variance of $\log(1-R)$. The exponent is threshold-free by
construction, which contradicts the measured threshold dependence: the per-band tail slope
$\alpha$ drifts from about 2.2 at five codes to about 1.6 at thirty. Not used. If ever wanted,
it is one appendix paragraph and no table.

### 8.3 What changes in `latex/main.tex`

Body (all numbers regenerate from §8.5; prose stays qualitative except where §4 rule 1 lists
the vital exceptions):

- §3 `\paragraph{The step budget.}`: replace the last sentence ("A raw threshold crossing on a
  three-seed curve is noisy, so we read the budget off a saturating curve fitted to $R(K)$,
  with the curve family pre-specified") with: "We read the budget off the seed-mean curve at
  the first grid interval that crosses the target, interpolating in log step count.
  Appendix~\ref{app:gates} reports the pre-specified alternative, which read it off a
  saturating fit, and the two agree within the rule's interval."
- §3 `\paragraph{Likelihood instrument.}`: unchanged (the same reading applies).
- §3 `\paragraph{Protocol.}`: "Six pre-specified controls" sentence unchanged.
- `tab:recovery` budget column; `tab:corpora` both budget columns; `tab:clinical` row label
  "4 (budget)" unchanged (grid point).
- §4.1 `\paragraph{The axis.}`: "saturates at a step budget under four" stays true (3.91).
- §4.2 `\paragraph{The tail.}`: the sentence "We find that the exponent of the fitted rule
  rises with the recovery target and is larger again on held-out likelihood, the stricter
  instrument (Table~\ref{tab:slopes}, lower block)." becomes "We find that the exponent of
  the fitted rule rises with the recovery target at every target we read, and that on held-out
  likelihood, the stricter instrument, it is larger again at every target
  (Figure~\ref{fig:ladder})." Add after the non-clinical sentence: "The top of the ladder is
  the least determined reading, since a crossing at ninety-nine percent sits on the flat part
  of every curve, and the interval widens there (Table~\ref{tab:threshold})."
- `fig:ladder` (new, single column, in §4.2 directly after "The tail."; paid for from the half
  column of slack, else `fig:law` stays in App. E as now): exponent against recovery target
  from 80 to 99 %, co-occurrence as a solid line with the band-resampled ribbon, held-out
  likelihood dashed, the pre-specified target marked, one code per step as the upper reference
  line at exponent one. No per-corpus lines (noise above 95 %). Caption: "\textbf{Scaling
  exponent against recovery target, on co-occurrence and on held-out likelihood.} Each point is
  the slope of one power law fitted across the $28$ visit-length bands whose budgets are read at
  that target; the ribbon resamples bands. Held-out likelihood uses the $25$ bands that carry
  it. The pre-specified target is marked." The MovieLens "no knee" statement moves to the
  "The tail." prose, where it already is.
- `tab:slopes`: the lower block is deleted (the figure carries it) and the "Spendable bands"
  column is deleted (the concept is gone), so the table is the per-corpus block alone, three
  columns, regenerated. Caption: "\textbf{Scaling exponent per corpus.} Fitted on the same
  visit-length bands as the pooled rule at the $95\%$ target, least-squares $t$-intervals per
  corpus; the pooled row prints the interval that resamples corpora, which the text quotes.
  Prefactors and fit errors are in Table~\ref{tab:percorpus}." Body float count stays at 5
  tables and rises to 2 figures (check 2 allows 4).
- §4.2 `\paragraph{Fitted rule.}`: equation becomes $K_{95} = 1.51 \cdot m^{0.40}$; "misses by
  under a step at the median and by a few steps at worst" re-read from the new residuals
  (median and worst band miss printed in App. E only); "held out it carries a typical error of
  about a step at a budget of four" re-read from 0.259 (about one step at four holds).
- §4.2 `\paragraph{Per-corpus exponents.}`: wording unchanged if every per-corpus interval
  still excludes one and Synthea's includes zero after the refit (§8.5 prints them); otherwise
  state the honest scope.
- `tab:rules`: regenerated by leave-one-corpus-out on the read budgets; the adaptive rows are
  unchanged (they are not budgets).
- §4.2 `\paragraph{Capacity and seeds.}`: "by a fraction of a step" holds (4.43 to 3.85);
  anchor wording kept.
- Conclusion: unchanged wording.
- Figure 1: left panel budget line at 3.9; right panel and `fig:law` re-plotted from the new
  `fig2_law_table.csv`; middle panel unchanged (no budget in it).

Appendix:

- App. C `tab:box`: row 1 rewritten around $1.51\,m^{0.40}$, 3.91 measured, 4.06 predicted,
  the band-restriction range from the new `tab:bandsets`, 3.04 / 7.91 for 90 / 99 %, likelihood
  7.11, square root 3.44 against 4.06 at 11.82 and 1.46 against 2.05 at 2.14 where 2.77 is
  measured; the visit-length row prints $2^{0.40} = 1.32$; the rare-codes row prints the new
  band range (about five to twenty on the two corpora) and keeps the weak form; the
  sequential-generator row unchanged.
- App. E "Saturating forms" becomes `\paragraph{Budget reading.}`: the direct reading defined
  once; then the pre-specified route in three sentences (three forms, winner by fit error,
  gives $1.38\,m^{0.43}$ with clustered interval [0.22, 0.61] and 3.97 at MIMIC-III scale) as
  the check, with the disclosure of §8.6.
- App. E "Budget definition": "four choices" becomes three (threshold, response, band set).
- App. E "Band set": the unspendable paragraph is replaced by one sentence on the four
  two-code bands; `tab:bandsets` loses the "Power-form winners only" and "Budget inside the
  realised $K$ range" rows and gains one row "Pre-specified saturating-fit route" carrying
  $1.38$, $0.43$ [0.22, 0.61], 0.300, 3.97; the constrained-form rows and the clinical-only
  row regenerate.
- App. E `tab:percorpus`: spendable columns deleted; regenerated.
- App. E "Per-corpus fits": common-slope $F$ tests regenerate; the paragraph on the spendable
  restriction is deleted.
- App. E "Band size": the adjusted exponent regenerates.
- App. E "Likelihood exponent": 0.64 against 0.38 on the 25 bands; the sentence about
  spendable bands is deleted.
- App. E "Grid discipline": unchanged.
- App. G: `tab:corpora`'s budget columns are the read ones; the text already says which head.
- App. I `tab:width` and `fig:steps-vs-size`: regenerated.
- App. J "History length": the budget shifts regenerate from `e19`.
- App. K collapse: the budget-scaled band regenerates from the read budgets; the added
  interpretation paragraph is re-checked against the new three numbers.
- App. N tail: the table and `fig:tail` regenerate on the direct reading of the gain-over-null
  estimator; the noise-warning sentence is rewritten: on MIMIC-III's third band the first
  crossing sits where the curve wobbles around the target, so the reading moves by a factor of
  two between estimators and between protocols, and we read only the separation between the
  commonest band and the rest.
- App. A Limitations "Corpus dependence": "at the pre-specified specification, though not at
  every alternative specification" re-read from the new `tab:bandsets`.

### 8.4 Gates (`scripts/check_readability.py`)

- Check 16 ("every budget is read off the fit, none interpolated") is inverted: every printed
  clinical budget must equal the direct reading of the seed-mean curve to two decimals, and no
  fitted budget may appear in the body. The interpolation inside the check is rewritten to
  interpolate in $\log K$, matching the protocol.
- Check 14 (inadmissible bands refitted and reported) is retired: with direct reading no band
  is inadmissible. Replace with a check that the four two-code bands are present in
  `fig2_law_table.csv` and that no row of any `*_k95.csv` exceeds its grid maximum.
- Check 13 reads `c7_threshold_refit.csv`, so it updates itself once §8.5 regenerates the file.
- F7 has the prefactor, exponent and the two end values hard-coded (1.38, 0.43, 1.91, 3.99);
  update to 1.51, 0.40, 2.05, 4.06. F7b unchanged.
- Check 12 unchanged (endpoints, not budgets).
- Check 2: body figures become 2 of 4 with `fig:ladder`; tables stay 5 of 5.

### 8.5 Scripts and rerun order (CSV-only; no checkpoint is touched)

1. `scripts/make_iclr_figs.py`: add `k95_direct(ks, phi, tau=0.95)` beside `k95_from_fit`
   (seed-mean curve in, normalised, first bracketing interval, log-linear interpolation; returns
   `K95`, `R`, `ks`, `bracket`). Keep `k95_from_fit` for the appendix check.
2. New `scripts/rederive_k95.py`: reads every ladder CSV (`e13_mladder_*.csv`,
   `e110_freqband_*.csv`, `c12_topk_mimic.csv`, the `rk_*` sweeps and the `nllband_*`
   files) and rewrites the matching `*_k95.csv` / corpus tables with `K95_phi`, `K95_gain`,
   `K95_nll` from `k95_direct`, plus a `protocol` column ("direct"); writes the pre-specified
   values to `*_k95_fitted.csv` for the appendix row. Backs up every file it overwrites to
   `results/eval/paper1_iclr/old_fitted/`.
3. Switch the six `k95_from_fit(` call sites (`tools/e13_strata.py`, `tools/e16_e17_law.py`,
   `tools/e19_history_window.py`, `scripts/make_fig2_law.py`, `scripts/make_iclr_figs.py`,
   and the internal refits in `scripts/refit_threshold.py`, `refit_bands.py`,
   `refit_instrument.py`) to `k95_direct`, behind a `--protocol {direct,fitted}` flag
   defaulting to `direct`.
4. New `scripts/make_fig_ladder.py` (CSV-only): reads the four `e13_mladder_*.csv` and the
   four `nllband_*_nllbands.csv`, reads budgets at targets 0.80 to 0.99 in steps of 0.005 with
   `k95_direct`, fits the power law at each target, bootstraps bands 1,000 times, and writes
   `images/fig_ladder.pdf` plus `images/fig_ladder_table.csv` (target, exponent, CI, prefactor,
   fit error, instrument). Same palette as the other figures; the two instruments in the ink
   colours, the ribbon at low alpha; x axis "Recovery target", y axis "Scaling exponent" with a
   dotted line at one labelled "one code per step".
5. Rerun, in this order: `refit_threshold.py` (c7), `refit_bands.py` (c8),
   `refit_instrument.py` (c9), `band_heterogeneity.py`, `training_seed_variance.py`,
   `tools/e16_e17_law.py` (law fit, collapse, `fig2_law_table.csv`, `fig2_law_fit.json`),
   `tools/e19_history_window.py`, `make_fig2_law.py`, `make_recovery_tables.py`,
   `make_fig0_headline.py`, `make_fig5_tail.py`, `make_fig_ladder.py`, the width figure
   script; copy the PDFs to `latex/images/`.
6. Paste the regenerated tabulars (`tab:corpora`, `tab:recovery`, `tab:slopes`, `tab:rules`,
   `tab:threshold`, `tab:bandsets`, `tab:percorpus`, `tab:width`, the tail table, `tab:box`
   cells), place `fig:ladder`, and apply §8.3's prose edits; add one traceability row per
   regenerated table and one for the figure, naming the protocol.
7. Build, gate, §5.1 and §5.2 greps, cold re-read, freeze as
   `old/main_2026-09-2x_plan6_pass2_done.tex`.

Cost: about a day. Backup first: `cp latex/main.tex old/main_<date>_pre_plan6_pass2.tex`.

### 8.6 Disclosure

The paper says the saturating forms were pre-specified, and they were. Switching the primary
reading after seeing the results must be said once, in App. E "Budget reading", in this
register: "The pre-specified protocol read each budget off a saturating curve fitted to the
band. We report the direct reading because it needs no per-band fit; the pre-specified route
gives the same exponent within the rule's interval (Table~\ref{tab:bandsets})." The word
"pre-specified" is never attached to the direct reading. The abstract and Findings need no
change.

### 8.7 Numbers behind §8, and how they were produced

Scratch script `old/onefit_scratch_2026-09-20.py` (run from `synthetic_ehr/` with the
`longehr` python and `S=<scratch dir>` set; to be promoted to `scripts/rederive_k95.py`). Inputs: `results/eval/paper1_iclr/e13_mladder_{synthea_covid_10k,
eicu,mimic_iv,mimic}.csv` (28 bands), `rk_*_random_s*.csv` (corpus curves, `family ==
categorical`, `decode_order == random`, `nll_per_code` for likelihood), `rk_mimic_head{64,128,
256}_s*.csv`, `e13_mladder_mimic_ts{1,2}.csv`, `e110_freqband_{mimic,mimic_iv}.csv`
(`phi_gain_over_selfscramble`), `nllband_*_nllbands.csv` (`nll_per_code` by band and K),
`c12_topk_mimic.csv`. Reading: seed-mean per K, normalise, first bracketing interval,
log-linear interpolation. Fits: unweighted least squares of $\log K_{95}$ on $\log m$; 2,000
bootstrap resamples of bands and of corpora with the same seed as `make_fig2_law.fit_law`
where possible. Held-out: refit on three corpora, error on the fourth, pooled as the root mean
of squared per-corpus errors. The joint-surface fit of §8.2: least squares of $\log(1-R)$ on
$\log m$ and $\log K$ over points with $K \ge 2$, $K \le m$, $1-R > 0.01$. The ladder table
of §8.1: the same reading and fit at targets 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 1,000
bootstrap resamples of bands and of corpora (seed 0), likelihood on the 25 `nllband` bands
(`nll_per_code`, sign flipped so higher is better, same normalisation).


---

## 9. Pass 3 (plan7, 2026-09-21): the body carries only the abstract's story

**The instruction (Andy, 2026-09-21, after the plan6 review).** "Make it all super clear with
the main story: ONLY the analysis of the story as detailed in the abstract + direct supporting
evidence. no secondary curve fits or weird, complex analysis." Executed the same day. Record
`plan7.md` (superseded by this section and kept as the execution log), backup
`old/main_2026-09-21_pre_plan7.tex`, freeze `old/main_2026-09-21_plan7_done.tex`. No GPU time;
one CSV-only script change.

**Reading.** The abstract names the setup, the one-model measurement scored by rate-controlled
co-occurrence, the step budget at the 95% target, the shared curve with "about four" on the
common codes, the tail (visit length, rarity, target), sublinear growth with codes per visit,
and prediction before training. The body keeps those and their direct evidence. Everything
else moved to the appendix; nothing was deleted from the paper.

**Audit (2026-09-21, at this merge).** Checked against `latex/main.tex` (mtime 2026-09-21
00:43): `check_readability.py` all green (6, 7, 7b, L2a, L2b, F5a to F5c, 10 to 18, F7, F7b,
F8, T0, 2b); body ends p. 7, 25 pp; body floats are Figure 1 and three tables; `tab:slopes`
has zero references; Results and Conclusion carry no sentence on likelihood, the adaptive
sampler, the utility task or the collapse statistic; "The tail" carries the three Table 12
corrections of §9.2. Body prose is about 3,600 to 3,800 words depending on the counter. Every
plan7 ledger row checked is accurate.

### 9.1 Body map (supersedes §3.4 items 2 and 3, §3.8 "Likelihood instrument", §3.10's order, §3.11 ¶3)

| Body unit | Holds now |
|---|---|
| Abstract, Intro ¶1 to ¶3, Figure 1, Related Work, Model | unchanged from pass 2 |
| Findings 2 "The tail" | longer visits and stricter targets move the crossing out; rarer codes need more; sublinear at 95% |
| Findings 3 "Transfer rule" | beats a best constant and always autoregressing; the check is the closing sentence after the list |
| Setup | no likelihood paragraph, no gain-over-null definition, no band-size sentence; the six-controls pointer stays |
| §4.1 | `tab:recovery` (share at 2/3/4/8 steps and budgets at 90/95/99%, direct reading), `tab:clinical`; "The axis", "Clinical associations", "One check" |
| §4.2 | "The tail" (Table 1 and Table 12), "Fitted rule" (rule and interval in the display; "the four corpora do not share one exponent"; one App. E pointer for every refit), 3-row `tab:rules`, "Fitting the transfer rule" (closes with a pointer to App. J) |
| Conclusion ¶3 | exponent below one, no knee on MovieLens, transfer rule beats constant and always-AR |

| Moved | To |
|---|---|
| `tab:corpora` | App. G, before `tab:fidelity` |
| `fig:ladder` | App. E, after the `tab:threshold` discussion |
| `tab:slopes` | deleted; App. E `tab:percorpus` holds the same rows |
| `tab:rules` rows for hospital-only, dependence statistic, adaptive ×2 | App. J `tab:rules_full` (7 rows) with "Adaptive decoding" |
| "Per-corpus exponents", "Adaptive decoding", "Capacity and seeds" | App. E, App. J, App. I (check 18 scans the whole file) |
| likelihood instrument, gain-over-null estimator, doubling recommendation | App. E "Block likelihood", "Budget definition", "Likelihood exponent"; `tab:box` |
| collapse sentence, utility sentence, category-count clause | App. K, App. M, App. H (unchanged) |

### 9.2 Corrections made in "The tail" against Table 12

The second step's share falls steadily on eICU and MIMIC-IV only (Synthea rises, MIMIC-III is
non-monotone); four steps fall short of the target on the longest bands (0.84 to 0.92); eight
steps clear the target on every hospital band from five codes up (Synthea 5–6 is 0.94).

### 9.3 Scripts

`scripts/make_recovery_tables.py`: `direct()` (the same reading as `make_iclr_figs.k95_direct`),
`TARGETS = [0.90, 0.95, 0.99]`, columns `K90/K95/K99` in `images/tab_recovery.csv`, and an
assertion that `K95` equals `fig2_law_table.csv`'s budget to two decimals.
`scripts/check_readability.py`: check 18 on the whole file. `scripts/traceability.md`: "plan7"
section.

### 9.4 Rule carried into §6

Any future body addition must map to an abstract sentence. The likelihood instrument, the
ladder, per-corpus exponents, the adaptive sampler and the width sweep stay in the appendix
without a matching instruction. §10 P6 is the one instructed exception and is pending.

---

## 10. Pass 4 (from the 2026-09-21 review): the story-improving subset of plan8, executed 2026-09-21

**Source.** The review Andy pasted on 2026-09-21 (it opens "The paper asks how many decoding
steps a visit's diagnosis codes need"; not in `reviews.txt`, which holds the earlier
submission's reviews). Every number it cites matches the draft, and the pooled fit and the
clustered interval reproduce exactly from `images/fig2_law_table.csv` (1.51, 0.400,
[0.28, 0.48], 4.06 at 11.82). `plan8.md` (superseded by this section) listed every possible
response; this section keeps only what sharpens a sentence of the abstract or the credibility
of one, under §9.4.

### 10.1 Audit of plan8 against the story

| plan8 item | Verdict | Why |
|---|---|---|
| E2a/E2b/E2c: state the clinical budget range in §4.1 and quantify "nearly coincide" with a Table 1 range row | **keep** (P1 to P3) | Finding 1 is the headline and the body never quantifies it. The review is right that "about four" and "nearly the same curve" read only against the MovieLens gap. |
| E1a/E1b: scope "property of the data" to the score and the model family | **keep** (P4) | The Conclusion's inference is one step too far; the fix is a clause and a pointer to App. I. |
| E8a: vocabulary width in "The tail" | **keep** (P5) | Direct evidence for the abstract's "rarer codes stretch only its tail", steadier than the frequency-band table it rests on now. |
| E3b: Conclusion clause "double it where held-out likelihood is the target" | **keep, Andy's yes needed** (P6) | Guidance inside the sentence that already says "measure it and round up"; no analysis returns to the body. §9.4 requires the instruction. |
| E3a: Setup passage on the likelihood instrument and why co-occurrence is the headline | **drop** | Reintroduces the second instrument the abstract does not name. Rebuttal only (R2). |
| E4a/E4b/E4d and E4c: jackknife paragraph and `tab:bandsets` row, Limitations on Synthea and the unweighted fit, one body clause | **keep** (P7 to P9) | The sublinear sentence rests on one interval, and the four-cluster bootstrap has 35 distinct resamples. The jackknife holds both bounds and costs one appendix row. |
| E5 Option A: four-step share and both endpoints at three nested cohort sizes, CPU | **keep, Andy's go needed** (P10, C3) | "About four" is measured at one cohort size and the score has not converged. The check costs minutes and yields either a support sentence or a needed caveat. |
| E5 Option B: regenerate the step grid for K95 at three sizes | **drop** | GPU time (§0.7). Option A answers what the reviewer is asking. |
| E6a/E6b: adaptive rows in Table 3 and a note | **drop** | The abstract's transfer sentence is about prediction before training; the adaptive sampler needs a checkpoint. App. J and the body pointer stand. Rebuttal only (R4). |
| E7: mortality-task sentence in §4.1 | **drop** | Not in the abstract; the body already says no phenotyping algorithm or risk model was run. Rebuttal only (R9). |
| E8b: practitioner table leads with the common codes | **keep** (P11) | Zero cost; the abstract's own hedge. |
| C1, C2 scripts | **keep** | Traceability for P3 and P7. |
| Rebuttal list | **keep** (§10.4) | Response material, no edit. |

### 10.2 Edits (house style applied; costs in two-column body lines)

- **P1** §4.1 "The axis", after "The same holds on every clinical corpus.": insert "Every
  clinical budget sits under four steps, and four steps clear the target on each of the three
  hospital corpora (Table~\ref{tab:recovery})." (+1)
- **P2** §4.1 "The axis", the "nearly coincide" sentence becomes: "Plotted against raw step
  count, the recovery curves of the four clinical corpora nearly coincide
  (Figure~\ref{fig:headline}, bottom middle). Their spread at each step count is a small share
  of the gain from three steps on (Table~\ref{tab:recovery}, last row;
  Appendix~\ref{app:collapse})." (+1)
- **P3** Table 1 (`tab:recovery`): new last row **Range, clinical**, max minus min over
  Synthea, eICU, MIMIC-IV and MIMIC-III per column (from the printed values: shares 0.14 / 0.05
  / 0.05 / 0.02; budgets 0.91 / 1.39 / 4.14; C2 recomputes from unrounded). Caption: append
  "The last row is the range across the four clinical corpora." (+1 row)
- **P4a** Conclusion ¶2, last sentence: "so the budget is a property of the data." becomes
  "so the budget does not depend on our choice of score. Across the code-head widths and
  training seeds we swept, it moves by a fraction of a step (Appendix~\ref{app:width}), so
  within this model family we read it as a property of the data." (+1.5)
- **P4b** §4.1 "Clinical associations": "the strongest evidence in the paper that the budget
  is a property of the data" becomes "the strongest evidence in the paper that the budget does
  not depend on our choice of score". (0)
- **P5** §4.2 "The tail", the "Rarer codes" sentence becomes: "Rarer codes stretch the tail
  in the same way. The most common frequency band saturates near four steps and every rarer
  band needs more (Appendix~\ref{app:tail}), and widening the scored vocabulary from the
  commonest hundred codes to the commonest five hundred raises the budget on the same cohorts
  (Appendix~\ref{app:gates})." (+1)
- **P6** (Andy's yes) Conclusion ¶1: "Where a checkpoint exists, measure it and round up."
  becomes "Where a checkpoint exists, measure it and round up, and double it where held-out
  likelihood is the target (Appendix~\ref{app:gates})." (+0.5)
- **P7** App. E, new run-in paragraph after the "Per-corpus fits" block (after "against a
  between-corpus spread of 0.29."): "\paragraph{Jackknife over corpora.} The clustered
  interval resamples four corpora, and four clusters admit only thirty-five distinct
  resamples. We therefore also refit the rule with each corpus left out in turn and form a
  jackknife interval over the four refits (Table~\ref{tab:bandsets}). We find that every
  leave-one-out exponent lies inside the clustered interval and that the jackknife interval,
  which is wider, still excludes zero and one." `tab:bandsets` gains, after "Clustered by
  corpus": "\quad Jackknife over corpora & 28 & 1.51 & 0.40\ [0.22, 0.58] & 0.220 & 4.06 \\";
  caption: append "The jackknife row forms its interval from the four leave-one-corpus-out
  refits on three degrees of freedom." (appendix)
- **P8** §4.2 "Fitted rule": "with the interval obtained by resampling the four corpora."
  becomes "with the interval obtained by resampling the four corpora, and a jackknife over
  corpora leaves both bounds intact (Appendix~\ref{app:gates})."; and "every alternative band
  set, functional form and estimator we refit under" becomes "every alternative band set,
  functional form, estimator and budget-reading protocol we refit under". (+0.5)
- **P9** App. A "Corpus dependence", after "Sublinearity holds in all four, with per-corpus
  intervals that are wide (Table~\ref{tab:percorpus}).": insert "Synthea's own interval does
  not exclude zero, so growth with visit length rests on the pooled fit and on the three
  hospital corpora. The pooled fit is unweighted over bands whose scored sizes span two orders
  of magnitude (Table~\ref{tab:bands}), and adjusting for band size leaves the exponent in
  place (Appendix~\ref{app:gates})." (appendix)
- **P10** (after C3) App. E "\paragraph{Cohort size.}" after "Ceiling.", with a three-row
  table (patients; agreement at one step; at full sequence; four-step share; seed spread). If
  four steps clear the target at every size: Setup "Protocol", after "so no two numbers in
  this paper are compared across cohort sizes.", insert "The budget itself is steadier than
  the score. Re-read on nested subsamples of the same MIMIC-III cohorts at three sizes, four
  steps clear the target at every size (Appendix~\ref{app:gates})." (+1.5). If not: the
  sentence goes to App. A "Scope" with the direction and the smallest size at which four
  steps still clear the target, and "about four" is scoped to that size wherever it is stated.
- **P11** App. C `tab:box`, first row: begin the cell "On the $200$ most frequent codes,
  $1.51\,m^{0.40}$ for $m$ codes per visit, …" and drop the later occurrence of the phrase. (0)

### 10.3 Computations (CPU; `longehr` python)

- **C1** `scripts/jackknife_corpora.py` (new): from `images/fig2_law_table.csv`
  (`source == visit-length strata`, unweighted log-log fit). Computed for this plan on
  2026-09-21: leave-one-out exponents drop eICU 0.384, drop MIMIC-III 0.350, drop MIMIC-IV
  0.429, drop Synthea 0.428; jackknife SE 0.057; t(3) interval [0.22, 0.58]; normal
  [0.29, 0.51]; distinct four-cluster resamples C(7,4) = 35. Writes
  `results/eval/paper1_iclr/c15_jackknife.json` and a traceability row.
- **C2** `scripts/make_recovery_tables.py`: `range_row()` over `CLINICAL` (max minus min of
  the unrounded R2/R3/R4/R8 and K90/K95/K99), appended to `images/tab_recovery.csv` as
  "Range, clinical"; retype the LaTeX row by hand. Checks 13 to 16 read other CSVs and are
  unaffected; re-run the gate anyway.
- **C3** `scripts/cohort_size_sensitivity.py` (new, modelled on `topk_sensitivity.py`).
  Inputs: the cached cohorts `results/cohorts/mimic/K{1,4,39}_random_categorical_s{0,1,2}/
  synth.csv`, the only step counts on disk (the `topk_cohorts` scratch cache of the
  vocabulary run is gone, so K95 itself cannot be re-read without regeneration). Sizes 35,653
  (the full training patient count), 17,800 and 8,900 patients, nested by one fixed-seed
  shuffle of the sorted patient identifiers applied identically to the synthetic cohort and
  to the real training split (`cm.Corpus.subset_by_subject`); the 200-code set stays the
  full-train top-200 so only cohort size moves; score with `rk_estimator.score_cohort`, mean
  over the three seeds, four-step share $(\varphi_4 - \varphi_1)/(\varphi_{39} - \varphi_1)$
  per size. Output `results/eval/paper1_iclr/c16_cohort_size_mimic.csv`. Minutes.

### 10.4 Rebuttal-only points (no edit)

- **R1 "About four" against Table 1.** Four steps reach or pass the target on all three
  hospital corpora (Table 1, four-step column). The budget point estimates range 2.5 to 3.9,
  now stated in the body (P1) with the cross-corpus range printed (P3).
- **R2 Why co-occurrence is the headline.** It is the criterion the documented associations
  anchor and the one a generated cohort can be audited on without its generator; likelihood
  is a one-ordering Jensen bound that needs the model, and the two budgets' ordering inverts
  on MovieLens (App. E, App. G). The doubling rule is in the practitioner table and, with P6,
  in the Conclusion.
- **R3 Unweighted least squares.** App. E adjusts for band size directly (exponent 0.400 to
  0.390, the size coefficient's interval contains zero). Size-weighting would upweight the
  one-to-two-code bands, the largest and least determined points. The jackknife (P7) is the
  reviewer's own check.
- **R4 Adaptive baseline.** The transferred-threshold adaptive rule is worse than the best
  constant (0.743 against 0.434 held-out log RMSE); the row that beats the rule is tuned on the
  target corpus and is not a transfer rule (App. J `tab:rules_full`).
- **R5 "Nearly doubles at 500 codes."** From 200 to 500 codes the budget goes 3.89 to 5.55,
  about 1.4×; the doubling the paper states is 100 to 500 (2.95 to 5.55).
- **R6 Hierarchical fit.** A corpus random effect over four groups is not estimable with
  useful precision; the paper reports the common-slope F test, per-corpus fits, the clustered
  bootstrap and the jackknife.
- **R7 Published one-shot generator.** App. F: medGAN retrained per visit fails in its
  marginals; the placed VAE point is labelled as such and enters no fit.
- **R8 HALO.** Agreed that it is a collapse and not a budget; the paper never reads a budget
  off it, and the speed-up claim is scoped to "no quality difference we could resolve".
- **R9 Utility.** The body says no phenotyping algorithm or risk model was run; App. M reports
  the one downstream task (steps close about a fifth of the gap on a mortality classifier).
- **R10 Cohort size.** The band-size adjustment spans two orders of magnitude in scored visits
  with a near-zero size coefficient; C3 adds the direct check.

### 10.5 Order, gate and page budget

0. Check `latex/main.tex`'s mtime against 2026-09-21 00:43 before any write (parallel
   sessions); back up to `old/main_<date>_pre_pass4.tex`.
1. C1, C2 (minutes). C3 on Andy's go.
2. Appendix: P7, P9, P11; P10 after C3.
3. Body: P1, P2, P3, P4a, P4b, P5, P8; P6 on Andy's yes.
4. §5.1 and §5.2 greps over every new sentence; build (§5.3); gate all green; body ends on or
   before p. 8; freeze `old/main_<date>_pass4_done.tex`; `scripts/traceability.md` "pass 4"
   section.

Page budget: about 6 body lines plus one Table 1 row (7.5 lines with P6, 9 with P10). Body
ends p. 7 now, so it stays on p. 7 or spills to the top of p. 8.

**Decisions left to Andy:** P6 (the §9.4 instruction) and C3 with P10 (the one computation).
Everything else in §10 is scheduled and waits only for the go.

### 10.6 Execution record (2026-09-21)

Applied in full on Andy's "ok improve paper based on updated plan6.md", read as the go for
every §10 item including P6 and C3. Backup `old/main_2026-09-21_pre_pass4.tex`, script backup
`old/make_recovery_tables_2026-09-21_pre_pass4.py`, freeze `old/main_2026-09-21_pass4_done.tex`.
Build (texlive/2024): 26 pp, body ends p. 7, 0 overfull, 0 undefined, gate all green,
§5.1/§5.2 greps unchanged from the pass 3 baseline. New: `scripts/jackknife_corpora.py`
(`c15_jackknife.json`), `scripts/cohort_size_sensitivity.py` (`c16_cohort_size_mimic.csv/json`),
`range_row()` in `make_recovery_tables.py`, `tab:cohortsize` in App. E, traceability
"plan6 pass 4" section.

**C3 took the caveat branch.** Four-step share on nested subsamples of the same MIMIC-III
cohorts: 0.954 at 35,653 patients, 0.940 at 17,826, 0.924 at 8,913 (per-seed ranges
0.953–0.955, 0.928–0.948, 0.917–0.932). Both endpoints fall as the cohort shrinks and the
one-step endpoint falls faster (0.523 → 0.474 → 0.410 against 0.912 → 0.881 → 0.827), so the
gain widens and four steps miss the target at the two smaller sizes. A budget read on a smaller
cohort is larger. P10 therefore went in as: Setup "Protocol" (the no-comparison-across-sizes
sentence now excepts this one check; "every budget is a statement at the size it was scored
at"), App. E "Ceiling" amended plus a new "Cohort size" paragraph with `tab:cohortsize`, App. A
"Scope" sentence, "at the scored cohort size" in Finding 1, "at the cohort size we score" in
Conclusion ¶1, and `tab:box` row 1 "Three choices move it" (target, instrument, cohort size).
The abstract is unchanged (167 words, 3 under the cap; Setup carries the scope). This is the
one place the paper now compares a number across cohort sizes, on purpose and labelled.

Ledger: P1 to P5, P7, P9, P11 as written in §10.2; P6 applied (Conclusion ¶1); P8's jackknife
clause is a separate sentence ("A jackknife over corpora keeps both exclusions") so "leaves both
bounds intact" is not said twice. Table 1 range row from unrounded values: 0.14 / 0.06 / 0.04 /
0.02 and 0.91 / 1.39 / 4.14 (the §10.2 estimate from printed values had 0.05 / 0.05).
`tab:cohortsize` needed `\tabcolsep` 2pt to clear an overfull box.

---

## 11. Pass 5 (2026-09-22): the body fills page 8 again

**The instruction.** After pass 4 Andy asked "why is there only 7 pages?" and then "it should
be 8". The 7-page body was the direct result of plan7 (§9), which moved about a page of body
material to the appendix; pass 4 added only about a dozen lines. The fix is to restore that
material, since it is the only body-grade content the paper has and every piece of it was
gate-clean and style-clean in the pass 2 draft (`old/main_2026-09-21_pre_plan7.tex`, the source
of every restored paragraph).

**What came back, in the order it was restored (most story-direct first).**

| Item | Where | From |
|---|---|---|
| `tab:corpora` (per-corpus endpoints, per-code rates, budgets on both instruments) | §4.1 after `tab:recovery`; "The same holds on every clinical corpus (Table~\ref{tab:corpora})" | App. G (removed there; App. G's reading of it stays and cross-refers) |
| `fig:ladder` | §4.2 after "The tail" | App. E (removed there; App. E still cross-refers) |
| Ladder, top-rung and likelihood-doubling sentences | "The tail", before the rarity sentences | pre-plan7 "The tail" |
| `\paragraph{Likelihood instrument.}` | Setup, after "The step budget", with one closing sentence: every budget and the rule are read off co-occurrence, likelihood is reported beside them | pre-plan7 Setup |
| `\paragraph{Per-corpus exponents.}` | §4.2 after "Fitted rule" (whose "do not share one exponent" clause moved into it; `tab:slopes` refs now point at `tab:percorpus`) | pre-plan7 §4.2 |
| 7-row `tab:rules` | body; `tab:rules_full` deleted from App. J and its four refs repointed | pre-plan7 body table (row label "Hospital corpora only", as App. J had it) |
| `\paragraph{Adaptive decoding.}` | §4.2 after "Fitting the transfer rule" (whose closing pointer now names only the dependence-statistic rule); App. J keeps "Adaptive comparison" | App. J |
| `\paragraph{Capacity and seeds.}` | §4.2 end; App. I "Steps versus capacity" now says "the width sweep of Section 4.2" | App. I |
| Collapse-rescaling sentence | "The axis", after the pass 4 spread sentence | pre-plan7 "The axis" |
| Utility sentence | "Clinical associations", before "We ran no phenotyping algorithm" | pre-plan7 |
| Findings 2 and 3, Conclusion ¶3 | corpus-specific exponent; exponent rises at a stricter target or on likelihood; transferred adaptive sampler in the transfer comparison | pre-plan7 |

Not restored: `tab:slopes` (deleted in plan7; `tab:percorpus` carries it), the gain-over-null
definition, the band-size sentence in Setup, the category-count clause. App. B's "the adaptive
rival Appendix J builds" now says Section 4.2.

**Build.** 26 pp, body ends p. 8 with References starting about nine tenths of the way down
the right column, 0 overfull, 0 undefined, gate all green (body floats: Figure 1, `fig:ladder`,
`tab:recovery`, `tab:corpora`, `tab:clinical`, `tab:rules`; checks 2, 15, 18 pass). §5.1 greps
unchanged. Freeze `old/main_2026-09-22_body8_done.tex`; the pass 4 freeze
`old/main_2026-09-21_pass4_done.tex` is the backup. No new numbers, so no traceability rows.
