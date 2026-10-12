# Paper 1 — plan5: drop the masked-diffusion frame, then earn the law

Successor to `plan_iclr4.md`. That plan is discharged: the law leads, the second instrument is
named, band-level NLL exists, the body ends on page 9.

Same admission rule: **this plan admits only changes that serve the scaling law**
$K_{95} = 1.38\,m^{0.43}$.

**Honest assessment of where this plan sits.** Parts 1–2 are hygiene: they remove reject-reasons
(an unmet framing promise, an undefined metric, an untested confound) without adding
accept-reasons. On their own they move the paper from "reject on framing" to "borderline on
scope." **Parts 3 and 4 are what make it a story.** Part 3 is free and turns a finding a reviewer
would use against us into a result we own; Part 4 is the one experiment worth real time before the
deadline.

---

## Part 0 — drop the masked-diffusion frame rather than run a text experiment

Three loads rest on the frame. Only one is sound, and it survives dropping.

**Load 1 — the axis is not ours.** RADD's reduction (`ou2025radd`) is what makes "$K$ blocks over a
set" and "unmask $k$ tokens per step" the same operation. Without it, $K$ is a knob we invented.
**This is a citation, not an experiment.** It already sits in Related Work under "Where the axis
comes from," beside ARDM, block diffusion, D3PM, SEDD, MDLM and LLaDA. Dropping the *frame* costs
it nothing. What we stop doing is **promising** a text result in the abstract's first sentence.

**Load 2 — the law generalises beyond clinical data.** Not supported, and a text run is a poor way
to buy it. Our own likelihood instrument already fits exponent $0.85$, CI $[0.73,\,0.99]$, on the
25 bands carrying both — barely excluding $1$. Text has strong local dependency, so a near-linear
text exponent is a live outcome and it lands on the headline. **Expected value is not clearly
positive.** Part 3 buys generality from data we already have, for free.

**Load 3 — health records were necessary as the instrument.** False as written, and §4.2 is what
falsifies it: held-out NLL "needs no generation," is domain-agnostic, and we already read budgets
off it. Replace with the true, narrower claim: *the co-occurrence reading needs a domain where
combinations are documented independently of the model; the likelihood reading does not.*

**What we give up.** Some reviewers read the paper as EHR-scoped. That is smaller than the cost of
an unmet promise in sentence 1 — the objection exists only because we volunteered it.

---

## Part 1 — the framing edits (half a day, no GPU)

Six places in `latex/example_paper.tex`.

1. **Abstract sentence 1.** Replace "Masked diffusion language models emit many tokens per step…"
   with the budget: small, sublinear, predictable before training.
2. **Abstract, the necessity claim.** Delete "It went unmeasured because text has no ground truth
   for whether joint structure survived." Replace per Load 3. This is the sentence §4.2
   contradicts and the one a reviewer quotes back.
3. **Introduction, "Relation to masked diffusion models"** (~10 lines). Move into Related Work's
   "Where the axis comes from," compressed to two sentences. Keep the continuous-diffusion
   disclaimer. **The Introduction is where the promise is read, so this is the load-bearing move.**
4. **§5, "The masked-diffusion framing carries no masked-diffusion experiment"** (~8 lines).
   Delete — with the frame gone there is no gap to disclose. §4.6's domain limit is the scope
   statement that actually binds.
5. **Appendix A overclaim.** §4.4 does not answer "a single architecture cannot support a general
   rule": HALO is **autoregressive over vocabulary positions** — a Bernoulli over all positions,
   one committed per head call — so it reproduces the *collapse* and never evaluates the *law*.
   Weaken to what was shown.
6. **§5 undersells our own position.** It quotes the confidence-ordered reveal reaching
   full-sequential quality at $5$–$16$ steps as though that were the rival's performance. Appendix F
   says that ordering is **teacher-forced and upper-bounds a realisable sampler** — so we are
   quoting a *bound on the rival* against ourselves. Say so, and let Part 4 replace the number.

**Title.** Keep *How Many Decoding Steps Does a Set Need?* The title is good; the abstract leaked.

**Net body space freed: ~18 lines**, about half a column.

---

## Part 2 — what the reclaimed space buys (~1 GPU-hour total)

### E5.1 — write down $\varphi$ (zero compute, highest value per line)

$\varphi$ appears **once** in 20 pages, in prose, with no formula. Finding 3 is *"measure this one
thing"* and the thing is undefined, so no reader can reimplement the recommended check. Same for
the **gain-over-null estimator** (carries all of Appendix D and half the threshold table, never
defined) and the **three pre-registered saturating forms** (only "power" and "exponential" ever
named). Add a displayed equation, one line for the estimator, and name all three forms. ~7 lines.

### E5.2 — the band-size confound (CPU minutes)

Visit lengths are right-skewed, so high-$m$ bands hold fewer visits, and §3 says the co-occurrence
score has not converged at $50$k visits. **Band size is confounded with $m$ across the 28 points
the exponent is fitted on** and the paper never tests it. Cheap because it is a re-aggregation:
`block_nll(..., return_lengths=True)` already pairs per-visit NLL with each visit's code count, so
band budgets recompute on size-matched subsamples with no new forward passes. Report the
band-$n$/band-$m$ correlation and the size-matched refit; add one row to the band-restriction table
in Appendix C. Reuse `scripts/refit_bands.py`. ~3 lines.

### E5.3 — training-seed variance of $K_{95}$ (~1 GPU-hour)

Every "seed SD" in the paper is a **generation** seed. "No seed confound" is valid within one
checkpoint, but the law compares $K_{95}$ *across* checkpoints — one training run per corpus, per
band-set, per width. The width sweep alone moved $K_{95}$ by $0.68$ steps, so training-seed
variance could be the same order as the effect being fitted. MIMIC-III, three training seeds, at
$3.5$–$19$ min per run. Report the spread beside the fit error in §4.2. ~2 lines.

### Also worth one sentence each, no experiment

- **§3's decode rule** says "Every code inside a block is drawn from the same distribution, so a
  block is conditionally independent." True of the distribution, not of the draw:
  `_schedule.gumbel_top_b` samples **without replacement**, which couples codes within a block.
  For a set that is not a modelling choice — a multiset is not a visit — but say so rather than
  overstate the independence.
- **§4.3's "steps buy $7.1\times$ what width buys"** divides a one-step *Bernoulli* anchor into
  four-step *categorical* numbers (Appendix G) while the paper says every per-step comparison is
  family-matched. The mismatch is conservative; state it or fix it.

---

## Part 3 — the pooled law hides significant slope heterogeneity (free, and it is a *better* claim)

**This is checkable from the CSV we ship**, so a reviewer will find it. Fitting each corpus
separately on the same 28 bands:

| corpus | $n$ | $b$ (all 28) | 95% CI | $b$ (24 spendable) | 95% CI |
|---|---|---|---|---|---|
| Synthea-COVID | 5 | **0.070** | $[-0.157,\,0.296]$ | 0.062 | $[-0.719,\,0.843]$ |
| MIMIC-IV | 8 | **0.305** | $[0.216,\,0.394]$ | 0.367 | $[0.270,\,0.465]$ |
| MIMIC-III | 8 | **0.590** | $[0.250,\,0.930]$ | 0.646 | $[0.433,\,0.860]$ |
| eICU | 7 | **0.592** | $[0.276,\,0.907]$ | 0.808 | $[0.404,\,1.213]$ |
| *pooled* | 28 | *0.427* | clustered $[0.22,\,0.61]$ | *0.553* | $[0.40,\,0.68]$ |

**Common-slope is rejected**: $F(6,20) = 3.46$, $p = 0.016$ on all 28; $F(6,16) = 4.46$,
$p = 0.008$ on the 24 spendable bands — *the restriction Appendix C says fits best*. Pooled RSS is
$2.513$ on 2 parameters against $1.233$ on 8. The two **tightest** per-corpus fits are the two that
disagree most (MIMIC-IV rmse $0.081$ at $b{=}0.305$; Synthea rmse $0.098$ at $b{=}0.070$), so this
is heterogeneous slopes, not noise averaging out. Synthea's budget is flat from $m{=}1$ to
$m{=}11$ — its interval includes $0$.

Two corrections to earlier readings of this table, both worth knowing before writing it up:

- The four bands Appendix C drops as unspendable are exactly the four with $K_{95} > m$
  (eICU 1–2, MIMIC-IV 1–2, MIMIC-III 5–6, Synthea 1–2). MIMIC-III's outlying band is one of them.
- **Dropping it makes heterogeneity worse, not better.** MIMIC-III moves $0.590 \to 0.646$, *away*
  from MIMIC-IV, and eICU moves to $0.808$ with a CI that **includes 1**. Do not present the
  spendable-band restriction as the cleaner fit on this question.

**The reframe, which is stronger than the current headline.** On the pre-registered 28 bands all
four per-corpus exponents exclude $1$: **sublinearity holds in every corpus separately, while the
exponent is corpus-specific.** That is exactly §4.6's thesis, it explains the instrument gap
($0.36$ vs $0.85$), and it makes "four decodes locate your knee" the *consequence* rather than a
fallback. The pooled law survives as the **transfer rule**, and its held-out LOCO rmse ($0.357$)
already prices the heterogeneity honestly — that is the defense, and it is a real one. It needs to
be stated instead of implied.

**Be precise about what does not survive.** Sublinearity is robust at the pre-registered
specification, not at every specification: under the 24-band restriction eICU's interval includes
$1$. Say that rather than claim 4/4 unconditionally.

**Edits.** Add the per-corpus column to the Appendix C band table, one sentence with the $F$-test,
and one sentence in §4.2 recasting $1.38\,m^{0.43}$ as a pooled transfer rule over corpora whose
individual exponents run $0.07$–$0.59$. Stop printing three significant figures as though the
prefactor were the contribution — **the exponent is**. ~6 lines, no compute.

---

## Part 4 — the adaptive baseline (the one experiment worth running)

**The gap.** A paper titled "how many decoding steps" that never compares against
confidence-adaptive stopping will be hammered, and §5 concedes it. Our rule picks $K$ **before
training** from a corpus statistic; the obvious rival picks it **at inference** from the model's
own confidence. Until a realisable adaptive sampler is run, neither we nor the reviewer knows who
wins — and per Part 1 edit 6, the $5$–$16$ number we currently quote is a teacher-forced *upper
bound on the rival*, so our position is better than the paper makes it sound.

**What to build.** `order_scores(mode="confidence")` in `_schedule.py` supplies a reveal *order*,
not a stopping rule. The missing piece is an adaptive **block size**: at each step, after the
distribution is computed, commit every code whose probability clears a threshold $\tau$ (minimum
one), then re-condition. $K$ is not chosen in advance — it emerges, and the realised mean $K$ is
what gets compared. Sweep $\tau$ to trace a (realised steps, quality) curve against the fixed-$K$
curve at matched realised steps. Roughly 30 lines inside `decode_codes`; it must use decode-time
information only, no teacher forcing.

**What to report.** A fourth row in the §4.2 rule table beside "best constant" and "always
autoregress": *confidence-adaptive, $\tau$ tuned on held-out*. Plus the question the reader
actually has — **does the rule's predicted $K$ land where adaptive lands?**

**Cost.** 2–3 days of coding; generation is the existing sweep cost ($3.8$–$47.1$s per $10{,}000$
patients), so hours of GPU. Cheaper than the text run in Part 6 at a fraction of the risk.

**Both outcomes are publishable, which is why it is worth running.** If a before-training rule
matches at-inference adaptation, that is a genuinely surprising general mechanism and it is what
makes this a NeurIPS paper rather than an EHR paper. If it loses, the honest paper is "measure your
budget, then use adaptive" — and we want to find that ourselves.

*Optional, not scheduled:* the ARDM post-hoc dynamic-programming schedule (`hoogeboom2022ardm`),
the second baseline §5 owes. It needs per-step loss estimates and is materially more work. The
confidence sampler is the one that must exist.

---

## Part 5 — order of work

| # | item | cost | gate |
|---|---|---|---|
| 1 | Part 1 framing edits 1–6 | half a day, no GPU | none |
| 2 | Part 3 per-corpus exponents + $F$-test + reframe | half a day, no GPU | 1 (needs the space) |
| 3 | E5.1 define $\varphi$, the estimator, the three forms | half a day, no GPU | 1 |
| 4 | E5.2 band-size refit | CPU minutes | none |
| 5 | E5.3 three training seeds on MIMIC-III | ~1 GPU-hour | none |
| 6 | **Part 4 confidence-adaptive sampler + baseline row** | 2–3 days, hours of GPU | none |
| 7 | rebuild, `scripts/check_readability.py`, confirm body ends p. 9 | 1 hour | 1–6 |

Items 1–5 are under two days and about one GPU-hour, and every one strengthens the law rather than
defending the frame. **Item 6 is the difference between a defensible paper and a good one.**

---

## Part 6 — the MDLM run, costed but not scheduled

Kept so the price is known if a reviewer demands it. **Do not run it before the deadline.**

Not "train an MDLM on text" — that needs a corpus-scale run and a text analogue of $\varphi$ that
does not exist. The cheap form uses the §4.2 instrument: **a public masked-diffusion checkpoint, no
training, no generation, held-out NLL only.** Fix $L{=}512$; for $n \in \{4,\dots,256\}$ mask $n$
random positions and fill them in $K$ blocks using the block cut we already ship
(`_schedule.block_sizes`, `k_grid`); read $K_{95}(n)$ off the same three forms at the same
threshold. $n$ is the text $m$, and the ladder is better-controlled than our bands — varying $n$ at
fixed $L$ and fixed checkpoint holds corpus, vocabulary and conditioning regime fixed by
construction. No retraining: an MDLM sees every masking ratio in training, so every
partially-revealed state the schedule visits is in-distribution — the same argument that licenses
our own `block_nll`.

**Compute:** $\Sigma K \approx 2.2n$ forwards per sequence; ladder $\approx 1118$; $\times\,512$
sequences $\times\,3$ mask seeds $\approx 1.7$M sequence-forwards $= 54$k batches of $32$; at a
110M-param checkpoint, bf16, one A6000, $\approx 0.06$s/batch $\Rightarrow$ **$\approx 55$
minutes.** **Engineering:** 1–2 days for `run_mdlm_sweep.py` (per-position logits instead of one
shared categorical; drop the `masked_logits` exclusion — positions are distinct by construction),
plus checkpoint/licence verification, plus page surgery. **Risk:** exponent $\ge 1$ is live and
lands on the headline.

The compute is an hour. The engineering, the page surgery and the downside are what make it the
wrong pre-deadline bet — and Part 3 buys the generality argument for free.

---

## Part 7 — styling TODOs (house guidelines, adopted 2026-09-03; same rules as paper2_old)

Applies to all body prose (abstract → Limitations). The appendix is where precision lives and may
stay numeric. paper2_old/plan_ml4h.md carries the canonical copy; restated here:

- [x] **Trends over digits.** Body paragraphs state the qualitative trend and point at the
      table/figure carrying the exact values. At most one anchor number per paragraph inline, and
      only when the single number IS the point. (Part 3 already orders one instance of this:
      "stop printing three significant figures as though the prefactor were the contribution.")
      Exception: the headline law $K_{95} = 1.38\,m^{0.43}$ *is* the contribution and stays.
- [x] **No numbers in the abstract** — already true today ("twenty-eight confound-free bands" is
      a spelled-out setup fact and stays); keep it true through the Part 1–3 abstract edits.
- [x] **Kill the LLM tells**: stacked em-dash appositives with punchline asides; intensifier crust
      ("crucially", "precisely", "critically", "importantly"); formulaic triads; cute-clever
      paragraph heads. Plain confident topic sentences; flowing sentences over fragment chains.
- [x] **Own the work** — claim contributions directly, no deferrals to external or concurrent
      theory.
- [x] Dataset facts (vocab sizes, patient counts, protocol constants) are exempt from the number
      rule where they define the setup (setup section, captions, appendix).
- [x] Title check: *How Many Decoding Steps Does a Set Need?* passes (no em-dash punchline) — keep,
      per Part 1.

## Part 8 — ML4H 2026 formatting TODOs (paper2_old conversion is the template, done 2026-09-03)

**Done 2026-09-03**: converted to `pmlr,twocolumn,10pt` against stock TeX Live 2024 jmlr
v1.30 (local jmlr.cls/jmlrutils.sty moved to `latex/standin_wcp/`, unused bib entries to
`latex/old/example_paper_full.bib`). Body ends p. 8; refs open p. 9; 22 pp total; defect
sweep and `check_readability.py` all green (script now scans the whole document for the
numeric-integrity checks, per Part 7). Moved to the appendix, never deleted: S4.3
(capacity/named pairs), S4.4 (HALO), S4.5 (what steps don't fix), the practitioner table,
the LOCO rule table, the log-log law figure, full Related Work, and the digit detail from
the trends-over-digits pass.

**Done 2026-09-08 — official ML4H 2026 class dropped in**: user placed the real ML4H
`jmlr.cls` (v1.27 base + `\mlhtrack` machinery), `jmlrutils.sty` and `example_main.tex` in
`latex/`; `standin_wcp/` is gone. `main.tex` now follows `example_main.tex` exactly:
`\mlhtrack{proceedings}` right after `\documentclass` (the class errors without it);
`\newif\iffinal`/`\finalfalse` block that sets the review header
`Submitted to ML4H 2026: \mlhtrackname` (camera-ready branch: `\jmlrvolume{XXX}` + PMLR
header); the old hand-rolled `\jmlrproceedings`/`\jmlrpages{}`/`\author`/`\linenumbers`
lines replaced by `\author{Anonymous Author(s)}` under `\iffinal\else` with a TODO
real-author block, `\iffinal\else\linenumbers\fi`, `\urlstyle{same}`; the two mandatory
statements wrapped in `\ifmlhneedsstatements` as `\paragraph*{Data and Code Availability}`
/ `\paragraph*{Institutional Review Board (IRB)}`; `\acks{TODO}` under `\iffinal` only.
Fit under the official class (its `\textwidth` is 6.5in vs stock v1.30's 6.0in): 24 pp
(was 25), body still ends p. 8, References now open on p. 8 (was p. 9); 0 errors,
0 overfull, 0 undefined; `check_readability.py` all green (run it with the `longehr` env
python — base python's pandas trips on `zstandard`). Camera-ready branch (`\finaltrue`)
also verified clean. The `© .` review footer is the official template's own behaviour.
Build: `module load texlive/2024; pdflatex → bibtex → pdflatex ×3` in `latex/` (lineno +
hyperref want the extra pass).

`latex/main.tex` is still `\documentclass[wcp,gray]{jmlr}` single-column with a "15 pp main body"
header comment — the stale MLHC-era format. ML4H 2026 (verified against the CFP + official
Overleaf template) is **`\documentclass[pmlr,twocolumn,10pt]{jmlr}`, two-column, 8 pp main body**
excluding references/appendix (+1 pp at camera-ready). Follow paper2_old/latex step by step:

- [x] Class options `wcp,gray` → `pmlr,twocolumn,10pt`; fix the "15 pp" header comment
      (`\jmlrworkshop` already says ML4H 2026 — no change needed there).
- [x] Build against stock TeX Live 2024 jmlr v1.30 (`module load texlive/2024`; move any local
      jmlr.cls/jmlrutils.sty stand-ins aside — do not delete them).
- [x] Convert wide floats to `table*`/`figure*`; single-column-width floats may stay unstarred.
      Check every displayed equation against the column width (the fix for an overfull is usually
      an equivalent log-ratio/compact form, not `\resizebox`).
- [x] **Required front matter**: `keywords` block; a "Data and Code Availability" paragraph
      immediately after the abstract (no code links in the abstract itself); an IRB paragraph
      (public de-identified PhysioNet data + Synthea ⇒ no IRB required, justified — note Synthea
      is fully synthetic, which makes the statement even simpler than paper2_old's).
- [x] **Refit the 8-pp body by moving to the appendix, never deleting** (paper2_old order: whole
      ablation-grade sections first, then secondary result tables, then secondary figures; update
      "Section" → "Appendix" in the prose around each moved `\ref`). Part 5 item 7's gate
      "body ends p. 9" is VOID — the gate is now **body text ends on p. 8** (References may open
      p. 8 or 9).
- [x] Defect sweep (scripted, as in paper2_old): 0 undefined/multiply-defined refs+citations,
      0 overfulls, 0 errors; every bib key cited and every `\ref` resolves; every float has
      caption+label; no TODO/`??`/placeholder text in the PDF; no identifying strings
      (usernames, repo paths) in the PDF; author block anonymized.
- [x] Verify every bib entry (authors/venue/year) against the source; no invented proceedings.
- [x] Grayscale print check of all figures after the class swap.
- [x] Re-run `scripts/check_readability.py` after the two-column reflow (line-length and float
      assumptions may differ).
- [x] **Submission-mode front matter (done 2026-09-03, second pass)**, matched against the
      official Overleaf template PDF rather than the class alone: running head
      `Submitted to ML4H 2026: Proceedings Track` via `\jmlrproceedings{}{...}` + `\jmlrpages{}`,
      no `\jmlrvolume`/`\jmlryear` (footer prints `© .` exactly as the template does), review
      line numbers via `\usepackage[switch]{lineno}` + `\linenumbers`, plain
      `\author{Anonymous Author(s)}` with no email. At camera-ready reverse all four. Also fixed:
      Figure 1 panel (a) ran past the right margin (bounding box now = text width, note wraps);
      panels (b)(c) regenerated at 6.0 x 2.0 in (`make_fig0_headline.py --width/--height`) so
      they fill `\linewidth` 1:1 without growing the figure's height (at 0.68 width the type
      was ~6 pt; at the old aspect full width pushed the Conclusion onto p. 9);
      Eq. 3's tag wrapped to its own line (CI + rmse moved to prose); `\raggedbottom` so a
      column ending before an unbreakable display no longer inflates the section skips above it;
      `tab:box` is a full-width `table*` with a ragged question column.

## Part 9 — house-style pass and Figure 1 polish (done 2026-09-09)

Full pass of `latex/main.tex` against the NeurIPS-oral house rules (paper2_old/plan_ml4h.md,
rules 1–10), plus the Figure 1 redesign the user asked for.

- **Prose.** Abstract is digit-free and 167 words (the gate caps it at 170). Body prose from
  the Introduction to Limitations cites no raw result values: every one became a trend with a
  pointer at the table or appendix carrying it. Values that had lived only in the body were
  moved, never deleted: the pooled rule's median/worst band miss (0.73 / 3.38 steps) and its
  LOCO rmse (0.357 vs 0.456) now sit at the end of the band-set paragraph of Appendix D; the
  likelihood-instrument exponent refit (0.36 → 0.85 on 25 bands; agreement on the 14 spendable
  ones) is a new `\paragraph{Likelihood exponent.}` in Appendix D; the 0.35-step median
  training-seed SD is in Appendix N's training-seed detail. Findings list now uses short bold
  labels (Step budget / Per-code blindness / One check) instead of bold sentence-claims.
  Contrast framing, "let alone", "genuinely", "actually", "whereas", the fidelity--privacy dash
  and the Chow--Liu double hyphen are gone; rhetorical `\emph{}` removed (definitional ones stay).
- **Headings.** Sections ≤ 4 words, body run-in heads ≤ 3 words ("Protocol.", "Linear
  statistics.", "One check.", "Capacity and seeds.", "Likelihood budget.", "One-shot anchor.",
  "Blindness scope.", "Unrun baselines."; subsections "Structure Along the Axis", "Scaling with
  Set Size", "A Non-Clinical Domain"). Appendix section titles shortened likewise; appendix
  run-in heads left as they were (the readability gate anchors on several).
- **Figure 1** (`scripts/make_fig0_headline.py`, 6.0 × 2.2 in). Panel titles are plain-word
  claims ("Joint structure saturates after a few steps" / "The budget grows sublinearly with
  set size") over a muted context subtitle; "visit-length bands" never appears in the figure.
  Right panel: one colour + marker per corpus (MIMIC-III blue ○, MIMIC-IV aqua △, eICU violet □,
  Synthea orange ◇, fixed everywhere), held-out points as dark dots, fitted rule as an ink line
  labelled in place, diagonal labelled "one code per step", x-axis "set size (codes per visit)".
  Left panel: null line and budget labelled in place. All figure text is Nimbus Sans; the TikZ
  top panel now uses `\fontfamily{phv}` so the three panels share one face. Titles are aligned
  with the y-axis labels so the tight bbox equals the plot width. The script still writes to
  `paper1/images/`; copy the PDF to `latex/images/` after regenerating.
- **Follow-up (same day).** Right-panel title swapped for the plainer two-line "Larger sets need
  more steps, / but far fewer than one per code" (left title split to two lines to match; figure
  height 2.34 in). Co-occurrence series relabelled "Co-occurrence (joint-structure metric, ours)"
  to parallel "Per-code rates (the usual metric)". Every label in all three panels, TikZ
  included, is sentence case (first character capitalised).
- **Right panel replaced (same day).** The budget-vs-set-size scatter carried no quality
  information, so it is now a phase diagram on MIMIC-III: x = set size (the eight bands),
  y = step count, cell colour = share of the one-step-to-sequential co-occurrence gain recovered
  (five bins from the blue ramp, darkest from 95% up, so the dark region's lower edge *is* the
  budget). Grey cells: more steps than codes. Circles: per-band budgets (e13_mladder_mimic_k95);
  solid line: the pooled four-corpus rule; dashed: one code per step. Reads
  `results/eval/paper1_iclr/e13_mladder_mimic*.csv` (`--eval`). The four-corpus scatter with
  held-out points stays in Appendix D (`fig:law`). Caption rewritten to match. Then simplified
  again at the user's request (circles vs cells read as two things): no circles; a solid step
  line traces the lower edge of the >=95% cells (raw-grid crossing), the pooled rule is dash-dot.
  The fitted per-band budgets stay in the tables; the paper's 95%-of-gain definition (Eq. 2) is
  unchanged (95% of the raw correlation would be a different, smaller budget: ~2.7 not 3.7).
  Legibility pass: bins now palette steps 100/200/350/500/700 (wider steps at the top); the
  budget line is white with an ink halo, the rule and diagonal carry a white halo, so all three
  read over light and dark cells. Then the ramp itself changed at the user's request ("still
  hard to see"): ColorBrewer YlGnBu 5-class (#ffffcc, #a1dab4, #41b6c4, #2c7fb8, #253494),
  multi-hue so each bin differs in hue as well as lightness; colour-blind safe.
- **Reverted to markers + fitted line (same day, user's call).** The phase diagram is parked in
  `old/make_fig0_headline_phase_diagram.py`. The scatter came back with the marker definition
  stated in the panel: y-axis "Steps to reach 95% of sequential co-occurrence", subtitle "Each
  marker: one corpus's visits of a given size", and the caption says each marker's height is the
  fewest steps at which 95% of the fully sequential co-occurrence score is recovered (Eq. 2).
- **Gate.** `scripts/check_readability.py` anchor renamed to `\paragraph{Capacity and seeds.}`.
  Rebuilt under the official class: 0 errors, 0 overfull, 24 pp, body ends p. 8, all checks pass.
