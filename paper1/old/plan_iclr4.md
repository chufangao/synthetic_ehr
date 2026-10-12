# Paper 1 — plan_iclr4: the law is the story

Successor to `plan_iclr3.md`. That plan's Parts 0–4 are discharged and verified: the build is clean
(19 pages, body ends on 9, zero undefined references, zero overfull boxes), `check_readability.py`
passes 24/24, and every headline number in the body reproduces exactly from the CSVs. **The paper's
numerical hygiene is not the problem. The problem is that the paper does not lead with its own
result, and the one law it does report names only one of the two instruments it was read off.**

This plan admits only changes that serve the scaling law: $K_{95} = 1.38\,m^{0.43}$, sublinear,
predictable before training, validated leave-one-corpus-out. Everything that served the
metric-blindness premise or the pairwise-check recommendation has been cut — those are supporting
findings and they are already written.

---

## Part 0 — the paper does not lead with the law

The Findings list puts T1 (one shot gets every combination wrong, and the field is blind) first and
the law second; the abstract's sentence order does the same; Figure 1's caption headline is
*"Scaling decoding steps --- not model size --- is what makes disease combinations survive."*

If the law is the contribution, T1 is **why the y-axis had to be built** — a scaling law whose
quality axis saturates at $K=1$ is not a scaling law, and the field's rate metric does exactly that
(a combination-destroying null scores $0.998$ on it). That argument is stronger as a methods
statement than as a headline, and it is one paragraph in Setup rather than the first finding.

**The reordering, in the three places that carry it:**

1. **Abstract.** Lead with the budget being small, sublinear and predictable before training. The
   blindness sentence becomes the subordinate clause that explains why nobody had measured it.
2. **Findings list.** Promote the law to Finding 1. T1 becomes Finding 2 (the instrument that makes
   the measurement possible), T3 stays third (how a practitioner checks their own corpus).
3. **Figure 1's caption headline.** Currently a T1 sentence attached to a figure whose panel (c) is
   the law. Retitle around the budget and its prediction.

No new numbers. This is the single largest story item in the plan and it costs nothing but edits.

---

## Part 1 — the law's second instrument

Equation 1 is stated for *any* higher-is-better $Q$. The law is fitted on $K_{95}$ read off
$\varphi$ alone, and the body never says so. Read off held-out likelihood on the same cohorts, same
family, same grid, the budget is consistently larger:

| corpus | $K_{95}(\varphi)$ | $K_{95}(\text{NLL})$ | ratio |
|---|---|---|---|
| MIMIC-III | 3.92 | **7.12** | 1.82$\times$ |
| MIMIC-IV | 3.48 | 6.76 | 1.94$\times$ |
| eICU | 2.57 | 4.85 | 1.89$\times$ |
| Synthea-COVID | 2.80 | 4.53 | 1.61$\times$ |
| MovieLens (non-clinical) | 31.25 | 11.50 | 0.37$\times$ |

**The question this raises is the one that matters for a scaling law, and the corpus table cannot
answer it:** does the instrument move **the exponent, or only the prefactor**? If

$$K_{95}(\text{NLL}) = c\,m^{b}, \qquad b \approx 0.43,\ c > 1.38$$

then the exponent is a property of the corpus and the prefactor is a property of how much structure
you demand — which makes the law *more* general, not more qualified. If $b$ moves too, that is a
different result and still reportable. Five corpus points give a ratio; they cannot give an
exponent.

### 1a · band-level NLL — the blocking item

The law is fitted on the $28$ visit-length bands, and
[e13_mladder_mimic.csv](../results/eval/paper1_iclr/e13_mladder_mimic.csv) **has no `nll_per_code`
column**. It does not exist for any band file. Without it there is no second law.

It is cheap to produce. [rk_estimator.py:185](tools/rk_estimator.py#L185) already calls
`ao.block_nll`, which returns a **per-visit** array `pv`; only its mean and sem are written out.
Retaining `pv` alongside visit lengths and aggregating per band gives band-level NLL from forward
passes only — **no generation, no training**. Then refit under the three pre-registered saturating
forms and compare exponents.

**Methodological requirement.** The $\varphi$ budgets above are grid interpolation; the paper's
$3.74$ is read off a fitted curve. The NLL budget must be read the same way — three pre-registered
forms, held-out error, budget off the winner — or the comparison is between an interpolation and a
fit. Also reconcile $0.503$: the categorical $K{=}1 \to 39$ NLL span recomputes as $0.5242$, so the
body's figure needs its own provenance row.

### 1b · what to write once it is fitted

1. **Label the rule.** $1.38\,m^{0.43}$ is fitted on $K_{95}$ from $\varphi$. Nothing about the fit
   changes; the label does. Table 1 row 1 and the abstract's "small" refer to the same budget and
   must say so at first use.
2. **"Round up" stops being a hedge and becomes the spending rule.** Rounding $4 \to 8$ takes
   $R_{\text{NLL}}$ from $0.842$ to $0.962$ — the doubling the box already recommends is exactly
   what covers the likelihood budget. A scaling law's deliverable is how to spend the budget; this
   is that sentence, and it converts the paper's softest advice into its best-supported.
3. **One distinction to state, not bury.** $\varphi$ scores a generated cohort; NLL scores the model
   as a density estimator. Different objects on the same axis, which is the point. It also means
   the NLL budget is immune to the cohort-size non-convergence that conditions every $\varphi$
   level in the paper — worth one clause.
4. **MovieLens inverts** ($0.37\times$). Four clinical corpora at $\approx 1.8\times$ and one
   non-clinical counterexample is a pattern, not a constant. Print it that way; the inversion is
   the more interesting sentence, since it says the gap between instruments is itself a property of
   the domain's dependency structure, which is §4.6's own claim.

---

## Part 2 — the budget is invariant to model capacity (already on disk)

`e21` is a full $3 \times 11$ surface — head width $\{64, 128, 256\}$ by
$K \in \{1..8, 16, 32, 39\}$ — and it currently appears in §4.3 only as a rival-explanation control
("steps are not a proxy for capacity", steps buy $7\times$ what width buys). **That is the wrong
section for it.** It is the strongest available defense of the law, and the files carry
`nll_per_code` as well as $\varphi$, so both instruments can be checked against capacity today:

| head width | $Q_\varphi(1)$ | $Q_\varphi(39)$ | $K_{95}(\varphi)$ | $K_{95}(\text{NLL})$ | ratio |
|---|---|---|---|---|---|
| 64 | 0.5866 | 0.8804 | 4.45 | 7.34 | 1.65$\times$ |
| 128 | 0.5632 | 0.9059 | 4.07 | 7.19 | 1.76$\times$ |
| 256 | 0.5455 | 0.9187 | 3.87 | 7.12 | 1.84$\times$ |

Three results the paper owns and does not tell:

1. **Capacity raises the ceiling; the budget barely moves.** A $4\times$ width sweep moves
   $K_{95}(\varphi)$ from $4.45$ to $3.87$ and $K_{95}(\text{NLL})$ from $7.34$ to $7.12$, while
   $Q(39)$ climbs $0.880 \to 0.919$. So $1.38\,m^{0.43}$ is **a property of the corpus, not of the
   checkpoint that measured it** — which is exactly what a reviewer asks of a scaling law fitted
   from one backbone.
2. **The instrument gap survives the sweep** ($1.65\times$, $1.76\times$, $1.84\times$). Part 1's
   ratio is not an artifact of one model size. This costs nothing and should be stated wherever the
   ratio is.
3. **Steps and parameters are substitutable at a measurable exchange rate.** Width $128$ at $K{=}7$
   ($0.9015$) $\equiv$ width $256$ at $K{=}4$ ($0.9018$); width $64$ at $K{=}8$ ($0.8756$) $\equiv$
   width $128$ at $K{=}3$ ($0.8756$). That is an iso-quality frontier and it answers the question a
   scaling-law reader actually has: *given a decode budget, spend it on width or on steps?*

Move the ladder into §4.2 as the law's invariance check. Keep the $7\times$ sentence in §4.3 — it
is doing separate work as a rival-explanation control.

**Caveat to state.** MIMIC-III only, two seeds (`rk_mimic_head*_s{0,1}`), $\varphi$ pooled across
them. Three widths is a range, not a curve — claim invariance over the range measured, not in
general.

---

## Part 3 — fixes that protect the law

Each is a sentence a hostile reviewer quotes to stop trusting the fit.

- **§4.2's title.** "Predictable to within a fraction of a step" is true of the four corpus points
  ($0.19$–$0.62$ steps) and false of the $28$ bands the fit is actually on: mean $|$error$|$
  $0.89$ steps, max $3.38$, held-out rmse$(\log)$ $0.357 = 1.43\times$, i.e. $\pm 1.7$ steps at a
  budget of four — a number printed in the same section. **In a scaling-law paper the fit error is
  a headline, not a caveat.** Retitle around robustness, and report the error bars up front
  alongside the clustered exponent interval $[0.22, 0.61]$.
- **"Stays between $3.87$ and $4.02$ throughout"** (§4.2) and **"every way we refit"**
  (Table 1 row 1) are false across thresholds and both are corrected within three sentences. These
  are the law's robustness claims. Scope the quantifier at first use instead of retracting it.
- **"The square-root rule wins"** and the LOCO table's row label *square root of codes per visit*
  contradict §4.2's own "use the fitted rule and not the mnemonic," two paragraphs earlier. `F7b`
  passes because it only checks the printed formula.
- **Appendix D's caption** still does not say the table is `K95_gain` while the body's law is
  `K95_phi` — the same defect as Part 1, in the law's own table. Outstanding from iclr3 C13.
- **The LOCO table bolds $2.47$** in a column where $0.98$ is closest to ideal. LOCO is the law's
  held-out validation; the bolding argues against the fit.

**Off-story, fix anyway (copyedit, not narrative):** Figure 1's caption welding "every combination
destroyed" to the $0.998$ null; the density gate's $11.46$–$11.55$ against $11.41$–$11.45$ on disk;
MIMIC-III vocabulary $6{,}519$ in §3 against $6{,}558$ in Appendix B; `e26_e27_mimic.csv` having no
`family` column; the $n = 3$ disclosures on the category count, cross-visit and privacy paragraphs
(the law and the axis rest on $n = 9$ and are unaffected); **the absent NeurIPS checklist**, which
is a submission blocker.

---

## Part 4 — bets to state, not close

1. **No adaptive-schedule baseline** (DP schedule, confidence/entropy-adaptive unmasking). **The
   direct rival to the law**: the rule picks $K$ from corpus statistics *before training*; both
   competitors pick it at or after inference. Appendix G reports a confidence-ordered reveal
   reaching full-sequential quality at $5$–$16$ steps — the paper's own competitor, unexercised.
   Part 1 sharpens this rather than answering it, and slightly worsens it: against an NLL budget of
   $\approx 7$, an adaptive schedule hitting quality at $5$ is inside the margin. State the bet and
   state the exchange rate it competes for.
2. **The masked-diffusion framing carries no masked-diffusion experiment.** The law is claimed for
   diffusion-style decoding; the Introduction and Related Work lean on the RADD equivalence to earn
   an ML venue, and no text or MDM run exists. The largest structural gap in the paper. One small
   MDM run on the same corpora would close it; short of that, state it.

---

## Numbers

Everything new above, recomputed from the CSVs with `~/miniconda3/envs/longehr/bin/python` from the
repo root. **None of it is in `traceability.md` yet and none may be printed before it is.**

**Instrument ladder** (Part 1), from `rk_{corpus}_random_s*.csv`, `family == categorical`,
`decode_order == random`, columns `cooccur_pearson_phi` and `nll_per_code`, $R(K)$ per Equation 1
with endpoints at the grid's first and last $K$, linear interpolation to $0.95$. NLL span on
MIMIC-III is $0.5242$ nats/code against a mean `nll_sem` of $0.032$ — about $16$ sem, so the curve
is resolved. Per-$K$ MIMIC-III values: $R_\varphi = 0.799/0.915/0.953$ and
$R_{\text{NLL}} = 0.576/0.760/0.842$ at $K = 2/3/4$; $R_{\text{NLL}} = 0.962$ at $K = 8$.
**These are interpolated and may not be printed until refitted under the three forms (1a).**

**Capacity ladder** (Part 2), from `rk_mimic_head{64,128,256}_s{0,1}.csv`, `family == categorical`,
`decode_order == random`, seeds pooled, same $R(K)$ and interpolation. $K_{95}(\varphi) =
4.45/4.07/3.87$ and $K_{95}(\text{NLL}) = 7.34/7.19/7.12$ at width $64/128/256$; NLL spans
$0.4126/0.4637/0.5399$. $\varphi$ values match
[fig_e21_steps_vs_size_table.csv](images/fig_e21_steps_vs_size_table.csv) as the two-seed mean.
Iso-quality pairs quoted in Part 2 are from the same table.

**Fit error in steps** (Part 3), from `e13_mladder_*_k95.csv` against $1.383363\,m^{0.427060}$:
mean $|$error$|$ $0.89$, median $0.73$, max $3.38$ steps (MIMIC-III's $m = 5.54$ band, observed
$6.25$ against predicted $2.87$). Held-out figures are the paper's own.

---

## Verification, added to the fourteen in iclr3

15. **Instrument disclosure.** Every budget printed in the body names the instrument it was read
    off. The rule, Table 1 row 1 and the abstract's "small" all refer to the $\varphi$ budget and
    must say so at first use.
16. **One fitting protocol.** The NLL budget is read off the same three pre-registered forms, with
    held-out error reported, as the $\varphi$ budget. No grid-interpolated number is compared to a
    fitted one, anywhere.
17. **Law-first ordering.** The abstract's first substantive sentence, Finding 1 and Figure 1's
    caption headline all state the budget result before the blindness result.
18. **Invariance scope.** Any capacity-invariance claim states its range (three widths, one corpus,
    two seeds) in the same sentence.

## Files to touch

- [latex/example_paper.tex](latex/example_paper.tex) — abstract and Findings order (Part 0);
  Figure 1 caption headline (Part 0); §4.2 title, rule label, fit-error reporting and the capacity
  ladder (Parts 1b, 2, 3); Table 1 rows 1–3; Appendix D caption; the LOCO table's bolding and row
  label; a checklist section
- [tools/rk_estimator.py](tools/rk_estimator.py) — retain `block_nll`'s per-visit `pv` with visit
  lengths so NLL can be aggregated per visit-length band (**blocking item, 1a**)
- **new** `scripts/refit_instrument.py` → $K_{95}$ from `nll_per_code` under the three
  pre-registered forms, **per band and per corpus**, reusing `refit_threshold.py`'s fitter so the
  sensitivity analyses cannot drift apart; reports whether the exponent or only the prefactor moves
- [scripts/traceability.md](scripts/traceability.md) — rows for every number in *Numbers* above,
  plus a provenance row for the body's $0.503$ nats/code
- [scripts/check_readability.py](scripts/check_readability.py) — checks 15–18

---

## Outcome (implemented 2026-08-17)

Every part above is in the paper; the two questions the plan left open came back with answers that
change what it says.

**1a is discharged and it moved the numbers.** `rk_estimator.py` now keeps `block_nll`'s per-visit
array with each visit's own length (`run_anyorder.block_nll(..., return_lengths=True)`) and writes
a per-(band, K) likelihood table beside the usual CSV; `scripts/refit_instrument.py` reads both
budgets off `refit_threshold.budget_from_fit`. **Read off the fit rather than interpolated, the
likelihood budget is larger than this plan's table said**: $9.26 / 8.41 / 5.52 / 4.83$ against
$3.74 / 3.09 / 2.33 / 2.19$, a factor of $2.2$–$2.7$ rather than $1.6$–$1.9$. The power form wins
every likelihood curve and approaches its asymptote slowly, which is exactly why the fitted
crossing sits further out than the grid's --- MIMIC-III's measured curve clears $95\%$ between
seven and eight steps. MovieLens still inverts, at $0.53\times$.

**The instrument moves the exponent as well as the prefactor --- conditionally.** On the $25$ bands
carrying both instruments, $b$ goes $0.36 \to 0.85$ with disjoint corpus-clustered intervals. On
the $14$ where *both* budgets are inside the step count the schedule can spend (verification 14's
admissibility rule, applied to both), the exponents are $0.59$ and $0.69$ and the intervals
overlap. So the *level* moves by about a factor of two robustly and the *exponent's* move does
not survive the admissibility restriction. The paper reports both, in that order.

**Consequences for 1b.** Item 2 stands and is stronger than expected: four steps close $84\%$ of
the likelihood gap and eight close $96\%$, so the box's doubling is what covers the second
instrument --- but the fitted likelihood budget at MIMIC scale is $9.26$, so four steps alone is
*not* enough on that instrument, and the body says so. Item 1's label, item 3's distinction and
item 4's inversion are all in §4.2 as written.

**Discharged before this pass, contrary to Part 3's assumption:** the "fraction of a step" title,
the density gate's $11.46$–$11.55$, the MIMIC-III vocabulary mismatch, the square-root scoping and
the unscoped $3.87$–$4.02$ quantifiers were already fixed in the tree. `e26_e27_mimic.csv` now
carries a `family` column (the tool was dropping it) and `check_readability.py` no longer has to
infer the matched triple by sorting on a result column. The $2.47$ bolding is handled by marking
the median-step-ratio column's ideal and bolding the value closest to it.

**Cost.** The additions ran the body to ten pages; it is back to nine, with the HALO sweep table
moved to `app:rivals`, the numerics/categoricals sentence moved to `app:gates`, and prose trimmed
throughout. Build is clean (0 undefined, 0 overfull) and `check_readability.py` passes 28/28,
including the four new checks 15–18.
