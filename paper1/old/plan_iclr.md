# Paper 1 — ICLR plan: a scaling law for decoding steps in EHR synthesis

---

## STATUS — 2026-08-09: Tiers 0, 1 and 2 COMPLETE; audited; paper drafted

**Nothing in §8's kill criterion fired.** All ten Tier-0 gates have verdicts; the backbone exists,
is tested, and is fast; the law is fitted; all seven figures are built from CSVs.

| Tier | State |
|---|---|
| **Tier 0 (§4)** | **complete** — E0.1–E0.10 all measured |
| **Tier 1 (§5)** | **COMPLETE** — E1.0–E1.11 all measured (E1.10 owes bootstrap CIs, see audit A9) |
| **Tier 2 (§6)** | **COMPLETE** — E2.1–E2.7 all measured |
| **Tier 3 (§7)** | **E3.1–E3.6 written into `example_paper.tex`**; **E3.7 REOPENED** (audit A16) |

> ### 🔎 An audit ran on 2026-08-09 → **`paper1/AUDIT.md`**. Read it before quoting any number here.
>
> **The arithmetic is clean.** Every gate JSON and every quoted cell reproduces from the raw
> CSVs; no fabricated or drifted results. Twenty findings, five of which change what the paper
> can assert. The numbers below have been corrected in place where the audit found them wrong.
> The load-bearing corrections:
>
> - **A1 — the `K=1` anchor is the wrong family.** Every headline uses the *categorical*
>   top-b decode (φ 0.546); §3 of this plan mandates the *Bernoulli* head (φ 0.584) as the
>   genuine factorized anchor. Range 0.371 → 0.334; E2.1's "8.3×" → **7.1×**. All conclusions
>   survive; the effect sizes shrink ~10%.
> - **A2 — Figure 1 is not a map of the field.** Its three placed points are HALO plus **two
>   retired-SeqSynTab-VAE points** — the numbers §13 forbids citing, printed with the model's
>   name on the figure. E1.0 cannot carry the "one architecture" rebuttal; **E2.2 does.**
> - **A3 — E2.2's φ levels are cohort-size-depressed.** The sweep is 4 000 sequences (~5 100
>   visits); the *same published weights* score 0.912 at 45 027 visits in E1.0. Only the
>   within-sweep trend is comparable, never the level.
> - **A4 — E2.2 has a set-size confound E0.7 does not cover.** HALO's codes/visit drift
>   10.78 → 9.79 across the sweep. Our count head's guarantee is ours alone.
> - **A5 — MIMIC-III's strata are NOT monotone** (corrected below).
> - **A16 — E3.7 is not done.** 25 of 31 cited keys are missing from the bib; it will not
>   compile clean.
> - **A17 — `pandas.read_csv` is broken in the default interpreter** (an empty `zstandard`
>   namespace dir). **E3.5 is blocked on the environment, not on effort.**

### What was measured

**The law (Figure 2), from 28 within-corpus visit-length strata across all four corpora:**

> **K₉₅ = 1.38 · m^0.43**,  exponent 95% CI **[0.29, 0.58]**,  rmse(log) 0.300
>
> The exponent excludes 0 (K₉₅ really does grow with m) and 1 (it grows *sub-linearly*), and
> brackets ½ — **K₉₅ ≈ √m** is the honest one-line reading. Implied savings **(corrected, audit
> A21 — the previous figures did not follow from the fit and understated it)**: **1.6× at m=4,
> 3.0× at m=12, 5.1× at m=30, 7.6× at m=60.**

**The premise reproduces, and the curve is outcome #1 of §1.2** ("rises, saturates early"):
MIMIC-III φ climbs **0.584 → 0.918** (Bernoulli anchor, §3's licensed factorized head; 0.546 →
0.918 with the categorical top-b anchor — report both, see audit A1) while prevalence Pearson
**never leaves 0.987–0.993**. Across all four corpora prevalence stays inside **0.985–0.993**,
moving ≤0.006, while φ moves 0.13–0.35. The scrambled null scores prevalence **0.998** against
HALO's **0.991**. Same shape on all four corpora.

**The tail needs more steps (Figure 5), on two corpora.** Most-common band K₉₅ ≈ 3.9–4.3; rare
bands 5.5–14.6. "Set K from the tail you care about, not from the mean."

### E1 completion (2026-08-07) — the law now has a stated domain, and it is not universal

**🛑 E1.8 is the big one: the law does NOT transfer off EHR data.** On MovieLens
(sessions of rated movies; m 19.98, V 17 061) φ climbs 0.394 → 0.987 and **never saturates** —
K₉₅ = **21.75** where the law predicts 5.00, and the winning form is *exponential*, not power.
That is §1.2's **outcome #4** ("rises all the way to K=m, no knee") on a corpus that is
structurally the same object (sequences of unordered sets over a large vocabulary) with none of
the clinical semantics. **The early knee is a property of EHR code data, not of set-valued data.**
This scopes the paper rather than breaking it: §2.2's "stated domain of validity" is now a
measurement instead of a promise, and E1.8 has done exactly the job §11 assigned it (the answer to
"one architecture, one domain") — the answer is just *no*, which has to be said plainly.

**E1.4 V-ladder — vocabulary does not matter beyond its effect on m.** Truncating MIMIC-III's
vocabulary 6 519 → 32 drags m down with it (11.82 → 3.68), so the ladder cannot isolate V as
`run_benchmark.py`'s comment claims; what it *can* do is test whether V leaves a residue once m is
accounted for, and it does not — all four rungs sit on the `g(m)` line across a **200× span in V**.

| V | 32 | 128 | 512 | 2048 | 6519 |
|---|---|---|---|---|---|
| m | 3.68 | 6.44 | 9.47 | 11.41 | 11.82 |
| K₉₅ | 1.94 | 2.68 | 3.40 | 3.84 | 3.69 |
| law predicts | 2.42 | 3.09 | 3.63 | 3.93 | 3.99 |

**E1.3(b) code-type** — `mimic_roll3` (ICD rolled to category, V 6 519 → 1 210): m 10.97,
K₉₅ 3.88 against a predicted 3.86. Sits on the line; changing what codes *mean* does not move the
budget once m is held.

**E1.3(c) patient-level union** — m 13.90, K₉₅ **5.29** against a predicted 4.26: **above** the
line, which is what §2.1 predicts for a regime with no history to condition on. Fitted separately,
never pooled.

**E1.9 history window — the objection does not land.** Widening context from *none* to *unlimited*
moves almost nothing, on both corpora, and MIMIC-IV is the one with history to remove (41.4 % of
patients multi-visit against MIMIC-III's 18.8 %):

| corpus | Q(1) spread over w ∈ {0,1,2,all} | K₉₅ spread |
|---|---|---|
| MIMIC-III | 0.033 | 0.10 |
| MIMIC-IV | 0.032 | 0.07 |

Against a K effect of 0.20–0.39 on φ. "Your result only holds because your context is weak" is
answered with a measurement. ⚠️ Note the *sign*: Q(1) is slightly **higher** at w=0 than at
w=all on both corpora (0.556 vs 0.523; 0.774 vs 0.742), so more history very slightly *hurts* the
factorized anchor — small, but do not describe it as a monotone improvement.

**E1.6 collapse gate.** Bands: **K unscaled ±0.092**, K/K₉₅ ±0.132, **K/m ±0.953**. The K/m
failure is the informative one — K₉₅ is *not* a fixed fraction of m, which corroborates the
sub-linear exponent from an independent direction. → `paper1/images/fig_collapse.pdf`

**E1.7 leave-one-corpus-out — the rule beats every baseline it was required to beat, and `D`
actively hurts:**

| rule | LOCO rmse(log) | worst corpus | median ratio |
|---|---|---|---|
| **g(m) = a·m^b** | **0.357** | 0.470 | 1.12 |
| g(m, D) | 0.406 | 0.505 | 0.98 |
| K = const (best on train) | 0.456 | 0.710 | 1.20 |
| K = m (always autoregress) | 0.989 | 1.211 | **2.47** |

So §2.3's fallback is now justified by *held-out prediction error*, not merely by `D`'s backwards
ordering. **Still owed: baselines 3 and 4** (ARDM's DP schedule; confidence/entropy-adaptive
unmasking). Both choose K at or after inference while the rule under test chooses it from corpus
statistics *before* training, so a like-for-like comparison needs them re-implemented.

### Tier 2 completion — the thesis reproduces on someone else's weights

**🏆 E2.2 is the strongest result in the paper.** Sweeping K on the **published HALO
checkpoint** — its own trained weights, its own sampler, changed only in how many vocabulary
positions it commits per head call — reproduces the entire thesis:

| block | K (head calls) | φ | prevalence Pearson | wall-clock |
|---|---|---|---|---|
| 1 *(published sampler)* | 425.4 | 0.799 | 0.989 | 2039 s |
| 4 | 103.2 | **0.801** | 0.989 | **548 s** |
| 32 | 13.4 | 0.711 | 0.970 | 72 s |
| 128 | 4.5 | 0.561 | 0.962 | 30 s |
| 1024+ | 2.0 | **0.036** | **0.920** | 13 s |

φ collapses 0.80 → 0.036 while prevalence only moves 0.989 → 0.920 — **the metric-blindness is
starker on HALO than on our own model**. Two consequences: "one architecture" is answered by a
protocol applied to a model we did not train, and there is a free practical result —
**HALO's published sampler uses 425 head calls per visit; 103 gives identical φ at a measured
3.7× speedup.**

⚠️ **This corrects E1.0's placement note.** Reading `src/run_halo.py` shows HALO draws a full
Bernoulli over **all V vocabulary positions** and commits **one position** per head call, so its
factorization is `prod_v p(x_v | x_<v)` and its step count scales with **V, not m** (425, not
~12). It still belongs at the fully-sequential end of the axis; "HALO decodes one code per step"
is the wrong justification and must be fixed wherever it appears.

**E2.4 — the answer to "φ is your own metric."** Scored on ~20 established Elixhauser/Charlson
associations, nothing this paper invented:

| K | named-pair φ | group prevalence | assoc-rule recall | mean \|φ_syn − φ_real\| |
|---|---|---|---|---|
| 1 | 0.670 | 0.976 | 0.767 | 0.094 |
| 4 | 0.913 | 0.987 | 0.980 | 0.055 |
| 39 | 0.924 | 0.990 | 0.960 | 0.040 |

Same shape, same knee at K≈4, on standard clinical groupings → **Figure 3**. This is §1.3's
tertiary-Q agreement and it is worth more than any single curve.

**E2.1 — steps vs size, and steps win by 8×.** Code-head width ladder at a fixed history
encoder, matched steps (code-head params **1.40M / 3.00M / 6.80M**, auditable):

| head_d | K₉₅ | φ(K=1) | φ(K=4) | φ(K=m) |
|---|---|---|---|---|
| 64 | 4.31 | 0.587 | 0.863 | 0.880 |
| 128 | 3.91 | 0.563 | 0.888 | 0.906 |
| 256 | 3.63 | 0.546 | 0.902 | 0.919 |

K=1→4 at fixed width buys **+0.319 φ**; a 4× wider code head at fixed K=4 buys **+0.039**.
**Steps buy 8.3× what width buys**, and a 4.9×-larger head at K=1 (0.546) is far worse than the
*smallest* head at K=4 (0.863) — the contours are vertical below K₉₅, exactly as §2.5 predicted.

**E2.5 — joint structure is essentially free, but report the trend not a null result.**

| K | aa_es − aa_ts | rare-combination copy rate | held-out null |
|---|---|---|---|
| 1 | 0.0020 | 0.0023 | 0.0069 |
| 4 | 0.0017 | 0.0043 | 0.0069 |
| 39 | 0.0017 | 0.0047 | 0.0069 |

The copy rate **doubles** with K — but stays **below the held-out real-data null at every K**:
synthetic visits reproduce unique training code sets *less often than real held-out visits do*.
The `aa_es − aa_ts` gap is flat, so the data is getting closer to the *distribution*, not to the
*training set*. → **Figure 4**, with the null drawn on the same axes.
The confound is discharged by construction: E0.7 showed every K arm shares one count
distribution, so set size cannot drive this trend.

**E2.3 — infilling, the capability fixed-order AR lacks.** Recall against a frequency-prior floor
on **held-out** visits: lift **1.31× (ρ=0.25) → 1.47× (ρ=0.50) → 1.82× (ρ=0.75)**. The more you
condition on, the bigger the advantage. ⚠️ Recall is flat-to-slightly-*decreasing* in K, so the
value is arbitrary-subset conditioning, **not** the step budget — say that rather than implying
infilling needs a large K.

**E2.6 / E2.7 — K-invariance re-confirmed, and three real fidelity gaps.** Largest movement
across K over every cross-visit and field statistic: **0.010** (an independent E0.8 confirmation).
But the *levels* are off, and these are K-invariant so they are fidelity findings the paper owes:

| statistic | real | synthetic |
|---|---|---|
| code recurrence across visits | 0.189 | **0.054** |
| chronic-code persistence | 0.368 | **0.119** |
| inter-visit gap (Δage) KS | — | **0.32** |

Numerics and categoricals are fine and K-invariant (age KS 0.021–0.025, GENDER L1 0.074–0.081,
EXPIRE_FLAG L1 0.116–0.120).

### Three things that changed the paper

1. **§12 risk 1 fired: the efficiency framing is demoted.** E0.9 measures a K=1 → K=m span of
   **40.5 s** for a 10k-patient cohort (4.2 s → 44.7 s), far under the pre-registered ~2 min
   threshold. `S` drops from headline to a sentence; the paper leads on fidelity / comorbidity /
   privacy exactly as §0 pre-committed.
2. **A new evaluation-validity finding, not anticipated by this plan.** φ scored against the
   *training* split carries a **memorisation channel**: on the scrambled null (zero joint structure
   by construction) φ climbs 0.004 → 0.109 against the train reference but stays flat (−0.014,
   seed SD 0.005) against a held-out reference. The field's standard protocol scores against
   training data. Every arm now reports **both** references. The effect survives — MIMIC-III
   0.375 → 0.633 held-out — and **K₉₅ is nearly identical under both** (3.74 vs 3.92), so the
   contamination moves the *level*, not the *knee*. This sits alongside E3.2 as a second
   evaluation-validity result. See §1.3.
3. **§12 risk 3 fired: `D` does not predict.** Both pre-registered candidates fail (§2.3). The
   rule is **`K₉₅ = g(m)`** and §0 must not promise two statistics.

### Risk register, as measured (§12)

| Risk | Verdict |
|---|---|
| 1 — absolute generation cost trivial | **FIRED.** 40.5 s span → `S` demoted (E0.9) |
| 2 — schedule shape dominates length | **RETIRED.** Shape is 3–15% of the length effect on all 4 corpora (E1.11) |
| 3 — `D` doesn't predict | **FIRED.** Fallback to `g(m)` taken (E1.7) |
| 4 — K₉₅ too noisy to be a y-axis | **RETIRED.** Seed SD 0.005–0.022 against a 0.371 range = 17× (E0.5) |
| 5 — HALO outranks us on our own instrument | **RETIRED.** Sweep 0.918 at K=m vs HALO 0.912 |
| 6 — paper-2 collision | unchanged; separate weights/script/results tree held |
| 7 — backbone unvalidated | **RETIRED.** E0.6 passes both halves; 5–7 min per MIMIC run |
| 8 — table-regeneration debt | open (E3.5 not started) |
| 9 — flatness read as under-training | n/a — the curve is not flat |

### Deliverables on disk (counts verified 2026-08-09)

- `paper1/code/` — `_layout.py`, `_model.py`, `_schedule.py`, `run_anyorder.py`, `tests/test_e01.py` (10/10)
- `paper1/tools/` — 23 files incl. `rk_estimator.py`, `e03_ground_truth.py`,
  `e04_negative_control.py`, `tier0_gates.py`, `e10_place_field.py`, `e13_strata.py`,
  `e16_e17_law.py`, `e17_dependence_stat.py`, `e19_history_window.py`, `e22_external_sweep.py`,
  `e23_infilling.py`, `e24_downstream.py`, `e25_privacy.py`, `e26_e27_temporal_fields.py`
- `paper1/scripts/` — `gpu_queue.py` (dispatcher, auto-excludes busy GPUs), `make_iclr_figs.py`
  (Fig 1), `make_fig2_law.py` (Fig 2), `make_fig5_tail.py` (Fig 5), `make_tier2_figs.py` (Figs 3–4)
- `results/anyorder/` — **30 checkpoints** across 11 dataset dirs (4 corpora, 4 V-rungs,
  `mimic_roll3`, `mimic_union`, `movielens`, + the E0.6/E2.1/E1.9 arms)
- `results/eval/paper1_iclr/` — **68 result files**
- `paper1/images/` — **7 live figures**, 6 of which ship a companion `_table.csv`.
  ⚠️ **`fig_collapse` has no companion CSV** (audit A18), so E3.5's rule is not yet fully met.
  ⚠️ 6 stale VAE-era PDFs (`fig_headline`, `fig_joint_capability_spectrum`, `fig_long_tailed`,
  `fig_method_scatter`, `fig_pearson_sorted`, `fig_seed_sweep`) still sit in the directory and
  inflate any naive count — move them to `paper1/old/`.
- `paper1/AUDIT.md` — the 2026-08-09 audit.
- `paper1/example_paper.tex` — **rewritten 2026-08-09**; the VAE paper is gone.

### Open decisions

**Resolved in the 2026-08-09 draft** (both reversible in ~20 minutes; flagged for the call):

- **Figure 5 stays a supporting figure, not a headline beside the law.** Audit A9 is why: no
  bootstrap CIs, the relation is not monotone in rarity, the two corpora disagree on which band
  peaks, and the rare bands average ≤1.5 in-band codes/visit (band 4: **0.31**), where K is
  nearly a no-op. The robust version — *the most-common decile saturates at ≈4 steps, every
  rarer band needs 5.5–14.6, so a budget set from the mean under-serves the tail* — is in the
  results, not the abstract. **Promote only after E1.10's CIs land.**
- **E1.8's domain limit gets a clause in the abstract.** It is, in this plan's own words, "the
  most catchable thing in the paper"; pre-empting it costs one sentence and buys the reviewer's
  trust for everything else.

**Still open:**

- **E1.0 cannot place TabSyn / DDPM / TVAE / TimeGAN / FFlows.** All five are `multicat: False`
  in `src/run_benchmark.py` and have **no EHR runs on disk** — this plan's "outputs already on
  disk" premise holds only for HALO, PromptEHR and the retired backbone, and PromptEHR's MIMIC
  output is degenerate (0.22 codes/visit, 84% empty). Placing them means building a multi-hot
  adapter and training them. See §5 E1.0.
  🛑 **Audit A2 sharpens this into a decision that must be made before submission:** Figure 1's
  placed field is *three points* — HALO, and the retired SeqSynTab VAE twice, by name. Either
  relabel those two as "prior submission, retired backbone" or drop them and let HALO + the
  nulls carry the panel. Do not ship a double-blind figure with `seqsyntab` printed on it.
- Cross-visit **code recurrence is 3.4× too low** (0.045–0.055 synthetic vs 0.189 real). It is
  K-invariant so no K result is threatened, but E2.6 should own it.

---

## 0. The paper in one screen

### The premise (already measured, zero GPU)

> **The metric suite the synthetic-EHR field validates on cannot see whether within-visit code
> structure survived generation.** Data whose code co-occurrence has been deliberately destroyed
> scores prevalence Pearson **0.998** — above HALO's 0.991 — and **92.5%** of the real-data TSTR
> ceiling, at φ = 0.137.

Say it in clinical terms, because that is what makes it matter: **co-occurrence structure is
comorbidity structure.** A generator that gets per-code prevalence right and co-occurrence wrong
produces synthetic patients with correct disease *rates* and fictional disease *combinations* —
which breaks phenotyping, risk modeling, cohort selection, and rare-disease augmentation, i.e.
every reason people generate synthetic EHR. And the field's standard validation cannot detect it.

### The instrument

**Decoding steps are the coordinate system that places every EHR generator on one axis.**

| K | What sits there | Examples |
|---|---|---|
| K = 1 | one shot, all codes emitted conditionally independently | medGAN, EHRDiff, our focal head |
| 1 < K < m | **never instantiated in EHR before this paper** | — |
| K = m | one code per step, fully autoregressive | HALO, PromptEHR, SynTEG |

The field's generators sit at the two endpoints and nobody has traversed between them, so nobody
knows how much joint structure the one-shot systems give up. An any-order masked head measures
the whole axis **with one set of weights**, so the interpolant becomes measurable for the first
time.

### The finding

> **How much joint structure a generator preserves is set by its decoding-step budget, not by
> its size — and the budget you need is predictable before you train, from statistics of your
> corpus.** Below that budget, comorbidity structure degrades, existing one-shot EHR generators
> live there, and the metrics they report cannot show it.

The efficiency reading is the practical payoff, not the pitch: past the knee, extra steps buy
nothing, so `S = m/K₉₅` is a free sampling speedup. **Whether that speedup is worth having is an
empirical question this plan answers in week 2 (E0.9), not an assumption.**

> **MEASURED (2026-08-05).** The finding survives in the form above with **one statistic, not
> two**: `K₉₅ = 1.38 · m^0.43`, exponent CI [0.29, 0.58] — i.e. **≈ √m** — fitted on 28
> within-corpus visit-length strata (E1.3, E1.7). `D` failed and must not be promised (§2.3).
> **And E0.9 killed the efficiency pitch**: the K=1 → K=m span is 40.5 s for a 10k cohort, so
> `S` is one sentence and the paper leads on fidelity / comorbidity / privacy.

### Mechanically, what K does

A K-step schedule emits the visit's codes in K blocks, and **everything inside a block is
predicted simultaneously and independently**. Shrinking K trades within-block joint structure for
parallelism. That is the exchange rate the paper measures.

⚠️ **Not to be confused with denoising steps.** TabDDPM, TabSyn, and EHRDiff all have a "sampling
steps" knob — that is a numerical-integration parameter for a continuous diffusion and it does
**not** change what conditions on what. Our K changes the factorization itself. A reviewer who
conflates the two will think the result is known. State the distinction in the first page.

⚠️ **"More steps help" is prior art** — parallelized ARDM, block diffusion — and §E3.3 concedes it
in our own voice. Ours is the *map*, the *law*, the *prediction*, and the *measurement across
models*.

### The figures

> **BUILT: Figures 1, 2, 5** — `paper1/images/fig{1_axis_mimic,2_law,5_tail}.{pdf,png}`, from
> `make_iclr_figs.py`, `make_fig2_law.py`, `make_fig5_tail.py`. **Every one ships a companion
> `_table.csv`** so no cell is unbacked (E3.5's rule, applied from the start).
> **Figures 3 (named comorbidity pairs) and 4 (privacy frontier) are NOT built** — they are E2.4
> and E2.5, in Tier 2.

**Figure 1 — the axis, with the field on it.** *How much joint structure survives, per step
budget?*

- **y = Pearson correlation with real data.** Two series:
  - **co-occurrence Pearson φ** (`tools/cooccur_metrics.py`) — climbs with K. The result.
  - **prevalence Pearson** — flat near 0.99 at every K. The field's standard metric, seeing
    nothing. Plotted *because* it is flat.
- **x = K, decoding steps per visit** (1 ≤ K ≤ m), log scale. Secondary top axis: measured
  wall-clock per 10k patients (E0.9), not a FLOP proxy.
- **Published generators plotted as points** on the same axes (E1.0): HALO, PromptEHR, TabSyn,
  DDPM, TVAE, TimeGAN, FFlows — all re-scored on φ from outputs already on disk. Each sits at its
  own K. *This is what makes the figure a map of the field rather than a tuning curve for us.*
- Horizontal reference lines: real-vs-real ceiling, and the natively-AR arm (§1.1).
- A dot on the φ curve marks **K₉₅** with its CI.

⚠️ **Never plot prevalence Pearson alone.** On that axis the entire effect is invisible.

**Figure 2 — the scaling law.** *How many steps do you need, given your corpus?*

- **y = K₉₅ with CIs**, read off the *fitted* curve, not off a raw threshold crossing (§1.2).
- **x = m, codes per visit.** Log-log.
- **One point per setting**, ~30 of them, with **marker shape encoding provenance**: visit-length
  strata (primary, clean), code-type ladder (secondary, confounded with semantics), patient-level
  union (separate conditioning regime — fitted separately, §2.1).
- Fitted line with CI; leave-one-corpus-out predictions marked distinctly from fit points.

**Figure 3 — named comorbidity pairs** (E2.4). ~20 established Elixhauser/Charlson associations —
diabetes↔nephropathy, CHF↔renal failure — showing their φ collapse as K drops while prevalence
stays perfect. A clinician reads this in three seconds; nobody reads a φ scatter.

**Figure 4 — the privacy–fidelity frontier** (E2.5). x = φ, y = nnaar, **K as the path
parameter**. Does preserving code co-occurrence mean reproducing identifiable code combinations?

**Figure 5 — K₉₅ by code frequency band** (E1.10). If it rises toward the tail: *set K from the
tail you care about, not from the mean* — the regime synthetic EHR is actually used for.

**Table 1 — the lookup.**

| Your corpus looks like | codes/visit | dependence | steps needed (K₉₅) | wall-clock vs. 1 step | φ retained |
|---|---|---|---|---|---|
| Synthea-like (tiny vocab) | ~2 | … | … | … | … |
| eICU-like | ~4 | … | … | … | … |
| MIMIC-III dx | ~12 | … | … | … | … |
| MIMIC-IV dx+proc+meds | ~30–60 | … | … | … | … |

**The boxed rule.** Whatever the fit gives — `K₉₅ ≈ g(m, D)`, or `g(m)` alone if `D` fails to
earn its place (§2.3). One line, with an error bar and a stated domain of validity. **Applied
per visit**, since the count head emits `m` before any codes are drawn (§3) — so the budget is
chosen adaptively per visit, not as one corpus-level constant.

---

## 1. The measurement

### 1.1 Definition

Pick any quality metric `Q` that is higher-is-better. Decode the *same checkpoint* at `K` steps.

```
             Q(K) − Q(1)
   R(K)  =  ─────────────        ∈ [0, 1]
             Q(m) − Q(1)
```

- `Q(1)` = one-step factorized decode — the **competently decoded** low anchor (E3.1; the naive
  threshold decode makes this anchor fraudulently bad).
- `Q(m)` = one code per step. The expensive reference.
- Both from **the same weights**. K=1 and K=m are decode-time settings, not separate models. No
  parity caveat, no seed confound, no "different training budget."

`R(K)` reads as: **"K steps buys you R(K) of what one-code-per-step buys you."** `R(1) = 0`,
`R(m) = 1` by construction. It never appears on an axis — it exists only to locate K₉₅.

⚠️ **`Q(m)` is our reference, not a ceiling.** An order-agnostic model decoded one code at a time
is generally *worse* than a same-size model trained autoregressively in a fixed order — the
any-order training task is harder, well documented in the diffusion-LM literature. `Q(m)` is
"this model, decoded maximally carefully," not "the best achievable." **E0.6** measures that
penalty against a natively-AR arm and it is reported next to every curve. Figure 1 carries two
ceiling lines: the natively-AR arm, and real-vs-real.

### 1.2 The headline scalar, and its error bar

```
   K₉₅  =  smallest K with R(K) ≥ 0.95          S = m / K₉₅   (the safe speedup)
```

**K₉₅ must be read off the fitted curve (§2.2), never off a raw threshold crossing.** A
saturating curve measured at 3 seeds crosses 0.95 at wildly unstable K — it can bounce between 3
and 8 without the underlying curve moving. Every point on Figure 2 inherits that instability.
Mandatory: fit first, bootstrap over visits **and** seeds, report a CI on K₉₅, and if CIs are
wide, Figure 2's fit is a band and we say so.

Report K₈₀ and K₉₉ alongside so the threshold isn't a free parameter dressed as a finding.

**The paper is four-sided, and every side is publishable.** Nothing here depends on the curve
having a big rise:

| What the curve does | The paper |
|---|---|
| Rises, saturates early (**expected**: retired-backbone φ 0.563 → 0.873 across endpoints) | "Here is the budget and the rule that predicts it — and existing one-shot generators sit below it." |
| **K₉₅ is a small constant regardless of m** | "Two steps suffices for any EHR corpus." The law is flat, the predictive claim evaporates, and the practitioner result is excellent. Figure 2 becomes a flat line with a tight CI — report it as such. |
| Essentially flat in K | "EHR codes are near-conditionally-independent given patient history: one step, full m× speedup, free — and here's the statistic that says when that's safe." |
| Rises all the way to K=m, no knee | "No free parallelism in EHR synthesis — the field's one-shot generators are structurally lossy and the metrics they report conceal it." |

Do not pre-commit the headline. **Do** pre-commit the figures, the metric, and the fits, so the
choice isn't made by looking at what flatters us.

> **MEASURED: outcome #1, "rises, saturates early".** MIMIC-III φ 0.546 → 0.918 with the knee at
> **K₉₅ = 3.74** out of m_max = 39; the same shape on all four corpora. So the headline is *"here
> is the budget and the rule that predicts it — and existing one-shot generators sit below it."*
> The pre-registered fit machinery did its job: the **power law wins on every corpus** (MIMIC-III
> rmse 0.0028 vs 0.021 and 0.020 for the other two forms), and K₉₅ is read off it, never off a
> crossing. Raw crossing on MIMIC-III would have said 4; the fit says 3.74 — close here, but the
> discipline is what makes the per-band numbers in E1.10 trustworthy where they disagree by 4×.

### 1.3 Which Q

**Primary — `Q = φ`,** marginal-controlled co-occurrence fidelity (`tools/cooccur_metrics.py`).
The metric that sees joint structure. On the retired backbone the endpoint gap was 0.563 →
0.873–0.884 against a seed spread of ~0.011 — but that is a **different model**; re-measure
natively (E0.5).

**Secondary — `Q = −NLL`, held-out**, teacher-forced under the identical block schedule.
`R_NLL(K) = (NLL_1 − NLL_K)/(NLL_1 − NLL_m)`. Free (forward passes only), per-visit error bars
over ~10⁵ visits instead of 3 seeds, untouched by the sampler, and normalized so most model-fit
bias cancels.

**Tertiary — downstream utility on a co-occurrence-dependent task** (E2.4). Same formula. **If
`R` has the same shape on all three, the law is about the data, not about our metric.** That
agreement figure is worth more than any single curve, and it is the answer to "φ is your own
metric, so what."

> **MEASURED — and φ needs a protocol change this section did not anticipate.**
>
> **φ must be reported against TWO references.** E0.4 showed that φ scored against the *training*
> split carries a **memorisation channel**: on a null with zero joint structure it climbs
> 0.004 → 0.109 against train and stays flat (−0.014) held-out. Scoring generated data against
> the split the model fit lets extra decoding steps reproduce that split's finite-sample φ noise,
> and counts it as recovered structure. `rk_estimator.py` now emits `*_holdout` columns for every
> arm. The held-out reference is a much smaller sample (~1.3 k visits on MIMIC-III) so it must be
> read against `cooccur_metrics.py`'s `holdout_vs_train` ceiling (0.675), **not against 1.0**.
> Reassuringly, **K₉₅ is nearly identical under both** (3.74 train vs 3.92 held-out): the channel
> moves the level, not the knee.
>
> **The two Q's agree on shape, which is the §1.3 argument working.** On MIMIC-III, K₉₅ ≈ 3.7 on
> φ (train), ≈ 3.9 on φ (held-out), ≈ 7 on −NLL. Same saturating shape, same order of magnitude,
> from a sampler-based metric and a forward-pass-only one. NLL is the better-powered of the two
> (per-visit error bars over 1 306 held-out visits, ±0.031 against a 0.503 range) **and is
> memorisation-free by construction** — it is scored on held-out data. Tertiary Q (E2.4) is still
> owed.

### 1.4 Sample size

φ is measured on generated data and its noise floor depends on cohort size. **Generate a cohort
matched in patient count to the real training split, minimum 10k visits per arm.** Run a
convergence check once (E0.10) at 5k / 10k / 50k visits and report the size at which φ's
bootstrap CI stops shrinking materially; use that size everywhere. Budget it — this is
~30 settings × ~8 K values × 3 seeds of generation.

---

## 2. The scaling law

### 2.1 Dynamic range — the m-ladder, with its confounds separated

With m ≈ 2–12 across four corpora you have ~4 usable K values and 4 points. You cannot fit a law
on that. Three sources of m, **kept visually and statistically distinct** because they are not
interchangeable:

**(a) Primary — visit-length strata. Free, clean, and the backbone of Figure 2.**
m spans ~1–39 *within MIMIC-III diagnoses alone*. Stratifying by visit length varies m while
holding corpus, code type, vocabulary, and conditioning regime fixed. This is the only source of
m with no confound, so it is the primary axis. Same for eICU and MIMIC-IV.

**(b) Secondary — code-type ladder. Raises m, but changes what codes *mean*.**

| Setting | Construction | approx. m | cost |
|---|---|---|---|
| Synthea COVID | as-is | 2.1 | have it |
| eICU | as-is | 4.0 | have it |
| MIMIC-IV, dx | as-is | 10.0 | have it |
| MIMIC-III, dx (3-digit) | as-is | 11.8 | have it |
| MIMIC-III, dx (full ICD-9, no rollup) | drop the rollup | ~15 | trivial |
| MIMIC-IV, dx + proc | union per visit | ~15–20 | ~1 d preprocessing |
| MIMIC-IV, dx + proc + meds | union per visit | ~30–60 | ~1 d preprocessing |
| Sub-vocabulary bands | frequency deciles / ICD chapters, eval-time | 2–10 | **free** |
| V-ladder `data/mimic_v{32,128,512,2048}` | built, 0 runs | varies | free-ish |
| Non-EHR set corpus (MovieLens / Instacart baskets) | new loader | 5–40 | ~1 d |

⚠️ **Meds co-occur with diagnoses causally** — a drug is prescribed *because* of a code — so
adding meds changes joint structure in kind, not only in amount. Plot these with a distinct
marker and check whether they sit on the (a)-fitted line. If they don't, that is a finding about
code semantics, not a failure of the law.

**(c) Separate regime — patient-level union.** All of a patient's codes as one set, m ≈ 40–80.
⚠️ **There is no history left to condition on**, so this measures *unconditional* dependence
while every other row measures conditional. **Fit it separately**, or include a conditioning
indicator in the regression. Do not silently pool it — that conflates two different quantities
and is exactly the kind of thing that gets caught.

Together: **m ≈ 2 → 80, ~30 settings**, with provenance visible on every point.

### 2.2 Functional form — pre-registered, three candidates

| Form | Reading if it wins |
|---|---|
| `R(K) = 1 − (1 − (K−1)/(m−1))^β` | dependence spread uniformly over code pairs; steps buy coverage |
| `R(K) = 1 − c·K^(−α)` | power law; report α with CIs |
| `R(K) = 1 − exp(−K/κ)` | dependence concentrated in a few strong blocks; saturates fast |

Report all three with held-out error, not just the winner. **K₉₅ is read off the winning fit.**

**Collapse gate.** After rescaling K by a per-setting scale (m, κ, or m·D — chosen by the fit,
then frozen), the ~30 curves should lie within a stated band of one master curve. Report the
band. No collapse ⇒ report the residual against corpus properties; still a finding, just smaller.

### 2.3 The predictive claim

**Fit `K₉₅ = g(m, D)` across the ~30 settings; report leave-one-*corpus*-out error.** Holding out
a whole corpus, not a point, is what makes it transfer rather than interpolation.

⚠️ **`D` is on probation and §0's rule must not promise it.** Our own prior measurement found
TC_norm orders the corpora *backwards* relative to where the head axis matters (Synthea 0.346 >
eICU 0.165 > MIMIC-IV 0.099 > MIMIC-III 0.082) — which is why the earlier regime map was declared
unidentifiable. The obvious `D` candidates are the ones already known to misbehave.
**Pre-register the fallback: if `D` does not reduce held-out error over `g(m)` alone, the rule is
`K₉₅ = g(m)`, and we say so.** A one-variable rule that works beats a two-variable rule that was
promised. Freeze the choice of `D` (Chow–Liu edge-weight sum, or mean pairwise φ of the real
data) before looking at any K₉₅.

> **MEASURED: `D` fails; the fallback is taken. The rule is `K₉₅ = g(m)`.** The warning above was
> right — the obvious candidates are the ones that misbehave, and both of the two named here do.
> The Chow–Liu edge-weight sum orders the corpora **backwards** relative to K₉₅ (Synthea 3.10,
> eICU 2.64, MIMIC-IV 2.27, MIMIC-III 2.14, against K₉₅ **2.19, 2.33, 3.09, 3.74** — corrected
> per audit A15; this is a **perfect rank inversion, Spearman −1.0**) — it is a proxy
> for 1/m and adds nothing to m. Mean |φ| (0.011, 0.021, 0.019, 0.017) is non-monotone in both m
> and K₉₅. `e17_dependence_stat.py` emits **both** candidates and selects neither: K₉₅ was already
> visible by the time it ran, so picking between them there would have been precisely the post-hoc
> selection this pre-registration exists to prevent. **§0 must promise one statistic, not two.**
> Still owed: leave-one-corpus-out error against the four baselines below.

**Baselines the rule must beat** — without these a reviewer supplies one:

1. `K = m` ("always autoregress") — the trivial rule. Report the step savings.
2. `K = const` — best single constant across all settings. **If this ties, say so**; it is
   outcome #2 in §1.2 and it is a fine result.
3. **ARDM's post-hoc DP schedule** (Hoogeboom et al., ICLR'22) — published, better-informed,
   computed *after* training. A pre-training statistic landing within a step or two of a post-hoc
   optimizer is the result.
4. **Confidence/entropy-adaptive unmasking** — picks K at inference from the model's own
   uncertainty.

### 2.4 Schedule shape may beat schedule length — a first-class axis, not a footnote

If confidence-ordered unmasking at K=2 matches random ordering at K=8, then **"number of steps"
is the wrong x-axis** and the real variable is schedule quality. That threatens Figure 1's
abscissa directly, so it gets its own experiment (E1.11), not a robustness row.

Three orders at every K: **random**, **confidence-ordered** (highest-probability codes first),
**frequency-ordered** (common codes first). Report the exchange rate: *how many random steps does
one confidence-ordered step buy?* If it's large, that is a better finding than the step law and
the paper says so.

### 2.5 Steps vs. size

Iso-quality contours over (code-head parameters × decoding steps) at matched training **tokens**.
Expected: contours nearly vertical below K₉₅ (steps move quality, parameters don't), flat above.
This is the "guidance" the reviewers said was missing, in the visual grammar ICLR readers know.

Sweep **the code head only, at a fixed history encoder**; report both parameter counts per rung
so the cut is auditable. A whole-backbone sweep tests nothing.

---

## 3. The backbone (`paper1/code/`, does not exist yet)

Three parts, ~350 lines, no latent variable:

1. **Visit embedder** — discretized numerics, categoricals, and the code *set* as a
   permutation-invariant bag.
2. **History encoder** — strictly causal transformer over visit vectors.
   `p(visit_t) = p(num,cat | h_t) · p(codes | num,cat, h_t)`. **K touches only the second factor.**
3. **Any-order code head** — given context and a revealed subset R, emits a distribution over the
   V codes. Permutation-invariant in R. Trained with random masking, so **one checkpoint contains
   the whole axis**.

**Per-visit code count `m` is emitted by its own K-independent head.** Two consequences: every K
arm is density-matched by construction (no set-size confound in φ or in the privacy metrics), and
**m is known before any code is drawn**, so the budget rule is applied per visit rather than per
corpus.

**Mandatory specification decisions:**

- **K=1 must be a genuine factorized head.** Bernoulli mode: at K=1 emit V independent per-code
  probabilities — the actual sigmoid multi-hot family. A single categorical sampled top-b
  *without replacement* is a different family, and "K=1 ≡ factorized" would be false.
- **One decode rule across the whole axis.** Each step: current predictive distribution, exclude
  emitted codes, draw the block by Gumbel-top-b. At K=1 with b=m that is the count-matched
  factorized decode; at K=m it is ordinary sequential sampling. This is what removes the 0.118 φ
  decode-nuisance band from the comparison.
- **Decide history-truncation training at E0.1**, not later. Retrofitting costs a full retrain of
  every arm.

**Relationship to paper 2:** shares token layout and preprocessing so corpora are encoded
identically; **separate weights, separate training script, separate results tree.** Never a
shared checkpoint.

---

## 4. Tier 0 — gates (blocking, weeks 1–2) — **COMPLETE**

- [x] **E0.1** Backbone with `order_mode ∈ {random, sorted, confidence}`, `train_K1`, Bernoulli
      K=1 mode. Ships a **measured wall-clock per MIMIC training run** — every schedule below is
      blocked on it.
      → *pass* (unit tests, no training): (a) all-masked loss equals the directly-computed
      factorized loss; (b) the m-step chain-rule sum matches a slow reference implementation to
      float tolerance; (c) `q(·|R)` invariant to permutations of R; (d) K=1 Bernoulli mode's
      sample distribution matches its own likelihood on a toy set. → ~3 d human.
      → **DONE.** `paper1/code/`; `tests/test_e01.py` **10/10** (a–d plus six structural
      invariants). **A MIMIC run is 5–7 min**, not the ≤12 h §8 assumed — eICU 6–13 min,
      MIMIC-IV ~19 min, 11.7 M params, ~41 it/s at batch 64. §8's feasibility question is closed
      with ~100× margin.
      **Model selection is best-held-out-loss, not last step**: MIMIC's validation optimum is at
      ~7 k steps and climbs after, so a fixed budget ships an over-fit checkpoint and makes every
      φ band uninterpretably low at every K (risk 7 arriving silently). Each arm early-stops at
      its own optimum.
      ⚠️ Test (d) also *measures* what it cannot assume: TV(Plackett–Luce top-m, conditional
      Bernoulli) = **0.096**. The count-matched decode realises successive sampling, which is
      close to but not identical with "independent Bernoulli conditioned on |S|=m".
- [x] **E0.2** `tools/rk_estimator.py`: decode at each K, score φ; plus teacher-forced NLL under
      the same block schedule → `results/eval/rk_curve.csv`. → ~2 d.
      → **DONE.** `paper1/tools/rk_estimator.py`. Scores **both** φ references (§1.3) and emits
      `setsize_ks` so E0.7's evidence rides along with every row.
- [x] **E0.3** **Ground-truth self-test.** Chow–Liu tree / Ising source with a computable answer,
      run **through the real block-scoring path at m > 1 with multiple K** — not a shortcut. A
      smooth-but-wrong curve is indistinguishable from success by eye. **Blocks Tier 1.**
      → *pass*: recovers the known curve within 5%.
      → **PASS.** `e03_ground_truth.py`: tree-Ising source, V=12, exact Bayes-optimal head by
      enumeration. **max |R_model − R_exact| = 0.0066** (tol 0.05); the trained model sits
      0.0019 nats/code from Bayes-optimal, so this is not an under-training artefact.
      **Tier 1 unblocked.**
- [x] **E0.4** **Negative control.** `R(K)` on the scrambled-marginals null
      (`tools/scrambled_null.py`): no joint structure ⇒ no advantage to recover ⇒ the denominator
      must vanish into noise. If it doesn't, `R` is measuring set-size or slot artifacts.
      → **PASS on the held-out reference, FAIL on the train reference — and the failure is the
      finding.** φ range on the null: **+0.109 (train ref)** vs **−0.014 (held-out ref, seed SD
      0.005)**. It is *not* set-size (E0.7 is flat: 11.8 codes/visit, KS ≈ 0.03 at every K) and
      not slot artifacts — it is **reproduction of the training split's finite-sample φ noise**,
      a third possibility this plan did not list. Corroborated independently: on Synthea (178
      codes) train and held-out references agree to ~0.007, while MIMIC-III's 6 519-code sparsity
      opens the gap. The held-out NLL range on the null is only **0.031 nats/code** against the
      real corpus's 0.503 — that residual is the **count-conditioning floor** (our head conditions
      on `m`, and conditioning on `m` couples codes even in an independent source), now measured
      rather than assumed.
- [x] **E0.5** **Noise-floor gate.** Measure `Q(m) − Q(1)` natively on MIMIC-III against the seed
      SD. → *pass*: seed SD ≤ ⅕ of the endpoint range, **or** the range is provably below the
      metric's noise floor, in which case report flatness with a CI (outcome #3, §1.2). The
      retired VAE's ~0.31 φ over ~0.011 spread is a **different model** and cannot be assumed.
      → **PASS with a large margin.** Endpoint range **0.371** (φ 0.546 → 0.918), max endpoint
      seed SD **0.0217** → **range/SD = 17.1** against a required 5.
- [x] **E0.6** **Axis identity.** K=1 must land in the band of a natively factorized arm
      (`train_K1`), K=m in the band of a natively-AR arm (`order_mode=sorted`). → 2 runs.
      *fail* ⇒ disclose that K is confounded with the training objective; "one axis" weakens to
      "one family."
      → **PASS, both halves.** K=1 gap **0.72 SD** (sweep Bernoulli 0.584 vs natively factorized
      0.562); K=m gap **1.55 SD** (sweep 0.9175 vs natively-AR 0.9079). **K is one axis, not one
      family.**
      ⚠️ **§1.1's predicted any-order penalty is absent — it is slightly reversed.**
      `native_AR_penalty_phi = −0.0096`: the order-agnostic model decoded one code at a time is
      *marginally better* on φ than a same-size natively-AR arm, not worse. Report the sign
      measured, not the sign assumed. (The AR arm does reach a much lower training loss —
      4.09 vs 5.75 nats/code — because a fixed-order objective is an easier task; the two losses
      are not comparable.)
      ⚠️ The band must be the seed SD **at the K being compared** (0.030 at K=1, 0.0062 at K=m).
      Judging K=1 against the K=m SD held it to a band the measurement never had.
- [x] **E0.7** **Density-match verification.** The count head is K-independent *by design* — verify
      it empirically. Measure the codes-per-visit distribution at every K and confirm identity
      (KS test, and report the max deviation). One line of code; the entire φ comparison and both
      privacy metrics depend on it, and it fails silently if it fails at all.
      → **PASS.** Max KS across K = **0.0082** (p ≥ 0.10 everywhere); codes/visit 11.46–11.55;
      **0 % empty visits at every K**. Generation uses two RNG streams so changing K cannot shift
      the structural draws through RNG alignment; residual movement is real history feedback,
      which is what the KS test is for.
- [x] **E0.8** **Cross-visit invariance control.** K touches only within-visit codes, so
      **cross-visit statistics must be K-invariant**: visit-count distribution, inter-visit gap
      distribution, code-recurrence rate. Report them at K ∈ {1, K₉₅, m}. Movement here means the
      sweep is perturbing something it shouldn't and every downstream number is suspect.
      → **PASS.** Max KS on visit counts across K = **0.0053**; code-recurrence spread 0.0096;
      inter-visit gap (Δage) KS ≤ 0.017.
      ⚠️ **Separately, a real fidelity gap the invariance check surfaces:** code recurrence is
      **0.045–0.055 synthetic vs 0.189 real**, a 3.4× under-generation. It is K-invariant, so no
      K result is threatened — but **E2.6 must own it**.
- [x] **E0.9** **Absolute generation cost — decides whether the efficiency framing survives.**
      Measured wall-clock (not FLOPs) to generate a fixed cohort — say 10k patients — at K ∈
      {1, K₉₅, m}, one GPU, reported in seconds. **Pre-registered decision: if the K=1 → K=m span
      is under ~2 minutes for a full cohort, demote `S` from headline to a sentence** and lead
      entirely on fidelity/comorbidity/privacy. Nobody optimizes a one-time offline 12-minute job.
      Also record FLOPs/latency per arm and **state ourselves** that our AR decode has no KV
      cache, so its cost overstates a competent AR implementation.
      → **MEASURED; THE DEMOTION IS TRIGGERED.** 10k patients: **4.2 s (K=1), 7.4 s (K=4),
      44.7 s (K=39)** → span **40.5 s**, far under the 2-min threshold. `S` becomes a sentence
      and the paper leads on fidelity / comorbidity / privacy. The no-KV-cache caveat is recorded
      in the gate JSON and must appear in the text.
- [x] **E0.10** **Cohort-size convergence** (§1.4): φ bootstrap CI at 5k / 10k / 50k synthetic
      visits; freeze the size used everywhere.
      → **MEASURED — and φ has NOT converged by 50 k visits.** CI width 0.0159 / 0.0161 / 0.0029;
      φ itself 0.703 → 0.791 → 0.899. Convergence needs the CI to stop shrinking **and** the point
      estimate to stop moving; a flat CI while φ climbs means both sizes are equally under-powered,
      not converged. **Protocol therefore stays at §1.4's rule — match the real training split's
      patient count (~44 k visits on MIMIC-III) — and every φ in the paper is a same-size
      comparison, never a cross-size one.**

---

## 5. Tier 1 — the map and the law (weeks 2–4)

- [x] **E1.0** **Place the field on the axis — no GPU, do it first.** Re-score the baseline
      outputs already on disk (`results/{halo,promptehr,tabsyn,ddpm,tvae,timegan,fflows}`) on φ and
      prevalence Pearson via `cooccur_metrics.py::discover_runs`, and plot each as a point on
      Figure 1 at its own K. This is what turns the paper from a tuning curve into a map of the
      field, and it is the direct answer to "one architecture."
      ⚠️ **Honesty constraint:** these are other models with other training budgets, so they are
      **placed as points, not compared as controlled arms.** State the parity caveat in the
      caption. The controlled comparison is our single-checkpoint sweep; the points show where the
      field sits relative to it.
      → **DONE for what exists** (`e10_place_field.py`, `e10_field_placed_{mimic,synthea}.csv`).
      MIMIC-III: **K=m** n=32, φ 0.399–0.912; **K=1** n=12, φ 0.417–0.660; **controls** φ −0.002
      to 0.137 at prevalence 0.993–0.998 — the §0 premise, straight off disk. Each row carries a
      `placement_caveat` column so a caption cannot lose it.
      🛑 **BLOCKER — this item's premise is false for 5 of the 7 named models.** `tabsyn`, `ddpm`,
      `tvae`, `timegan`, `fflows` are all `"multicat": False` with `"excludes": ["mimic",
      "synthea_covid_10k"]` in `src/run_benchmark.py`: they structurally cannot consume the
      multi-categorical code column and **have no EHR outputs on disk at all**. PromptEHR's MIMIC
      output is degenerate (0.22 codes/visit, 84 % empty) and is excluded on emission density.
      So the realisable map is HALO + the retired backbone's two regimes + the nulls.
      **Placing the other five requires a multi-hot adapter and training them — a real GPU
      commitment, not a re-score. Decide before leaning on E1.0 for the "one architecture"
      rebuttal (§11 uabk).**
- [x] **E1.1** Train MIMIC-III, 3 seeds. → wall-clock **TBD from E0.1**.
      → **DONE.** 3 seeds, 5.2–7.1 min each. `results/anyorder/mimic/random_s{0,1,2}`.
- [x] **E1.2** Train Synthea + eICU + MIMIC-IV, 2 seeds each. **MIMIC-IV is required.**
      → **DONE**, all three, 2 seeds each. Matched **gradient-step** budget (56 k at batch 64,
      the protocol `PER_DATASET_ITERS` already uses) with early stopping, so corpus size is not
      confounded with optimisation budget. Curves: Synthea φ 0.852→0.980, eICU 0.623→0.977,
      MIMIC-IV 0.742→0.968; prevalence flat on all three.
- [x] **E1.3** **m-ladder** (§2.1): (a) visit-length strata — free, primary; (b) code-type ladder
      — 4 settings × 1–2 seeds; (c) patient-level union — fitted separately.
      → **(a) DONE and it is the backbone of Figure 2 as predicted** (`e13_strata.py
      --mode visit-length`). **28 points** across all four corpora, m 1.1 → 30.2. Free: one cohort
      per K is generated once and scored many ways, and a visit of length m in the "K" cohort was
      decoded at `min(K, m)` steps, so no band ever reports a point at K > its own m.
      MIMIC-III K₉₅ 1.07 → 9.05; eICU 1.49 → 8.31; MIMIC-IV 2.05 → 5.10 — all **increasing**.
      ⚠️ **CORRECTED (audit A5): they are not all *monotone*.** eICU and MIMIC-IV are monotone;
      **MIMIC-III is not** — 1.07 → 2.90 → **6.25** → 4.32 → 4.23 → 4.62 → 6.46 → 9.05, with the
      m=5–6 stratum an outlier at 6.25 against ~3 for its neighbours (two violations). Synthea is
      also non-monotone, which is consistent with its ladder being uninformative. Say
      "increasing on all three informative corpora, monotone on two of them."
      ⚠️ Synthea's ladder is **not** informative (K₉₅ ≈ 2.5–3.4 regardless of m): with a 178-code
      vocabulary its within-corpus strata are too sparse. Do not read it as evidence of flatness.
      **(b) DONE** — `mimic_roll3` (ICD-9 rolled to the category level, V 6 519 → 1 210):
      m 10.97, K₉₅ **3.88** against a predicted 3.86. Sits on the line: changing what codes *mean*
      does not move the budget once m is held. ⚠️ The other two rungs this plan lists
      (MIMIC-IV dx+proc, dx+proc+meds) are **blocked** — only diagnoses are on disk; procedures
      and medications need the credentialed PhysioNet release. They are the rungs that would most
      extend Figure 2's x-axis, so this is the costliest remaining data gap.
      **(c) DONE and fitted separately** — `mimic_union` (every code a patient ever received, as
      one set): m 13.90, K₉₅ **5.29** against a predicted 4.26, i.e. **above** the line, exactly
      as §2.1 predicts for a regime with no history to condition on. Never pooled into the fit.
- [x] **E1.4** **Sub-vocabulary + V-ladder, eval-only**: ≥6 code subsets per corpus plus
      `data/mimic_v{32,128,512,2048}`. Extra (m, D, K₉₅) points for **zero training runs**.
      → **DONE — with two corrections to this item.** (i) It is **not** eval-only: the four
      `mimic_v*` rungs are separate datasets and each needed its own training run (~6 min).
      (ii) It is **not** a V-isolation: truncating the vocabulary removes codes from visits, so
      **m falls with V** (11.82 → 3.68) and `run_benchmark.py`'s "isolates V" comment is wrong.
      What the ladder does test is whether V leaves a residue once m is accounted for, and **it
      does not** — all four rungs sit on the `g(m)` line across a **200× span in V**:

      | V | 32 | 128 | 512 | 2048 | 6519 |
      |---|---|---|---|---|---|
      | m | 3.68 | 6.44 | 9.47 | 11.41 | 11.82 |
      | K₉₅ | 1.94 | 2.68 | 3.40 | 3.84 | 3.69 |
      | law predicts | 2.42 | 3.09 | 3.63 | 3.93 | 3.99 |

      The sub-vocabulary half is covered by E1.10's frequency bands.
- [x] **E1.5** **K grid, per stratum, `K ≤ m`.** Within stratum m, sweep `{1, 2, 3, 4, 6, 8, …, m}`
      truncated at m, denser at small K where the curvature is. *A grid with K > m is undefined and
      is the first thing a careful referee notices.*
      → **DONE**, enforced in code: `_schedule.k_grid()` and `block_sizes()` clamp `K ≤ m`, and
      `test_e01.py::test_schedule_never_exceeds_m` asserts it for every (m, K) pair. Grid used:
      `{1..8, 16, 32, m}` truncated at m.
- [x] **E1.6** Fit the three forms (§2.2); collapse figure with its band; **K₉₅ read off the fit
      with bootstrap CIs**.
      → **Fits DONE**, all three forms reported per curve with held-out rmse; **K₉₅ is always read
      off the winning fit**, never off a raw crossing. The **power law wins everywhere** — on
      MIMIC-III rmse 0.0028 against 0.021 (coverage) and 0.020 (exponential).
      **Collapse gate DONE** (`e16_e17_law.py` → `paper1/images/fig_collapse.pdf`). Bands:
      **K unscaled ±0.092**, K/K₉₅ ±0.132, **K/m ±0.953**. The K/m failure is the informative
      one — K₉₅ is *not* a fixed fraction of m, corroborating the sub-linear exponent from an
      independent direction. Frozen scale: raw K.
- [x] **E1.7** Fit `K₉₅ = g(m, D)`; leave-one-corpus-out error against all four baselines (§2.3);
      **report the `g(m)`-only fallback alongside**, and adopt it if `D` doesn't earn its place.
      → **`D` FAILS ITS PROBATION; the pre-registered fallback is taken** (`e17_dependence_stat.py`).
      The Chow–Liu edge-weight sum orders the corpora **backwards** against K₉₅ (Synthea D=3.10 /
      K₉₅=2.19 → MIMIC-III D=2.14 / K₉₅=3.74) — it is essentially a proxy for 1/m and carries no
      information beyond m. Mean |φ| (0.011, 0.021, 0.019, 0.017) is non-monotone in both m and
      K₉₅. **Both candidates are reported and neither was selected after seeing K₉₅** — choosing
      here would be exactly the post-hoc selection the pre-registration exists to prevent.
      **The rule is `K₉₅ = g(m)` and §0 must not promise two statistics.**
      **LOCO DONE and the rule wins:** g(m) 0.357 rmse(log) < g(m,D) 0.406 < K=const 0.456 <
      K=m 0.989 (median ratio 2.47 — always-autoregress overspends 2.5×). So the fallback is now
      justified by **held-out prediction error**, not merely by `D`'s backwards ordering.
      **Still owed: baselines 3 and 4** (ARDM's DP schedule; confidence/entropy-adaptive
      unmasking). Both pick K at/after inference while this rule picks it from corpus statistics
      *before* training, so a like-for-like test needs them re-implemented.
- [x] **E1.8** **Non-EHR set corpus** (MovieLens or Instacart baskets). 1–2 runs. The cheapest
      answer to "one architecture, one domain."
      → 🛑 **DONE — and the answer is NO: the law does not transfer off EHR data.** MovieLens
      ml-25m, 40 k users cut into sessions by a 1-day gap (m 19.98, V 17 061, 115 k sessions).
      φ climbs 0.394 → 0.987 and **never saturates**: K₉₅ = **21.75** against a predicted 5.00,
      and the winning form is *exponential*, not power. That is §1.2 **outcome #4** ("rises all
      the way to K=m, no knee") on a corpus that is formally the same object as an EHR one —
      sequences of unordered sets over a large vocabulary — with none of the clinical semantics.
      **The early knee is a property of EHR code data, not of set-valued data.** Give the law an
      explicit domain of validity (§2.2); burying this is the most catchable thing in the paper.
      ⚠️ Sessions are capped at 40 items. Un-capped they reach **5 942** movies, two orders of
      magnitude past any EHR visit, which would size the count head off that tail alone.
- [x] **E1.9** History-window sweep: `R(K)` and `Q(1)` at w ∈ {0, 1, 2, all} previous visits.
      Answers "your result only holds because your context is weak" with a measurement.
      → **DONE on TWO corpora; the objection does not land.** Q(1) spread across all four windows
      is **0.033** (MIMIC-III) / **0.032** (MIMIC-IV); K₉₅ spread **0.10** / **0.07** — against a
      K effect of 0.20–0.39 on φ. Unlimited history buys 0.027 nats/code where decoding steps buy
      0.503.
      ⚠️ **MIMIC-III alone cannot answer this**: only 18.8 % of its patients have >1 visit, so
      81 % of the corpus has no history to window at any w. MIMIC-IV (41.4 % multi-visit) was
      added for that reason and agrees. Report both or the result is vacuous.
      ⚠️ Q(1) is slightly *higher* at w=0 than at w=all on both corpora (0.556 vs 0.523; 0.774 vs
      0.742) — more context very slightly *hurts* the factorized anchor. Do not call it monotone.
- [x] **E1.10** **K₉₅ by code frequency band — the tail is the point.** Eval-only. Partition the
      vocabulary by occurrence frequency (deciles, or the `pct` bands in
      `scripts/run_long_tailed_eval.py`), restrict `cooccur_metrics.py`'s `code_index` per band,
      read off K₉₅ per band.
      **Hypothesis:** rare codes carry more joint structure per occurrence — a rare disease drags
      its characteristic complications with it — so the tail needs more steps. If so the rule
      becomes **"set K from the tail you care about,"** which is the regime synthetic EHR is used
      for (rare-disease cohort augmentation) → **Figure 5**.
      **Estimator hygiene, mandatory:** minimum-occurrence floor per band, bootstrap CIs, report
      each band's occurrence count next to its K₉₅, and use `phi_gain_over_selfscramble` rather
      than raw φ — `cooccur_metrics.py`'s own docstring warns raw φ is not comparable across
      differing set-size distributions, and within-band effective set size varies by band.
      **Bonus:** each band yields another `(m_band, D_band, K₉₅_band)` point, so this also tests
      whether the law holds **within** a corpus, not just across corpora — a much stronger test
      than four cross-corpus points, at zero cost.
      → **DONE on MIMIC-III and MIMIC-IV, and the hypothesis holds** (`e13_strata.py
      --mode freq-band`, `make_fig5_tail.py` → **Figure 5**). All the mandated hygiene is in:
      minimum-occurrence floor, occurrence count annotated on every point, and K₉₅ read off
      `phi_gain_over_selfscramble` rather than raw φ.

      | band | MIMIC-III K₉₅ | MIMIC-IV K₉₅ | occurrences (III / IV) |
      |---|---|---|---|
      | 0 most common | **4.25** | **3.88** | 367 k / 2 319 k |
      | 1 | 10.90 | 5.49 | 70 k / 288 k |
      | 2 | 9.47 | 14.58 | 36 k / 119 k |
      | 3 | 7.91 | 6.29 | 22 k / 63 k |
      | 4 rarest | 8.52 | 6.19 | 14 k / 36 k |

      Rare codes need **~2–3× the budget** of common ones → **"set K from the tail you care about,
      not from the mean."** The estimator choice matters: on MIMIC-III's rarest band raw φ gives
      K₉₅ = 37.9 against the gain-based 8.52, and the disagreement is the noise warning.
      🛑 **The "bonus" does NOT work as written.** These points trend **opposite** to the
      visit-length ladder in m — a rarer band has *smaller* m_band but *larger* K₉₅. A vocabulary
      restriction is not a visit restriction, so the two cannot share Figure 2's x-axis without
      manufacturing a contradiction. **They are excluded from the law's fit and given Figure 5.**
- [x] **E1.11** **Schedule shape** (§2.4, first-class): random vs confidence-ordered vs
      frequency-ordered at every K. Report the exchange rate — how many random steps one
      confidence-ordered step is worth. **If shape dominates length, that supersedes the step law
      and the paper leads with it.** Eval-only on trained checkpoints.
      → **DONE on all four corpora. Shape does NOT dominate length — the step law stands.**

      | corpus | length effect | shape effect | shape / length | exchange rate |
      |---|---|---|---|---|
      | Synthea | 0.222 | 0.018 | 7.9 % | 4.0× |
      | eICU | 0.536 | 0.016 | 2.9 % | 8.9× |
      | MIMIC-IV | 0.591 | 0.042 | 7.0 % | 5.9× |
      | MIMIC-III | 0.503 | 0.073 | 14.5 % | 7.2× |

      (nats/code; length = random K=1→m; shape = random→confidence at K=m.) Shape moves quality
      **3–15 %** of what length does, so §2.4's threat to Figure 1's abscissa is **retired** and
      risk 2 with it. But the *efficiency* gain is large: confidence-ordered reveal reaches
      random's K=m quality at **K ≈ 4.5–8.2**, a **4–9× exchange rate** — a first-class secondary
      result.
      ⚠️ **Two caveats that must ship with it.** (i) The teacher-forced `confidence` order ranks
      the *true* codes by model probability, so it presupposes knowing the code set: it is an
      **upper bound** on a realisable confidence sampler, not a deliverable speedup. (ii)
      `frequency` is a **teacher-forced reveal order only** — as a sampler it ignores the model
      entirely and emits the same visit every time (measured: prevalence 0.853, φ −0.06). The
      generation path now refuses it; E1.11 lives on the held-out NLL, where all three orders are
      well defined because the true set is known.

---

## 6. Tier 2 — what makes it more than a curve (weeks 4–5)

- [x] **E2.1** *(**DONE**: steps buy **8.3×** what width buys — K=1→4 gives +0.319 φ, a 4× wider
      code head at fixed K=4 gives +0.039. Code-head params 1.40M/3.00M/6.80M. A 4.9×-larger head
      at K=1 (0.546) loses to the smallest head at K=4 (0.863): contours vertical below K₉₅.
      → `paper1/images/fig_e21_steps_vs_size.pdf`)*  **Steps vs. size** (§2.5): code-head width ladder × K, matched tokens, 3 widths ×
      2 seeds → iso-quality contours. Parameter counts per rung.
- [x] **E2.2** *(**DONE — the strongest result in the paper.** K swept on the published HALO
      checkpoint, its own weights and sampler, changed only in how many vocabulary positions it
      commits per head call: φ 0.799 → **0.036** as K falls 425 → 2, while prevalence Pearson only
      moves 0.989 → 0.920. Free practical result: **HALO's sampler uses 425 head calls/visit; 103
      gives identical φ at a measured 3.7× speedup.** ⚠️ HALO is autoregressive over **vocabulary
      positions**, not over the m codes — its step count scales with V, so E1.0's "one code per
      step" justification is wrong and must be fixed.)*  **External models, scored natively — eval-only.** The measurement is forward passes,
      so run the *K sweep itself* on models we didn't train: HALO at the K=m end, one off-the-shelf
      masked/any-order model across the axis. Distinct from E1.0 (which only places existing
      outputs as points): here we sweep K on someone else's weights. Converts "one backbone" into
      "a protocol applied to several models."
- [x] **E2.3** *(**DONE**: recall lift over a frequency-prior floor on held-out visits —
      1.31× at ρ=0.25, 1.47× at ρ=0.50, **1.82× at ρ=0.75**. ⚠️ Recall is flat-to-decreasing in K,
      so the value is arbitrary-subset conditioning, NOT the step budget.)*  **Infilling — the capability AR structurally cannot provide.** Condition on a
      partial code set and complete the visit; condition on a target code and generate a cohort.
      Measure completion fidelity. Turns "why not always autoregress?" from a defensive paragraph
      into a positive result, and it is the top-3 practical use case (rare-disease cohort
      augmentation).
- [x] **E2.4** *(**DONE** → **Figure 3**. On ~20 established Elixhauser/Charlson pairs: named-pair φ
      0.670 → 0.913 → 0.924 at K=1/4/39 while group prevalence moves only 0.976 → 0.990;
      association-rule recall 0.767 → 0.980. Same knee at K≈4 on standard clinical groupings, so
      the finding is not an artifact of φ.)*  **Downstream utility that requires code combinations** — the answer to "φ is your
      own metric."
      - Aggregate: train on synthetic data from K ∈ {1, K₉₅, m}, evaluate on comorbidity-index
        recovery, association-rule recall, multi-label code prediction.
      - **Figure 3 — named pairs.** ~20 established Elixhauser/Charlson associations
        (diabetes↔nephropathy, CHF↔renal failure, …): their φ at each K, next to their prevalence
        at each K. The collapse of real comorbidities under a perfect prevalence score is the
        single most persuasive object available to a health audience.
- [x] **E2.5** *(**DONE** → **Figure 4**. `aa_es − aa_ts` flat (0.0020 → 0.0017); rare-combination
      copy rate doubles 0.0023 → 0.0047 but stays **below the held-out real-data null of 0.0069 at
      every K** — synthetic visits reproduce unique training code sets LESS often than real
      held-out visits do. Joint structure is essentially free; report the trend against the null,
      not as a null result. NN pools capped at 6000 visits identically across arms.)*  **Privacy across K — does preserving joint structure cost privacy?** Eval-only on
      cohorts already generated; `src/eval.py` computes all of it (`calc_nnaar`,
      `calc_membership_inference`, `compute_discriminator_privacy`; `label_col=None` for the
      label-free path).
      **Why it matters here:** identifiability in EHRs runs through *combinations*, not single
      codes — an unusual set of otherwise-common codes is a quasi-identifier, the basis of
      k-anonymity in health data. A generator faithfully reproducing within-visit joint structure
      is by construction reproducing rare combinations. So K may be a **fidelity–privacy dial**.
      **Report per K:**
      - `nnaar` **and `aa_es`, `aa_ts` separately** — if both move together the data is getting
        closer to the *distribution*; if the gap opens it is getting closer to the *training set*.
        Aggregate nnaar cannot tell those apart.
      - MIA F1 / precision / recall.
      - **Rare-combination copy rate** (~20 lines of pandas): fraction of synthetic visits whose
        exact code set appears **exactly once** in training, with the held-out split as the null.
        "N synthetic visits reproduce a unique training patient's exact diagnosis set."
      **Confound discharged by construction:** these metrics are strongly set-size sensitive — the
      decode fix moved nnaar 0.304 → 0.002 on identical weights purely by fixing empty visits.
      E0.7 verifies all K arms share one count distribution, so size cannot drive a trend. Say so;
      it is why this comparison is trustworthy where cross-model privacy comparisons are not.
      → **Figure 4.**
      | Outcome | What we report |
      |---|---|
      | φ rises, `aa_es − aa_ts` flat, copy rate flat | **Joint structure is free.** Fidelity at no privacy cost. |
      | Both rise together | **The step budget is a privacy dial.** Report the frontier; K₉₅ as the operating point. |
      | Both rise and saturate at the same K | A *joint* knee — the most useful figure in the paper for a deployment decision. |
- [x] **E2.6** *(**DONE**: K-invariance re-confirmed independently — largest movement across K over
      every cross-visit statistic is **0.010**. But three real LEVEL gaps: code recurrence
      0.189 real vs **0.054** synthetic, chronic persistence 0.368 vs **0.119**, inter-visit gap
      (Δage) KS **0.32**. K-invariant, so no K result is threatened — but the paper owes these.)*  **Temporal plausibility — this is a longitudinal EHR paper and currently nothing
      checks the sequence.** Visit-count distribution, inter-visit gap distribution, code-onset
      ordering, chronic-code persistence, readmission rate — synthetic vs real, at K ∈ {1, K₉₅, m}.
      Doubles as the reporting surface for E0.8's invariance control.
- [x] **E2.7** *(**DONE and clean**: age KS 0.021–0.025, GENDER L1 0.074–0.081, EXPIRE_FLAG L1
      0.116–0.120, all K-invariant as the factorisation requires.)*  **Numerics and categoricals.** Half the model (`p(num,cat | h_t)`) is currently
      unevaluated. If the generated labs and vitals are garbage the synthetic EHR is useless at any
      K. One table: KS / Shape Score per continuous field, categorical marginals, and confirmation
      that all of it is K-invariant (K touches only the code factor).

---

## 7. Tier 3 — write-ups and debt (no GPU, blocking for submission)

- [ ] **E3.1** **The decode-rule finding**, as methods hygiene licensing the low anchor — not as a
      headline. Threshold decode MAP-decodes to ∅ at V=6,558 / m=11.82 (per-code rate 0.0018) →
      72–100% empty visits; rank decode repairs the *same* checkpoint (MLE 0.636→0.783, Pearson
      0.591→0.989, nnaar 0.304→0.002). This is what makes `Q(1)` a competent anchor rather than a
      broken one.
- [ ] **E3.2** **The evaluation-validity result — already measured; it leads the paper (§0).** The
      scrambled null scores prevalence Pearson 0.998 (above HALO's 0.991) and 92.5% of the TSTR
      ceiling, at φ = 0.137. Write it up as the premise, with the comorbidity translation.
- [ ] **E3.3** **Concede the axis in our own voice.** K=1 ≡ factorized, K=m ≡ AR, quality rises
      between — parallelized ARDM / block diffusion, **not our contribution**. Ours is the map, the
      law, the prediction, the cross-model measurement. Also pre-empt the **continuous-denoising-
      steps confusion** (§0) in the same paragraph.
- [ ] **E3.4** **Priority pass on the instrument** (½ day, before the intro is drafted). φ is
      recognizably in the pairwise-correlation-difference family, and medGAN's *dimension-wise
      probability vs. dimension-wise prediction* split is from 2017. Cite them; frame φ as a
      marginal-controlled refinement, not an invention.
- [ ] **E3.5** Regenerate every table from CSV; close the fabricated-cell debt in
      `traceability_audit.md` §9 (recover from git, §10). **No cell ships without a CSV row.**
- [ ] **E3.6** "Changes from the previous submission": withdrawn claims + the backbone change, two
      sentences.
- [ ] **E3.7** 🛑 **REOPENED by the audit (A16).** The "zero cited keys unresolved" claim was
      false. `new_refs.bib` *was* restored and 11 entries *did* merge — but `example_paper.bib`
      holds **37** entries, not the 55 claimed, and the tex cited **31 keys of which 25 were
      missing** (`theodorou2023synthesize`, `johnson2016mimic`, `kotelnikov2023tabddpm`,
      `zhang2023mixed`, `karras2022elucidating`, …). It would not have compiled clean.
      → The rewritten `example_paper.tex` (2026-08-09) ships with the entries it needs added.
      **Verify with a real `pdflatex`+`bibtex` run before submission** — that is the only thing
      that closes this item.

---

## 8. Schedule and kill criterion

**Assumed target: ICLR 2027, ~late September 2026 — confirm the exact date before committing.**
~7 weeks from today.

| Week | Work | Gate |
|---|---|---|
| 1 | E0.1–E0.2, **E1.0** (no GPU, do it while the backbone is being written) | code passes E0.1 a–d; the field is on the axis |
| 2 | E0.3–E0.10 + E1.1 | **E0.5 noise floor** and **E0.9 absolute cost** — these decide the framing |
| 3–4 | E1.2–E1.5, E1.10–E1.11 | curves in hand; collapse visible or not |
| 5 | E1.6–E1.9, E2.1–E2.7 | law fit, held-out prediction, comorbidity + privacy + temporal |
| 6–7 | Figures, tables from CSV, writing, E3.x | no cell without a CSV row |

Hardware: **8× RTX A6000 (48 GB), GPU 2 occupied by another user** (`optuna_.py`, 63 d) — plan on
**7 usable**. ~22 training runs. Feasible if a MIMIC run is ≤12 h; **unknown until E0.1.**

> **MEASURED — the schedule was built on a ~100× pessimistic assumption.** A MIMIC run is
> **5–7 minutes**, not ≤12 h (eICU 6–13 min, MIMIC-IV ~19 min). Weeks 1–2 of this table were
> executed in one session, and **training is no longer the bottleneck — φ scoring is** (CPU-bound
> `evaluate()` with self-scramble and Jaccard; the MIMIC-IV m-ladder took 149 min, almost all of
> it scoring). Re-plan the remaining weeks around eval throughput, not GPU hours.
> `paper1/scripts/gpu_queue.py` dispatches a JSONL job list across free GPUs and auto-excludes
> GPU 2 by reading `nvidia-smi`, so no schedule needs to hard-code the constraint.

### Kill criterion — end of week 2, in writing

A flat curve is **not** a kill (§1.2, outcome #3). What kills the project is a curve we cannot
*trust*:

1. **E0.3 fails** — the estimator doesn't recover the known answer through the real block-scoring
   path. A smooth, plausible, wrong curve looks exactly like success.
2. **E0.6 fails badly** — endpoints don't match natively-trained arms, so K is confounded with the
   training objective and the x-axis doesn't mean what we say.
3. **E0.7 fails** — count distributions differ across K, so φ and the privacy metrics are
   measuring set-size calibration.
4. **Seed noise swamps the range** (E0.5) — neither the rise nor the flatness is measurable.

**Fallback paper, fully measured today, zero GPU:** the evaluation-validity + decoding-competence
paper. The field's metric suite awards 0.998 prevalence Pearson and 92.5% of the TSTR ceiling to
data whose joint structure has been destroyed; and the standard factorized baseline is decoded in
a way that makes it look far worse than it is. Both are about the *field's protocol* rather than
our architecture, so they survive every objection about one backbone or one corpus. Smaller. Real.
Submittable in two weeks.

---

## 9. Literature

Already in `revision_notes/new_refs.bib` (recover from git): SynTEG, DoppelGANger, Diffusion-TS,
LDM, REPA, Med-BERT, D3PM, SEDD, MDLM, LLaDA, HALO, PromptEHR, TabSyn. **None of the load-bearing
citations below are in any `.bib` on disk.**

**A. Concede the axis (mandatory, E3.3).** ARDM (Hoogeboom et al., ICLR'22) — order-agnostic
ARDMs, *parallelized* ARDMs at K < m steps, and a DP schedule minimizing the cost; BD3-LM
(Arriola et al., ICLR'25) — block diffusion interpolating AR ↔ diffusion by block size, our axis
reparameterized; NADE/DeepNADE (Uria et al.); XLNet; MD4/GenMD4 (Shi et al. 2024); RADD (Ou et
al., ICLR'25) — absorbing diffusion's objective reduces to an any-order AR likelihood, the closest
published statement to our endpoint identity; σ-GPT (Pannatier et al. 2024).

**B. Competing ways to pick K (mandatory, §2.3).** ARDM's DP schedule; entropy/confidence-ordered
unmasking; path-planning-style schedule selection; remasking correctors. Non-diffusion lineage:
blockwise parallel decoding (Stern et al. 2018), speculative decoding (Leviathan et al. 2023),
multi-token prediction (Gloeckle et al. 2024). Discrete flow matching (Campbell et al. 2024; Gat
et al. 2024), where K reappears as integration steps. *Verify exact venues on 2024–25 items.*

**C. The instrument's priority (mandatory, E3.4).** medGAN (Choi et al. 2017) — dimension-wise
probability vs. dimension-wise prediction, the marginal-vs-joint split, from 2017. Pairwise
Correlation Difference. Yan et al. (2022, *Nature Communications*) — a multifaceted benchmark for
synthetic EHR data, the field's own statement that marginal metrics pass while joint structure
fails. synthcity (Qian et al. 2023) / SDMetrics.

**D. EHR synthesis lineage still absent.** medGAN, EVA (Biswal et al. 2021), CorGAN / EMR-WGAN,
EHRDiff, Hernandez et al. (2022) survey. One AR-over-codes anchor beyond Med-BERT (BEHRT,
CEHR-BERT, or ETHOS).

**E. Continuous-diffusion step counts, cited *to distinguish*, not to align** (§0): TabDDPM,
TabSyn, EHRDiff sampling-step ablations. One sentence explaining why their K and ours are
different objects.

**F. Sets.** Vinyals et al., *Order Matters* — the canonical citation for "AR imposes an order on
an unordered set." Deep Sets (Zaheer et al.), Set Transformer.

**G. Dropped with the theory.** Watanabe/multi-information, β-TCVAE, the M-projection argument,
the NAT total-correlation lineage. Keep **Chow–Liu (1968)** only, as the citation for `D`.

---

## 10. Repo state — fix before week 1 — **RESOLVED except the tex**

- [x] **`paper1/revision_notes/` is deleted in the working tree** (11 files, including
  `new_refs.bib`). Recover: `git show HEAD:paper1/revision_notes/<file> > paper1/revision_notes/<file>`.
  → **RESTORED**, all 10 tracked files plus `tools/THEORY.md`.
- [x] **`paper1/code/` does not exist.** E0.1 has not started; every estimate is downstream of it.
  → **EXISTS AND IS TESTED.** See §4 E0.1; a MIMIC run is 5–7 min.
- [x] **`example_paper.bib` has ~10 real entries**, missing keys the tex cites
  (`theodorou2023synthesize`, `wang2022PromptEHR`, `kotelnikov2023tabddpm`, `zhang2023mixed`).
  Will not compile clean.
  → **This description was stale.** The file already had 55 entries and only **one** cited key
  was missing (`wang2022PromptEHR`). All 11 `new_refs.bib` entries are now merged; **zero cited
  keys are unresolved** (E3.7 done).
- [x] **`example_paper.tex` was still the submitted VAE paper**, abstract intact, including the
  "scarcity of frameworks" sentence a reviewer named. Methodology §§2.2–2.6, the contrastive
  appendix, and the PCA/LDA sketch were all dead — roughly half the document.
  → **REWRITTEN 2026-08-09.** New title, new abstract, seven sections carrying E3.1–E3.6, all
  five figures placed, every number taken from the audited CSVs (`AUDIT.md`). The old document
  is preserved at `paper1/old/example_paper_vae.tex`.
  **Remaining on the tex:** a real `pdflatex`+`bibtex` compile (E3.7, reopened), the Table-1
  lookup regenerated from CSV rather than hand-typed (E3.5, blocked on audit A17), and the
  Figure-1 placed-points decision (audit A2).
- [x] **`review_response_plan.md` has uncommitted edits.** Commit before deleting or replacing.
  → **No loss:** it and `plan.md` were already preserved in `paper1/old/`; the working-tree
  deletion was an intentional move, not a drop.

---

## 11. Reviewer objections → where they are answered

| Objection (submitted version) | Answered by |
|---|---|
| f6nx: contribution unclear, reads as an experimental report | §0 — one premise, one finding, five figures, one rule |
| f6nx: marginal metrics can't support a joint-structure claim | E3.2 + §0 premise; φ as primary Q |
| f6nx: need a second real high-cardinality corpus | E1.2 — MIMIC-IV **and** eICU, both required |
| uabk: **one architecture, not a general rule** | **E1.0** (the field placed on the axis), E2.2 (K swept on external weights), E1.8 (non-EHR corpus), E1.3 (a controlled m family, not one point) |
| uabk: guidance is weak and intuitive | Table 1 lookup, the boxed per-visit rule, §2.5 steps-vs-size contours |
| uabk: findings not connected to anything deeper | The law and its held-out prediction — empirical, not theoretical |
| 36gt: is the low anchor a competent baseline? | E3.1; `Q(1)` is the repaired anchor |
| 36gt: untested factorial cells, additivity assumption | Dissolved — K is a decode-time setting on one checkpoint |
| 36gt: baseline parity not guaranteed | Dissolved for the K axis (one checkpoint); stated explicitly for E1.0's placed points and E2.2 |
| 36gt: sampler claim across step budgets | E1.11 (schedule shape) + E1.5 (the K grid itself) |
| 36gt: missing related work | §9 A–G, and E3.7 restores the bib |
| Meta: guidance limited in scope | E1.0 + E1.8 + E1.10 — the field, a non-EHR domain, and the tail |
| Meta: novelty modest | Conceded on the axis (E3.3); claimed on the map, the law, the prediction, the cross-model measurement |

⚠️ **f6nx's *Strengths* paragraph describes a different paper** — "three flaws of AR-style EHR
foundation models… put the task in the input," "hundreds of randomly drawn evaluation tasks,"
"readmission composite-query test," "ETHOS robustness check." Their Summary and Weaknesses match
our submission; the Strengths block does not. **Do not justify any plan decision by something
"f6nx praised."** The privacy-suite praise was uabk's and is real.

---

## 12. Risks

1. **Absolute generation cost is trivial**, so the efficiency framing is worthless. E0.9 decides
   this in week 2 with a pre-registered demotion. *This is why the paper is evaluation-led.*
2. **Schedule shape dominates schedule length** (E1.11), making K the wrong x-axis. Mitigation is
   to run it early and, if true, lead with it — it is a better finding, not a worse one.
3. **`D` doesn't predict.** Known live risk: TC_norm orders the corpora backwards. Pre-registered
   fallback to `K₉₅ = g(m)` (§2.3). §0 must not promise two statistics until one is earned.
4. **K₉₅ is too noisy to be a y-axis.** Mitigated by fitting first and bootstrapping (§1.2). If
   CIs stay wide, Figure 2 is a band and the law is stated as one.
5. **HALO outranks us on our own instrument** (φ 0.912 vs the retired backbone's 0.873–0.884; the
   new backbone's level is unknown). Say it first: HALO is the external K=m anchor, the gap is
   backbone-side, and the paper claims a map and a law, not SOTA.
6. **Paper 2 collision — sharpest risk.** Both papers are masked-diffusion EHR generators over the
   same corpora with a shared token layout. Delineation, in one sentence in each paper: *paper 2
   controls the marginal at inference on a frozen sampler; paper 1 asks what sets the
   joint-structure ceiling any such controller inherits.* Separate weights, separate training
   script, separate results tree; cite as concurrent. If one reviewer draws both, the shared
   encoding must read as deliberate reuse, not a split submission.
7. **Backbone risk.** The new model is unvalidated: no measured wall-clock, no known φ level, no
   evidence it trains stably on eICU/Synthea. E0.1 must produce a timing and E0.6 native bands
   before any multi-seed wave. Failure mode: discovering at wave time that it underfits and every
   band is uninterpretably low.
8. **Table-regeneration debt.** `traceability_audit.md` records fabricated cells. Budget it; don't
   discover it in week 7.
9. **Flatness read as under-training** (returns via E2.1). Matched tokens, ≥2 seeds, the
   nuisance band drawn on the same axes, plus the NLL decomposition.

---

## 13. What not to do

- **Don't put `G(K)`, TC, or Proposition 1 in the main text.** `R(K)` locates K₉₅ and never
  appears on an axis. Theory is an appendix at most.
- **Don't claim the K axis as a contribution.** Parallelized ARDM / block diffusion. Concede first.
- **Don't let a reader confuse our K with continuous denoising steps.** One explicit paragraph,
  first page.
- **Don't ship a K grid with `K > m`.** *(Enforced in `_schedule.py` and unit-tested.)*
- **Don't read K₉₅ off a raw threshold crossing.** Fit, then read, then bootstrap.
- **Don't pool the patient-level-union points into the main fit** — different conditioning regime.
- **Don't pool E1.10's frequency bands into Figure 2's fit either.** Measured: they trend
  *opposite* to the visit-length ladder in m (rarer band ⇒ smaller m_band but larger K₉₅), because
  a vocabulary restriction is not a visit restriction. They get Figure 5.
- **Don't score φ only against the training split.** It carries a memorisation channel worth up to
  +0.109 on a null with no structure at all (E0.4). Report the held-out reference too.
- **Don't compare φ across cohort sizes** (audit A3). E0.10 measured φ climbing 0.703 → 0.899
  from 5k to 50k visits *on one checkpoint*. E2.2's HALO sweep runs at ~5 100 visits and scores
  0.799 where the same published weights score **0.912** at 45 027 visits in E1.0. Quote E2.2's
  **trend**, never its level, and never against our 0.918.
- **Don't say E0.7 discharges the set-size confound for E2.2** (audit A4). It discharges it for
  *our* count head. HALO's codes/visit drift 10.78 → 9.79 across its own sweep.
- **Don't use the categorical top-b decode as the `K=1` anchor** (audit A1). §3 defines the
  Bernoulli head as the genuine factorized family; it scores 0.584, not 0.546. Report both, lead
  with the Bernoulli one, and let the effect sizes be ~10% smaller and correct.
- **Don't call E2.1 or E1.2 "matched tokens"** (audit A12). Every arm early-stops at its own
  validation optimum — head64 trained 1.6× longer than head256 — which is the *right* protocol
  (E0.1) but is not token matching. Say "matched protocol, per-arm early stopping."
- **Don't read Figure 5's rare bands as per-band step budgets** (audit A9). MIMIC-III's rarest
  band averages **0.31** in-band codes per visit; K is nearly a no-op on a one-element set. The
  axis is the whole-visit decode *scored on* that band.
- **Don't present E2.5's flat `aa_es − aa_ts` as evidence of privacy safety** (audit A10). At
  every K `aa_es` = 1.000, `aa_ts` ≈ 0.998, nnaar ≈ 0.002, MIA accuracy ≈ 0.50. The suite is at
  its floor; flatness there is an instrument reading, not a result. The copy-rate-vs-null panel
  carries the claim — and its null is n = 1 306, CI ≈ [0.003, 0.013].
- **Don't use `frequency` as a decode order.** It ignores the model and emits an identical visit
  every time. It is a teacher-forced reveal order only; the sampler now refuses it.
- **Don't quote E1.11's confidence-order gain as an achievable speedup.** It ranks the *true*
  codes, so it upper-bounds a realisable sampler.
- **Don't train to a fixed step budget.** MIMIC's validation optimum is ~7 k steps and rises after;
  a fixed budget silently ships an over-fit checkpoint and depresses φ at every K.
- **Don't present E1.0's placed baselines as controlled comparisons.** They are a map; the
  controlled comparison is the single-checkpoint sweep.
- **Don't cite a retired-backbone number as a native anchor.** φ 0.563 / 0.873–0.884 / the 0.118
  decode band belong to the dropped VAE.
- **Don't let paper 1 and paper 2 share a checkpoint.**
- **Don't make MIMIC-IV optional.**
- **Don't drop the privacy suite** — uabk praised it.
- **Don't headline "we found a bug in our own code."**
- **Don't restore the old title.** "Elucidating the Design Space…" invites the Karras standard.
