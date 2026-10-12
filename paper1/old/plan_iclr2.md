# Paper 1 — readability audit and restructure plan

## Context

`paper1/example_paper.pdf` is technically sound (see [AUDIT.md](../../github/synthetic_ehr/paper1/AUDIT.md):
"the arithmetic is sound", every number reproduces from disk). This audit is about a different
failure: **the paper is unreadable at a glance by a general ML researcher.** The user's specific
complaints — density, no glanceable takeaway, invented jargon (φ, K₉₅, Elixhauser/Charlson,
aa_es/nnaar), no architecture-or-scaling figure up front, "not elegant" — are all confirmed and
have concrete causes measured below.

The intended outcome: a reader who spends 60 seconds on page 1 walks away with one sentence
and one picture, and a reader who spends 10 minutes is never blocked on an undefined term.

---

## Part 1 — The audit

### 1.1 The takeaway does not exist in the paper

There is no single sentence anywhere that says what the paper found. The closest is Finding 3
on page 2 — `K₉₅ = 1.38 m^0.43` — which is a formula, not a takeaway, and it is the third of
six bulleted findings. The title asks a question and the subtitle ("A Measured Budget for Joint
Code Structure") does not answer it.

The takeaway *should* be, in one sentence, **in words rather than symbols**:

> **Scaling decoding steps — not model size — is what makes disease combinations in synthetic
> health records realistic. Structure saturates after only a handful of steps, and the number of
> steps needed grows with the square root of how many codes a visit contains, so it can be chosen
> before training. Today's one-shot generators sit below that point; today's autoregressive
> generators spend about 2.5× more steps than they need.**

That sentence appears nowhere. It has to be the title, the first line of the abstract, the
Figure 1 caption, and the conclusion. See **Part 0** for the outer framing it should sit inside.

### 1.2 There are three papers stacked in one

| # | Claim | Space | Should be |
|---|---|---|---|
| A | The field's metrics are blind to joint structure | abstract ¶1, §5.1, §3 (two-references), App. B | one paragraph + one number |
| B | K is an axis; structure saturates early | §5.2, Fig 1 | **the paper** |
| C | K₉₅ ≈ √m predicts the budget | §5.3, Fig 2 | **the paper** |
| D | privacy / tail bands / domain limit / longitudinal / HALO speedup | §5.5–5.10, Figs 4–6 | appendix + one line each |

A is currently given equal billing with B+C in the abstract and title area, so the reader can't
tell which is the contribution. It is a *premise* — it earns the right to introduce φ — not a
co-headline.

### 1.3 Density, measured

- Abstract: **276 words** (typical is 150–200), **6 numeric results**, 8 sentences of which 6 are
  compound. Reads as a results table in prose.
- **11 tables and 7 figures in a 12-page body** — a table or figure every 40 lines.
- **37 `\paragraph{}` headings.** Nine of them are defensive: "what we concede", "The instrument
  has priority we do not claim", "$Q(m)$ is a reference, not a ceiling", "Two objections,
  answered by measurement", "A dependence statistic was pre-registered, and it failed", "Two
  caveats that must travel with this table", "We report an instrument reading, not a clean bill
  of health", "What we do not claim", "A distinction to make early". The section heading §2 is
  literally *"Related work, and what we concede."* The paper argues with a reviewer in its own
  headings; a fresh reader reads that as a paper unsure of itself.
- **2.5 pages of methods (§3+§4) before the first result.** Much of it is anti-objection material
  (memorisation channel, the two references, decode hygiene) that belongs in the appendix.
- **Two limitations sections**: §5.10 "What K does not fix" and §6 "Limitations".
- Body runs to **page 12**; a 9-page venue limit means ~3 pages must come out regardless. The
  density fix and the page fix are the same edit.

### 1.4 Jargon — every term a general ML reader hits with no definition

**φ is used 48 times and is never defined.** §3 "Which Q" calls it "marginal-controlled
co-occurrence fidelity"; §2 says it "belongs to the pairwise-correlation-difference family". That
is provenance, not a definition. There is no equation, no range statement, no "1 means X, 0
means Y" anywhere in the body. It is the paper's primary y-axis.

| Term | Occurrences | Status |
|---|---|---|
| `φ` | 48 | **never defined** |
| `K₉₅` | 33 | defined via Eq. 1 only; never named in words |
| `m` | throughout, incl. **abstract, title-adjacent prose, all six findings** | a bare symbol standing in for "codes per visit"; forces the reader to hold an abstraction to read any headline claim. `K₉₅ ≈ √m` is unreadable at a glance |
| `Elixhauser/Charlson` | abstract, Finding 5, §5.4, Fig 3 | **user explicitly rejected**; pure clinical eponym, carries no information for an ML reader |
| `aa_es`, `aa_ts`, `nnaar` | table on p.10 + §5.7 | **never defined anywhere**, not even in the appendix |
| `R(K)`, `Q(1)`, `Q(m)` | Eq. 1, throughout | plumbing, promoted to front matter |
| `D` (Chow–Liu edge-weight sum) | §5.3 | introduced only to report that it failed |
| LOCO, V-ladder, code-type ladder, patient-level union, m_max, "block-scoring path", "density-match gate", "the memorisation channel", "gain-corrected φ", "phi_comparable" | scattered | internal experiment names leaked into the paper |

The paper also never tells a general ML reader **what a visit or a code is** — the two objects
everything is measured on.

### 1.5 The figure problem (the user's specific complaint — confirmed)

**There is no architecture figure at all.** The backbone is one dense prose paragraph
([example_paper.tex:246](../../github/synthetic_ehr/paper1/example_paper.tex#L246)):
"Three parts, no latent variable. (i) A visit embedder… (ii) a strictly causal history encoder…
(iii) an any-order code head…". The single most important structural claim in the paper — *one
checkpoint spans K=1 to K=m, so K is a decode-time knob and not a different model* — is an
architectural claim with no picture. A reader cannot verify the paper's core fairness argument
by looking.

**The scaling figure is on page 6 of 12.** Figure 1 is the money plot and it arrives after five
pages of prose. There is no page-1 figure.

**Figure 1 is itself overloaded.** It carries: 2 data series, 4 reference lines (HALO, real-vs-real
ceiling, scrambled null, natively-autoregressive arm), 2 "seqsyntab" points, a secondary top axis
in wall-clock seconds, a special open marker for the Bernoulli anchor, and an 11-line caption
that ends with an instruction to the reader ("Never plot prevalence Pearson alone"). Two of the
plotted points are labelled `seqsyntab` — which
[AUDIT.md §A2](../../github/synthetic_ehr/paper1/AUDIT.md) flags as both a retired backbone whose
numbers §13 forbids citing **and a double-blind de-anonymization risk**. They must come out
anyway.

**Other figures:** Fig 5 (tail bands) has three known defects per AUDIT A9 (no bootstrap CIs,
non-monotone, ~0.31 in-band codes/visit) and is in the body. Fig 6's right panel plots a
difference of two saturated numbers over a y-range of 3.5×10⁻⁴ (AUDIT A10 says drop it) and is in
the body. Both are demoting candidates.

### 1.6 The strongest framing available is buried and hedged — this is the biggest missed opportunity

The paper's mechanism **is** the masked-diffusion-LLM decoding mechanism. Not an analogy — an
identity the paper itself cites. [RADD (Ou et al. 2025)](../../github/synthetic_ehr/paper1/example_paper.tex#L154)
proved absorbing-state discrete diffusion's ELBO reduces exactly to an any-order autoregressive
likelihood, so a masked diffusion LM *is* an any-order AR model, and **unmasking k tokens per step
is committing a block of k conditionally-independent tokens** — precisely this paper's decoding
step. When LLaDA emits 512 tokens in 128 steps it is doing `K=4` on this paper's axis.

The known pathology of diffusion LLMs — quality degrades when you unmask too aggressively, because
intra-block dependencies vanish — is **the same phenomenon this paper measures**, and nobody has
quantified it, because in text there is no ground truth for "did the joint structure survive."
Medical records supply exactly that ground truth: real disease combinations are known, named, and
independently documented.

Where this currently sits in the draft: one Related Work paragraph headed *"The axis is prior
art"* ending in **"None of this is ours"**, plus a defensive note *"A distinction to make early."*
The paper's widest claim to an ML audience is filed under concessions. This is why a general ML
researcher bounces off it — the on-ramp exists and is signposted as a disclaimer.

Two things must be kept straight, and the draft is already right about the second:
- **Same knob:** the number of unmasking/denoising steps in a *masked discrete* diffusion LM.
- **Different knob:** "sampling steps" in continuous diffusion (TabDDPM, TabSyn, EHRDiff) — a
  numerical-integration parameter that does not change what conditions on what.

### 1.7 The decode mechanism is never shown, only asserted

§4's one-decode-rule paragraph describes the loop in prose. What a reader needs to see — and what
[`_schedule.py`](../../github/synthetic_ehr/paper1/code/_schedule.py) makes plain — is that within
a block every code is drawn from **one** distribution (conditionally independent), and between
blocks the head re-runs and re-conditions. That single fact explains the entire result curve.
It has no figure, no diagram, and no worked example.

### 1.8 Smaller things that cost elegance

- Title subtitle is jargon and doesn't answer the title's question.
- §5.7's heading contains its own negative result: "…and the privacy suite is at its floor".
- Table on p.4 exposes `m_max`, an internal column no argument uses.
- Fig 3's y-axis is labelled `φ — strength of the comorbidity association`, mixing the custom
  symbol with a plain-English gloss in the same label.
- The corpora table gives visit counts and vocabulary sizes but never says these are
  de-identified public hospital datasets or what one row means.

---

## Part 0 — The story the paper should tell

Everything in Part 2 serves this arc. It is two-level: a general framing that gives the work
reach, and a domain payoff that gives it teeth.

**Outer frame (why an ML researcher should care).** Masked diffusion language models let you trade
decoding steps for speed, and everyone knows quality degrades if you unmask too fast. Nobody can
say *by how much*, or *where to stop*, because in text there is no ground truth for whether the
joint structure survived. Medical records give you that ground truth: real disease combinations
are known and clinically named. So we measure the degradation curve where it is measurable.

**Inner payoff (what we found, and who it indicts).** A synthetic patient visit is a *set* of
diagnosis codes, and any generator must decide how many chunks to emit it in. One chunk = all
codes independent. One code per chunk = fully autoregressive. **Every published EHR generator sits
at one of those two extremes** — medGAN and EHRDiff at one end, HALO and SynTEG at the other.
Nothing has ever been built in between, and nobody noticed, because the field grades generators on
per-code rates: shuffle each diagnosis column of real data independently — every rate preserved,
every combination destroyed — and it outscores the best published generator.

Train one any-order model where the step count is a decode-time dial on a single set of weights,
and turn it. Joint structure climbs steeply and **saturates after a handful of steps**; the
per-code metrics stay flat the whole way. The saturation point scales with the square root of
codes per visit, so it can be chosen before training. It is a decoding property, not a capacity
property: scaling steps buys ~7× what scaling the decoder head buys.

**That one curve indicts both ends at once.** One-shot generators sit below the knee, emitting
patients with correct disease rates and fictional disease combinations, certified by the standard
metrics. Autoregressive generators sit far above it, paying ~2.5× more steps than the structure
requires. Both fixed by moving to the same place — verified on HALO's own published checkpoint,
where cutting the step count leaves quality unchanged at **3.7× faster sampling**.

**The bound, stated honestly.** On non-clinical set data (MovieLens) there is no knee and the rule
under-predicts by 4.4×. In the outer frame this is not an embarrassment but the useful statement:
*your step budget depends on your domain's dependency structure, and you have to measure it* —
here is the four-point curve that does so cheaply.

**One line:** *Every synthetic health-record generator sits at one of two extremes of a decoding
dial nobody has turned. Turn it a few clicks and you recover the disease combinations one-shot
models silently throw away, at a fraction of the steps autoregressive models waste.*

---

## Part 2 — The fix

**Decisions confirmed with the user:** full restructure (12pp → ~9pp, one storyline); the
architecture panel is TikZ inline in the `.tex`; the "field's metrics are blind" result is
**demoted from co-headline to premise** — it stays as one motivating paragraph in the intro and as
the contrast series in Fig 1b, and comes out of the abstract's first half and the findings list;
**no bare symbol abstractions in reader-facing text** — prose says "scaling decoding steps"
and "codes per visit", never `K` and `m` (see F5); and the **masked-diffusion-LM framing is
promoted from concession to on-ramp** (Part 0, F0).

### F0. Promote the diffusion-LLM framing from concession to on-ramp
This is the change that makes the paper legible to a general ML reader, and it is nearly free —
the material is already in the draft, filed under disclaimers.

- **Intro ¶1 opens on the general mechanism, not on EHR.** Masked diffusion LMs trade decoding
  steps for speed; quality degrades if you unmask too fast; nobody has quantified where to stop
  because text has no ground truth for surviving joint structure. Medical records do. *Then*
  introduce the domain.
- **State the identity as a load-bearing fact, not a concession.** Absorbing-state discrete
  diffusion's objective is an any-order autoregressive likelihood (RADD), so unmasking *k* tokens
  per step is committing a block of *k* conditionally-independent tokens — the same quantity we
  sweep. Add the concrete anchor: *LLaDA emitting 512 tokens in 128 steps is four codes per block
  on our axis.* Currently the paragraph carrying this ends "**None of this is ours**"; keep the
  priority acknowledgement, delete the self-deprecating frame.
- **Keep the continuous-diffusion disambiguation** (TabDDPM/TabSyn/EHRDiff "sampling steps" is a
  numerical-integration knob) — it is correct and necessary — but shrink it to two sentences
  inside Related Work rather than a page-2 `\paragraph` headed "A distinction to make early."
- **Reframe the MovieLens negative result** (§5.9) in the outer frame: not "our law is not
  universal" but *"the step budget is a function of the domain's dependency structure, and here is
  a cheap four-point curve to measure it for yours."* Same result, same honesty, useful instead of
  apologetic.
- **Conclusion earns a general sentence**: the budget question applies to any masked-diffusion or
  any-order generator; EHR is where it can be answered with ground truth.

### F1. Retitle in researcher-level words, no symbols
Drop the jargon subtitle ("A Measured Budget for Joint Code Structure") and keep no `√m` in the
title. Recommended: **"How Many Decoding Steps Does a Synthetic Health Record Need?"** — the
question is glanceable and concrete; the *generality* is carried by the abstract's first sentence
(F0) rather than by a broader, vaguer title. Alternatives if the finding or the frame should sit
in the title itself: **"Scaling Decoding Steps, Not Model Size, in Synthetic Health Record
Generation"** / **"The Decoding-Step Budget: Measuring Block-Parallel Generation Where There Is
Ground Truth."**

### F2. Rewrite the abstract to ~150 words, ≤3 numbers, no bare symbols
Five beats, mirroring Part 0:
1. **General hook (one sentence).** Masked diffusion models trade decoding steps for speed and
   degrade if too many tokens are committed at once; how many steps you actually need has not been
   measured, because text offers no ground truth for whether joint structure survived.
2. **Why this domain.** Medical records do: which diagnoses genuinely co-occur is known and named.
3. **Method.** One any-order model in which the step count is a decode-time setting, so the whole
   range from one-shot to fully autoregressive is swept on a single set of weights.
4. **Result.** Joint structure saturates after a handful of steps while the per-code-rate metrics
   the field reports never move; the budget grows with the square root of codes per visit, so it
   can be picked before training.
5. **Payoff.** Existing one-shot generators sit below the knee, autoregressive ones far above it;
   reproduced on published external weights at a 3.7× sampling speedup.

Cut: the 0.998-vs-0.991 null (move to intro), the CI language, "Elixhauser/Charlson",
"non-clinical corpus of the same formal type", and the formula `K₉₅ = 1.38 m^0.43` — state the
square-root scaling in words and leave the fitted constants to the results.

### F3. New Figure 1 on page 1 — the architecture + scaling figure that is missing
Three panels, spanning the text width, referenced from the first paragraph:

- **(a) Architecture / the axis — drawn in TikZ, inline in the `.tex`.** Schematic: patient
  history → causal encoder → any-order code head, with a *one checkpoint* box feeding three decode
  schedules drawn as blocks: one block holding every code, four blocks, then one code per block.
  Two label rows underneath — the domain placement ("medGAN, EHRDiff decode here" /
  "**unmeasured**" / "HALO, SynTEG decode here") and, per F0, **the diffusion-LM equivalence on
  the same axis** ("all tokens unmasked at once" / "block unmasking, e.g. LLaDA at 4 tokens/step" /
  "one token per step"). One arrow, annotated *"within a block, codes are drawn from one
  distribution — conditionally independent"*, is what carries §1.7's missing mechanism. This panel
  is what makes the whole paper legible and it currently exists nowhere. TikZ keeps the fonts
  matched to the body and makes it editable without a regeneration step.
- **(b) The scaling curve.** Co-occurrence score against decoding steps, saturating with the knee
  marked; the flat per-code-rate line as the contrast. **Strip** the seqsyntab points, the
  wall-clock top axis, and two of the four reference lines. Caption states the takeaway sentence
  in words, nothing else.
- **(c) How the budget scales.** Steps needed against codes per visit, log-log, with the
  square-root trend line. Axis labels in words ("codes per visit", "decoding steps needed"), not
  `m` and `K₉₅`.

Panels (b) and (c) build from a new `paper1/scripts/make_fig0_headline.py` reading the existing
`images/fig1_axis_mimic_table.csv` and `images/fig2_law_table.csv`, so nothing needs re-running on
GPU. **Use the `longehr` conda env** (`~/miniconda3/envs/longehr/bin/python`) per AUDIT A17.
Panel (a) is TikZ in the `.tex`; assemble the three panels with a `figure*` containing the TikZ
picture above the two `\includegraphics` panels.

### F4. Define φ once, in plain English, in a boxed definition
Replace the "Which Q" paragraph with:

> We measure **how well a generator reproduces which codes appear together**. For every pair of
> codes we compute how much more often they co-occur than they would if codes were drawn
> independently at the observed per-code rates, and correlate that quantity between real and
> synthetic data. It is 1 when pairwise structure is reproduced exactly and 0 when codes are
> independent. We write it φ. Controlling for the marginals and for the number of codes per visit
> is what separates it from raw co-occurrence counts (Appendix A).

Also name K₉₅ in words on first use — "the **step budget**: the fewest decoding steps that recover
95% of the structure one-code-at-a-time decoding achieves" — and use "step budget" in prose
thereafter, reserving the symbol for equations and axes.

### F5. Purge the jargon
| Remove from body | Replace with |
|---|---|
| Elixhauser/Charlson | "20 clinically established disease pairs (e.g. heart failure ↔ cardiac arrhythmia)"; eponyms → one footnote citation |
| aa_es, aa_ts, nnaar | delete; one sentence: "standard privacy metrics do not move and are at their floor (Appendix D)" |
| R(K), Q(1), Q(m) | keep Eq. 1 but say "one-shot decode" / "one-code-at-a-time decode" in prose |
| D, Chow–Liu | appendix (it is a pre-registered negative result) |
| LOCO, V-ladder, code-type ladder, patient-level union, m_max, block-scoring path, density-match gate, memorisation channel, phi_comparable, gain-corrected φ | spell out or move to appendix |

**Symbol discipline (the rule that fixes the density complaint):** `m`, `K`, `K₉₅`, `φ` and `R(K)`
are **equation-and-axis-only**. Running prose says "codes per visit", "decoding steps", "the step
budget", "the co-occurrence score". No headline claim, section heading, finding, figure caption,
or abstract sentence may contain a bare symbol. Concretely, `K₉₅ ≈ √m` becomes *"the step budget
grows with the square root of codes per visit"*, and "steps beat size" becomes *"scaling decoding
steps buys about 7× what scaling the decoder head buys"*.

Add two sentences early defining **visit** and **code** for a non-clinical reader.

### F5b. Show the decode rule instead of asserting it (§1.7)
Replace §4's "One decode rule across the whole axis" prose with a four-line numbered loop matching
[`_schedule.py`](../../github/synthetic_ehr/paper1/code/_schedule.py), plus the worked split
(`11 codes into 3 blocks → [4,4,3]`) and one sentence of consequence:

> Run the head on the codes revealed so far, mask out what has already been emitted, and draw the
> next block without replacement. **Every code inside a block comes from the same distribution, so
> the block is conditionally independent; between blocks the head re-runs and re-conditions.** One
> step means nothing sees anything; one code per step is full autoregression. Nothing else changes
> with the step count — it is a loop bound over one set of weights.

Also state plainly, where the model is introduced, that the code count is drawn from its own head
*before* any code, which is what makes every arm density-matched by construction. That fact is
currently a `\paragraph` making a defensive argument; it is really a design highlight.

### F6. Cut to one storyline; move the rest to the appendix
Target body structure (≈9 pages):

1. Intro — the general hook (F0), the blind-metrics premise, the axis, the takeaway sentence, Fig 1
2. Related work — **retitled "Related work"**, and *repositioned*: the any-order / masked-diffusion
   lineage is where the paper's mechanism comes from and where its result generalises, not a list
   of concessions. Absorbs "What we do not claim" and "A distinction to make early"
3. Setup — the co-occurrence score defined in plain English, the decode loop shown explicitly
   (F5b), the model in ~half a page pointing at Fig 1a, corpora
4. Results — 4 subsections, each titled in words rather than symbols:
   **"Scaling decoding steps recovers joint structure; the field's metrics see none of it"** ·
   **"The step budget scales with the square root of codes per visit"** ·
   **"Scaling steps beats scaling the decoder"** ·
   **"The same result on published external weights"**
   *(replacing the current "The law: K₉₅ ≈ √m", "Steps beat size", "Set the budget from the tail
   you care about", etc.)*
5. Limitations *(absorbs §5.10 "What K does not fix")*
6. Conclusion

**To appendix:** frequency-band/tail (§5.6 + Fig 5, which AUDIT A9 says isn't ready), privacy
(§5.7 + Fig 6, right panel deleted per AUDIT A10), the two-references/memorisation material
(§3), the gates table, the corpora `m_max` column, the head-width table (redundant with Fig 4),
the named-pairs table (fold into the Fig 3 caption). Keep the domain-limit result (§5.9) as one
short paragraph — but per F0 place it as **scope of the rule** rather than in the apology list:
the step budget is a function of the domain's dependency structure, and the four-point curve of §3
measures it cheaply for a new domain. That sentence is directly useful to the diffusion-LM reader
the outer frame is addressed to.

### F7. Drop the defensive register
Retitle §2 → "Related work". Delete the nine defensive `\paragraph` headings; keep their *content*
where it is load-bearing, stated as fact rather than as a rebuttal. Retitle §5.7 → "Privacy".
State caveats in the Limitations section, not inline at every table.

---

## Files touched

- [paper1/example_paper.tex](../../github/synthetic_ehr/paper1/example_paper.tex) — the whole restructure
- **new** `paper1/scripts/make_fig0_headline.py` → `images/fig0_headline.{pdf,png}` + companion CSV
- [paper1/scripts/make_iclr_figs.py](../../github/synthetic_ehr/paper1/scripts/make_iclr_figs.py) —
  regenerate Fig 1 without the seqsyntab points / wall-clock axis (AUDIT A2)
- [paper1/scripts/make_tier2_figs.py](../../github/synthetic_ehr/paper1/scripts/make_tier2_figs.py) —
  Fig 3 axis label and title de-jargoned
- [paper1/example_paper.bib](../../github/synthetic_ehr/paper1/example_paper.bib) — **25 of 31 cited
  keys are missing** (AUDIT A16); the document does not compile clean today. Fix before anything else.

## Verification

1. `cd paper1 && pdflatex example_paper && bibtex example_paper && pdflatex example_paper ×2` —
   must produce **zero** undefined-citation warnings (currently 25).
2. Body ends on or before the venue page limit; count `\includegraphics` in body ≤ 4 and
   `\begin{tabular}` in body ≤ 4.
3. Grep the body for the purge list — `Elixhauser`, `Charlson`, `aa_{es}`, `nnaar`, `LOCO`,
   `m_{\max}`, `phi_comparable` — expect no hits outside the appendix.
4. **Symbol-discipline check:** grep the abstract, all `\section`/`\subsection`/`\paragraph`
   headings, and all `\caption{}` first sentences for `$m$`, `$K$`, `K_{95}`, `\varphi` — expect
   **zero** hits. This is the mechanical test for the "no `m` abstractions" rule.
5. Figures regenerate with `~/miniconda3/envs/longehr/bin/python paper1/scripts/…` (AUDIT A17:
   base interpreter's pandas is broken).
6. Read-aloud check: abstract ≤ 160 words, ≤ 3 numbers; every symbol in the body defined before
   first use.
7. **Framing check (F0):** the abstract's first sentence mentions decoding steps in masked
   diffusion / any-order generation and contains no clinical term; the words "concede" and "None
   of this is ours" appear nowhere; the RADD identity and the LLaDA-style block-unmasking anchor
   appear in the intro or Fig 1a, not only in Related Work.
8. **Glance test** — the real acceptance criterion: hand someone the first page who has never read
   it, give them 60 seconds, and ask what the paper found. If they cannot say "how many decoding
   steps you spend determines whether the structure survives, and it saturates early," Figure 1
   and the abstract have not done their job.
