# Resurrect paper2_old — an ML4H 2026 submission (retargeted back from MLHC)

## HOUSE STYLING GUIDELINES (user, 2026-09-03; extended 2026-09-08/09) — NeurIPS-oral register

Applies to ALL prose, appendix and table captions included. Every rule
below, not only rule 1 (user, 2026-09-09: "the style guidelines also
apply to the appendix"; and on numbers: "all analysis of results should
NOT refer to the actual numbers in the tables, only qualitative
observations unless it's VITAL to the discussion. but this should be
absolutely minimal"). Result digits live only in the
auto-generated tables; protocol constants, dataset facts, compute costs,
and implementation diagnostics (App. D throughput) may keep digits.

1. **Trends over digits (hardened by user, 2026-09-09: "always defer to
   general observations rather than citing raw numbers").** Body prose
   (abstract → Limitations, including figure/table captions) cites NO raw
   result values. State the qualitative trend ("rises from the middle of
   the pack to near the ceiling", "improves by one to two orders of
   magnitude", "barely moves", "about half of the missing mass", "close to
   the real mass") and point at the table/figure that carries the exact
   values. The old "one anchor number per paragraph" allowance is gone; the
   K-sweep numbers that had been promoted into §5 were the last ones and
   are now words. Exact values live in the auto-generated tables only. Since the
   2026-09-09 editing pass the appendix prose (App. C ablations, App. E
   per-table readings, table captions) is qualitative as well: "about a
   fifth", "exactly zero", "within about a tenth", "orders of magnitude",
   "per-seed ranges overlap". Fractions in words and "exactly zero" are
   allowed; decimals from the tables are not. The masked-label ablation
   values (seed-0 probes, never tabulated) are described in words only
   and flagged "not tabulated" in App. C.
   Audit (whole file, table bodies skipped):
   `awk '/% BEGIN tables\//{skip=1} /% END tables\//{skip=0; next} !skip' main.tex | awk 'NR>=129' | grep -n '[0-9]\.[0-9]'`
   should return only protocol constants, metric definitions, dataset
   facts, compute, and the App. D throughput note (rule 5).
   Also state claims at the honest scope: "across the viable cells", never
   "all fifteen cells" when one non-viable cell moves the other way.
2. **No numbers in the abstract** (pre-existing house rule, kept).
3. **Kill the LLM tells**: no stacked em-dash appositives with punchline
   asides ("---exactly the profile aggregate metrics hide"); no
   intensifier crust ("crucially", "precisely", "critically",
   "importantly", "substantially", "meaningfully", "comfortably"); no
   formulaic triads ("Three practices follow."); no cute-clever paragraph
   heads ("Honest failures" → "Failure cases"); no colloquial tells
   ("turns out", "in the first place", "cure-all", "beyond repair",
   "collateral damage", "first-class", "payload"); no punchline colons;
   no colourful metaphors for data ("saturated plume"). Prefer plain
   confident topic sentences and flowing sentences over fragment chains.
4. **Own the work.** The paper claims its own contributions directly
   ("We use a stochastic-approximation controller"), no deferrals to
   external/concurrent theory.
5. **Dataset facts (vocab sizes, patient counts, protocol constants) are
   not "numbers"** in the sense of rule 1 — they may appear inline where
   they define the setup (Section 3, captions, appendix).
6. **Headings read like a NeurIPS paper** (user, 2026-09-08; supersedes
   the earlier "head names the claim" rule): short noun phrases only.
   Sections at most four words ("Benchmark Design", "Miscalibration by
   Decoder Family", "Training-Free Prevalence Calibration"); `\paragraph`
   run-in heads two or three words ("Marginal fidelity.", "Failure
   cases.", "Sub-floor codes.", "Tail depth."). No colon subtitles, no
   sentence-claims, no "Role of the ...", "X as a Y", "Composition with
   ..." or "... on MIMIC-IV" tails. Contribution labels are one or two
   words (Calibration method / Empirical finding / Benchmark; the old
   Software item is folded into Benchmark since 2026-09-09). **The
   Discussion has no run-in heads at all** (user, 2026-09-09: "don't have
   subsections in the discussion"); it is five plain paragraphs whose
   opening sentences carry the topic.
11. **The fix is the paper** (user, 2026-09-09). Abstract, intro,
    Discussion, and contributions lead with the sampling-time calibration
    loop; the benchmark is the measurement instrument and PyHealth is the
    implementation substrate, named once in Related Work (with its cite)
    and in Appendix A. Do not put PyHealth in the title, abstract,
    contribution list, or Discussion.
7. **No dash punctuation, no coined hyphen phrases** (user, 2026-09-08/09).
   No em-dashes (`---`), no en-dashes as sentence punctuation, no spaced
   hyphens (` - `). Split into sentences, commas, or parentheses. The only
   `--` allowed are numeric ranges (`25--75\%`), cross-reference ranges,
   and CLI flags. Standard technical compounds stay (rare-code,
   training-free, per-code, held-out, top-$k$, log-log, sub-floor); coined
   compounds go ("measure-and-nudge" → "the loop", "first-class",
   "plug-and-play"). Name pairs are plain words ("sigmoid Bernoulli",
   "Robbins-Monro" with a single hyphen).
8. **No contrast framing.** No "it's not X, it's Y", "not X but Y", "X
   rather than Y", "not merely X", "whereas"-pivots, or "not X; Y"
   constructions. State the mechanism, the evidence, or the consequence as
   a direct positive claim, one idea per sentence. Rhetorical-stress
   `\emph{}` is out; structural `\emph{}` ((i)/(ii), sweep sub-labels,
   table group labels) stays.
9. **Figures**: no (a)/(b)/(c) panel letters. Each panel gets a short
   plain-word title, thin rules separate panels, captions and prose refer
   to Left/Middle/Right (or top/bottom). A figure must tell its part of the
   story in plain words, and the binning/axis must actually show the
   effect claimed (see the 2026-09-08 Figure 1 notes).
10. **Audit before declaring a pass done** (run in `latex/`):
    `grep -n -- '---\|[a-zA-Z]--[a-zA-Z]\| - ' main.tex`,
    `grep -n -i 'rather than\|, not \|not merely\|whereas\|in principle\|substantially\|meaningfully\|comfortably\|crucial\|importantly' main.tex`,
    `grep -n '\\emph{' main.tex` (structural only), and a heading
    word-count over `\section`/`\subsection`/`\paragraph` (flag > 4
    words). Then rebuild and confirm the body still ends on p. 8.

12. **Commas after introductory phrases, direct framing, "we find"** (user,
    2026-09-10, applied to everything after the contribution list). Every
    sentence-initial prepositional or adverbial phrase takes a comma ("On
    eICU, it under-emits"; "With the label masked, we find that ...";
    "Together, they vary ..."). Agentless constructions become first
    person ("The bias enters each family where ..." -> "We add the bias
    where ..."; "Reporting is by mass because" -> "We report mass
    because"; "The cause is a batching inversion" -> "We trace the cause
    to"). Results sentences use the NeurIPS register "we find that ..."
    about once per results paragraph (19 uses over body + appendix after
    the pass), never every sentence. Audit (post-200 slice, tables
    skipped): grep sentence-initial `On|Under|For|With|After|At|In|Across|
    Together|Where` phrases with no comma before the main clause, and
    `grep -c -i 'we find'`.

## STATUS 2026-09-10 (latest+8) — clarity pass after line 200 (commas, direct framing, "we find")

- **User: "do a rewriting and clarity pass. make sure to add commas after
  prepositions. be sure to be concise but clear. use direct rather than
  indirect framing. use phrasing like 'we find' like a neurips paper. ONLY
  make edits after line 200! use the lines before as styling reference."**
  Recorded as rule 12 above. 59 exact-match paragraph edits from Related
  Work through the App. E seeds paragraphs; lines 1-200, every table body,
  and every label/ref/cite are byte-identical to before.
  - Commas after every sentence-initial phrase ("Under eICU's shallow
    941-code vocabulary, ..."; "On eICU, it under-emits"; "For HALO, we
    add it ..."; "After $K$ rounds, we generate ..."; "At this depth, the
    truncated actuator ..."; "In full mass, we find that ..."; Table 9
    caption "On this deepest vocabulary, ...").
  - Direct framing: §3 metric stack ("We use training prevalence as the
    reference", "We report mass because", "We use the same architecture",
    "We train a classifier", "We train each generator once"); §5 ("Every
    failure above is a frequency error", "We add it wherever the model
    emits", "After $K$ rounds, we generate", "We use $\eta = 0.7$ ...
    throughout", "We add the bias where Table 1 indicates", "For the GANs,
    we apply it ... and then sample each code from its Bernoulli"); App. A
    ("We train each generator", "We assess privacy"); App. B ("We
    implement the five generators"); App. D ("We trace the cause to a
    batching inversion"); Discussion closer "We show that a property
    pursued through architecture and training becomes a sampling-time
    setting ...".
  - "We find that" now opens the §4 diagnostic, each §4 decoder-family
    paragraph, the §5 label-token / step-size / rounds ablations, the §6
    headline and Marginal-fidelity paragraph, and every App. C/E results
    paragraph (19 uses; was 1).
  - Semicolon chains and "X, and Y" compound results sentences split into
    one-idea sentences (~40 splits); remaining semicolons are inside
    caption/list definitions, math, or the not-tabulated ablation
    parenthetical. "while"/"but"/"yet" pivots removed ("emit ... too little
    ... and reproduce the top quartile"; "CorGAN needs almost none. MedGAN
    saturates ..."; "eICU's vocabulary is small and head-heavy. The MIMIC
    vocabularies ..."). Eq. (1) now ends with a period and the next
    sentence starts "After $K$ rounds, we generate the final dataset".
  - Discussion P4 lost the redundant relative clause "which aggregate
    correlation cannot tell apart" (the sentence already says tail mass is
    the only metric that separates the policies); P3's "which we have not
    evaluated" became its own sentence.
  - Two untouched "but"s are adjective pairings, not contrast framing
    ("rare but real medical events", "every cell but one").
- **Build** (texlive2024): 18 pp, 0 overfull, 0 undefined/errors; body
  still ends on the last line of p. 8 ("...for every generator we
  tested."), References p. 9, App. A p. 10. Float map identical to
  latest+7 (Fig. 2 + Table 1 p. 4, Figs. 3-4 p. 6, Tables 2-3 p. 7,
  Tables 4+5 p. 11, Table 6 p. 12, Tables 7+8 p. 14, Tables 9+10 p. 15,
  Tables 11/12/13 pp. 16/17/18). Rule-10 greps clean; numeric audit
  returns only protocol constants, dataset facts, compute, and the HALO
  throughput note. Still zero slack on p. 8.

## STATUS 2026-09-10 (latest+15) — Mirostat and GDC cited

- **User: "yes cite."** Related Work now has, after FairGen: "Mirostat
  \citep{basu2021mirostat} uses the same feedback structure to hold a
  per-sequence surprise target through adaptive top-$k$, and
  distributional control \citep{khalifa2021gdc} matches moment
  constraints by training the policy." Bib entries (details fetched from
  arXiv): `basu2021mirostat` (Basu, Ramachandran, Keskar, Varshney; ICLR
  2021; arXiv:2007.14966) and `khalifa2021gdc` (Khalifa, Elsahar,
  Dymetman; ICLR 2021; arXiv:2012.11635). All four June-sweep
  near-neighbors are now cited (CGM, FairGen, Mirostat, GDC) plus FK
  steering (Singhal) for the particle-steering negative.
- Budget trims for +2.5 body lines and two reference entries (all
  duplicates of statements elsewhere): §3 "Every generator then emits its
  own labels for downstream evaluation."; §4 tail-depth closer
  "Miscalibration appears when these decoders meet deep vocabularies.";
  §5 "Each hook is a few lines behind a logit_bias keyword argument."
  (App. B says it); §6 "PromptEHR improves almost as sharply."; Discussion
  "Where marginal fidelity matters, calibrate before retraining."; App. A
  deviation list shortened to a pointer; App. B "frozen to id lists and
  verified at load time", "bit-exact against the CPU path", "HALO on
  MIMIC-IV is the upper end ..."; App. C untruncated setup sentence
  merged, "consistent with the untruncated results above"; App. D "and
  ships with our integration notes"; App. E "The damped schedule holds the
  mid-band with shallower tail reach." and "so utility is insensitive
  here".
- **Build**: 18 pp, 0 overfull, 0 undefined; body ends on the last line
  of p. 8, References p. 9, Tables 9+10 p. 15; style greps clean; no
  TODO/?? in the PDF. The paper has now absorbed five reference entries
  today at zero slack; the remaining body prose is close to irreducible,
  so any further addition should be paid for by moving something to the
  appendix rather than by more sentence trims.

## STATUS 2026-09-10 (latest+14) — design motivation added to Related Work

- **User: "is this Training-Free Prevalence Calibration a common thing? how
  did we come up with this?" -> "add this motivation in that section in a
  concise way."** The "Calibration and guidance" paragraph now carries the
  plan4 lineage in four sentences: "Our design follows from one
  observation. Per-code prevalence is directly measurable from the
  sampler's own output, so feedback can control it without a surrogate
  reward. A static logit adjustment with a hand-set strength is biased and
  needs tuning per model, because co-occurrence coupling and truncation
  change what each bias does. Particle-based steering toward a reward
  \citep{singhal2025fk} cannot resolve targets rarer than one in the
  particle count and buys consistency with a loss of sample diversity."
  Then "We therefore keep the checkpoint fixed and step a logit bias toward
  the measured prevalence ...". Menon/Ho merged into one sentence.
  `singhal2025fk` (Singhal, Horvitz, Teehan, Ren, Yu, McKeown, Ranganath,
  arXiv:2501.06848, FK steering) added to references.bib; details fetched
  from arXiv.
- Budget: +2 body lines and one more reference entry re-triggered the
  Table 10 cascade (19 pp). Trims (all duplicates): §3 "Together, they vary
  the coding system, ..."; §4 "Aggregate metrics miss this profile."; §5
  "The target $\pistar$ is training prevalence." and the rounds
  "(Appendix C)" pointer; §6 joint-realism setup sentence folded into
  "Across the viable cells, we find neutrality or improvement on all
  three."; App. B "with no hand-typed numbers ..."; App. C "This keeps the
  ML utility label balance intact ..." and "Where more rounds are wanted,
  the damped schedule ... is the remedy."; App. D "This configuration is a
  boundary case ...". Result: 18 pp, 0 overfull, body ends on the last line
  of p. 8, References p. 9, Tables 9+10 p. 15.
- **Still uncited near-neighbors from the June sweep** (Andy's call):
  Mirostat (Basu et al., ICLR 2021, arXiv:2007.14966; same Robbins-Monro
  feedback structure, per-sequence surprise via top-k) and the GDC/DPG/
  DisCo distributional-control family (Khalifa ICLR 2021 / Korbak NeurIPS
  2022; trained policies). No bib entries yet.

## STATUS 2026-09-10 (latest+13) — submission-readiness pass (surgical fixes, boundary lifted for these)

- **User: "is this paper relatively complete now? ready for submission?"
  -> "no limitations requirement and no word limit for abstract. fix the
  small inconsistencies using surgical fixes."** 14 exact-match edits +
  1 bib entry, then 9 trims to hold the page budget.
  - Abstract: "(over- and under-emission)"; the loop is now introduced in
    one short sentence ("attaches to any generator.") and described once;
    "One saturated GAN inflates it." after the threshold sentence;
    "Across every generator whose decoder is not saturated, this restores
    rare-code mass while leaving joint realism, privacy, and ML utility
    intact or improved." (was "Across all models ... downstream utility").
  - Intro: "We propose"; "reproducibility."; para 2 "while" -> "and";
    contribution 2 "but" -> "and", "(i.e. 0s for rare codes), and one
    saturated GAN inflates it", "tail depth / code rarity" -> "tail
    depth"; Fig. 1 caption "published (``reference'') decoding" and
    "Reference decoding emits nothing ..."; its last sentence ("All
    generator and dataset cells are in Figure 2.") dropped as a duplicate
    pointer.
  - §4 title: Andy's "Miscalibration by Off-the-Shelf Synthesizers" ->
    "... Off-the-Shelf Generators" (the paper says generators everywhere).
  - §5 opener: "at the decoder level"; "added to the decoder. We add it
    wherever ..." de-duplicated.
  - **FairGen cited**: `kang2025fairgen` added to references.bib
    (Kang, Kumar, Roy, Kumar, Khosla, Narayanaswamy, Gangadharaiah;
    EMNLP 2025 main; arXiv:2503.01872; details fetched from arXiv). Related
    Work: "FairGen also closes a training-free loop at sampling time,
    steering latent attributes of an image diffusion model toward
    demographic targets." TODO comment removed.
  - Body trims to pay for the above (all duplicates): §6 opener pointer
    sentences merged; §6 "Models that were already well correlated in
    aggregate improve in the tail."; §6 failure (i) closing "Calibration
    diagnoses the saturated decoder without repairing it." (Discussion
    says it); Discussion P2 "It corrects marginals only, so joint realism
    still depends on training." (failure case iv says it).
  - Appendix trims because the longer reference list pushed Table 10 off
    p. 15 and made 19 pp: App. C sub-floor closing "This result motivates
    ..." sentence; App. C untruncated closing two sentences (stated in the
    MIMIC-IV tail reading); App. E intro "Each table is preceded by a
    short reading ..."; App. E eICU "This is the one cell noted in
    Section 6." folded into a parenthetical.
- **Build**: 18 pp, 0 overfull, 0 undefined; body ends on the last line
  of p. 8 ("...we tested."), References p. 9, App. A p. 10; float map
  back to Tables 9+10 p. 15, 11/12/13 pp. 16/17/18. Whole-file style
  greps clean (remaining "but"s: "rare but real", "cell but one", the
  abstract's "sharing, but"). Abstract 210 words (no cap per Andy).
- **Gotcha**: a lone `pdflatex` after `rm main.bbl` builds without the
  bibliography and gives a bogus 17-pp layout; always run the full
  pdflatex/bibtex/pdflatex/pdflatex chain before measuring pages.
- Andy confirmed ML4H 2026 has no Limitations-section requirement and no
  abstract word cap.

## STATUS 2026-09-10 (latest+12) — MedGAN saturation explained mechanically

- **User: "med doesn't seem to be well calibratable in figure 3, why is
  that? do we have a discussion for it" -> "yes mostly edit this
  discussion for medgan specifically."** Facts established from the runs
  (seed 0, MIMIC-III): real cohort 15.5 codes/patient (median 11); MedGAN
  reference 897 (median 818); MedGAN calibrated 402 (median 312); CorGAN
  calibrated 14.1 (same decoder family, lands on the real count). MedGAN
  biases pinned at $-C$: 99.6% (MIMIC-III), 99.9% (MIMIC-IV), 0.6% (eICU,
  viable). Actuator (medgan.py.diff) clamps $p$ to $[10^{-6}, 1-10^{-6}]$
  then $\sigma(\mathrm{logit}(p)+b)$: a saturated $p$ has logit $\approx
  14$, so $b=-4$ leaves it at 0.9999 and $b=-8$ at 0.997; only codes with
  $p \lesssim 0.98$ can be switched off at $C=4$. That is the plateau in
  Fig. 4 and why the $C$ sweep (App. C) helps monotonically without
  closing the gap. Five exact-match edits, all after line 200:
  - §4 "Saturation.": now says the generator maps latents to near-one
    decoder probabilities for most of the vocabulary, "a reference record
    carries hundreds of codes against about a dozen in the real cohort";
    **"viable" redefined** as "the decoder does not block calibration",
    with the two exceptions each given their own reason (MedGAN on the
    two MIMIC vocabularies: saturated; CorGAN CNN-AE: almost no support).
    No forward reference to the §5 actuator or clamp.
  - §6 Failure case (i): the mechanism, placed after the actuator is
    defined: "A code emitted with probability near one has a logit far
    beyond the reach of any bias inside the clamp, so on the MIMIC
    vocabularies almost every bias is pinned at $-C$, the loop halves the
    codes per record and then stalls, and raising the clamp helps
    monotonically without closing the gap (Appendix C)."
  - Discussion P2: "Where the decoder cannot express the tail at all, as
    in MedGAN's saturated generator" was the WRONG limit (MedGAN
    expresses everything and cannot express sparsity) -> "Where the
    decoder is saturated, as in MedGAN, or exposes no support, as in the
    CNN autoencoder, the loop diagnoses the limit and cannot repair it."
  - Fig. 3 caption: "pulls the cloud onto the diagonal and repopulates
    the tail **for the four viable generators. MedGAN's cloud only
    flattens, because its decoder is saturated (Section 4).**"
  - App. C clamp sweep: "This locates the failure in decoder saturation."
    -> "because a saturated probability sits beyond the reach of any bias
    inside the clamp (Section 6)".
- **Build**: 18 pp, 0 overfull, 0 undefined; body ends on the last line
  of p. 8 ("...we tested."), References p. 9; float map unchanged;
  rule-10 greps clean. Codes-per-record figures are stated in words only
  (rule 1); the exact counts live in this note, not the paper.

## STATUS 2026-09-10 (latest+11) — "decoder family predicts the direction" claim removed everywhere

- **User: "yeah just remove the decoder family part predicting anything."**
  Chosen over hedging with a MedGAN exception. Seven exact-match edits,
  two of them before line 200 (authorised by the "yeah" to the leftover
  list): Fig. 1 caption ("..., and the decoder family sets the direction"
  dropped); contribution 2 (", and its direction depends on the decoder
  family" dropped); Related Work ("we show that this choice predicts tail
  behavior" -> "Section 4 examines the tail behavior of each"); Table 1
  caption ("(which sets the direction of rare-code miscalibration,
  Section 4)" -> "(Section 4)"); Fig. 2 caption ("Each decoder family errs
  in its own direction (columns), and" dropped); §4 opener now just "We
  find that all five generators miscalibrate the tail."; Saturation
  paragraph ("so the decoder family does not predict it" dropped). The
  per-mechanism descriptions (truncation deletes, thresholding zeroes,
  sigmoid drifts either way, saturation inflates) stay as observations.
  The §4 title "Miscalibration by Decoder Family" was kept as an
  organising label (the paragraphs are still one per decoding mechanism).
- **Layout**: the cuts freed ~4 body lines, so References now starts at
  the foot of p. 8 (body still ends on p. 8); 18 pp, 0 overfull, float map
  unchanged. Note the front matter is now 200 lines, so "after line 200"
  = from `\section{Related Work}` at line 201.

## STATUS 2026-09-10 (latest+10) — story edits after line 200 (exception, "viable", failure case, Discussion cut, related work)

- **User: "What could improve the story via editing?" -> "yes fix" -> "with
  the 200 line boundary."** 22 exact-match edits, all after line 200;
  lines 1-201 byte-identical to before.
  - **MedGAN exception stated where the rule is claimed.** §4 opener now
    reads "the decoder family sets the direction of the error, with one
    exception that originates in training (MedGAN, below)"; MedGAN moved
    out of "Threshold decoding" into its own run-in head
    **"Saturation."** ("MedGAN shares CorGAN's decoder and errs the other
    way ... so the decoder family does not predict it").
  - **"viable" defined** at the end of the §4 "Saturation." paragraph (its
    first uses are the Fig. 2 caption and the §5 label-token paragraph, so
    §6 was too late): a cell whose decoder can express the tail; excludes
    MedGAN on the two MIMIC vocabularies and the CorGAN CNN-AE diagnostic.
    §6 opens "in every viable cell (Section 4)".
  - **Failure case (iii) owns the head-correlation cost**: "trades head
    correlation for tail mass. The cost is a few hundredths ... for GPT-2
    on MIMIC-IV and eICU and is largest for PromptEHR on eICU (Tables 3
    and 7, the eICU metric stack), where membership-inference F1 also moves further below
    chance." (PromptEHR eICU Pearson 0.944 -> 0.886 is the paper's largest
    regression; MIA F1 0.356 -> 0.241.)
  - **Discussion P1 (method restatement) deleted**; the Discussion now
    opens on "The fix works because ...". Also dropped from the body as
    duplicates: "Head-weighted metrics register none of this"; the
    Discussion "Tail mass by stratum is also the only metric ..." fill
    sentence; §6 "In tail mass, calibrated HALO sits close ..."; §4
    "Benchmarks on small or truncated vocabularies cannot observe it"
    (intro says it); §3 "eICU's vocabulary is small and head-heavy. The
    MIMIC vocabularies ..."; §3 "The metric stack therefore never sees
    model internals"; Related Work "We use discriminator-, distance-, and
    task-based metrics ..."; §5 rounds analysis sentences (kept in App. C,
    now pointed to).
  - **Related Work differentiation**: Menon logit adjustment is static, "a
    generator needs the adjustment tuned in closed loop, because
    co-occurrence coupling and truncation change what each bias does";
    CGM (smith2025cgm) "shares our goal ... from measured feedback and
    reaches it by fine-tuning one model family. We keep the checkpoint
    fixed and act on the sampler ..." + the three ingredients (pooled
    sub-floor band, calibrated label token, bias before truncation).
    **FairGen (arXiv:2503.01872, EMNLP 2025) still uncited** — no bib
    entry; a `% TODO(Andy)` comment sits in the paragraph.
  - **Terms**: "The loop is a stochastic-approximation (Robbins-Monro)
    controller, and we use the two words interchangeably."; strata names
    mapped once in the §3 tail-mass item ("the deep tail is the bottom
    5%, the tail is the bottom half, the mid-band is the middle 25-75%,
    and the head is the top quartile"). Seeds convention left as is:
    digits in captions ("3 sampling seeds"), words in prose.
- **Left for Andy (before line 200)**: abstract "Across all models, this
  restores rare-code mass" (§6 says "every viable cell"); abstract
  describes the loop twice in consecutive sentences; abstract "GAN
  threshold decoding removes the tail entirely" + contribution 2 + Fig. 1
  caption state the decoder-family rule without the MedGAN exception;
  intro "a short sampling-time loop can repair" (not MedGAN); Fig. 1
  caption "published decoding" (everything else says "reference");
  "(over-and under-emission)", "We proposed", "reproducibility .".
- **Build**: 18 pp, 0 overfull, 0 undefined; body ends on the last line
  of p. 8 ("...for every generator we tested."), References p. 9; float
  map identical to latest+9. Rule-10 greps clean.

## STATUS 2026-09-10 (latest+9) — notation-before-use, captions name the table, Figure 4 relabelled

- **User: "any other things we missed? e.g. notation being introduced
  before usage / confusing phrasing. table titles should be clear and
  exactly what the tables is supposed to be showing."** 26 more
  exact-match edits after line 200; lines 1-200 and table bodies untouched.
  - Notation now defined at first use: $\pihat_c$ / $\pistar_c$ in the §3
    tail-mass item (were first defined in §5); TSTR expanded
    ("train-on-synthetic, test-on-real (TSTR)", never expanded before);
    $\eta_k$ and $C$ named in the §5 defaults sentence ("a fixed step size
    $\eta_k = \eta = 0.7$, clamp $C = 4$"); $V$ named ("over the
    vocabulary $V$"); AE/AR expanded in the Table 1 caption; "reference"
    decoding defined in the §3 protocol closer ("evaluate the fixed
    checkpoint under its published decoding (``reference'') and under
    calibrated decoding") instead of first appearing in the Fig. 2 caption.
  - **Figure 4 left panel was mislabelled.** `calib_hooks.BaseActuator.
    tail_mask` returns all-ones, so `pi_hat_tail_mean/pi_star_tail_mean`
    in `calib_trace.json` is the mean over ALL codes, i.e. the
    full-vocabulary mass ratio (round-0 values 2.15 / 1.12 / 0.38 / 75 /
    0.93 match Table 7's "full" reference column, CorGAN under Bernoulli).
    Prose, caption, and `make_figs.py::fig_trace` (title "Emitted mass
    converges toward real", y-label "(all codes)") now say
    full-vocabulary; only `fig_trace.pdf` was regenerated (longehr env,
    same page size). "The bias each controller applies (right)" -> "The
    mean absolute bias (right)".
  - Phrasing: "synthetic actuator" -> "simulated decoder"; "thresholding
    deletes them exactly" -> "Truncation deletes almost all of them, and
    thresholding deletes all of them"; "emitted/training" in prose ->
    "emitted over training" (ratio label form kept only inside the
    auto-generated table headers).
  - **Captions name what the table shows** (rule from paper1, 2026-09-10
    evening, now applied here): Tables 2/3/8 "Full metric stack on X under
    reference and calibrated decoding, mean ± s.d. ..."; Table 4/6
    "Prevalence Pearson and per-stratum prevalence-mass ratios for/under
    ..."; Table 5 "... under reference and calibrated decoding on each
    dataset, ..., against the real training rate"; Tables 7/9/10 "...
    (emitted over training, 1.0 ideal) on X: the exact values behind the
    top/middle/bottom row of Figure 2, plus ..."; Tables 11-13 "Per-seed
    values of the full metric stack on X ... behind the mean ± s.d. entries
    of Table N". Finding sentences dropped from the Table 4/6/8/9/10
    captions (all already stated in the App. C/E prose). Table 3's HALO
    "batch-size pathology" sentence -> "HALO's cells use the sampler
    batch-size fix of Appendix D".
  - Body-length offsets for the added definitions: Discussion P1 lost the
    "each hook is a few lines behind a keyword argument" clause (duplicate
    of §5), §5 lost "(examined below)", §4 opener no longer re-defines
    "reference".
- **Not fixed (before line 200, out of scope by instruction)**: abstract
  "(over-and under-emission)" missing space; intro "We proposed" (tense);
  intro contribution 3 "reproducibility ." stray space; intro says
  "train-on-synthetic/test-on-real (ML utility)" without the TSTR acronym
  (now defined in §3).
- **Build**: 18 pp, 0 overfull, 0 undefined; body still ends on the last
  line of p. 8, References p. 9; float map identical to latest+8.
- **User (follow-up): "can we use ML Utility to replace TSTR".** Done:
  the term is "ML utility" everywhere (metric-stack item, §5/§6/App. C/E
  prose, and the utility column header "ML utility $\Delta$ $\downarrow$"
  in every inlined table). The header label was also changed in
  `code/make_tables.py` (line 46) and `code/make_supp.py` (line 239) so
  regenerated tables match; the metrics.json key stays `TSTR_Difference`.
  The intro's "train-on-synthetic/test-on-real (ML utility)" (line 185)
  already defined the term and was left as is.

## STATUS 2026-09-09 (latest+7) — house style applied to the appendix

- **User: "the style guidelines also apply to the appendix."** The rule-10
  greps were already clean file-wide, so this pass hunted the tells the
  greps miss, appendix only (body untouched):
  - App. B: the arrow pipeline `train -> calibrate -> generate -> eval`
    and `model x dataset x seed` are now words; "Protocol constants" and
    "Compute" were fragment chains with punchline colons and are now
    sentences; "chunk-by-chunk" -> "in chunks"; "prevalence/tail-mass"
    -> "prevalence and tail-mass".
  - App. C: "PromptEHR/MIMIC-III" -> "PromptEHR on MIMIC-III"; the
    parenthetical "(reference and pooled rows: mean over 3 seeds; the two
    ablations: 1 seed)" is a sentence; "$K$-invariant" -> "insensitive to
    $K$"; "single-patient-prevalence codes" -> "codes with single-patient
    prevalence"; "X, while Y" contrast pivots split into two sentences in
    the sub-floor, untruncated, and controller-constants paragraphs and
    in the Table 4 and Table 6 captions; "well above" -> "above".
  - App. D: both "vanilla" -> "reference" (the paper's word); the set
    notation "{vanilla, calibrated} x 3-seed" -> "two-decoding,
    three-seed protocol"; "calibrate-and-generate seed chain" -> plain
    words.
  - App. E: "far higher/far below/far less/far closer" intensifiers
    removed (the NNAAR gap is not an order of magnitude for PromptEHR, so
    plain "higher"); "probe rows carry the mechanism" -> "isolate";
    "while" contrasts in the Table 7 and Table 10 captions and the eICU
    stack paragraph made direct; MIMIC-IV seeds colon -> period;
    "seed-invariant" (coined) -> "identical across seeds".
- **Build**: 18 pp, 0 overfull, 0 undefined; body still ends on p. 8,
  References p. 9; float map unchanged from latest+5/+6.
- New appendix audit to add to rule 10 (run on the post-`\appendix` slice
  with table bodies skipped): `grep -oE '[A-Za-z]+-[A-Za-z]+(-[A-Za-z]+)*'
  | sort | uniq -c` and eyeball for coined compounds; `grep -n
  '\\to\b\|\\{\|[A-Za-z]/[A-Z]'` for arrows, set braces, and slash
  pairs; `grep -n -i -w 'far\|well\|vanilla'`; `grep -n ':'` on
  non-caption prose for punchline colons.

## STATUS 2026-09-09 (latest+6) — appendix prose de-numbered (rule 1 now global)

- **User: "do an editing pass. all analysis of results should NOT refer to
  the actual numbers in the tables, only qualitative observations unless
  it's VITAL to the discussion. but this should be absolutely minimal."**
  Rule 1 extended from body to the whole paper (see the amended guideline
  above). Body was already clean; the pass rewrote App. C (sub-floor,
  label-token, untruncated decoding, controller constants) and all seven
  App. E per-table readings (eICU stack, three tail-mass, three seeds
  paragraphs) in words, plus: §4 "two to four orders of magnitude" →
  "orders of magnitude"; Fig. 4 caption "≈1" → "the real mass"; Table 9
  caption "at most 1%" → "almost none"; App. D CNN-AE "≈0.004" → "near
  zero"; §6 head "Joint realism, privacy, and utility." → "Joint realism,
  privacy, utility." (4 words, rule 6). Kept digits: protocol constants,
  dataset facts, e^8 clamp headroom, compute, HALO throughput.
- One factual slip fixed on the way: the eICU tail paragraph said MedGAN
  was "within 10% in every stratum above the bottom 5%", but bot-25% is
  0.593; now "within about a tenth in every stratum from the bottom half
  up".
- Masked-label ablation values (0.016/0.584/0.214/0.463 on MIMIC-III,
  0.101/0.045/0.000/0.020 on MIMIC-IV; seed 0) appear in NO table, so the
  paragraph now says "not tabulated" and states them in words. If a
  reviewer wants them, add masked rows to `tables/death_rates.tex` via
  make_tables.py rather than re-typing digits into prose.
- **Float plumbing**: the label-token paragraph first came out a few lines
  longer, which deferred Table 5 to p. 12 and cascaded to 19 pp. Fixed by
  (i) tightening the three App. C paragraphs back to length and (ii)
  moving three `table*` blocks earlier in the source with comments, same
  trick as Tables 2-3: Table 5 (death rates) now sits right after Table 4,
  Table 6 (sweeps) right after Table 5, Table 11 (MIMIC-III seeds) right
  after Table 10. Table numbering unchanged.
- **Build**: 18 pp, 0 overfull, 0 undefined; body still ends on the last
  line of p. 8 ("...every generator we tested."), References p. 9, App. A
  p. 10. Float map identical to latest+5: p. 11 Tables 4+5, p. 12 Table 6,
  p. 14 Tables 7+8, p. 15 Tables 9+10, p. 16 Table 11, p. 17 Table 12,
  p. 18 Table 13. Rule-10 audit clean; whole-file numeric audit clean.

## STATUS 2026-09-09 (latest+5) — Discussion is plain paragraphs (no run-in heads)

- **User: "don't have subsections in the discussion".** The five
  `\paragraph{}` heads (One bias vector / Why it works / Cost and scope /
  Evaluation practice / Contribution) are gone; each paragraph's opening
  sentence now carries its topic: "The whole intervention is one vector
  with an entry per code, ..."; "The fix works because every failure in
  Section 4 is introduced at the decoder and the correction acts there.";
  "The cost is five small sampling batches, ..."; "The finding itself
  depends on evaluating every model the same way."; "To our knowledge, no
  earlier method restores ...". Content otherwise unchanged; the body
  still ends on the contribution sentence.
- Dropping the heads freed ~4 lines and References slipped back onto
  p. 8, so the evaluation paragraph gained one sentence: "Tail mass by
  stratum is also the only metric in the stack that separates the
  sub-floor policies of Section 5, which aggregate correlation cannot
  tell apart (Appendix C)." (backed by `tab:ablation-subfloor`: Pearson
  0.949-0.960 across all policies while bottom-half mass is 0.316 vs
  exactly 0).
- **Build**: 18 pp, 0 overfull, 0 undefined, 0 errors; body ends on the
  last line of p. 8 ("...every generator we tested."), References p. 9,
  App. A p. 10. Float map unchanged (Fig. 2 + Table 1 p. 4, Figs. 3-4
  p. 6, Tables 2-3 + Results p. 7). Rule-10 audit clean. Zero slack.

## STATUS 2026-09-09 (latest+4) — Figure 2 now lands on the Section 4 page

- **User: "move figure 2 to main text".** Figure 2 (`fig:mass`) was
  already a body float, but it landed at the top of p. 5 while all of
  Section 4 (which discusses it) sat on p. 4. Read as: put the figure on
  the page of the text that discusses it.
- **Fix (float plumbing, same trick as Tables 2-3)**: the `figure*` block
  now sits in the source right after Table 1 in §3.1 (before
  `\subsection{Datasets and Protocol}`, with a comment), so it is
  encountered on p. 3 and lands at the top of p. 4 together with Table 1
  (Table 1 above Figure 2, then the §4 heading and its opening "Figure 2
  shows the central diagnostic" directly beneath the caption;
  `\dbltopnumber` 3 / `\dbltopfraction` 0.95 allow the pair). Figure numbering is unchanged (hero 1, mass 2, scatter 3,
  trace 4).
- **Side effect and recovery**: the two-float p. 4 cost ~4 body lines and
  briefly pushed the Contribution paragraph onto p. 9 (19 pp). The
  preamble now also sets `\dbltextfloatsep` 13pt (class default 20pt)
  and `\dblfloatsep` 8pt (default 12pt), matching the single-column
  skips; that recovered ~12 lines, so the two sentences cut earlier for
  length were restored: "Why it works." again ends with the MedGAN
  "diagnoses the limit and cannot repair it" sentence, and "Cost and
  scope." again says "for the largest generator" and that the target is
  an input that can be pointed at a label or subgroup rate other than the
  training one (not evaluated).
- **Float map now**: p. 2 Figure 1; p. 4 Figure 2 + Table 1 + §4 start;
  p. 6 Figures 3 + 4; p. 7 Tables 2-3 + Results; p. 8 Discussion ending on
  the Contribution sentence at the last line; References p. 9; App. A
  p. 10. 18 pp, 0 overfull, 0 undefined, 0 errors. Rule-10 audit clean.
  Zero slack.

## STATUS 2026-09-09 (latest+3) — Body ends on a contribution sentence; Limitations moved to the appendix

- **User: "make sure that the end has a sentence that qualitatively
  emphasizes the novelty and contribution of the paper. move limitations
  to appendix."**
- **Limitations** is now **Appendix A** (`app:limitations`, text
  unchanged; the old `sec:limitations` label is gone and nothing
  referenced it). Appendix letters shift: B Reproducibility, C Controller
  Ablations, D Implementation Deviations, E Additional Tables; every
  pointer is by `\ref`, so no literal letters needed updating. The
  Discussion's "Why it works." paragraph ends with "Appendix A lists the
  remaining limitations." so the body still points at them.
- **Closing paragraph** `\paragraph{Contribution.}` ends the Discussion
  and the body: "To our knowledge, no earlier method restores rare-code
  prevalence across sigmoid, softmax, and threshold decoders without
  retraining, and none has been tested at full vocabulary resolution
  under one protocol for every family in use. The contribution is a
  change of where rare-code fidelity is repaired. A property that has
  been pursued through architecture and training becomes a sampling-time
  setting, one vector tuned with five small batches, for every generator
  we tested." (Priority claim is scoped to "across all three decoder
  families without retraining", which Related Work supports: CGM-style
  sampling-time calibration is single-family, RLTF-style fixes fine-tune.)
- **Abstract** gains a matching penultimate sentence: "Rare-code fidelity
  thereby becomes a setting of the sampler, corrected after training for
  every family of generator we tested." before the release sentence
  (~215 words, digit-free).
- Room freed by the move (~11 lines) paid for the closing paragraph, the
  abstract sentence, the pointer clause, and restoring "no change to the
  checkpoint" in "One bias vector.".
- **Build**: 18 pp, 0 overfull, 0 undefined, 0 errors. Body ends on p. 8
  with the Contribution paragraph's last line ("...every generator we
  tested."), References open p. 9, Appendix A (Limitations) + B on p. 10,
  Appendix E on p. 13. Rule-10 audit clean (same two class-option `-`
  lines, same pre-existing 5-word head). Zero to two lines of slack.

## STATUS 2026-09-09 (latest+2) — Discussion rewritten around the calibration story; abstract in the NeurIPS register

- **User: "the discussion should be rewritten to emphasize the story about
  the calibration, how simple it is, and reemphasize the abstract like a
  neurips paper."**
- **Abstract** (still digit-free, ~190 words) now runs problem → finding →
  insight → method → result → release: rare codes are where generators
  fail; five generators under one protocol (splits/discriminator/privacy/
  TSTR in a parenthesis) on the three datasets; every model miscalibrates
  and the decoder family sets the direction (one enumerating colon, the
  three families); "Because the error is introduced at the decoder, we fix
  it there."; one per-code bias + the loop in plain words; "five rounds
  and needs no gradients, no retraining, and no auxiliary network"; "The
  same hook, a few lines behind a keyword argument, attaches to all five
  architectures and restores rare-code mass while leaving joint realism,
  privacy, and downstream utility intact or improved."; release sentence.
- **Discussion** restructured into four run-in paragraphs, in this order:
  "One bias vector." (the whole intervention is one vector + a loop from
  five small samples; no auxiliary network, no gradient; same step size,
  clamp, and round count everywhere; each hook a few lines behind a
  keyword argument; a loop is needed because of co-occurrence coupling and
  two rounds recover most of the tail); "Why it works." (every failure is
  introduced at the decoder and the fix acts there; the viable generators
  have learned the rare codes and truncation/thresholding/sigmoid drift
  suppress or inflate them while head-weighted metrics register none of
  it; the bias undoes the damage where it is done and leaves the learned
  model untouched; marginals only, so joint realism still depends on
  training); "Cost and scope." (unchanged); "Evaluation practice."
  (merges the old "Unified protocol." and the recommendations from the
  old "Decoding choices.": per-family evaluation would read GPT-2/CorGAN
  as success, the shared protocol shows the rare half is missing;
  recommend tail mass by stratum, Bernoulli over threshold decoding,
  calibrate before retraining). The old "Decoder-level correction." and
  "Decoding choices." heads are gone. The MedGAN "diagnoses the limit and
  cannot repair it" sentence was cut again for length (Results (i) says
  it); the "spending five small sampling batches on calibration" clause
  went too (Cost and scope says it).
- **Fit iteration**: first draft overflowed p. 9 by 4 lines, then 2; the
  trims above brought the body back to the LAST line of p. 8 (Limitations
  "...formal guarantees."), References open p. 9. 18 pp, 0 overfull,
  0 undefined, 0 errors. Rule-10 audit clean (same two class-option `-`
  lines, same pre-existing 5-word head, no body `\emph`, no raw result
  numbers in body prose, abstract digits are model/dataset names only).
  **Zero slack.** Pre-rewrite source backed up in the session scratchpad
  only (`main.tex.pre_discussion_rewrite`).

## STATUS 2026-09-09 (latest+1) — Discussion filled to the end of p. 8; appendix tables each get a reading

- **User: "add more discussion to fill out 8 pages. also add short
  qualitative discussions to each table in the appendix instead of just
  throwing them all in there."**
- **Discussion**: new `\paragraph{Cost and scope.}` between "Decoding
  choices." and "Unified protocol." (five small batches, minutes for the
  GANs and hours for the AR models, against a day of retraining, pointer
  to App. A; the hook is not diagnosis-specific, any per-code probability
  decoder exposes the same actuator). The slack after the refocus pass
  was only ~5 lines, so the paragraph was compressed twice and the
  "Decoder-level correction." paragraph lost its closing MedGAN sentence
  (it duplicated Results (i)). A longer version that also said the target
  is an input and can be pointed at a label/subgroup rate ("which we have
  not evaluated") did not fit; re-add if a trim elsewhere frees ~3 lines.
- **New Appendix D "Additional Tables" (`app:tables`)** replaces the
  one-sentence "Additional tables." pointer that sat under Implementation
  Deviations. It keeps the pointer sentence and then gives each of the
  seven tables a run-in paragraph placed before the float, numeric as
  appendix prose may be: "eICU metric stack." (sigmoid/threshold decoders
  gain, softmax models give up head correlation while tail improves, TSTR
  gaps < 0.01 everywhere, NNAAR far higher on eICU for every model
  because ~4.5-code records have close neighbours and calibration lowers
  it in every cell, PromptEHR MIA below chance before and after);
  "MIMIC-III tail mass." (probe rows carry the mechanism: untruncated
  GPT-2 within 5% in the bottom half; PromptEHR's full ratio 0.343 means
  a third as many codes per patient, a length shortfall a per-code bias
  corrects only partly; fixed vs damped vs untruncated calibration;
  calibrated MedGAN a flat 22-38x at the clamp; CorGAN zeros → 0.95-1.34;
  CNN-AE rows near zero); "MIMIC-IV tail mass." (calibration alone
  weakest for softmax, truncation sets the support and the bias the
  frequencies; HALO residual sits in the sub-floor pooled band; CorGAN
  slightly over; MedGAN reduced < 2x); "eICU tail mass." (full mass within
  2x except CorGAN but the bottom half is still lost by softmax and
  threshold decoders, so truncation/thresholding delete the tail at every
  depth and only the tail's mass share changes; HALO under-emits by a
  third to a half, opposite sign to MIMIC-III; MedGAN within 10% above the
  bottom 5%); "MIMIC-III seeds." (spreads: ρ ≤ 0.02, disc ≤ 0.01, widest
  in TSTR/MIA; direction consistent in all seeds for HALO/PromptEHR/MedGAN
  incl. MedGAN's TSTR worsening; GPT-2 head cost and CorGAN TSTR change are
  within seed noise; CNN-AE reference row is one seed, empty records);
  "MIMIC-IV seeds." (tightest: TSTR ≤ 0.003 except MedGAN, ρ ≤ 0.01; GPT-2
  ρ drop and NNAAR rise consistent across seeds, HALO NNAAR rises from ~0,
  both stay below PromptEHR's reference; MedGAN TSTR gain largest and
  noisiest, disc 1.000 every seed); "eICU seeds." (widest spread, in NNAAR
  and MIA; HALO/MedGAN NNAAR ranges overlap so their improvement is within
  noise, PromptEHR/CorGAN halve with no overlap; PromptEHR calibrated ρ is
  the widest correlation cell; TSTR/disc ≤ 0.005). Every number was
  checked against the inlined table blocks.
- **Build**: 18 pp, 0 overfull, 0 undefined, 0 errors. Body ends on the
  LAST line of p. 8 (Limitations "...formal guarantees."), References open
  p. 9, App. A p. 10, App. D p. 13. **Zero slack again**; any body
  addition needs an equal trim. Rule-10 audit clean (same two class-option
  `-` lines, same pre-existing 5-word head, no body `\emph`, no raw
  result numbers in body prose).

## STATUS 2026-09-09 (latest) — Refocused on the calibration fix; PyHealth de-emphasized (rule 11)

- **User: the main contribution is the simple calibration fix; de-emphasize
  PyHealth and make the abstract, intro, Discussion, and the paper as a
  whole revolve around it.** Edits to `latex/main.tex`:
  - **Title** "Benchmarking and Calibrating Rare-Code Fidelity in Synthetic
    EHR Generation" → **"Training-Free Rare-Code Calibration for Synthetic
    EHR Generators"**; running head "Training-Free Rare-Code Calibration".
    (Revert to the old `\title` line if the user prefers the benchmark
    title; nothing else depends on it.)
  - **Abstract** rewritten around the fix: failure = frequency error at the
    decoder; the correction = one per-code bias tuned by the loop (stated
    in plain words); the protocol is introduced as "to measure the failure
    and the fix"; family directions kept; PyHealth gone (two mentions),
    closing sentence releases "calibration hooks, generator integrations,
    and evaluation harness". Still digit-free (rule 2).
  - **Keywords** reordered: calibration second, benchmarking last.
  - **Data and Code Availability** drops "as an open-source extension to
    PyHealth".
  - **Intro** ¶1 loses the "Comparing them is hard, because reference
    implementations pin incompatible dependencies ..." sentence (Related
    Work already says it) and ends by stating the weakness is a decoder
    frequency error a sampling-time loop repairs; ¶2 opens "The weakness
    sits in the tail"; ¶3 drops the two research questions and opens with
    "The whole fix is one per-code bias on the decoder logits" + the loop
    in plain words, then "To measure the failure and the fix, we evaluate
    five generators under one protocol". **Contributions 4 → 3, reordered:
    Calibration method / Empirical finding / Benchmark**; the Software
    item is folded into Benchmark as one sentence ("released ... every
    table regenerates from disk with one script"); no `\citep{yang2023pyhealth}`
    in the list.
  - **Related Work**: "Calibration and guidance" now precedes "Benchmarking
    and reproducibility"; the latter names PyHealth once, parenthetically
    ("We reimplement all five generators on one maintained library
    (PyHealth, \citealp{yang2023pyhealth}) ..."), and loses the
    "maintained, unit-tested substrate" sentence.
  - **§3 retitled "Generators and Protocol"** (label `sec:benchmark`
    unchanged); §3.1 "each implemented behind one training and sampling
    interface" (no PyHealth).
  - **Discussion reordered and refocused**: new first paragraph
    "Decoder-level correction." (failure and fix both live at the decoder;
    one bias vector, five small batches, no gradients; corrects marginals
    only so joint realism still depends on training; MedGAN saturation is
    diagnosed, not repaired); "Decoding choices." unchanged except the
    closing sentence ("ships with the released code", no PyHealth PR);
    "Unified protocol." moved last and loses the "closes three recurring
    gaps" MLHC-rebuttal sentence.
  - **Appendix A "Generator integration."** keeps the substrate: "The five
    generators are implemented as modules of the PyHealth library
    \citep{yang2023pyhealth}". Body PyHealth mentions: 1 (Related Work);
    appendix: 2. Was 9.
- **Build**: 18 pp, 0 overfull, 0 undefined, 0 errors. Body ends on p. 8
  and **References now open on p. 8** (right column, below Limitations);
  the reframing is net shorter by roughly a dozen lines, so the zero-slack
  budget has a little room again. Rule-10 audit clean (the two `-` hits are
  the class-option strings on lines 22-23; the one 5-word head is the
  pre-existing "Joint realism, privacy, and utility."; all `\emph{}` are
  structural, appendix only). Body-number audit: only model/dataset names.
- The plan's "The story", "Working title", and "Contributions / story"
  sections below are revised to match (the original text is kept in
  strikethrough where it was the user's own framing).

## STATUS 2026-09-09 (late) — Numbers-to-trends editing pass (rule 1 hardened)

- User: "always defer to general observations rather than citing raw
  numbers". Scanned every body line with a digit (intro → Limitations):
  the only raw RESULT values left were the K-sweep figures in §5 "Number
  of rounds" (0.55 / 0.83 / 0.20, 0.20, 0.61), now "one round recovers
  about half of the missing bottom-half mass, a second round recovers most
  of it, and further fixed-step rounds overshoot and oscillate" (the exact
  values stay in Appendix `tab:ablation-sweeps`). Also: "within a quarter
  of the real mass" → "close to the real mass"; "Across all fifteen cells
  we observe neutrality or improvement" → "Across the viable cells"
  (MedGAN/MIMIC-III TSTR worsens, so "fifteen" was an overstatement).
- Everything else with digits in the body is allowed by rule 5: dataset
  sizes, protocol constants (η, C, K, n_cal, n_gen, 1,000 test patients,
  π* ≈ 2.7e-5 resolution argument), metric definitions (0.5 ideal, → 0),
  and "mean over 3 seeds" in captions. Appendix prose stays numeric.
- Build unchanged: 18 pp, body ends p. 8, References p. 9, 0 overfull.

## STATUS 2026-09-09 (night) — Prevalence metrics rescored against the held-out test split (fixes the open item below)

- **User: "sure fix".** Chosen fix = make the numbers match the paper's
  claim. `eval_lib.calculate_all_metrics` now scores
  `Prevalence_{Pearson,R2,RMSE,Jaccard}` against `test_ehr` (1,000 held-out
  patients) and keeps the training-referenced values under `*_train` keys
  with `prevalence_reference: "test"`. Documented as the second vendored
  deviation in README_deps.md.
- **`code/rescore_prevalence.py` (new, one-off)** walked all 645
  `results/eval/**/metrics*.json` (129 full-vocab + 516 bot-% files; 4 runs
  had no eval dir). For every file it first recomputed the TRAIN-referenced
  values via the same explode/split/count path as `eval_ehr` and required
  |diff| ≤ 1e-6 against the stored numbers before writing: 645/645
  reproduced, 0 mismatches. Then overwrote the main keys with the
  test-referenced values and rebuilt `results/eval/aggregate_metrics.csv`
  (645 rows). Per-file before/after log:
  `results/analysis/prevalence_rescore_2026-09-09.csv`. Runtime ≈ 12 min
  (MIMIC-IV explode dominates). stdout is block-buffered when backgrounded;
  progress = count of files containing `"prevalence_reference": "test"`.
- **Effect (3-seed means, Pearson train → test):** small, uniformly a few
  thousandths to ~0.01 lower: HALO mimic 0.618→0.608 / calib 0.972→0.962;
  GPT-2 mimic 0.977→0.971 / 0.975→0.967 / sqrt 0.995→0.987; PromptEHR mimic
  0.772→0.786 / 0.967→0.958; CorGAN mimic 0.996→0.990 / 0.997→0.989; MedGAN
  mimic 0.366→0.355 / 0.460→0.448 (R² -449→-426, still clipped `<0`).
  MIMIC-IV and eICU analogous. Story unchanged. Two prose claims needed
  qualification: eICU GPT-2 R² now falls (0.940→0.899) instead of staying
  flat, so "the softmax models' R² climbs" → "on both MIMIC vocabularies";
  GPT-2 damped-schedule Pearson (0.987) is below CorGAN (0.989/0.990), so
  "best correlation in the benchmark" → "highest correlation of any
  autoregressive model" (it was already below CorGAN's 0.997 before).
- **Tables regenerated + synced** (`make_tables` → `make_supp` →
  `sync_tables`; 12 blocks refreshed): main_{mimic,mimic_iv,eicu},
  seeds_{...}, ablation_subfloor, ablation_sweeps changed (Pearson/R²
  columns only); tail_* and death_rates identical. Hard numbers in appendix
  prose updated: sub-floor Pearson range 0.959--0.971 → 0.949--0.960;
  "family-best prevalence Pearson (0.994)" → 0.983. Table sub-headers and
  captions now say "emitted/training prevalence-mass ratio" instead of
  "emitted/real" so the reference split is explicit everywhere.
- **Wording**: §3 prevalence bullet unchanged (now true); §3 tail-mass
  bullet says the ratio is emitted over TRAINING prevalence mass and why
  (1,000 test patients cannot express single-patient codes); §5 "all
  fidelity scores use held-out test prevalence" → "the prevalence
  correlations are scored against held-out test prevalence".
- **Build after all of the above**: 18 pp, 0 overfull, 0 undefined; body
  ends p. 8 (Limitations' last line), References open p. 9. The tail-mass
  explanation and the two qualified claims cost ~5 lines, recovered by
  trims: Results table-pointer sentence merged (exact + per-seed values
  → one Appendix range), Failure-case (ii) shortened, eICU "consists
  mostly of" → "is mostly", Datasets sentence and Generators sentence
  tightened, PyHealth-PR sentence loses its "so any future generator
  ..." clause, Limitations loses "from a fixed checkpoint and exclude
  training variance" (now "seeds only"). Zero slack again.
- Known remaining overstatement (flagged to user twice, not changed):
  Results "Across all fifteen cells we observe neutrality or improvement"
  for TSTR/privacy/joint; MedGAN/MIMIC-III TSTR Δ worsens 0.152 → 0.176.
  "Across the viable cells" would be accurate and is length-neutral.

## STATUS 2026-09-09 (evening) — Prevalence R² clipped at zero; scoring-split discrepancy found

- **User question: why are MedGAN's "correlation" numbers far outside
  [-1, 1]?** Answer: the `Prev. R²` column is sklearn `r2_score(real, syn)`
  on the LINEAR prevalence scale (coefficient of determination, unbounded
  below), not ρ². Probe (`r2_probe.py`, session scratchpad; MedGAN mimic
  seed 0): SS_res/SS_tot = 453 → R² = -452.2, with 95% of SS_res coming
  from top-quartile codes (largest absolute prevalences); the tail is
  over-emitted ~200× in relative terms but is negligible in absolute
  squared error. CorGAN is in range (0.98); the CorGAN (CNN AE) 0.000 rows
  are the empty-records degenerate case (`n_sy == 0` → all zeros).
- **Decision (user): clip R² at zero in the paper.** Implemented in three
  places so regeneration keeps it: `make_tables.py` (`CLIP_AT_ZERO`,
  `fmt_pm(..., key=)` prints `$<0$` when the seed-mean is negative),
  `make_supp.py::write_seed_table` (per-seed rows print `$<0$`), and
  `latex/main.tex` (20 cells patched in place: 5 mean±sd cells in Tables
  2-3, 15 per-seed cells in Tables 11-12). Verified: regenerating all six
  main/seed tables to a scratch dir gives blocks IDENTICAL to the inlined
  ones. Prose: §3 metric bullet now defines R² ("coefficient of
  determination on the linear prevalence scale; the tables clip it at zero
  and print <0"); Table 2 caption says "R² is clipped at zero"; Results
  "far below zero" → "below zero". No other prose cited an R² value.
- Body budget: the definition cost ~2 lines, recovered by trims (Discussion
  "three recurring gaps" sentence shortened, §4 opener, label-token and
  rounds pointers, Decoding-choices recommendation). Body ends p. 8,
  References p. 9, 18 pp, 0 overfull.
- **RESOLVED later the same night (see the entry above): prevalence Pearson/R² were scored
  against the TRAINING split, not the 1,000 held-out test patients.**
  `eval_lib.calculate_all_metrics` (line ~795) passes `train_ehr` to
  `compute_prevalence_metrics`; the probe reproduces the per-seed table to
  3 decimals vs train (MedGAN s0: ρ 0.365 / R² -452.21) and not vs test
  (0.354 / -429.7). `tail_mass.py` also uses training prevalence as the
  reference. The paper claims the opposite in the §3 metric bullet ("held-out
  test patients (never the calibration target)") and in §5 ("all fidelity
  scores use held-out test prevalence, so the controller never sees the
  quantity it is scored on"). Cheapest honest fix: recompute ρ/R² vs test
  from the saved synth.csv files (no GPU, minutes) and regenerate the
  tables (numbers barely move); keep tail mass vs train (1,000 test
  patients cannot express single-patient codes) and say so in the text.
  Alternative: reword the claims to "training prevalence".

## STATUS 2026-09-09 (later) — Figure 4 promoted to the main text; story-first readability pass; de-LLM pass 2

- **Figure 4 (calibration traces, `fig_trace.pdf`) now lives in §5** (user
  request), placed in the source right after the "Actuators" paragraph.
  `make_figs.py::fig_trace` restyled to the house figure convention: panel
  titles "Tail mass converges toward real" / "Bias each decoder needs"
  (no (a)/(b)), thin vertical rule between the panels (`Line2D` at the
  midpoint of the two axes after `tight_layout`). Regenerated with the
  longehr env via a scratchpad runner that calls `fig_trace` only (the
  other three PDFs untouched). Caption and the two §5 pointers now say
  Left/Right and drop "Appendix".
- **Float plumbing**: the ML4H class leaves the double-column caps at their
  defaults (`\dbltopfraction` 0.7, `\dbltopnumber` 2), which is why
  Figure 4 could not share p. 6 with Figure 3. Preamble now sets
  `\dbltopfraction{0.95}` and `\dbltopnumber{3}`. Tables 2-3 moved in the
  source to just before `\paragraph{Sub-floor codes.}` (they must be
  *encountered* on p. 6 to land on top of p. 7; a `[t]` double float
  never lands on the page it is met on).
- **Resulting layout (18 pp, 0 overfull, 0 undefined)**: p. 5 Figure 2;
  p. 6 Figures 3 + 4 with a few lines of §5; p. 7 Tables 2-3 + §5;
  p. 8 Results, Discussion, Limitations, filled to the last line;
  References open p. 9. Body is at the 8-pp limit with **zero slack**; any
  further body addition needs an equal trim.
- **Story-first readability edits** (net length neutral after trims):
  intro now states the fix in plain words right after the two questions
  ("generate a small batch, count each code, nudge the code's logit by the
  log-ratio ... five rounds ... never retrained"); contribution 3 leans on
  that sentence instead of restating it; §5 opener says the whole
  correction is one bias vector and then names the controller; Results
  opens with the one-sentence headline ("in every viable cell the loop
  moves rare-code mass toward the real value and the rest of the stack
  holds or improves") before the table pointers.
- **De-LLM pass 2** (rules 3, 6-8 above): "measure-and-nudge" (2×) gone;
  "Three practices follow." → a recommendation sentence; "whereas" pivot
  split; "in principle", "substantially" (2×), "comfortably",
  "meaningfully" cut ("never degrades meaningfully" → "moves by at most a
  few points in either direction and improves in more cells than it
  worsens", checked against Tables 2-3 and 8: worst case GPT-2/MIMIC-III
  +0.033); "saturated plume" → "saturated cloud"; "decoders meet deep
  vocabularies" → "are used on"; "Comparing them remains difficult."
  merged. Headings shortened: §3.2 "Datasets and Protocol", §4
  "Miscalibration by Decoder Family", App. C "Implementation Deviations";
  paragraph heads "Label injection.", "Tail depth.", "Sub-floor codes.",
  "Unified protocol.", "Decoding choices.", "Untruncated decoding.",
  "HALO sampler throughput.". Audit (rule 10) clean.
- **Trims that paid for Figure 4** (~130 words): intro ¶1 tightened; K
  sweep paragraph shortened (numbers kept); step-size paragraph loses "We
  report both for GPT-2 on MIMIC-III"; "Marginal fidelity" loses its first
  sentence (now the Results opener); PyHealth-PR sentence shortened;
  sub-floor paragraph loses the PromptEHR anecdote (the ablation table
  carries it); Limitations' deviation sentence compressed.
- Backup of the pre-pass source in the session scratchpad only.
- **Figure 1 middle panel rebuilt (user: arrowheads invisible, steps too
  cramped, add structure).** Root cause: `_box` drew each box with
  `pad=0.02` beyond its nominal size and `_arrow` drew at zorder 2 with
  endpoints on the *nominal* edges, so every arrowhead sat under the next
  box. Now: `BOX_PAD=0.012`, `_edges()` returns the padded edges and all
  arrows start/end there; `_arrow` draws at zorder 6 (above boxes),
  `mutation_scale` 7.5, ink `INK`. Layout is computed from a gap budget
  (`gap=0.095` axes units ≈ 12 pt between padded edges) instead of
  hand-placed centres. Structure added: each pipeline arrow is labelled
  with what flows ("code logits", "samples", "per-code counts"); the bias
  box carries "the only thing tuned"; an exit arrow leaves the sampling
  box to the right ("after round 5: final dataset"); the return arc keeps
  "repeat 5 rounds" at the top-left; footer is one line ("no gradients,
  no retraining, five small batches"). Box texts: "trained generator
  (frozen)" / "add a per-code bias to the decoder logits" / "sample 2,000
  patients, count each code" / "compare each count with the training
  rate, nudge the bias by the log-ratio". Gotcha hit once: unpacking
  box edges into `r1`/`r2` clobbered the stage-rule x positions (rule
  vanished, stray rule inside the right panel); the loop now uses
  `up`/`down` tuples. Figure size unchanged (468 x 169 pt), so pagination
  is unchanged (body ends p. 8, References p. 9, 18 pp). Regenerated via a
  scratchpad runner calling `fig_hero` only (hero spectrum cache reused).
- Follow-up (user): every text label in Figure 1 now starts with a
  capital letter (box texts, arrow labels, annotations, footers, axis
  labels, legend entries: "Real data", "Published decoding", "After
  calibration", "Nothing emitted", "Diagnosis codes, common → rare",
  "Patients carrying the code"); titles were already capitalised. The
  exit label "After round 5: final dataset" is right-aligned at the arrow
  tip (x=0.985) instead of centred over the arrow, so it clears the
  sampling box; box width trimmed 0.56 → 0.54 for the right-hand labels.
  Figure size unchanged; build unchanged (18 pp, body ends p. 8).

## STATUS 2026-09-09 — Figure 1 rebuilt as a three-stage, letter-free hero with measured spectra

- **`code/make_figs.py::fig_hero` redesigned** (builds on the 00:19 three-stage
  version: plain-language stage titles, thin vertical rules, no (a)/(b)/(c)).
  Left: schematic kept, synthetic curves recoloured to the "published
  decoding" vermillion used everywhere in the figure. Middle: vertical flow
  now matches §5 step by step, trained generator (frozen) -> decoder logits
  + per-code bias (highlighted, the only thing that changes) -> generate
  2,000 patients and count each code -> nudge each bias toward the code's
  training rate, loop arc back to the bias box, "repeat 5 rounds"; footer
  states no gradients/no retraining and that the final dataset is generated
  with the last bias. Boxes no longer clip at the axes edge (`_box` sets
  clip_on=False); the unused `_flow` helper was removed.
  Right: two stacked rank-vs-prevalence spectra (real fill, published
  decoding, after calibration) for GPT-2 (truncated softmax) and CorGAN
  (0.5 threshold), MIMIC-III, mean over 3 seeds, 50 equal-count rank bins;
  "nothing emitted" tag sits below the floor line. HALO was deliberately
  not used here: its over-emission is a ~1.6x constant factor (plus a
  single spiky bin) that is invisible on a log prevalence axis.
- **Cache:** binned spectra in `results/analysis/hero_spectrum_mimic.csv`
  (`hero_spectrum()`, delete to recompute, ~15 s with the longehr env);
  the earlier `hero_curves.npz` cache from the 00:19 version was removed.
- **main.tex:** Figure 1 caption rewritten without panel letters
  (Left/Middle/Right); §5 pointer `Figure~\ref{fig:hero}b` ->
  `Figure~\ref{fig:hero}, middle`. Build clean, 18 pp, References on p. 8.
- Later the same day: middle flow column centred (cx=0.5, box width 0.58,
  panel widths 0.235/0.31/0.348 of the figure), "repeat 5 rounds" label
  moved to the top-left beside the arc's arrowhead. K=5 confirmed as the
  default in `_logit_guidance.py` (n_rounds=5) and in every
  `calib_trace.json` (5 entries); the K sweep (1/2/3/5/10, GPT-2,
  MIMIC-IV, seed 0) lives in `tab:ablation-sweeps` and shows K=2 > K=5 on
  bottom-half mass under the fixed step, i.e. 5 is a protocol default, not
  a tuned optimum.
- **Rounds ablation promoted to the main text** (user request): new
  §5 `\paragraph{Number of rounds.}` after "Step-size schedule" carries the
  K sweep numbers (0.55 / 0.83 / 0.20 / 0.20 / 0.61 for K=1/2/3/5/10),
  reads the second-round gain as the co-occurrence coupling, the later
  oscillation as the motivation for the damped schedule, and states that
  K=5 is a fixed protocol choice the sweep does not single out as best;
  the defaults paragraph now points to it instead of the appendix. Body
  still ends on p. 8 (References open there), 18 pp.
- Figure 1 right panel recentred: the rotated y-axis label became a small
  header ("patients carrying the code") above the top strip, tick labels
  hang to the left, and the plot box is centred under the stage title
  (left margin 0.072, right margin 0.028 of figure width).
- Second pass on centring (user: "still not visually centered"): the
  tight crop had been following the ink, so the visible right region ran
  rule-to-title-end and the plot box sat ~0.25 in right of its centre.
  `fig_hero` now crops vertically to the ink but keeps the full 6.5 in
  width (explicit `Bbox`), every stage title is centred between its rules
  (or rule and figure edge), and the right plot box has equal 0.055
  margins inside [rule, edge] with tick labels "1%" / "0.01%" hanging
  left. Verified in the 300 dpi render: box centre 1588 px vs region
  centre 1589 px.
- Float side-effect of the new §5 paragraph fixed: the two `table*`
  floats for Tables 2-3 were being encountered on p. 7 and drifted to the
  top of p. 8 above the reference list, pulling the body back to p. 7.
  They now sit in the source just before `\paragraph{Number of rounds.}`
  (commented) so they land at the top of the Results page (p. 7); §7-§8
  and the References heading are back on p. 8. 18 pp, clean build.

## STATUS 2026-09-08 — de-LLM rewrite pass, NeurIPS-style headings, Figure 1 overlap fixes

- **Rewrite pass over `latex/main.tex` (body + captions + appendix prose;
  generated table blocks untouched).** All 42 em-dashes removed; the only
  remaining `--` are numeric ranges (25--75%), cross-reference ranges, and
  CLI flags. Every "not X, Y" / "X rather than Y" / "not merely X" contrast
  construction rewritten as a direct claim (mechanism, evidence,
  consequence). Rhetorical-stress `\emph{}` italics stripped (13 remain,
  all structural: (i)/(ii), sweep sub-labels, table group labels).
  Punchline colons and colloquial tells cut ("turns out", "in the first
  place", "cure-all", "beyond repair", "collateral damage", "first-class",
  "scientific payload", "wrecking", "where it matters"). Prose hyphen
  compounds (rare-code, training-free, measure-and-nudge, per-code) kept
  by user decision; `sigmoid--Bernoulli` -> "sigmoid Bernoulli",
  `log--log` -> "log-log", `Robbins--Monro` -> "Robbins-Monro".
- **Headings restyled to NeurIPS-style noun phrases (user decision;
  amends house rule 6 above, which kept claim-style run-in heads).**
  §3 "Benchmark Design"; §3.2 "Datasets and Evaluation Protocol";
  §4 "Rare-Code Miscalibration Across Decoder Families"; §5 "Training-Free
  Prevalence Calibration"; App. A "Reproducibility Details"; App. C
  "Implementation Deviations and Diagnostic Configurations". Paragraph
  heads: "Truncated softmax." / "Sigmoid Bernoulli decoding." / "Threshold
  decoding." / "Dependence on tail depth." / "Codes below the measurement
  floor." / "Label token." / "Marginal fidelity." / "Joint realism,
  privacy, and utility." / "Failure cases." / "Role of the unified
  protocol." / "Decoding as a design choice." / "Composition with
  untruncated decoding." / "Controller constants." / "HALO sampler
  throughput on MIMIC-IV.". Contribution labels: Benchmark / Empirical
  finding / Calibration method / Software. Labels and cross-refs unchanged.
- **Figure 1 (`code/make_figs.py::fig_hero`) fully redesigned**, then
  revised again on user feedback. Three titled stages, no panel letters,
  thin vertical rules in the gaps; captions/refs use Left/Middle/Right and
  the §5 pointer is "(Figure 1, middle)".
  - *Left* (schematic): long-tail curve with one branch inflating and one
    dropping to zero; plain-word labels, no greek.
  - *Middle*: was drawn as a 4-box **cycle through the generator, which is
    wrong** (user) - the generator is frozen and is not a step. Now a
    vertical pipeline (frozen generator -> generate batch -> count code
    frequencies -> shift decoder scores) with a feedback arc spanning only
    the last three steps, labelled "repeat 5 times". Note the arc needs
    `rad=-0.5`; positive rad bulges *into* the boxes and hides behind them.
  - *Right*: measured, replacing an earlier dumbbell plot and then a
    diverging bar chart. Two sub-panels (published / after calibration)
    of binned rank-vs-frequency curves, five generators against the real
    curve, plus a shaded "within 2x of real" band and a "nothing emitted"
    floor. **Key fix: bins must be LINEAR in rank.** With log-spaced rank
    bins the entire rare half collapsed into 3 of 39 bins at the right
    edge and the figure read as "calibration didn't help" (user). Linear
    bins give the rare half 20 of 43 bins, where median fold-error is
    352x (published) vs 2.7x (calibrated). MedGAN is labelled in both
    sub-panels since it stays saturated.
  - Data: each cell's `synth.csv` (seed 0) + the frozen train split;
    `fig_hero` now takes `(results_root, data_dir, out)` and caches binned
    curves in `results/analysis/hero_curves.npz` (delete to recompute).
    Gotcha: `$\times$` in an f-string needs a raw string or it becomes a TAB.
  - Only `fig_hero.pdf` regenerated; the other three figure PDFs still
    predate the 31 Aug 14:41 CSV refresh.
- Build (texlive/2024): clean, 0 overfull, no undefined refs; 18 pp,
  References still open on p. 8.

## STATUS 2026-09-03 — RETARGETED BACK TO ML4H 2026: TWO-COLUMN, 8-pp BODY

**Venue/format (user, 2026-09-03): ML4H 2026, TWO-COLUMN, 8 pp main body
(excl. references/appendix; +1 pp allowed at camera-ready).** Verified
against the ML4H 2026 CFP + official Overleaf template: the template is
`\documentclass[pmlr,twocolumn,10pt]{jmlr}` — NOT the single-column
wcp/MLHC format the draft had been in since 2026-08-30. Changes:

- **`main.tex` converted**: class options `wcp,gray` → `pmlr,twocolumn,10pt`;
  `\jmlrworkshop` → "Machine Learning for Health (ML4H) 2026"; every
  table/figure float is now the full-width starred form (`table*`/`figure*`
  — all 13 tables + 4 figures are too wide for one column); the RM update
  equation rewritten in the equivalent log-ratio form to kill a
  column-width overfull.
- **Class files**: ~~builds against stock TeX Live 2024 jmlr v1.30~~
  SUPERSEDED 2026-09-08 — the official ML4H 2026 `jmlr.cls`/`jmlrutils.sty`
  now live in `latex/` (see the 2026-09-08 entry below); the old v1.24
  stand-ins and `latex/standin_mlhc/` are gone.
- **Moved to appendix to make the 8-pp fit (nothing deleted)**: the whole
  Controller Ablations section (now an appendix section between
  Reproducibility and Deviations, keeping label `sec:ablations`; its three
  tables `tab:ablation-subfloor`, `tab:death`, `tab:ablation-sweeps` moved
  with it) and the eICU main-stack table `tab:main-eicu` (now beside the
  tail/seed tables; body prose points to it). Body keeps: hero figure,
  fig_mass, fig_scatter, fig_trace, taxonomy, main_mimic, main_mimic_iv,
  and all eight sections (Ablations demoted to appendix).
- **Fit after conversion**: body ends p. 8 (References opens p. 9 clean),
  19 pp total, 0 overfull, 0 undefined refs/citations. One cosmetic
  near-blank final page (running head only) in the unlimited appendix
  region.
- Build: `module load texlive/2024; pdflatex → bibtex → pdflatex ×2` in
  `latex/`.

### 2026-09-08 — official ML4H 2026 template dropped in; `main.tex` converted

- User placed the real ML4H `jmlr.cls` (v1.27 base + `\mlhtrack` machinery,
  maintainer Emma Rocheteau), `jmlrutils.sty`, and `example_main.tex` in
  `latex/`. These are the class files the build now uses (local `./` beats
  the stock TeX Live v1.30 in kpathsea). `standin_mlhc/` removed.
- `main.tex` now follows `example_main.tex` exactly: `\mlhtrack{proceedings}`
  first; `\newif\iffinal`/`\finalfalse` block that sets the review header
  `Submitted to ML4H 2026: Proceedings Track` (camera-ready branch sets
  `\jmlrvolume{XXX}` + PMLR header); `\author{Anonymous Author(s)}` for
  review with a TODO real-author block under `\iffinal`;
  `\usepackage[switch]{lineno}` + `\linenumbers` (review only);
  `\urlstyle{same}`; the mandatory statements wrapped in
  `\ifmlhneedsstatements` as `\paragraph*{Data and Code Availability}` /
  `\paragraph*{Institutional Review Board (IRB)}`; `\acks{TODO}` under
  `\iffinal` only.
- **Fit under the official class**: 18 pp total (was 19), body ends on
  p. 8 with References starting on p. 8 — inside the 8-pp limit with room
  to spare. Cause: the ML4H class sets `\textwidth` 6.5in vs stock v1.30's
  6.0in. 0 errors, 0 overfull, 0 undefined refs; word count and all 17
  figure/table captions match the previous build. The near-blank final
  page is gone.
- Camera-ready branch (`\finaltrue`) also verified: builds clean, 18 pp,
  no line numbers, References on p. 8, acks rendered.
- Known template quirk (not ours): in review mode the page-1 footer prints
  `© .` because `\jmlryear` is unset — the official example does the same.
- Build unchanged: `module load texlive/2024; pdflatex → bibtex → pdflatex ×2`
  in `latex/` (lineno wants the second post-bibtex pass). Old preamble
  backed up in the session scratchpad only.

### 2026-09-03 (later) — bib TODOs closed, required sections added, D16–17 sweep done

- **`smith2025cgm` VERIFIED and fixed**: arXiv 2510.10020 is real; authors
  are Smith, Henry D. / Diamant, Nathaniel L. / Trippe, Brian L. (arXiv
  page says "to appear ICML 2026" but proceedings status is unconfirmed,
  so it stays cited as the arXiv preprint).
- **`anonymous2026calibration` filled as far as possible WITHOUT the
  arXiv ID**: now `@unpublished` with paper2's real title ("Calibrated
  Guidance: Training-Free Inference-Time Control of Population Marginals
  in Discrete Generative Models"), author Anonymous, note "concurrent
  preprint, under review". **paper2 is NOT on arXiv** (checked the arXiv
  API) — the "arXiv paper2" user action from D3–5 never happened. USER:
  once it is posted, swap in the arXiv number.
- **ML4H-required sections added** (the CFP/template mandate them):
  `keywords` block, a "Data and Code Availability" paragraph immediately
  after the abstract (public PhysioNet datasets; code released on
  acceptance as a PyHealth extension — no links in the abstract, per
  template), and an IRB paragraph (secondary analysis of de-identified
  public data, no IRB required, justified). These cost ~a third of a
  column, so **`fig_trace` moved to the Controller Ablations appendix**
  (where it lived in the original 8-pp ML4H build) to keep the body at
  8 pp; §5 now says "Appendix Figure".
- **D16–17 defect sweep run, all clean**: 0 undefined/multiply-defined
  refs+citations, 0 overfulls, 0 LaTeX errors; every bib key cited and
  every `\ref` resolves (scripted audit); all 17 floats have
  caption+label; no "TODO"/"??"/placeholder text in the PDF; no
  identifying strings (usernames/paths/repo names) in the PDF text;
  remaining bib entries spot-verified (MEDS author list vs ICLR-2024
  workshop page; chen2025generating vs JAMIA 32(7):1227–1240; the rest
  are standard and correct); CELL_CUT.md consistent with the App.
  "batch-size pathology" wording (RESTORED, batch 16, 2.9 vs ~0.2 pat/s).
- **Grayscale print check PASSED** (post-class-swap): fig_mass bar pairs
  separate by lightness, scatter/trace/hero are monochrome-native.

### 2026-09-03 (later still) — paper2 DROPPED as a citation; styling rewrite

- **DECISION (user): paper2 will not happen — THIS is the paper.**
  `anonymous2026calibration` deleted from references.bib and both body
  citations removed. The controller is now claimed directly as this
  paper's contribution: Related Work's "Calibration and guidance" ¶
  rewritten ("we take the simplest instrument in this space…"), §5 opener
  drops the citation, and the "convergence theory lives in the concurrent
  preprint" sentence now points at the rounds ablation
  (Appendix, tab:ablation-sweeps) as the empirical case for a loop.
  The earlier "arXiv paper2 + swap bib entry" user action is VOID.
- **Styling rewrite to the house guidelines above** (body only; appendix
  untouched — numbers belong there): abstract, intro ¶2, contributions
  2–3, Related Work decoder sentence, all four §4 finding ¶s, §5
  sub-floor/label/step-size ¶s, all three §6 results ¶s ("Honest
  failures" → "Where the loop falls short"), Discussion ¶1. Inline
  metric values replaced by trend statements + table pointers throughout.
- **Title restyled too** (user, same day): the em-dash punchline title
  ("Benchmarking Rare-Code Fidelity in Synthetic EHR Generators---and
  Fixing It with a Training-Free Calibration Loop") violated guideline 3;
  now **"Benchmarking and Calibrating Rare-Code Fidelity in Synthetic EHR
  Generation"**. Running head unchanged ("Rare-Code Fidelity in Synthetic
  EHR Generators").
- Post-rewrite build: clean (0 undefined/overfull/errors), no orphan or
  uncited bib keys, References back to opening on p. 8 (the qualitative
  prose is shorter), 19 pp total.
- **Still open before submit (Sept 10 AoE)**: reciprocal-reviewer
  nomination at submission time.

## STATUS 2026-08-31 — HALO×MIMIC-IV RESTORED (matrix 15/15); ablation queue running

- **HALO×MIMIC-IV is no longer cut**: vanilla + calib × 3 seeds on disk at
  final spec. Root cause of the "12h/2000" sampler was a batch-size
  INVERSION (the sampler's vocab scan is batch-synchronized, so loop count
  = union of code positions over the batch; B=16 → 2.9 pat/s, B≥32 → ~0.2,
  B=1024 ≪0.1 — the calib_hooks "batch 1024 ≈ 4×" comment was backwards).
  batch_size=16 now pinned in calib_hooks + run_ml4h_bench; benchmark table
  in `results/halo/mimic_iv/CELL_CUT.md` (rewritten as RESTORED). The old
  calib__s{0,1} bias.json were stale pre-pooled-subfloor artifacts —
  archived `*.stale_pre_subfloor_spec.json`, all seeds re-calibrated.
  Tail mass (mean/3 seeds): vanilla bot5 12.4× / bot50 5.61× over-emission
  → calib 4.19× / 1.79×; full 1.42 → 1.07. Combined eval (full metric
  stack) in flight; then regen tables/figs + REWRITE the "HALO omitted"
  prose (tab:main-mimic-iv caption, fig_mass not-run frame, Limitations,
  App. B) and drop the fig_mass annotated frame for a real row.
- **2026-08-31 (later): ABLATION QUEUE DONE (28/28 cells, 0 failures) and
  INTEGRATED INTO THE PAPER.** §7 gained two paragraphs ("Truncation and
  calibration are complementary", "Controller-constant sweeps") + Table 7
  `tab:ablation-sweeps` (new `make_supp.write_sweep_table` →
  `results/tables/ablation_sweeps.tex`, 7 groups: truncation×calib for
  GPT-2/PromptEHR, sub-floor, K, clamp, n_cal, target); sub-floor and
  label-mask paragraphs each gained a MIMIC-IV replication sentence;
  `calib_notrunc` added to TAIL_VARIANT_ORDER (rows in both tail tables;
  the two MIMIC-III calib_notrunc cells were also run — GPT-2
  calibrated+untruncated is near-exact: bot5 1.115 / bot50 0.999 / full
  1.049). Sweep findings: K=2 optimum for fixed η (K=1 one-shot worse,
  K≥3 overshoots/oscillates; MedGAN K-invariant — clamps in round 1);
  clamp C=8 still leaves MedGAN 82× (decoder saturation, not clamp);
  n_cal 500–8000 is a NULL for PromptEHR (bot50 0.036–0.060 — actuator-
  bound, not measurement-bound); oracle test-prevalence target DELETES the
  sub-floor band (1,000 test patients have no tail support) — validates
  train-prevalence targeting. Build after integration: 0 undefined,
  0 overfull, References opens p. 13 of 20 (≈3 pp slack under 15-pp limit).
- **MIMIC-IV seed-0 ablation queue ran via** (`code/run_mimic_iv_ablations.sh`;
  new run_ml4h_bench flags `--no-trunc`, `--oracle-target`). Done so far —
  P-A1 ANSWERED: truncation-off and calibration are COMPLEMENTARY, not
  redundant. GPT-2 bot50 mass 0.005 → 0.650 (notrunc alone) → **0.861**
  (calib_notrunc; calib alone 0.195); PromptEHR 0.010 → 0.439 → **0.641**
  (calib alone 0.051). Sub-floor off/freeze replicate at MIMIC-IV scale
  (both exactly 0.000 bot50 vs pooled alive). Queue remainder: mask-label,
  K sweep {1,2,3,10} (gpt2+medgan), clamp {2,6,8} (medgan+gpt2 control),
  n_cal {500,1000,4000,8000} (promptehr), oracle-target probe. Eval is the
  bottleneck (~1.5–3.5 h/cell under GPU contention).

## STATUS 2026-08-30 (later) — RETARGETED TO MLHC, 15-pp body limit

**Venue switch (user, 2026-08-30): MLHC 2026, 15 pp main body** (was ML4H
8 pp). The extra room is spent (body now ends p. 11 of 18 — ~4 pp slack
remains):

- **Promoted from appendix to main**: eICU full metric stack
  (`tab:main-eicu`, now Table 4 beside the other two datasets), the whole
  Controller Ablations section (sub-floor Table 5 + death-rate Table 6, now
  §7 `sec:ablations` before Discussion), the per-code scatter
  (`fig:scatter`, now Fig. 3 in §4), and the calibration traces
  (`fig:trace`, now Fig. 4 in §5). Appendix keeps: repro, deviations, exact
  tail tables (reordered MIMIC-III → MIMIC-IV → eICU so `\ref` ranges
  work), per-seed tables.
- **Figures enriched** (`make_figs.py`): `fig_mass.pdf` (renamed from
  fig_mass_mimic) is now the 3-dataset × 5-model grid — rows MIMIC-III /
  MIMIC-IV / eICU with per-row y-limits, HALO×MIMIC-IV drawn as an
  annotated "not run" frame; the tail-depth gradient (eICU ≈1 →
  MIMIC-IV catastrophic) is now visible, not just narrated.
  `fig_scatter_mimic.pdf` covers all five generators (was 3).
  `fig_trace.pdf` gained panel (b): mean |bias| per round with the C=4
  clamp line (MedGAN pins to it in one round; CorGAN needs ~0 bias) —
  GPT-2 added to the traces. `fig_hero.pdf` unchanged.
- `\jmlrworkshop` + header comment now say MLHC 2026; the official MLHC
  class swap is still a USER action (template TODO at top of main.tex).

Build clean: 0 undefined refs, refs start p. 12, 18 pp total.

## STATUS 2026-08-30 — benchmark closed, draft + figures + supplementary DONE

**The experimental matrix is done (14/15 cells, 3 seeds; HALO×MIMIC-IV cut)
and the paper is written**: 11-pp body + 4 figures + supplementary,
clean build (0 undefined, 18 pp total). Every table and figure
regenerates from disk: `run_ml4h_bench.py` (+ ablation flags) → `tail_mass.py`
→ `make_tables.py`/`make_supp.py` → `results/tables/*.tex` →
`sync_tables.py` (inlines into `latex/main.tex`), figures via
`make_figs.py` → `latex/figures/`; `reproduce.sh` drives the whole chain
including the seed-0 ablation/probe cells (updated 2026-08-30).
**Left before submit**: the two USER bib actions, the D16–17
defect checklist (see "Remaining" below), and — with the MLHC page room —
the "Planned ablations" queue below.

## PLANNED ABLATIONS (added 2026-08-30, for the MLHC page room)

Priority-ordered; each is a seed-0 probe first (house pattern: promote to
3 seeds only if it earns a table). All run through existing
`run_ml4h_bench.py` stages + `tail_mass.py`; new flags marked NEW.

1. **P-A1 — no-truncation *calibrated* ablation** (closes the P2 gap noted
   below: the vanilla no-truncation probe exists, the calibrated one was
   never run). GPT-2 + PromptEHR, MIMIC-III: calibrate *on top of*
   untruncated sampling. Question: is the bias loop still needed once
   truncation is off (does it fix the residual 1.04/0.64 → 1), or are
   truncation-off and calibration redundant remedies? Cheap (reuses
   checkpoints; calibrate+generate ≈ minutes–1 h per cell).
2. **P-A2 — K sweep (rounds)**: K ∈ {1, 2, 3, 10} vs default 5, one model
   per family (HALO, GPT-2, MedGAN), MIMIC-III. The trace figure suggests
   K=2 suffices for viable models — a "one-shot vs loop" row (K=1 is
   exactly the one-shot correction §5 argues against; this measures the
   co-occurrence coupling it claims). Reuses calib traces machinery.
3. **P-A3 — n_cal sweep (measurement floor)**: n_cal ∈ {500, 1000, 4000,
   8000} on PromptEHR/MIMIC-III. The sub-floor pooled band exists because
   π_floor = 1/(2·n_cal); this quantifies the floor's location vs tail
   recovery (bot-5% mass vs n_cal) and gives a cost/quality curve for the
   "five small batches" claim. NEW flag: `--n-cal`.
4. **P-A4 — clamp C sweep**: C ∈ {2, 6, 8} on MedGAN/MIMIC-III (+ GPT-2 as
   the well-behaved control). Does a larger clamp let MedGAN recover
   (e^8 ≈ 3000× correction covers its 344×) or destabilize the loop?
   Sharpens the "diagnoses but cannot fix saturation" claim — or overturns
   it. NEW flag: `--clamp`.
5. **P-A5 — step-size schedule** (extends the existing GPT-2 calib_sqrt
   cell): constant η vs η/√(k+1) vs η/(k+1) on GPT-2 + PromptEHR. Half
   exists already; make it a 2-model × 3-schedule mini-table.
6. **P-A6 — oracle-target probe**: calibrate toward held-out *test*
   prevalence (1 cell, PromptEHR/MIMIC-III). Upper-bounds how much of the
   remaining gap is train≠test target mismatch vs controller limitation.
   One-line change; strengthens the "never sees the scored quantity"
   protocol note.
7. **P-A7 (stretch) — cross-seed bias-vector stability**: correlate b_K
   across the 3 existing calibration seeds per cell (no new runs — pure
   analysis of saved bias vectors, if they were persisted; else piggyback
   on P-A2 runs). Evidence the correction is a stable property of the
   decoder, not noise.

Budget note: P-A1/P-A5/P-A6/P-A7 reuse checkpoints and are hours, not
days; P-A2–P-A4 are sweeps of the cheap calibrate+generate+tail_mass path
(no retraining anywhere). Cut order if pressed: P-A7, P-A4 control arm,
P-A3's 8000 point.

### Headline results (Prevalence Pearson, vanilla → calibrated, mean of 3 seeds)

| | MIMIC-III | MIMIC-IV | eICU |
|---|---|---|---|
| HALO | 0.618 → **0.972** | *(cut)* | 0.821 → **0.997** |
| GPT-2 | 0.977 → **0.995** (calib_sqrt) | 0.970 → 0.944 (R² 0.61→**0.89**) | 0.987 → 0.963 (≈neutral) |
| PromptEHR | 0.772 → **0.967** | 0.810 → **0.921** | R² 0.74→**0.81** |
| MedGAN | 0.366 → 0.460 | 0.214 → 0.260 (fails at scale) | 0.972 → 0.978 |
| CorGAN (linear AE) | 0.996 → **0.997** (tail 0→restored) | 0.990 → **0.996** | 0.964 → **0.997** |

TSTR is preserved or improved everywhere the model is viable (PromptEHR/MIMIC-III
0.193→0.167, HALO 0.074→0.045, MedGAN/MIMIC-IV 0.91→0.58); privacy metrics flat
or better (PromptEHR NNAAR 0.075→0.004, MIA ≈ chance throughout); discriminator
accuracy mostly improves.

### Finding #2, quantified (per-stratum prevalence-mass ratios, `tail_mass.py`)

Per-code bot-% Prevalence-Pearson is resolution-limited (MIMIC's bottom-10%
codes are single-patient, π\*=2.7e-5; at n_gen=6000 even a perfect generator
scores ~0), so the family-direction finding is stated in MASS: HALO over-emits
2–3.5× across all strata → calibrated to ≈1.0; truncated softmax (GPT-2/
PromptEHR) annihilates the tail (bot-50% mass 0.001/0.053 → 1.005/0.32
calibrated) — the `vanilla_notrunc` probe (final spec, seed 0, on disk)
shows top-k/top-p truncation, not the learned distribution, is the
annihilator: untruncated bot-50 mass is 1.04 (GPT-2 — its learned tail is
essentially perfectly calibrated) and 0.64 (PromptEHR); CorGAN threshold
decode zeroes the tail exactly → Bernoulli+bias restores it; MedGAN
over-emits up to 344× (MIMIC-IV ~10⁴×) and is saturation-bound at the ±C
clamp. eICU (941 mostly-head codes) needs almost
no correction: miscalibration severity scales with vocabulary/tail depth.

### Controller spec deltas vs the paper2 preprint (both are paper material)

1. **Pooled sub-resolution control** (`calib_hooks.calibrate subfloor="pooled"`,
   the default): per-code RM above the measurement floor π\* ≥ 1/(2·n_cal), one
   pooled band ratio R = Σπ̂/Σπ\* below it. The naive controller ("off"
   ablation) floor-clamps residuals and drives every sub-floor code to −C
   (killed PromptEHR's tail 0.053→0.000); freezing ("freeze" ablation) fails
   under softmax because bias is relative. Verified on a synthetic actuator
   (recovers an exact log-10 under-emission).
2. **The injected LBL_DEATH label is calibrated like any other marginal.**
   Masking it is not neutral under softmax — reproduced final-spec numbers
   (`--mask-label` ablation, seed 0, on disk): masked calibration drives
   PromptEHR's death rate 0.155→0.016 and leaves GPT-2 at its vanilla 0.584
   vs the real 0.388, wrecking TSTR class balance; with the label in the
   target they move to 0.214/0.463. (The earlier dev-log 0.71 GPT-2 figure
   was pre-spec-change — do not cite it.)
3. Step-schedule pair on GPT-2: fixed η=0.7 reaches the tail band exactly
   (bot-50 mass 1.005) but overshoots mid-band 1.8×; η/√(k+1) ("calib_sqrt")
   damps to mid-band 0.94 with PJ 0.995 — a reach-vs-damping ablation.

### Deviations & reproducibility datums

- **CorGAN uses the linear AE on all datasets**: the reference CNN autoencoder
  fails to reconstruct under the unified preprocessing (prob at true codes
  ≈0.004 after 100 pretrain epochs → empty records); the CNN run is archived as
  `results/corgan_cnn/` diagnostic rows. eICU (941 < 1000 codes) auto-falls
  back to linear anyway, so the AE type is uniform.
- **HALO×MIMIC-IV cut** (2026-08-29, cut-order compliant — MIMIC-IV keeps 4/5
  generators): the reference HALO sampler needs ~12h per 2,000 patients at the
  9,145-code vocabulary; trained checkpoint kept at
  `results/halo/mimic_iv/ckpt/`, rationale in `results/halo/mimic_iv/CELL_CUT.md`,
  and `halo.py` now exposes a `batch_size` kwarg (~4× throughput) if revisited.
- Vendored eval fix (documented in README_deps.md): `_pairwise_min_hamming_gpu`
  streams the reference pack from host memory, bit-exact vs the CPU path — the
  original OOM'd at MIMIC-IV scale. Candidate to upstream to `src/eval.py`.
- PyHealth patches grew slightly beyond the original minimal set: `logit_bias`
  kwargs everywhere (verified pre-top-k in transformers 4.53.3) plus HALO's
  `batch_size`; diffs in `code/pyhealth_patches/`.
- Actual scale: mimic 36.6k / mimic_iv 131k / eicu 119k patients — mimic_iv and
  eicu are ~3× the plan's implicit estimates, which is what sank HALO×MIMIC-IV.

### Remaining before Sept 10

1. ~~Full draft (D12–15)~~ **DONE 2026-08-29**: `latex/main.tex` is a complete
   draft — all 8 sections + 2 appendices written, compiles clean (texlive/2024
   module: pdflatex+bibtex, 0 undefined refs/citations, 0 overfulls), body
   ends exactly at 8 pp with References on p9 under the stand-in jmlr.cls
   (re-check fit after the official template drop). Body tables: taxonomy,
   main_mimic, tail_mimic, main_mimic_iv; appendix: main_eicu + both tail
   tables + CorGAN-CNN/HALO-cut deviations. references.bib extended
   (radford, chen2025, alaa2022, meds2024, lewis2020bart).
2. ~~Official template drop-in~~ **DONE 2026-08-29**: user replaced
   jmlr.cls/jmlrutils.sty — byte-identical to the stand-ins (ML4H 2026 uses
   stock jmlr v1.24), so pagination is unchanged. **Tables are INLINED in
   `main.tex`** (single-file submission) between
   `% BEGIN tables/<name>.tex` / `% END` markers; generators write
   `results/tables/*.tex` and `code/sync_tables.py` re-pastes every block
   automatically.
3. USER ACTIONS: arXiv paper2 and fill the `anonymous2026calibration` bib
   entry; verify the `smith2025cgm` author list — both still render "TODO"
   in the reference list.
4. Main/supplementary build-out — see the "Main + supplementary plan"
   section below.
5. Optional P2 ablations (cut-order eligible, still unrun): clamp sweep
   (MedGAN saturation), no-truncation *calibrated* decoding (the vanilla
   no-truncation probe IS run — see S5), n_cal sweep, `vanilla_bern` GAN
   diagnostic rows, TSTR readmission.
6. D16–17 defect checklist vs review.txt, then submit Sept 9. Checklist
   seeds beyond review.txt: the two bib TODOs (item 3); `results/halo/
   mimic_iv/CELL_CUT.md` consistent with the Appendix-B wording; figures
   legible in grayscale print; anonymization (no repo paths/usernames in
   the PDF); reciprocal-reviewer nomination.

### Main + supplementary plan (added 2026-08-29) — EXECUTED 2026-08-29/30

**Status: all P0/P1 items below are done except S4 (scatter) and S5's
artifact backing.** Executed state:

- **M0 DONE (2026-08-30, user-requested hero figure)** —
  `latex/figures/fig_hero.pdf` is now §1's Figure 1: (a) problem schematic
  (frozen generator → published decoding → spectrum with tail
  deleted/over-emitted), (b) measure-and-nudge loop with circular arrows,
  (c) measured bot-50 mass-ratio dumbbell arrows (reference → calibrated,
  from `tail_mass_mimic.csv`), joined by fat calibrate/K=5 flow arrows.
  This replaced `fig_method.pdf`: the loop schematic lives in hero panel
  (b); the per-round traces moved to appendix `fig_trace.pdf`
  (Figure~fig:trace, referenced from §5 and App. B). Body still fits 8 pp
  (hero caption kept short deliberately — it was the overflow lever).
- **M1 DONE** — `latex/figures/fig_mass_mimic.pdf` (small multiples, one
  panel per generator, per-stratum mass ratio vanilla vs calib, log y,
  zeros annotated) is §4's Figure 2 (was Figure 1 before the hero); Table 2
  (tail_mimic) moved to the appendix as exact values. Generated by new
  `code/make_figs.py`. *(2026-08-30 later: superseded — renamed
  `fig_mass.pdf` and expanded to the 3-dataset grid; see MLHC status.)*
- **M2 DONE, superseded by M0** — the old `fig_method.pdf` (loop schematic
  + traces) was absorbed into `fig_hero.pdf` + appendix `fig_trace.pdf`;
  the file is deleted. Print-safe palettes throughout (lightness-pair
  gray/blue; Okabe–Ito + markers + direct labels for traces).
- **M3 DONE** — forward refs to appendix tables added in §§4–6.
- **S1 DONE, with fresh runs** — `--variants calib_off/--subfloor off` and
  `calib_freeze/freeze` (PromptEHR/mimic, seed 0) ran end-to-end in
  MINUTES (PromptEHR calibrate ≈15 s — the old hour-scale estimate was
  wrong); results on disk under `results/promptehr/mimic/calib_{off,freeze}__s0`
  and in `results/eval/`; `tail_mass.py` re-run picks them up. Table:
  `tables/ablation_subfloor.tex` (make_supp.py) — punchline: Pearson
  0.959–0.971 for ALL three controllers while bot-50 mass is 0.316 (pooled)
  vs exactly 0.000 (freeze AND off).
- **S2 DONE + label-mask ablation reproduced** — added `--mask-label` flag
  (calib_hooks.calibrate(mask_label=), run_ml4h_bench) and ran
  `calib_masklbl__s0` for gpt2+promptehr/mimic. Reproduced numbers replace
  the dev-log ones IN THE PAPER: masked PromptEHR death rate 0.155→0.016,
  GPT-2 stays 0.584 (real 0.388); calibrated 0.214/0.463. (The old 0.71
  GPT-2 figure was from a pre-spec-change controller — do not cite it.)
  Death-rate table: `tables/death_rates.tex` (real 0.388/0.042/0.115;
  calibrated pins near-real, e.g. HALO/eICU 0.032→0.111 vs 0.115).
- **S6 DONE** — Appendix A notes regeneration via
  make_tables/make_supp/make_figs + ablation flags.
- **S7 DONE** — per-seed tables `tables/seeds_{mimic,mimic_iv,eicu}.tex`,
  appendix-inlined.
- New appendix section "Controller Ablations" (`app:ablations`) holds S1+S2;
  all new tables/figure blocks carry the same BEGIN/END re-paste markers.
- Page budget: body exactly 8 pp (References opens p9), 18 pp total after
  S4, 0 overfulls, 0 undefined; float spacing tightened
  (textfloatsep/abovecaptionskip) in the preamble.

- **S4 DONE** — `fig_scatter_mimic.pdf` (make_figs.py; 2×3 log–log per-code
  scatter, HALO/PromptEHR/CorGAN × reference/calibrated, zero-rail for
  unemitted codes) in the appendix as Figure 3. Rasterized points, ~2 min to
  regenerate (loads mimic + 6 synth.csv).
- **`code/sync_tables.py` NEW** — re-pastes every regenerated
  `results/tables/*.tex` into its BEGIN/END block in main.tex
  automatically; the manual re-paste step is gone.

- **S5 DONE (2026-08-30)** — `vanilla_notrunc` variant (top_k=0, top_p=1.0,
  softmax models only) ran for gpt2+promptehr/mimic; reproduced numbers are
  STRONGER than the dev probe and are now in §4 and the appendix tail
  table: bot-50 mass 0.001→**1.04** (GPT-2 — its learned tail is essentially
  perfectly calibrated; truncation alone deletes it) and 0.053→**0.64**
  (PromptEHR). Notrunc rows appear in tail tables only
  (TAIL_VARIANT_ORDER in make_tables.py) to protect the body budget.
- **Generated tables moved OUT of latex/ (2026-08-30, user request)**:
  make_tables/make_supp now write `results/tables/` and `sync_tables.py`
  reads from there; `latex/tables/` is deleted — latex/ holds only
  main.tex, references.bib, figures/, and the class files. Regeneration
  loop: `make_tables.py && make_supp.py && sync_tables.py`.
- **`reproduce.sh` brought current (2026-08-30)**: now covers the full
  matrix (with the HALO×MIMIC-IV cut skipped explicitly), the calib_sqrt
  schedule variant, the GAN Bernoulli diagnostic, all three seed-0
  ablation/probe families (subfloor off/freeze, --mask-label,
  vanilla_notrunc), and the analysis chain
  tail_mass → make_tables/make_supp → make_figs → sync_tables.
- **Figure 1 upgraded to camera-ready quality (2026-08-30, user request)**:
  serif/STIX typography matching the paper (rcParams, applies to all three
  figures), decoder-family bracket headers over the panels
  (sigmoid–Bernoulli AR / truncated-softmax AR / GAN threshold decode),
  per-panel italic failure tags ("tail deleted", "over-emits up to 344×",
  …), exact zeros drawn as "0" marks with no bar artifact, dashed
  ideal-line explained in the y-label, white bar edges, thinned log ticks.
  Body still exactly 8 pp after re-fit trims.

Original plan text follows for reference.

#### Original plan (superseded by the executed state above)

Goal: strengthen the 8-page main body (currently table-only, zero figures)
and grow the thin appendix into a real supplementary, without breaking the
zero-slack page budget. ML4H proceedings = 8 pp main, unlimited
references+appendix in the SAME PDF (verify against the CFP whether a
separate supplementary upload also exists; if same-PDF, everything below
lands in `\appendix` of `main.tex`).

**Main body (each addition needs an equal-size offset; the body has ZERO
slack):**

- M1 (P0) — headline figure for §4: grouped per-stratum mass-ratio bars
  (log-scale y, one group per family, vanilla vs calibrated, MIMIC-III),
  generated by a new `code/make_figs.py` from the same aggregate CSVs as
  `make_tables.py`. Offset: it REPLACES Table 2 (tail_mimic moves to the
  supplementary next to the other two tail tables — more consistent anyway).
  Verify the figure is not larger than the table it replaces.
- M2 (P1) — small schematic of the calibration loop in §5 (measure → nudge
  → clamp → regenerate; actuator entry points per family). Only if M1 leaves
  slack or §5 prose can be compressed by an equal amount; otherwise it goes
  in the supplementary.
- M3 (P2) — one-line forward references from §§4–6 to each supplementary
  item (cheap, do last, after S-numbering is frozen).

**Supplementary (unlimited; all content regenerates from `results/` — no
hand-typed numbers):**

- S1 (P0) — controller ablation table: subfloor = {pooled, freeze, off} on
  PromptEHR/MIMIC-III (bot-50 mass 0.053→{0.316, fail, 0.000}) + the
  synthetic-actuator exact-recovery check. Numbers exist from the redo
  rounds; extend `make_tables.py` with an `ablation_subfloor` table.
- S2 (P0) — label-token calibration table: death rate real 0.388 vs
  vanilla/masked/calibrated per AR model, plus the TSTR class-balance
  consequence. Numbers exist in metrics.json + status logs.
- S3 (P1) — calibration dynamics: per-round trace plots (band ratio R_k and
  a few per-code biases vs round k) for one model per family; traces are in
  the calibrate-stage outputs.
- S4 (P1) — per-code prevalence scatter (log–log, real-test vs synthetic,
  vanilla vs calibrated side-by-side) for HALO + PromptEHR + CorGAN on
  MIMIC-III — the visual counterpart of Pearson/R² and the mass table.
- S5 (P1) — truncation probe: untruncated vanilla PromptEHR row (tail mass
  0.081→0.588) as a table + two sentences; motivates the (P2, optional)
  no-truncation-calibrated ablation.
- S6 (P0) — full protocol details: per-model training hyperparameters,
  calibration constants, PyHealth patch summary (diffs in
  `code/pyhealth_patches/`), dataset preprocessing/split protocol, LSTM
  discriminator + TSTR classifier architecture, distance-metric definition.
  Mostly prose migration from README_deps.md + run configs.
- S7 (P2) — seed-level result tables (3 seeds × 14 cells) backing the
  mean±sd in the main tables; trivially generated by `make_tables.py`
  variant.
- S8 (already present) — deviations: CorGAN CNN-AE diagnostic, HALO×MIMIC-IV
  cut rationale, eICU/MIMIC-IV tail tables, eICU main table, compute.

Order of work: S1+S2+S6 (P0, table/prose only, no new runs) → M1 (figure +
Table-2 swap, re-verify 8-pp fit) → S3–S5 → S7/M2/M3 as time allows. Every
new table/figure gets BEGIN/END markers like the existing inlined tables.
Freeze supplementary numbering before M3. All of this precedes the D16–17
defect checklist.

---

## The story (three sentences)

*(Revised 2026-09-09: the fix leads; see rule 11.)*

1. Synthetic EHR generators get **low-prevalence (rare) code frequencies wrong**, and the error is a frequency error at the decoder: each decoder family errs in its own direction (truncated softmax under-emits, sigmoid Bernoulli is two-sided, GAN threshold decoding wipes the tail out).
2. A simple **sampling-time fix** repairs it for all five models: one per-code logit bias, tuned by a short loop (generate a small batch, count each code, nudge by the log-ratio, five rounds), no retraining, no extra network, and realism, privacy, and downstream utility hold or improve.
3. We show both under **one identical protocol** for five generators on MIMIC-III, MIMIC-IV, and eICU at full vocabulary resolution; the generators are reimplemented on one library (PyHealth) so the metric stack applies to every model, and the code is released.

## The intervention, in plain terms

Calibrated guidance (from `paper2/code/_logit_guidance.py`) is a thermostat for code frequencies. After training, at generation time:

1. Generate a small batch (~2,000 synthetic patients).
2. For each diagnosis code, compare its frequency in the batch to its real training frequency.
3. Nudge that code's logit by the log-ratio: `bias += η·(log real_freq − log generated_freq)`, clamped to ±C.
4. Repeat ~5 times, then generate the final dataset with the settled bias vector.

The bias is added wherever the model emits code probabilities: softmax logits for GPT-2/PromptEHR, pre-sigmoid logits for HALO, decoder output probabilities for MedGAN/CorGAN. It must be a *loop* rather than a one-shot correction because biasing one code shifts others through co-occurrence — in this paper that is one cited sentence (theory lives in the paper2 NeurIPS submission), not a theory section.

## Context

`paper2_old/` ("Accelerating Reproducible Research in Synthetic EHR Generation", JMLR format) was rejected at MLHC 2026 (scores 3/3/2/1) for four substantive reasons: insufficient scientific contribution, MIMIC-III/ICD-9-only scope, no downstream utility evaluation, and metrics that weren't apples-to-apples across model families. Every one of those criticisms is now answerable with assets that exist in this repo: `paper2/`'s calibrated-guidance findings and controller code, the unified eval harness in `src/eval.py` (single LSTM discriminator, GPU NNAAR, MIA, `compute_tstr` at src/eval.py:663), and prepared `data/{mimic,eicu,mimic_iv}` with frozen splits.

**User decisions (confirmed):** include calibration as an evaluated intervention; rebuild on the PyHealth generators (the five paper2_old models live at `/home/chufan2/github/ehr_syn_repro_ws/github_eval_pr/PyHealth/pyhealth/models/generators/` — medgan, corgan, gpt2, halo, promptehr — editable-installed in the `longehr` env); target **ML4H 2026, deadline Sept 10 AoE (18 days)**. User's framing at kickoff: *"here's a bunch of generators in the PyHealth framework, and here's an easy way to calibrate for low-prevalence classes."* **Superseded 2026-09-09:** the easy calibration fix is the paper; PyHealth is the substrate (rule 11).

**Working title:** ~~"Benchmarking Rare-Code Fidelity in Synthetic EHR Generators — and Fixing It with a Training-Free Calibration Loop."~~ → (2026-09-03) ~~"Benchmarking and Calibrating Rare-Code Fidelity in Synthetic EHR Generation"~~ → **(2026-09-09) "Training-Free Rare-Code Calibration for Synthetic EHR Generators"**. Track: Proceedings (8 pp excl. refs/appendix), with a Day-12 gate to drop to Findings (4 pp) if only 2 datasets are complete.

## Contributions / story

*(Order revised 2026-09-09 to match the paper's contribution list; rule 11.)*

1. **Calibration method** (the paper): the RM logit-bias controller (vendored `code/_logit_guidance.py:run_rm_calibration`, claimed directly since 2026-09-03) hooked into every family with a small adapter; closes tail error without regressing joint structure, discriminator, privacy, or TSTR. Two protocol details make it work: pooled sub-floor control and calibrating the injected label token.
2. **Finding**: rare-code miscalibration is systematic and decoder-family-dependent — truncated AR softmax (GPT-2/PromptEHR) under-emits the tail; sigmoid-Bernoulli AR (HALO) is two-sided; GAN threshold decoders annihilate it; severity grows with tail depth.
3. **Benchmark** (the measurement instrument): 5 generators × 3 datasets (MIMIC-III ICD-9 6,955 codes; MIMIC-IV ICD-10 9,155 codes; eICU 941 codes), one identical metric stack for every model via `paper2_old/code/eval_lib.py` (vendored from `src/eval.py`: same LSTM discriminator, same privacy metrics, same TSTR mortality) — the direct fix for the apples-to-oranges criticism. The generators are reimplemented on PyHealth; the calibration hooks + harness are released with them (formerly a separate "Artifact" contribution; now one sentence inside this item, and PyHealth is named only in Related Work and Appendix A).

MLHC-criticism → answer mapping table goes in the discussion/cover material.

## Self-containment policy

Everything this paper produces lives under `paper2_old/` — no `paper3/`, no writes to the repo-level `results/`:

- `paper2_old/code/` — all new drivers/adapters, plus **vendored copies** of the controller modules (`_logit_guidance.py`, and the needed helpers from `paper2/code/_pearson_potential.py`) so nothing imports from `paper2/` at runtime. A one-line header in each vendored file records its origin.
- `paper2_old/code/eval_lib.py` — vendored copy of `src/eval.py` (frozen at vendor time) so the metric stack cannot drift under the paper; drivers import it, not `src/`.
- `paper2_old/results/<model>/<dataset>/<variant>__s<seed>/` — all synth.csv, metrics.json, status.json, aggregate CSVs.
- `paper2_old/latex/` — ML4H template, `main.tex`, `references.bib`, `figures/`; auto-generated tables live in `paper2_old/results/tables/` and are inlined into `main.tex` by `code/sync_tables.py` (marker blocks).
- `paper2_old/reproduce.sh` — end-to-end regeneration from `data/` to tables.

Read-only external dependencies (allowed, never modified, paths recorded in `paper2_old/README_deps.md`): prepared datasets in `data/{mimic,eicu,mimic_iv}` with their frozen split files, and the editable PyHealth install at `/home/chufan2/github/ehr_syn_repro_ws/github_eval_pr/PyHealth` (the five generator files receive the minimal `logit_bias` kwarg patches there, since that's the PR-able artifact — the patch diffs are also saved under `paper2_old/code/pyhealth_patches/`).

## Engineering (new code in `paper2_old/code/`)

1. **`data_to_pyhealth.py`** — reuse `src/run_benchmark.py:load_dataset` + `ehr_patient_split` (frozen seed-42 splits) to feed the generators; inject `EXPIRE_FLAG` as a pseudo-code token (`LBL_DEATH`, ~~masked out of the calibration target~~ **superseded: the label IS calibrated** — see Status §controller deltas) so all 5 unconditional generators emit labels for TSTR.
2. **`synth_to_csv.py`** — all five `generate()`s return `{"patient_id", "visits"}` dicts; emit `paper2_old/results/<model>/<dataset>/<variant>__s<seed>/synth.csv` in the real-CSV schema so the vendored eval's discover/aggregate works unmodified.
3. **`calib_hooks.py`** + minimal `logit_bias` kwarg patches to the 5 generator files (diffs mirrored in `paper2_old/code/pyhealth_patches/`). Actuators:
   - HALO: add bias to per-code logits before sigmoid (halo.py `sample`, ~line 337) — same hook already proven in `paper2/figures/halo_calib.py` (pattern reference only; the implementation lives in `paper2_old/code/`).
   - GPT-2 / PromptEHR: HuggingFace `LogitsProcessor` adding a vocab-length bias on code tokens (applied pre-top-k/top-p, matching the vendored `_logit_guidance.py:guided_sample`).
   - MedGAN / CorGAN: `p' = σ(logit(p) + b)` on decoder output probabilities, Bernoulli decode (`random_sampling=True`); clamp p to [1e-6, 1−1e-6]. Threshold-0.5 decode reported as the "annihilated tail" diagnostic.
   - π* = train prevalence; PJ scored vs held-out test (paper2's de-circularization). Defaults η=0.7, C=4, n_cal=2000, 5 rounds (n_cal=4000 on eICU due to sparsity). **Superseded additions (see Status): `subfloor="pooled"` sub-resolution band control is the default, LBL_DEATH is in the calibration target, and GPT-2 also has a `calib_sqrt` damped-schedule variant.**
4. **`run_ml4h_bench.py`** — one CLI (`--model --dataset --stage {train,calibrate,generate,eval} --seeds --gpu`), always evaluating with `mode="lstm"` for every model via the vendored `eval_lib.py`; `launch_all.sh` fans out over GPUs. All outputs under `paper2_old/results/`.

## Experiment matrix & compute

One training run per generator×dataset (15 total, no checkpoints exist); ± comes from 3–5 sampling/calibration seeds off the fixed checkpoint (state as limitation, paper2 precedent). n_gen=6000/cell.

- **P0**: MIMIC-III × all 5 × {vanilla, calibrated} × 3 seeds; MIMIC-IV × {HALO, GPT-2, MedGAN, CorGAN} × both × 3 seeds.
- **P1**: PromptEHR × MIMIC-IV; eICU × all 5; 5-seed top-ups.
- **P2**: static-γ + thinned baselines (MIMIC-III only), TSTR readmission, MedGAN threshold-vs-Bernoulli diagnostic.

Estimates (A6000): training ~39 GPU-h/dataset (PromptEHR ~24 h dominates; HALO ~9 h; GPT-2 ~3 h; GANs ~1.5 h each); calibrate+generate ~1–2 h per AR cell, minutes for GANs; eval ~30 min/run. Total ≈ 250–300 GPU-h — fits easily on the available GPUs; check `nvidia-smi`, prefer 4–7.

**Reuse policy**: existing repo-level `results/halo/mimic/halo_calibrun_*` (src-HALO, 5 seeds) = read-only cross-implementation consistency check / fallback row only (if used, copy the needed metrics.json into `paper2_old/results/_external/`); `paper2/eval/` MDLM results = cite-only, never re-tabulated (dual-submission hygiene).

## Schedule (critical path bolded) — HISTORICAL; see Status section for actuals
<!-- D1–5 landed on time (Aug 23–24); the matrix closed Aug 29 after three
     controller-spec redo rounds and the HALO×MIMIC-IV cut. -->


- **D1–2**: fetch ML4H template + verify CFP dual-submission wording; `paper2_old/latex/` skeleton + real `references.bib`; **vendor `_logit_guidance.py`/helpers and `src/eval.py` into `paper2_old/code/`, write adapters**; smoke-test MedGAN + GPT-2 end-to-end on MIMIC-III.
- **D3–5**: **launch all 15 trainings (PromptEHR first, dedicated GPUs)**; build calibration hooks; **D5 go/no-go: RM convergence on MedGAN and GPT-2** (the two unproven actuators). arXiv paper2 (user action — NeurIPS permits preprints).
- **D6–8**: full MIMIC-III matrix + eval; MIMIC-IV cells as trainings finish.
- **D9–11**: MIMIC-IV + eICU cells, TSTR everywhere, P2 ablations; figure/table scripts (tables auto-generated from aggregate CSVs — no hand-typed numbers).
- **D12**: track gate (Proceedings vs Findings); freeze scope.
- **D12–15**: full draft.
- **D16–17**: defect checklist from review.txt — zero undefined citations (grep the .log), no author placeholders, caption/label audit, no template fragments, proper anonymization, reciprocal-reviewer nomination.
- **D18 (Sep 9)**: submit a day early.

**Cut order if behind**: 5→3 seeds → readmission → ablations → PromptEHR×eICU → eICU entirely → PromptEHR×MIMIC-IV → CorGAN → Findings track. Never cut: MIMIC-III 5-generator matrix, MIMIC-IV ≥3 generators, unified eval, TSTR mortality.

## Risks

- **Dual submission**: paper2's controller theory/experiments must appear here only as a cited applied tool (rewritten prose, no theorems, no reused figures/tables); verify CFP language D1; Findings track is the fallback.
- **GAN calibration untested**: mathematically the easiest case (independent Bernoulli, no AR coupling) but decoder saturation is possible; fallback = GANs as vanilla-only diagnostic rows (still a finding).
- **eICU sparsity** (4.5 codes/patient): raise n_cal; eICU is cut-order 5.
- **PyHealth-HALO ≠ src-HALO**: keep the src-HALO results as consistency check; a discrepancy is itself a reproducibility datum.

## Verification

- D2 smoke test: one MedGAN + one GPT-2 cell runs train→calibrate→generate→eval end-to-end inside `paper2_old/` and produces a populated `paper2_old/results/.../metrics.json`.
- D5: calibrated PJ > vanilla PJ on both new actuator families on MIMIC-III (go/no-go).
- Self-containment check: `grep -rn "paper2/\|src\.eval\|from src" paper2_old/code/` returns nothing; `paper2_old/reproduce.sh` regenerates every table touching only `paper2_old/` + `data/` + the PyHealth install.
- Paper build: `paper2_old/latex/main.tex` compiles with zero undefined references/citations; every table generated from CSVs; final pass against the review.txt defect checklist.

## Key files

Vendor sources (copied into `paper2_old/code/` on D1, then only the vendored copies are used):
- `paper2/code/_logit_guidance.py` (RM controller, `run_rm_calibration` ~line 129) → `paper2_old/code/_logit_guidance.py`
- `paper2/code/_pearson_potential.py` (π*/prevalence helpers, as needed) → `paper2_old/code/`
- `src/eval.py` (`eval_ehr` ~line 947, `compute_tstr` ~line 663) → `paper2_old/code/eval_lib.py`

Pattern references (read-only, not imported):
- `paper2/figures/halo_calib.py` (proven generator↔controller hookup pattern)
- `src/run_benchmark.py` (`load_dataset` ~line 44, `ehr_patient_split` ~line 109, `__s<seed>` layout — reimplement the small loader/split pieces in `paper2_old/code/data_to_pyhealth.py`)

Patched in place (diffs mirrored in `paper2_old/code/pyhealth_patches/`):
- `/home/chufan2/github/ehr_syn_repro_ws/github_eval_pr/PyHealth/pyhealth/models/generators/{halo,gpt2,promptehr,medgan,corgan}.py`

Source prose + defect checklist:
- `paper2_old/review.txt` (the old `full-paper-template.tex` + `images/` + template `jmlr*` were deleted 2026-09-08 as unused by `latex/`; ML4H source is `latex/main.tex`)
