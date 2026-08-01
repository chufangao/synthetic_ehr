# R11c — Related work: the citations 36gt demanded, plus the masked-diffusion line

**Reviewer 36gt, verbatim:** *"Related work the paper must engage (currently missing despite a
'scarcity of frameworks' claim): Zhang et al. (2021), SynTEG … Lin et al. (2020),
DoppelGANger … Yuan & Qiao (2024), Diffusion-TS … Rombach et al. (2022) … Yu et al. (2025),
REPA … and an AR-EHR anchor such as Rasmy et al. (2021), Med-BERT."*

Plus the discrete/masked-diffusion LM line (D3PM, SEDD, MDLM, LLaDA) required by R8b, which a
2026 reviewer will expect given the paper's factorized-vs-autoregressive framing.

**Every entry below was verified on 2026-07-26 against a fetched publisher / proceedings /
arXiv page.** Ready-to-paste BibTeX with per-field confidence annotations is in
`paper1/revision_notes/new_refs.bib`. Unverifiable fields are listed in §4. Companion notes:
`scope_audit.md` §B.3 (the "scarcity" claim), `paper1/tools/THEORY.md` §5 (the
joint-capability spectrum), `contribution.md`.

---

## 1. The entries, and exactly how each bears on our claims

### 1.1 SynTEG — Zhang, Yan, Lasko, Sun, Malin. *JAMIA* 28(3):596–604, 2021. `zhang2021synteg`

**What it is.** A two-stage generative framework for date-stamped diagnosis-code sequences:
stage 1 extracts temporal patterns from a patient's visit history, stage 2 generates the
content of each synthetic visit conditioned on that temporal representation. It positions
itself explicitly against GAN-based EHR simulators that "neglect the temporal aspect."

**How it relates to our claims.** It is the single most damaging omission in the submission,
for two independent reasons. (i) 36gt calls it "a core omitted sequential-EHR baseline" — it
was *designed* for high-cardinality coded EHR, so it cannot be dismissed as structurally
unsuited to our regime, and it is the R11b priority-1 run. (ii) More importantly for the
resubmission's thesis: SynTEG is a **two-stage generator over per-visit code sets**, which
makes it a direct instance of the decoder-head axis, and its stage-2 visit decoder is a place
where the decode-rule question of Contribution 1 must be asked. It belongs in the §1.4 decode
audit of `novelty.md`, not only in the baseline table.

**Caution (do not skip).** The verification could confirm only the abstract-level "two-stage"
description; JAMIA full text is paywalled and the PMC mirror was captcha-blocked. **Do not
write "conditional GAN" or name a stage-2 architecture in the prose without opening the PDF.**
Describing a baseline's internals wrongly in the same paper that criticises other people's
baselines would be fatal.

---

### 1.2 DoppelGANger — Lin, Jain, Wang, Fanti, Sekar. *IMC '20*, 464–483. `lin2020doppelganger`

**What it is.** A GAN workflow for synthetic *networked time series with associated metadata*:
a separate attribute (metadata) generator plus an RNN time-series generator that emits a batch
of time steps per rollout, with per-sample auto-normalisation and an auxiliary discriminator
on the attribute distribution.

**How it relates.** Cite-only, and say why: it is the canonical sequential-GAN data-sharing
system, but its data model is *fixed-width continuous* time series with static metadata — it
has no representation of a per-visit variable-size code set, so it never faces the decoder-head
decision this paper is about. That is not a dismissal; under the regime framing it is the
point. It also gives the honest reading of `scope_audit.md` §A: GAN-family coverage on the
small-scale side is already provided by TimeGAN, so DoppelGANger adds citation completeness
rather than a missing family. The plan (R11b item 4) already marks it "cite without running";
that stands, but the *reason* must be in the text.

---

### 1.3 Diffusion-TS — Yuan & Qiao. *ICLR 2024*. `yuan2024diffusionts`

**What it is.** A continuous-state denoising diffusion model for multivariate time series built
on an encoder–decoder Transformer with disentangled trend/seasonality decomposition; it is
trained to reconstruct the clean sample rather than the noise at each step, with an added
Fourier-domain loss, and extends to forecasting/imputation without architectural change.

**How it relates.** 36gt calls it "directly comparable," and on the *small-scale* benchmarks
it is — it is the strongest recent continuous-sequence diffusion baseline and the natural
addition to Table 5. On the EHR corpora it is not comparable without a modelling contribution:
its state space is continuous, so applying it to a 6,558-way multi-hot column requires exactly
the relaxation-plus-binarisation step whose decode rule is Contribution 1's subject. **This is
the cleanest external hook for the decode finding in the whole citation list** — the paper
should say plainly that any continuous-diffusion method applied to binary codes inherits the
thresholding question, and that its Fourier-domain loss is the same family of trick as our own
FFT pathway (`limitations.md` §L5), which is worth one sentence of positioning.

---

### 1.4 Latent Diffusion (LDM) — Rombach, Blattmann, Lorenz, Esser, Ommer. *CVPR 2022*, 10674–10685. `rombach2022ldm`

**What it is.** Trains a DDPM in the latent space of a pretrained autoencoder rather than in
pixel space, and adds cross-attention to the UNet backbone for general conditioning.

**How it relates.** It is the architectural ancestor our two-stage pipeline is an instance of,
and 36gt is right that a paper whose title invoked latent diffusion did not cite it. Beyond
attribution it does load-bearing work for the rescoped framing: LDM's autoencoder produces a
*continuous* latent decoded by a continuous decoder, so the decoder-head question — how a
latent becomes a set of discrete codes — simply does not arise there. Importing the latent
recipe into the EHR setting *creates* that question, which is why the head axis is where the
variance lives in our results and why sampler/geometry (the axes LDM actually varies) are
second-order in ours. One sentence, placed in the positioning paragraph.

---

### 1.5 REPA — Yu, Kwak, Jang, Jeong, Huang, Shin, Xie. *ICLR 2025* (Oral). `yu2025repa`

**What it is.** A *training-time regulariser*, not an architecture: it projects the noisy-input
hidden states of a diffusion/flow transformer and aligns them with clean-image representations
from an external pretrained visual encoder (e.g. DINOv2), speeding SiT training by >17.5×.

**How it relates.** It is the strongest current statement of the "generation-friendly latent"
thesis that our InfoNCE contrastive term is a small instance of, and 36gt names it for exactly
that reason. Cite it in the *Generative Latent Spaces* paragraph alongside the existing
`zhu2024stabilize` / `hu2023complexity` citations. **It also sets a bar we must acknowledge:**
REPA reports a large, well-isolated effect from latent-space regularisation, whereas our λ
result is a single-seed, label-swapped, best-in-block observation with no dispersion estimate
(`traceability_audit.md` §3 rows 3/4/10/11; `contribution.md` §3 row 14). The honest
positioning is that our contrastive term is the same *kind* of intervention at a far smaller
measured effect, and we should say so rather than let the citation imply parity.

**Year trap.** Cite as **2025**, not 2024. arXiv v1 is October 2024; the venue is ICLR 2025.

---

### 1.6 Med-BERT — Rasmy, Xiang, Xie, Tao, Zhi. *npj Digital Medicine* 4:86, 2021. `rasmy2021medbert`

**What it is.** BERT-style masked-language-model pretraining over structured EHR — codes as
tokens with visit and serialisation embeddings, pretrained on 28.5M patients' records and
fine-tuned for disease prediction.

**How it relates.** Cite-only, and the paper must say why in the same breath, because 36gt
himself flags it as "an AR-EHR anchor … given the AR-over-codes head is the centerpiece":
**Med-BERT is a predictive/representation model, not a generator**, and its masked objective
is *bidirectional*, not autoregressive. It is the right anchor for "codes-as-tokens
transformer over EHR" as a modelling idiom, and it is the wrong anchor for the AR head
specifically. Getting that distinction right in one sentence signals to 36gt that the citation
was engaged with rather than inserted. It is also a natural bridge into §1.7: a masked-LM
objective over codes is the training-time face of the same conditional-independence structure
that §1.7's diffusion models make explicit at sampling time.

---

### 1.7 The discrete / masked-diffusion LM line (R8b)

These four are not in 36gt's list. They are required anyway: the paper's head axis is a
*binary* (factorized single-step vs. fully autoregressive), and by resubmission a reviewer will
ask "what about masked diffusion LMs, which model joint structure without being AR?" Left
unaddressed that is a fresh weakness; addressed, it generalises the claim.

**The argument the citations support** (`THEORY.md` §5, eqs. 6–8): within one denoising step a
masked-diffusion LM predicts all currently-masked tokens *conditionally independently* — the
same product family that Proposition 1 charges $\mathrm{TC}(c\mid z)$ for — and recovers joint
structure only *across* refinement steps. So these models are not a counterexample to the head
axis; they are a third point on a **joint-capability spectrum**: single-step factorized
($\approx$ our focal head) → $K$-step masked diffusion → fully autoregressive ($K$ = codes per
visit). The prescription in `contribution.md` T2 becomes "use a **joint-capable** decoder,"
which is more general and harder to dismiss as a known inductive bias (uabk Q2).

- **D3PM** — Austin, Johnson, Ho, Tarlow, van den Berg. *NeurIPS 2021*. `austin2021d3pm`.
  Generalises diffusion to discrete state spaces via structured categorical corruption
  processes (uniform, ordinal-Gaussian, nearest-neighbour-in-embedding, and **absorbing
  `[MASK]` states**), explicitly connecting diffusion to autoregressive and mask-based models.
  *Relation:* the origin of the absorbing-state formulation our spectrum argument rests on, and
  the paper that first drew the AR↔diffusion connection we are quantifying in a multi-hot
  domain.
- **SEDD** — Lou, Meng, Ermon. *ICML 2024* (Best Paper), PMLR 235:32819–32848. `lou2024sedd`.
  Trains discrete diffusion with **score entropy**, learning ratios of the data distribution
  between token states; beats GPT-2 at matched scale and supports arbitrary-order infilling.
  *Relation:* the strongest evidence that discrete diffusion can approach AR quality, i.e. the
  evidence that the spectrum's right end is reachable — which is why our claim must be stated
  as "joint-capable," not "autoregressive."
- **MDLM** — Sahoo, Arriola, Schiff, Gokaslan, Marroquin, Chiu, Rush, Kuleshov. *NeurIPS 2024*.
  `sahoo2024mdlm`. Absorbing-state (masked) discrete diffusion with a Rao-Blackwellised
  continuous-time ELBO that reduces to a weighted mixture of classical masked-LM losses.
  *Relation:* the model we actually run. `results/mdlm_ehr/mimic/ksweep_k{1,2,4}/` on disk is
  the R8b $K$-sweep infrastructure; MDLM's ELBO is the object eq. (7) of `THEORY.md`
  decomposes.
- **LLaDA** — Nie, Zhu, You, Zhang, Ou, Hu, Zhou, Lin, Wen, Li. *NeurIPS 2025* (Oral).
  `nie2025llada`. An 8B masked diffusion LM trained from scratch, competitive with LLaMA3 8B on
  in-context learning. *Relation:* the reason the objection will be raised at all — it is the
  existence proof that this family scales, and it is what makes "do diffusion LMs trade joint
  structure for parallelism?" a live 2026 question rather than an academic one. Our $K$-sweep
  is a quantitative answer to it in a domain where joint structure is directly measurable.
  **Venue correction:** the plan assumed ICML 2025 / arXiv-only. It is **NeurIPS 2025, Oral**.

**Honesty constraint on the MDLM number.** `review_response_plan.md` R8b quotes an in-hand
MDLM MIMIC run at MLE_Synth 0.528 / Pearson 0.68 and calls it "consistent with the spectrum
prediction." **Do not cite it as-is.** It was trained under paper2's objectives and budget, so
it needs the same parity audit `r10_parity.md` applies to PromptEHR — and, after
Contribution 1, it needs its *decode rule* checked first, since an MDLM over codes at $K{=}1$
is precisely a single-step factorized head and is exposed to the identical thresholding
failure. A $K$-sweep run with a broken decode would produce a beautiful, meaningless curve.

---

## 2. The "scarcity of frameworks" claim must be deleted

Submitted §1, verbatim:

> "Despite the ubiquity and importance of sequential tabular data, there is a **scarcity of
> dedicated, general-purpose modeling frameworks** designed to effectively capture both the
> complex intra-row relationships (across features) and the inter-row sequential dependencies."

36gt names this sentence as the aggravating factor for the missing citations ("currently
missing **despite a 'scarcity of frameworks' claim**"). It is false as stated — SynTEG,
DoppelGANger, Diffusion-TS, TabSyn, HALO, PromptEHR, TabDDPM and TimeGAN are all dedicated
frameworks, and seven of them are already baselines *in this paper*. Replacement (agrees with
`scope_audit.md` §B.3):

> A number of dedicated frameworks exist — SynTEG \cite{zhang2021synteg}, DoppelGANger
> \cite{lin2020doppelganger}, Diffusion-TS \cite{yuan2024diffusionts}, TabSyn
> \cite{zhang2023mixed}, HALO \cite{theodorou2023synthesize}, PromptEHR
> \cite{wang2022PromptEHR} — and eight of them appear as baselines here. What is scarce is
> not frameworks but a **shared measurement standard**: none of these systems is evaluated
> against a control that isolates within-visit joint structure, and, as we show, the metric
> suite they share awards a near-perfect score to synthetic data in which that structure has
> been destroyed.

That rewrite converts the paper's weakest sentence into a setup for Contribution 2.

---

## 3. Draft related-work section (paste-ready)

Replaces the submitted §1.1. Three paragraphs plus the positioning paragraph, which is
rewritten per `scope_audit.md` §B.3.

> **Synthetic EHR generators.** Discrete per-visit code generators model each visit as a bag of
> codes: HALO \cite{theodorou2023synthesize} uses a hierarchical autoregressive transformer over
> codes, visits, and records; PromptEHR \cite{wang2022PromptEHR} adapts a pretrained
> encoder–decoder LM with demographic prompts; SynTEG \cite{zhang2021synteg} separates temporal
> pattern extraction from per-visit content generation. Med-BERT \cite{rasmy2021medbert} applies
> the same codes-as-tokens idiom with a bidirectional masked objective, though as a predictive
> rather than a generative model. GAN-based sequential generators — EHR-Safe
> \cite{yoon2023ehrsafe} for mixed EHR features, DoppelGANger \cite{lin2020doppelganger} for
> networked time series with metadata — handle heterogeneity but, in the DoppelGANger case,
> address fixed-width continuous series with no per-step code set. Diffusion- and flow-based
> methods apply diffusion to continuous EHR features (MedDiff \cite{he2023meddiff}), to a
> binarised per-patient code matrix (EHRDiff \cite{yuan2024ehrdiff}), to flat per-row latents
> (TabDDPM \cite{kotelnikov2023tabddpm}, TabSyn \cite{zhang2023mixed}), or to decomposed
> continuous time series (Diffusion-TS \cite{yuan2024diffusionts}). Every method in this last
> group that emits discrete codes must convert a continuous output into a code set, and none
> reports the rule it uses — a gap we quantify in §\ref{sec:decode}.
>
> **Generation-friendly latents.** Our two-stage pipeline follows latent diffusion
> \cite{rombach2022ldm}, which trains the generative model in a pretrained autoencoder's latent
> space; TabSyn \cite{zhang2023mixed} is the tabular instance. A parallel line argues that the
> latent should be optimised for *generation* rather than reconstruction alone
> \cite{zhu2024stabilize, hu2023complexity}, of which REPA \cite{yu2025repa} is the strongest
> current statement: aligning a diffusion transformer's intermediate states with a pretrained
> encoder's representations speeds training by an order of magnitude. Our InfoNCE regulariser
> \cite{parulekar2023infonce} is a small instance of the same idea, and we report a
> correspondingly small and under-replicated effect (§\ref{sec:limitations}). We note that in
> the image setting these pipelines decode to a *continuous* output, so the decoder-head
> question central to this paper does not arise there; importing the recipe into coded EHR
> creates it.
>
> **Joint capability of discrete decoders.** The factorized-vs-autoregressive contrast we study
> is one axis of a broader spectrum. Discrete diffusion \cite{austin2021d3pm, lou2024sedd} and
> masked diffusion LMs \cite{sahoo2024mdlm, nie2025llada} predict all currently-masked positions
> *conditionally independently within a single denoising step*, and recover joint structure only
> across refinement steps. They are therefore not a counterexample to a claim about factorized
> heads but a third point on the same axis: single-step factorized, $K$-step masked diffusion,
> and fully autoregressive ($K$ equal to the number of codes in a visit). We make this precise
> in §\ref{sec:theory} and test it with an unmasking-step sweep in §\ref{sec:ksweep}.
>
> **Positioning.** Setting our decoder to a single-step factorized sigmoid head with a pooled
> per-patient latent is *structurally analogous to* the diffusion-on-binary-codes setup of
> EHRDiff \cite{yuan2024ehrdiff}; we do not claim numerical comparability, since EHRDiff was
> not run under our harness. Our contribution is not a new generator but a measurement
> correction: a control that isolates within-visit joint structure, and a decode-rule audit that
> changes the reported standing of the factorized baseline in this literature — including our
> own.

**Sentence to cut** wherever it appears: "Our novelty is the integration and exploration of the
various generative components" (submitted §2, first line). Under the revised framing the
novelty is the null, the metric, and the decode analysis; a sentence claiming novelty in
"integration" reads as an admission and hands 36gt his Originality:2 score.

---

## 4. Verification status — read before pasting

Everything was checked against a fetched page on 2026-07-26. **No entry is UNVERIFIED as a
whole.** Four *fields* could not be confirmed and are annotated in `new_refs.bib`:

| Entry | Unconfirmed field | Handling |
|---|---|---|
| `rombach2022ldm` | `pages` | IEEE numbering 10674–10685 used (dblp/IEEE); the CVF open-access variant 10684–10695 could not be fetched (403). Keep IEEE or drop `pages`. |
| `austin2021d3pm` | `pages` | NeurIPS 2021 proceedings page lists none; the commonly cited 17981–17993 was not confirmed and is omitted. |
| `nie2025llada` | `pages` | NeurIPS 2025 proceedings page lists none; omitted. |
| `zhang2021synteg` | *paper internals*, not a bib field | Only the abstract-level two-stage description is confirmed. Do not describe SynTEG's architecture in prose without opening the PDF. |

Corrections to assumptions in `review_response_plan.md` and in the reviewer's own list:

1. **LLaDA is NeurIPS 2025 (Oral)** — not ICML 2025, not arXiv-only.
2. **REPA is ICLR 2025** (arXiv v1 Oct 2024). 36gt's "Yu et al. (2025), ICLR" is correct;
   citing it as 2024 would be wrong.
3. **SynTEG is JAMIA 28(3):596–604, 2021.** Several aggregators (ouci, Semantic Scholar) say
   volume 27 or year 2020 because of the Nov-2020 online-first date. 36gt's "(2021), JAMIA" is
   correct.
4. **SEDD's ICML 2024 Best Paper award is real** (confirmed on icml.cc). The arXiv comment says
   "Oral" while icml.cc labels the session "Poster" — write "Best Paper," do not write "Oral."
5. **Med-BERT has no page range** — npj Digital Medicine vol. 4, article 86.
6. **DoppelGANger's arXiv v1 has a different title.** Cite the IMC title. The "Best Paper
   Finalist" claim on the authors' repo is author-stated and unconfirmed; do not repeat it.
7. **TabSyn author order:** arXiv and the ICLR camera-ready put Srinivasan 3rd / Shen 4th; the
   iclr.cc virtual site swaps them. `new_refs.bib` follows the two agreeing sources.

---

## 5. Separate bookkeeping defect found while doing this

`git show 818f9b7:paper1/example_paper.bib` defines **21 entries**, but the submitted `.tex`
cites at least these keys that are **not defined there**:

```
theodorou2023synthesize   wang2022PromptEHR   zhang2023mixed   karras2022elucidating
beigi2023simulants        kotelnikov2023tabddpm   zhu2024stabilize   hu2023complexity
parulekar2023infonce      solatorio2023realtabformer   wang2022transtab
```

Either the submitted PDF rendered `[?]` for those citations, or the committed `.bib` was
truncated after submission. Both need checking against the submitted PDF, and the `.bib` must
be repaired before resubmission. `new_refs.bib` §5 restores three of the eleven under the exact
keys the `.tex` already uses; the remaining eight still need verified entries. This belongs in
`bookkeeping.md`'s action list — flagged here because it surfaced during citation
verification, not to duplicate that note.
