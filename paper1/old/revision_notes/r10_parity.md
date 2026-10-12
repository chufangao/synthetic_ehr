# R10 — Reimplementation parity and label-heuristic sensitivity (36gt Q3)

> *"One baseline was reimplemented with parity not guaranteed, and some labels were added
> with a heuristic. How sensitive is the comparison to these choices?"* — Reviewer 36gt

The honest answer is worse than the reviewer assumes on both counts.

---

## 1. What was reimplemented

The paper discloses one reimplementation (appendix, "Implementation Details for HALO and
PromptEHR"):

> "Furthermore, we reimplemented PromptEHR after encountering issues running the original
> codebase, so complete parity with the original work is not guaranteed."

**Both EHR baselines are reimplementations.** Verified from the module docstrings:

| Baseline | Status | Evidence |
|---|---|---|
| PromptEHR | **Reimplemented** ("faithful but minimal port") | `src/run_promptehr.py:1` — *"PromptEHR — port of reference/PromptEHR (BART encoder-decoder, span-infilling)"* |
| HALO | **Reimplemented — not disclosed in the paper** | `src/run_halo.py:1-2` — *"HALO — port of the inpatient bit-vector autoregressive transformer (reference/HALO\_Inpatient/model.py + train\_model.py + test\_model.py)"* |

Neither official codebase is in the repo: there is no `reference/` directory. Both ports are
self-contained (`run_promptehr.py` 1190 lines, `run_halo.py` 975 lines) with no dependency on
`pytrial`, `promptehr`, or the HALO release.

### 1.1 Documented deviations from the reference (from the docstrings)

**PromptEHR** — kept: BART encoder-decoder backbone, span-infilling objective, per-visit token
grammar with section markers, code-type-aware sampling. **Dropped / changed:**

| Deviation | Stated rationale | Risk |
|---|---|---|
| One shared `lm_head` + `SectionFSM` logit mask, instead of PromptEHR's **one `lm_head` per code type** | "for from-scratch training a shared head + grammar mask is equivalent in expressivity and far simpler" | Equivalence is asserted, not measured. Affects per-code-type calibration → **directly affects Prevalence Pearson**, the metric on which PromptEHR scores 0.419 (vs HALO 0.951). |
| **Trained from scratch**; no pretrained BART weights | not stated | PromptEHR's central claim is *prompt learning on a pretrained LM*. Training from scratch removes the mechanism the method is named for. This alone can explain its weak MIMIC numbers. |
| `NumericalConditionalPrompt` / `CategoricalConditionalPrompt` removed | "the `run_*.py` interface has no static (per-patient) features" | Removes the conditioning pathway. |
| HF `Trainer`, `BartTokenizer` word-level roundtrips, dill/lightning/pytrial removed | simplification | Low risk. |

**HALO** — "Intentional simplifications vs reference": no label-conditioning slot; numerical
columns discretized into K=20 quantile bins; single-stage training (no separate label-prior
model).

### 1.2 The parity problem the reviewer did *not* see: training budget

From `results/<model>/<dataset>/baseline/config.json` + `status.json`:

| Run | kwargs | wall clock |
|---|---|---|
| HALO / MIMIC | `n_iter=2`, `batch_size=32` | 3.13 h |
| HALO / Synthea | defaults (`n_iter=25`) | 0.06 h |
| PromptEHR / MIMIC | defaults (`n_iter=25`, `batch_size=32`, `n_layer=3`, `n_embd=128`, `lr=5e-5`) | **0.20 h** |
| PromptEHR / Synthea | defaults | 0.06 h |
| SeqSynTab `ar_mh` / MIMIC | `vae_n_iter=30`, `diff_n_iter=5000`, `d_token=32` | 7.86 h |
| SeqSynTab `ar_mh_fm` / MIMIC | as above + `diff_method=fm` | **10.37 h** |

**HALO on MIMIC was trained for two epochs. PromptEHR on MIMIC was trained for twelve
minutes, against 7–10 GPU-hours for every SeqSynTab variant it is compared to.** The paper
reports beating both. This is a 30–50× compute asymmetry in favour of the proposed method
and it is not disclosed anywhere in the submission. Any claim of the form "SeqSynTab exceeds
HALO" is, as it stands, uninterpretable.

### 1.3 Published reference numbers — status

**None are recorded on disk.** Searched `paper1/*.md`, `paper1/example_paper.bib`, `src/`,
`tests/`, and all `results/**` — no file contains a HALO or PromptEHR number attributed to
the original papers. The bib entries carry only citation metadata.

**These must be looked up from the published papers.** The exact numbers needed:

*From Theodorou, Xiao & Sun (2023), "Synthesize high-dimensional longitudinal electronic
health records via hierarchical autoregressive language model", Nat. Commun. 14:5305 —
MIMIC-III inpatient setting:*
1. Per-code prevalence Pearson (or R²) of HALO synthetic vs real, MIMIC-III.
2. Reported TSTR / "train-on-synthetic" downstream metric and the exact task + classifier.
3. Training budget: epochs/steps, batch size, model dims (`n_layer`, `n_head`, `n_embd`).
4. Code-vocabulary size and visit-count cap used.
5. Reported privacy numbers (NNAAR / MIA) if any, with attack definition.

*From Wang & Sun (2022), "PromptEHR", EMNLP:*
6. Reported perplexity / generation-quality numbers on MIMIC-III and the exact split.
7. Whether the reported results use pretrained BART weights (they do) and which checkpoint.
8. Training budget and model size.
9. Any prevalence-correlation or TSTR number reported, with task definition.

Without (1)–(9) the appendix cannot state "reference implementation reports X, we obtain Y."

---

## 2. The "heuristic labels" 36gt refers to

Two distinct label heuristics are in play. 36gt's phrase ("some labels were added with a
heuristic") most directly matches the second, but both are load-bearing.

### 2.1 `EXPIRE_FLAG` as the sole downstream label

`src/eval.py:74-80`:

```python
PER_DATASET_LABEL = {
    "mimic":             "EXPIRE_FLAG",
    "synthea_covid_10k": None,
}
```

`EXPIRE_FLAG` is a **patient-level, time-invariant** MIMIC-III field, replicated onto every
visit row and then reduced with `label = group[label_col].max()`
(`eval.py:246`, `eval.py:359`). Consequences:

- `MLE_Synth_Accuracy` — the paper's only utility metric on MIMIC — is one binary task
  (in-hospital mortality) with a **1-layer, 32-hidden-unit LSTM** (paper appendix
  "ML-Utility Hyperparameters"). f6nx already flags this: *"MLE\_Synth is a single easy
  downstream task."*
- Because the label is constant across a patient's visits, a generator that reproduces the
  *marginal* prevalence of mortality-correlated codes scores well without reproducing any
  temporal or joint structure. This is exactly f6nx's "scrambled code combinations" objection.
- Synthea has `None`, so **there is no utility metric at all on the second corpus** — the
  cross-regime claim rests on Pearson and privacy only.

### 2.2 The "custom patient-expiry code" majority heuristic for HALO / PromptEHR

Paper appendix, verbatim:

> "Since it is not trivial to include demographic information in a purely visit-code-based
> generator in our baselines, we create a custom 'patient expiry' code for each visit such
> that if the model generated the code in the mode majority of visits (by taking the mode of
> presence of the code over all visits), we would label the entire patient as 1, otherwise, it
> would be 0."

(Algorithm 3, "Majority-Based Patient Labeling": append 1/0 per visit for presence of
`c_exp`, then `L = mode(presence_list)`.)

This applies **only to HALO and PromptEHR**, not to SeqSynTab — SeqSynTab carries
`EXPIRE_FLAG` natively as a categorical column (`config.json`:
`"cat_cols": ["GENDER", "EXPIRE_FLAG"]`). So the two arms of the headline comparison get
their labels by **different mechanisms**:

| Arm | How the synthetic patient's label is obtained |
|---|---|
| SeqSynTab (all 13 variants) | direct: `EXPIRE_FLAG` is a generated categorical column |
| HALO, PromptEHR | indirect: presence of an injected expiry *code*, reduced by **mode over visits** |

The mode reduction is a **majority vote, not an "any"**. A patient whose expiry code appears
in 2 of 5 generated visits is labelled 0. Since mortality prevalence in MIMIC is ~10%, and
autoregressive code generators emit rare codes sparsely, the mode rule **systematically
suppresses the positive class** for the baselines relative to the direct-column mechanism used
for the proposed method. This is a plausible, uncontrolled, one-directional bias in
`MLE_Synth_Accuracy` — the metric on which the paper claims to beat HALO.

### 2.3 Which conclusions depend on these choices

| Conclusion | Depends on `EXPIRE_FLAG` choice? | Depends on the mode-vote heuristic? | Depends on reimplementation parity? |
|---|---|---|---|
| Decoder head dominates on MIMIC (abstract i) | **No** — holds on Prevalence Pearson alone, which is label-free, and the focal/AR Pearson gap (0.43→0.98) is enormous. **Also holds entirely within SeqSynTab**, so no baseline is involved. | No | No |
| "SeqSynTab exceeds HALO on utility" (§4, conclusion) | **Yes** | **Yes** | **Yes** — and additionally invalidated by the 2-epoch HALO budget |
| "SeqSynTab exceeds HALO on Pearson" | No (label-free) | No | **Yes** (2-epoch budget) |
| "PromptEHR trails badly" (Pearson 0.419) | No | No | **Yes** — from-scratch BART + shared-head substitution is the likeliest cause |
| FM > diffusion (abstract ii) | Uses `MLE_Synth`, so yes | No (SeqSynTab-internal) | No |
| Sequential > pooled (abstract iii) | Yes | No | No |
| Cardinality-regime claim (abstract v) | Partly — Synthea has no label at all | No | Yes for the baseline columns |
| Privacy claims (NNAAR, MIA) | No — both are label-free set-distance metrics | No | Yes (budget affects memorisation) |

**Bottom line for the rebuttal:** the paper's *own-architecture* claim (decoder head dominates)
is robust to all three concerns. Every claim that involves HALO or PromptEHR is not.

---

## 3. Concrete sensitivity checks to run

Ordered by cost/payoff. All are analysis-only or cheap re-runs; none require new modelling.

### C1 — Label-rule sensitivity for the baselines *(analysis-only, hours)*
Re-derive `MLE_Synth_Accuracy` for HALO and PromptEHR on MIMIC under three labelling rules,
holding the generated `synth.csv` fixed (they are on disk):
- **(a) mode over visits** — current rule;
- **(b) any-visit** — `L = max(presence_list)` (matches `eval.py`'s `group[label].max()`
  reduction used for SeqSynTab, so this is the *parity* rule);
- **(c) last-visit** — clinically the natural encoding of in-hospital death.

Implementation: the expiry-code decoding lives in the HALO/PromptEHR eval path; add a
`--expiry-reduction {mode,any,last}` flag and re-run `eval.py` only (no regeneration).
**Report all three in the appendix.** If the HALO ranking changes between (a) and (b), the
"exceeds HALO on utility" claim must be withdrawn, not hedged.

### C2 — Compute-matched baseline re-runs *(GPU, ~30 h)*
Re-run HALO and PromptEHR on MIMIC at a budget matched to SeqSynTab's AR variants
(≈8 GPU-h each): HALO at `n_iter` chosen to reach ~8 h (2 epochs → ~5 h/epoch, so
`n_iter≈2` is *already* 3.1 h — re-run at `n_iter=6`, and report the loss curve);
PromptEHR at `n_iter` scaled from 25 → ~1000 (0.2 h → ~8 h) **and** with pretrained BART
weights loaded. Report both the as-submitted and the compute-matched numbers.
This is the single highest-value item in R10: it is the difference between "we beat HALO"
and "we beat a 2-epoch HALO."

### C3 — Label-free-only headline *(text, free)*
Restate the main MIMIC comparison on **Prevalence Pearson + NNAAR + MIA** — all three are
label-free — and demote `MLE_Synth` to a secondary column with an explicit caveat. This
immunises the headline against both C1 and §2.1 in one move, and it also answers f6nx (whose
objection is that `MLE_Synth` is too easy).

### C4 — Disclose the HALO reimplementation *(text, free, mandatory)*
Amend the appendix sentence to cover both baselines and list the documented deviations
(§1.1 above) in a table. Concealing that HALO is also a port, while disclosing it for
PromptEHR, reads as selective disclosure.

### C5 — Second downstream task *(analysis, ~1 day)*
Add one non-mortality MIMIC task (e.g. 30-day readmission from visit timestamps, or
next-visit ICD-chapter prediction) so `MLE_Synth` is not a single easy binary. Feeds f6nx's
weakness as well.

### C6 — Co-occurrence metric on the fixed `synth.csv` *(free, R1)*
`paper1/tools/cooccur_metrics.py` already exists. Running it on the existing HALO /
PromptEHR / SeqSynTab outputs gives a label-free joint-structure metric that is immune to
every issue in this document.

### Verification gate
Per the review-response plan, R10 passes when: every conclusion in the paper is tagged
**sensitive** or **insensitive** to (i) the labelling rule, (ii) reimplementation parity,
(iii) training budget; and every *sensitive* conclusion is hedged in the main text, not
only in the appendix.
