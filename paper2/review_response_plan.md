# Plan to Address the Review

Derived from `review_neurips_claude.md`. Ordered by priority. Each item: what to change, where, and how to verify. Effort tags: **[code+rerun]** needs GPU re-runs; **[text]** is edit-only; **[analysis]** is a cheap recompute.

## Tier 0 — Must fix before resubmission (a reviewer can sink the paper on these)

### R1. Fix the temperature confound and re-run the temp-0.7 experiments — [code+rerun]  (addresses W1)
- **Change:** in `figures/calib_guidance_probe.py:210`, pass `gen_temp=args.gen_temp, gen_topk=args.gen_topk` to the calibrated deliverable draw (match L184–185).
- **Re-run:** `run_mdlm_dpocalib.sh`, `run_mdlm_dpocalib_seeds.sh`, `run_mdlm_dpostrength_probe.sh`, and the §4.6 manufactured-under-emission probe (whatever produced `a3_upcalib_t07_*.json`). Regenerate `aggregate_dpocalib.json`, `tab:dpocalib`, `tab:dpostrength`, and the §4.6 numbers.
- **Expected outcome to check honestly:** the "support-hole rescue" (0.245→0.394) will likely shrink once the calibrated arm decodes at temp 0.7 like its baselines. Report whatever it is. The DPO-then-calibrate ≤ calibrate-on-vanilla ordering should survive (both arms were equally affected); confirm it does.
- **Verify:** rerun `pytest tests/`; diff new aggregate JSONs; confirm the 0.435≈0.437 coincidence disappears (the temp-0.7 calibrated number should no longer equal the temp-1.0 headline).

### R2. Make the MDLM controller measure what the eval scores — [code+rerun] (addresses W6)
- **Change:** give the MDLM path the HALO treatment — truncate the controller's bag-decode at EOS/visit structure so `decode_streams_to_bags` (or a new wrapper) matches `run_mdlm_ehr._decode_stream`. Simplest: have `measure_pi_hat` decode via the same structured path the eval uses, or truncate streams at first EOS before `decode_streams_to_bags`.
- **Re-run:** the headline MDLM grids (MIMIC-III/eICU/MIMIC-IV, 5 seeds). This may *change* headline PJ (plausibly upward, since the controller stops over-suppressing to hit an inflated inclusive target).
- **Fallback if not re-running:** if the gap is measured to be small, keep the current pipeline but add a paragraph quantifying inclusive-π̂ vs structured-π̂ on wk5 and justify the inclusive target explicitly.
- **Verify:** compare inclusive vs structured π̂ L1 on one wk5 batch; confirm the MIMIC-IV mass under-shoot (0.56×) moves in the predicted direction.

## Tier 1 — Text/analysis fixes (cheap, high credibility payoff)

### R3. Correct the √k schedule claim — [text] (W3)
- Either (a) recommend the **harmonic** schedule ηₖ=η₀/k for the a.s.-convergence statement, or (b) keep √k but re-cast its guarantee as neighborhood/Polyak–Ruppert-averaged convergence and remove it as the example satisfying Σηₖ²<∞.
- Edit `main_neurips.tex:369–371, 1268–1269`, §3 and §5.6 recommendation, and `theory.md` §6.3.

### R4. Rename "AUC" → "accuracy" everywhere in the body — [text] (W4)
- `main_neurips.tex` lines ~142, 186, 422, 473, 494, 748, 769 (and abstract if present). The appendix definitions are already correct.
- Optional stronger fix: compute real ROC-AUC in `src/eval.py` for the discriminator and TSTR (better for imbalanced `EXPIRE_FLAG`) and report that instead — but then it is **[code+rerun]**.

### R5. Scope the de-circularization claim — [text] (W5)
- Reword Setup (L392) and Appendix (L975): headline PJ/Pearson/R²/RMSE are test-referenced **except** `tab:stdmetrics`, which is train-referenced (already labeled in its caption). Annotate the inline "thinning PJ 0.892" as PJ_train.
- Alternatively recompute the standard-metrics cells on test (cheap **[analysis]**) and make the claim literally true.

### R6. Hedge the novelty framing + add citations + fix bib — [text] (W2, defensive)
- Soften "we are unaware of prior work" / "no prior method" to axis-specific deltas (logit-bias actuator vs. reweight/resample; population marginal vs. per-sample/per-sequence).
- Add: Borysov et al. 2018 (deep population synthesis + IPF/IPU, arXiv:1808.06910); Andrieu & Thoms 2008 (adaptive MCMC tutorial); the distributional-alignment-of-LLMs goal precedent (arXiv:2411.05403); optionally maxent/PCD population synthesis and GUARD (ICLR 2025). *Verify each arXiv id and author list before citing — do not trust an unverified 2026 id.*
- Fix the FairGen `.bib` entry (title "…via Adaptive Latent Guidance," EMNLP 2025; real author list) and note RLTF is a workshop paper.

### R6b. Strengthen the novelty — positive directions (W2, offensive)
Hedging + citations (R6) only *defends* the claim; it does not answer "this is just a combination of known pieces." The current pitch is an **intersection** ("no prior method occupies this point"), which is fragile because each mechanism piece is individually known (logit bias = Menon 2021; closed loop = Mirostat / adaptive MCMC; marginal target = GDC/CGM; IPF update = Deming–Stephan/Sinkhorn). Convert the contribution from an *asserted intersection* into a **property with a mechanism only this approach delivers**. Directions, cheapest first — recommend at least D1+D2+D5 (text/analysis) plus D3 (a demo that doubles as the "isn't this just IPF?" rebuttal) for resubmission; D4/D6 are stretch.

- **D1 — Make the theory the novelty, not a garnish. [text, low].** The genuinely new object is the realization map Π: (per-code logit bias) → (patient-level population prevalence) — a *union-over-positions composed with intra-patient co-occurrence*, i.e. a nonlinear **set-valued** functional of per-position logits. The (J−I)b₁ one-shot-bias lemma and the diagonal-dominance contraction are results *about this specific map*, which neither adaptive MCMC (tunes a scalar acceptance rate) nor classical IPF (operates on an explicit table where the update is exact and needs no loop) faces. Reframe §3–§4 so the headline is "marginal-matching *through a union nonlinearity* is provably biased one-shot and needs the loop — a regime table-based IPF and scalar-target SA never enter." This is a real analytical delta, and it directly neutralizes the two overclaimed framings by showing *why* your setting is not the classical one.

- **D2 — Elevate "joint non-regression" from a sentence to a claimed property. [text→analysis, low–med].** The most differentiating fact is: fix the marginal *without* regressing the joint. Every natural precedent fails it — reweight/resample (population-synthesis IPF/IPU, FK) collapse the joint (= thinning), and weight fine-tuning (CGM/GDC) risks joint drift. Argue (to first order / empirically, **not** as an exact theorem — your own MIMIC-IV φ 0.753→0.700 is the honest boundary) that an additive per-code logit tilt on a *frozen* sampler reweights the per-code marginal while approximately preserving the sampler's conditional odds-ratio structure, then show the competitors measurably don't. Turns "marginal-accurate ∧ joint-non-regressing" into a checkable property no precedent has — likely the single strongest reframing available.

- **D3 — Turn the head-to-heads into *demonstrated* (not asserted) novelty. [code, med].** Instantiate the natural form of each precedent and show it fails on the property that matters: (i) a Mirostat/adaptive-MCMC-style **scalar** controller — a single knob cannot hit a K-dim marginal; (ii) the population-synthesis **reweight-to-marginal** (IPF/IPU) baseline — show it collapses the joint exactly like thinning, making "logit-bias vs reweight" the decisive axis. Note the reweight precedent likely *is* your thinning baseline, so this *strengthens* the paper: the closest prior mechanism = the collapsing baseline you already beat. Result: a positive claim ("we beat the natural instantiation of every precedent on joint-preservation") instead of "no one occupies our point."

- **D4 — Formalize cross-decoder universality. [text→small code, med].** "The same controller on softmax + sigmoid + AR + diffusion" is currently an empirical demo. State the minimal actuator interface (write access to pre-normalization code logits) and argue the update/contraction is normalization-agnostic, so the controller provably applies to any decoder exposing that interface. Converts "we tried two models" into "a controller for a decoder *class*" — a more general contribution than a combination.

- **D5 — Lead with problem novelty. [text, low].** Prior EHR-synthesis work optimizes realism/utility (TSTR), which you show is *insensitive* to the prevalence-tail defect. "Per-code population-prevalence fidelity vs. held-out test, on a *frozen* generator, as the deliverable for prevalence-native downstream use" is itself a contribution (a defect invisible to standard metrics that biases epidemiological use). Pairing a new *problem* with the method is more robust than mechanism novelty alone and frames the whole paper around a gap, not a knob.

- **D6 — (Higher-risk) Generalize the operator beyond marginals. [code, high].** The limitation "corrects marginals only" invites "narrow trick." A small result closing the loop on a *second* functional — a pairwise co-occurrence target, or a conditional P(B|A) — would show the closed-loop-through-a-sampler principle is a general inference-time output-statistic controller, not a per-code marginal trick, and raises the contribution ceiling substantially. Only attempt after the Tier-0 fixes; do not let it delay resubmission.

### R7. Fix the seed count and the prereg figure — [analysis] (W7)
- Change "0.719±.002 (5 seeds)" → "(3 seeds)" at `main_neurips.tex:1118` (only s0–2 exist), or run the 2 missing HALO-composition seeds to make it 5.
- Regenerate the prereg "0.029 vs 0.076" disclosure from current artifacts (currently 0.069 vs 0.180), or clearly label it as the frozen-date single-seed coverage-Jaccard value with the current value alongside.

## Tier 2 — Honesty/polish (do if time permits)

### R8. Clarify the preregistration's scope — [text] (W8)
- One sentence in §5.7/Appendix: the frozen prereg locked a sibling FK/frequency-noise study with a bot25 primary; calibrated guidance is exploratory-then-validated on the same de-circularized harness. Keep the honest endpoint-switch disclosure.

### R9. State the MIMIC-IV joint regression plainly — [text] (W9)
- In §Joint, note φ 0.753→0.700 on MIMIC-IV is a small real regression (not "≈ vanilla"); "preserves" = non-regression is fair on MIMIC-III/eICU.

### R10. Minor code/number cleanups — [text/analysis] (W10)
- Standardize the ± convention (pick sample or population std; state which) across `aggregate_*.py`.
- Reconcile `tab:overemit` wk5 cpt (80.6) with `tab:marginal` (82.0); RLTF cpt 14.2→13.87; Δ 0.019→0.017; TSTR CI +0.06→+0.048; unify §4.6 (0.394) vs App (0.401) as either one experiment or two clearly-distinct ones.
- Add a guard so `pi_floor=None` doesn't hit `clamp_min(None)` (`_logit_guidance.py:208, 294`).
- Soften "soft floor cheaply lowered" to acknowledge the deterministic b=−C fixed point below the floor.
- Add one sentence conceding FK-G's standardization/EMA/argmax make it approximately (not exactly) consistent — framed as *in FK's favor*, so the negative result stands.

## Suggested sequencing
1. R1 + R2 in parallel (both are code+rerun; R1 is the credibility-critical one). Rerun the test suite after each.
2. While GPUs run: R3–R6 (text) and R7 (analysis).
3. Fold rerun numbers into `tab:dpocalib`/`tab:dpostrength`/§4.6 and the MDLM headline; update `REPRODUCE.md`.
4. R8–R10 as a final polish pass.

## Global verification
- `pytest paper2/tests/` stays green (currently 17/17, `longehr` env).
- Every changed table re-traced to its regenerated artifact (as in the original cross-check).
- A short "changes since submission" note listing R1–R7 for the rebuttal.
