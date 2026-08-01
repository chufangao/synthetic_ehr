# Changes since the 2026-07-02 review (R1–R10)

Status: all items landed 2026-07-11 (text fixes + R1 rerun matrix complete, 27/27 jobs, 0 fail;
build clean 27 pp / 0 undefined / 0 overfull).

- **R1 / W1 (confirmed bug).** `figures/calib_guidance_probe.py` now passes
  `gen_temp/gen_topk` to the calibrated deliverable draw (previously decoded at temp 1.0 while
  its baselines decoded at 0.7). ALL temp-0.7 probes re-run after the fix
  (`figures/run_t07_r1fix_rerun.sh`); pre-fix JSONs archived in `old/pre_r1fix_jsons/`; tests
  17/17. Vanilla/static cells reproduce exactly (regression check). Corrected numbers — every
  qualitative claim SURVIVES and two STRENGTHEN:
  - §4.6 support-hole rescue: 0.245→**0.422**±.002 (was 0.394) — the rescue *improves* once the
    calibrated arm decodes at temp 0.7; boosted-raised fraction 94.8%→**77.6%**; support-hole
    example is now a *precise* rescue (0→0.22% vs 0.3% target; was an overshoot 0→2.3%); the
    honest limit rephrased: median rare boosted code recovers 0.10→0.49 of target (partway, not
    overshoot); suppression rel-err cut 2.5×/2.8× (was 5.4×/3.7×).
  - `tab:dpocalib`: C=4 calibrate-on-vanilla 0.410±.002 vs DPO 0.348±.001 (paired Δ +0.062,
    t=65); C=8 0.550±.002 vs 0.441±.002 (Δ +0.109, t=98). The old "marginal at C=8" (+0.008,
    t=2.9) becomes STRICTLY WORSE AT BOTH budgets, gap widening with budget — the negative is
    stronger. The suspicious 0.435≈0.437 coincidence disappeared, as the review predicted.
  - `tab:dpostrength`: none 0.410 / 500 0.359 / 1500 0.348 / 3000 0.354; PJ monotone in DPO cpt
    inflation (55.7/58.0/59.6/59.8) — mechanism story intact.
- **R2 / W6 (controller vs eval decode).** Measured the inclusive-vs-structured π̂ gap on a
  wk5 batch (`figures/r2_pihat_gap.py`, `figures/r2_pihat_gap.json`): inclusive is uniformly
  ~14% higher (cpt 70.1 vs 62.5; 1562 codes higher vs 0 lower), rank-identical (Pearson 0.998),
  tail-clean (tail L1 0.05); L1 gap 7.6 = 13% of distance-to-target 57.2. Took the measured
  fallback: new Appendix paragraph "What the controller measures vs. what the eval scores"
  justifies the inclusive target and names the structured-decode change as future work.
- **R3 / W3 (√k schedule).** Theorem example corrected to the harmonic η₀/k; every √k
  recommendation now states √k is not square-summable and carries the neighbourhood guarantee
  only (body §2/§4.5, Appendix B restatement + Honest scope, `theory.md` §6.3/§6.5).
- **R4 / W4 (AUC → accuracy).** All body mentions of discriminator/TSTR "AUC" renamed to
  accuracy (8 sites incl. the checklist), matching the appendix metric definitions.
- **R5 / W5 (de-circularization scope).** Setup and metric-definitions now state the one
  train-referenced exception (`tab:stdmetrics`); the inline thinning 0.892 is labeled
  PJ_train.
- **R6 / W2 (novelty).** Absolutes hedged to "to our knowledge" + axis-specific deltas; added
  verified citations: Borysov et al. 2019 (population synthesis w/ IPF, arXiv:1808.06910),
  Andrieu & Thoms 2008 (adaptive MCMC), Meister et al. 2024 (distributional alignment,
  arXiv:2411.05403); FairGen bib entry corrected (real title/authors, EMNLP 2025). R6b
  reframings D1 (realization-map novelty, intro + related work), D2 (joint-non-regression as a
  mechanism-backed property, positioning + §joint), D5 (problem novelty, intro) landed as text.
- **R7 / W7 (integrity).** HALO DPO-then-calibrate seed count corrected 5→3 (only s0–2 exist);
  prereg bot25 disclosure now carries the frozen single-seed value AND the current 5-seed
  recompute (0.069±.003 vs 0.186±.005, same ordering).
- **R8 / W8.** Prereg scope sentence added (frozen prereg locked the sibling FK/frequency-noise
  study; calibrated guidance exploratory-then-validated).
- **R9 / W9.** §joint and Positioning now state the MIMIC-IV φ 0.753→0.700 dip plainly.
- **R10 / W10.** RLTF cpt 14.2→13.9; paired Δ 0.019→0.017 (recomputed from artifacts);
  TSTR TOST CI corrected to [−0.094, +0.048], Δ*=0.094; tab:overemit caption reconciles the
  80.6 vs 82.0 cpt (different draws); ± convention sentence added; soft-floor claim now
  acknowledges the below-floor −C pinning; FK-G approximate-consistency concession added (in
  FK's favor); `pi_floor=None` guard added in `_logit_guidance.py`.
