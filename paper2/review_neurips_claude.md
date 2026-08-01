# NeurIPS Review — "Calibrated Guidance: Training-Free Inference-Time Control of Population Marginals in Discrete Generative Models"

**Reviewer stance:** harsh but fair. I read the full paper (main + appendix), `theory.md`, `prereg.json`, and audited the code (`code/_logit_guidance.py`, `_mdlm.py`, `_fk_smc.py`, `_pearson_potential.py`, `run_mdlm_ehr.py`; `figures/*`; `src/eval.py`, `src/run_halo.py`) and the result artifacts (`eval/*`, `figures/*.json`). I re-ran the shipped test suite (17/17 pass) and recomputed headline numbers from artifacts.

**Recommendation: Borderline (5/10). Weak reject as submitted; a clear path to weak accept (6–7) exists if the confirmed bug, the theory error, the two metric-labeling overclaims, and the novelty framing are fixed and the two contaminated experiments are re-run.**

---

## Summary

The paper documents that discrete EHR generators miscalibrate the rare-disease tail (masked-diffusion over-emits, truncated autoregressive under-emits) and proposes **calibrated guidance**: a training-free, inference-time controller that adjusts a per-token additive logit bias by projected Robbins–Monro stochastic approximation until the realized population marginal matches a target π*. It contributes (i) a fixed-point / one-shot-bias / contraction theory with finite-difference verification on a toy LM and a real backbone; (ii) held-out-test marginal calibration that improves Prevalence-Jaccard 2.0–3.5× while non-regressing code–code dependence (unlike thinning); (iii) a downstream prevalence-estimation win of 3–7.6×; and (iv) generality across MDLM, autoregressive HALO, GPT-2, and a toy LM, plus negative results against FK/twisted-SMC, DPO/RLTF fine-tuning, and CGM.

The work is unusually honest and the empirics are unusually well-supported: of ~120 quantitative claims I traced to artifacts, every headline number reproduces. The problems are concentrated in (a) one confirmed decoder-temperature bug that confounds the under-emission and DPO experiments, (b) a theory-statement error, (c) two metric-labeling/scoping overclaims, and (d) novelty framing that is too absolute against known literature.

---

## Strengths

1. **Reproducible headline.** Recomputing from artifacts: MDLM calibrated PJ_test 0.437±.003 vs vanilla 0.208 (n=5), eICU 0.699, MIMIC-IV 0.427, thinning 0.892, HALO ΔPJ +0.069±.003, RLTF 0.702 vs 0.720, severity ladder 0.086→0.392, CGM 0.234 vs 0.436 — all match. The joint-realism, direction-analysis, floor, convergence, and Jacobian tables all reproduce.
2. **The core method and its hygiene are clean.** The Robbins–Monro update (`_logit_guidance.py:208–211`) matches Algorithm 1 exactly, is correctly two-sided, pins π*=0 codes to −C every round, and the actuator applies bias on masked positions only, pre-truncation, renormalized. The control loop uses **train** π* only; test is used solely for scoring and the train-copier ceiling (0.749). No leakage in the loop.
3. **Genuinely training-free and decoder-agnostic.** The identical `run_rm_calibration` core drives MDLM (softmax), HALO (sigmoid), GPT-2, and a toy LM — a real portability advantage over weight-fine-tuning (CGM) or auxiliary-network methods.
4. **Honest framing and strong negative results.** The paper explicitly disclaims realism ("discriminator 0.96–0.99, not a realism method"), and the FK/twisted-SMC, DPO-augmentation, and CGM-objective ablations are careful and, on inspection, **not** strawmanned (thinning uses min(1,π*/π̂); the CGM proxy holds the actuator fixed and isolates the objective; the discriminator-guidance baseline is the strongest log-linear form the actuator admits).
5. **Privacy is clean and verified** (MIA≈0.50, NNAAR≈0 across MIMIC-III/eICU/HALO). Convergence theory is grounded and finite-difference-verified on a real backbone.

---

## Weaknesses (ordered by severity)

### W1 — [CONFIRMED BUG, load-bearing for §4.6 + Appendix D.2] The under-emission and DPO experiments silently decode the calibrated arm at temperature 1.0
`figures/calib_guidance_probe.py:210` draws the **calibrated deliverable** with no `gen_temp`/`gen_topk`:
```python
c = st(sample_guided_batched(mdlm, bias_cal, tl, args.n_seq, args.nfe, args.batch, dev), ...)
```
whereas the vanilla row (L184–185), the static rows (L193–194), and `calibrate_bias` itself (L201–205) all pass `gen_temp=args.gen_temp, gen_topk=args.gen_topk`. So in every **manufactured-under-emission** run (temp 0.7), the calibrated arm decodes at temp **1.0** while its own baselines decode at temp 0.7 — and the bias is calibrated for temp 0.7 but deployed at temp 1.0.

`run_mdlm_dpocalib.sh` invokes exactly this script with `--gen-temp 0.7`, so **Table `dpocalib` and Table `dpostrength` (the entire "Can DPO improve the controller?" appendix) inherit the bug**, and the main-text §4.6 "manufactured under-emission" result (PJ 0.245→0.394/0.401, "support holes lifted 0→2.3%") is confounded. Corroborating evidence: calibrate-on-vanilla @C=8 = **0.435** ≈ the headline temp-1.0 calibrated **0.437** — i.e., the "temp-0.7 recovery" is largely the controller re-decoding at temp 1.0, not correcting mode collapse. The relative DPO-then-calibrate ≤ calibrate-on-vanilla ordering may survive (both arms share the bug), but the narrative that "the identical signed controller rescues truncation-induced support holes" is not supported by this code path. **The temp-1.0 headline tables (1–3), HALO, GPT-2, and toy-LM are unaffected** (there the omission is a no-op).
*Fix:* pass `gen_temp/gen_topk` at L210 and re-run all temp-0.7 experiments; report the corrected numbers.

### W2 — [MAJOR] Novelty stated in absolutes that known literature contradicts
The five-axis intersection (training-free + closed-loop on a measured population marginal + logit-bias actuator on a frozen decoder) does survive a hard search — I could not find it instantiated. But two supporting framings are overclaimed:
- "We are unaware of prior work that runs an IPF-style marginal-matching update through the realized output of a frozen discrete sampler" (~L246): **deep population-synthesis** routinely runs IPF/IPU on a trained generative sampler's realized output to hit target marginals (Borysov et al. 2018, arXiv:1808.06910; and maxent/PCD moment-matching, e.g. arXiv:2603.27312). The true delta is the *actuator* (logit bias vs. reweight/resample) — say that, don't claim the field is empty.
- "Robbins–Monro through a sampler" is decades-old in **adaptive/controlled MCMC** (Andrieu & Robert 2001; Andrieu & Thoms 2008), which tunes a sampler knob by stochastic approximation to hit a measured output statistic, with SA convergence theory. The specific logit-bias→prevalence contraction is new; the *framing* is not.

Demand citations to (at minimum) Borysov et al. 2018, Andrieu & Thoms 2008, and the distributional-alignment-of-LLMs goal-precedent (arXiv:2411.05403), and soften "no prior method / we are unaware" to axis-specific deltas. Also fix the **FairGen bibliography entry** (title is "…via Adaptive Latent Guidance," EMNLP 2025; authors are a placeholder in the .bib), and note RLTF is a workshop paper (AAAI-25 GenAI4Health) when calling it "the natural training-time competitor."

### W3 — [CONFIRMED, MAJOR] The recommended √k step schedule violates the theorem's own condition
Theorem 3 (L369–371, restated L1268–1269) invokes a.s. convergence "with a Robbins–Monro schedule (Σηₖ=∞, Σηₖ²<∞), e.g. ηₖ=η₀/√k." But Σ(η₀/√k)² = η₀²·Σ1/k = **∞** — the √k schedule does **not** satisfy square-summability. The harmonic ηₖ=η₀/k does. Yet §3 and §5.6 explicitly **recommend √k** as the schedule to use. The code implements both correctly (`_logit_guidance.py:200–203`); the error is in the theorem statement and the recommendation. (The deployed runs use fixed η, whose neighborhood guarantee is unaffected — so this dents the theory's presentation, not the empirics.) *Fix:* either cite √k under a weaker convergence mode (neighborhood / Polyak–Ruppert averaging) or recommend the harmonic schedule for the a.s. claim.

### W4 — [MAJOR] Two headline metrics are called "AUC" but computed as accuracy
`src/eval.py` computes only `accuracy_score` (L347, L374, L692); there is no ROC/AUC anywhere. Yet the body and abstract call the joint metric "discriminator **AUC** 0.96–0.99" (L186, 422, 473, 769) and utility "TSTR mortality **AUC**" (L142, 422, 494, 748), while the appendix metric definitions correctly say "accuracy." The paper contradicts itself, and "AUC" overstates rigor — TSTR is accuracy on imbalanced `EXPIRE_FLAG` (HALO synth-acc 0.633 is near/below a majority-class baseline; an AUC would be the appropriate metric and was not computed). *Fix:* rename to "accuracy" throughout, or actually compute AUC.

### W5 — [MAJOR] The "everything scored on held-out test (de-circularized)" selling point is contradicted by two reported numbers
Setup (L392) and Appendix (L975) state **all** prevalence metrics are scored against held-out test. But the standard-metrics table (Pearson/R²/RMSE + thinning PJ 0.892) is computed against **train** (`eval.py:697–710` uses the train df as reference; the table caption at ~L1512 honestly says PJ_train), and the inline "thinning wins the marginal (PJ 0.892)" (L554) is a **train** number sitting next to test-referenced baseline numbers. Numeric impact is small (train≈test), but a load-bearing framing claim is literally false as stated. *Fix:* scope the sentence ("PJ, Pearson/R²/RMSE headline numbers are test-referenced; the standard-metrics table is train-referenced and labeled as such") or recompute those cells on test.

### W6 — [MAJOR] MDLM controller optimizes a statistic the evaluation never scores
The controller's π̂ comes from `decode_streams_to_bags` (`_pearson_potential.py:106–136`), which counts a code token **anywhere** in the stream, whereas the eval decodes with visit structure and **breaks at EOS/PAD** and caps per-visit codes (`run_mdlm_ehr.py:250–327`). So the controller drives the *inclusive* prevalence to π* while the reported PJ (via `_decode_to_long_df`, confirmed at `calib_guidance_probe.py:64,76`) scores the *structured* prevalence — the eval-visible marginal therefore lands systematically **below** π*. The authors fixed exactly this bug class for HALO (`halo_calib.py:124–142` truncates at END_VISIT "else π̂ tracks a phantom statistic eval never sees") but not for MDLM. This does **not** invalidate the honestly-computed headline PJ (it is scored on the structured decode against test), but it is a real methodological inconsistency and plausibly drives the paper's own MIMIC-IV "mass under-shoot to 0.56× real" caveat. Note also that `full_pi_L1`/`tail_pi_bias` diagnostics use the inclusive bag while PJ uses the structured decode — two measurement pipelines in the same result rows. *Fix:* truncate the MDLM controller's bag-decode to match eval, and re-run; or explicitly justify the inclusive target.

### W7 — [MINOR→MAJOR integrity] Seed-count misstatement and an unreproducible disclosure figure
- **HALO DPO-composition** is reported as "0.719±.002 (**5 seeds**)" (L1118), but only **3** seed files exist (`halo_dpocalib_mimic_s{0,1,2}.json`; REPRODUCE.md L184 also lists s0–2). Fix the count.
- The prereg-disclosure figure "**0.029 vs 0.076**" (train-target bot25, L1715) is not reproducible from current artifacts, which give 0.069 vs 0.180 — the direction (calibrated worse) holds, but the exact pair appears to be a stale single-seed/coverage-Jaccard number. Regenerate or correct.

### W8 — [MINOR] Preregistration provides thinner cover than implied
`prereg.json` (frozen 2026-05-25) locks a *different* study: interventions = frequency-noise (down-weight/rare-amplify) + FK, primary = bot-25% Prevalence-Jaccard with a 0.4 gate. The paper's actual method — calibrated guidance — is entirely post-hoc; the frozen gate validates FK/frequency-noise, not this controller. The endpoint switch (bot25→full-vocab test PJ) is honestly disclosed with a dated amendment, which is good, but the paper does not surface that the frozen prereg was for a different contribution. As written, "preregistered" reads stronger than it is. *Fix:* one sentence clarifying the prereg was for a sibling study and this method is exploratory-then-validated.

### W9 — [MINOR] "Preserves the joint ≈ vanilla" is generous on MIMIC-IV
`tab:joint` calibrated φ = 0.700 vs vanilla 0.753 (−7% relative), a real regression larger than MIMIC-III (−0.005) or eICU (+0.001). "≈ vanilla" is fair for two of three datasets; on MIMIC-IV it should be stated as a small but real regression (still a non-regression vs. the base only loosely).

### W10 — [MINOR] Smaller code/number issues
- **pi_floor deterministic tail suppression** (`_logit_guidance.py:208`, floor 0.5/n_cal): for codes with 0<π*<floor the floored residual is always negative, so their fixed point is b=−C, not Π=π* — a systematic drift, not the "measurement-noise-limited, improves with n_cal" behavior claimed. Disclosed sub-resolution demotion softens this, but "soft floor cheaply lowered" mischaracterizes the deployed update below the floor.
- **FK-G is not the "consistent" sampler described**: per-call reward standardization (`_pearson_potential.py:385`), EMA-fed reward, and argmax look-ahead (`fk_g_probe.py:169`, contra `theory.md` §1) break the exact-SNIS claim. These were all introduced *in FK's favor*, so the negative result is not sandbagged — but "even a consistent sampler doesn't help" describes an idealization the code only approximates.
- **Convergence-trace off-by-one** (`_logit_guidance.py:183–213`): the final returned bias is never measured; the "converged L1≈34" is one round stale (headline sample is separately re-measured, so numbers are fine).
- **± convention is inconsistent** across aggregators (sample std ddof=1 for MDLM tables, population std ddof=0 for HALO/CGM/co-occurrence/downstream) — a ~12% difference at n=5. None are stderr/CI (except the TOST CIs).
- **Baselines tuned on the test metric** (disc-guidance `disc_baseline.py:152`, CGM best-of-grid) — conservative (favors the baselines), but should be stated.
- **Internal number inconsistencies**: `tab:overemit` wk5 cpt 80.6 vs `tab:marginal` 82.0; §4.6 recovery 0.394 vs App 0.401 for the "same" experiment; RLTF cpt 14.2 (artifact 13.87) and Δ +0.019 (artifact +0.017); TSTR CI upper +0.06 (artifact +0.048).

---

## Questions for the authors

1. **W1:** Was the calibrated arm in the temp-0.7 experiments intended to decode at temp 1.0? If not, please re-run §4.6 and Appendix D.2 with the fix and report corrected numbers. Does the "support-hole rescue" survive when the calibrated arm decodes at the same temperature as its baselines?
2. **W6:** Why was the MDLM controller's bag-decode left un-truncated while HALO's was fixed? What is the measured gap between inclusive-π̂ and structured-π̂ on wk5, and how much of the MIMIC-IV mass under-shoot does it explain?
3. **W3:** Under which convergence mode is the √k schedule justified? The a.s. claim needs Σηₖ²<∞, which √k fails.
4. **W5/W4:** Please confirm which tables are train- vs test-referenced, and correct "AUC"→"accuracy" (or compute AUC for the imbalanced TSTR label).
5. **W7:** Please correct the HALO-composition seed count and regenerate the "0.029 vs 0.076" prereg figure.

---

## Limitations & broader impact

The Limitations section is thorough and admirably candid (support holes, clamp budget, TSTR variance quantified via TOST, single-row Gershgorin failure, PromptEHR untested). The gaps are the ones above that Limitations does *not* cover: the temp-1.0 decode bug (W1), the controller-vs-eval measurement mismatch on MDLM (W6), the √k schedule error (W3), and the AUC/de-circularization labeling (W4/W5). Broader-impact discussion (misplaced trust in a calibrated-but-unrealistic cohort; faithful reproduction of a biased target) is appropriate.

---

## Scores

| Axis | Score | Justification |
|---|---|---|
| **Soundness** | 2 / 4 (fair) | Core method + headline are sound and reproduce, but a confirmed bug confounds two experiments (W1), a theorem-statement error (W3), a controller/eval mismatch (W6), and two false-as-stated framing claims (W4, W5) touch load-bearing text. |
| **Presentation** | 3 / 4 (good) | Dense but well-structured and refreshingly honest; undercut by AUC mislabeling, the de-circularization overclaim, a seed miscount, and several internal number inconsistencies. |
| **Contribution** | 3 / 4 (good) | A genuinely reusable, training-free, cross-decoder marginal-correction operator is a real (if scoped) contribution; novelty is solid at the exact intersection but oversold in framing (W2). |
| **Overall** | **5 / 10 (borderline)** | Strong, honest empirics with a clear and useful method, dragged to borderline by one confirmed bug and several overclaims — all fixable. Fixing W1–W7 plausibly moves this to 6–7. |
| **Confidence** | 4 / 5 | I read the code and recomputed the numbers; I did not re-run the GPU experiments. |

---

## Code-audit appendix (findings with file:line)

**Confirmed bugs**
- **W1 / temperature confound** — `figures/calib_guidance_probe.py:210` (missing `gen_temp/gen_topk`; siblings at L184–185, L193–194, L201–205 pass them). Contaminates temp-0.7 experiments; `run_mdlm_dpocalib.sh:23–25` calls it with `--gen-temp 0.7`. **Load-bearing for §4.6, `tab:dpocalib`, `tab:dpostrength`. Headline tables unaffected.**
- **W6 / controller-vs-eval decode mismatch** — controller uses `_pearson_potential.py:106–136` (inclusive), eval uses `run_mdlm_ehr.py:250–327` (structured, EOS-truncated). HALO fixed at `halo_calib.py:124–142`, MDLM not.
- **W3 / √k schedule** — paper `main_neurips.tex:369–371, 1268–1269`; math error in the theorem statement (code correct).
- **W4 / AUC-vs-accuracy** — `src/eval.py:347, 374, 692` compute accuracy; paper body says "AUC."
- **W5 / train-vs-test scoring** — `src/eval.py:697–710` uses train reference; contradicts L392/L975.

**Latent/minor**
- `pi_floor=None` → `clamp_min(None)` TypeError (`_logit_guidance.py:208, 294`) — both real callers pass a float; latent trap only.
- `pi_floor` tail suppression, FK-G non-consistency, trace off-by-one, ± ddof inconsistency, baselines tuned on test — see W10.

**Verified correct (credit)**
- RM update matches Eq. (1)/Alg. 1 incl. clamp and π*=0 pinning; two-sided sign correct.
- No train/test leakage in the control loop (train π* only; test for scoring + ceiling).
- Actuator applies bias on masked positions only, pre-truncation, renormalized; MASK never selected.
- FK: systematic resampler correct; importance correction (`_fk_smc.py:111–134`) mathematically right; reverse-kernel equivalence between FK proposal and guidance holds — FK not skewed by a bug (its negative is fair).
- HALO END_VISIT truncation correct; bias injected pre-sigmoid.
- Thinning not strawmanned; CGM proxy honestly scoped; discriminator setup has its own 80/20 split with no leakage.
- Test suite: 17/17 pass (`longehr` env).

*Bottom line:* This is a good paper with a real, useful, well-supported core, held back from acceptance by one confirmed bug and a cluster of overclaims and mislabels that are all mechanically fixable. I would champion it at 6–7 conditional on W1–W7 being addressed.
