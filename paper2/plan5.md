# Plan 5 — `main_neurips.tex`: the novelty problem, and how to fix it

> **STATUS (v10, 2026-07-12) — MECHANICALLY SUBMITTABLE, NOVELTY-UNDERSOLD.**
> Body ends p.9 (9-page cap met), 26 pp, 0 undefined refs, 0 overfull, tests 17/17, checklist
> complete. **Every mechanical blocker is gone. What is left is a novelty problem, and it is
> the thing that will decide the score.**
>
> The paper currently claims novelty as *"we occupy the intersection of five known
> ingredients."* That is the weakest available frame, and the paper **says so in its own
> words** ("Each ingredient is individually known---logit bias, closed-loop tuning, marginal
> targets, the IPF update---but to our knowledge no method occupies their intersection").
> A reviewer reads that as an admission of incrementalism. Meanwhile the genuinely new object
> in the paper — **the realization map $\Pi$ from a per-token logit bias to patient-level
> population prevalence** — is introduced, used as a black box, and never developed.
> **The fix is to make $\Pi$ the contribution.** It is mostly analysis, not GPU.
>
> **Verified 2026-07-12, and this is the whole reason to believe the plan below works:**
> a parameter-free union model of $\Pi$ predicts the *measured* Jacobian of the real MDLM
> generator. Predicted mean diagonal gain **0.457** vs measured **0.476** (§2, N-B) — using
> only the independently-measured $5.2\times$ over-emission factor, no fitting. The theory the
> paper needs is **already true of its own data**; it just hasn't been written down.

---

## 1. Diagnosis: where the novelty actually is, and where the paper puts it

**What the paper claims as novel (weak):** the *combination* — training-free + closed-loop +
population-marginal target + logit-bias actuator + no auxiliary net. Delivered as a five-axis
checkmark table (`tab:fiveaxis`).

**Why that fails at NeurIPS.**
1. **Self-admitted incrementalism.** "Each ingredient is individually known ... no method
   occupies their intersection" invites the review "then this is an engineering combination."
2. **Author-defined axes.** A five-column table where we chose the five columns is unfalsifiable
   — you can always add axes until you are unique. Experienced reviewers discount these
   automatically, and `tab:fiveaxis` + `tab:baselines` + `tab:priorart` means we lean on the
   device three times.
3. **"Isn't this just IPF / Robbins–Monro?"** The paper *answers* this (one sentence in §2:
   IPF's update is exact on a table, ours acts through a nonlinear map) but the answer is
   buried in Related Work as a rebuttal rather than developed as the contribution. The
   rebuttal **is** the contribution — we are burying the lede.

**Where the novelty really is (strong, and currently undersold).** The controller actuates
**per-token logits** but targets **patient-level presence prevalence**. Those are different
statistics, and the map between them is the paper's actual intellectual object:

> the actuator tilts by **token counts**; the target constrains **presence** (a *union over
> positions*, composed with intra-patient co-occurrence). The count→presence union
> nonlinearity is *exactly why* the one-shot IPF/logit-adjustment step is biased, why the bias
> is $(J{-}I)b_1$, why the head needs a huge bias (clamp pinning) while the tail does not, and
> why suppression is easy and boosting is hard.

Every empirical asymmetry the paper reports as an *observation* is a **prediction** of this
structure. Right now none of them are derived. **That is the gap.**

---

## 2. The novelty plan (N-A … N-E), highest value first

### N-B — Derive $\Pi$ and its Jacobian; predict the measured $J$. [P0 · **zero GPU** · the centerpiece]

**The claim to make.** Model a patient as $L$ code-emitting positions. Under a logit bias $b_c$
the per-position probability of code $c$ scales (to first order) as $q_c e^{b_c}$; with
$\lambda_c := L q_c$ the expected count, patient-level presence is the union
$$\Pi_c(b) \;=\; 1-\big(1-q_c e^{b_c}\big)^{L} \;\approx\; 1-e^{-\lambda_c e^{b_c}} .$$
Differentiating the *log*-prevalence in the bias gives a **closed-form, parameter-free**
diagonal gain, a function of the realized prevalence alone:
$$J_{cc} \;=\; \frac{\partial \log \Pi_c}{\partial b_c} \;=\; \frac{\lambda_c e^{-\lambda_c}}{1-e^{-\lambda_c}}
\;=\; g(\Pi_c), \qquad g(\Pi) = \frac{-(1-\Pi)\log(1-\Pi)}{\Pi}.$$

**What this immediately explains — all of it already in the paper as unexplained observation:**
- $g(\Pi)\to 1$ as $\Pi\to0$ and $g(\Pi)\to 0$ as $\Pi\to1$: **the diagonal gain is sub-unit,
  and shrinks with prevalence.** Hence Lemma 2's under-shoot, *derived* rather than measured.
- **The direction asymmetry** (§5.6, `tab:direction`): for the rare tail $g\approx1$, so
  one-shot is nearly unbiased and a modest bias moves the code; for the over-emitted head
  $g\ll1$, so the required bias is *large* — which is **exactly why 76–86% of codes pin at the
  clamp** (App D). "Suppression is easy, boosting is hard" becomes a corollary, not an anecdote.
- **The clamp budget** $C\gtrsim\log(\hat\pi_0/\pistar)$ is currently a heuristic recipe; the
  model gives the *corrected* requirement $C \gtrsim \log(\pistar/\hat\pi_0)/g(\hat\pi_0)$,
  i.e. why the naive recipe under-budgets on the head.

**IT ALREADY CHECKS OUT — verified 2026-07-12, no new compute.** Against the saved 24-code
finite-difference Jacobian (`figures/real_jacobian.json`, fields `diag` and `M_pi_star`):

| | mean diag($J$) |
|---|---|
| **measured** (real MDLM, finite differences) | **0.476** |
| **predicted** $g(\Pi_0)$, $\Pi_0 = 5.2\times\pistar$ (the independently measured cpt over-emission) | **0.457** |

A **parameter-free** prediction landing within 4% of the measured mean. Per-code rank
correlation is $\approx0.5$ with the crude *uniform* $5.2\times$ inflation proxy — which is the
expected ceiling for that proxy, because over-emission is prevalence-dependent, not uniform.

**Do (in order):**
1. **Use the real $\hat\pi_0$ per code, not the uniform $5.2\times$ proxy.** `real_jacobian.py`
   measures $J$ at $b=0$; have it also dump the realized per-code $\hat\pi_{0,c}$ (it already
   generates the batch — this is a one-line save, no new sampling). Then plot measured $J_{cc}$
   vs $g(\hat\pi_{0,c})$. **This is the make-or-break check**: if the per-code fit tightens to
   $r\gtrsim0.8$, the theory section rewrites itself and the paper's novelty is fixed.
2. Extend $J$ beyond the 24 most-prevalent codes to span the prevalence range (the model's whole
   point is the $\Pi\to0$ vs $\Pi\to1$ contrast, and 24 head codes barely sample it). Cheap.
3. Add a proposition + a one-panel figure (measured vs predicted $J_{cc}$ across prevalence
   decades) to §4, and re-cast Lemma 2's "sub-unit diagonal" as a *consequence*.

**Honesty traps — state these, do not paper over them.**
- **Local vs global normalization.** The per-position renormalizer $Z_t(x_{<t})=\sum_c
  p_0(c\mid x_{<t})e^{b_c}$ is **context-dependent**, so $p_b$ is a *locally* normalized tilt,
  which equals the global exponential tilt $p_0(x)e^{\langle b,n(x)\rangle}/Z$ **only if $Z_t$ is
  context-free.** This is a second, independent source of one-shot bias beyond the union
  nonlinearity. Say so; it is a *feature* (a second novel mechanism), not a flaw.
- The model assumes conditional independence across positions; the **off-diagonal** of $J$
  (measured: $\|\text{offdiag}\|/\|J\|=0.20$) is precisely the intra-patient co-occurrence the
  model drops. So present it as a **first-order theory of the diagonal**, validated as such, with
  the off-diagonal as the documented residual.

### N-C — The theory buys a *new algorithm*: the debiased (Jacobian-preconditioned) one-shot. [P0 · ~2 GPU-hr · this is the answer to "isn't this just IPF?"]

Once $g$ is known, the one-shot step can be **debiased in closed form, for free**:
$$b_1^{\text{deb}} \;=\; \frac{\log(\pistar/\hat\pi_0)}{g(\hat\pi_0)}\qquad\text{(vs.\ the naive } b_1=\log(\pistar/\hat\pi_0)\text{)}$$
— a diagonal Newton / preconditioned step, no extra sampling, no gradients. This is a
**genuinely new algorithmic contribution**, not RM and not IPF, and it converts the paper's
central rebuttal into a positive result:

> **IPF's update is exact on a table. Through a sampler it is biased, and we can say by exactly
> how much and correct it in closed form.** The residual loop then handles only what the
> first-order model misses (coupling, local normalization, higher order).

**Do:** (a) add `--precondition` to the controller (one line: divide the log-residual by
$g(\hat\pi_k)$); (b) run the headline MIMIC-III `wk5` grid with (i) naive one-shot, (ii)
**debiased one-shot**, (iii) RM loop, (iv) **preconditioned RM loop**, 5 seeds. **Predicted
outcome (and the story):** debiased one-shot ≫ naive one-shot (validating the theory), RM ≥
debiased one-shot (feedback still needed for coupling/local-normalization), and **preconditioned
RM converges in materially fewer rounds** than plain RM → *a cheaper method as a direct
consequence of the theory.* Fewer rounds = lower compute = strengthens the "training-free is not
free" story too.
**This subsumes and strengthens the old G1** (below): the naive one-shot at full strength is a
cell in this very grid.

### N-A — Reframe the paper's novelty claim. [P0 · zero GPU · do this once N-B lands]

- **Abstract/intro:** lead with the *object*, not the combination. Something like: *"The
  controller actuates per-token logits but the deliverable is patient-level prevalence — a union
  over positions. We characterize this realization map, show one-shot marginal matching is
  provably biased through it, derive the bias in closed form, and close the loop on what
  remains."* Novelty becomes **a map, a bias theorem, and a correction** — falsifiable, not
  a checkmark.
- **Delete or demote `tab:fiveaxis`** to a single appendix table. Keep exactly one
  positioning table in the body, not three.
- **Promote the "isn't this just IPF?" rebuttal out of Related Work** into the §4 theory as
  the framing of Lemma 2.
- Retire the phrase *"each ingredient is individually known ... intersection"* — it is doing
  active damage.

### N-D — Reachability: which targets are attainable? [P1 · zero GPU · turns limitations into theory]

The paper's limitations (support holes, clamp saturation, sub-resolution tail) are currently a
list of apologies. They are the **same theorem**: given a frozen sampler, a clamp $C$, and a
measurement floor $1/n_{\text{cal}}$, the attainable target set is
$$\mathcal{A} \;=\;\Big\{\pistar : \big|\log(\pistar_c/\hat\pi_{0,c})\big| \lesssim g(\hat\pi_{0,c})\cdot C \ \ \forall c,\ \ \pistar_c \gtrsim 1/n_{\text{cal}},\ \ \hat\pi_{0,c}>0\Big\}.$$
State it as a proposition (the Schur-complement ¶ in `app:theory` is already halfway there).
**Payoff:** "we characterize the controllability of a frozen sampler's population marginal" is a
*contribution*; "the clamp must be tuned and holes can't be filled" is a *weakness*. Same facts.

### N-E — Broaden the modality claim (optional). [P2 · expensive]

"Reusable marginal-correction operator" currently rests on EHR + GPT-2 marker tokens + toy. A
third *genuinely* different modality (e.g. class-marginals of a discrete image diffusion) would
convert an asserted generality into a demonstrated one. Only if budget allows; N-B/N-C are worth
far more per GPU-hour.

---

## 3. Empirical gaps (found 2026-07-12; still real, but now partly absorbed by §2)

- **G1 — the full-strength one-shot is never run on real EHR.** *(P0, but now a cell in N-C's
  grid — do it there.)* The headline MIMIC-III cells are exactly
  `{vanilla, static-g0.2, calibrated}` (configs record `"gammas": "[0.2]"`), so the one-shot
  $b_1=\log(\pistar/\hat\pi_0)$ that **Lemma 2 is about** is tested on the toy and GPT-2 but
  **never on the headline backbone**. `static-g0.2` is a 5× down-scaled proxy. Until this runs,
  "feedback is the contribution" is untested where it matters most.
- **G2 — the "soft floor" is asserted, never demonstrated.** *(P1, ~3 GPU-hr.)* "Calibration's
  $1/n_{\text{cal}}$ floor is soft, cheaply lowered" appears **4×** and anchors the whole FK
  arc — yet every grid fixes $n_{\text{cal}}{=}2000$. We hold **FK** to an empirical wall test
  (the $M$-sweep) and ourselves to an assertion. Sweep
  $n_{\text{cal}}\in\{250,\dots,8000\}$ (3 seeds) and show the calibrable set *grows*.
- **G3 — calibration closes only 42% of its own stated ceiling gap, unremarked.** *(P1, zero
  GPU.)* We publish the train-copier ceiling **0.749**; vanilla 0.208 → calibrated 0.437 closes
  $(0.437{-}0.208)/(0.749{-}0.208)=$ **42%** (HALO closes **70%**). We report "2.1×" and never
  the ceiling-relative number the reader can compute from our own table. Add a *"where the
  remaining gap goes"* ¶ attributing it to clamp pinning + the measured ~12% inclusive-vs-
  structured $\hat\pi$ shortfall + support holes — **all three already quantified elsewhere in
  the paper.** Note N-B/N-D *explain* this residual, so this ¶ gets much stronger after §2.

**Also (P2):** `tab:halo` lacks ±std except on PJ (per-seed data is in
`cooccur_halo_calibrun.json`); no results figure in the body; `tab:priorart` claims lower compute
with no wall-clock column.

---

## 4. B1 Part 1b — full-weight fine-tuned CGM (the standing stretch) [P1 · 10–50 GPU-hr]

Part 1a (CGM's *objective* on our actuator) and 2a (FairGen operational difference) **are done and
in the paper** (`app:priorart`): CGM-relax's squared *linear* residual is gradient-dominated by
common codes, reaching PJ 0.234 vs our 0.436 at 2.4× the budget — the delta is **objective
geometry**, not capacity. Missing: a faithful full-weight fine-tune (REINFORCE/Gumbel estimator,
KL-anchored). Target framing is **"parity at a fraction of the compute, no model modification,
reusable across targets"** — never "we beat them." Tune their HPs ≥ as hard as ours.
**Note:** N-B makes this *less* load-bearing — with a derived theory of $\Pi$, the novelty no
longer rests on out-scoring CGM. Gate on venue; Limitation (vii) already discloses it as future
work, which is an acceptable fallback.

---

## 5. Recommended order

1. **N-B step 1** — dump per-code $\hat\pi_0$ from `real_jacobian.py`, plot measured $J_{cc}$ vs
   $g(\hat\pi_0)$. **Almost free, and it decides everything below.** If the fit is good, the
   paper has a real theory contribution; if it is poor, we learn that before betting on it.
2. **N-B steps 2–3** — extend $J$ across prevalence decades; write the proposition + figure.
3. **N-C** — the preconditioned one-shot / RM grid (**absorbs G1**). The new algorithm.
4. **N-A** — rewrite abstract/intro/§2 around the map; demote `tab:fiveaxis`.
5. **N-D** (reachability proposition) and **G3** (ceiling ¶) — zero GPU, land together.
6. **G2** ($n_{\text{cal}}$ sweep), then **B1 Part 1b** if budget allows. **N-E** last.

**Page budget:** the 9-page fit has **no slack**. Anything added to the body must be paid for by
a trim or go in the appendix. After any edit: `bash paper2/buildv.sh`, then confirm
`pdftotext -layout main_neurips.pdf - | awk 'BEGIN{p=1} /\f/{p++} /References/{print p; exit}'`
still prints **10**. Good news: N-A *frees* space (deleting `tab:fiveaxis` and the intersection
prose pays for the new proposition).

---

## 6. Reference (env, repro, gotchas)

- **Env:** use `/home/chufan2/miniconda3/envs/longehr/bin/python` **directly** — `conda run`
  mangles `--n*` flags. GPUs 0/1/3 often busy; prefer 4–7. temp-0.7 probe ≈23 min/seed (A6000).
- **Build:** `bash paper2/buildv.sh`. Tests: `pytest paper2/tests/ -q` (17 pass).
- **Key artifacts for §2:** `figures/real_jacobian.json` (fields `diag`, `M_pi_star`,
  `diag_gain_mean=0.476`, `offdiag_frac=0.20`), `figures/real_jacobian.py` (measures $J$ by
  finite differences at $b=0$, $n$=2000).
- **Label gotcha:** `tab:value` no longer exists as its own float — it is panel **(b)** of
  `tab:joint`. Cite `Table~\ref{tab:joint}(b)`.
- **Measured real cpt (train split):** MIMIC-III **13.9**, eICU **4.5**, MIMIC-IV **15.3**.
  Do *not* reuse the old "≈15 for all three" (it was wrong for two of them).
- Repro commands per table: `REPRODUCE.md`. Prereg + dated amendments: `prereg.json`.
  R1–R10 rebuttal summary: `CHANGES_since_review.md`.

---

## 7. History (condensed — detail in git and `CHANGES_since_review.md`)

- **v10 (2026-07-12):** Novelty audit. Diagnosed the "intersection of known ingredients" frame as
  the core weakness; **verified the union model predicts the measured Jacobian (0.457 vs 0.476,
  parameter-free)**; wrote the N-A…N-E plan to make $\Pi$ the contribution.
- **v9 (2026-07-12):** **N1 page overflow CLOSED** (body fits 9 pp; no results deleted, only
  relocated). Abstract de-numbered per Andy. Missing ±std added to `tab:marginal`/`tab:joint`;
  **real-cpt error fixed** (was "≈15" for all three datasets); eICU residual-over-emission caveat
  added; Limitation (vii) discloses the missing CGM fine-tune. Found G1/G2/G3.
- **v7 (2026-07-11):** R1–R10 review cycle executed. **R1 was a real bug**
  (`calib_guidance_probe.py:210` dropped `gen_temp/gen_topk` on the calibrated deliverable draw)
  → fixed, all 27 temp-0.7 probes re-run. Every claim survived; two strengthened (rescue
  0.394→**0.422**; DPO-then-calibrate now strictly worse at **both** clamps). R2 π̂-gap measured
  (~14%, rank-identical) and disclosed; headline grids deliberately not re-run (Andy's call).
- **v6 (2026-06-21):** DPO "can-we-improve" ablation hardened → `app:dpo`. Robust negative.
- **v5 (2026-06-19):** RLTF (Lin et al. 2025), the nearest in-domain prior art and previously
  uncited, added as a real baseline on our HALO (0.702 vs our 0.720).
- **v4 (2026-06-10):** Checklist authored (N2); overfull hbox fixed; CGM/FairGen Part 1a+2a
  landed (`app:priorart`). N1 identified and deferred — closed in v9.
- **v3 (2026-06-08):** FK-G negative confirmed at deliverable scale + the Prop-1 1/M-wall sweep.
- **v2 (2026-06-08):** A3 (manufactured under-emission), B2 (cohort log-OR), B3 (real Jacobian),
  B5 (TSTR TOST), B7 (clamp sweep).
- **v1 (2026-06-08):** Under-emission rebuttal. Key realization: the controller was **already
  signed** — an evidence/framing gap, not a code gap. Paper reframed as bidirectional.
