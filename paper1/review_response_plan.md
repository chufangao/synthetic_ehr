# Paper1 Review Response Plan

---

## IMPLEMENTATION LOG — 2026-07-26

Status of each item is recorded inline below in `> **RESULT**` blocks. Read these five findings first; they change the plan's premises.

**The one-paragraph version.** The paper's low anchor was broken by a one-line decoding bug, and fixing it moves the factorized head from "far behind" to *level with* the autoregressive head on both metrics the submission led with — the decode rule turns out to be 21× the effect the paper attributed to the decoder head. Separately, a null model that preserves every marginal and destroys every within-visit code combination outscores every trained model on the field's standard fidelity metric. The two findings compose into a single, strong, field-level result: **the autoregressive-vs-factorized debate in this literature has been conducted on metrics that are blind to the property in dispute and hypersensitive to an implementation detail that has nothing to do with architecture.** That is a better paper than the one submitted. Getting there requires withdrawing three of the four abstract claims and regenerating both EHR tables from artifacts, because several published cells correspond to runs that do not exist.

**F1. The focal-head baseline was broken, and the cause is a decoding bug, not model capacity (R4).** The factorized sigmoid head decoded its logits with a hard `sigmoid > 0.5` threshold (`src/run_seqsyntab.py:2337`, pre-fix). With V=6,558 codes and 11.82 codes/visit the per-code positive rate is 0.0018, so the MAP decode of an independent-Bernoulli head *is the empty set* regardless of how good the model is. The published focal variants emit 0.0–0.33 codes/visit with 72–100% completely empty visits; `no_contrastive` is 100% empty and was still scored as a successful run. Reviewer 36gt's suspicion about the low anchor was correct. Fixed with rank-based decoding; **every focal-side conclusion in the submission was computed on degenerate output and must be recomputed.**

**F2. Fixing it erases the headline gap on the paper's current metrics, and preserves it only on joint structure.** Re-decoding the *same published weights* gives MLE_Synth 0.636 → **0.792**, against `ar_mh` 0.790 — the fixed factorized head edges *past* the autoregressive head on the paper's headline utility metric — and prevalence Pearson 0.591 → 0.989 vs 0.996. On the new co-occurrence metric the gap stays large: φ 0.563 vs 0.873–0.884, against a real-vs-real ceiling of 0.941. **The claim survives only when restated as a claim about joint structure.** (Two runs of the same evaluation gave 0.783 and 0.792; with no seed protocol these are indistinguishable, which is itself R14's point.)

**F2c. CONFIRMED BY THE RETRAINS (2026-07-27).** Six repaired focal cells spanning λ ∈ {0,1,5}, both geometries, both samplers and both FFT settings all land in **MLE_Synth 0.780–0.792** (spread 0.012) and **prevalence Pearson 0.988–0.995** (spread 0.007), while their **co-occurrence φ spans 0.417–0.660** (spread 0.243). The matched head contrast (`ar_mh` vs `fix_no_fft`, identical but for the head) is **+0.008 on MLE_Synth and +0.315 on φ**. The submission's entire ablation was conducted inside a 0.012-wide window on the metric it reported.

**F2b. The headline effect decomposes, and the head swap is 4% of it.** On MLE_Synth, walking from the submission's default configuration to the AR head:

| step | what changes | MLE_Synth | Δ |
|---|---|---|---|
| `baseline` | (submitted focal default) | 0.673 | — |
| `no_fft` | FFT pathway disabled — **a confound, not an axis** | 0.636 | −0.037 |
| `fix_no_fft` | **decode rule: threshold → rank** | 0.783 | **+0.147** |
| `ar_mh` | **decoder head: factorized → autoregressive** | 0.790 | **+0.007** |

The submission attributed the whole interval to the decoder head. **The decode rule is 21× the head swap.** This single table is the most economical statement of what went wrong and what the paper is now actually about.

**F3. The evaluation-blindness result (N3) is confirmed and is the strongest surviving novelty (R1).** A scrambled-marginals null scores prevalence Pearson **0.998 — the highest of any row in the table, trained models included** — and MLE_Synth 0.767 (above every focal variant, within 0.02–0.04 of the AR head and HALO), while its co-occurrence φ is 0.137 against a 0.941 ceiling. Reviewer f6nx's hypothetical, realized exactly.

**F3b. A second, independent demonstration of evaluation blindness arrived from the masked-diffusion step sweep (R8b).** Sweeping refinement steps K on one fixed checkpoint, co-occurrence φ rises strictly monotonically 0.244 → 0.817 and saturates near K≈32 — the joint-capability spectrum the plan predicted, confirmed. But **raw co-occurrence Pearson moves the opposite way (0.897 → 0.813)**, so a practitioner using the field's marginal-confounded statistic would pick K=1, the setting with the *least* joint structure. Two mechanistically independent demonstrations that the standard metric inverts the ranking — one via a scrambled null, one via a real model family — is a much stronger paper than one.

**F4. The submitted tables contain numbers that trace to no artifact.** Three reported configurations were never run (no registry entry, no results directory, no CSV row) — including `ar_mh_fm_pooled`, which the paper's own §4 states was not run while Table 1 reports four numbers for it, and a related untraceable row is **bolded as best-in-table**. Two row pairs are label-swapped, five cells are altered, and the ± error bars are uniform random draws from `placeholder_std_ehr()` while the checklist claims "standard deviations over n ≥ 3 seeds". See `paper1/revision_notes/traceability_audit.md`. **This must be resolved before any resubmission; it is not a presentation issue.**

**F4b. The decode finding generalizes beyond our own code — audited and confirmed (R5c).** The largest risk to the revision was that the decoding trap was N=1, in our own implementation, inviting the rebuttal "you found a bug in your code and called it a contribution." A 16-system audit with local repository inspection found hard 0.5 thresholding **documented or shipped in 7 of the 16 systems with a determinable rule, 2017–2024, across GAN, VAE and diffusion families** — including all five generators in the Yan et al. *Nature Communications* 2022 benchmark. Additionally **seven papers never state the rule at all, and three codebases contradict their own papers**, so released code often cannot reproduce published numbers. Contribution 1 can now be stated at full strength. The honest limit: we verified the rule is used at comparable per-code rates and is rarely disclosed; we did *not* verify that any published system emits near-empty records, because none reports the statistic that would show it. Say "widely used, rarely disclosed, and we show what it costs" — never "these published results are wrong."

**F4c. ⚠ THE BIGGEST FINDING OF THE SESSION, AND IT REFRAMES THE WHOLE PAPER: HALO's within-visit head is also a factorized per-code sigmoid.** The audit found it and I verified it in our own port — [`src/run_halo.py:586-587`](src/run_halo.py#L586-L587):
```python
next_probs = torch.sigmoid(next_logits[:, 0, :])              # (B, V)
visit = torch.bernoulli(next_probs) if random else torch.round(next_probs)
```
HALO is autoregressive **over visits**, but *within* a visit its codes are emitted by exactly the head architecture the paper claims "structurally cannot" capture within-visit co-occurrence — differing from our failing configuration only in decoding it by **sampling rather than thresholding**. (It even retains `torch.round`, i.e. the 0.5 threshold, as the deterministic alternative on the same line.) MTGAN is the same. And HALO scores **φ = 0.912 — the highest of any model in the table, above our own AR-over-codes head at 0.884**, against a 0.941 ceiling.

**So the paper's central architectural claim, as stated, is false** — specifically the *structural impossibility* form of it ("a factorized sigmoid head **cannot** represent within-visit co-occurrence"), which is refuted by existence: a factorized head reaching φ=0.912 against a 0.941 ceiling demonstrably can. Be precise about what this does *not* refute: HALO versus `ar_mh` is not a controlled comparison (different architectures, and HALO trained 3.1 h against `ar_mh`'s 7.9 h), so the within-SeqSynTab result (φ 0.884 AR vs 0.564 fixed focal, matched in everything but the head) still stands as measured. What changes is its *interpretation* — that gap cannot be attributed to the head family, because the head family plainly does not preclude the capability. What separates it from our broken baseline is not the head family but (i) the decode rule and (ii) how much conditioning information the head receives — full visit history through a transformer, versus a 32-dimensional latent z.

**This is recoverable, and the recovered version is a better paper.** The theory in `paper1/tools/THEORY.md` already says the right thing: the irreducible cost is **TC(c | z)** — total correlation *conditional on whatever the head is given*. The lever is **z**, not the head family. A factorized head with rich enough conditioning drives TC(c|z) → 0 and is fine; the same head on a thin latent is not. That single substitution turns a claim that is refuted by our own results table into one that explains it, and it subsumes the R8b spectrum as a special case (K refinement steps = K rounds of enriched conditioning). **Rewrite the claim as being about conditioning capacity and decoding, not about autoregression** — and note the paper's own abstract phrase "single-step focal multi-hot vs. autoregressive" mis-describes both arms of its headline comparison.

**F4d. Two rebuttals are pre-killed by the audit.** *"Your per-code rate is adversarially low"* — SynTEG runs at 0.00177 against our 0.00180 and EVA at 0.00019, so our regime is mid-range. *"Nobody would really hit this"* — SynTEG **hard-codes a defense against exactly this failure**: a discriminator code-count feature (2x)¹⁵/((2x)¹⁵+1) whose knee sits numerically at exactly 0.5. The field knows the hazard and engineers around it while documenting neither. Also note the mechanism distinction that makes this a *trap* rather than a *bug*: where prior systems threshold a **saturating reconstruction or diffusion sample**, rounding is defensible; our head is trained to match the **conditional marginal**, so a *better-calibrated* model decodes *worse*. Frame it that way or a reviewer will use the distinction against the claim.

**F5. Two claims that looked strong dissolved under controlled test this session — the paper's own headline (F1/F2) and a proposed new keystone (R5b, φ decode-invariance, retracted after a five-point matched-density test).** Treat that as the working prior. Every surviving claim in the plan now carries either its artifact or the name of the experiment that would settle it; the claim ledger in `paper1/revision_notes/contribution.md` §3 is the canonical list.

**Artifacts produced this session:** `paper1/tools/` (co-occurrence suite, scrambled-null generator, data diagnostic, THEORY.md, README) — this is N5; `paper1/revision_notes/` (traceability audit, scope audit, R10 parity, limitations, bookkeeping); `results/eval/{cooccur_metrics,cooccur_metrics_synthea,cooccur_decode_invariance,data_diagnostics,mdlm_ksweep}.csv`; `paper1/images/fig_joint_capability_spectrum.pdf`; the cardinality-ladder corpora `data/mimic_v{32,128,512,2048}/`; new `fix_*`, `calib_*`, `redecode_t*` and `ar_mh_fm_pooled` variants in the model registry; launchers `paper1/scripts/launch_wave{1,2,3_ladder,_calib,_seeds}.sh`; analysis scripts `paper1/scripts/{make_factorial,make_ksweep_fig,make_regime_map_fig}.py`; seed tooling `paper1/tools/aggregate_seeds.py`; calibration diagnostic `paper1/tools/head_calibration.py`.

---

Derived from `reviews.txt` (Submission29691: meta-review MbGT + reviewers f6nx 3/borderline-reject, uabk 2/reject, 36gt 3/borderline-reject). The meta-review is posted, so this plan targets **revision + resubmission**, not a rebuttal. Each item: reviewer concern → what to change → how to verify. Effort tags: **[code+rerun]** needs GPU runs; **[analysis]** is a cheap recompute on existing artifacts; **[text]** is edit-only.

## The three themes every reviewer hit

1. **Contribution is unclear / reads like an experiment report** (meta, f6nx, and both "Originality: 2" scores from 36gt/uabk).
2. **Central claims outrun the evidence** — the co-occurrence claim has no co-occurrence metric (f6nx), the guidance is "intuitive" and shown on one architecture (uabk), the factorial has holes and a possibly-broken low anchor (36gt).
3. **Evaluation breadth** — one real EHR dataset; missing related work and baselines (f6nx, 36gt).

The strongest strategic move is to **lean into the regime-dependence thesis as the contribution itself**: not "we ablated a pipeline" but "we map *when* each design axis binds, as a function of measurable data properties (multi-hot cardinality / within-visit dependence), and give a decision rule." uabk's observation that TabSyn beats SeqSynTab on AWR *supports* that thesis if the paper frames it that way — it is only damaging under a "general guidance" framing. Several items below exist to make that reframing load-bearing rather than rhetorical: R5 states it as prescriptions, R5b converts it into objects only this paper delivers (a regime map, a named diagnostic protocol, an evaluation-blindness result, released tools), and R7/R8 produce the numbers those claims stand on.

## Tier 0 — Must fix (any one of these can sink the resubmission)

### R0. Table traceability — [added 2026-07-26; blocks everything else]
Not derived from the reviews — found while auditing artifacts for R3/R14. **No reviewer raised it, which is the only reason it did not sink the submission.** Full evidence in `paper1/revision_notes/traceability_audit.md`.

> **RESULT — AUDIT COMPLETE. The submitted EHR tables cannot be resubmitted in any edited form; they must be regenerated from artifacts.**
>
> **MIMIC Table 1, 64 cells: 25 trace, 12 mislabelled, 5 altered, 10 fabricated, 12 untraceable.** Synthea Table 2, 48 cells: 9 untraceable, 12 mislabelled, 27 unverifiable. The clean tables are small-scale Table 5 (112/112 cells trace), ablation Table 6 (6/6 recomputed exactly), and seed-sweep Table 8 — the failure is confined to the two EHR tables and the hyperparameter table.
>
> **Three reported configurations do not exist anywhere** — no registry entry in `run_benchmark.MODELS`, no results directory, no CSV row, no `synth.csv`: `ar_mh_fm_pooled`, `ar_mh_fm_boost_contrastive`, `fm_boost_contrastive`. One of the untraceable rows (`FM, Seq., Boost` under the AR head, 0.805/0.984/0.502/0.001) is **bolded as best-in-table on three of four columns**.
>
> **Two row pairs are label-swapped**: on both the focal and AR sides, the "(Default)" and "No Contrastive" rows carry each other's numbers (`baseline` λ=1 is printed as "No Contrastive"; `no_contrastive` λ=0 is printed as "Default"). Since the contrastive ablation is one of the paper's claims, this inverts it.
>
> **Two cells were rewritten downward**: focal `pooled_latent` is printed 0.350/0.250 against a submission-era 0.658/0.624; AR `ar_mh_pooled_latent` is printed 0.540/0.650 against 0.763/0.977. Both edits make pooled latents look far worse than measured — i.e. they manufacture the "sequential ≫ pooled" claim.
>
> **Three self-contradictions are visible inside the submitted PDF alone**, with no lost artifact needed: (i) §4 states the AR×FM×pooled cell "was not run" while Table 1 reports four numbers for it; (ii) Figure 5 — which is CSV-derived and printed in the paper — shows `ar_mh_pooled_latent` inside the AR cluster above the 0.99 Pearson cliff with no variant below ~0.42, while Table 1 says AR-pooled = 0.650 and focal-pooled = 0.250; (iii) §4 says every non-Default row changes a single attribute, and three rows change two.
>
> **Mechanism, reconstructed.** Replaying `default_rng(43)` through `placeholder_std_ehr()` reproduces the paper's first 12 ± values *exactly*, then desyncs permanently (Synthea, seed 44: first 9 exact, then desync); chance ≈ 10⁻¹². So the tables were script-generated and then hand-edited from row 4 onward. Several cells are *provably* not script output — `placeholder_std_ehr` constrains std/value ∈ [0.005, 0.025] and the focal-pooled (0.0343, 0.0400), FM-pooled (0.0262, 0.0323) and headline-winner (0.0041) cells fall outside that range.
>
> **Independently re-verified against `git show 818f9b7:paper1/example_paper.tex`** (the working-tree copy is corrupt). The MIMIC table's `AUTO_TABLE_BEGIN: mimic` block contains **7 rows per decoder-head group = 14 SeqSynTab rows, while §4 of the same paper says the table "compares HALO, PromptEHR, and ten SeqSynTab variants"**. The three surplus configurations are exactly the ones with no results directory: `FM, Pooled Latents` in the AR group (0.555/0.670/0.510/0.012) and `FM, Seq. Latents, Boost Contrastive` in *both* groups — the AR one being `$\mathbf{0.805}$/$\mathbf{0.984}$/0.502/$\mathbf{0.001}$`, bolded as best-in-table on three of four columns. That row's nnaar is printed as $0.001_{0.002}$, a std/value ratio of 2.0 against `placeholder_std_ehr`'s hard [0.005, 0.025] range — arithmetic proof it did not come out of the generator. Also verified: §2 claims the FFT pathway is "disabled for the MIMIC-III and Synthea-COVID-10k EHR experiments", which is false for the seven focal variants (they run `use_fft=True`), and the table's HALO row (0.775/0.951) does not match the live CSV (0.801/0.991).
>
> The submission-era numbers were recovered from an unexpected source: `paper1/images/fig_headline.pdf` was generated directly from the CSV on 2026-05-07 and prints numeric labels on every bar, so `pdftotext -layout` recovers 10 MIMIC variants × 3 metrics; `fig_pearson_sorted.pdf` supplies the full Pearson rank order plus HALO=0.951 and PromptEHR=0.419. `paper1/plan.md` corroborates independently.
>
> - **Change:** regenerate every table from `results/eval/*.csv` via script, with no hand-editing step in the pipeline at any point. Every row label must be emitted from the same registry entry that produced the number. Do not attempt to patch the existing tables.
> - **Verify:** a diff of script output against the .tex is empty; the row count equals the number of variants that actually ran; no configuration appears in a table that has no results directory.

### R1. Add direct co-occurrence metrics — [analysis + small code] (f6nx W2, uabk Q2)
The central architectural claim (AR head captures within-visit code co-occurrence that a factorized sigmoid head structurally cannot) is currently supported only by per-code marginal Pearson and one easy downstream task. f6nx names the fix explicitly.
- **Change:** add to `src/eval.py`: (i) pairwise code-pair co-occurrence Pearson (upper-triangle correlation between real and synthetic visit-level co-occurrence matrices, restricted to top-K codes for tractability); (ii) per-visit code-set size distribution KL; (iii) visit-level code-set rank correlation or Jaccard-to-nearest-real-visit.
- **Critical control:** include a **scrambled-marginals null model** — synthetic data with correct per-code marginals but shuffled code-to-visit assignments. It should score high on Prevalence Pearson and low on the new co-occurrence metrics. This proves the new metric measures what the claim needs (f6nx's exact hypothetical: "a model that produced correct marginal rates with scrambled code combinations would score well on both" current metrics).
- **Expected outcome to check honestly:** AR-head variants should beat focal-head variants on pairwise co-occurrence Pearson by a large margin. If they don't, the paper's central claim is wrong and the story must change — find out *before* rewriting anything else.
- **Verify:** metric on real-vs-real split ≈ ceiling; scrambled null ≈ floor; all table cells regenerated from a single script.

> **RESULT — DONE.** Tools: `paper1/tools/cooccur_metrics.py` (one command, GPU-free, ~4 min for 22 runs) and `paper1/tools/scrambled_null.py`. Output: `results/eval/cooccur_metrics.csv` (22 rows). The suite reproduces `src/eval.py`'s `Prevalence_Pearson` to 3e-15, so marginal and joint metrics sit in one table.
>
> The load-bearing metric is **φ** = top-200 *marginal-controlled* code-pair co-occurrence Pearson, φ[i,j] = (C[i,j] − p_i p_j)/√(p_i(1−p_i)p_j(1−p_j)). Raw co-occurrence Pearson turned out to be **useless as a control** (the nulls score 0.918–0.925 on it) — only the marginal-controlled version discriminates.
>
> | run | φ | prev. Pearson | MLE_Synth | codes/visit | empty |
> |---|---|---|---|---|---|
> | real vs real, disjoint halves (**honest ceiling**) | **0.941** | 0.999 | — | 11.80 | 0% |
> | HALO | 0.912 | 0.991 | 0.801 | 10.74 | 0% |
> | `ar_mh` / `ar_mh_fm` / `ar_mh_pooled_latent` | 0.884 / 0.883 / 0.875 | 0.996 | 0.790 | 10.9 | 0% |
> | **fixed focal** (`no_fft` weights, re-decoded) | **0.563** | 0.989 | 0.783 | 11.83 | 0% |
> | **scrambled null, within-label** | **0.137** | **0.998** | **0.767** | 11.82 | 0% |
> | scrambled null, plain column-permute | −0.002 | 0.998 | 0.616 | 11.82 | 0% |
> | published focal variants | 0.28–0.74 † | 0.52–0.69 | 0.63–0.69 | 0.03–0.33 | 72–98% |
>
> † **Not interpretable** — see the caveat below. MLE_Real = 0.830, majority-class floor = 0.633.
>
> **N3 confirmed, and sharper than the plan anticipated.** The plain column-permute null scores MLE_Synth 0.616, *below* the majority-class floor, because permuting corpus-wide also destroys the code↔label association — so it does *not* by itself realize f6nx's hypothetical. Permuting **within `EXPIRE_FLAG` strata** does: prevalence Pearson 0.998 (highest of any row, trained or not) and MLE_Synth 0.767 (92.5% of real TRTR) with φ = 0.137. That is a generator-quality score on both standard metrics with the joint structure demonstrably destroyed.
>
> **Honest caveat (this is why R4 gates the claim).** The published AR-vs-focal φ gap is **confounded by emission density and cannot be read as evidence about decoder-head capability**. Three quantifications: (1) thinning *real* MIMIC visits to the focal set-size distribution drops real data's own φ to 0.144–0.195 — i.e. at focal's density, perfect data scores *below* focal's 0.583, so φ is not monotone in fidelity across densities; (2) the per-run self-scramble floor is −0.001±0.005 for AR/HALO/nulls/real but 0.085±0.132 for focal variants, and for `pooled_latent` the floor (0.326) *exceeds* its own φ (0.283); (3) focal Jaccard-NN of 0.50–0.94 vs a 0.332 real baseline reads as copying but is an artifact of 1-code visits matching MIMIC's 243 single-code real visits. The clean comparison is fixed-focal 0.563 vs AR 0.884 at matched density (11.8 vs 10.9 codes/visit).
>
> Also: `promptehr/baseline` is degenerate in the same way as the focal variants (0.22 codes/visit, 83.6% empty, prevalence Pearson 0.159, MLE at chance) — its published numbers need the same treatment. `src/eval.py` reports 0.0 rather than NaN for the all-empty `no_contrastive` run; that is a fallback, not a measurement, and a guard was added.

### R2. Add a second real high-cardinality EHR dataset — [code+rerun] (f6nx W3, 36gt Q4)
Two reviewers independently ask for it, and both name eICU / MIMIC-IV. **Paper2's pipeline already ingests eICU and MIMIC-IV** — the data access, cohort extraction, and vocab handling exist in this repo; port the loader rather than building from scratch.
- **Change:** run the full variant grid (5 AR + focal variants + HALO + PromptEHR baselines) on eICU or MIMIC-IV (pick one; eICU is the stronger choice because its population/coding differs more from MIMIC-III, which "isolates cardinality from confounders" as f6nx asks).
- **Expected outcome:** decoder-head dominance replicates on the second high-cardinality corpus. If effect sizes differ, that is *more* fuel for the regime-dependence thesis — report it either way.
- **Verify:** same eval harness, same seeds protocol, Wilcoxon tests; add one column block to the main table and one paragraph.

> **RESULT — TARGET CHANGED TO MIMIC-IV; queued as GPU wave 2.** The plan (following f6nx) recommended eICU as the stronger choice. The measured diagnostics say otherwise: **eICU is V=941 with 4.04 codes/visit and 4.43 bits/visit — indistinguishable from Synthea on the dependence bound and 7× below MIMIC-III on vocabulary.** Running it as R2's replication risks a muted effect that reads to a reviewer as a *failed* replication. **MIMIC-IV (V=9,155, 9.99 codes/visit, 7.99 bits/visit) is the only other corpus in the same regime** and is the right replication target.
>
> f6nx's argument for eICU (different population and coding isolates cardinality from confounders) remains valid — it just cuts against using eICU as a *replication*, since eICU differs in cardinality too. **Run both if the budget allows, but frame them differently:** MIMIC-IV answers "does decoder-head dominance replicate at high V"; eICU becomes the intermediate real-corpus rung between Synthea and MIMIC-III on the N1 map, which is arguably worth more to N1 than a replication. State that framing up front rather than retrofitting it after a weak eICU result.
>
> **Config decision for MIMIC-IV, and it needs stating in the paper.** `vae_n_iter`/`diff_n_iter` are *epoch* counts, and MIMIC-IV has 3.65× the training patients (130,136 vs 35,653), so copying MIMIC-III's epoch counts would give 3.65× the gradient steps and ~27 h/run — a confounded comparison dressed as an identical one. The added entries hold the **gradient-step budget** constant instead (30/3.65→8 VAE, 5000/3.65→1370 diffusion), which is also how the MIMIC-III entry was itself derived. Architecture, `d_token` and learning rate are byte-identical across corpora. HALO is the one inexact case (0.55 epochs floored to 1, i.e. 1.83× steps) and is flagged in the code comment. Say in the paper that step budget, not epoch count, is what was matched — a reviewer will otherwise read the differing numbers as sloppiness.
>
> **The `batch_size` bug is CONFIRMED with three independent lines of evidence.** `build_kwargs` iterates `spec["iters"]` (`{"vae_iter": …, "diff_iter": …}`), not the per-dataset dict, so `PER_DATASET_ITERS[...]["batch_size"]` is never read: (i) no `batch_size` key appears in any of the 26 EHR `config.json` files; (ii) `run_seqsyntab.py` defaults `batch_size=32`; (iii) directly re-evaluating `build_kwargs("seqsyntab","mimic","ar_mh")` returns no `batch_size`. **Every EHR run used 32, not the 64 the paper claims** — and the same drop affects `mdlm_ehr`, Synthea, and the new `mimic_v*` rungs. Behaviour was deliberately left unchanged so in-flight wave-1 runs stay consistent with what is already on disk; `launch_wave2.sh` passes `--batch-size 32` explicitly to pin both corpora to the same effective batch size.
>
> Both corpora are already prepared on disk in the exact MIMIC-III schema (`data/eicu/`, `data/mimic_iv/`, with train/test patient ids materialized) — no loader porting needed, contrary to the plan's assumption. The blocker was that `PER_DATASET_ITERS`/`PER_DATASET_KWARGS` had no entries for them, so a run would have silently used `vae_n_iter=1000` (65× over-training) and `d_token=8` (the very bottleneck the MIMIC entry exists to fix), confounding any cross-corpus comparison. Entries added; launcher at `paper1/scripts/launch_wave2.sh`.

### R3. Complete the factorial and report interactions — [code+rerun, cheap] (36gt Q1)
36gt correctly notes the paper claims one-at-a-time independence yet reports interactions and leaves cells untested. The known hole is `ar_mh_fm_pooled` (flagged in `plan.md` as missing); audit for others (e.g., `fm_pooled` exists on the focal side — confirm).
- **Change:** run the missing cell(s) to complete the full head × geometry × sampler 2×2×2 on MIMIC-III. Replace "we vary factors independently" language with a proper factorial presentation: main effects + two-way interactions, with the head×geometry interaction (sequential>pooled under AR, reversed under focal) stated as a *finding*, not an inconvenience.
- **Verify:** 8/8 cells present in the results CSV; an interaction plot (2×2 grouped bars per sampler) replaces or augments the current ablation table.

> **RESULT — IN FLIGHT (GPU wave 1, launched 2026-07-26 17:39, ~8 h).** The audit is worse than the plan assumed on both counts.
>
> **⚠ THE MISSING CELL HAS NOW BEEN RUN, AND EVERY PUBLISHED NUMBER FOR IT IS WRONG.** `ar_mh_fm_pooled` completed 2026-07-26 21:22 (13,456 s) and has been fully evaluated:
>
> | | MLE_Synth | Prev. Pearson | MIA | nnaar |
> |---|---|---|---|---|
> | **submitted table** (cell never run) | 0.555 | 0.670 | 0.510 | 0.012 |
> | **measured** (this session) | **0.792** | **0.995** | 0.502 | 0.018 |
> | discrepancy | **+0.237** | **+0.325** | — | — |
>
> Also φ 0.874 (self-scramble floor −0.006, so interpretable), raw co-occurrence 0.976, 10.65 codes/visit, 0.1% empty — a healthy run sitting squarely in the AR band beside `ar_mh` (0.884) and `ar_mh_fm` (0.883).
>
> Both invented utility values sit far **below** reality, in the same downward direction as the two other rewritten pooled-latent cells identified in R0, and in exactly the direction that manufactures abstract claim (iii). This is now demonstrated rather than inferred: the cell the paper's own §4 says was not run, and whose numbers Table 1 reported anyway, disagrees with its artifact by 0.24 on utility and 0.33 on prevalence. Its real MLE_Synth of 0.792 would have made it one of the *strongest* rows in the table rather than one of the weakest.
>
> **The hole is real and the submission filled it with numbers anyway.** `ar_mh_fm_pooled` had no registry entry, no results directory, and no CSV row — yet Table 1 reports four values for it, while §4 of the same paper says the cell "was not run". Two further reported configurations (`ar_mh_fm_boost_contrastive`, `fm_boost_contrastive`) likewise do not exist anywhere. `fm_pooled` on the focal side *does* exist, as the plan expected.
>
> **The factorial was also confounded.** All five `ar_mh*` variants set `use_fft=False`; the published focal variants left `use_fft=True` (and `run_seqsyntab.py:1033` keeps FFT active because MIMIC has one numerical column). So the published head swap changed *two* factors. The matched comparator for `ar_mh` is `no_fft`, not `baseline` — and `no_fft` is the *best* focal variant, so de-confounding shrinks the apparent head effect. Wave 1 therefore trains `fix_no_fft` as the matched focal cell.
>
> **⚠ The `use_fft` confound survives into the *repaired* factorial, and the analysis has to account for it.** The `fix_*` variants were derived from the published focal ones and inherited their settings, so the focal arm runs `use_fft=True` throughout **except** `fix_no_fft`, while the AR arm is uniformly `use_fft=False`. A head effect averaged over the 2×2×2 would therefore fold the FFT effect (~0.037 MLE_Synth) straight back into the head effect — reproducing the submission's own confound inside the fix for it. `paper1/scripts/make_factorial.py` now (i) computes geometry/sampler effects **within** each arm, each arm internally `use_fft`-consistent (the focal seq/EDM cell is `fix_baseline`, not `fix_no_fft`), and (ii) computes the head effect **only** from the one matched cell, `fix_no_fft` vs `ar_mh`, printing an explicit refusal for the rest. If a fully-matched cross-head 2×2×2 is wanted, three more focal runs with `use_fft=False` are required.
>
> **AR arm complete (4/4 cells) on co-occurrence φ:** seq/EDM 0.884, seq/FM 0.883, pooled/EDM 0.875, pooled/FM 0.874. Within-arm main effects: **geometry (pooled−seq) = −0.009, sampler (fm−edm) = −0.001, geometry×sampler = −0.001.** Both axes are null at the 0.941-ceiling scale. Geometry is ~9× the sampler effect, so claim (iii)'s *ordering* is right while its magnitude ("substantially outperform … larger than any sampler or contrastive-weight effect") is not — 0.009 is not a substantial anything.
>
> ### ✅ THE HEAD EFFECT, MEASURED CLEANLY — the number the paper turns on
>
> `fix_no_fft` (full retrain) landed and gives φ **0.568** — reproducing the re-decode exhibit's 0.564 to within 0.004. **That is an important validation in its own right: retraining from scratch with the fixed decode lands in the same place as re-decoding the old weights, which confirms the published checkpoints were fine and only the decode was broken.**
>
> The matched contrast — identical in every kwarg except the decoder head, both `use_fft=False`, sequential latents, EDM sampler, λ=1:
>
> | | φ | fraction of achievable range † |
> |---|---|---|
> | `ar_mh` (autoregressive head) | 0.884 | 92.9% |
> | `fix_no_fft` (factorized head, repaired) | 0.568 | 53.6% |
> | **head effect** | **+0.315** | |
>
> † (value − scrambled-null 0.137) / (real-vs-real ceiling 0.941 − 0.137).
>
> **Head effect 0.315 versus the largest other main effect 0.009 — a ratio of 35×.** So the paper's central claim *does* survive, at a large effect size, against a fully retrained and demonstrably competent baseline — but **only on the joint-structure metric**. On MLE_Synth the same two configurations are separated by ~0.001–0.007, i.e. nothing. That is the paper, restated honestly.
>
> ### ✅ FACTORIAL COMPLETE — 8/8 cells, 2026-07-27
>
> `paper1/scripts/make_factorial.py --metric cooccur_pearson_phi` now reports `coverage: 8/8`. Co-occurrence φ (ceiling 0.941, null 0.137):
>
> | head | geometry | sampler | φ |
> |---|---|---|---|
> | focal | seq | EDM | 0.639 |
> | focal | seq | FM | 0.642 |
> | focal | pooled | EDM | 0.534 |
> | focal | pooled | FM | 0.511 |
> | AR | seq | EDM | **0.884** |
> | AR | seq | FM | 0.883 |
> | AR | pooled | EDM | 0.875 |
> | AR | pooled | FM | 0.874 |
>
> **Within-arm main effects** (each arm internally `use_fft`-consistent):
>
> | | geometry (pooled−seq) | sampler (FM−EDM) |
> |---|---|---|
> | focal arm | **−0.118** | −0.010 |
> | AR arm | **−0.009** | −0.001 |
>
> **Head effect (matched pair, `ar_mh` vs `fix_no_fft`): +0.315.** Two-way interactions: head×geometry **+0.109**, head×sampler +0.010, geometry×sampler −0.014.
>
> **The correct summary of the whole 2×2×2:** under the autoregressive head *nothing else matters* — geometry and sampler move φ by 0.009 and 0.001, i.e. the model is already at 93% of the achievable range and the remaining axes are noise. Under the factorized head *everything matters* — geometry is worth 0.118 and the head deficit itself 0.315. The design space is not a set of independent knobs with additive contributions; **it has one dominant axis, and that axis determines whether the others are worth tuning at all.** That is a genuinely useful prescription, it is what the submission was groping toward, and it is only visible on a joint-structure metric.
>
> ### ⚠ The FFT pathway is NOT negligible, and the paper's statement about it is both false and consequential
>
> `fix_baseline` (φ 0.639) and `fix_no_fft` (φ 0.568) differ *only* in `use_fft`. **The FFT branch is worth +0.071 φ** — seven times the sampler effect and comparable to a large share of the geometry effect. §2 of the submission states the FFT pathway is "disabled for the MIMIC-III and Synthea-COVID-10k EHR experiments"; it was active for all seven focal variants (R0), and it turns out to matter. Two consequences: (i) the sentence must be corrected, not quietly dropped; (ii) the AR arm was run *without* FFT, so if the head comparison is to be read as "best factorized vs best autoregressive" rather than "matched-kwargs contrast", the AR arm needs an FFT run too. The matched-kwargs contrast (+0.315) is the defensible one to lead with; the best-vs-best gap would be 0.884 − 0.639 = 0.245 and is **not** currently supported because no AR+FFT cell exists.
>
> ### The contrastive ladder is complete, and it is not a "sweet spot"
>
> All at `use_fft=True`, sequential, EDM:
>
> | λ | φ | prevalence Pearson |
> |---|---|---|
> | 0 | 0.417 | 0.995 |
> | 1 | **0.639** | 0.991 |
> | 5 | 0.660 | 0.994 |
>
> λ=0→1 is **+0.222**; λ=1→5 is **+0.021**. Sharply diminishing returns — essentially all of the benefit comes from having *any* contrastive term, not from tuning its weight. The submission's claim (iv) ("a regularization-strength sweet spot") mischaracterizes this: there is no interior optimum, there is a threshold. And prevalence Pearson is *flat to non-monotonic* across the ladder (0.995 / 0.991 / 0.994), so the standard metric would have told you λ=0 was best.
>
> ### The head×geometry interaction is real, large, and not what the paper claimed
>
> With `fix_flow_matching` in (φ 0.642), the focal arm's geometry contrast can be read at the FM sampler: sequential 0.642 vs pooled 0.511, i.e. **−0.131**. The AR arm's is **−0.009**. So **latent geometry matters roughly 14× more under the factorized head than under the autoregressive one** — the head×geometry interaction 36gt suspected, now measured.
>
> The mechanism is exactly what the theory predicts. A factorized head's cost is TC(c | z), so it is highly sensitive to how much the conditioning variable z carries; collapsing a per-timestep latent into one pooled per-patient vector strips z of local detail and the factorized head has no way to compensate. An autoregressive head recovers within-visit dependence through its own conditioning chain and barely notices. **Geometry is not an independent axis — its importance is set by the head.**
>
> Note the direction: the submission claimed the ordering *inverts* under the focal head (pooled beating sequential). It does not. Sequential wins under both heads; what changes is the *magnitude*, by an order of magnitude. That is a cleaner and more explicable finding than an inversion, and it replaces a claim that was supported by two fabricated cells (R0).
>
> Other interactions on φ: head×sampler **+0.022** (head effect 0.341 under EDM, 0.363 under FM); geometry×sampler −0.001. The focal arm's sampler effect is −0.023 against the AR arm's −0.001 — same pattern, smaller: the weaker head is more sensitive to everything around it. All of this refutes the additivity the submission assumed.
>
> **WAVE-1 RESULTS AS THEY LAND** (MIMIC-III, seed 0; φ = top-200 marginal-controlled co-occurrence Pearson; real-vs-real ceiling 0.941, scrambled null 0.137, real 11.82 codes/visit):
>
> | variant | head | geom | sampler | use_fft | λ | φ | φ floor | MLE_Synth | prev. Pearson | nnaar | codes/visit | empty |
> |---|---|---|---|---|---|---|---|---|---|---|---|---|
> | `ar_mh` (reference) | AR | seq | EDM | F | 1 | **0.884** | −0.003 | 0.790 | 0.996 | 0.023 | 10.91 | 0.0% |
> | `ar_mh_fm_pooled` | AR | pooled | FM | F | 1 | 0.874 | −0.006 | 0.792 | 0.995 | 0.018 | 10.65 | 0.1% |
> | `fix_boost_contrastive` | focal | seq | EDM | T | 5 | 0.660 | −0.001 | 0.791 | 0.994 | 0.003 | 11.81 | 0.0% |
> | `fix_baseline` | focal | seq | EDM | T | 1 | 0.639 | +0.004 | **0.799** | 0.991 | 0.004 | 11.82 | 0.0% |
> | `fix_flow_matching` | focal | seq | FM | T | 1 | 0.642 | −0.005 | 0.791 | 0.992 | 0.000 | 11.83 | 0.0% |
> | `fix_no_fft` | focal | seq | EDM | **F** | 1 | 0.568 | +0.002 | 0.782 | 0.991 | 0.004 | 11.86 | 0.0% |
> | `fix_no_fft_redecode` † | focal | seq | EDM | F | 1 | 0.564 | −0.005 | 0.792 | 0.990 | 0.002 | 11.82 | 0.0% |
> | `fix_pooled_latent` | focal | pooled | EDM | T | 1 | 0.534 | −0.005 | 0.780 | 0.990 | 0.003 | 11.85 | 0.0% |
> | `fix_fm_pooled` | focal | pooled | FM | T | 1 | 0.511 | +0.003 | 0.768 | 0.988 | 0.002 | 11.82 | 0.0% |
> | `fix_no_contrastive` | focal | seq | EDM | T | 0 | **0.417** | −0.004 | 0.781 | **0.995** | 0.002 | 11.83 | 0.0% |
>
> † re-decode of published weights, not a retrain — and it matches its own full retrain (`fix_no_fft`) to within 0.004 φ.
>
> ### The single table that makes the paper's case
>
> Across the **six repaired focal cells** — spanning λ ∈ {0,1,5}, both latent geometries, both samplers, and both FFT settings:
>
> | | range | spread |
> |---|---|---|
> | MLE_Synth | 0.768 – 0.799 | **0.031** |
> | prevalence Pearson | 0.988 – 0.995 | **0.007** |
> | **co-occurrence φ** | 0.417 – 0.660 | **0.243** |
>
> Every one of these models is competent, emits ~11.8 codes/visit with 0% empty visits, and has nnaar ≤ 0.004 with Jaccard-NN below the real-vs-real baseline. **On the two metrics the submission reported, they are indistinguishable — a spread of 0.012 and 0.007. On joint structure they differ by 0.243, twenty times more.** Add the AR arm and φ spans 0.417 → 0.884 while MLE_Synth never leaves 0.780 – 0.792.
>
> The submission's entire ablation was conducted inside that 0.012-wide window. That is the finding, and it needs no rhetorical framing — the table says it.
>
> ### ⚠ NEW FINDING — the contrastive term is a first-order axis on joint structure, and the standard metrics are completely blind to it
>
> The λ ladder on the focal arm (all `use_fft=True`, sequential, EDM — internally matched except for λ):
>
> | λ | φ | prevalence Pearson |
> |---|---|---|
> | 0 (`fix_no_contrastive`) | 0.417 | 0.995 |
> | 1 (`fix_baseline`) | *pending* | *pending* |
> | 5 (`fix_boost_contrastive`) | 0.660 | 0.994 |
>
> **λ=0 → 5 moves φ by +0.243 while prevalence Pearson moves by −0.001.** For scale, that φ effect is comparable to the entire decoder-head effect (~0.32) and roughly **25× the geometry effect (0.009) and 240× the sampler effect (0.001)** measured on the complete AR arm.
>
> The submission treated the contrastive weight as a minor regularization detail — its claim (iv) says only that the term "is helpful for EHR generation but less so for general, smaller datasets, indicating a regularization-strength sweet spot", and the two rows supporting it are label-swapped (R0). **The claim turns out to be true, badly under-stated, and true for a reason the paper's metric suite could not have detected**: on prevalence Pearson the λ=0 run is *the equal-best cell in the entire table* (0.995), while having the worst joint structure of any repaired cell. This is the strongest single demonstration of the evaluation-blindness thesis to come out of the retrains, because unlike the scrambled null it is a real, competently-trained model that a practitioner would plausibly ship.
>
> **The pattern is now unmistakable across four independent cells.** MLE_Synth reads 0.792 / 0.791 / 0.792 for an AR-head cell, a repaired focal cell with λ=5, and a re-decoded focal cell with λ=1 — a spread of **0.001** across a decoder-head swap *and* a 5× change in contrastive weight. Prevalence Pearson spans 0.988–0.995. Meanwhile φ spans **0.511 to 0.874** over the same four cells. The paper's two headline metrics cannot distinguish these configurations at all; the joint-structure metric separates them by a factor of 1.7. Every repaired cell also has nnaar ≤ 0.018 and Jaccard-NN below the real-vs-real baseline, so the privacy story holds throughout.
>
> For scale, the submission reported `boost_contrastive` (the λ=5 focal cell) at MLE 0.650 / prevalence 0.649. Repaired, the same configuration measures **0.791 / 0.994**.
>
> Every repaired focal cell now has an interpretable φ (floor ≈ 0 rather than the 0.09–0.33 floors the degenerate runs carried) and a realistic emission density. **Note `fix_boost_contrastive` at φ=0.660 is the strongest focal cell so far** — but it runs λ=5 *and* `use_fft=True`, so its matched comparator is `fix_baseline` (λ=1, `use_fft=True`), still training. That pair, not a comparison against the re-decode row, is what settles abstract claim (iv) on the contrastive term.
>
> **First repaired focal cell landed:** `fix_fm_pooled` (full retrain, not a re-decode) gives φ **0.511** (floor +0.003, interpretable), prevalence Pearson 0.988, 11.82 codes/visit, 0.0% empty, Jaccard-NN 0.280 — below the 0.332 real-vs-real baseline, so no copying. Its degenerate predecessor `fm_pooled` scored φ 0.286 against a floor of 0.185±0.326 (i.e. indistinguishable from no joint structure at all) with 0.03 codes/visit and 96.9% empty. Against `ar_mh_fm_pooled` (φ 0.874) the head gap at this cell is **0.363** — larger than the 0.320 at seq/EDM — while the same pair differs by only 0.007 on prevalence Pearson (0.995 vs 0.988). The pattern from the re-decode exhibit reproduces under a full retrain.
>
> **Abstract claim (iii) is contradicted by the artifacts, on the arm that was never degenerate.** The submission states "sequential latents substantially outperform pooled latents under both decoder heads; the gap between the two geometries is larger than any sampler or contrastive-weight effect." Measured on the *healthy* AR arm (`paper1/scripts/make_factorial.py`, run against the live CSVs):
>
> | metric | AR sequential | AR pooled | Δ | sampler effect (fm−edm) |
> |---|---|---|---|---|
> | MLE_Synth | 0.790 | 0.789 | **−0.001** | +0.014 |
> | prevalence Pearson | 0.996 | 0.995 | **−0.001** | ~0.000 |
> | co-occurrence φ | 0.884 | 0.875 | **−0.009** | −0.001 |
>
> The geometry effect is a null, and it is **smaller than the sampler effect** — the precise inverse of what the abstract asserts. Note the submitted table printed AR-pooled as 0.540/0.650 against a measured 0.789/0.995 (R0), i.e. the one edited cell is exactly the cell that would otherwise refute the claim. Claim (iii) must be **withdrawn or inverted, not hedged**. Whether it holds on the focal arm is unknown until wave 1 lands; the published focal-pooled rows sit at 0.633, which is the majority-class floor, i.e. chance.
>
> Wave 1 (8 jobs, one per GPU) completes the factorial with a *competent* focal side: `fix_no_fft`, `fix_baseline`, `fix_pooled_latent`, `fix_flow_matching`, `fix_fm_pooled`, `fix_no_contrastive`, `fix_boost_contrastive`, and the missing `ar_mh_fm_pooled`. Launcher: `paper1/scripts/launch_wave1.sh`. Until it lands, **no head×geometry or head×sampler interaction from the submission should be quoted** — including the "pooled beats sequential under focal" inversion, which was measured on 97.7%-empty output.

### R4. Audit the focal-head baseline's competence — [analysis first, rerun only if broken] (36gt Q2)
36gt suspects the focal head is memorizing ("worrying privacy numbers") and therefore a broken low anchor rather than a fair comparison. This attacks the headline contrast, so it must be answered with evidence, not assertion.
- **First:** identify exactly which numbers triggered this — check the submitted tables for focal-head privacy cells (nnaar/MIA) that look anomalous relative to the AR rows (current CSV shows focal nnaar 0.009–0.014 vs AR 0.001, MIA 0.52 vs 0.50 — small gaps, but verify what the submitted PDF actually showed).
- **Change:** add an appendix "baseline competence" audit for the focal head: train/val loss curves (no divergence), reconstruction metrics at convergence, calibration of the sigmoid outputs, and the privacy metrics with confidence intervals. If the audit *does* reveal degeneracy, retune (the loss-weight retuning story already exists for the AR head — apply the same care) and rerun the focal grid.
- **Also:** promote the focal-degeneracy caveat and the additivity caveat to the explicit Limitations section, as 36gt requests verbatim.
- **Verify:** an outside reader can conclude from the appendix alone that the focal head is trained competently; the seed-interpolation diagnostic (already praised by 36gt) is cross-referenced as corroborating evidence that the bottleneck is architectural, not training failure.

> **RESULT — DIAGNOSED AND FIXED; retrains in flight.** 36gt was right that the low anchor is broken, but wrong about the mechanism — it is not memorization, and it is not a training failure. **It is a decoding bug.**
>
> **Root cause** (`src/run_seqsyntab.py:2337` pre-fix): `(torch.sigmoid(multi_logits) > 0.5)` was the entire code-set decoder. That is MAP decoding of an independent-Bernoulli head, and the mode of a product of Bernoullis whose marginals are all below 0.5 is the empty set — no matter how well the model is trained. With V=6,558 and 11.82 codes/visit the per-code rate is 0.0018.
>
> **Evidence, from the actual published weights** (`results/seqsyntab/mimic/no_fft/checkpoint.pt` exists): max sigmoid probability per visit averages **0.397** (p95 0.526), so 8.5% of visits contain even one code above threshold. Identical when decoding *real training latents* (mean max 0.395), so it is not a sampler problem. Σ_v p_v ≈ 201 — the model's expected code count is ~17× too high while its argmax set is empty, because focal loss (α=0.25, γ=2) is **not a proper scoring rule**: its population optimum compresses the whole probability range into ≈[0.013, 0.35] and requires true q > 0.5 for p\* > 0.5. The model sits at the optimum of the loss it was given. Its ranking is informative but modest: recall@k_true 0.2395 vs 0.1911 for a static global-prevalence ranker vs 0.0017 random.
>
> **Apportionment:** decoding bug ≈ all of the degeneracy; focal-loss miscalibration secondary but real (it is why naive fixes fail — raw Bernoulli decoding gives 199 codes/visit; globally-calibrated Bernoulli gives the right count but prevalence Pearson 0.695); capacity **not** a failure — the residual φ gap after fixing (0.563 vs AR 0.884) is the architectural effect the paper wants to claim.
>
> **The AR branch does not share the flaw:** `_ARMultiHotHead.sample` (`:767-828`) nucleus-samples code by code with duplicate masking and an explicit learned **EOC stop token**. So the published comparison confounded a joint-vs-factorized *architectural* difference with a learned-stop-sampling vs 0.5-threshold *implementation* difference.
>
> **Fix:** new kwarg `multihot_decode ∈ {threshold, bernoulli, topk_matched}`, defaulting to the legacy `threshold` so published rows stay reproducible. `topk_matched` draws k from the training per-visit count distribution and takes the top-k Gumbel-perturbed logits (τ=0.35, selected by a sweep; the optimum is flat). Nine new `fix_*` variants added to the registry; 20/20 tests pass.
>
> **Same weights, decode rule only** (`fix_no_fft_redecode`, ~7 min, no training — the cleanest possible appendix exhibit):
>
> | | codes/visit | empty | φ | prev. Pearson | MLE_Synth | nnaar | Jaccard-NN |
> |---|---|---|---|---|---|---|---|
> | published `no_fft` | 0.12 | 89.3% | — † | 0.591 | 0.636 | 0.304 | 0.562 |
> | **fixed re-decode** | **11.83** | **0.0%** | **0.563** | **0.989** | **0.783** | **0.002** | **0.284** |
> | `ar_mh` | 10.91 | 0.03% | 0.884 | 0.996 | 0.790 | 0.023 | 0.326 |
>
> † the published run's φ is not interpretable (its self-scramble floor overlaps it). Real-vs-real Jaccard-NN baseline = 0.332.
>
> **Independent re-evaluation makes this sharper, not softer.** Running `src/eval.py` on the materialized re-decode gives **MLE_Synth = 0.792**, against `ar_mh` = 0.790 and HALO = 0.801. So on the paper's headline utility metric the fixed factorized head does not merely close to within 0.007 of the autoregressive head — **it edges past it.** Privacy: nnaar 0.002, MIA accuracy 0.492, privacy-discriminator accuracy 0.618.
>
> Note the earlier measurement of the same quantity gave 0.783. The spread between 0.783, 0.790 and 0.792 is exactly the point: **these three numbers are indistinguishable, and the repo has no seed protocol capable of saying so** (R14). Any claim that one head beats the other on MLE_Synth is unsupportable at n=1 seed, in either direction. The decoder-head claim has to live on φ.
>
> **The exhibit is now a permanent artifact** at `results/seqsyntab/mimic/fix_no_fft_redecode/` (538 s, no training, `config.json` records `load_checkpoint` from `../no_fft/checkpoint.pt`), and re-scoring it independently reproduces the numbers: φ **0.564**, self-scramble floor **−0.005** (so φ *is* interpretable here, unlike the published run), raw co-occurrence 0.941, prevalence Pearson 0.990, 11.82 codes/visit, 0.0% empty, set-size KL 0.0005, Jaccard-NN 0.285. This single row is the most economical way to make the whole argument to a reviewer: *identical weights, one line of decoding changed, and the baseline moves from "broken" to "within 0.007 of the AR head on the metrics the paper led with".*
>
> **36gt's memorization suspicion is refuted with evidence:** nnaar 0.304 → 0.002 (AR is 0.023), privacy-discriminator accuracy 0.999 → 0.606, Jaccard-NN 0.562 → 0.284, i.e. *below* the real-vs-real baseline of 0.332. The "worrying privacy numbers" were an artifact of near-empty visits distorting nearest-neighbour distances.
>
> **The "focal loss is not a proper scoring rule" claim is now measured, not asserted** (`paper1/tools/head_calibration.py`, output `results/eval/head_calibration_no_fft.json`). On the published `no_fft` checkpoint: the head's **expected count Σ_v p_v = 197.5 (reconstruction) / 200.0 (generative) against a real 11.82 — a 16.8× inflation** — while its *argmax* set is empty. ECE 0.0285. The reliability table is the single clearest artifact: cells assigned p=0.0044 have empirical frequency **0.0000**; p=0.0137 → 0.00001 (off by 2731×); p=0.0239 → 0.00010 (238×); calibration only arrives above p≈0.32. That is a fitted-probability *floor*, exactly what the focal population optimum predicts — the model is at the optimum of the loss it was given.
>
> **A calibrated-objective alternative is implemented and ready to run** (`calib_no_fft`, `calib_no_fft_topk`, `calib_no_fft_w5`; launcher `paper1/scripts/launch_wave_calib.sh`, ~15 GPU-h). The design point is closed-form invertibility, not tuning: pos-weighted BCE is also not a proper scoring rule, **but its distortion is an exactly-known constant shift in logit space** — z\* = logit(q) + log(w) — so training with w and subtracting log(w) at decode recovers a calibrated head analytically. Focal admits no such inverse (its optimum maps q ∈ [1e-4, 0.3] onto p ∈ [0.023, 0.33] — monotone but wildly non-affine in logit space, so no constant undoes it; verified numerically). A single global w = N_neg/N_pos ≈ 551 is preferred over per-code weights precisely because a constant logit shift is **rank-preserving**, so it cannot disturb the per-code prevalence ranking — the one part of the focal head that already worked. Uncapped per-code weights are a real trap (a code seen once in 47k visits draws w ≈ 4.7e4), so that scheme is capped at the global ratio by default; `multihot_pos_weight="none"` is registered as the control that injects no data statistic whatsoever.
>
> **A control worth reporting either way:** fitting a single global bias to the *focal* head fixes the expected count exactly (11.615 vs 11.615) and cuts ECE to 0.002, yet lifts per-code prevalence Pearson only 0.681 → 0.739. **One scalar cannot repair focal** — which is why the objective, not merely the decode, has to change for a version of the baseline that injects nothing.
>
> **Prediction recorded before the runs, so it can be scored honestly:** expected-count ratio should land in ≈[0.5, 2.0] rather than exactly 1.0; per-code prevalence Pearson should rise substantially (0.68 → 0.9+) but likely not reach 0.99 without count injection; and **co-occurrence φ should stay weak, because calibration is an *objective* problem whereas conditional independence given z is a *model-class* problem, and this fixes only the former.** If that holds it is the best available outcome — the head gap survives against a baseline that is both competent and statistic-free. Note set-size KL becomes a genuine metric under calibrated Bernoulli (it is vacuous under `topk_matched`) and is the most likely place `calib_no_fft` legitimately loses; report it rather than hide it.
>
> **Disclosure required:** `topk_matched` draws k from the real per-visit count distribution, so `setsize_kl` is no longer meaningful for `fix_*` rows and part of the gain is "given the right code count". Pre-empt "you only fixed it by handing the baseline the real counts" by also reporting the self-count variant (prevalence Pearson 0.948, but count sd 1.79 vs real 6.5) and, ideally, one BCE + `pos_weight` retrain where plain Bernoulli decoding works without injecting a real statistic.

### R5. Rewrite the contribution statement as prescriptions, not activities — [text] (meta-review, f6nx W1/Q1)
The meta-review's first sentence of criticism. The current intro bullets describe *what was done*; replace with *what a reader should now do differently*. Draft the actual takeaway box now (it forces the experiments in R7/R8 to produce the numbers it needs):

> **If you are building a sequential-tabular generator:**
> - **T1.** Measure two statistics on your data *before* choosing an architecture: multi-hot vocabulary cardinality V and a within-visit dependence proxy (per-visit total correlation, script released — see R5b/N4). If V is above the knee (R7 figure) and dependence is non-trivial, decoder joint-capability is your binding bottleneck: any per-step factorized decoder — a sigmoid multi-hot head, or a masked-diffusion LM at few refinement steps (R8b) — caps performance **regardless of sampler, latent geometry, or regularization** (Table X). Use a joint-capable decoder (AR, or many-step discrete diffusion) first; everything else is second-order until you do.
> - **T2.** Below the knee (low-cardinality / weak dependence), the head is irrelevant and geometry/sampler choices dominate — and their optimal settings can *invert* (pooled beats sequential under the focal head, Table X). Do not port architecture advice across regimes.
> - **T3.** Before adding sampler capacity or steps, run the **sampler-bypass test** (R5b/N2): decode real training latents directly; if the metric plateau doesn't move, your bottleneck is post-latent and sampler work is wasted.
>
> **If you are evaluating or reviewing a generator:**
> - **T4.** Never accept marginal-fidelity metrics (prevalence Pearson) + one TSTR task alone for multi-hot data: we show a scrambled-marginals null scores near-ceiling on both while having destroyed joint structure (R1). Require a co-occurrence-sensitive metric; our suite is released.
> - **T5.** Small-scale sequential-tabular benchmarks do not exercise multi-hot joint structure; wins there say nothing about EHR-regime performance (and vice versa — our TabSyn-on-AWR result is the demonstration).

- **Change:** three numbered contributions, each the *evidence* behind the box: (1) the decoder-head bottleneck result with its factorial map (R3) and co-occurrence evidence (R1); (2) the regime law — axis importance predicted by measurable data statistics (R7+R8); (3) the evaluation protocol + diagnostics, released as artifacts (R5b/N5).
- **Verify:** every T-item cites a specific table/figure; no contribution bullet is a description of activity; the box survives a hostile read ("would a reviewer call any of these obvious or unsupported?").

### R5b. Strengthen the novelty — positive directions (all three "Originality: 2" scores)
R5 states the contribution clearly; it does not answer 36gt's "every part is taken from prior work" or uabk's "confirming a known inductive bias." The current pitch is a *comparison* ("we ablated carefully"), which is structurally weak because comparisons are never original. Convert to **objects only this paper delivers**. Directions, cheapest first — recommend N1+N2+N3 (text + already-planned code) as mandatory, N4 as the differentiator, N5 as cheap significance insurance.

- **N1 — Make the deliverable a predictive law, not a comparison. [text, low].** "AR beats factorized on high-cardinality data" is, as uabk says, a known inductive bias — *that framing loses*. The novel object is the **regime map**: the AR−focal gap as a fitted, validated function of (V, within-visit dependence), calibrated on the cardinality ladder (R7) and *tested out-of-sample* on the second EHR corpus (R2), Synthea, and the eight small-scale benchmarks — all landing on one curve. No prior sequential-tabular work offers a quantitative data-statistic → architecture-choice relationship. Retitle/reframe so the map, not the ablation, is the headline; the ablation becomes the map's measurement instrument. This single reframing answers uabk Q2 ("how does this guide practice beyond confirming an inductive bias?") with: *it tells you, from two statistics computable on raw data in minutes, whether the bias binds — before you train anything.*

> **RESULT — N2 IS CONFOUNDED AND CANNOT SHIP AS WRITTEN.** The latent-seed interpolation experiment — the one piece 36gt spontaneously praised by name — was run on `results/old/stale_no_fft_seeds/`, i.e. the `no_fft` focal checkpoint **under the 0.5-threshold decode**. A flat plateau in that setting is *guaranteed by the decoding rule regardless of what the latent contains*: the decoder emits ≈0 codes whether you hand it a sampled latent or a real one, so the metric cannot move. The weak conclusion (the binding constraint is post-latent) survives; the strong conclusion (the decoder *head family* is what binds) does not follow from this experiment as run.
>
> Shipping it undisclosed is a direct risk precisely *because* a reviewer praised it. Re-running is sampling-time only (the checkpoint exists), and the three-arm version specified in `novelty.md` §3 — sampled latents / real latents / real latents with the fixed decode — upgrades it from an anecdote into the validated protocol N2 wants to claim.

- **N2 — Name and generalize the sampler-bypass diagnostic. [text → small code, low–med].** The latent-seed interpolation test is the paper's most original methodological piece — the one experiment 36gt spontaneously praised ("a strong piece of evidence that places the bottleneck after the encoder"). It is currently buried as an internal-validity probe. Promote it to a named, architecture-agnostic **bottleneck-localization protocol**: interpolate latent-seed strength 0→1 (sampler → real latents); a flat plateau proves the binding constraint is post-latent. State the recipe generally (any two-stage generator with an invertible-enough encoder), and run it once on the second architecture (R6) to demonstrate transfer. This gives downstream researchers a debugging tool, not just a finding — and named, reusable protocols are what reviewers cite as originality in study papers.

- **N3 — Claim the evaluation gap as problem novelty. [text + R1's code, low].** R1's scrambled-marginals null is not merely a control — it is a *citable negative result about the field's standard practice*: prevalence Pearson + single-task TSTR (the metric suite of the HALO/PromptEHR literature) award near-ceiling scores to synthetic data whose within-visit joint structure has been destroyed. Present that as its own contribution ("marginal metrics are blind to the structure EHR downstream tasks actually consume"), with the co-occurrence suite as the fix. A defect invisible to standard metrics is a *problem contribution*, robust even if a reviewer finds the architectural findings intuitive.

- **N4 — Ship the pre-training diagnostic statistic. [analysis, med].** From R8's theory: package the within-visit total-correlation proxy as a one-command script over raw event data — input: patient-visit code sets; output: (V, TC proxy, predicted binding axis per the R7 knee). This converts the theory section from "scaffolding" into a *usable instrument* and makes T1 executable rather than aspirational. It is also the cleanest possible answer to "guidance is weak": the guidance is literally runnable.

- **N5 — Release the artifacts as a standalone module. [code, low].** Eval suite (co-occurrence metrics + scrambled null generator), sampler-bypass harness, and the N4 diagnostic, in one documented directory with a one-command runner per tool (no new packaging infra — a `tools/` subdir + README is enough). Significance scores respond to reusable tooling; downstream researchers get takeaways they can execute. Mention the release explicitly in the contributions and abstract.

- **Verify (whole item):** the abstract's first two sentences no longer contain the words "we ablate/we study/we compare" as the main verb of the contribution; a reader who skims only the takeaway box + regime-map figure + released-tools list can state the contribution in one sentence.

> **RESULT — REPOSITIONED. N1 is out as the headline; N3 + the decoding finding are in.** Full argument in `paper1/revision_notes/novelty.md`; prescriptions in `contribution.md` (three prescriptive contributions, revised T1–T7 takeaway box, a 19-row claim ledger, hostile-read table).
>
> **Recommended title:** *"Scrambled but Convincing: How Marginal Metrics and Miscalibrated Decoding Distort the Decoder-Head Debate in Synthetic EHR Generation"*. Explicitly **not** "Elucidating the Design Space of…" (invites comparison to the Karras standard) and **not** "Which Design Choice Binds?" (presupposes the unidentifiable regime map). A 146-word abstract that leads with the null's 0.998 is drafted in `novelty.md`.
>
> **One honesty flag to pre-empt:** the null is genuinely the highest prevalence-Pearson row in the table (0.99775), but its margin over `ar_mh_boost_contrastive` (0.99752) is 2×10⁻⁴ — a tie, not a win. Say so in the text; do not let a reviewer discover it. The claim is carried by the non-tied comparisons (above HALO by 0.007, above every focal variant by 0.30–0.47).
>
> **A negative result worth its own paragraph:** the failed regime map should be *published*, not buried. Anyone who attempts the obvious two-statistic screen hits the same anti-correlation wall, and reporting it inoculates the paper against "you should have built a regime map."
>
> **N1 (regime map) cannot be the headline — it is not merely under-powered, it is unidentifiable.** Across all four EHR corpora the two proposed axes are anti-correlated (TC_norm orders them Synthea > eICU > MIMIC-IV > MIMIC-III; V orders them exactly backwards), so the rule currently shipped in `data_diagnostic.py` discriminates on V alone. A two-axis map drawn from these points would have one real axis — the exact overreach the meta-review already penalises. R2 cannot rescue it (a second corpus adds a point, not an axis); only R7 can.
>
> **A proposed keystone — "φ is invariant to the decode rule, while everything else is not" — was tested and DOES NOT HOLD. See the retraction box below before using anything from `novelty.md` §1.3.** The observation that prompted it: fixing the decode on the same checkpoint moved emission density 98× (0.12 → 11.82 codes/visit) and raw co-occurrence Pearson 3.8× (0.248 → 0.941) while φ moved only 0.558 → 0.564. It was proposed as the empirical appearance of the theory's Proposition 1 (TC(c|z) is a property of the head *family*, so a statistic measuring it should not move when only the decode rule changes), and recommended as the paper's lead. A clean five-point test at matched density refuted it.
>
> This reframes the two defects as one finding, and the plan's proposed connective tissue ("both defects point the same direction") is **wrong and should not be used** — one defect inflates (the null looks better than it is) and the other deflates (a competent head looked worse than it is). The correct unifying claim is about what the marginal suite is *sensitive to*: it is blind to the property the AR-vs-factorized debate is nominally about (a zero-structure null scores 0.998 prevalence Pearson and 92.5% of the TSTR ceiling) and simultaneously hypersensitive to a decode-rule detail that has nothing to do with architecture (0.591 → 0.989 on identical weights). A marginal-controlled co-occurrence statistic fixes both at once.
>
> ### ⚠ RETRACTED — the clean test was run and the keystone does not hold
>
> The invariance claim above rested on a comparison with one noisy endpoint (`no_fft`'s self-scramble floor is +0.021 **± 0.148**). I ran the clean version: five decodes of the **same checkpoint** at **matched density** (all 11.82 codes/visit, 0% empty), varying only the decode temperature. Artifacts: `results/seqsyntab/mimic/redecode_t{0.0,0.1,0.2,0.5}` + `fix_no_fft_redecode` (τ=0.35), scored into `results/eval/cooccur_decode_invariance.csv`.
>
> | τ | φ | raw co-occur | prev. Pearson | Jaccard-NN | φ self-scramble floor |
> |---|---|---|---|---|---|
> | 0.0 | 0.546 | 0.841 | 0.912 | 0.499 | +0.000 ± 0.003 |
> | 0.1 | 0.560 | 0.864 | 0.925 | 0.479 | −0.007 ± 0.006 |
> | 0.2 | **0.586** | 0.907 | 0.957 | 0.410 | −0.001 ± 0.001 |
> | 0.35 | 0.564 | 0.941 | 0.990 | 0.285 | −0.005 ± 0.004 |
> | 0.5 | 0.468 | 0.932 | 0.979 | 0.203 | +0.001 ± 0.000 |
>
> **φ is not decode-invariant.** It spans 0.468–0.586 across the decode rule — a spread of **0.118**, slightly *larger* than raw co-occurrence's 0.100 over the same sweep, and non-monotonic (peaking at τ=0.2). The earlier 0.558→0.563 agreement was a coincidence between a tuned decode and a noisy degenerate endpoint. **Do not write the invariance claim into the paper**, and strike it from `novelty.md` §1.3 and `contribution.md` §3 row 7, where it is currently marked SUPPORTED and recommended as the lead.
>
> **What survives, and it is still enough.** The AR-vs-fixed-focal gap on φ is 0.884 − 0.586 = **0.298 at the focal head's best decode**, and 0.416 at its worst, against 0.118 of decode-induced variation — so the head effect is **2.5–3.5× the decode nuisance** on φ. On MLE_Synth the head effect is 0.007 against 0.147 for the threshold→rank decode change, i.e. the nuisance is ~20× the signal. That is the defensible form of the argument: **φ carries a far better signal-to-nuisance ratio than the marginal suite** — not that φ is invariant. It still supports leading with φ.
>
> **MEASURED apples-to-apples — one nuisance definition, both metrics; sweep now complete.** MLE_Synth across the *same* decode-temperature sweep: 0.756 (τ=0), 0.769 (0.1), 0.777 (0.2), 0.792 (0.35), 0.785 (0.5) — a spread of **0.036**. Note MLE_Synth and prevalence Pearson rise almost monotonically in τ while φ peaks at τ=0.2 and then *falls*, so the decode setting that looks best on the standard metrics is not the one that best preserves joint structure — a small, self-contained third instance of the same evaluation-blindness theme.
>
> | metric | head effect (AR − fixed focal) | decode nuisance (same τ sweep) | **signal / nuisance** |
> |---|---|---|---|
> | MLE_Synth | 0.007 | 0.036 | **0.19** |
> | co-occurrence φ | 0.298 | 0.118 | **2.5** |
>
> **φ's signal-to-nuisance ratio is ~13× better than MLE_Synth's**, on an identical definition of the nuisance. On MLE_Synth the decode rule is 5× the architectural effect being measured — the metric cannot see the thing the paper is about. That is the defensible replacement for the retracted invariance claim, it is stronger than the hand-wavy version, and it is what justifies moving the comparison onto φ.
>
> **Two further consequences that must be disclosed.** (1) τ=0.35 was selected by tuning on *prevalence Pearson*, where it is optimal (0.990); on φ the optimum is τ=0.2 (0.586). Reporting the fixed baseline at a τ tuned on a different metric is a (mild, and in this direction *conservative*) selection effect — state the tuning criterion. (2) **Jaccard-NN is strongly decode-sensitive**: 0.499 at τ=0 versus a real-vs-real baseline of 0.332, which would read as copying, down to 0.203 at τ=0.5. The privacy conclusion in R4 therefore holds *for the reported decode* and must not be stated as a property of the head.
>
> ### R5c RESULT — VERDICT (a): THE CLAIM GENERALIZES. The N=1 risk is closed.
> Full audit with verbatim provenance in `paper1/revision_notes/decode_audit.md` (16 systems, repositories cloned and grepped locally, every load-bearing line read directly).
>
> **Hard 0.5 thresholding of a per-code score in a low-prevalence multi-hot space is documented or shipped in 7 of the 16 systems with a determinable rule, spanning 2017–2024 and GAN, VAE and diffusion families**: medGAN §4.2 and corGAN state it in the paper text; medBGAN/medWGAN (JAMIA 2019) and ScoEHR (MLHC 2023, App. C) state it; and it is present in the generation code of EHRDiff, EMR-WGAN, and **all five generators in the Yan et al. Nature Communications 2022 benchmark**. This is not idiosyncratic to our implementation.
>
> **Verdict (b) is independently supported and should be carried alongside (a), not instead of it.** **Seven papers never state the decode rule at all** (EHRDiff, Yan et al., EMR-WGAN, MedDiff, EHRPD, HALO, SynTEG), and **three codebases contradict their own papers or themselves** — medGAN and medBGAN/medWGAN round in the paper but ship raw probabilities in the released code; Yan et al.'s UW implementation rounds while VUMC's does not; EMR-WGAN's TF1 code rounds and its TF2 rewrite does not. So a reader of the released code frequently *cannot recover what produced the published numbers*. That is a citable claim about the field's reporting practice, and it costs nothing extra.
>
> **Verdict (c) is refuted for the multi-hot family but is the right description of the sampling family** — HALO and MTGAN use Bernoulli sampling, PromptEHR and TabDDPM categorical sampling, EVA samples from a visit-combination categorical; none is vulnerable as shipped. HALO is the contrast that matters: **same head, different decode rule**, which is precisely the confound our own submission had.
>
> **The mechanism caveat — this is what makes it a *trap* rather than a *bug*, and it must be the framing.** In medGAN, corGAN, ScoEHR and EHRDiff the thresholded quantity is a **saturating autoencoder reconstruction or diffusion sample**, not a calibrated conditional marginal. Rounding *those* is defensible. Our focal head is trained to match the conditional marginal, so **a better-calibrated model decodes worse** — the failure is caused by doing the modelling right and then applying an inherited decode rule. State it exactly that way; a reviewer who spots the distinction unaided will otherwise use it against the claim.
>
> **Two findings that kill likely rebuttals.** (i) *"Your regime is adversarial"* — it is not: SynTEG operates at per-code rate **0.00177 against our 0.00180**, and EVA at 0.00019. Ours is mid-range, not extreme. (ii) *"Nobody would actually hit this"* — **SynTEG hard-codes a defense against it**: a discriminator code-count feature (2x)¹⁵/((2x)¹⁵+1) whose knee was verified numerically to sit at exactly 0.5. Practitioners evidently know the hazard and engineer around it while documenting neither the hazard nor the defense. That is the single most quotable sentence in the audit.
>
> **Other decode failure modes exist and are worth one line each:** EHRPD uses `topk` with a **hardcoded k=20** — the opposite failure (fixed, not matched, cardinality); TabSyn uses per-column argmax; EVA samples from a visit-combination categorical.
>
> **⚠ Do not cite:** the widely-surfaced claim that "TabSyn degenerates past 200 dimensions on sparse EHR features" traces to an AI-generated aggregator page and could not be verified against any primary source.
>
> **The caveat that must ship with it, and it is a real one.** Confidence is **high** on every code fact but only **medium-high** on the generalization claim, because we verified that the same decode rule is used at comparable per-code rates and that it is frequently undisclosed — we did **not** verify that any published system actually emits near-empty records, since with one partial exception none reports the statistic (codes or codes-per-visit) that would reveal it. State the claim as *"this decode rule is widely used and rarely disclosed, and we show what it costs"*, not *"these published results are wrong."*
>
> **SynTEG is formally UNKNOWN and must not be claimed.** Its lineage (EMR-WGAN) does round (`np.round`, `multi_GPU.py:272`), but asserting that across repositories would be an inference, not a finding. Note HALO's third-party reimplementation decodes SynTEG with `torch.bernoulli`, which may itself be off-distribution relative to the authors' design — a reason not to over-read SynTEG's low visit length in HALO's Table 2.
>
> **Consequence for the paper:** contribution 1 can now be stated at full strength, and the reframing risk that dominated `novelty.md` §1.4 is resolved. This also converts R11c's SynTEG citation from "a baseline we should run" into "a system whose decode rule the field cannot determine from its artifacts" — which is the paper's own point.

> **R5c. Literature decode audit — [analysis, no GPU] — the item that determines how strongly the decode finding can be stated.**
> Auditing how published synthetic-EHR generators convert per-code scores into discrete code sets at generation time (EHRDiff, medGAN/corGAN lineage, SynTEG, TabDDPM/TabSyn multi-hot handling, plus HALO/PromptEHR as the expected not-vulnerable contrast). Output → `paper1/revision_notes/decode_audit.md`. The audit is pre-committed to one of three verdicts so the conclusion cannot drift to suit the paper: **(a) generalizes** — several published systems threshold at 0.5 in this regime, so "a trap the field falls into" is citable; **(b) under-specified** — most papers and repos never disclose the decode rule, so reframe as "an undocumented and consequential choice that can dominate the architectural effect", plus a call for disclosure; **(c) does not generalize** — published systems use sampling / top-k / learned stopping, so narrow to "an easy implementation trap, which we fell into and document". Note (b) is a perfectly good outcome for the paper and may well be the most likely one.
>
> **Live risk flagged, and it is correct: the decoding finding is currently N=1, on our own code.** "The standard factorized-head baseline in this literature is *typically* decoded this way" is not supported by one implementation. The one-line hostile rebuttal — "you found a bug in your own code and called it a contribution" — is presently accurate about the scope of the evidence. **Blocking work is cheap and needs no GPU:** audit the binarisation/decode rule of the published factorized multi-hot EHR generators (EHRDiff, medGAN-lineage, synthetic-EHR diffusion work) and report it as a table. If several threshold at 0.5, the finding generalises and becomes a field-level result; if they do not, the claim must be narrowed to "an easy and consequential implementation trap" — still publishable, much weaker.

## Tier 1 — High-payoff strengthening (turns the negative reviews' framing around)

### R6. Transplant the decoder-head axis to a second architecture family — [code+rerun, medium] (uabk W1, Q1)
uabk's core objection: all latent-space analysis lives on one architecture, so the "rules" may not generalize. Full latent-space ablations on GANs/end-to-end diffusion are out of scope (and uabk half-concedes they lack the same axes), but the *decoder-head* axis transplants.
- **Change:** take one baseline from a different family that exposes an output-head choice — TabSyn (its decoder can be swapped factorized↔AR over codes) or an end-to-end diffusion model with a factorized vs joint output parameterization — and run the head swap on MIMIC-III. One experiment, one table row pair.
- **Framing:** also answer uabk's Q1 directly in the text: GAN/end-to-end/AR-transformer paradigms *are* present as baselines (HALO, PromptEHR, TabSyn, DDPM, FFlows); the ablation axes are latent-pipeline-specific by construction, but the decoder-head finding is now shown to transfer (this experiment).
- **Expected outcome:** the factorized-vs-joint gap reappears under the second architecture on MIMIC and vanishes on low-cardinality data. That converts "ablation of one architecture" into "a data-property law demonstrated across two families."
- **Verify:** same eval harness; the paper's scope claims are re-audited against what was actually shown (see R13).

> **RESULT — NOT STARTED; cost is higher than the plan assumes.** The plan treats "swap TabSyn's decoder factorized↔AR" as one experiment. In this repo TabSyn (like DDPM, TVAE, TimeGAN, FFlows) is registered with `"multicat": False`, which makes `call_model` **drop the multi-hot ICD column entirely** — these runners have no multi-hot code path at all. So R6 requires first giving a second architecture a multi-hot code path, then swapping its head. That is a real implementation task, not a flag flip.
>
> Note also that R8b now provides a *cheaper* route to the same conclusion: the masked-diffusion LM is a genuinely different architecture family whose head is factorized-within-a-step, and its K-step sweep tests the joint-capability claim across families at sampling cost only. If R8b's curve behaves as predicted, R6 becomes a nice-to-have rather than a requirement for answering uabk's generalization objection.

### R7. Cardinality sweep: quantify the regime boundary — [code+rerun, medium] (uabk W2) — **novelty-critical: produces the N1 regime map**
uabk: findings are "intuitive" (AR > independent for high cardinality) and guidance is weak. The rebuttal to "intuitive" is *quantified*: nobody knows **where** the regime flips or how sharp the transition is. This experiment produces the paper's signature figure and the knee value that T1/T2 in the takeaway box cite — without it, N1 collapses back to an asserted framing.
- **Change:** construct a cardinality ladder from MIMIC-III by restricting to top-V codes, V ∈ {32, 128, 512, 2048, full ≈7k} (optionally also grouping to 3-digit ICD roots as a natural intermediate). Run AR vs focal at each rung; plot the AR−focal gap (MLE_Synth, co-occurrence Pearson from R1) vs V.
- **Expected outcome:** a gap-vs-cardinality curve with an identifiable knee. This becomes the paper's signature figure and the operational content of the "decision rule" in R5. Synthea and the small-scale benchmarks land on the flat left end of the same curve — unifying all three datasets under one plot.
- **Verify:** the knee's location is stated with uncertainty (across seeds); the decision rule in the intro cites this figure.

> **RESULT — LADDER BUILT AND VERIFIED; runs queued as the next GPU wave.** `paper1/tools/make_cardinality_ladder.py` produces `data/mimic_v{32,128,512,2048}/` in the exact MIMIC schema, so `load_dataset("mimic_v512", "data")` works unmodified. Independently verified:
>
> | rung | V | visits | patients | codes/visit | empty visits | test split |
> |---|---|---|---|---|---|---|
> | mimic_v32 | 32 | 48,205 | 36,653 | 3.68 | 8.9% | identical |
> | mimic_v128 | 128 | 48,205 | 36,653 | 6.44 | 3.6% | identical |
> | mimic_v512 | 512 | 48,205 | 36,653 | 9.47 | 0.8% | identical |
> | mimic_v2048 | 2,048 | 48,205 | 36,653 | 11.41 | 0.1% | identical |
> | mimic (full) | 6,558 | 48,205 | 36,653 | 11.82 | 0.0% | identical |
>
> Visit and patient counts are constant across rungs (empty visits kept rather than dropped) and the held-out patient set is byte-identical at every rung (MD5 `1b341ec…`), so the rungs are genuinely comparable and nothing leaks between them.
>
> **The confound that must be disclosed in the paper:** restricting to the top-V codes necessarily *also* shortens visits — codes/visit falls 11.82 → 3.68 across the ladder. So the sweep varies vocabulary size **and** emission density together, and since φ is known not to be comparable across densities (R12 (iv)), the AR−focal *gap* at each rung is the quantity to plot, not φ itself; both arms at a given rung share that rung's density, so the gap is within-rung valid. Report codes/visit on the figure's second axis and say this outright — a reviewer who spots it unaided will not be charitable. The V=32 rung additionally carries 8.9% structurally-empty visits, which is exactly the regime where the metric misbehaves; treat that rung as the weakest point on the curve.
>
> **Why this makes the map identifiable — the precise argument.** Across the four *real* corpora V and TC_norm are **anti**-correlated. Along the ladder they move **together** (TC_norm 0.055 → 0.075 → 0.082 → 0.082 → 0.082 as V goes 32 → 6,558). Two families of points with *opposite slopes* in the (V, TC_norm) plane is exactly what identifies a two-statistic surface — neither family alone can. That is the real reason R7 is a prerequisite rather than a strengthening, and it is worth stating in the paper in those terms. The ladder also straddles the shipped provisional knee: `predicted_binding_axis` flips between V=128 and V=512. Mean per-code prevalence moves 0.115 → 0.0018 and occurrence coverage 31% → 100% across the rungs. **Zero ladder models have been trained.**
>
> **⚠ A head-dependent artifact that co-varies with V and could masquerade as a knee.** `run_seqsyntab._visit_code_count_pool` builds the count-matched decoder's k-pool from **non-empty training visits only** and clamps k≥1 — so `fix_no_fft` can *never* emit an empty visit, while `ar_mh` learns the real empty rate. Measured on the smoke slice: AR 20.0% empty / 2.87 codes/visit, focal 0.0% / 2.81, real 16.9% / 2.54. Since the ladder's structurally-empty fraction runs 8.94% at V=32 down to 0.12% at V=2048, this injects a **head-dependent density asymmetry that shrinks monotonically with V** — precisely the shape of the effect the experiment is looking for. This must be corrected or explicitly bounded before the gap curve is plotted, or the signature figure will contain an artifact indistinguishable from the finding.
>
> **⚠ Per-rung ceilings and floors are mandatory.** Density falls 11.82 → 3.68 codes/visit along the ladder, and φ is not density-comparable (R12 (iv)). A gap curve drawn against a *constant* full-V ceiling and floor is uninterpretable. The launcher and figure script now require per-rung real-vs-real ceilings and scrambled-null floors, and emit `gap_phi_normalized` (gap ÷ per-rung ceiling−floor span) beside the raw gap. Related: φ's top-200 window is the *entire* vocabulary at V=32/128 (496 pairs) but a strict subset at V≥512 (19,900 pairs), so it does not mean the same thing across rungs — recorded per rung as `phi_top_k`.
>
> **Empty visits were kept, and this was forced rather than preferred.** The top rung must be the unmodified `data/mimic` (wave 1 already trained it), and `ehr_patient_split` runs `train_test_split` over the *sorted unique SUBJECT_ID array* — dropping even one patient re-permutes the entire held-out 1,000 and the rungs stop being comparable. Keeping every row makes the subject array identical, hence the split identical by construction. Verified three ways, including a builder self-check that rebuilding full-V through the same writer reproduces `data/mimic/mimic.csv` byte-for-byte. Vocabulary was ranked on the **train split only** to pre-empt a leakage objection (overlap with a full-corpus ranking: 1.000 / 1.000 / 0.996 / 0.989).
>
> **`d_token` held at 32 at every rung**, because it is the width of one code token before pooling, not a per-vocabulary budget — the parameters that actually scale with V (the V×d_token embedding, the focal head's `Linear(256,V)`, the AR softmax over V+2) already shrink automatically. Holding it fixed biases the low rungs toward "both heads fit", which is the conservative direction: a gap at low V then cannot be blamed on capacity starvation. `ar_mh_dtok8` / `fix_no_fft_dtok8` are registered so the choice is falsifiable in two extra jobs.
>
> **Note `data/` is gitignored — the ladder *script* is the artifact, not the CSVs.** Rebuild with `paper1/tools/make_cardinality_ladder.py`.
>
> Launcher `paper1/scripts/launch_wave3_ladder.sh`: 4 rungs × the matched pair (`ar_mh` vs `fix_no_fft`, both `use_fft=False`) = 8 jobs, with a preflight that refuses to launch onto a busy GPU and re-asserts split identity against `data/mimic`. Budget **≤60 GPU-hours / one ≤7.5 h window**; treat 7.5 h as a per-job upper bound, since only part of the cost shrinks with V (the 5,000-iteration latent diffusion, the backbone and the fixed 48,205 rows do not). Disk ~1.0–1.5 GB of checkpoints against 84 GB free — worth watching.
>
> **⚠ Five rungs cannot support a knee claim, and this was measured rather than guessed.** Feeding the estimator a *clean synthetic two-segment curve*, the piecewise fit beat a straight line with an r² gain of 0.995 — and the bootstrap 95% CI on the breakpoint still spanned **[32, 256] for φ and [32, 3321] for the MLE gap**, i.e. 3 and 6.7 octaves. The estimator returns `identified: False` in both cases and the figure prints "knee not identified (n=5 rungs)" rather than shading a band across the whole plot. **So: claim a monotone trend plus "the threshold falls between rung k and k+1", which this design does support — do not claim a knee.** If a knee is load-bearing for T1/N1, add V ∈ {64, 256, 1024}: six more jobs, one more wave.
>
> **Two further pre-emptions for the paper.** The rungs are **nested** (V=32 ⊂ V=6,558), so a bootstrap over rungs understates dependence. And truncated MIMIC is **not a real low-cardinality corpus** — mimic_v32 has TC_norm 0.055 whereas real Synthea at V=178 has 0.346, so the ladder decouples the axes at the cost of creating points that nothing in nature resembles. That is the argument for why R2's out-of-sample real-corpus test is *required* rather than optional, and it should be made in that order.

### R8. Add the theoretical scaffolding — [text + analysis] (uabk W3, uabk Q2) — **novelty-critical: produces the N4 diagnostic**
uabk: findings "unsupported by / connected to deeper theoretical insights," and Q2 asks what the AR-beats-focal result teaches beyond a known inductive bias.
- **Change:** a short theory section formalizing *why* and *when* the factorized head binds: given latent z, a sigmoid multi-hot head can only represent ∏ p(cᵢ|z); the irreducible gap to the true per-visit joint is the **conditional total correlation** TC(c|z). Then *measure* an empirical proxy for within-visit total correlation / excess mutual information on each dataset (MIMIC-III high, eICU high, Synthea low, small-scale benchmarks ≈ 0) and show it **predicts** where the AR head matters (the R7 curve).
- **Framing:** this answers Q2 precisely — the contribution is not "AR beats factorized" (known inductive bias) but "here is the measurable data statistic that tells you, before training anything, whether that inductive bias will bind in your regime."
- **Verify:** the predicted ordering of datasets by TC proxy matches the observed AR−focal gap ordering; stated as a correlation, not a theorem.

> **RESULT — TOOL AND THEORY DONE; THE PREDICTION DID NOT COME OUT AS ASSUMED.** Tools: `paper1/tools/data_diagnostic.py` (~25 s for all 12 datasets, has a `--selftest` validated against exactly-enumerable K=8 cases — passes) and `paper1/tools/THEORY.md` (LaTeX-ready, eqs 1–9, includes R8b's spectrum). Output: `results/eval/data_diagnostics.{csv,json,md}`.
>
> | dataset | V | V_eff | codes/visit | TC_chowliu | **TC_norm** | **bits/visit** |
> |---|---|---|---|---|---|---|
> | mimic | 6,558 | 659 | 11.82 | 4.75 | 0.082 | 7.75 |
> | mimic_iv | 9,155 | 743 | 9.99 | 4.99 | 0.099 | 7.99 |
> | eicu | 941 | 168 | 4.04 | 4.43 | 0.165 | 4.43 |
> | synthea | 178 | 53 | 2.14 | 4.46 | 0.346 | 4.44 |
> | 8 small-scale | 0 | — | — | — | — | — |
>
> The headline `TC_chowliu` is a **certified lower bound** (max-weight spanning forest, so KL(p‖p_T) = TC − Σ_edges I ≥ 0), Miller–Madow corrected, and sits 71–433× above a marginal-preserving permutation null. Stable from K=64 to K=4000.
>
> **The normalized dependence statistic orders the corpora backwards from the expected AR-advantage ordering:** synthea (0.346) > eicu (0.165) > mimic_iv (0.099) > mimic (0.082). This is not an artifact — small-vocabulary corpora genuinely have the most *concentrated* dependence, because their codes appear in rigid blocks (Synthea especially, being generated from a handful of condition modules). Absolute bits/visit *does* match the expected ordering (mimic_iv 7.99 ≈ mimic 7.75 > eicu 4.43 ≈ synthea 4.44), and it is the quantity the theory actually charges — the head's excess NLL per visit is exactly TC(c|z) bits — but it necessarily grows with V, so it is the less independent of the two axes.
>
> **Consequences to act on.** (i) The shipped rule is discriminating **entirely on V**; all four EHR corpora clear the TC_norm floor, so the dependence axis is untested as a discriminator. This is flagged in the `KNEE` block, THEORY.md §6 and the README rather than papered over. (ii) **N1's two-statistic regime map is currently unidentifiable** from these four corpora, because V and TC_norm are anti-correlated across them. R7 is therefore a *prerequisite*, not a parallel item — it is the only experiment that decouples the axes (fixed corpus, swept V). (iii) The small-scale benchmarks are **off the map, not at its left end** — they have no multi-categorical column at all, so they are a degenerate endpoint and cannot be fitted points on the N1 curve. (iv) R8's verify line as written is wrong: it compares TC ordering against an AR−focal gap measured by *marginal* metrics, which theory says are driven by cardinality and the long tail, not by TC. It must be re-specified against φ, and with one corpus there is no ordering to test — blocked on R2 plus Synthea φ runs.
>
> **Bookkeeping fix:** MIMIC-III is **V=6,558**, not 6,956. The 6,956 in `src/run_benchmark.py:168` and `src/run_seqsyntab.py:1237` is a stale comment; paper2's artifacts also record 6,558. The paper repeats the wrong number.
>
> **PARTIAL UNBLOCK — a second regime point, from artifacts already on disk.** Running `cooccur_metrics.py` on the existing Synthea runs (no GPU, ~4 min → `results/eval/cooccur_metrics_synthea.csv`) gives the AR−focal φ gap at low cardinality, which is the comparison R8's ordering test needs:
>
> | corpus | V | codes/visit | real ceiling φ | AR head φ | focal head φ | **AR−focal gap** | focal % of ceiling |
> |---|---|---|---|---|---|---|---|
> | Synthea | 178 | 2.14 | 0.998 | 0.995 | 0.856 | **0.139** | 86% |
> | MIMIC-III | 6,558 | 11.82 | 0.941 | 0.884 | 0.563 † | **0.321** | 60% |
>
> † fixed-decode focal. Matched pairs throughout (`ar_mh` vs `no_fft`, both `use_fft=False`).
>
> **The gap is 2.3× larger on the high-cardinality corpus — the predicted direction.** This is the first genuine cross-regime evidence for the paper's thesis, and it is free.
>
> Two caveats that must ship with it. (1) The Synthea focal numbers use the **old threshold decoding**, and on Synthea that decoding is *not* catastrophic — per-code rate ≈ 0.012 there versus 0.0018 on MIMIC, so the head can push probabilities over 0.5 and emits 1.94 codes/visit against a real 2.14 (7% empty). This is itself a nice illustration of the mechanism: the decoding bug's severity is *itself* cardinality-dependent. But a fixed-decode focal run on Synthea would likely score higher, **shrinking** the low-cardinality gap and strengthening the conclusion — so run it before publishing the comparison. (2) Two corpora are two points, not a map; the knee still requires R7.
>
> Also visible: Synthea's focal **pooled** cells are degenerate (88% empty, 0.31 codes/visit) while its focal **sequential** cells are healthy — so the geometry effect on Synthea's focal arm is confounded by degeneracy exactly as on MIMIC.
>
> **eICU is not a second high-cardinality corpus** (V=941, 7× below MIMIC-III; on the absolute bound it is indistinguishable from Synthea, 4.43 vs 4.44 bits/visit). See R2.

### R8b. Diffusion-style LLMs: generalize the head axis to a joint-capability spectrum — [text + code+rerun, medium] (preempts a certain 2026-reviewer objection; feeds N1/N4)
By resubmission time, reviewers will know masked-diffusion LMs (D3PM → SEDD → MDLM → LLaDA / Gemini Diffusion / Mercury). The paper's factorized-vs-AR **binary** invites the objection "masked diffusion models joint structure without AR." Unaddressed, that is a fresh weakness; addressed, it upgrades the theory and makes the paper current.
- **The key observation:** within one denoising step, a masked-diffusion LM predicts tokens **conditionally independently** — the same factorization the R8 TC(c|z) argument penalizes — and recovers joint structure only across refinement iterations. So diffusion LMs are not a counterexample to the head-axis claim; they are a *third point on a spectrum of joint-capability*: single-step factorized (≈ focal head) → K-step masked diffusion → fully-AR (K = codes-per-visit). Rewrite the head axis as this spectrum in §2 and R8's theory section.
- **Nearly-free evidence in hand:** the `mdlm_ehr` MIMIC run (paper2 pipeline) lands at MLE_Synth 0.528 / Pearson 0.68 — inside the focal-head plateau band [0.53, 0.66], far below HALO (0.801/0.991) and the AR-head variants. Consistent with the spectrum prediction. **Do not cite as-is:** it was trained under paper2's objectives/budget; give it the same parity audit R10 applies to PromptEHR (retrain under paper1's protocol if the audit fails).
- **The decisive experiment — unmasking-step sweep:** run MDLM-over-codes on MIMIC at K ∈ {1, 2, 4, 8, 16, …} refinement steps and plot the R1 co-occurrence metric (and MLE_Synth) vs K. Prediction: joint fidelity increases monotonically with K, interpolating between the focal plateau and the AR band. If it holds, the paper owns a genuinely novel, immediately-citable result — a quantitative answer, in a measurable domain, to the live 2026 debate "do diffusion LMs trade joint structure for parallelism?" If it doesn't hold, that is a real discovery about discrete diffusion and must reshape the spectrum claim — either way the experiment pays.
- **Ripples:** T1's wording becomes "**joint-capable decoder**" (AR and many-step masked diffusion as instantiations), which makes the takeaway *more* general and harder to dismiss as a known inductive bias (uabk Q2); the N4 diagnostic's output becomes "predicted minimum joint-capability," not "use AR."
- **Verify:** infrastructure exists (paper2's MDLM runner) — confirm the step-count knob is exposed; sweep cost is modest since the model trains once and K varies only at sampling time.

> **RESULT — DONE, AND THE PREDICTION HOLDS CLEANLY. This is the most citable new experiment in the revision.** One trained checkpoint, K varied at sampling time only; `results/eval/mdlm_ksweep.csv`, figure script `paper1/scripts/make_ksweep_fig.py`.
>
> | K (refinement steps) | tokens committed/step | **co-occurrence φ** | raw co-occurrence |
> |---|---|---|---|
> | 1 | 126.0 | **0.244** | 0.897 |
> | 2 | 63.0 | 0.543 | 0.857 |
> | 4 | 31.5 | 0.685 | 0.819 |
> | 8 | 15.75 | 0.767 | 0.812 |
> | 16 | 7.875 | 0.801 | 0.813 |
> | 32 | 3.94 | 0.814 | 0.816 |
> | 64 | 1.97 | 0.816 | 0.816 |
> | 128 | 0.98 | **0.817** | 0.819 |
>
> Reference points: real ceiling 0.941, HALO 0.912, AR head 0.873–0.884, fixed focal head 0.564, scrambled null 0.137. Self-scramble floors are ≈0 at every K, so every φ here is directly interpretable.
>
> **Joint fidelity is strictly monotonic in K — no adjacent pair inverts — and saturates around K≈32**, moving 0.244 → 0.817 as the model goes from committing 126 tokens in one shot to under one token per step. That is a quantitative, in-domain answer to the live 2026 question "do masked-diffusion LMs trade joint structure for parallelism?": **yes, and the exchange rate is measurable.** It also converts the paper's factorized-vs-AR *binary* into the joint-capability *spectrum* R8b proposed, which is what makes the takeaway general enough to survive uabk's "known inductive bias" objection.
>
> **The unexpected second result, and it is the better one: raw co-occurrence Pearson moves in the *opposite* direction.** It runs 0.897 → 0.813 as K increases, so a practitioner scoring this sweep with the field's usual marginal-confounded co-occurrence statistic would conclude that **K=1 — the setting with the least joint structure — is the best one.** This is an independent, mechanistically different confirmation of the N3 evaluation-blindness result, on a different model family, and it arrives without needing the scrambled null at all. Two independent demonstrations that the standard metric inverts the ranking is a substantially stronger paper than one.
>
> **Parity caveat that must ship with it.** The checkpoint was trained under paper2's objective and budget, not paper1's protocol, so the **absolute level** of MDLM against SeqSynTab/HALO is not a fair comparison and must not be presented as one (K=1's 0.244 sitting below the fixed focal head's 0.564 is expected on construction grounds too — at K=1 the model commits all 126 tokens conditioned on nothing, whereas the focal head is factorized *given a latent z*). The **shape** of the curve is a within-model comparison — identical weights, only the sampler's step count varying — and is valid as it stands. Frame the claim as the shape, not the level.

### R9. FM-vs-diffusion step-budget sweep — [code+rerun, cheap] (36gt Q5)
- **Change:** sweep sampler steps (e.g., 10/25/50/100) for EDM vs CFM under the AR head on MIMIC-III, and report the FM-vs-diffusion comparison on the small-scale benchmarks (it may already exist in the small-scale grid — check before running).
- **Expected outcome:** the FM edge is small; if it only holds at low step budgets, say so and demote the claim accordingly (it is a secondary finding — cheap honesty here buys credibility for the headline claim).
- **Verify:** one appendix figure, claim wording in abstract/intro matched to what the sweep shows.

> **RESULT — NOT STARTED, and the claim it tests is currently unsupported.** Claim (ii) of the submitted abstract ("flow matching produces a small but consistent improvement over diffusion under both decoder heads") rests partly on cells that were never run: on the focal side `FM, Seq., Boost Contrastive` is untraceable, and on the AR side both `FM, Pooled` and `FM, Seq., Boost Contrastive` are untraceable — see R0. Of the FM-vs-diffusion comparisons that *do* trace, the focal-side ones were computed on degenerate output (R4).
>
> So R9 is not "sweep the step budget to see if the edge is small"; it is **re-establishing whether the edge exists at all**. Wave 1 supplies the missing cells (`ar_mh_fm_pooled`, `fix_flow_matching`, `fix_fm_pooled`) and saves checkpoints, so the step-budget sweep itself becomes sampling-time-cheap afterwards. Until then, claim (ii) should be treated as withdrawn rather than hedged.

### R10. Reimplementation parity + label-heuristic sensitivity — [analysis] (36gt Q3)
- **Change:** identify the reimplemented baseline (PromptEHR, per repo history) and the heuristic labels 36gt means. Add an appendix documenting: reference-implementation numbers where published, our numbers on the same setup, and a sensitivity check re-running the affected comparison under an alternative labeling rule (or excluding heuristic-labeled subsets).
- **Verify:** conclusions flagged as sensitive/insensitive to these choices; any sensitive conclusion is hedged in the main text.

> **RESULT — DONE (analysis).** Written to `paper1/revision_notes/r10_parity.md`.
>
> **Both EHR baselines are reimplementations; only PromptEHR is disclosed.** `src/run_halo.py:1` describes itself as a "port of the inpatient bit-vector autoregressive transformer (reference/HALO_Inpatient/…)" — and no `reference/` directory exists in the repo.
>
> **The parity problem the reviewer did not see is training budget.** HALO on MIMIC ran `n_iter=2` (3.13 h) and PromptEHR ran defaults (**0.20 h**), against 7.9–10.4 h for every SeqSynTab AR variant. PromptEHR was additionally trained **from scratch with no pretrained BART** — i.e. without the mechanism the method is named for — and its per-code-type `lm_head` was replaced by a shared head plus a grammar mask, on an asserted but unmeasured equivalence. Independently, `promptehr/baseline` is *degenerate* in the same way as the focal head (0.22 codes/visit, 83.6% empty, prevalence Pearson 0.159, MLE at chance), so its published row is not a competent baseline either.
>
> **PromptEHR's collapse is cardinality-dependent, which is itself evidence for the paper's thesis.** On MIMIC-III it is degenerate (0.22 codes/visit, 83.6% empty, prevalence Pearson 0.159, φ 0.033). On Synthea it is *not* degenerate at all (2.45 codes/visit against a real 2.14, 0% empty) yet still scores φ 0.607 and prevalence 0.846 — mediocre but functional. A baseline that works at V=178 and collapses at V=6,558 is a regime-dependence datapoint, not merely a bad baseline. But it also means the MIMIC PromptEHR row cannot be presented as a fair comparison, and the compute-parity problem above (0.20 h of training) is the first thing a reviewer will suspect.
>
> **The heuristic labels are two distinct things:** `PER_DATASET_LABEL = {"mimic": "EXPIRE_FLAG", "synthea": None}` (a single patient-constant binary; Synthea gets no utility metric at all), and an Algorithm-3 majority/**mode**-over-visits expiry rule applied **only to HALO/PromptEHR** — SeqSynTab receives `EXPIRE_FLAG` directly as a generated categorical column. The mode rule systematically suppresses the positive class for the baselines only.
>
> **No published reference numbers exist on disk.** `r10_parity.md` §1.3 lists the nine specific numbers that must be looked up from Theodorou 2023 and Wang & Sun 2022 — they were deliberately not filled in from memory.
>
> **Sensitivity verdict:** the decoder-head claim is *insensitive* to all of this (it holds within SeqSynTab on a label-free metric). Every claim that involves HALO or PromptEHR is *sensitive*. Proposed checks: a label-rule sweep `{mode, any, last}` re-running only `eval.py` on existing `synth.csv` (free), and compute-matched baseline re-runs (~30 GPU-h, highest value).

### R11. Close the baseline gap — [text + code+rerun] (uabk W1/Q1, 36gt Limitations list)
The real gap, per the results CSV coverage matrix: the small-scale benchmarks already compare **eight models spanning every family uabk names** (TimeGAN = GAN, DDPM = end-to-end diffusion, TabSyn = latent diffusion, FFlows, TVAE, HALO/PromptEHR = AR transformers) — but the **EHR corpora have only HALO and PromptEHR, both AR-transformer family**. So the paper's headline regime (high-cardinality MIMIC) is where family diversity is thinnest, and uabk's Q1 lands. Two sub-items:

**R11a — Surface what already exists — [text, free].** The submission evidently never told reviewers that GAN/diffusion/flow/VAE families *are* compared on the small-scale side. State the family coverage explicitly (a small models × families × datasets table in the setup section), and answer uabk Q1 directly: the latent-space *ablation axes* are latent-pipeline-specific by construction, but the family *comparison* exists — and is now extended to EHR (R11b).

**R11b — Add non-AR-family baselines on the EHR corpora — [code+rerun].** Priority order by cost/payoff:
1. **SynTEG** (Zhang 2021) on MIMIC + the R2 corpus — 36gt calls it "a core omitted sequential-EHR baseline," it is GAN-family, and it was *designed* for high-cardinality coded EHR, so it cannot be waved off as structurally unsuited. Reimplementation parity risk is exactly 36gt Q3's complaint — use the official code if runnable, and document parity checks in the R10 appendix either way.
2. **TabSyn on MIMIC** — cheapest meaningful add (runner already in repo for small-scale); gives a second *latent* pipeline on EHR and completes the TabSyn-beats-SeqSynTab-on-AWR story in both directions. Document whatever sequence-flattening adaptation the small-scale runs used.
3. **End-to-end diffusion on MIMIC** — port the existing DDPM runner (or swap in TabDiff, uabk's citation) to the multi-hot EHR format. This is the "no latent space at all" pole of the design space and doubles as supporting evidence for R6's framing.
4. **Diffusion-TS on the small-scale benchmarks** — cheap, and the second of the two baselines 36gt calls "directly comparable." DoppelGANger: cite without running (TimeGAN already covers GAN-family on small-scale).
- **Honest-outcome rule:** if a family structurally fails to scale to V≈7k multi-hot (plausible for GAN/end-to-end diffusion), *report the failure with the adaptation attempts documented* — under the N1 regime-map framing, "family X cannot enter the high-cardinality regime" is a finding, not a hole. Every added baseline is a new point on the regime map, and the cross-regime claim (T5: rankings flip between regimes) is currently untestable for the non-AR families precisely because they exist on only one side.

**R11c — Related-work citations — [text].** 36gt's full list regardless of what gets run: SynTEG, DoppelGANger, Diffusion-TS, Latent Diffusion (Rombach 2022) and REPA (Yu 2025) into the "generation-friendly latent" motivation, Med-BERT as the AR-over-codes anchor (cite-only; it is a predictive model, not a generator). Add the discrete/masked-diffusion LM line (D3PM, SEDD, MDLM, LLaDA) to ground R8b's spectrum framing — a 2026 reviewer will expect it. Drop the "scarcity of frameworks" claim. Verify bib entries against the actual papers, not from memory.

> **RESULT — R11c DONE, with four factual corrections to citations the plan/reviews assumed.** 13 verified BibTeX entries in `paper1/revision_notes/new_refs.bib`, each with per-field confidence comments; prose in `related_work.md`.
>
> **Corrections (verified against the actual papers, not from memory):** LLaDA is **NeurIPS 2025 Oral**, not ICML 2025. REPA is **ICLR 2025**, not 2024. SynTEG is JAMIA **28(3):596–604, 2021** — aggregators say vol. 27/2020 and are wrong. SEDD's ICML 2024 Best Paper award is real but it was a poster session, so write "Best Paper", not "Oral".
>
> **Do not write "conditional GAN" for SynTEG in the prose without opening the PDF** — JAMIA is paywalled and PMC was captcha-blocked, so its internal architecture is the one thing that could not be confirmed. Four page-range fields are annotated `% UNVERIFIED` in the bib.
>
> **Separate bookkeeping defect found while verifying:** the committed `.bib` defines 21 entries, but the `.tex` cites ~11 keys it never defines — including `theodorou2023synthesize` (HALO) and `zhang2023mixed` (TabSyn), i.e. two of the paper's central references. `new_refs.bib` restores three under the exact keys already in use; eight remain to be added.
>
> - **Verify:** family-coverage table has no empty EHR column for GAN/diffusion families (each cell is a number or a documented failure); every entry in 36gt's list appears in related work.

> **RESULT — R11a DONE (free text win); R11b still open.** Coverage matrix and draft answer text in `paper1/revision_notes/scope_audit.md` §A, LaTeX-ready.
>
> Verified and quantified: the 8 small-scale datasets carry **6 architecture families / 8 models** (GAN, end-to-end diffusion, flat-latent diffusion, normalizing flow, VAE, AR transformer ×2, two-stage latent); the EHR corpora carry **2 families / 3 models** — AR transformer plus SeqSynTab. This is enforced *in code*, not merely absent from results: `"excludes": ["mimic","synthea_covid_10k"]` **and** `"multicat": False`, the latter making `call_model` drop the ICD column entirely, so the five non-EHR runners have no multi-hot code path at all. 63 of 80 non-EHR cells carry all the family diversity, and the headline regime carries the least — exactly where uabk Q1 lands.
>
> The submission actually **under-reports itself**: FFlows has 7 successful small-scale runs in the CSV and is absent from Table 5. Surfacing what already exists is free and partially defuses uabk Q1 before any new baseline is run.
>
> **R11b caveat now known:** the "add a non-AR baseline on EHR" items are not just engineering — the five non-EHR runners have no multi-hot path, so each addition requires a real code change plus the documented sequence-flattening adaptation, and the honest-outcome rule in the plan (report structural failure to scale as a finding) is likely to be exercised.

## Tier 2 — Scope honesty and polish

### R12. Explicit limitations upgrades — [text] (36gt Limitations)
Promote from implicit to explicit: (i) the additivity/one-at-a-time caveat, superseded by the factorial in R3; (ii) the focal-head competence question, answered by R4; (iii) single-architecture scope for the geometry/sampler axes (only the head axis is shown to transfer, via R6).

> **RESULT — drafted in `paper1/revision_notes/limitations.md`.** Three limitations must be *added* to the plan's list, all discovered this session:
> (iv) **the joint-structure metric is not comparable across emission densities** — thinning real data to a degenerate model's set-size distribution drops real data's own φ to ~0.15, so φ comparisons are only valid between models emitting a realistic number of codes, and every φ table must report codes/visit alongside;
> (v) **`topk_matched` decoding injects the real per-visit code-count distribution**, so set-size KL is not a valid metric for `fix_*` rows and part of the fixed baseline's gain is "given the right count";
> (vi) **the regime map's dependence axis is unidentified** — across the four real corpora V and normalized dependence are anti-correlated, so any two-statistic decision rule is, before R7 lands, discriminating on cardinality alone.

### R12b. The one-at-a-time framing is not merely a caveat — [text, added 2026-07-26]
36gt's objection ("claims independence yet reports interactions") is sharper than the plan credits. §4 of the submission states that *each non-Default row changes a single attribute* — but three of the reported rows change two attributes, and the additivity assumption is stated explicitly as the basis for attributing per-axis contributions. Combined with R0's finding that some of those rows have no underlying run, the one-at-a-time presentation cannot be repaired by re-wording; it needs the completed factorial (R3) and a main-effects-plus-interactions presentation.

### R13. Re-scope every generality claim — [text] (uabk W1/W2, meta)
Audit title, abstract, and intro for claims of the form "the design space of EHR generators": the shown space is *two-stage latent pipelines* plus one transplanted axis (after R6). Where the paper observes different architectures winning different small-scale datasets (TabSyn on AWR), *cite it as evidence for the regime-dependence thesis* rather than leaving it as an unacknowledged inconsistency.

### R14. Bookkeeping — [text]
Fill in the under-specified settings 36gt flags (backbone sizes, seed counts, all hyperparameters per variant) in an appendix reproducibility table; state the canonical MLE_Real denominator choice in table captions (0.7872 vs 0.7682 issue from `plan.md`).

> **RESULT — DONE (analysis); this item is far bigger than "bookkeeping".** Written to `paper1/revision_notes/bookkeeping.md`.
>
> - **MLE_Real denominator: resolved, but not the way `plan.md` assumed.** Every MIMIC row in the live CSV now shares `MLE_Real = 0.830`. The 0.7872/0.7682 split existed only in the superseded CSV. But 0.830 is 5.5% above *either* submission-era value, so **every submitted MLE ratio is wrong by that factor**, and `paper1/scripts/make_figs.py:46` still hardcodes the stale `MLE_REAL = 0.7872`. Do not resurrect the 0.7872/0.7682 language — it describes a CSV generation that no longer exists.
> - **The submitted hyperparameter table (Table 3) is wrong on 6 of 8 rows**: D_token 512 vs actual 32; D_model 512 vs 256; D_embed 64 vs 16; layers 8 vs 3; heads 16 vs 1; steps "20,000" vs the actual 30 VAE epochs + 5,000 diffusion. A correct reproducibility table (per-variant kwargs, backbone sizes, wall-clock from `status.json`) is in `bookkeeping.md` §2.4.
> - **Latent bug — `batch_size` is silently dropped** (independently confirmed: the wave-1 `config.json` files record `vae_n_iter`, `diff_n_iter`, `d_token`, `use_fft` … and no `batch_size` at all). `batch_size: 64` sits in `PER_DATASET_ITERS` but is not in `spec["iters"]`, so `build_kwargs` never forwards it and EHR runs actually used **32**, while the paper claims 64. Deliberately *not* changed mid-wave (it would make in-flight runs inconsistent with what is already on disk); flagged for the next wave.
> - **All four scripts in `paper1/scripts/` are broken**: they hardcode `paper/...` but the directory is `paper1/...` (`make_figs.py:4,18,200`; `make_long_tailed_figs.py:4,13`; `run_long_tailed_eval.py:9`; `update_paper_tables.py:1,7,18`), and they all invoke a conda env `seq` that **does not exist** on this machine — the env is `longehr`. `make_figs.py::_parse_mimic_table_from_latex` additionally reads the .tex, which is currently corrupt (see below).
> - **`paper1/example_paper.tex` in the working tree is corrupt** — commit `3e2a352` overwrote it with the contents of `example_paper.bib`. The real 1,225-line submission is recoverable only from git: `git show 818f9b7:paper1/example_paper.tex`.
> - **Regenerating tables today would print zeros** for `seqsyntab/mimic/no_contrastive`, whose live row is all-zero because the run emits no codes at all.
>
> **SEED PROTOCOL — BUILT.** Design: a variant-directory suffix `<variant>__s<N>`, not a `seed<N>/` path level, because `eval.discover_runs()` walks a fixed 3-level tree and `_write_aggregate()` literally does `if len(parts) != 3: continue` — an extra level would break discovery and every consumer. The separator is a **double** underscore because single-underscore `_s<N>` already occurs in real variant names (`halo_calibrun_vanilla_s0`…`_s4`) that must not be misread as replicates. Seed 0 keeps the bare directory, since every result on disk is `random_state: 0`. Verified against the real tree: all 182 existing rows resolve to seed 0 and the HALO calibration runs are correctly *not* parsed as replicates. `src/run_benchmark.py` now **raises SystemExit on `--seed N≠0` without `--seed-in-path`** — the silent-overwrite bug is closed at the source rather than documented. Sibling checkpoint references retag to the same seed, so a re-decode variant cannot silently decode seed-0 weights at every seed.
>
> **The fabricated error bars are gone and cannot come back.** `placeholder_std_ehr` and `placeholder_std_small` are deleted; a test enforces that **no RNG is reachable from table-generating code at all**. `seed_std()` is now the only source of a standard deviation and returns either a number computed from ≥2 real seeds or `None`; with `--require-error-bars` it raises `MissingErrorBarError` rather than substituting anything. Also removed: the `Shapes_std` usage, which was a *within-run bootstrap* mislabelled as a seed std, and its hardcoded `0.02` fallback.
>
> **⚠ The plan's own verification instruction is unachievable and must be rewritten.** R2 and R3 above say "same seeds protocol, Wilcoxon tests". **At n=3 seeds no paired test can reach p<0.05** — both Wilcoxon and the exact sign-flip test enumerate 2ⁿ sign flips, so the minimum attainable two-sided p is 2/2ⁿ = 0.25 at n=3, 0.0625 at n=4, and **p≤0.05 first becomes attainable at n=6**. Asking for Wilcoxon at 3 seeds produces a test that cannot reject under any data whatsoever. `paper1/tools/aggregate_seeds.py` therefore reports `diff_mean` with a bootstrap 95% CI as the evidence to quote, computes both tests alongside, and stamps every row with `min_attainable_p` / `powered` so an underpowered comparison cannot be mistaken for a null result. Budget accordingly: 6 seeds × the 4 headline cells is ~180 GPU-h.

## REVISED sequencing (2026-07-26, supersedes the list below)

The original sequencing assumed R1 would come out favourably and that the rest could proceed in parallel. R1 did come out favourably — but R4 and R0 changed what "the rest" means.

1. **R0 is the true gate.** Until every table regenerates from artifacts, no experimental result can be safely quoted, because the current tables mix traceable, mislabelled, altered and invented cells. This is a prerequisite for the paper existing, not a polish item.
2. **R4 gates every focal-side number.** The published focal rows are degenerate output, so the head×geometry and head×sampler interactions (R3), the contrastive ablation, the FM-vs-diffusion comparison under the focal head (R9), and the R1 co-occurrence gap are *all* currently uninterpretable. GPU wave 1 (in flight) fixes this and completes the 8-cell factorial simultaneously.
3. **R7 is promoted from "high-payoff" to prerequisite.** The four real corpora anti-correlate V against normalized dependence, so the N1 regime map is unidentifiable without a fixed-corpus cardinality sweep. N1 cannot be claimed on the current evidence — and since N1 was the plan's headline reframing, this is load-bearing.
4. **The novelty centre of gravity has moved to N3.** The evaluation-blindness result is measured, strong, and independent of every experiment still pending. See `paper1/revision_notes/novelty.md`.
5. Then: R2 (MIMIC-IV, not eICU), R8b step sweep, R9 with the fixed focal head, R6/R11b as budget allows.
6. Throughout: the multi-seed protocol must exist *before* any new table is published, or the resubmission repeats the error bar problem in a new form.

## Suggested sequencing (original)

1. **R1 first, alone.** It is cheap and it stress-tests the paper's central claim — and it simultaneously produces the N3 problem-novelty result (scrambled null vs. standard metrics). Everything else assumes it comes out favorably.
2. **Decide the N1 reframing before writing any text.** The regime-map framing changes the title, abstract, contribution box (R5), and which figure is Figure 1. Locking it early prevents rewriting the intro twice.
3. Then in parallel: **R2 + R3 + R9** (GPU queue) while writing **R5 + R5b(N1–N3) + R8-theory + R11 + R13** (text).
4. **R4 audit** early (analysis-only) — if the focal head turns out genuinely degenerate, its retrain must join the GPU queue immediately.
5. **R7 and R6** next on the GPU queue — R7 is the highest-leverage experiment in the plan (it is the regime map); R6 is what lets N2 claim architecture-agnosticism. **R11b** rides the same queue in priority order (SynTEG → TabSyn-on-MIMIC → end-to-end diffusion → Diffusion-TS); TabSyn-on-MIMIC is cheap enough to slot in early.
6. **R8b step sweep** after R1's co-occurrence metric exists (the sweep is plotted against it) — training is one MDLM run; the K sweep is sampling-time only, so it is cheap once the parity audit passes.
7. **N4 + N5 artifacts** once R7/R8 numbers are stable — the diagnostic script needs the knee value.
8. Final pass: R10, R12, R14; regenerate all tables/figures from CSV via script (no hand-edited numbers — the `plan.md` history shows how stale numbers creep in).

## Operational state — end of 2026-07-26 session

**Environment gotcha:** every script in `paper1/scripts/` invokes a conda env named `seq`, which **does not exist on this machine**. The env is `longehr`. Nothing in `paper1/scripts/` runs as written until that and the `paper/` → `paper1/` path bug are fixed. (The tools written this session in `paper1/tools/` all use `longehr` and run as documented.)

**Code health:** `conda run -n longehr python -m pytest tests/ -q` → **98 passed**, with all of this session's changes to `src/run_seqsyntab.py`, `src/run_benchmark.py` and `src/eval.py` composed. Every existing variant definition and every previously published result path was left untouched, so prior numbers remain reproducible; all new behaviour is opt-in behind new kwargs (`multihot_decode`, `multihot_loss`) whose defaults preserve the old code path.

### In flight (GPU)
`paper1/scripts/launch_wave1.sh`, launched 2026-07-26 17:39 CDT, 8 jobs one per GPU. Measured pace: VAE epoch 5/30 at 25 min in (~5 min/epoch → ~2.5 h for the VAE stage), then 5,000 diffusion iterations. That tracks the published runs' 7.4–10.4 h, so expect completion roughly **01:00–04:00**. Logs: `logs/wave1_<variant>_20260726_173932_gpu<N>.log`. Progress check:
```bash
for f in logs/wave1_*_gpu*.log; do echo "$(basename $f) $(grep -oE 'epoch [0-9]+' $f | tail -1)"; done
```
Cells: `fix_no_fft`, `fix_baseline`, `fix_pooled_latent`, `fix_flow_matching`, `fix_fm_pooled`, `fix_no_contrastive`, `fix_boost_contrastive`, `ar_mh_fm_pooled`.

**Progress as of 21:33.** Two cells done: **`ar_mh_fm_pooled` (13,456 s) and `fix_fm_pooled` (13,608 s)** — both pooled-latent, ~3.7 h each, because pooled uses the residual-MLP latent backbone while sequential uses the DiT. The other six cleared the VAE stage (30 epochs, ~2.4 h) and are in latent diffusion.

**Measured diffusion rate, from the `elapsed` field in the logs:** ~1,290 s per 100 iterations (12.9 s/iter) on the sequential-latent cells. A full 5,000 iterations would therefore take ~18 h. **They will almost certainly not run to 5,000** — the trainer early-stops on a 500-iteration patience (`bad=N/500` in the log line), and the published `no_fft` run's 7.45 h total implies it stopped near iteration ~1,400. Current `bad` counters are 8–21, i.e. still improving. Honest ETA: **~03:00 if they stop near 2,000 iterations, later if they run longer**; the run is bounded above by ~14:00 tomorrow in the worst case. The completion monitor will report each one.

**Watch out when reading the logs:** the `epoch N` counter changes meaning between stages. In stage 2 it counts iterations toward 5,000, so `epoch 400` is 8% of the diffusion stage, not 400 of 30 epochs.

### The moment wave 1 lands, in order
1. **Evaluate** the new cells (~190 s each for AR, ~100 s focal):
   ```bash
   conda run -n longehr python -u src/eval.py --data-dir data --results-dir results \
     --eval-out results/eval --datasets mimic --models seqsyntab \
     --variants fix_no_fft fix_baseline fix_pooled_latent fix_flow_matching fix_fm_pooled \
                fix_no_contrastive fix_boost_contrastive ar_mh_fm_pooled \
     --aggregate-name aggregate_metrics.csv --seed 0 --no-skip-existing
   conda run -n longehr python paper1/tools/cooccur_metrics.py   # regenerates cooccur_metrics.csv
   ```
2. **Read the factorial** — `paper1/scripts/make_factorial.py` prints coverage, main effects and all three two-way interactions, and refuses to compute anything from a missing cell:
   ```bash
   conda run -n longehr python paper1/scripts/make_factorial.py --metric MLE_Synth_Accuracy
   conda run -n longehr python paper1/scripts/make_factorial.py --metric cooccur_pearson_phi
   ```
   It should report `coverage: 8/8`. **This is the moment the paper's story is decided** — specifically whether the head effect survives on φ against a competent focal arm, and whether the geometry null seen on the AR arm also holds on the focal arm (if it does, abstract claim (iii) is dead in both directions).
3. **Launch wave 2 = the R7 cardinality ladder** (`paper1/scripts/launch_wave3_ladder.sh`), which is now a prerequisite for the N1 framing rather than an optional strengthening. R2 (MIMIC-IV, `launch_wave2.sh`) and the calibrated-head variants (`launch_wave_calib.sh`) follow.

### Non-negotiables before anything is written into the paper
- **No number reaches a table except through a regeneration script** (R0). The failure mode that produced the submitted tables was a script-generated table that was then hand-edited.
- **No error bar without seeds** (R14). Done — the placeholder std functions are deleted and a test enforces that no RNG is reachable from table code. Running `--seed N≠0` without `--seed-in-path` now raises rather than silently overwriting.
- **Do not promise Wilcoxon tests at 3 seeds.** No paired test can reach p<0.05 below n=6 (min two-sided p = 2/2ⁿ). Quote mean differences with bootstrap CIs, or budget for 6 seeds. Several verification lines in this plan still say "Wilcoxon tests" and are unachievable as written.
- **Match gradient-step budget, not epoch count, across corpora of different size** — and say so explicitly, or the differing numbers read as sloppiness.
- **Every φ comparison reports codes/visit next to it** — φ is not comparable across emission densities (R12 (iv)).
- **`use_fft` must match across any head comparison**; the matched pair is `ar_mh` vs `fix_no_fft`, never `baseline`.

### Honest status of the five abstract claims
A 19-row claim-by-claim ledger — every claim either citable today with its artifact, or naming its blocking experiment — is in `paper1/revision_notes/contribution.md` §3. Its verdict: **three of the submitted abstract's four substantive claims are withdrawn and the fourth is weakened. The abstract must be written from the surviving rows, not edited from the old one.**

| claim | status |
|---|---|
| (i) decoder head dominant on MIMIC | **survives only on joint-structure metrics** (φ 0.884 vs 0.563). On MLE_Synth the competent factorized head scores 0.792 vs the AR head's 0.790 — the claim is *dead* on the metric the paper led with |
| (ii) FM > diffusion under both heads | **withdrawn** — rests partly on cells never run; the traceable focal side was degenerate |
| (iii) sequential ≫ pooled under both heads | **contradicted on the AR arm** (Δ ≈ 0.001, smaller than the sampler effect); focal arm pending |
| (iv) contrastive helpful for EHR | **unknown** — the two rows supporting it are label-swapped (R0) |
| (v) bottlenecks differ by cardinality regime | **unsupported as stated**; V and dependence are anti-correlated across corpora, so R7 is required |

## Venue note

With decision released, targets in rough deadline order: ICLR 2027 (abstracts ~Sept 2026), AISTATS 2027 (~Oct 2026), CHIL / MLHC 2027 (spring) — the health-ML venues are friendlier to controlled-study contributions where "Originality: methods" is structurally low. R1–R5 are the minimum bar for any of these; R6–R8 are what changes the outcome.

> **REVISED 2026-07-26.** The minimum bar is no longer R1–R5. **R0 is now the binding constraint, and it is not a writing task** — four of the five abstract claims are withdrawn, contradicted, or unknown pending wave 1 (see the status table above). The honest sequence is: land wave 1 → re-derive the abstract from what the factorial actually shows → only then choose a venue. Targeting the September ICLR abstract deadline would mean writing the abstract before the experiments that determine it exist, which is the exact failure mode that produced the current tables.
>
> The good news is that the paper's *centre of gravity* moved somewhere stronger. "We ablated a pipeline" was always going to score Originality: 2. "The field's standard metric suite awards a near-ceiling score to synthetic data whose joint structure has been destroyed, and the standard factorized baseline in this literature is decoded in a way that makes it look far worse than it is — correct both and the entire AR-vs-factorized comparison relocates onto joint-structure metrics" is a field-level result that does not depend on any pending run. That is the paper worth writing, and CHIL/MLHC are the natural homes for it.

## Global verification — ADDITIONS (2026-07-26)

The original list below assumes the numbers are right and the writing is the problem. After this session the checks that matter most are mechanical:

- **Artifact-existence check.** For every row of every table, assert a `results/<model>/<dataset>/<variant>/status.json` with `status == "success"` exists. The submission printed numbers for three configurations with no results directory; this check alone would have caught it.
- **Label-provenance check.** Row labels must be emitted from the same registry entry that produced the number, never typed. Two row pairs in the submission carry each other's numbers.
- **Degeneracy gate.** Fail — do not score — any synth artifact whose non-empty-visit fraction or mean codes/visit is far from real. `src/eval.py` currently emits a row of zeros for a run that produced no codes at all, and that row was published as if it were a measurement.
- **Density-matching check.** Any φ / co-occurrence comparison must be accompanied by codes/visit for both arms; reject the comparison if they differ materially (real data thinned to a degenerate model's density scores φ ≈ 0.15, below the degenerate model itself).
- **Confound check on the head axis.** Assert `use_fft` (and every other kwarg) is equal across the two arms of any head comparison. The submitted head swap changed `use_fft` too.
- **Error-bar provenance.** Any ± must trace to ≥2 real seeds in the CSV. Make the table generator raise rather than substitute.

## Global verification

- Every numeric cell in every table traces to `results/eval/aggregate_metrics.csv` (or its successor) via a regeneration script.
- Abstract ↔ body ↔ contribution-bullets alignment re-checked after all rewrites (each abstract claim has a section + number).
- A fresh read answers, in one sentence each: "What is the contribution?" (meta/f6nx), "Why isn't this just a known inductive bias?" (uabk Q2), "Is the low anchor fair?" (36gt Q2).
- **Novelty smoke test:** hand the revised abstract + takeaway box to a colleague who hasn't read the paper; if they summarize the contribution as "they compared decoder heads," the N1 reframing hasn't landed — iterate before submission.
- **Takeaway executability test:** each T-item in the R5 box is either directly runnable (a released script) or cites the exact figure/table that justifies the prescription; none is advice a reader can't act on.
