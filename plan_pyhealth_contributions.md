# Plan: synthetic_ehr as two PyHealth contributions

Written 2026-11-22. Plan only; nothing in the repo has been changed.

## 1. Where things stand

| Fact | Evidence |
|---|---|
| Upstream `sunlabuiuc/PyHealth` master already ships `pyhealth/models/generators/` (HALO, GPT2, PromptEHR, MedGAN, CorGAN, plus `synthea.py`, `tardiff.py`) and `pyhealth/metrics/generative/` (privacy, utility, utils). Your PR #1148 is merged. | github.com tree, PR list |
| The local fork `ehr_syn_repro_ws/github_eval_pr/PyHealth` is stale: branch `chil26_evals2` at `7ebf9b2`, master at May 12. Its working tree holds the uncommitted `logit_bias` patches to the five generators (103 lines), mirrored in `paper2/code/pyhealth_patches/*.diff`. | `git status`, `git diff --stat` |
| paper2 (calibration) already runs on PyHealth generators. Its own code is the controller (`_logit_guidance.py`, 191 lines), the actuators (`calib_hooks.py`, 277 lines) and metrics (`joint_metrics.py`, `tail_mass.py`, prevalence part of `eval_lib.py`). | `paper2/README_deps.md` |
| paper1 (step budget) is self-contained and not on PyHealth: `paper1/code/{_model,_schedule,_layout,run_anyorder}.py` (about 1,500 lines), with 21 scripts importing `src/run_benchmark.py` for data loading and 2 importing `src/eval.py`. | grep of imports |
| PyHealth research initiative: a merged, high-quality PR is the entry ticket; terms target CHIL 2027 (about Feb 2027) and MLHC 2027 (about May 2027). | research_initiative page |

## 2. The two contributions

Each is one PR against `sunlabuiuc/PyHealth:master`, from a fresh branch rebased on current
upstream. Each follows the contribution guide: code, `docs/api/.../*.rst` plus index entry,
`tests/core/test_*.py` on 2 to 5 synthetic patients with tiny dims and sub-second runtime, an
`examples/` script, Google docstrings, file header with name, paper title and link.

### PR A: prevalence calibration for EHR generators, with baselines (paper2)

Title: "Prevalence control for synthetic-EHR generators: calibrated logit bias and baselines".

The contribution is a small package of interchangeable prevalence-control methods behind one
interface, so a user can run ours against every baseline on any PyHealth generator. The
`logit_bias` argument is only the actuator the bias-based methods share.

Interface: `method.fit(model, target_prevalence)` then `method.generate(num_samples)`, each
returning the same record list as `model.generate()`, plus a `report()` with draws consumed,
effective sample size, distinct records and unreachable target mass.

| Method | Class | Kind | Source here |
|---|---|---|---|
| Reference decoding | `ReferenceDecoding` | none | generator `generate()` |
| Calibrated logit bias (ours) | `LogitBiasCalibrator` | closed-loop bias | `_logit_guidance.run_rm_calibration`, `calib_hooks.py` |
| Static log-ratio bias | `StaticLogRatioBias` | one-shot bias | `_logit_guidance.build_log_ratio` |
| CGM-objective calibration | `CGMCalibrator` | closed-loop bias, other objective | `_logit_guidance.run_cgm_calibration` |
| Importance resampling | `ImportanceResampler` | selection | `resample_baseline.py --weights plain` |
| Rejection sampling | `RejectionSampler` | selection | `resample_baseline.py --method reject` |
| Per-code thinning | `CodeThinning` | post-hoc deletion | `resample_baseline.py --method thin` |
| Decoding settings | arguments, no class | temperature, top-k, top-p, Bernoulli decoding for the GANs | `run_ml4h_bench.py` sweep, `vanilla_bern`, `vanilla_notrunc` |

| Piece | Path in PyHealth |
|---|---|
| The methods above | `pyhealth/models/generators/prevalence/{__init__,base,logit_bias,selection,thinning}.py` |
| `logit_bias` kwarg on `generate()` of the five generators | `pyhealth/models/generators/{halo,gpt2,promptehr,medgan,corgan}.py` (fork working tree patches, re-applied on upstream master) |
| Fidelity metrics: patient-level prevalence (Pearson, R2, RMSE, Jaccard, rare strata), tail mass, co-occurrence and phi agreement, visits per patient, codes per visit | `pyhealth/metrics/generative/fidelity.py`, wired into `evaluate_synthetic_ehr(metrics="fidelity")` |
| Example: one generator, every method, one comparison table | `examples/prevalence_control_mimic3_gpt2.py` |
| Tests: one file per method family, toy generator with a known emission bias so each method's fixed point or failure (zero-support codes for selection) is checkable | `tests/core/test_prevalence_{logit_bias,selection,thinning}.py`, `tests/core/test_generative_fidelity.py` |
| Docs | `docs/api/models/pyhealth.models.generators.prevalence.rst`, metrics page entry |

Selection baselines ship in the literal one-shot form, as in the review response. RLTF
fine-tuning is out (ruled 2026-11-22). Raked selection weights are left out unless you ask
for them.

Stays in the paper layer, not upstream: the benchmark driver, table and figure scripts.

Risk: the PR edits five existing model files, so it will get manual review, and upstream
generators may have drifted from `7ebf9b2`. Step 0 is to diff upstream generators against
the fork. `pyhealth.calib` already exists for predictive-model calibration, so the package
is named `prevalence` under `models/generators` to avoid the clash. If the PR is judged too
large, it splits cleanly into (1) `logit_bias` plus fidelity metrics and (2) the methods.

### PR B: any-order generator with a decoding-step budget (paper1)

Title: "AnyOrderEHR: one checkpoint, any number of decoding steps per visit".

| Piece | Path in PyHealth | Source here |
|---|---|---|
| Model `AnyOrderEHR(BaseModel)` on the shared `EHRGeneration` task, with `generate(num_samples, steps=K)` | `pyhealth/models/generators/anyorder.py` | `_model.py`, `_schedule.py`, sampler half of `run_anyorder.py` |
| Block schedule utilities (`block_sizes`, Gumbel-top-b) | same file or `generators/_schedule.py` | `_schedule.py` |
| Step-budget reader: recovery curve over a step grid and the direct-reading K at a target (90/95/99 percent), with the feasible-range clamp | `pyhealth/metrics/generative/step_budget.py` | `rederive_k95.py`, `cooccur_metrics.py` (rate-controlled co-occurrence) |
| Example | `examples/anyorder_step_budget_mimic3.py`: train once, decode at 1, 2, 4, 8, full, print the curve and the budget | `run_anyorder.py`, `make_fidelity_table.py` |
| Tests | `tests/core/test_anyorder.py` | `paper1/code/tests/test_e01.py` shrunk to toy size |

Not upstreamed: numeric and categorical visit fields beyond what `EHRGeneration` provides
(code sets only in the first version), training arms other than random masking, the fit of
the transfer rule, all figure scripts.

Dependency: PR B reuses the co-occurrence metric from PR A's `fidelity.py`. Order is A then
B. If A stalls in manual review, B carries its own copy of that one function.

### How the PRs support the papers

- Both papers cite a merged PyHealth API as the implementation, and the repo's reproduce
  scripts call it. This closes "the install is the PR-able artifact" in `README_deps.md`.
- Several reviewer requests become cheap once the code sits on PyHealth datasets and tasks
  (other code families, more downstream tasks, more corpora); see Section 4.
- Either paper, if it goes to CHIL 2027 or MLHC 2027, fits the research-initiative terms.

## 2b. Repositories

The code moves out of `synthetic_ehr` into PyHealth forks, so merging later is a pull
request and not a port.

Ruled 2026-11-22: one fork, two branches. `chufangao/PyHealth` carries branches
`prevalence-control` and `anyorder-step-budget`, with one local checkout per branch
(`~/github/PyHealth-calibration`, `~/github/PyHealth-anyorder`) so the two papers' sessions
never share a working tree.

Each paper has two stacked branches:

- `<name>`: only upstreamable files (`pyhealth/`, `tests/core/`, `docs/`, `examples/`). This is what the PR contains.
- `<name>-paper`: the branch above plus `papers/<name>/` holding the benchmark driver, table and figure scripts, `reproduce.sh`. Never sent upstream.

Both rebase on `sunlabuiuc/PyHealth:master`. The existing `chil26_evals2` branch and the
`ehr_syn_repro_ws/github_eval_pr/PyHealth` checkout are retired once the patches are
re-applied on the new branches; `longehr` is re-pointed at the new checkout by
`pip install -e`.

What remains in `synthetic_ehr`: `paper1/latex`, `paper2/latex`, reviews and responses,
`data/`, `results/`. No library code. The standalone `chufangao/ehr_calibration` repo is
superseded by the `prevalence-control-paper` branch and can be archived.

## 3. Cleanup

Tag `pre-cleanup-2026-11-22` first, so every tracked file stays recoverable. Untracked
outputs (`results/`, `data/`, `paper2/results/`) are gitignored and deletion is permanent,
so each line in the second table needs your yes.

### Tracked files (recoverable from git)

| Item | Action | Why |
|---|---|---|
| `old/paper2/` (923 files, already deleted on disk, uncommitted) | commit the deletion | old MDLM/FK workstream |
| `src/run_{tvae,timegan,tabsyn,ddpm,fflows,promptehr,halo}.py`, `_encoder.py`, `_seq_encoder.py`, matching `tests/test_*.py`, `tests/bench_nn.py`, `run.sh`, `run_parallel.sh`, empty `src/paper/` | delete after an import check | tabular benchmark era; neither paper trains them; `run.sh` calls a `seq` env that does not exist |
| `src/run_benchmark.py`, `src/eval.py`, `src/run_seqsyntab.py` | keep until PR B replaces the loaders, then delete | 21 + 2 + 1 paper1 scripts import them |
| `paper1/old/` (69 files: `main_*` snapshots, plan files, old figure scripts) | delete | superseded; git and memory hold the record |
| `paper2/old/`, `paper2/response/` drafts and build logs | delete, except `response/old_strong_baselines/` which moves to `paper2/archive/` | you ruled the strong baselines archived, not deleted |
| `paper1/scripts/jobs_*.jsonl`, `launch_*.sh`, `make_iclr_figs.py`; `paper2/code/{finish_*,launch_*,redo_*,pool_*,run_*}.sh` | delete those no reproduce path calls | one-off launchers |
| `paper1/images/` files no `main.tex` includes; `paper2/latex/example_main.tex`, `main.log` | delete after grepping `\includegraphics` | unused |
| `AGENTS.md`, `README.md`, `paper2/reproduce.sh` header | rewrite | `seq` env, 15-byte README, `paper2_old` paths |

### Untracked files (permanent)

| Item | Size | Proposal |
|---|---|---|
| `ehr_calibration/` (nested clone of `chufangao/ehr_calibration`, identical to `paper2/code`, one uncommitted change) | 448K | commit and push its change, then remove the local copy; superseded by the fork's paper branch (Section 2b) |
| `results/{tvae,timegan,tabsyn,ddpm,fflows,promptehr}` and their `results/eval/*` | about 300M | delete |
| `results/seqsyntab` | 2.1G | delete if the two paper1 references are dead code |
| `results/scratch_topk_cohorts` | 1.2G | delete if `topk_sensitivity.py` output is already tabulated |
| `results/medgan_pervisit`, `results/halo`, `results/anyorder`, `results/cohorts`, `results/eval/paper1_iclr` | 7.9G | keep (paper1 appendices and the review response read them) |
| `paper2/results/{logs,corgan_cnn,eval}` | 224M | delete (`eval` is the cite-only MDLM set) |
| `paper2/results/{halo,medgan,gpt2,promptehr,corgan,analysis,tables}` | 19G | keep |
| `data/{Libras,FingerMovements,Epilepsy,ArticularyWordRecognition,config0..3}` | 13M | delete (time-series and toy sets) |
| `data/_ml25m_ratings.csv` | 624M | delete if `data/movielens/` is the prepared copy |
| all `__pycache__/` | small | delete |

Resulting layout after the code has moved to the forks (Section 2b):
`paper1/{latex,images,tables}`, `paper2/{latex,results,archive}`, `data/`, `results/`, one
`README.md` that names the two papers, the two fork branches and the reproduce commands.
`paper1/{code,scripts,tools}` and `paper2/code` leave only after their fork branch
reproduces a stored result. Directory names `paper1` and `paper2`
stay, since scripts and both review responses cite those paths.

## 4. Next steps that answer the reviews

### paper2 (calibration)

| Reviewer point | Status | Next step | PyHealth help |
|---|---|---|---|
| 7L3i: rare codes in the right patients | frequent codes only | conditional prevalence P(b given a) and phi with a restricted to rare codes, all 15 cells | `fidelity.py` |
| 7L3i: one training run per generator | text only | 3 training seeds for the cheap generators (GPT-2, PromptEHR, MedGAN, CorGAN), report seed spread | none |
| 2pSG: temporal structure | measured; calibrated HALO has the wrong record shape | add visits-per-patient and codes-per-visit to the main table; test a per-visit prevalence target for HALO | `fidelity.py` |
| 2pSG: head versus tail tradeoff | not run | thresholded variant: calibrate only codes below a prevalence threshold | calibrator option |
| Pyks: ICU-only data | text only | one non-ICU corpus through an existing PyHealth dataset (candidates: Synthea already in `data/`, OMOP-format data) | datasets |
| 2pSG: other modalities | text only | procedure and prescription codes via `EHRGeneration` subclasses on MIMIC | task |
| fkTd: fine-tuning GPT-2 | scope argument; RLTF out (ruled 2026-10-08 and 2026-11-22) | none | none |
| Paper edits already promised | not in `main.tex` | balanced discriminator column, logistic-regression AUROC utility, CorGAN attribution, abstract wording, selection baselines with cost table, sampling sweep | none |

### paper1 (step budget)

| Reviewer point | Status | Next step | PyHealth help |
|---|---|---|---|
| All four: committed changes (i) to (vii) | protocol in `main.tex`; results c17 to c23 not yet in | held-out table and refit, clamped and spendable refits, per-corpus exponents by target, coverage-aware rule, timing table, "when four steps suffice" paragraph, wording fixes | none |
| 645r, 4y3Q: one downstream task | mortality only | readmission and length of stay at 1, 4, full steps | existing tasks |
| NAaf: procedures, medications, other code systems | not measured | step grid on MIMIC procedure and prescription code sets | `EHRGeneration` subclasses |
| 4y3Q, 645r: one architecture | HALO checkpoint only | block decoding on PyHealth GPT-2 or PromptEHR as a third architecture | generators |
| 3oUN: coverage ladder on one training seed | disclosed | two more training seeds on MIMIC-IV and eICU | none |
| 3oUN: subgroups | not run | co-occurrence recovery by age band and sex at 1, 4, full steps | none |
| 645r, 3oUN: independent hospital system outside critical care | none available | same corpus search as paper2's Pyks row; one answer serves both papers | datasets |

## 5. Order of work

1. Step 0, half a day: fetch upstream, diff its generators and `metrics/generative` against the fork, confirm no fidelity metrics exist upstream already.
2. Cleanup of tracked files (Section 3, first table), one commit. Untracked deletions after your yes per row.
3. Create the two fork branches and local checkouts (Section 2b).
3a. PR A, about two weeks with the baselines: port, tests, docs, example; then re-run one paper2 cell through the upstream API and confirm the stored metrics reproduce.
4. PR B, about two weeks: port, tests, docs, example; reproduce the MIMIC-III 1/2/4/8/full curve from a fresh checkpoint.
5. Switch both papers' reproduce paths to the merged API, delete the remaining `src/` files.
6. Reviewer-driven experiments from Section 4, in the order you pick.

## 6. Decisions I need from you

1. Venue: were the ML4H decisions accepts (camera-ready, promised edits first) or rejects (CHIL 2027 resubmission, experiments first)? This sets the order of steps 3 to 6.
2. PR B scope: code sets only in the first version (my recommendation), or numeric and categorical visit fields too?
3. Untracked deletions: yes or no per row of the second table in Section 3.
5. Which Section 4 experiments to run. I will not start any without your pick.

Ruled 2026-11-22: no RLTF anywhere in PR A; one fork with two branches. This also settles
Decision 4 (RLTF stays out of paper2).

## 7. Execution log

2026-11-22, after "go":

- Step 0 done. Upstream master (`4b888c3e`) holds the five generators plus `synthea.py` and
  `tardiff.py`; HALO was vectorised upstream (#1233). `metrics/generative` already has
  `compute_prevalence_metrics` (Pearson, R2, RMSE), so `fidelity.py` adds only what is
  missing: Jaccard, rare strata, tail mass, co-occurrence and phi, record shape.
- Fork checkouts created: `~/github/PyHealth-calibration` (branch `prevalence-control`) and
  `~/github/PyHealth-anyorder` (worktree, branch `anyorder-step-budget`), both on upstream
  master. The `logit_bias` patch applied cleanly by three-way merge and is committed locally
  on `prevalence-control` (`51be3eaf`); the 62 upstream generator and metric tests pass.
  Nothing pushed. `orjson` was added to the `longehr` env (new upstream dependency).
- Tracked cleanup committed; tag `pre-cleanup-2026-11-22` holds the prior state.
  Deviations from Section 3, all on the cautious side: `src/run_halo.py` kept (paper1
  `e22_external_sweep.py` imports it); `paper1/old/plan6.md` and `paper2/old/*.md` kept
  (they hold rulings); `paper2/response/` companion PDF, figures and tables kept, drafts
  removed; launcher scripts removed only where nothing cites them.
- Found, not caused by the cleanup: `paper1/tools/aggregate_seeds.py` imports
  `paper2/old/figures/stat_rigor.py`, which exists neither on disk nor anywhere in git
  history. `tests/test_seed_protocol.py::test_small_n_has_no_power_and_says_so` fails on it.
- Untracked deletions (`results/`, `data/`, `ehr_calibration/`): not touched, waiting on
  Decision 3.

2026-11-22, second pass (PR A port):

- `paper1/tools/aggregate_seeds.py` and its four tests removed on Andy's instruction
  (`update_paper_tables.py` still reads an existing `seed_summary.csv`, but nothing
  regenerates it now).
- PR A is written and committed locally on `prevalence-control` (2 commits on upstream
  `4b888c3e`), not pushed:
  `pyhealth/models/generators/prevalence/{base,logit_bias,selection}.py` (seven methods;
  `CodeThinning` lives in `selection.py`), `pyhealth/metrics/generative/fidelity.py`,
  `evaluate_synthetic_ehr(metrics="fidelity")` (not folded into `"all"`, to leave existing
  behaviour unchanged), two docs pages, `examples/prevalence_control_mimic3_gpt2.py`,
  `tests/core/test_prevalence_control.py` (26) and `test_generative_fidelity.py` (6).
  94 tests pass with the upstream generator and metric tests.
- Port checked against `paper2/code` on identical inputs (toy generator, 300 codes, same
  random stream): calibrator bias agrees to 2e-6 in all three sub-floor modes and two step
  schedules, CGM to 4e-7, static bias and importance weights exactly.
  One deliberate difference: with sub-floor handling on, measurable codes are floored at
  1/(2 n_cal) even when no code sits below the floor (the paper code skipped the floor in
  that case and jumped unseen codes to the clamp). Paper datasets always have a band.
- The example runs end to end on the bundled MIMIC-III demo (about 100 patients); its
  numbers there mean nothing.
- Not done yet: reproducing one stored paper2 cell (real MIMIC-III, saved checkpoint)
  through the new API; the `prevalence-control-paper` branch with the benchmark driver;
  push and PR.

2026-11-26:

- `prevalence-control` pushed to `chufangao/PyHealth` (no pull request opened). The twelve
  old fork branches were deleted from GitHub after a backup to
  `~/github/PyHealth-old-branches-2026-11-26.bundle`.
- PR B written and committed locally on `anyorder-step-budget` (1 commit on upstream
  `4b888c3e`, not pushed), code sets only:
  `pyhealth/models/generators/anyorder.py` (`AnyOrderEHR`, `generate(num_samples, steps=K)`),
  `pyhealth/metrics/generative/step_budget.py` (`visit_cooccurrence_score`,
  `read_step_budget`), docs page, `examples/anyorder_step_budget_mimic3.py`,
  `tests/core/test_anyorder.py` (22 tests). It is self-contained and does not depend on PR A.
- Differences from `paper1/code`: no numeric or categorical visit fields, no Bernoulli
  one-step head, no adaptive or confidence schedules, no block likelihood; plain AdamW
  (no one-cycle schedule, no mixed precision); every visit holds at least one code.
- Checks: on a synthetic corpus with planted within-visit dependence, one step scores 0.03
  and full decoding 0.995 against a real-versus-real ceiling of 0.998. Real MIMIC-III check
  (paper1's prepared data and split, paper-size model) writes to
  `results/pyhealth_anyorder_check/`.
- Real MIMIC-III check done (`results/pyhealth_anyorder_check/summary.json`, 8 min training,
  three generation seeds, one training seed, scored against the training split on the 200
  commonest codes): co-occurrence 0.451 / 0.865 / 0.931 / 0.944 / 0.947 at 1 / 2 / 4 / 8 /
  full steps; recovered share 0.83 at two steps and 0.97 at four; budget 3.65 steps
  (paper: 0.546 / 0.900 at four / 0.918 full, shares 0.80 and 0.95, budget 3.91).
  Prevalence Pearson is 0.991 at one step and 0.995 at full. Generation of 35,653 patients
  takes 10 s at one step, 19 s at four, 88 s at full.
