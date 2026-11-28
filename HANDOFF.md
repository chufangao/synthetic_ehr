# Handoff: two synthetic-EHR papers

Written 2026-11-28.

## Summary

| | Paper A: prevalence calibration | Paper B: decoding-step budget |
|---|---|---|
| Claim | A per-code constant added to the logits, tuned in five sampling rounds, fixes rare-code frequencies with no retraining, on five generators. | One any-order checkpoint can emit a visit in any number of steps; about four recover 95% of within-visit co-occurrence on common codes. |
| Paper | `paper2/latex/main.tex` | `paper1/latex/main.tex` |
| Reviews, rebuttal | `paper2/ml4h_reviews.txt`, `paper2/response_ml4h_reviews.md` | `paper1/ml4h_reviews.md`, `paper1/response_ml4h_reviews.md` |
| Code | `chufangao/PyHealth`, branch `prevalence-control` | `chufangao/PyHealth`, branch `anyorder-step-budget` |
| Old paper code | `paper2/code/` | `paper1/code/`, `paper1/scripts/`, `paper1/tools/` |
| ML4H 2026 ratings | 1, 3, 4, 4 | 3, 4, 4, 4 |

Both branches have tests, docs and an example, and sit on upstream PyHealth master. No pull
request is open. `data/` and `results/` are on Andy's server only; MIMIC and eICU need your
own PhysioNet credentialing. Target venues: CHIL 2027 (about February) or MLHC 2027 (about
May).

## Todos, paper A (calibration)

Write into the paper (numbers exist in `paper2/results/analysis/`):

- [ ] Importance-resampling and rejection-sampling baselines with the cost table
- [ ] Balanced discriminator (balanced accuracy, AUROC, F1); drop the old imbalanced numbers
- [ ] Co-occurrence metrics: phi correlation, log-odds error, conditional prevalence
- [ ] Utility as AUROC from logistic regression
- [ ] Bernoulli-only GAN rows; credit CorGAN's gain to the sampler switch
- [ ] GPT-2 sampling sweep and generator training table
- [ ] Visits per patient and codes per visit
- [ ] Narrower abstract; related work on RareSyn and Lin et al.; non-ICU discussion

Run:

- [ ] Co-occurrence conditioned on rare codes, against the full training cohort
- [ ] Tail-only calibration (`LogitBiasCalibrator(exclude_codes=...)`)
- [ ] Three training seeds for MedGAN, CorGAN, GPT-2 on MIMIC-III and eICU
- [ ] Joint diagnosis and procedure codes on MIMIC-III
- [ ] Fine-tuning baseline on GPT-2 (promised in the rebuttal; confirm with Andy first)

Code:

- [ ] Reproduce one stored cell through the new API (GPT-2, MIMIC-III:
      `paper2/results/gpt2/mimic/calib__s0/`)
- [ ] Open the pull request once Andy approves

## Todos, paper B (step budget)

Write into the paper (numbers exist in `results/eval/paper1_iclr/c16_*` to `c23_*`):

- [ ] Budgets clamped to the feasible range, and the refit on spendable bands
- [ ] Held-out reference table and refit
- [ ] Per-corpus exponents at the 90, 95 and 99 percent targets
- [ ] Rule in visit length and number of scored codes
- [ ] Wall-clock table; runtime and mortality AUROC in the main results table
- [ ] Cohort-size sensitivity
- [ ] Frame the budget as model-relative and metric-specific; "rule", never "law"
- [ ] Fix the "conditionally independent" sentence
- [ ] Shorter model section; a paragraph on when four steps do and do not suffice

Run (asked for by reviewers, not promised):

- [ ] Readmission and length of stay at 1, 4 and full steps
- [ ] Procedure and prescription code sets
- [ ] Block decoding on a third architecture (PyHealth GPT-2 or PromptEHR)
- [ ] Two more training seeds on MIMIC-IV and eICU
- [ ] Co-occurrence by age band and sex

Code:

- [ ] Explain why the port scores differ from the paper code (0.451 against 0.546 at one
      step on MIMIC-III; budget 3.65 against 3.91)
- [ ] Open the pull request once Andy approves

## Both papers

- [ ] Add one non-ICU corpus (MOVER, All of Us or OMOP data). Reviewers of both papers
      asked for it.
