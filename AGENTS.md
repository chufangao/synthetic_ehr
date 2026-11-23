# Agent conventions

All commands in this project run inside the `longehr` conda environment
(`conda run -n longehr ...`). There is no `seq` environment.

## Layout

- `paper1/`: step-budget paper ("How Many Decoding Steps Do Diagnosis Codes Need?").
  Model and sampler in `paper1/code/`, analyses in `paper1/scripts/` and `paper1/tools/`,
  LaTeX in `paper1/latex/`.
- `paper2/`: prevalence-calibration paper. Benchmark and analysis in `paper2/code/`,
  LaTeX in `paper2/latex/`, outputs in `paper2/results/`, withdrawn material in
  `paper2/archive/`.
- `src/`: shared loaders and metrics the paper1 scripts still import
  (`run_benchmark.py`, `eval.py`, `run_halo.py`, `run_seqsyntab.py`). `tests/` covers them.
- `data/`, `results/`: gitignored inputs and outputs.

Library code is moving to two branches of the PyHealth fork (`prevalence-control`,
`anyorder-step-budget`); see `plan_pyhealth_contributions.md`.

## Tests

```bash
conda run -n longehr pytest tests/
conda run -n longehr pytest paper1/code/tests/
```
