# Agent conventions

All commands in this project must run inside the `seq` conda environment.

## Running tests

```bash
conda run -n seq pytest tests/
```

Single file:

```bash
conda run -n seq pytest tests/test_tvae.py -v
```

Interactive shell:

```bash
conda activate seq
pytest tests/
```

Tests are smoke tests at small `n_iter`. The `device_arg` fixture auto-detects CUDA and falls back to CPU.

## Running the training scripts

Each `run_*.py` exposes a `run(df, num_cols, cat_cols, ...)` entry point. Import and call it from inside the `seq` env — do not invoke `python run_X.py` directly; these files have no `__main__` guard.
