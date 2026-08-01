# Agent conventions

All commands in this project must run inside the `longehr` conda environment.

## Running tests

```bash
conda run -n longehr pytest tests/
```

Single file:

```bash
conda run -n seq longehr tests/test_tvae.py -v
```

Interactive shell:

```bash
conda activate longehr
pytest tests/
```

Tests are smoke tests at small `n_iter`. The `device_arg` fixture auto-detects CUDA and falls back to CPU.

## Layout

All library modules live in `src/` (encoders, `run_*.py` model scripts, `eval.py`, `run_benchmark.py`). Tests in `tests/` import them as `from run_X import run` — `tests/conftest.py` puts `src/` on `sys.path`.

## Running the training scripts

Each `src/run_*.py` exposes a `run(df, num_cols, cat_cols, ...)` entry point. Import and call it from inside the `seq` env — do not invoke `python src/run_X.py` directly; these files have no `__main__` guard.
