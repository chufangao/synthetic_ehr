"""Shared pytest fixtures. Synthetic data generators — all tests are smoke
tests at small `n_iter`, so the data just needs to have the right structure."""

from __future__ import annotations

import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest

# Make src/ importable so tests can `from run_X import run`.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
_SRC = os.path.join(_PROJECT_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

torch = pytest.importorskip("torch")


@pytest.fixture(scope="session")
def device_arg() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _make_numeric_cols(n: int, k: int, rng: np.random.Generator) -> pd.DataFrame:
    data = {}
    for i in range(k):
        mean = rng.normal(0, 2)
        scale = abs(rng.normal(1, 0.5)) + 0.5
        data[f"num_{i}"] = rng.normal(mean, scale, size=n).astype(float)
    return pd.DataFrame(data)


def _make_cat_cols(
    n: int, k: int, cat_k: int, rng: np.random.Generator
) -> pd.DataFrame:
    data = {}
    for i in range(k):
        cats = [f"cat{i}_{j}" for j in range(cat_k)]
        data[f"cat_{i}"] = rng.choice(cats, size=n, replace=True)
    return pd.DataFrame(data)


def synth_tabular(
    n: int = 300, n_num: int = 2, n_cat: int = 2, cat_k: int = 4, seed: int = 0
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    rng = np.random.default_rng(seed)
    df_num = _make_numeric_cols(n, n_num, rng) if n_num > 0 else pd.DataFrame(index=range(n))
    df_cat = _make_cat_cols(n, n_cat, cat_k, rng) if n_cat > 0 else pd.DataFrame(index=range(n))
    df = pd.concat([df_num, df_cat], axis=1)
    if n_num == 0 and n_cat == 0:
        raise ValueError("at least one of n_num / n_cat must be > 0")
    num_cols = [c for c in df.columns if c.startswith("num_")]
    cat_cols = [c for c in df.columns if c.startswith("cat_")]
    return df, num_cols, cat_cols


def synth_sequential(
    n_seqs: int = 8,
    seq_len: int = 12,
    n_num: int = 2,
    n_cat: int = 1,
    cat_k: int = 3,
    seed: int = 0,
    jitter_length: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str], str, str]:
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(n_seqs):
        L = seq_len
        if jitter_length and n_seqs > 1:
            L = max(4, seq_len + int(rng.integers(-2, 3)))
        sub_num = _make_numeric_cols(L, n_num, rng) if n_num > 0 else pd.DataFrame(index=range(L))
        sub_cat = _make_cat_cols(L, n_cat, cat_k, rng) if n_cat > 0 else pd.DataFrame(index=range(L))
        sub = pd.concat([sub_num, sub_cat], axis=1).reset_index(drop=True)
        sub["sid"] = sid
        sub["t"] = np.arange(L, dtype=float)
        rows.append(sub)
    df = pd.concat(rows, axis=0, ignore_index=True)
    num_cols = [c for c in df.columns if c.startswith("num_")]
    cat_cols = [c for c in df.columns if c.startswith("cat_")]
    # Reorder columns so feature columns come first, sequence_key/index last —
    # matches the real-world convention and is not the same as the groupby order.
    df = df[num_cols + cat_cols + ["sid", "t"]]
    return df, num_cols, cat_cols, "sid", "t"


def synth_sequential_multihot(
    n_seqs: int = 4,
    seq_len: int = 10,
    n_num: int = 2,
    n_cat: int = 1,
    cat_k: int = 3,
    multi_vocab_size: int = 5,
    max_active: int = 3,
    seed: int = 0,
    jitter_length: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str], List[str], str, str]:
    """Sequential synthetic data with one list-valued multi-hot column (MIMIC-3 style).

    Each row's ``multi_0`` cell is a Python list of 0..max_active distinct
    integer codes drawn from ``range(multi_vocab_size)``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(n_seqs):
        L = seq_len
        if jitter_length and n_seqs > 1:
            L = max(4, seq_len + int(rng.integers(-2, 3)))
        sub_num = _make_numeric_cols(L, n_num, rng) if n_num > 0 else pd.DataFrame(index=range(L))
        sub_cat = _make_cat_cols(L, n_cat, cat_k, rng) if n_cat > 0 else pd.DataFrame(index=range(L))
        multi_cells = []
        for _ in range(L):
            k = int(rng.integers(1, max_active + 1))
            picks = rng.choice(multi_vocab_size, size=k, replace=False)
            multi_cells.append(sorted(int(x) for x in picks))
        sub_multi = pd.DataFrame({"multi_0": multi_cells})
        sub = pd.concat([sub_num, sub_cat, sub_multi], axis=1).reset_index(drop=True)
        sub["sid"] = sid
        sub["t"] = np.arange(L, dtype=float)
        rows.append(sub)
    df = pd.concat(rows, axis=0, ignore_index=True)
    num_cols = [c for c in df.columns if c.startswith("num_")]
    cat_cols = [c for c in df.columns if c.startswith("cat_")]
    multicat_cols = [c for c in df.columns if c.startswith("multi_")]
    df = df[num_cols + cat_cols + multicat_cols + ["sid", "t"]]
    return df, num_cols, cat_cols, multicat_cols, "sid", "t"
