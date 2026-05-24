"""Smoke tests for run_promptehr.run. Matrix mirrors test_halo.py: numerical /
categorical / mixed / multi-hot scenarios, single- and multi-sequence. Tiny
hyperparameters keep the suite under ~120s on CPU."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import synth_sequential, synth_sequential_multihot
from run_promptehr import run


_SCENARIOS = [
    ("single_seq_mixed",      1, 2, 2),
    ("multi_seq_numerical",   4, 2, 0),
    ("multi_seq_categorical", 4, 0, 2),
    ("multi_seq_mixed",       4, 2, 2),
]


@pytest.mark.parametrize(
    "label,n_seqs,n_num,n_cat",
    _SCENARIOS,
    ids=[s[0] for s in _SCENARIOS],
)
def test_run_promptehr(label, n_seqs, n_num, n_cat, device_arg):
    df, num_cols, cat_cols, seq_key, seq_idx = synth_sequential(
        n_seqs=n_seqs,
        seq_len=10,
        n_num=n_num,
        n_cat=n_cat,
        cat_k=3,
        seed=0,
        jitter_length=False,
    )
    out = run(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        sequence_key=seq_key,
        sequence_index=seq_idx,
        n_iter=2,
        batch_size=4,
        n_layer=1,
        n_head=1,
        n_embd=16,
        K_bins=4,
        use_amp=False,
        device=device_arg,
        random_state=0,
    )

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) > 0
    for c in cat_cols:
        assert set(out[c].unique()).issubset(set(df[c].unique()))
    for c in num_cols:
        assert pd.api.types.is_numeric_dtype(out[c])
        assert np.isfinite(out[c].astype(float)).all()
    assert out[seq_key].nunique() == n_seqs


def test_run_promptehr_multihot(device_arg):
    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = synth_sequential_multihot(
        n_seqs=4,
        seq_len=10,
        n_num=2,
        n_cat=1,
        cat_k=3,
        multi_vocab_size=5,
        max_active=3,
        seed=0,
        jitter_length=False,
    )
    out = run(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        sequence_key=seq_key,
        sequence_index=seq_idx,
        multicat_cols=multicat_cols,
        n_iter=2,
        batch_size=4,
        n_layer=1,
        n_head=1,
        n_embd=16,
        K_bins=4,
        use_amp=False,
        device=device_arg,
        random_state=0,
    )

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) > 0
    assert out[seq_key].nunique() == 4

    for c in cat_cols:
        assert set(out[c].unique()).issubset(set(df[c].unique()))

    for c in num_cols:
        assert pd.api.types.is_numeric_dtype(out[c])
        assert np.isfinite(out[c].astype(float)).all()

    multi_col = multicat_cols[0]
    seen_vocab = set()
    for cell in df[multi_col]:
        for v in cell:
            seen_vocab.add(v)
    for cell in out[multi_col]:
        assert isinstance(cell, (list, tuple, np.ndarray))
        for v in cell:
            assert v in seen_vocab
