"""Smoke tests for run_fflows.run.

Covers the 3 column mixes × 2 sequence-key variants (single constant-key vs
multi-sequence), matching the parametrization requested in the plan."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import synth_sequential
from run_fflows import run


_MIXES = [
    ("numerical_only", 2, 0),
    ("categorical_only", 0, 2),
    ("mixed", 2, 1),
]
_SEQ_VARIANTS = [("single_seq", 1), ("multi_seq", 6)]


@pytest.mark.parametrize(
    "mix_label,n_num,n_cat", _MIXES, ids=[m[0] for m in _MIXES]
)
@pytest.mark.parametrize(
    "seq_label,n_seqs", _SEQ_VARIANTS, ids=[s[0] for s in _SEQ_VARIANTS]
)
def test_run_fflows(
    mix_label, n_num, n_cat, seq_label, n_seqs, device_arg
):
    df, num_cols, cat_cols, sid, idx = synth_sequential(
        n_seqs=n_seqs,
        seq_len=8,
        n_num=n_num,
        n_cat=n_cat,
        cat_k=3,
        jitter_length=False,
    )
    out = run(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        sequence_key=sid,
        sequence_index=idx,
        n_iter=10,
        batch_size=8,
        max_seq_len=8,
        n_units_hidden=16,
        n_flows=3,
        encoder_max_clusters=3,
        device=device_arg,
        random_state=0,
    )

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert sid in out.columns and idx in out.columns
    assert out[sid].nunique() >= 1
    for c in cat_cols:
        assert set(out[c].unique()).issubset(set(df[c].unique()))
    for c in num_cols:
        assert pd.api.types.is_numeric_dtype(out[c])
        assert np.isfinite(out[c].astype(float)).all()
