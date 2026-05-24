"""Smoke tests for run_tvae.run on numerical-only / categorical-only / mixed
scenarios. Uses tiny n_iter so the full suite runs in a few seconds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import synth_tabular
from run_tvae import run


_SCENARIOS = [
    ("numerical_only", 3, 0),
    ("categorical_only", 0, 3),
    ("mixed", 2, 2),
]


@pytest.mark.parametrize("label,n_num,n_cat", _SCENARIOS, ids=[s[0] for s in _SCENARIOS])
def test_run_tvae(label, n_num, n_cat, device_arg):
    df, num_cols, cat_cols = synth_tabular(n=120, n_num=n_num, n_cat=n_cat, cat_k=4)
    out = run(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        n_iter=5,
        batch_size=32,
        n_units_embedding=16,
        encoder_n_units_hidden=32,
        decoder_n_units_hidden=32,
        encoder_n_layers_hidden=2,
        decoder_n_layers_hidden=2,
        encoder_max_clusters=3,
        device=device_arg,
        random_state=0,
    )

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) == len(df)
    for c in cat_cols:
        assert set(out[c].unique()).issubset(set(df[c].unique()))
    for c in num_cols:
        assert pd.api.types.is_numeric_dtype(out[c])
        assert np.isfinite(out[c].astype(float)).all()
