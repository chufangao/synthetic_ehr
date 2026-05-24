"""Smoke tests for run_tabsyn.run on numerical-only / categorical-only / mixed
scenarios. Uses tiny vae_n_iter / diff_n_iter and a minimal model so the full
suite runs in a few seconds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import synth_tabular
from run_tabsyn import run


_SCENARIOS = [
    ("numerical_only", 3, 0),
    ("categorical_only", 0, 3),
    ("mixed", 2, 2),
]


@pytest.mark.parametrize("label,n_num,n_cat", _SCENARIOS, ids=[s[0] for s in _SCENARIOS])
def test_run_tabsyn(label, n_num, n_cat, device_arg):
    df, num_cols, cat_cols = synth_tabular(n=120, n_num=n_num, n_cat=n_cat, cat_k=4)
    out = run(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        vae_n_iter=3,
        diff_n_iter=3,
        batch_size=32,
        num_layers=1,
        d_token=4,
        n_head=1,
        factor=2,
        dim_t=16,
        num_steps=4,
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
