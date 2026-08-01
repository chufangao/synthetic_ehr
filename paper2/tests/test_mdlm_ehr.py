"""Smoke tests for paper2.code.run_mdlm_ehr.run.

Smaller hyperparameters than tests/test_halo.py — MDLM has a much larger
per-step compute footprint (bidirectional + 64 sample steps) so we run a
single tiny scenario per variant.

Two scenarios:
  * baseline (`freq_alpha=0.0`) — plain LogLinearNoise schedule.
  * freqmask (`freq_alpha=0.5`) — Kallini §3 frequency-informed noise.
Both must produce a well-formed long-form DataFrame with the same columns
as the input and the expected sequence count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import synth_sequential_multihot
from run_mdlm_ehr import run


_TINY_KW = dict(
    n_iter=2,
    batch_size=4,
    max_visits=3,
    max_codes_per_visit=4,
    n_layer=1,
    n_head=1,
    n_embd=16,
    K_bins=4,
    n_sample_steps=8,
)


@pytest.mark.parametrize(
    "label,freq_alpha",
    [("baseline", 0.0), ("freqmask_a05", 0.5)],
)
def test_run_mdlm_ehr(label, freq_alpha, device_arg):
    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = synth_sequential_multihot(
        n_seqs=4,
        seq_len=4,
        n_num=2,
        n_cat=1,
        cat_k=3,
        multi_vocab_size=6,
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
        freq_alpha=freq_alpha,
        device=device_arg,
        random_state=0,
        **_TINY_KW,
    )

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) > 0
    assert out[seq_key].nunique() == 4

    # Numeric cols must be finite float; cat cols must respect the source vocab.
    for c in num_cols:
        assert pd.api.types.is_numeric_dtype(out[c])
        assert np.isfinite(out[c].astype(float)).all()
    for c in cat_cols:
        assert set(out[c].unique()).issubset(set(df[c].unique()))

    # Multi-hot codes must come from the source vocab (allowing the
    # empty-cell fallback for sequences the model collapsed to length 1).
    multi_col = multicat_cols[0]
    src_vocab = set()
    for cell in df[multi_col]:
        for v in cell:
            src_vocab.add(v)
    for cell in out[multi_col]:
        assert isinstance(cell, (list, tuple, np.ndarray))
        for v in cell:
            assert v in src_vocab


def test_freqmask_weights_pin_structural():
    """The freq-mask schedule must pin structural tokens (PAD / MASK / BOS /
    EOS / VISIT / /VISIT) to weight 1 so the schedule degenerates to
    LogLinear on those positions. Direct unit test on build_freq_weights —
    the integration test above only exercises the full run()."""
    from _freq_noise import build_freq_weights

    counts = np.array([10, 0, 5, 5, 8, 8, 1000, 1, 1, 1], dtype=np.int64)
    # Pretend slots 0..5 are structural (PAD / MASK / BOS / EOS / VISIT / /VISIT).
    w = build_freq_weights(counts, alpha=0.5, w_max=20.0, structural_idx=list(range(6)))
    assert w.shape == (10,)
    assert np.allclose(w[:6], 1.0)
    # Rare data-tokens (count=1) should get a higher weight than the
    # common one (count=1000).
    assert w[7] > w[6]
    assert w[8] > w[6]
    # Cap holds.
    assert (w <= 20.0 + 1e-6).all()
