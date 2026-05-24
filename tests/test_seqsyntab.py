"""Smoke tests for run_seqsyntab.run. Matrix covers both seq_latent values,
numerical-only / categorical-only / mixed / multi-hot (MIMIC-3-style) data,
with FFT and InfoNCE contrastive loss always enabled. Tiny hyperparameters
keep the full suite under ~90s on CPU."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import synth_sequential, synth_sequential_multihot
from run_seqsyntab import run


_BASE_SCENARIOS = [
    ("single_seq_mixed", 1, 2, 2),
    ("multi_seq_numerical", 4, 2, 0),
    ("multi_seq_categorical", 4, 0, 2),
    ("multi_seq_mixed", 4, 2, 2),
]

_SCENARIOS = [
    (f"{label}__seq_latent={sl}", n, nn, nc, sl)
    for (label, n, nn, nc) in _BASE_SCENARIOS
    for sl in (True, False)
]


@pytest.mark.parametrize(
    "label,n_seqs,n_num,n_cat,seq_latent",
    _SCENARIOS,
    ids=[s[0] for s in _SCENARIOS],
)
def test_run_seqsyntab(label, n_seqs, n_num, n_cat, seq_latent, device_arg):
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
        vae_n_iter=2,
        diff_n_iter=2,
        batch_size=4,
        num_layers=1,
        d_token=4,
        d_model=16,
        d_embed=4,
        n_head=1,
        seq_latent=seq_latent,
        use_fft=True,
        use_contrastive=True,
        diff_d_model=16,
        diff_n_head=2,
        diff_num_layers=1,
        dim_t=16,
        num_steps=4,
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


@pytest.mark.parametrize("seq_latent", [True, False], ids=["seq_latent=True", "seq_latent=False"])
def test_run_seqsyntab_multihot(seq_latent, device_arg):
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
        vae_n_iter=2,
        diff_n_iter=2,
        batch_size=4,
        num_layers=1,
        d_token=4,
        d_model=16,
        d_embed=4,
        n_head=1,
        seq_latent=seq_latent,
        use_fft=True,
        use_contrastive=True,
        diff_d_model=16,
        diff_n_head=2,
        diff_num_layers=1,
        dim_t=16,
        num_steps=4,
        device=device_arg,
        random_state=0,
    )

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) > 0
    assert out[seq_key].nunique() == 4

    # Regular cat column still behaves
    for c in cat_cols:
        assert set(out[c].unique()).issubset(set(df[c].unique()))

    # Numerical columns finite
    for c in num_cols:
        assert pd.api.types.is_numeric_dtype(out[c])
        assert np.isfinite(out[c].astype(float)).all()

    # Multi-hot column: every cell is list-like, every element in the vocab
    multi_col = multicat_cols[0]
    seen_vocab = set()
    for cell in df[multi_col]:
        for v in cell:
            seen_vocab.add(v)
    for cell in out[multi_col]:
        assert isinstance(cell, (list, tuple, np.ndarray))
        for v in cell:
            assert v in seen_vocab


# Flow-matching coverage: exercise the new diff_method='fm' path on both
# diffusion code paths (T_lat>1 → _DiTContainer, T_lat==1 → _MLPDiffusion)
# without re-running the full EDM scenario matrix.

@pytest.mark.parametrize(
    "seq_latent",
    [True, False],
    ids=["seq_latent=True", "seq_latent=False"],
)
def test_run_seqsyntab_fm(seq_latent, device_arg):
    df, num_cols, cat_cols, seq_key, seq_idx = synth_sequential(
        n_seqs=4,
        seq_len=10,
        n_num=2,
        n_cat=2,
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
        diff_method="fm",
        n_sequences=4,
        vae_n_iter=2,
        diff_n_iter=2,
        batch_size=4,
        num_layers=1,
        d_token=4,
        d_model=16,
        d_embed=4,
        n_head=1,
        seq_latent=seq_latent,
        use_fft=True,
        use_contrastive=True,
        diff_d_model=16,
        diff_n_head=2,
        diff_num_layers=1,
        dim_t=16,
        num_steps=4,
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


@pytest.mark.parametrize(
    "seq_latent",
    [True, False],
    ids=["seq_latent=True", "seq_latent=False"],
)
def test_run_seqsyntab_fm_multihot(seq_latent, device_arg):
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
        diff_method="fm",
        n_sequences=4,
        vae_n_iter=2,
        diff_n_iter=2,
        batch_size=4,
        num_layers=1,
        d_token=4,
        d_model=16,
        d_embed=4,
        n_head=1,
        seq_latent=seq_latent,
        use_fft=True,
        use_contrastive=True,
        diff_d_model=16,
        diff_n_head=2,
        diff_num_layers=1,
        dim_t=16,
        num_steps=4,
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


def test_run_seqsyntab_bad_diff_method(device_arg):
    df, num_cols, cat_cols, seq_key, seq_idx = synth_sequential(
        n_seqs=2,
        seq_len=8,
        n_num=1,
        n_cat=1,
        cat_k=2,
        seed=0,
        jitter_length=False,
    )
    with pytest.raises(ValueError, match="diff_method"):
        run(
            df,
            num_cols=num_cols,
            cat_cols=cat_cols,
            sequence_key=seq_key,
            sequence_index=seq_idx,
            diff_method="bogus",
            vae_n_iter=1,
            diff_n_iter=1,
            batch_size=2,
            num_layers=1,
            d_token=4,
            d_model=8,
            d_embed=4,
            n_head=1,
            diff_d_model=8,
            diff_n_head=2,
            diff_num_layers=1,
            dim_t=8,
            num_steps=2,
            device=device_arg,
            random_state=0,
        )
