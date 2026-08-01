"""Smoke tests for run_seqsyntab.run. Matrix covers both seq_latent values,
numerical-only / categorical-only / mixed / multi-hot (MIMIC-3-style) data,
with FFT and InfoNCE contrastive loss always enabled. Tiny hyperparameters
keep the full suite under ~90s on CPU."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import torch

from conftest import synth_sequential, synth_sequential_multihot
from run_seqsyntab import (
    _MULTIHOT_POS_WEIGHT_SCHEMES,
    _compute_vae_loss,
    _decode_multihot,
    _multihot_pos_weight,
    _visit_code_count_pool,
    run,
)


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


# Multi-hot decoding rules (paper1 R4). The legacy "threshold" rule is the
# default and must stay bit-for-bit `sigmoid > 0.5`; "topk_matched" is the
# competence fix for the factorized head on high-cardinality vocabularies.

def test_decode_multihot_rules():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 40) * 2.0

    thr = _decode_multihot(logits, "threshold")
    assert torch.equal(thr, torch.sigmoid(logits) > 0.5)

    pool = torch.tensor([1, 4, 7])
    hard = _decode_multihot(logits, "topk_matched", pool, temperature=0.0)
    counts = hard.sum(-1).flatten()
    assert set(counts.tolist()).issubset({1, 4, 7})
    # temperature=0 is an exact top-k of the logits
    k = int(hard[0, 0].sum())
    assert set(logits[0, 0].topk(k).indices.tolist()) == set(
        torch.nonzero(hard[0, 0]).flatten().tolist()
    )

    soft = _decode_multihot(logits, "topk_matched", pool, temperature=0.5)
    assert set(soft.sum(-1).flatten().tolist()).issubset({1, 4, 7})

    bern = _decode_multihot(logits, "bernoulli")
    assert bern.shape == logits.shape and bern.dtype == torch.bool

    with pytest.raises(ValueError, match="multihot_decode"):
        _decode_multihot(logits, "bogus")
    with pytest.raises(ValueError, match="code-count pool"):
        _decode_multihot(logits, "topk_matched", None)


def test_visit_code_count_pool_dedups_and_drops_empty():
    df = pd.DataFrame({"codes": [["a", "b", "b"], [], ["a", "z"], ["c"]]})
    pool = _visit_code_count_pool(df, ["codes"], {"a": 0, "b": 1, "c": 2})
    # row0 -> {a,b} = 2; row1 empty -> dropped; row2 -> {a} = 1 ("z" out of
    # vocab); row3 -> {c} = 1
    assert sorted(pool.tolist()) == [1, 1, 2]


@pytest.mark.parametrize("mode", ["bernoulli", "topk_matched"])
def test_run_seqsyntab_multihot_decode_modes(mode, device_arg):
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
        use_fft=True,
        use_contrastive=True,
        diff_d_model=16,
        diff_n_head=2,
        diff_num_layers=1,
        dim_t=16,
        num_steps=4,
        device=device_arg,
        random_state=0,
        multihot_decode=mode,
    )
    multi_col = multicat_cols[0]
    seen_vocab = {v for cell in df[multi_col] for v in cell}
    for cell in out[multi_col]:
        assert isinstance(cell, (list, tuple, np.ndarray))
        for v in cell:
            assert v in seen_vocab
    if mode == "topk_matched":
        # count-matched decoding never emits an empty visit
        assert all(len(cell) > 0 for cell in out[multi_col])


def test_run_seqsyntab_bad_multihot_decode(device_arg):
    df, num_cols, cat_cols, seq_key, seq_idx = synth_sequential(
        n_seqs=2,
        seq_len=8,
        n_num=1,
        n_cat=1,
        cat_k=2,
        seed=0,
        jitter_length=False,
    )
    with pytest.raises(ValueError, match="multihot_decode"):
        run(
            df,
            num_cols=num_cols,
            cat_cols=cat_cols,
            sequence_key=seq_key,
            sequence_index=seq_idx,
            multihot_decode="bogus",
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


# ---------------------------------------------------------------------------
# Calibrated multi-hot objective (paper1 R4, second fix).
#
# `multihot_decode="topk_matched"` rescues the factorized head by injecting the
# training per-visit code-count distribution at sampling time. These tests cover
# the alternative that injects nothing: `multihot_loss="bce_posweight"`, whose
# population optimum is the true probability shifted by exactly log(pos_weight)
# in logit space, so subtracting that constant at decode time makes plain
# Bernoulli decoding correct.
# ---------------------------------------------------------------------------

def test_multihot_pos_weight_counts_real_cells_only():
    # 2 sequences x 3 timesteps, f_multi=3. lens=[3, 1] so sequence 1's rows
    # 1 and 2 are padding (which replicates the last real row) and must NOT be
    # counted — that is what makes the weight a per-visit statistic.
    X = torch.tensor([
        [[0, 1, -1], [2, -1, -1], [1, 1, -1]],   # {0,1}, {2}, {1} (dup deduped)
        [[0, 3, -1], [0, 3, -1], [0, 3, -1]],    # only row 0 is real -> {0,3}
    ])
    pw, off, st = _multihot_pos_weight(X, [3, 1], 4, scheme="global")
    assert st["n_real_cells"] == 4
    # positives: code0 in 2 cells, code1 in 2, code2 in 1, code3 in 1 => 6
    assert st["n_pos_total"] == 6.0
    # w = N_neg / N_pos = (4*4 - 6) / 6
    assert pw.shape == torch.Size([])
    assert pw.item() == pytest.approx(10.0 / 6.0)
    assert off.item() == pytest.approx(np.log(10.0 / 6.0))


@pytest.mark.parametrize("scheme", list(_MULTIHOT_POS_WEIGHT_SCHEMES))
def test_multihot_pos_weight_schemes(scheme):
    X = torch.tensor([[[0, 1, -1], [2, -1, -1]], [[1, 1, -1], [0, 2, -1]]])
    lens = [2, 1]
    pw, off, st = _multihot_pos_weight(X, lens, 4, scheme=scheme)
    assert torch.isfinite(pw).all() and torch.isfinite(off).all()
    assert (pw >= 1.0).all(), "pos_weight must never down-weight positives"
    assert torch.allclose(off, torch.log(pw))
    if scheme == "per_code_capped":
        assert pw.shape == torch.Size([4])          # one weight per code
        # capped at the global ratio by default, so no code is boosted harder
        # than under "global"
        assert float(pw.max()) <= st["w_global"] + 1e-6
    else:
        assert pw.shape == torch.Size([])           # a single scalar
    if scheme == "none":
        assert pw.item() == 1.0 and off.item() == 0.0
    if scheme == "sqrt_global":
        assert pw.item() == pytest.approx(np.sqrt(st["w_global"]))


def test_multihot_pos_weight_unobserved_code_pinned_to_cap():
    # code 3 never appears on a real row: it must not produce inf/nan.
    X = torch.tensor([[[0, -1], [1, -1]], [[2, -1], [0, -1]]])
    pw, off, st = _multihot_pos_weight(X, [2, 2], 4, scheme="per_code_capped")
    assert st["n_codes_unobserved"] == 1
    assert torch.isfinite(pw).all()
    assert float(pw[3]) == pytest.approx(max(st["w_global"], 1.0))


def test_multihot_pos_weight_cap_and_bad_scheme():
    X = torch.tensor([[[0, -1], [1, -1]]])
    pw, _, _ = _multihot_pos_weight(X, [2], 8, scheme="global", cap=2.0)
    assert pw.item() == pytest.approx(2.0)
    with pytest.raises(ValueError, match="multihot_pos_weight"):
        _multihot_pos_weight(X, [2], 8, scheme="bogus")


def test_bce_posweight_optimum_is_debiased_by_log_pos_weight():
    """The load-bearing property: argmin of the pos-weighted BCE is
    logit(q) + log(w), so subtracting log(w) recovers the true rate.

    Optimises free per-code logits through the REAL `_compute_vae_loss`
    multi-hot branch (so the masking/reduction code is under test too) against
    targets drawn at known rates, then checks `_decode_multihot`'s
    `logit_offset` inverts the tilt. Focal loss cannot pass this test at any
    fixed offset — that is the whole point of the new objective.
    """
    torch.manual_seed(0)
    V, N = 5, 20000
    q = torch.tensor([0.40, 0.15, 0.05, 0.01, 0.002])
    draws = (torch.rand(N, V) < q).float()                     # (N, V)
    q_hat = draws.mean(0)                                      # empirical rates

    # dense draws -> the -1-padded active-index format run() feeds the loss
    f_multi = int(draws.sum(-1).max().item())
    x_multi = torch.full((1, N, f_multi), -1, dtype=torch.long)
    for i in range(N):
        act = torch.nonzero(draws[i]).flatten()
        x_multi[0, i, : act.numel()] = act

    pw, off, _ = _multihot_pos_weight(x_multi, [N], V, scheme="global")

    x_cat = torch.zeros(1, N, 2, dtype=torch.long)             # col 0 = END = 0
    x_num = torch.zeros(1, N, 0)
    z = torch.zeros(V, requires_grad=True)
    end_logits = torch.zeros(1, N, 2)
    opt = torch.optim.Adam([z], lr=0.15)
    for _ in range(1500):
        recon_cat = [end_logits, z.expand(1, N, V)]
        _, ce, _ = _compute_vae_loss(
            x_num, x_cat, torch.zeros(1, N, 0), recon_cat,
            torch.zeros(1, N, 1), torch.zeros(1, N, 1),
            x_multi=x_multi, n_multi_cats=V, multihot_loss_weight=1.0,
            multihot_loss="bce_posweight", multihot_pos_weight=pw,
        )
        opt.zero_grad()
        ce.backward()
        opt.step()

    p_raw = torch.sigmoid(z.detach())
    p_debiased = torch.sigmoid(z.detach() - off)

    # The tilt is real and matches the closed-form population optimum
    #     p* = w*q / (w*q + 1 - q)
    # exactly — every code is pushed up, and the rare codes (where 1-q ~ 1) are
    # inflated by the full factor w. That inflation is what makes plain
    # Bernoulli decoding of an UNCORRECTED head emit far too many codes.
    w = pw.item()
    p_star = w * q_hat / (w * q_hat + 1.0 - q_hat)
    assert torch.allclose(p_raw, p_star, rtol=0.06, atol=2e-4), (
        f"not at the population optimum: {p_raw.tolist()} vs {p_star.tolist()}")
    assert (p_raw > q_hat).all()
    rarest = int(torch.argmin(q_hat))
    assert float(p_raw[rarest] / q_hat[rarest]) > 0.7 * w

    # ...and it is exactly invertible by the stored constant
    assert torch.allclose(p_debiased, q_hat, rtol=0.06, atol=2e-4), (
        f"debias failed: {p_debiased.tolist()} vs {q_hat.tolist()}")
    # expected-count calibration (the metric that decides Bernoulli decoding)
    assert float(p_debiased.sum()) == pytest.approx(float(q_hat.sum()), rel=0.05)


def test_compute_vae_loss_multihot_loss_paths_and_validation():
    torch.manual_seed(0)
    B, L, V, f = 2, 4, 12, 3
    x_cat = torch.zeros(B, L, 2, dtype=torch.long)
    x_num = torch.zeros(B, L, 0)
    x_multi = torch.randint(0, V, (B, L, f))
    logits = torch.randn(B, L, V, requires_grad=True)
    recon_cat = [torch.zeros(B, L, 2), logits]
    common = dict(x_multi=x_multi, n_multi_cats=V, multihot_loss_weight=1.0)

    _, ce_focal, _ = _compute_vae_loss(
        x_num, x_cat, torch.zeros(B, L, 0), recon_cat,
        torch.zeros(B, L, 1), torch.zeros(B, L, 1),
        multihot_loss="focal", **common)
    _, ce_bce, _ = _compute_vae_loss(
        x_num, x_cat, torch.zeros(B, L, 0), recon_cat,
        torch.zeros(B, L, 1), torch.zeros(B, L, 1),
        multihot_loss="bce_posweight",
        multihot_pos_weight=torch.tensor(9.0), **common)
    assert torch.isfinite(ce_focal) and torch.isfinite(ce_bce)
    assert not torch.allclose(ce_focal, ce_bce)
    ce_bce.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # pos_weight=None must fall back to plain BCE (w=1), not crash
    _, ce_none, _ = _compute_vae_loss(
        x_num, x_cat, torch.zeros(B, L, 0), recon_cat,
        torch.zeros(B, L, 1), torch.zeros(B, L, 1),
        multihot_loss="bce_posweight", multihot_pos_weight=None, **common)
    assert torch.isfinite(ce_none)

    with pytest.raises(ValueError, match="multihot_loss"):
        _compute_vae_loss(
            x_num, x_cat, torch.zeros(B, L, 0), recon_cat,
            torch.zeros(B, L, 1), torch.zeros(B, L, 1),
            multihot_loss="bogus", **common)


def test_decode_multihot_logit_offset():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 40) * 2.0

    # no offset == passing None == the legacy behaviour
    assert torch.equal(_decode_multihot(logits, "threshold"),
                       _decode_multihot(logits, "threshold", logit_offset=None))

    # a scalar offset shifts the threshold decode exactly like a logit shift
    off = torch.tensor(2.0)
    assert torch.equal(_decode_multihot(logits, "threshold", logit_offset=off),
                       torch.sigmoid(logits - off) > 0.5)
    # ...and strictly shrinks the emitted set (offset > 0 lowers every prob)
    assert (_decode_multihot(logits, "threshold", logit_offset=off).sum()
            < _decode_multihot(logits, "threshold").sum())

    # a SCALAR offset is rank-preserving, so hard top-k is invariant to it —
    # this is why "global" cannot reorder the head's prevalence ranking.
    pool = torch.tensor([5])
    torch.manual_seed(1)
    a = _decode_multihot(logits, "topk_matched", pool, temperature=0.0)
    torch.manual_seed(1)
    b = _decode_multihot(logits, "topk_matched", pool, temperature=0.0,
                         logit_offset=off)
    assert torch.equal(a, b)

    # a per-code offset broadcasts over the last axis and does reorder
    vec = torch.linspace(0.0, 6.0, 40)
    c = _decode_multihot(logits, "threshold", logit_offset=vec)
    assert torch.equal(c, torch.sigmoid(logits - vec) > 0.5)


@pytest.mark.parametrize("scheme", ["global", "per_code_capped"])
def test_run_seqsyntab_bce_posweight(scheme, device_arg, tmp_path):
    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = synth_sequential_multihot(
        n_seqs=4, seq_len=10, n_num=2, n_cat=1, cat_k=3,
        multi_vocab_size=6, max_active=3, seed=0, jitter_length=False,
    )
    ckpt = tmp_path / "checkpoint.pt"
    kw = dict(
        num_cols=num_cols, cat_cols=cat_cols, sequence_key=seq_key,
        sequence_index=seq_idx, multicat_cols=multicat_cols,
        vae_n_iter=2, diff_n_iter=2, batch_size=4, num_layers=1, d_token=4,
        d_model=16, d_embed=4, n_head=1, use_fft=True, use_contrastive=True,
        diff_d_model=16, diff_n_head=2, diff_num_layers=1, dim_t=16,
        num_steps=4, device=device_arg, random_state=0,
    )
    out = run(
        df, multihot_loss="bce_posweight", multihot_pos_weight=scheme,
        multihot_loss_weight=1.0, multihot_decode="bernoulli",
        save_checkpoint=True, checkpoint_path=str(ckpt), **kw,
    )
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) > 0
    multi_col = multicat_cols[0]
    seen = {v for cell in df[multi_col] for v in cell}
    for cell in out[multi_col]:
        assert isinstance(cell, (list, tuple, np.ndarray))
        for v in cell:
            assert v in seen

    # the debias constant must round-trip through the checkpoint, otherwise a
    # reload would decode from tilted logits
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["multihot_loss"] == "bce_posweight"
    assert saved["multihot_pos_weight_scheme"] == scheme
    off = saved["multihot_logit_offset"]
    assert off is not None and torch.isfinite(off).all()
    assert torch.allclose(off, torch.log(saved["multihot_pos_weight_vec"]))
    assert saved["multihot_pos_weight_stats"]["scheme"] == scheme

    # reloading applies it (smoke: the load path must not crash or lose it)
    out2 = run(df, load_checkpoint=True, checkpoint_path=str(ckpt),
               multihot_decode="bernoulli", n_sequences=2, **kw)
    assert len(out2) > 0


def test_focal_default_checkpoint_has_no_logit_offset(device_arg, tmp_path):
    """The default path must stay bit-for-bit what every published run did:
    focal loss, no pos_weight, no decode-time offset."""
    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = synth_sequential_multihot(
        n_seqs=4, seq_len=10, n_num=2, n_cat=1, cat_k=3,
        multi_vocab_size=6, max_active=3, seed=0, jitter_length=False,
    )
    ckpt = tmp_path / "checkpoint.pt"
    run(df, num_cols=num_cols, cat_cols=cat_cols, sequence_key=seq_key,
        sequence_index=seq_idx, multicat_cols=multicat_cols,
        vae_n_iter=2, diff_n_iter=2, batch_size=4, num_layers=1, d_token=4,
        d_model=16, d_embed=4, n_head=1, use_fft=True, use_contrastive=True,
        diff_d_model=16, diff_n_head=2, diff_num_layers=1, dim_t=16,
        num_steps=4, device=device_arg, random_state=0,
        save_checkpoint=True, checkpoint_path=str(ckpt))
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert saved["multihot_loss"] == "focal"
    assert saved["multihot_logit_offset"] is None
    assert saved["multihot_pos_weight_vec"] is None


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"multihot_loss": "bogus"}, "multihot_loss"),
        ({"multihot_pos_weight": "bogus"}, "multihot_pos_weight"),
        ({"multihot_pos_weight_cap": 0.5}, "multihot_pos_weight_cap"),
    ],
    ids=["bad_loss", "bad_scheme", "bad_cap"],
)
def test_run_seqsyntab_bad_multihot_loss_kwargs(kwargs, match, device_arg):
    df, num_cols, cat_cols, seq_key, seq_idx = synth_sequential(
        n_seqs=2, seq_len=8, n_num=1, n_cat=1, cat_k=2, seed=0,
        jitter_length=False,
    )
    with pytest.raises(ValueError, match=match):
        run(df, num_cols=num_cols, cat_cols=cat_cols, sequence_key=seq_key,
            sequence_index=seq_idx, vae_n_iter=1, diff_n_iter=1, batch_size=2,
            num_layers=1, d_token=4, d_model=8, d_embed=4, n_head=1,
            diff_d_model=8, diff_n_head=2, diff_num_layers=1, dim_t=8,
            num_steps=2, device=device_arg, random_state=0, **kwargs)
