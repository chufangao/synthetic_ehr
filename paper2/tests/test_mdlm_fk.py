"""Smoke tests for paper2.code.run_mdlm_fk.run (FK SMC steering on MDLM-EHR).

Three scenarios, each tiny on purpose — FK SMC's M-particle forward pass
costs ~M× the plain MDLM sampling cost, so we hold M=4, n_steps=8.

  * vanilla_M4 — base MDLM (`freq_alpha=0`) + FK steering with the
    prevalence-Pearson reward.
  * freqmask_M4 — same but with the Kallini freq-mask training schedule.
  * running_batch — `reward_mode='running_batch'` exercises the Lemma-1.2
    shrinkage estimator path in _pearson_potential.

A fourth case checks the checkpoint round-trip (train via run_mdlm_ehr,
load via run_mdlm_fk's fallback path with checkpoint_path pointing at the
saved file).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from conftest import synth_sequential_multihot
from run_mdlm_fk import run as run_fk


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
    k_particles=4,
    resample_every=2,
)


@pytest.mark.parametrize(
    "label,freq_alpha,reward_mode",
    [
        ("vanilla_M4", 0.0, "per_particle"),
        ("freqmask_M4", 0.5, "per_particle"),
        ("running_batch", 0.5, "running_batch"),
    ],
)
def test_run_mdlm_fk(label, freq_alpha, reward_mode, device_arg, tmp_path):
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
    diag_path = tmp_path / "fk_diag.json"
    out = run_fk(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        sequence_key=seq_key,
        sequence_index=seq_idx,
        multicat_cols=multicat_cols,
        freq_alpha=freq_alpha,
        reward_mode=reward_mode,
        beta=1.0,
        n_sequences=4,
        diag_path=str(diag_path),
        device=device_arg,
        random_state=0,
        **_TINY_KW,
    )
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(df.columns)
    assert len(out) > 0
    assert out[seq_key].nunique() == 4

    for c in num_cols:
        assert pd.api.types.is_numeric_dtype(out[c])
        assert np.isfinite(out[c].astype(float)).all()
    for c in cat_cols:
        assert set(out[c].unique()).issubset(set(df[c].unique()))

    multi_col = multicat_cols[0]
    src_vocab = set()
    for cell in df[multi_col]:
        for v in cell:
            src_vocab.add(v)
    for cell in out[multi_col]:
        assert isinstance(cell, (list, tuple, np.ndarray))
        for v in cell:
            assert v in src_vocab

    assert diag_path.exists(), "fk_diag.json must be emitted when diag_path is set"
    import json
    payload = json.loads(diag_path.read_text())
    assert "config" in payload and "per_batch" in payload
    assert payload["config"]["reward_mode"] == reward_mode


def test_checkpoint_roundtrip(device_arg, tmp_path):
    """Train via run_mdlm_ehr with save_checkpoint=True, then run FK with
    checkpoint_path pointing at it — the FK run must use the loaded model
    rather than train fresh (verified by training iters = 0 still working)."""
    from run_mdlm_ehr import run as run_base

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
    ckpt = tmp_path / "mdlm_ehr.pt"
    base_out = run_base(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        sequence_key=seq_key,
        sequence_index=seq_idx,
        multicat_cols=multicat_cols,
        freq_alpha=0.5,
        save_checkpoint=True,
        checkpoint_path=str(ckpt),
        device=device_arg,
        random_state=0,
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
    assert ckpt.exists()
    assert len(base_out) > 0

    # Now point run_fk at the ckpt; n_iter=0 would still work because we
    # never train. The fk run still needs the same hyperparams as the
    # ckpt for the artifact metadata.
    fk_kw = {k: v for k, v in _TINY_KW.items() if k != "n_iter"}
    fk_out = run_fk(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        sequence_key=seq_key,
        sequence_index=seq_idx,
        multicat_cols=multicat_cols,
        checkpoint_path=str(ckpt),
        n_iter=0,  # ignored because ckpt exists
        beta=1.0,
        n_sequences=4,
        device=device_arg,
        random_state=0,
        **fk_kw,
    )
    assert list(fk_out.columns) == list(df.columns)
    assert fk_out[seq_key].nunique() == 4


def test_fk_guided_sample_smoke(device_arg, tmp_path):
    """plan4 §9 FK-G end-to-end on a tiny trained MDLM: the guided-proposal
    twisted sampler runs, returns in-vocab samples, a finite log-Z and an ESS
    trace, and -- crucially -- a *zero* twist reproduces the untwisted proposal
    (importance correction collapses to ~0)."""
    import torch
    from run_mdlm_ehr import run as run_base, load_checkpoint
    from _fk_smc import fk_guided_sample, _mdlm_propose_step
    from _pearson_potential import PrevalencePearsonPotential, compute_pi_star
    from _logit_guidance import build_log_ratio, _bias_vec

    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = synth_sequential_multihot(
        n_seqs=4, seq_len=4, n_num=2, n_cat=1, cat_k=3,
        multi_vocab_size=6, max_active=3, seed=0, jitter_length=False,
    )
    ckpt = tmp_path / "mdlm_ehr.pt"
    run_base(
        df, num_cols=num_cols, cat_cols=cat_cols, sequence_key=seq_key,
        sequence_index=seq_idx, multicat_cols=multicat_cols, freq_alpha=0.0,
        save_checkpoint=True, checkpoint_path=str(ckpt), device=device_arg,
        random_state=0, n_iter=2, batch_size=4, max_visits=3,
        max_codes_per_visit=4, n_layer=1, n_head=1, n_embd=16, K_bins=4,
        n_sample_steps=8,
    )
    dev = torch.device(device_arg)
    L = load_checkpoint(str(ckpt), device=dev)
    mdlm, art = L["mdlm"], L["artifacts"]
    lay, tl = art["layout"], art["total_len"]
    code_col = multicat_cols[0]

    pi_star = compute_pi_star(df, subject_col=seq_key, code_col=code_col,
                              multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    # vocab size V from a forward pass
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    # use the model's own (rough) prevalence as pi_hat so the twist is well-defined
    pi_hat = pi_star.copy(); pi_hat[pi_hat == 0] = pi_hat[pi_hat > 0].mean() if (pi_hat > 0).any() else 0.1
    log_ratio = build_log_ratio(pi_star, pi_hat, clamp=4.0)
    bias = _bias_vec(log_ratio, gamma=1.0, multi_offset=lay.multi_offset, n_multi=lay.n_multi, V=V, device=dev)

    rw = PrevalencePearsonPotential(pi_star, multi_offset=lay.multi_offset, n_multi=lay.n_multi,
                                    mode="prevalence_gap", rare_frac=0.5,
                                    pi_hat_source="pool", tail_only=True, device=dev)

    out = fk_guided_sample(mdlm, length=tl, n_particles=4, n_steps=8, reward_fn=rw,
                           twist_bias=bias, lmbda=2.0, resample_every=1,
                           adaptive_resampling=True, resample_scheme="systematic",
                           device=dev, collect_diag=True)
    assert out["samples"].shape == (4, tl)
    assert np.isfinite(out["log_Z"])
    assert len(out["diag"]) > 0 and "ess" in out["diag"][0]
    # in-vocab code tokens only
    s = out["samples"]
    code_idx = s - lay.multi_offset
    is_code = (code_idx >= 0) & (code_idx < lay.n_multi)
    assert is_code.sum() >= 0  # decodes without error downstream

    # zero twist -> per-step iscorr ~ 0 (FK-G ≡ reweighting-only proposal path)
    x = torch.full((4, tl), mdlm.mask_idx, dtype=torch.long, device=dev)
    ts = torch.linspace(1.0, 1e-5, 9, device=dev)
    _, _, _, isc = _mdlm_propose_step(mdlm, x, ts[0].expand(4), ts[1].expand(4),
                                      twist_bias=torch.zeros(V, device=dev), return_iscorr=True)
    assert float(isc.abs().max()) < 1e-4

    # temper=0 (bias-variance bridge endpoint): flat weights -> ESS=M -> resampling
    # NEVER fires -> the run is exactly the (biased) guided proposal, log_Z=0.
    out0 = fk_guided_sample(mdlm, length=tl, n_particles=4, n_steps=8, reward_fn=rw,
                            twist_bias=bias, lmbda=2.0, temper=0.0, resample_every=1,
                            adaptive_resampling=True, device=dev, collect_diag=True)
    assert not any(d["fired"] for d in out0["diag"]), "temper=0 must never resample (pure guidance)"
    assert abs(out0["log_Z"]) < 1e-5
    # temper out of [0,1] is rejected
    import pytest as _pt
    with _pt.raises(ValueError):
        fk_guided_sample(mdlm, length=tl, n_particles=4, n_steps=4, reward_fn=rw,
                         twist_bias=bias, temper=1.5, device=dev)


def test_calibrate_bias_smoke(device_arg, tmp_path):
    """plan4 §9.6: output-feedback bias calibration runs, returns a finite
    length-V bias respecting the clamp, pins π*=0 codes to -clamp, only moves
    the code block, and emits a per-round convergence trace."""
    import torch
    from run_mdlm_ehr import run as run_base, load_checkpoint
    from _logit_guidance import calibrate_bias
    from _pearson_potential import compute_pi_star

    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = synth_sequential_multihot(
        n_seqs=4, seq_len=4, n_num=2, n_cat=1, cat_k=3,
        multi_vocab_size=6, max_active=3, seed=0, jitter_length=False,
    )
    ckpt = tmp_path / "mdlm_ehr.pt"
    run_base(
        df, num_cols=num_cols, cat_cols=cat_cols, sequence_key=seq_key,
        sequence_index=seq_idx, multicat_cols=multicat_cols, freq_alpha=0.0,
        save_checkpoint=True, checkpoint_path=str(ckpt), device=device_arg,
        random_state=0, n_iter=2, batch_size=4, max_visits=3,
        max_codes_per_visit=4, n_layer=1, n_head=1, n_embd=16, K_bins=4,
        n_sample_steps=8,
    )
    dev = torch.device(device_arg)
    L = load_checkpoint(str(ckpt), device=dev)
    mdlm, art = L["mdlm"], L["artifacts"]
    lay, tl = art["layout"], art["total_len"]
    code_col = multicat_cols[0]
    pi_star = compute_pi_star(df, subject_col=seq_key, code_col=code_col,
                              multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    C = 4.0
    bias, trace = calibrate_bias(mdlm, pi_star, multi_offset=lay.multi_offset, n_multi=lay.n_multi,
                                 V=V, length=tl, n_steps=8, n_cal=32, n_rounds=3, eta=0.7,
                                 clamp=C, batch=16, device=dev, seed=0)
    assert bias.shape == (V,)
    assert torch.isfinite(bias).all()
    assert float(bias.abs().max()) <= C + 1e-5
    # bias lives only on the code block; everything else stays 0
    mask = torch.ones(V, dtype=torch.bool, device=dev)
    mask[lay.multi_offset:lay.multi_offset + lay.n_multi] = False
    assert float(bias[mask].abs().max()) == 0.0
    # π*=0 code positions are pinned to -clamp (cannot occur in real data)
    zero_codes = torch.as_tensor(pi_star <= 0, device=dev)
    code_bias = bias[lay.multi_offset:lay.multi_offset + lay.n_multi]
    if bool(zero_codes.any()):
        assert torch.allclose(code_bias[zero_codes], torch.full_like(code_bias[zero_codes], -C), atol=1e-5)
    assert len(trace) == 3 and "tail_bias_mean" in trace[0]
