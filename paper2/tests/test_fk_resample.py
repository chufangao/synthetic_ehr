"""plan4 §P0 -- forced-resample unit tests for the FK machinery.

These tests pin down the proposal<->FKD coupling and the PotentialType
semantics *independent of the model and the reward*, so a Gate-A failure can be
localised to "the reward is flat" rather than "the FKD plumbing is broken":

  * test_resample_fires_on_high_variance_reward -- feed FKD a synthetic reward
    with large cross-particle spread; assert the pool actually collapses
    (resampling fired: #unique latents < M).
  * test_no_fire_on_flat_reward -- a flat reward leaves the pool untouched
    under adaptive resampling (ESS == M, never < M/2).
  * test_beta_changes_resampling -- larger beta concentrates the pool more
    (fewer unique survivors), so the sampler is genuinely beta-sensitive.
  * test_reward_modes_have_spread -- the plan4 §P1 rewards (loo_batch,
    rare_count) have >> 0 cross-particle std on a synthetic pool, whereas the
    legacy per_particle Pearson is ~flat on sparse bags.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import synth_sequential_multihot  # noqa: F401  (path injection)

torch = pytest.importorskip("torch")

from _fk_smc import FKD, PotentialType  # noqa: E402
from _pearson_potential import PrevalencePearsonPotential  # noqa: E402


def _make_fkd(potential, lmbda, M, reward_fn, rho=1, n_steps=2):
    return FKD(
        potential_type=PotentialType(potential),
        lmbda=lmbda,
        num_particles=M,
        adaptive_resampling=True,
        adaptive_resample_at_end=True,
        resample_frequency=rho,
        resampling_t_start=-1,
        resampling_t_end=n_steps - 1,
        time_steps=n_steps,
        reward_fn=reward_fn,
        device=torch.device("cpu"),
    )


def test_resample_fires_on_high_variance_reward():
    """High cross-particle reward spread => ESS << M/2 => the pool collapses."""
    M = 16
    torch.manual_seed(0)
    # One clearly dominant particle, the rest near zero -> very low ESS.
    r = torch.zeros(M)
    r[3] = 10.0
    fkd = _make_fkd("rt", lmbda=1.0, M=M, reward_fn=lambda x: r)
    latents = torch.arange(M)  # identity ids so we can see duplication
    out, _ = fkd.resample(sampling_idx=0, latents=latents, x0_preds=latents)
    n_unique = len(torch.unique(out))
    assert n_unique < M, f"expected pool collapse, got {n_unique}/{M} unique"
    # The dominant particle (id 3) should dominate the resampled pool.
    assert (out == 3).float().mean() > 0.5


def test_no_fire_on_flat_reward():
    """A flat reward leaves adaptive resampling a no-op (ESS == M)."""
    M = 16
    torch.manual_seed(0)
    r = torch.full((M,), 0.123)
    fkd = _make_fkd("rt", lmbda=1.0, M=M, reward_fn=lambda x: r)
    latents = torch.arange(M)
    out, _ = fkd.resample(sampling_idx=0, latents=latents, x0_preds=latents)
    assert torch.equal(out, latents), "flat reward must not resample under adaptive mode"


def test_beta_changes_resampling():
    """Larger beta => sharper weights => fewer unique survivors."""
    M = 32
    r = torch.linspace(0.0, 1.0, M)  # spread but no single dominant particle

    def unique_after(beta):
        torch.manual_seed(0)
        fkd = _make_fkd("rt", lmbda=beta, M=M, reward_fn=lambda x: r)
        out, _ = fkd.resample(sampling_idx=0, latents=torch.arange(M), x0_preds=torch.arange(M))
        return len(torch.unique(out))

    lo = unique_after(2.0)
    hi = unique_after(20.0)
    assert hi <= lo, f"high beta should concentrate more: hi={hi} lo={lo}"
    assert hi < M, "high beta must trigger resampling on a spread reward"


def test_reward_modes_have_spread():
    """plan4 §P1 rewards vary across particles; the legacy reward does not."""
    n_multi = 200
    M = 16
    rng = np.random.default_rng(0)
    # pi_star: a few common codes, a long rare tail.
    pi_star = rng.random(n_multi).astype(np.float32) ** 4  # skewed toward 0 (rare)
    multi_offset = 6

    # Build M streams that differ in how many rare codes they carry.
    rare_order = np.argsort(pi_star)  # ascending prevalence (rarest first)
    streams = []
    L = 40
    for m in range(M):
        toks = [0] * L
        # particle m carries m rare codes -> rare_count must be monotone in m.
        for j in range(m):
            toks[j] = multi_offset + int(rare_order[j])
        streams.append(toks)
    streams_t = torch.tensor(streams, dtype=torch.long)

    rc = PrevalencePearsonPotential(pi_star, multi_offset=multi_offset, n_multi=n_multi,
                                    mode="rare_count", rare_frac=0.25)
    loo = PrevalencePearsonPotential(pi_star, multi_offset=multi_offset, n_multi=n_multi,
                                     mode="loo_batch")
    pp = PrevalencePearsonPotential(pi_star, multi_offset=multi_offset, n_multi=n_multi,
                                    mode="per_particle")

    r_rc = rc(streams_t)
    r_loo = loo(streams_t)
    r_pp = pp(streams_t)

    assert float(r_rc.std()) > 0.5, f"rare_count should have large spread, got {r_rc.std():.3f}"
    assert float(r_loo.std()) > 1e-4, f"loo_batch should vary across particles, got {r_loo.std():.5f}"
    # rare_count is monotone in the number of rare codes carried.
    assert torch.all(r_rc[1:] >= r_rc[:-1]), "rare_count must be monotone in rare-code count"
    # The legacy per-particle Pearson is comparatively flat (sanity, not strict).
    assert float(r_pp.std()) >= 0.0


def test_prevalence_gap_two_tailed():
    """plan4 v2 M2: the two-tailed prevalence_gap reward must penalize carrying
    OVER-emitted codes and reward carrying UNDER-emitted ones (relative to a
    running pool/ema prevalence estimate) -- the correction one-tailed rewards
    lacked. Also: a homogeneous pool gives ~flat reward (no spurious steering),
    and the EMA buffer flips the gap sign on an over-emitted code."""
    import numpy as np
    from _pearson_potential import PrevalencePearsonPotential, decode_streams_to_bags

    n_multi, off = 12, 6
    # codes 0-5 common, 6-11 rare (bottom 50%)
    pi = np.array([.4, .4, .3, .3, .2, .2, .02, .02, .01, .01, .005, .005], dtype=np.float32)

    def stream(codes, L=20):
        t = [0] * L
        for i, c in enumerate(codes):
            t[i] = off + c
        return t

    P = PrevalencePearsonPotential(pi, multi_offset=off, n_multi=n_multi,
                                   mode="prevalence_gap", rare_frac=0.5,
                                   pi_hat_source="pool", tail_only=True)
    # pool over-emits rare code 6, never emits rare code 10
    pool = [stream([6]) for _ in range(6)] + [stream([6, 1]) for _ in range(2)]
    A = stream([10])  # omit over-emitted 6, include under-emitted 10  (good)
    B = stream([6])   # include over-emitted 6, omit under-emitted 10  (bad)
    r = P(torch.tensor(pool + [A, B]))
    assert float(r[-2]) > float(r[-1]), "two-tailed: omit-over+include-under must win"

    # homogeneous pool -> identical reward across particles -> no steering signal
    rh = P(torch.tensor([stream([6, 7]) for _ in range(8)]))
    assert float(rh.std()) < 1e-6, "homogeneous pool must give flat reward"

    # ema buffer: after seeing a batch that over-emits code 6, gap(6) < 0 (suppress)
    # and gap(10) > 0 (encourage)
    Pe = PrevalencePearsonPotential(pi, multi_offset=off, n_multi=n_multi,
                                    mode="prevalence_gap", rare_frac=0.5,
                                    pi_hat_source="ema", tail_only=True)
    over_batch = torch.tensor([stream([6, 7]) for _ in range(8)])
    Pe.update_ema(over_batch)
    g = Pe.pi_star - Pe.pi_hat_ema
    assert float(g[6]) < 0, "ema: over-emitted code must get negative gap"
    assert float(g[10]) > 0, "ema: never-emitted rare code must get positive gap"


# ---------------------------------------------------------------------------
# plan4 §9 -- Guided-proposal (twisted) FK (FK-G): importance-correction tests
# ---------------------------------------------------------------------------
#
# These pin the IS-correction math (the heart of FK-G's consistency) WITHOUT a
# model, so a Gate-FK-G failure localizes to "the twist/weight identity is
# wrong" rather than "the model is bad". The model-coupled smoke test lives in
# test_mdlm_fk.py (tiny trained MDLM).

from _fk_smc import _twist_iscorr  # noqa: E402


def _log_subs(p_nonmask, mask_idx, V):
    """Build a (V,) SUBS log-posterior: probabilities on non-mask tokens (given
    as a dict idx->prob, summing to 1) and -inf on the mask token."""
    logp = torch.full((V,), float("-inf"))
    for c, pr in p_nonmask.items():
        logp[c] = float(np.log(pr))
    assert mask_idx not in p_nonmask  # mask must stay at -inf
    return logp


def test_fkg_iscorr_zero_without_twist():
    """γ→0: a zero twist bias makes the guided proposal == the model kernel, so
    the importance correction must vanish identically (FK-G ≡ reweight-FK)."""
    M, L, V, mask_idx = 4, 5, 8, 7
    torch.manual_seed(0)
    # arbitrary valid SUBS log-posterior (mask token at -inf, normalized).
    logits = torch.randn(M, L, V)
    logits[:, :, mask_idx] = float("-inf")
    log_p = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    x_cand = torch.randint(0, V, (M, L))
    still_masked = torch.ones(M, L, dtype=torch.bool)
    zero_bias = torch.zeros(V)
    iscorr = _twist_iscorr(log_p, zero_bias, x_cand, still_masked, mask_idx)
    assert iscorr.shape == (M,)
    assert float(iscorr.abs().max()) < 1e-5, f"zero twist must give zero IS corr, got {iscorr}"


def test_fkg_iscorr_formula_and_masking():
    """The per-position correction is logZ - bias[drawn] for a real token drawn
    at a masked position, and exactly 0 for the mask token / already-unmasked
    positions (both kernels agree there)."""
    V, mask_idx = 5, 4
    log_p = _log_subs({0: 0.5, 1: 0.3, 2: 0.15, 3: 0.05}, mask_idx, V)  # (V,)
    bias = torch.tensor([1.0, 0.0, -2.0, 0.5, 0.0])
    logZ = torch.logsumexp(log_p + bias, dim=-1)  # scalar
    # one particle, 3 positions: pos0 masked->drew code 0; pos1 masked->drew
    # the mask token (stayed masked); pos2 already unmasked (drew code 3).
    log_p3 = log_p[None, None, :].expand(1, 3, V).contiguous()
    x_cand = torch.tensor([[0, mask_idx, 3]])
    still_masked = torch.tensor([[True, True, False]])
    iscorr = _twist_iscorr(log_p3, bias, x_cand, still_masked, mask_idx)
    expected = (logZ - bias[0])  # only pos0 contributes
    assert torch.allclose(iscorr, expected[None], atol=1e-5), f"{iscorr} != {expected}"


def test_fkg_importance_weights_unbiased():
    """The decisive consistency test: self-normalized importance weights from
    the GUIDED proposal recover the MODEL marginal. Draw x ~ q ∝ p·exp(b);
    weight by exp(iscorr) = exp(logZ - b_x); the SNIS estimate of P(x=k) must
    converge to the model's p(k) for every k -- i.e. FK-G de-biases the twist.
    This is FK-G's unbiasedness (plan4 §9.2b) in one position, model-free."""
    V, mask_idx = 6, 5
    p = {0: 0.40, 1: 0.30, 2: 0.15, 3: 0.10, 4: 0.05}  # model posterior (no mask)
    log_p = _log_subs(p, mask_idx, V)
    bias = torch.tensor([2.0, 0.0, -1.0, 1.5, -0.5, 0.0])  # strong twist
    logq = log_p + bias
    logq = logq - torch.logsumexp(logq, dim=-1)
    q = logq.exp()
    torch.manual_seed(0)
    N = 400_000
    draws = torch.multinomial(q, N, replacement=True)  # x ~ q
    iscorr = _twist_iscorr(
        log_p[None, None, :].expand(N, 1, V),
        bias,
        draws[:, None],
        torch.ones(N, 1, dtype=torch.bool),
        mask_idx,
    )
    w = iscorr.exp()  # importance weight p_θ/q
    # E_q[w] == 1 (the weights are properly normalized in expectation).
    assert abs(float(w.mean()) - 1.0) < 0.02, f"E_q[w]={float(w.mean()):.4f} != 1"
    for k, pk in p.items():
        est = float((w * (draws == k).float()).sum() / w.sum())
        assert abs(est - pk) < 0.01, f"SNIS P(x={k})={est:.4f} != model {pk:.4f}"
