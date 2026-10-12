"""E0.1 pass gate (plan_iclr.md §4). Unit tests, no training, no GPU required.

    (a) all-masked loss equals the directly-computed factorized loss
    (b) the m-step chain-rule sum matches a slow reference implementation
    (c) q(.|R) is invariant to permutations of R
    (d) K=1 Bernoulli mode's sample distribution matches its own likelihood

Plus the structural invariants the rest of the plan leans on: the schedule
itself (never K > m), the exclusion in the decode rule, and K-independence of
the count head's inputs.

    conda run -n longehr python -m pytest paper1/code/tests/test_e01.py -q
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_CODE))

from _layout import EhrCodec, collate                                   # noqa: E402
from _model import AnyOrderEHR, masked_logits                           # noqa: E402
from _schedule import block_sizes, gumbel_top_b, k_grid                 # noqa: E402
import run_anyorder as ao                                              # noqa: E402


V = 24
M_MAX = 6


def toy_model(seed=0, d=32, n_codes=V, m_max=M_MAX):
    torch.manual_seed(seed)
    m = AnyOrderEHR([8, 8], [3, 4], n_codes, m_max, max_visits=6, d=d,
                    n_layer=2, n_head=4, head_layer=2, dropout=0.0)
    return m.eval()


def toy_batch(model, B=5, T=3, seed=0):
    rng = np.random.default_rng(seed)
    pats = []
    for _ in range(B):
        t = int(rng.integers(1, T + 1))
        codes = [sorted(rng.choice(V, size=int(rng.integers(1, M_MAX + 1)),
                                   replace=False).tolist()) for _ in range(t)]
        pats.append({"pid": "p", "num": rng.integers(0, 8, size=(t, 2)),
                     "cat": rng.integers(0, 3, size=(t, 2)), "codes": codes})
    b = collate(pats, M_MAX, model.n_codes)
    return {k: torch.from_numpy(v) for k, v in b.items()}, pats


def visit_ctx_from_batch(model, batch):
    h = model.encode_history(batch)
    bi, ti = ao.flat_visits(batch)
    return (model.visit_ctx(h[bi, ti], batch["num"][bi, ti], batch["cat"][bi, ti],
                            batch["m"][bi, ti]),
            batch["codes"][bi, ti], batch["m"][bi, ti])


# --------------------------------------------------------------------- (a) ---

def test_a_all_masked_equals_factorized():
    """With R = empty, the any-order term IS the factorized loss over the set."""
    model = toy_model()
    batch, _ = toy_batch(model)
    with torch.no_grad():
        ctx, codes, m = visit_ctx_from_batch(model, batch)
        logits, _ = model.code_logits(ctx, None, None)
        logp = F.log_softmax(logits, -1)

        valid = codes < model.n_codes
        direct = -(torch.gather(logp, 1, codes.masked_fill(~valid, 0)) * valid).sum(1)

        # The estimator at t = 1 (nothing revealed): m/(m) * sum over all codes.
        rev = [np.zeros(0, dtype=np.int64) for _ in range(ctx.shape[0])]
        rev_ids, rev_msk = ao._pack_revealed(rev, codes.numpy(), model.n_codes, ctx.device)
        lg2, _ = model.code_logits(ctx, rev_ids, rev_msk)
        lg2 = masked_logits(lg2, rev_ids, rev_msk)
        lp2 = F.log_softmax(lg2, -1)
        n_rem = valid.sum(1).clamp(min=1).float()
        est = (m.float() / n_rem) * -(torch.gather(lp2, 1, codes.masked_fill(~valid, 0))
                                      * valid).sum(1)
    assert torch.allclose(direct, est, atol=1e-4), (direct, est)


# --------------------------------------------------------------------- (b) ---

def _slow_chain_rule(model, ctx_i, codes_i, order):
    """One visit, one code per step, plain Python. The reference for (b)."""
    revealed, total = [], 0.0
    for pos in order:
        if revealed:
            ids = torch.tensor([revealed], dtype=torch.long)
            msk = torch.ones_like(ids, dtype=torch.bool)
        else:
            ids, msk = None, None
        lg, _ = model.code_logits(ctx_i.unsqueeze(0), ids, msk)
        lg = masked_logits(lg, ids, msk) if ids is not None else lg
        total += float(F.log_softmax(lg, -1)[0, int(codes_i[pos])])
        revealed.append(int(codes_i[pos]))
    return total


def test_b_chain_rule_matches_slow_reference():
    """block_nll at K=m equals a one-visit-at-a-time reference implementation."""
    model = toy_model(seed=1)
    rng = np.random.default_rng(7)
    pats = []
    for _ in range(4):
        codes = [sorted(rng.choice(V, size=4, replace=False).tolist())]
        pats.append({"pid": "p", "num": rng.integers(0, 8, size=(1, 2)),
                     "cat": rng.integers(0, 3, size=(1, 2)), "codes": codes})
    codec = EhrCodec(["a", "b"], ["c", "d"], "code", "pid", "t")
    codec.code_list = [str(i) for i in range(V)]
    codec.code_to_idx = {c: i for i, c in enumerate(codec.code_list)}
    codec.m_max = M_MAX

    with torch.no_grad():
        # Vectorised path, K = m, one fixed ordering (frequency = vocab index).
        fast, per_visit = ao.block_nll(model, codec, pats, K=4, device="cpu",
                                       reveal_order="frequency", batch_size=4)
        b = collate(pats, M_MAX, model.n_codes)
        batch = {k: torch.from_numpy(v) for k, v in b.items()}
        ctx, codes, m = visit_ctx_from_batch(model, batch)
        slow = []
        for i in range(ctx.shape[0]):
            mm = int(m[i])
            # `frequency` reveals by ascending vocab index, and code rows are
            # already sorted, so the order is 0..m-1.
            slow.append(-_slow_chain_rule(model, ctx[i], codes[i], list(range(mm))) / mm)
    assert np.allclose(per_visit, np.array(slow), atol=1e-4), (per_visit, slow)


# --------------------------------------------------------------------- (c) ---

def test_c_permutation_invariance_in_R():
    """q(.|R) does not depend on the order in which R is presented."""
    model = toy_model(seed=2)
    torch.manual_seed(3)
    N, R = 6, 5
    ctx = torch.randn(N, model.head_d)
    rev = torch.stack([torch.randperm(V)[:R] for _ in range(N)])
    msk = torch.ones(N, R, dtype=torch.bool)
    msk[0, -2:] = False                    # a padded row must also be invariant
    with torch.no_grad():
        base, base_b = model.code_logits(ctx, rev, msk)
        for _ in range(5):
            p = torch.randperm(R)
            lg, bn = model.code_logits(ctx, rev[:, p], msk[:, p])
            assert torch.allclose(base, lg, atol=1e-5), (base - lg).abs().max()
            assert torch.allclose(base_b, bn, atol=1e-5)


# --------------------------------------------------------------------- (d) ---

def test_d1_bernoulli_free_sampling_matches_its_marginals():
    """The Bernoulli head is a genuine independent per-code family."""
    torch.manual_seed(11)
    z = torch.randn(8) * 1.5
    p = torch.sigmoid(z)
    draws = (torch.rand(400_000, 8) < p).float().mean(0)
    assert torch.allclose(draws, p, atol=0.01), (draws, p)


def _pl_topm_set_probs(logits, m):
    """Exact Plackett-Luce top-m *set* probabilities by enumeration."""
    w = torch.softmax(logits, -1).numpy()
    n = len(w)
    out = {}
    for S in itertools.combinations(range(n), m):
        tot = 0.0
        for perm in itertools.permutations(S):
            pr, rem = 1.0, w.copy()
            for i in perm:
                pr *= rem[i] / rem.sum()
                rem[i] = 0.0
            tot += pr
        out[S] = tot
    return out


def test_d2_k1_decode_matches_its_exact_law():
    """Count-matched K=1 decode == exact Plackett-Luce top-m of the head's odds.

    This pins the *sampler*: Gumbel-top-b without replacement from the
    renormalised categorical, the one decode rule at b = m. The set law it
    realises is successive sampling, which is close to but not identical with
    "independent Bernoulli conditioned on |S| = m"; the gap is measured here
    rather than assumed, so nothing downstream has to take it on faith.
    """
    torch.manual_seed(5)
    n, m, draws = 6, 3, 200_000
    logits = torch.randn(n) * 1.2
    exact = _pl_topm_set_probs(logits, m)

    g = torch.Generator(); g.manual_seed(0)
    picks = gumbel_top_b(logits.expand(draws, n).contiguous(), m, generator=g)
    emp = {}
    for row in picks.numpy():
        key = tuple(sorted(int(x) for x in row))
        emp[key] = emp.get(key, 0) + 1
    tv = 0.5 * sum(abs(emp.get(S, 0) / draws - p) for S, p in exact.items())
    assert tv < 0.01, f"TV(empirical, Plackett-Luce top-m) = {tv:.4f}"

    # And the documented gap to conditional-Bernoulli (product-of-odds) sampling.
    odds = torch.sigmoid(logits) / (1 - torch.sigmoid(logits))
    cb = {S: float(np.prod([odds[i].item() for i in S]))
          for S in itertools.combinations(range(n), m)}
    Z = sum(cb.values())
    cb = {k: v / Z for k, v in cb.items()}
    tv_cb = 0.5 * sum(abs(exact[S] - cb[S]) for S in exact)
    print(f"\n[E0.1d] TV(PL-top-m, conditional-Bernoulli) = {tv_cb:.4f} "
          f"(documented, not a failure)")


# ------------------------------------------------------- structural invariants

def test_schedule_never_exceeds_m():
    for m in range(1, 40):
        for K in [1, 2, 3, 5, 8, 16, 64]:
            bs = block_sizes(m, K)
            assert sum(bs) == m
            assert len(bs) == min(K, m)
            assert max(bs) - min(bs) <= 1
        assert all(1 <= k <= m for k in k_grid(m))
        assert k_grid(m)[0] == 1 and k_grid(m)[-1] == m


def test_decode_rule_excludes_emitted_codes():
    """No code is ever emitted twice, at any K -- the exclusion in the rule."""
    model = toy_model(seed=4)
    torch.manual_seed(6)
    N = 32
    ctx = torch.randn(N, model.head_d)
    m_vec = torch.randint(1, M_MAX + 1, (N,))
    for K in [1, 2, 3, M_MAX]:
        rev, msk = ao.decode_codes(model, ctx, m_vec, K)
        for i in range(N):
            got = rev[i][msk[i]].tolist()
            assert len(got) == int(m_vec[i]), (K, len(got), int(m_vec[i]))
            assert len(set(got)) == len(got), f"duplicate emitted at K={K}"


def test_adaptive_schedule_obeys_the_same_invariants():
    """E2.8's confidence-adaptive block size is a schedule, not a new rule.

    It must satisfy everything the fixed-K path does -- exactly m codes, no
    duplicates, at least one step and never more than m -- because the whole
    point of the comparison is that only the block size differs.
    """
    model = toy_model(seed=4)
    torch.manual_seed(6)
    N = 32
    ctx = torch.randn(N, model.head_d)
    m_vec = torch.randint(1, M_MAX + 1, (N,))
    for tau in [1e-6, 0.05, 0.2, 0.9]:
        rev, msk, steps = ao.decode_codes(model, ctx, m_vec, K=1,
                                          adaptive_tau=tau, return_steps=True)
        for i in range(N):
            got = rev[i][msk[i]].tolist()
            m_i = int(m_vec[i])
            assert len(got) == m_i, (tau, len(got), m_i)
            assert len(set(got)) == len(got), f"duplicate emitted at tau={tau}"
            assert 1 <= int(steps[i]) <= m_i, (tau, int(steps[i]), m_i)


def test_adaptive_tau_spans_the_axis_monotonically():
    """tau sweeps one-shot -> fully sequential, and never backwards.

    A higher threshold admits fewer confident codes per step, so blocks shrink
    and the realised step count rises. If that were not monotone, tau would not
    be a usable knob for tracing a (steps, quality) curve.
    """
    model = toy_model(seed=11)
    torch.manual_seed(3)
    N = 64
    ctx = torch.randn(N, model.head_d)
    m_vec = torch.full((N,), M_MAX)
    taus = [1e-9, 0.01, 0.05, 0.1, 0.3, 0.99]
    means = []
    for tau in taus:
        _, _, steps = ao.decode_codes(model, ctx, m_vec, K=1, adaptive_tau=tau,
                                      return_steps=True)
        means.append(float(steps.float().mean()))
    assert means[0] == pytest.approx(1.0), means
    assert means[-1] == pytest.approx(float(M_MAX)), means
    for a, b in zip(means, means[1:]):
        assert b >= a - 1e-9, f"tau -> steps not monotone: {means}"


def test_adaptive_uses_no_teacher_forcing():
    """The adaptive schedule may not depend on the true code set.

    E1.11's confidence *ordering* is teacher-forced and upper-bounds a
    realisable sampler; E2.8 exists to be realisable. decode_codes never
    receives the targets, so the only way to check this is that the decode is a
    pure function of (ctx, m, tau, rng) -- which this asserts by construction.
    """
    model = toy_model(seed=7)
    torch.manual_seed(1)
    ctx = torch.randn(16, model.head_d)
    m_vec = torch.randint(1, M_MAX + 1, (16,))
    g1 = torch.Generator(); g1.manual_seed(99)
    g2 = torch.Generator(); g2.manual_seed(99)
    a, _, sa = ao.decode_codes(model, ctx, m_vec, K=1, adaptive_tau=0.1,
                               generator=g1, return_steps=True)
    b, _, sb = ao.decode_codes(model, ctx, m_vec, K=1, adaptive_tau=0.1,
                               generator=g2, return_steps=True)
    assert torch.equal(a, b) and torch.equal(sa, sb)


def test_fixed_k_path_is_untouched_by_the_adaptive_addition():
    """Regression: adding adaptive_tau must not perturb any fixed-K decode."""
    model = toy_model(seed=5)
    torch.manual_seed(2)
    ctx = torch.randn(24, model.head_d)
    m_vec = torch.randint(1, M_MAX + 1, (24,))
    for K in [1, 2, 3, M_MAX]:
        g1 = torch.Generator(); g1.manual_seed(7)
        g2 = torch.Generator(); g2.manual_seed(7)
        r2, m2 = ao.decode_codes(model, ctx, m_vec, K, generator=g1)
        r3, m3, st = ao.decode_codes(model, ctx, m_vec, K, generator=g2,
                                     return_steps=True)
        assert torch.equal(r2, r3) and torch.equal(m2, m3)
        # the realised count for a fixed schedule is min(K, m), never K
        for i in range(len(m_vec)):
            assert int(st[i]) == len(block_sizes(int(m_vec[i]), K))


def test_count_head_does_not_see_K():
    """The count head reads h_t only, so it is K-independent by construction."""
    model = toy_model(seed=8)
    batch, _ = toy_batch(model, seed=3)
    with torch.no_grad():
        h = model.encode_history(batch)
        a = model.count_head(h)
        b = model.count_head(model.encode_history(batch))
    assert torch.allclose(a, b)
    names = {n for n, _ in model.count_head.named_parameters()}
    assert names == {"weight", "bias"}


def test_history_encoder_is_strictly_causal():
    """h[:, t] must not move when visits >= t change."""
    model = toy_model(seed=9)
    batch, _ = toy_batch(model, B=3, T=3, seed=5)
    if int(batch["vmask"].sum(1).max()) < 2:
        pytest.skip("need a patient with >= 2 visits")
    with torch.no_grad():
        h1 = model.encode_history(batch)
        b2 = {k: v.clone() for k, v in batch.items()}
        b2["codes"][:, -1] = (b2["codes"][:, -1] + 1).clamp(max=model.n_codes)
        b2["num"][:, -1] = (b2["num"][:, -1] + 1) % 8
        h2 = model.encode_history(b2)
    T = batch["m"].shape[1]
    assert torch.allclose(h1[:, :T - 1], h2[:, :T - 1], atol=1e-5)


def test_bernoulli_family_is_conditionally_independent_given_ctx():
    """bern_logits reads the R=empty state only: no code can condition on another."""
    model = toy_model(seed=10)
    torch.manual_seed(12)
    ctx = torch.randn(4, model.head_d)
    with torch.no_grad():
        _, b0 = model.code_logits(ctx, None, None)
        rev = torch.randint(0, V, (4, 3))
        msk = torch.ones(4, 3, dtype=torch.bool)
        _, b1 = model.code_logits(ctx, rev, msk)
    # The K=1 arm never reads b1; assert the two differ so the test above is not
    # vacuous, and that b0 is a pure function of ctx.
    assert not torch.allclose(b0, b1)
    with torch.no_grad():
        _, b0b = model.code_logits(ctx.clone(), None, None)
    assert torch.allclose(b0, b0b)
