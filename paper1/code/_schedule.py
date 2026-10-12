"""K-step block schedules: the one decode rule, and the NLL matched to it.

This module is the paper's instrument (plan_iclr.md §1). Everything about what
"K decoding steps" *means* lives here, so there is exactly one definition for
the sampler, the likelihood scorer and the unit tests to agree on.

The schedule
------------
A visit's ``m`` codes are emitted in ``K`` blocks. ``block_sizes(m, K)`` splits
``m`` as evenly as possible with the remainder going to the **earliest** blocks
(pre-registered before any curve was looked at; the alternative -- remainder
last -- differs only in which end of the schedule carries the wider block).
``K`` is clamped to ``m``: a grid point with ``K > m`` is undefined and the plan
forbids shipping one (§13).

The one decode rule (plan §3, "One decode rule across the whole axis")
----------------------------------------------------------------------
At each step: take the head's current predictive distribution, **exclude the
codes already emitted**, and draw the block by Gumbel-top-b (sampling without
replacement from the renormalised categorical). At ``K = 1`` with ``b = m`` this
is the count-matched factorized decode; at ``K = m`` it is ordinary sequential
sampling. Nothing about the rule changes with K, which is what removes the
decode nuisance from the comparison (§3, E3.1).

The likelihood matched to it
----------------------------
``block_nll`` teacher-forces the *same* schedule: draw an ordering of the true
code set, cut it into the same blocks, and score every code in block ``j``
against the head's distribution given ``R_{j-1}`` -- the revealed set *before*
the block. Within a block every code is scored from one distribution, which is
exactly the independence the block buys.

For the model that emits a block as ``b`` independent draws, the ordered-sequence
log-likelihood is exactly ``sum_j sum_{s in B_j} log q(s | R_{j-1})``, so

    log p_set(S)  >=  log m!  +  E_sigma [ sum_j sum_{s in B_j} log q(s|R_{j-1}) ]

by Jensen over the m! orderings. The ``log m!`` term does not depend on K, so it
cancels identically in ``R_NLL(K) = (NLL_1 - NLL_K)/(NLL_1 - NLL_m)`` (§1.3) and
is omitted from the per-code number this module returns. At ``K = m`` the sum is
the any-order autoregressive bound (ARDM); at ``K = 1`` it is the factorized
score from the empty revealed set.
"""
from __future__ import annotations

import numpy as np
import torch


# --------------------------------------------------------------- block sizes

def block_sizes(m, K):
    """Split ``m`` codes into ``min(K, m)`` blocks, remainder to the front.

    >>> block_sizes(11, 3)
    [4, 4, 3]
    >>> block_sizes(5, 1)
    [5]
    >>> block_sizes(5, 9)          # K > m is clamped, never shipped as a point
    [1, 1, 1, 1, 1]
    """
    m = int(m)
    if m <= 0:
        return []
    K = int(max(1, min(K, m)))
    base, rem = divmod(m, K)
    return [base + 1] * rem + [base] * (K - rem)


def k_grid(m, dense_below=8):
    """The per-stratum K grid of plan §E1.5: dense at small K, truncated at m."""
    m = int(m)
    if m <= 1:
        return [1]
    ks = list(range(1, min(dense_below, m) + 1))
    k = dense_below
    while k < m:
        k *= 2
        ks.append(min(k, m))
    ks.append(m)
    return sorted(set(k for k in ks if 1 <= k <= m))


# ------------------------------------------------------------- the decode rule

def gumbel_top_b(logits, b, generator=None):
    """Draw ``b`` distinct indices per row without replacement (Gumbel-top-b).

    ``logits`` may already carry ``-inf`` at excluded (already-emitted) codes;
    those can never be drawn. Returns ``(N, b)`` long.
    """
    g = torch.empty_like(logits).exponential_(generator=generator).log().neg_()  # Gumbel(0,1)
    perturbed = torch.where(torch.isinf(logits), logits, logits + g)
    return perturbed.topk(b, dim=-1).indices


def order_scores(logits, mode, freq_rank=None, generator=None, sampling=True):
    """Per-code priority used to pick *which* codes a block emits (plan §2.4).

    ``random``      -- Gumbel noise on the model's own logits (the default rule).
    ``confidence``  -- the logits themselves: highest-probability codes first.
    ``frequency``   -- corpus frequency rank, most common codes first.

    ⚠️ ``frequency`` is a **reveal order for teacher-forced scoring only**. As a
    *sampler* it ignores the model entirely and deterministically emits the m
    lowest-index (= most frequent) codes, so every synthetic visit comes out
    identical -- measured, on the natively-AR arm: prevalence Pearson 0.853 and
    phi -0.06. ``sampling=True`` (the generation path) therefore refuses it.
    E1.11's schedule-shape comparison lives on the teacher-forced NLL, where all
    three orders are well defined because the true code set is known.
    """
    if mode == "confidence":
        return logits
    if mode == "frequency":
        if sampling:
            raise ValueError(
                "decode_order='frequency' is a teacher-forced reveal order, not a "
                "sampler: it ignores the model and emits the same visit every time. "
                "Use 'random' to generate; use 'frequency' only in block_nll().")
        if freq_rank is None:
            raise ValueError("decode_order='frequency' needs freq_rank")
        s = (-freq_rank.float()).expand_as(logits).clone()
        return torch.where(torch.isinf(logits), logits, s)
    if mode != "random":
        raise ValueError(f"unknown decode order {mode!r}")
    g = torch.empty_like(logits).exponential_(generator=generator).log().neg_()
    return torch.where(torch.isinf(logits), logits, logits + g)


# ------------------------------------------------------- schedule bookkeeping

def partition_orderings(m_vec, K, rng):
    """Random ordering of each visit's codes, cut into the K-block schedule.

    Returns ``(order, blocks)``: ``order[i]`` is a permutation of ``range(m_i)``
    (positions into the visit's padded code row) and ``blocks[i]`` the list of
    block sizes. Used by ``block_nll`` so scoring and sampling share one cut.
    """
    order, blocks = [], []
    for m in m_vec:
        m = int(m)
        order.append(rng.permutation(m) if m > 0 else np.zeros(0, dtype=np.int64))
        blocks.append(block_sizes(m, K))
    return order, blocks
