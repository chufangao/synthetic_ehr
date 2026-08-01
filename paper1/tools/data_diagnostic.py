#!/usr/bin/env python
"""Pre-training data diagnostic for sequential multi-hot (EHR-style) corpora.

WHAT THIS IS FOR
----------------
A two-stage generator (encoder -> latent z -> decoder) whose per-visit multi-hot
head is a *factorized sigmoid* can only represent

    q(c | z) = prod_i q(c_i | z),                                        (1)

i.e. the codes in a visit are conditionally independent given z.  The best
achievable KL gap to the true per-visit conditional is therefore the
**conditional total correlation**

    TC(c | z) = sum_i H(c_i | z) - H(c | z) >= 0.                        (2)

TC(c|z) is the *irreducible* cost of the factorized head: no amount of sampler
capacity, latent geometry, or regularization can remove it, because it is a
property of the head's representable family, not of how well the latent is fit.
That is the theory this script operationalizes (see ``THEORY.md`` next to this
file).

TC(c|z) is not computable before training -- there is no z yet.  This script
therefore computes the **unconditional** data-only analogue TC(c) together with
the cardinality statistics that determine how expensive the gap is, so that a
practitioner can decide *before training anything* whether a factorized head is
going to be the binding constraint.  The relationship between the two is

    TC(c) = TC(c | z) + [ sum_i I(c_i ; z) - I(c ; z) ],                 (3)

so TC(c) upper-bounds TC(c|z) exactly when the latent explains more of the
shared structure than it creates (the usual case: z is fit to explain
covariation).  TC(c) is thus a *screening* statistic: TC(c) ~ 0 is strong
evidence that no head can help (nothing to capture), while large TC(c) means a
head *may* bind, depending on how much of it z absorbs.  This asymmetry is
stated honestly in THEORY.md and is the reason the output is a *predicted*
binding axis, not a guarantee.

WHAT IS ACTUALLY ESTIMATED
--------------------------
TC(c) = sum_i H(c_i) - H(c) needs the full joint entropy of a V-dimensional
binary vector, which is unestimable for V ~ 10^4.  We use two decomposable
surrogates over the top-K most frequent codes (K configurable, default 500 --
**this restriction is reported in every output record**):

1. ``tc_pairwise`` = sum_{i<j} I(c_i ; c_j)   (all C(K,2) visit-level pairs)

   This is the quantity the review plan names.  It is *not* in general a bound
   on TC(c): it double counts redundant pairs and misses synergy.  Its number
   of terms grows as K^2, so it is only comparable across datasets after
   normalization (below), and even then it is the weaker of the two.

2. ``tc_chowliu`` = sum over the max-weight spanning forest of I(c_i ; c_j)

   This one is a **certified lower bound**: for any tree/forest T over the
   codes, the tree-structured approximation p_T satisfies
   KL(p || p_T) = TC(c) - sum_{(i,j) in T} I(c_i;c_j) >= 0, hence

       TC(c) >= sum_{(i,j) in T} I(c_i ; c_j)  for every T,              (4)

   and Chow-Liu's maximum-weight spanning tree is the tightest such T.  It has
   K-1 edges, so it scales *linearly* in K -- which is what makes it usable as
   a cross-dataset statistic.  ``tc_chowliu`` is the headline number.

NORMALIZATION (why this particular choice)
------------------------------------------
The requirement is cross-dataset comparability, and a proxy that merely tracks V
would be circular -- V is already reported separately as the other axis of the
regime map, so the dependence statistic must carry *independent* information.

We report

    TC_norm = tc_chowliu / sum_i H(c_i)   in [0, 1]                      (5)

"the certified-minimum fraction of the marginal code entropy that is redundant
(shared between codes) rather than independent."  Rationale:

* ``TC(c) <= sum_i H(c_i)`` always (since H(c) >= 0), so the *true* ratio lives
  in [0,1] and TC_norm is a lower bound on it.  It is a genuine fraction, not
  an arbitrary rescaling.
* Numerator and denominator both have Theta(K) terms, so the ratio is stable in
  K (a K-sweep is reported so the reader can check this rather than trust it).
* It is invariant to the *unit* of information and to how many codes you look
  at, and it does not mechanically increase with V: a corpus with 10^4 codes
  that are mutually independent scores 0, and a corpus with 20 codes that always
  co-occur in blocks scores near 1.  That is exactly the decoupling from V that
  makes (V, TC_norm) a two-dimensional regime map rather than one axis twice.

For completeness we also emit ``tc_norm_pairwise`` = tc_pairwise / sum_i H(c_i)
(the literal quantity named in the plan; it can exceed 1 and grows with K, so it
is reported but not used for the decision rule) and per-code / per-visit
rescalings (``excess_mi_per_code``, ``tc_*_per_code_in_visit``).

A fixed top-K is *not* coverage-matched across corpora -- top-500 is 100% of
Synthea's code occurrences but only ~80% of MIMIC-III's -- which biases any
*absolute* (bits) comparison against the high-cardinality corpora.  Every
quantity is therefore additionally reported at the smallest K covering >=99% of
occurrences (``*_cov`` fields, and ``tc_bits_per_visit``).  Use ``tc_norm`` to
compare dependence *intensity* and ``tc_bits_per_visit`` to compare the
*magnitude* eq. (2) actually charges; on the shipped corpora these two order the
datasets differently, and that difference is a finding, not a bug (see THEORY.md
section 6).

HONEST LIMITATIONS (do not oversell this number)
------------------------------------------------
* It is TC(c), **not** TC(c|z).  It conditions on nothing.  See eq. (3): a
  latent that absorbs all shared structure would leave TC(c|z)=0 while TC(c) is
  large.  This is a screen, not a measurement of the head's actual loss.
* ``tc_chowliu`` is a *lower* bound and often a loose one: a tree captures at
  most K-1 of the C(K,2) dependencies.  Datasets whose dependence is diffuse
  (many weak pairs) are underestimated relative to datasets with a few strong
  blocks.
* Higher-order (3-way and up) interactions are invisible to both surrogates.
* Restricted to the top-K codes by document frequency; the long tail -- which is
  precisely where a factorized head's failure is most visible -- is excluded for
  tractability.  ``top_k_occurrence_coverage`` says how much was kept.
* Plug-in mutual information is positively biased.  We apply a Miller-Madow
  correction and, in addition, report a **marginal-preserving permutation null**
  (each code column shuffled independently across visits): the null is the
  estimator's own floor, and ``*_excess_over_null`` is the honest signal.
* Visits are treated as i.i.d. samples; within-patient correlation inflates the
  effective sample size assumption.  Use ``--split train`` if you want the
  statistic computed only on training patients.

Usage
-----
    python paper1/tools/data_diagnostic.py --dataset mimic
    python paper1/tools/data_diagnostic.py --all --out results/eval/data_diagnostics.csv
    python paper1/tools/data_diagnostic.py --dataset eicu --top-k 1000 --json out.json

Part of the released tool set (review-response items R8 / N4 / N5).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from run_benchmark import load_dataset  # noqa: E402

# ---------------------------------------------------------------------------
# R7 KNEE CONSTANTS -- PROVISIONAL, NOT CALIBRATED.
# ---------------------------------------------------------------------------
# TODO(R7): these are placeholders.  The cardinality-ladder experiment (review
# plan item R7: MIMIC-III restricted to top-V codes, V in {32,128,512,2048,full},
# AR head vs focal head at each rung) has NOT been run.  When it has, replace the
# two numbers below with the fitted knee and set ``calibrated`` to True and
# ``source`` to the CSV the fit came from.  Nothing else in this file needs to
# change -- every decision-rule call reads KNEE.
#
# Provisional values and where they come from:
#   V:        512 -- the middle rung of the planned ladder, i.e. deliberately
#             the rung whose outcome is unknown.  A placeholder, not an estimate.
#   TC_NORM:  0.020 -- a "dependence is non-trivial at all" floor, not a fitted
#             boundary.  It is ~17x the largest TC_norm produced by this script's
#             own marginal-preserving permutation null on the shipped corpora
#             (max 0.0012) and ~4x below the smallest value any real corpus
#             attains (MIMIC-III, 0.082).  It therefore separates "measurable
#             dependence" from "estimator noise" and nothing more.
#
# HONEST STATUS ON THE SHIPPED CORPORA (read this before quoting the rule):
# all four EHR corpora clear the TC_NORM floor by a wide margin (0.082-0.346),
# so the conjunctive rule below is currently discriminating *entirely on V*.
# Worse, TC_norm is presently *anti*-correlated with V across these corpora
# (Synthea 0.346 > eICU 0.165 > MIMIC-IV 0.099 > MIMIC-III 0.082) because the
# small-vocabulary corpora have rigid code blocks.  The dependence axis is thus
# untested as a discriminator, and R7's cardinality ladder -- which holds the
# corpus fixed while varying V, decoupling the two axes -- is what has to
# calibrate it.  See THEORY.md, "What the numbers already say".
KNEE = {
    "V": 512,
    "TC_NORM": 0.020,
    # Residual within-visit dependence (bits per visit) that a K-step
    # joint-capable decoder is allowed to leave unmodelled.  Enters only through
    # eq. (8) of THEORY.md, G(K) ~ G(1)/K, giving K_min ~ TC_bits / TOL_BITS.
    # TODO(R8b): provisional.  The unmasking-step sweep (MDLM over codes at
    # K in {1,2,4,8,16,...} on MIMIC, co-occurrence Pearson vs 1/K) is what
    # calibrates this: TOL_BITS is the residual at the K where the metric first
    # reaches the AR band.  1.0 bit/visit is a placeholder, not a measurement.
    "TOL_BITS": 1.0,
    "calibrated": False,
    "source": "provisional (pre-R7/R8b); see TODO markers in paper1/tools/data_diagnostic.py",
}

# Default number of codes retained for the pairwise/Chow-Liu estimators.
DEFAULT_TOP_K = 500
# Extra values of K reported as a sensitivity sweep (capped at V and top_k).
K_SWEEP = (64, 128, 256)
# A fixed top-K is *not* coverage-matched across datasets: top-500 is 100% of
# Synthea's occurrences but only ~80% of MIMIC-III's, which biases every
# absolute (bits) comparison against the high-cardinality corpora.  We therefore
# additionally report every quantity at the smallest K covering this fraction of
# code occurrences, capped at MAX_K_COVERAGE for tractability.
COVERAGE_TARGET = 0.99
MAX_K_COVERAGE = 4000

_LN2 = math.log(2.0)

# Datasets shipped in ``data/``.  ``--all`` iterates this in this order.
ALL_DATASETS = [
    "mimic",
    "mimic_iv",
    "eicu",
    "synthea_covid_10k",
    "ArticularyWordRecognition",
    "Epilepsy",
    "FingerMovements",
    "Libras",
    "config0",
    "config1",
    "config2",
    "config3",
]


# ---------------------------------------------------------------------------
# information-theoretic primitives
# ---------------------------------------------------------------------------

def _binary_entropy(p: np.ndarray) -> np.ndarray:
    """H(Bernoulli(p)) in bits, elementwise, with 0 log 0 = 0."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q = 1.0 - p
    out = np.zeros_like(p)
    m = p > 0
    out[m] -= p[m] * np.log2(p[m])
    m = q > 0
    out[m] -= q[m] * np.log2(q[m])
    return out


def _cell_term(n: np.ndarray, row: np.ndarray, col: np.ndarray, N: float) -> np.ndarray:
    """(n/N) * log2( n*N / (row*col) ), with the 0-count convention 0."""
    out = np.zeros_like(n, dtype=np.float64)
    m = (n > 0) & (row > 0) & (col > 0)
    out[m] = (n[m] / N) * np.log2((n[m] * N) / (row[m] * col[m]))
    return out


def pairwise_mutual_information(X, N: int, bias_correct: bool = True):
    """Visit-level pairwise MI (bits) for every pair of binary code indicators.

    ``X`` is an (N_visits x K) sparse 0/1 matrix.  Returns a dense symmetric
    (K x K) matrix with a zero diagonal.  Uses the exact 2x2 contingency table
    per pair (all four cells), plus an optional Miller-Madow bias correction

        bias ~= (m_hat - r_hat - s_hat + 1) / (2 N ln 2)

    with m_hat/r_hat/s_hat the number of *occupied* joint/row/column cells.
    The plug-in MI estimator is positively biased; without this correction the
    C(K,2) sum accumulates ~C(K,2)/(2 N ln 2) bits of pure noise, which for
    K=500 and N=5e4 is over a bit -- comparable to the signal.
    """
    n11 = np.asarray((X.T @ X).todense(), dtype=np.float64)
    ni = np.asarray(X.sum(axis=0), dtype=np.float64).ravel()
    Nf = float(N)

    n10 = ni[:, None] - n11
    n01 = ni[None, :] - n11
    n00 = Nf - n11 - n10 - n01
    np.clip(n00, 0.0, None, out=n00)

    r1 = np.broadcast_to(ni[:, None], n11.shape)
    r0 = np.broadcast_to((Nf - ni)[:, None], n11.shape)
    c1 = np.broadcast_to(ni[None, :], n11.shape)
    c0 = np.broadcast_to((Nf - ni)[None, :], n11.shape)

    mi = (
        _cell_term(n11, r1, c1, Nf)
        + _cell_term(n10, r1, c0, Nf)
        + _cell_term(n01, r0, c1, Nf)
        + _cell_term(n00, r0, c0, Nf)
    )

    if bias_correct:
        m_hat = (n11 > 0).astype(np.float64)
        m_hat += (n10 > 0)
        m_hat += (n01 > 0)
        m_hat += (n00 > 0)
        r_hat = ((ni > 0).astype(np.float64) + (Nf - ni > 0))[:, None]
        s_hat = ((ni > 0).astype(np.float64) + (Nf - ni > 0))[None, :]
        mi = mi - (m_hat - r_hat - s_hat + 1.0) / (2.0 * Nf * _LN2)

    np.fill_diagonal(mi, 0.0)
    return mi


def chow_liu_forest_weight(mi: np.ndarray) -> float:
    """Sum of MI over the maximum-weight spanning forest (positive edges only).

    By eq. (4) this is a certified lower bound on TC(c) when the MI estimates
    are exact: for any forest F, TC(c) >= sum_{(i,j) in F} I(c_i;c_j), because
    the tree-structured approximation's KL divergence is exactly the slack.
    Dropping non-positive edges keeps it a valid (only looser) bound.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    w = np.clip(mi, 0.0, None)
    if w.shape[0] < 2 or not np.any(w > 0):
        return 0.0
    # maximum spanning tree == minimum spanning tree on negated weights
    neg = csr_matrix(np.triu(-w, k=1))
    mst = minimum_spanning_tree(neg)
    edges = -np.asarray(mst[mst.nonzero()]).ravel()
    return float(edges[edges > 0].sum())


# ---------------------------------------------------------------------------
# dataset -> per-visit code sets
# ---------------------------------------------------------------------------

def _visit_code_sets(name: str, data_root: str, split: str = "all"):
    """Return (list_of_code_lists, n_patients, multicat_col, meta_note)."""
    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = load_dataset(name, data_root)

    note = ""
    if split == "train":
        ids_path = Path(data_root) / name / "train_patient_ids.txt"
        if ids_path.exists():
            keep = set(ids_path.read_text().split())
            before = len(df)
            df = df[df[seq_key].astype(str).isin(keep)]
            note = f"restricted to {len(df)}/{before} visits from train_patient_ids.txt"
        else:
            note = "split=train requested but no train_patient_ids.txt; used all visits"

    vpp = df.groupby(seq_key).size().to_numpy()
    if not multicat_cols:
        return None, vpp, None, note, len(df)

    col = multicat_cols[0]
    if len(multicat_cols) > 1:
        note = (note + "; " if note else "") + (
            f"{len(multicat_cols)} multi-categorical columns "
            f"{multicat_cols}; diagnostic computed on '{col}'"
        )
    sets = [list(dict.fromkeys(v)) if isinstance(v, (list, tuple)) else []
            for v in df[col].tolist()]
    return sets, vpp, col, note, len(df)


# ---------------------------------------------------------------------------
# decision rule
# ---------------------------------------------------------------------------

def predict_binding_axis(V: int, tc_norm: float, mean_codes_per_visit: float,
                         tc_bits: float = 0.0) -> dict:
    """Map (V, TC_norm) -> predicted binding design axis.

    Reads the module-level ``KNEE``.  Until R7 has run, ``KNEE['calibrated']``
    is False and every consumer of this output is expected to say so.

    Also returns ``predicted_min_joint_capability`` -- the R8b generalization:
    the head axis is a *spectrum* of joint capability, not a binary.  Within one
    denoising step a masked-diffusion LM emits tokens conditionally
    independently (exactly the factorization eq. (1) penalizes) and recovers
    joint structure only across K refinement steps, so the ladder is

        single-step factorized (sigmoid head)  ->  K-step masked diffusion
            ->  fully autoregressive (K = codes per visit).

    Under the uniform-spread heuristic of THEORY.md eq. (8) the residual
    within-step dependence falls as G(K) ~ G(1)/K, so the step budget needed to
    push the residual below a tolerance of KNEE['TOL_BITS'] bits per visit is
    K_min ~ ceil(tc_bits / TOL_BITS), capped at the mean codes per visit (at
    which point the schedule is already fully autoregressive).  ``tc_bits``
    should be the coverage-matched Chow-Liu bound (``tc_bits_per_visit``), i.e.
    the *magnitude* eq. (2) charges -- not the normalized intensity, which
    carries no bits and therefore cannot set a step budget.
    """
    high_V = V >= KNEE["V"]
    high_tc = tc_norm >= KNEE["TC_NORM"]
    axis = "decoder-head-bound" if (high_V and high_tc) else "geometry/sampler-bound"

    if V <= 0 or not (high_V and high_tc):
        k_min = 1
    else:
        tol = KNEE["TOL_BITS"]
        k_min = int(math.ceil(tc_bits / tol)) if tol > 0 else 1
        k_min = max(1, min(k_min, int(max(1, round(mean_codes_per_visit)))))

    if k_min <= 1:
        cap = "single-step factorized head is adequate"
    elif k_min >= max(2, int(round(mean_codes_per_visit))):
        cap = "fully joint decoder (autoregressive over codes)"
    else:
        cap = f"joint-capable decoder: AR, or masked diffusion with K >= {k_min} refinement steps"

    return {
        "predicted_binding_axis": axis,
        "predicted_min_joint_capability": cap,
        "predicted_min_refinement_steps": k_min,
        "rule": "decoder-head-bound iff V >= KNEE.V and TC_norm >= KNEE.TC_NORM",
        "knee_V": KNEE["V"],
        "knee_TC_norm": KNEE["TC_NORM"],
        "knee_tol_bits": KNEE["TOL_BITS"],
        "knee_calibrated": KNEE["calibrated"],
        "knee_source": KNEE["source"],
        "V_margin": (V / KNEE["V"]) if KNEE["V"] else float("nan"),
        "TC_norm_margin": (tc_norm / KNEE["TC_NORM"]) if KNEE["TC_NORM"] else float("nan"),
    }


# ---------------------------------------------------------------------------
# main diagnostic
# ---------------------------------------------------------------------------

def diagnose(name: str,
             data_root: str = "data",
             top_k: int = DEFAULT_TOP_K,
             split: str = "all",
             seed: int = 0,
             k_sweep: bool = True,
             null: bool = True) -> dict:
    """Compute the full diagnostic record for one dataset. Returns a dict."""
    from scipy.sparse import csc_matrix

    t0 = time.time()
    sets, vpp, col, note, n_visits = _visit_code_sets(name, data_root, split)
    n_patients = int(len(vpp))

    rec = {
        "dataset": name,
        "split": split,
        "n_patients": n_patients,
        "n_visits": n_visits,
        "visits_per_patient_mean": float(vpp.mean()) if n_patients else float("nan"),
        "visits_per_patient_median": float(np.median(vpp)) if n_patients else float("nan"),
        "visits_per_patient_max": int(vpp.max()) if n_patients else 0,
        "multicat_column": col,
        "notes": note,
    }

    # ---- datasets with no multi-hot column -------------------------------
    if sets is None:
        rec.update({
            "has_multihot": False,
            "V": 0,
            "V_eff": 0.0,
            "V_eff_df": 0.0,
            "codes_per_visit_mean": 0.0,
            "codes_per_visit_median": 0.0,
            "codes_per_visit_max": 0,
            "top_k": 0,
            "top_k_occurrence_coverage": float("nan"),
            "sum_marginal_entropy_bits": 0.0,
            "tc_pairwise_bits": 0.0,
            "tc_chowliu_bits": 0.0,
            "tc_pairwise_null_bits": 0.0,
            "tc_chowliu_null_bits": 0.0,
            "tc_pairwise_excess_over_null": 0.0,
            "tc_chowliu_excess_over_null": 0.0,
            "tc_norm": 0.0,
            "tc_norm_pairwise": 0.0,
            "excess_mi_per_code_bits": 0.0,
            "tc_chowliu_per_code_in_visit_bits": 0.0,
            "mean_abs_pairwise_mi_bits": 0.0,
            "k_at_coverage": 0,
            "coverage_target": COVERAGE_TARGET,
            "coverage_achieved": float("nan"),
            "tc_chowliu_bits_cov": 0.0,
            "tc_pairwise_bits_cov": 0.0,
            "tc_norm_cov": 0.0,
            "sum_marginal_entropy_bits_cov": 0.0,
            "tc_bits_per_visit": 0.0,
            "explanation": (
                "No multi-categorical column in this dataset's metadata_v2.json: "
                "every field is numerical or single-categorical, so a visit carries "
                "no code *set* and there is no within-visit multi-hot joint to model. "
                "TC(c) is undefined; reported as 0 because the factorized-head bound "
                "of eq. (1) is vacuous here (a product over one variable is exact). "
                "The decoder-head axis cannot bind on this dataset by construction; "
                "geometry/sampler choices are the only live axes."
            ),
        })
        rec.update(predict_binding_axis(0, 0.0, 0.0))
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    rec["has_multihot"] = True

    # ---- cardinality statistics ------------------------------------------
    sizes = np.array([len(s) for s in sets], dtype=np.int64)
    from collections import Counter
    occ = Counter()      # token occurrences (== visit occurrences, sets are deduped)
    for s in sets:
        occ.update(s)
    V = len(occ)
    counts = np.array([occ[c] for c in occ], dtype=np.float64)
    order = np.argsort(-counts)
    codes = np.array(list(occ.keys()))[order]
    counts = counts[order]

    p_tok = counts / counts.sum()
    H_tok = float(-(p_tok * np.log2(p_tok)).sum())
    V_eff = float(2.0 ** H_tok)          # perplexity of the code-prevalence distribution

    df_frac = counts / max(n_visits, 1)  # document (visit) frequency
    p_df = df_frac / df_frac.sum()
    V_eff_df = float(2.0 ** (-(p_df * np.log2(p_df)).sum()))

    rec.update({
        "V": int(V),
        "V_eff": V_eff,
        "V_eff_df": V_eff_df,
        "V_eff_ratio": V_eff / V if V else float("nan"),
        "codes_per_visit_mean": float(sizes.mean()),
        "codes_per_visit_median": float(np.median(sizes)),
        "codes_per_visit_std": float(sizes.std()),
        "codes_per_visit_max": int(sizes.max()),
    })

    # ---- build the visit x code binary matrix -----------------------------
    # Built once at K_big = max(main K, coverage-matched K); because ``codes`` is
    # sorted by descending frequency, every smaller rung is a column prefix.
    K = int(min(top_k, V))
    cum = np.cumsum(counts) / counts.sum()
    K_cov = int(min(MAX_K_COVERAGE, V, int(np.searchsorted(cum, COVERAGE_TARGET) + 1)))
    K_big = max(K, K_cov)

    keep = codes[:K_big]
    idx = {c: i for i, c in enumerate(keep)}
    rows, cols_i = [], []
    for r, s in enumerate(sets):
        for c in s:
            j = idx.get(c)
            if j is not None:
                rows.append(r)
                cols_i.append(j)
    nnz = len(rows)
    X_big = csc_matrix(
        (np.ones(nnz, dtype=np.float32), (np.asarray(rows), np.asarray(cols_i))),
        shape=(n_visits, K_big),
    )
    X = X_big[:, :K] if K < K_big else X_big
    rec["top_k"] = K
    rec["top_k_occurrence_coverage"] = float(counts[:K].sum() / counts.sum())
    rec["top_k_note"] = (
        f"pairwise/Chow-Liu estimators restricted to the top-{K} codes by visit "
        f"frequency ({rec['top_k_occurrence_coverage']:.1%} of all code occurrences)"
    )

    # ---- MI, TC surrogates ------------------------------------------------
    mi = pairwise_mutual_information(X, n_visits, bias_correct=True)
    ni = np.asarray(X.sum(axis=0)).ravel()
    Hi = _binary_entropy(ni / n_visits)
    sumH = float(Hi.sum())

    iu = np.triu_indices(K, k=1)
    tc_pair = float(mi[iu].sum())
    tc_tree = chow_liu_forest_weight(mi)

    rec["sum_marginal_entropy_bits"] = sumH
    rec["tc_pairwise_bits"] = tc_pair
    rec["tc_chowliu_bits"] = tc_tree
    rec["mean_abs_pairwise_mi_bits"] = float(np.abs(mi[iu]).mean())

    # ---- marginal-preserving permutation null -----------------------------
    if null and K >= 2:
        rng = np.random.default_rng(seed)
        rows_n, cols_n = [], []
        for j in range(K):
            k_j = int(ni[j])
            if k_j <= 0:
                continue
            sel = rng.permutation(n_visits)[:k_j]
            rows_n.append(sel)
            cols_n.append(np.full(k_j, j, dtype=np.int64))
        Xn = csc_matrix(
            (np.ones(int(ni.sum()), dtype=np.float32),
             (np.concatenate(rows_n), np.concatenate(cols_n))),
            shape=(n_visits, K),
        )
        mi_n = pairwise_mutual_information(Xn, n_visits, bias_correct=True)
        rec["tc_pairwise_null_bits"] = float(mi_n[iu].sum())
        rec["tc_chowliu_null_bits"] = chow_liu_forest_weight(mi_n)
    else:
        rec["tc_pairwise_null_bits"] = 0.0
        rec["tc_chowliu_null_bits"] = 0.0

    rec["tc_pairwise_excess_over_null"] = tc_pair - rec["tc_pairwise_null_bits"]
    rec["tc_chowliu_excess_over_null"] = tc_tree - rec["tc_chowliu_null_bits"]

    # ---- normalizations ---------------------------------------------------
    rec["tc_norm"] = (tc_tree / sumH) if sumH > 0 else float("nan")
    rec["tc_norm_pairwise"] = (tc_pair / sumH) if sumH > 0 else float("nan")
    rec["tc_norm_null"] = (rec["tc_chowliu_null_bits"] / sumH) if sumH > 0 else float("nan")
    rec["excess_mi_per_code_bits"] = tc_pair / K if K else float("nan")
    m = rec["codes_per_visit_mean"]
    rec["tc_chowliu_per_code_in_visit_bits"] = (tc_tree / m) if m > 0 else float("nan")
    rec["tc_pairwise_per_code_in_visit_bits"] = (tc_pair / m) if m > 0 else float("nan")

    # ---- K sensitivity sweep ---------------------------------------------
    if k_sweep:
        sweep = {}
        for kk in K_SWEEP:
            if kk >= K:
                continue
            Xk = X[:, :kk]
            mik = pairwise_mutual_information(Xk, n_visits, bias_correct=True)
            nik = np.asarray(Xk.sum(axis=0)).ravel()
            sH = float(_binary_entropy(nik / n_visits).sum())
            tw = chow_liu_forest_weight(mik)
            iuk = np.triu_indices(kk, k=1)
            sweep[str(kk)] = {
                "tc_chowliu_bits": tw,
                "tc_norm": (tw / sH) if sH > 0 else float("nan"),
                "tc_pairwise_bits": float(mik[iuk].sum()),
                "tc_norm_pairwise": (float(mik[iuk].sum()) / sH) if sH > 0 else float("nan"),
            }
        sweep[str(K)] = {
            "tc_chowliu_bits": tc_tree,
            "tc_norm": rec["tc_norm"],
            "tc_pairwise_bits": tc_pair,
            "tc_norm_pairwise": rec["tc_norm_pairwise"],
        }
        rec["k_sweep"] = sweep
        ks = sorted(int(k) for k in sweep)
        vals = [sweep[str(k)]["tc_norm"] for k in ks]
        rec["tc_norm_k_stability"] = (
            (max(vals) - min(vals)) / max(1e-12, np.mean(vals)) if len(vals) > 1 else 0.0
        )

    # ---- coverage-matched rung -------------------------------------------
    # A fixed top-K is not comparable across corpora (top-500 is 100% of
    # Synthea but ~80% of MIMIC-III), so any *absolute* bits comparison must be
    # made at matched occurrence coverage.  These fields are the ones to use
    # when ranking datasets by the magnitude of the factorized head's penalty.
    rec["k_at_coverage"] = K_cov
    rec["coverage_target"] = COVERAGE_TARGET
    rec["coverage_achieved"] = float(counts[:K_cov].sum() / counts.sum())
    if K_cov == K:
        rec["tc_chowliu_bits_cov"] = tc_tree
        rec["tc_pairwise_bits_cov"] = tc_pair
        rec["tc_norm_cov"] = rec["tc_norm"]
        rec["sum_marginal_entropy_bits_cov"] = sumH
    else:
        Xc = X_big[:, :K_cov]
        mic = pairwise_mutual_information(Xc, n_visits, bias_correct=True)
        nic = np.asarray(Xc.sum(axis=0)).ravel()
        sHc = float(_binary_entropy(nic / n_visits).sum())
        twc = chow_liu_forest_weight(mic)
        iuc = np.triu_indices(K_cov, k=1)
        rec["tc_chowliu_bits_cov"] = twc
        rec["tc_pairwise_bits_cov"] = float(mic[iuc].sum())
        rec["tc_norm_cov"] = (twc / sHc) if sHc > 0 else float("nan")
        rec["sum_marginal_entropy_bits_cov"] = sHc
        del mic
    rec["tc_bits_per_visit"] = rec["tc_chowliu_bits_cov"]

    rec["estimator"] = "plug-in MI with Miller-Madow bias correction; bits"
    rec["explanation"] = (
        f"TC_norm = {rec['tc_norm']:.4f}: at least {rec['tc_norm']:.1%} of the "
        f"marginal entropy of the top-{K} codes is shared (redundant) rather than "
        f"independent, per the Chow-Liu certified lower bound on TC(c). This is "
        f"the data-only, pre-training stand-in for TC(c|z) -- see THEORY.md for "
        f"why it screens rather than measures."
    )
    rec.update(predict_binding_axis(V, rec["tc_norm"], rec["codes_per_visit_mean"],
                                    tc_bits=rec["tc_bits_per_visit"]))
    rec["elapsed_sec"] = round(time.time() - t0, 2)
    return rec


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "dataset", "split", "has_multihot", "n_patients", "n_visits",
    "visits_per_patient_mean", "visits_per_patient_median",
    "visits_per_patient_max", "multicat_column",
    "V", "V_eff", "V_eff_df", "V_eff_ratio",
    "codes_per_visit_mean", "codes_per_visit_median", "codes_per_visit_std",
    "codes_per_visit_max",
    "top_k", "top_k_occurrence_coverage", "sum_marginal_entropy_bits",
    "tc_pairwise_bits", "tc_chowliu_bits",
    "tc_pairwise_null_bits", "tc_chowliu_null_bits",
    "tc_pairwise_excess_over_null", "tc_chowliu_excess_over_null",
    "tc_norm", "tc_norm_pairwise", "tc_norm_null", "tc_norm_k_stability",
    "k_at_coverage", "coverage_target", "coverage_achieved",
    "tc_chowliu_bits_cov", "tc_pairwise_bits_cov", "tc_norm_cov",
    "sum_marginal_entropy_bits_cov", "tc_bits_per_visit",
    "excess_mi_per_code_bits", "tc_chowliu_per_code_in_visit_bits",
    "tc_pairwise_per_code_in_visit_bits", "mean_abs_pairwise_mi_bits",
    "predicted_binding_axis", "predicted_min_joint_capability",
    "predicted_min_refinement_steps",
    "knee_V", "knee_TC_norm", "knee_tol_bits", "knee_calibrated", "knee_source",
    "estimator", "elapsed_sec", "notes",
]


def print_summary(rec: dict) -> None:
    w = 34
    print("=" * 74)
    print(f"  DATA DIAGNOSTIC : {rec['dataset']}   (split={rec['split']})")
    print("=" * 74)
    if not rec.get("has_multihot", False):
        print(f"  {'multi-hot column':<{w}} NONE")
        print(f"  {'n_patients':<{w}} {rec['n_patients']:,}")
        print(f"  {'n_visits (rows)':<{w}} {rec['n_visits']:,}")
        print(f"  {'V (vocabulary)':<{w}} 0")
        print(f"  {'TC proxy':<{w}} 0  (undefined -- see below)")
        print()
        print("  " + rec["explanation"])
        print()
        print(f"  {'predicted binding axis':<{w}} {rec['predicted_binding_axis']}")
        print(f"  {'min joint capability':<{w}} {rec['predicted_min_joint_capability']}")
        print("=" * 74)
        return

    print(f"  {'multi-hot column':<{w}} {rec['multicat_column']}")
    print(f"  {'n_patients':<{w}} {rec['n_patients']:,}")
    print(f"  {'n_visits':<{w}} {rec['n_visits']:,}")
    print(f"  {'visits / patient (mean)':<{w}} {rec['visits_per_patient_mean']:.2f}")
    print(f"  {'codes / visit (mean, median, max)':<{w}} "
          f"{rec['codes_per_visit_mean']:.2f}, "
          f"{rec['codes_per_visit_median']:.0f}, {rec['codes_per_visit_max']}")
    print("  " + "-" * 70)
    print(f"  {'V   (raw cardinality)':<{w}} {rec['V']:,}")
    print(f"  {'V_eff (2^H of code prevalence)':<{w}} {rec['V_eff']:.1f}  "
          f"({rec['V_eff_ratio']:.1%} of V -- long-tail discount)")
    print("  " + "-" * 70)
    print(f"  {'top-K used':<{w}} {rec['top_k']} "
          f"({rec['top_k_occurrence_coverage']:.1%} of code occurrences)")
    print(f"  {'sum_i H(c_i)  [bits]':<{w}} {rec['sum_marginal_entropy_bits']:.2f}")
    print(f"  {'TC_pairwise   [bits]':<{w}} {rec['tc_pairwise_bits']:.3f}   "
          f"(null {rec['tc_pairwise_null_bits']:.3f})")
    print(f"  {'TC_chowliu    [bits]  (LOWER BOUND)':<{w}} {rec['tc_chowliu_bits']:.3f}   "
          f"(null {rec['tc_chowliu_null_bits']:.3f})")
    print(f"  {'TC_norm = TC_chowliu / sum_i H':<{w}} {rec['tc_norm']:.4f}")
    print(f"  {'TC_norm_pairwise':<{w}} {rec['tc_norm_pairwise']:.4f}")
    print(f"  {'excess MI per code [bits]':<{w}} {rec['excess_mi_per_code_bits']:.4f}")
    print("  " + "-" * 70)
    print(f"  coverage-matched rung (fair absolute comparison across corpora):")
    print(f"  {'  K at >=' + format(rec['coverage_target'], '.0%') + ' coverage':<{w}} "
          f"{rec['k_at_coverage']} (achieved {rec['coverage_achieved']:.1%})")
    print(f"  {'  TC_chowliu [bits/visit]':<{w}} {rec['tc_bits_per_visit']:.3f}   "
          f"<- magnitude the KL bound charges")
    print(f"  {'  TC_norm at that K':<{w}} {rec['tc_norm_cov']:.4f}")
    if "tc_norm_k_stability" in rec:
        print(f"  {'TC_norm spread over K sweep':<{w}} "
              f"{rec['tc_norm_k_stability']:.1%}  (K in {sorted(int(k) for k in rec['k_sweep'])})")
    print("  " + "-" * 70)
    print(f"  {'PREDICTED BINDING AXIS':<{w}} {rec['predicted_binding_axis']}")
    print(f"  {'min joint capability':<{w}} {rec['predicted_min_joint_capability']}")
    print(f"  {'knee (V, TC_norm)':<{w}} ({rec['knee_V']}, {rec['knee_TC_norm']})"
          f"  CALIBRATED={rec['knee_calibrated']}")
    if not rec["knee_calibrated"]:
        print("  !! knee is PROVISIONAL (R7 cardinality ladder not yet run); "
              "the axis prediction above is indicative only.")
    if rec.get("notes"):
        print(f"  notes: {rec['notes']}")
    print("=" * 74)


def to_markdown(records: list) -> str:
    hdr = ("| dataset | n_patients | n_visits | visits/pt | codes/visit (mean / med) | "
           "V | V_eff | TC_pairwise (bits) | TC_chowliu (bits) | TC_norm | "
           "TC bits/visit @cov | predicted axis |")
    sep = "|" + "---|" * 12
    lines = [hdr, sep]
    for r in records:
        if not r.get("has_multihot", False):
            lines.append(
                f"| {r['dataset']} | {r['n_patients']:,} | {r['n_visits']:,} | "
                f"{r['visits_per_patient_mean']:.2f} | - | 0 | - | - | - | - | - | "
                f"{r['predicted_binding_axis']} (no multi-hot column) |")
            continue
        lines.append(
            f"| {r['dataset']} | {r['n_patients']:,} | {r['n_visits']:,} | "
            f"{r['visits_per_patient_mean']:.2f} | "
            f"{r['codes_per_visit_mean']:.2f} / {r['codes_per_visit_median']:.0f} | "
            f"{r['V']:,} | {r['V_eff']:.0f} | "
            f"{r['tc_pairwise_bits']:.2f} | {r['tc_chowliu_bits']:.3f} | "
            f"{r['tc_norm']:.4f} | "
            f"{r['tc_bits_per_visit']:.3f} (K={r['k_at_coverage']}) | "
            f"{r['predicted_binding_axis']} |")
    k = records[0] if records else {}
    lines.append("")
    lines.append(
        f"`TC_pairwise`, `TC_chowliu` and `TC_norm` are computed on the top-"
        f"{k.get('top_k', DEFAULT_TOP_K)} codes by visit frequency (per dataset, capped "
        "at V); MI is plug-in with a Miller-Madow bias correction, in bits. "
        "`TC_chowliu` is a certified lower bound on TC(c) (max-weight spanning forest); "
        "`TC_norm = TC_chowliu / sum_i H(c_i)` is the V-decoupled *intensity* of "
        "within-visit dependence. `TC bits/visit @cov` repeats the Chow-Liu bound at "
        f"the coverage-matched K (smallest K covering >={COVERAGE_TARGET:.0%} of code "
        "occurrences, capped at "
        f"{MAX_K_COVERAGE}); that column is the *magnitude* the factorized-head KL bound "
        "charges and is the fair absolute cross-corpus comparison. Knee constants are "
        f"PROVISIONAL (V>={KNEE['V']}, TC_norm>={KNEE['TC_NORM']}) pending the R7 "
        "cardinality ladder, so the last column is indicative only.")
    return "\n".join(lines)


def selftest() -> int:
    """Validate the estimators against exactly-computable small cases.

    Checks, on K=8 binary variables whose full 2^8 joint can be enumerated:
      1. independent variables       -> TC ~ 0 and the Chow-Liu forest ~ 0;
      2. two perfectly-copied blocks -> the Chow-Liu forest recovers ~ the
         known TC (4 duplicated pairs = 4 x H(p) bits);
      3. the certified bound eq. (4): chow_liu_forest_weight <= exact TC, on
         random dependent data.
    """
    from scipy.sparse import csc_matrix

    rng = np.random.default_rng(0)
    N, Kv = 200_000, 8
    ok = True

    def exact_tc(Z):
        # Z: N x Kv 0/1 -> exact TC via enumeration of the 2^Kv joint.
        code = (Z * (1 << np.arange(Kv))).sum(1)
        cnt = np.bincount(code, minlength=1 << Kv).astype(float)
        p = cnt[cnt > 0] / cnt.sum()
        H_joint = float(-(p * np.log2(p)).sum())
        return float(_binary_entropy(Z.mean(0)).sum()) - H_joint

    def est(Z):
        X = csc_matrix(Z.astype(np.float32))
        mi = pairwise_mutual_information(X, N, bias_correct=True)
        return chow_liu_forest_weight(mi), float(mi[np.triu_indices(Kv, 1)].sum())

    # 1. independent
    Z = (rng.random((N, Kv)) < 0.3).astype(np.int8)
    tc = exact_tc(Z)
    tree, pair = est(Z)
    print(f"[1] independent    exact TC={tc:+.4f}  chowliu={tree:+.4f}  pairwise={pair:+.4f}")
    if abs(tc) > 0.01 or abs(tree) > 0.01:
        print("    FAIL: independent data should give ~0"); ok = False

    # 2. four duplicated pairs: TC == 4 * H(0.3)
    B = (rng.random((N, 4)) < 0.3).astype(np.int8)
    Z = np.concatenate([B, B], axis=1)
    tc = exact_tc(Z)
    tree, pair = est(Z)
    want = 4 * float(_binary_entropy(np.array([0.3]))[0])
    print(f"[2] 4 copied pairs exact TC={tc:.4f}  expected={want:.4f}  "
          f"chowliu={tree:.4f}  pairwise={pair:.4f}")
    if abs(tc - want) > 0.02 or abs(tree - want) > 0.02:
        print("    FAIL: Chow-Liu forest should recover the block TC"); ok = False

    # 3. bound must hold on random dependent data
    for trial in range(5):
        L = rng.random((3, Kv)) * 3.0
        U = (rng.random((N, 3)) < 0.4).astype(np.float64)
        logit = U @ L - 1.5
        Z = (rng.random((N, Kv)) < 1.0 / (1.0 + np.exp(-logit))).astype(np.int8)
        tc = exact_tc(Z)
        tree, _ = est(Z)
        flag = "ok" if tree <= tc + 1e-6 else "VIOLATED"
        print(f"[3.{trial}] exact TC={tc:.4f}  chowliu={tree:.4f}  bound {flag}")
        if tree > tc + 1e-6:
            ok = False

    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", "-d", action="append", default=None,
                    help="dataset name resolvable by run_benchmark.load_dataset "
                         "(repeatable)")
    ap.add_argument("--all", action="store_true", help=f"run all of {ALL_DATASETS}")
    ap.add_argument("--data-root", default=str(_REPO_ROOT / "data"))
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--split", choices=("all", "train"), default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-null", action="store_true",
                    help="skip the marginal-preserving permutation null")
    ap.add_argument("--no-k-sweep", action="store_true")
    ap.add_argument("--out", default=None, help="CSV output path (one row per dataset)")
    ap.add_argument("--json", default=None, help="JSON output path (full records)")
    ap.add_argument("--markdown", default=None, help="Markdown table output path")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="validate the estimators on exactly-computable cases and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    names = list(args.dataset or [])
    if args.all or not names:
        names = ALL_DATASETS if args.all else names
    if not names:
        ap.error("give --dataset NAME (repeatable) or --all")

    records = []
    for n in names:
        if not (Path(args.data_root) / n).exists():
            print(f"[skip] {n}: not found under {args.data_root}", file=sys.stderr)
            continue
        try:
            rec = diagnose(n, args.data_root, top_k=args.top_k, split=args.split,
                           seed=args.seed, k_sweep=not args.no_k_sweep,
                           null=not args.no_null)
        except Exception as e:  # noqa: BLE001 - one bad dataset must not kill the sweep
            print(f"[fail] {n}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        records.append(rec)
        if not args.quiet:
            print_summary(rec)

    if not records:
        return 1

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(records)
        cols = [c for c in CSV_COLUMNS if c in df.columns]
        df = df[cols + [c for c in df.columns if c not in cols and c != "k_sweep"]]
        df.to_csv(out, index=False)
        print(f"[write] {out}")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(records, indent=2, default=float))
        print(f"[write] {p}")
    else:
        if len(records) == 1 and not args.out:
            print(json.dumps(records[0], indent=2, default=float))
    if args.markdown:
        p = Path(args.markdown)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(to_markdown(records) + "\n")
        print(f"[write] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
