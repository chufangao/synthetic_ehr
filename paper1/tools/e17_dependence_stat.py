"""The corpus dependence statistic ``D`` for the law ``K95 = g(m, D)`` (§2.3).

Zero GPU. Computed on the REAL training split only, so it is a property of the
corpus and is available *before* training -- which is the whole point: the rule
has to be usable to choose K before you spend the compute.

**Both pre-registered candidates are reported, neither is selected here.** The
plan names two (Chow-Liu edge-weight sum, mean pairwise phi) and requires the
choice be frozen before any K95 is seen. K95 has now been measured, so picking
between them on this side of that line would be exactly the post-hoc selection
the pre-registration exists to prevent. Both are therefore emitted, and E1.7
must report the held-out error of both plus the ``g(m)``-only fallback, adopting
``D`` only if it earns its place.

``D`` is on probation for a reason (§2.3): our own earlier measurement found
TC_norm orders these corpora *backwards*. Whether either candidate does better
is an empirical question this file only supplies the inputs for.

    conda run -n longehr python paper1/tools/e17_dependence_stat.py \
        --out results/eval/paper1_iclr/e17_dependence.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402


def chow_liu_edge_weight_sum(B, p):
    """Sum of mutual informations along the maximum-weight spanning tree.

    Chow-Liu (1968): the best tree approximation to a joint distribution is the
    maximum-weight spanning tree under pairwise mutual information. The total
    edge weight is how much dependence a tree can capture at all -- a natural
    scalar summary of "how coupled is this vocabulary".
    """
    from scipy.sparse.csgraph import minimum_spanning_tree
    n = B.shape[0]
    V = B.shape[1]
    joint = np.asarray((B.T @ B).todense(), dtype=float) / n          # P(i and j)
    pi = np.asarray(p, dtype=float)
    MI = np.zeros((V, V))
    for a in (0, 1):
        for b in (0, 1):
            pa = pi if a else 1 - pi
            pb = pi if b else 1 - pi
            if a and b:
                pij = joint
            elif a and not b:
                pij = pi[:, None] - joint
            elif b and not a:
                pij = pi[None, :] - joint
            else:
                pij = 1 - pi[:, None] - pi[None, :] + joint
            denom = np.outer(pa, pb)
            with np.errstate(divide="ignore", invalid="ignore"):
                term = pij * np.log(np.where(pij > 0, pij, 1) /
                                    np.where(denom > 0, denom, 1))
            MI += np.where(pij > 0, term, 0.0)
    np.fill_diagonal(MI, 0.0)
    MI = np.clip(MI, 0, None)
    mst = minimum_spanning_tree(-MI)          # max-weight tree = min of negation
    return float(-mst.sum()), float(MI[np.triu_indices(V, 1)].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="*",
                    default=["synthea_covid_10k", "eicu", "mimic_iv", "mimic"])
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--out", default=str(REPO / "results/eval/paper1_iclr/e17_dependence.csv"))
    a = ap.parse_args(argv)

    rows = []
    for ds in a.datasets:
        df, _n, _c, multicat, seq_key, _i = load_dataset(ds, Path(a.data_dir))
        code_col = multicat[0]
        train_ids, _ = ehr_patient_split(ds, df, seq_key, data_dir=Path(a.data_dir))
        corp = cm.Corpus.from_df(df, seq_key, code_col).subset_by_subject(
            set(map(str, train_ids)))
        vc = corp.visit_counts()
        top = [c for c, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:a.top_k]]
        ci = {c: j for j, c in enumerate(top)}
        B = corp.binary_matrix(ci)
        p, C, phi = cm._cooccur(B)
        f = cm._ut(phi)
        cl_sum, mi_mean = chow_liu_edge_weight_sum(B, p)
        rows.append({
            "dataset": ds, "n_visits": len(corp), "vocab": len(vc), "top_k": len(top),
            "m_mean": float(corp.sizes.mean()), "m_max": int(corp.sizes.max()),
            # candidate 1 (plan §2.3): Chow-Liu edge-weight sum
            "D_chow_liu_sum": cl_sum,
            "D_chow_liu_per_code": cl_sum / max(len(top), 1),
            # candidate 2 (plan §2.3): mean pairwise phi of the real data
            "D_mean_abs_phi": float(np.nanmean(np.abs(f))),
            "D_mean_phi": float(np.nanmean(f)),
            "mean_pairwise_MI": mi_mean,
        })
        print(f"[e17] {ds:<20} m={rows[-1]['m_mean']:5.2f} "
              f"D_chowliu={cl_sum:8.4f} ({rows[-1]['D_chow_liu_per_code']:.5f}/code)  "
              f"D_mean|phi|={rows[-1]['D_mean_abs_phi']:.5f}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n[e17] wrote {out}")
    print("[e17] Both candidates are reported; neither is selected here. E1.7 must "
          "show held-out error for g(m,D) under EACH and for g(m) alone, and adopt "
          "D only if it reduces leave-one-corpus-out error (plan §2.3).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
