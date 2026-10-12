"""Review response E3: joint (co-occurrence) structure beyond the marginals.

For every saved cell (reference, calibrated, resampled, thinned, ...) score the
synthetic patients' code-code dependence against the real held-out TEST
patients (and, as a second reference, the real TRAIN patients):

  * raw co-occurrence  C[i,j] = P(patient carries i and j): Pearson + L1 of
    the upper triangle (marginal-confounded; reported for completeness);
  * marginal-controlled phi  (C - p_i p_j)/sqrt(p_i(1-p_i)p_j(1-p_j)):
    Pearson between upper triangles, MAE, mean |phi|. Independent per-code
    deletion/reweighting cannot repair phi, so this is the load-bearing one;
  * comorbidity log-odds ratio over the top `pairs-k` codes (Haldane 0.5):
    MAE and Pearson vs real, mean |logOR|; the release-the-marginal
    (independence) baseline has logOR == 0 so its MAE is mean |logOR_real|;
  * conditional prevalence P(b|a) MAE over the same ordered pairs.

Codes: the top `top-k` by TRAIN prevalence (LBL_DEATH included as a code).
The real-train-vs-real-test row is the noise ceiling. GPU-free, post hoc.

Usage:
  python joint_metrics.py --dataset mimic [--models gpt2 halo] [--variants ...]
      [--top-k 200] [--pairs-k 40] [--out ../results/analysis/joint_mimic.csv]
"""
from __future__ import annotations
import argparse, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

from response_common import (DEFAULT_DATA, DEFAULT_RESULTS, discover_cells,
                             load_real_sets, load_synth_records, record_sets,
                             seed_of)


def binary_matrix(sets, code_index):
    B = np.zeros((len(sets), len(code_index)), dtype=np.float32)
    for i, s in enumerate(sets):
        idx = [code_index[c] for c in s if c in code_index]
        if idx:
            B[i, idx] = 1.0
    return B


def _ut(M):
    iu = np.triu_indices(M.shape[0], k=1)
    return M[iu]


def _pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() < 1e-12 or b[m].std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def cooccur(B):
    n = B.shape[0]
    C = (B.T @ B) / max(n, 1)
    p = B.mean(0)
    return C.astype(np.float64), p.astype(np.float64)


def phi_matrix(C, p):
    den = np.sqrt(np.outer(p * (1 - p), p * (1 - p)))
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (C - np.outer(p, p)) / den
    phi[~np.isfinite(phi)] = np.nan
    return phi


def pair_stats(B, k):
    """logOR (unordered, Haldane) and P(b|a) (ordered) over the first k codes."""
    Bk = B[:, :k].astype(np.float64)
    n = Bk.shape[0]
    n11 = Bk.T @ Bk
    n1 = Bk.sum(0)
    n10 = n1[:, None] - n11
    n01 = n1[None, :] - n11
    n00 = n - n11 - n10 - n01
    with np.errstate(divide="ignore", invalid="ignore"):
        logor = np.log((n11 + .5) * (n00 + .5)) - np.log((n10 + .5) * (n01 + .5))
        pba = n11 / n1[:, None]           # P(b | a): row a, col b
    pba[~np.isfinite(pba)] = np.nan
    return _ut(logor), pba


def score(B_ref, B_syn, pairs_k):
    C_r, p_r = cooccur(B_ref)
    C_s, p_s = cooccur(B_syn)
    phi_r, phi_s = phi_matrix(C_r, p_r), phi_matrix(C_s, p_s)
    ur, us = _ut(phi_r), _ut(phi_s)
    m = np.isfinite(ur) & np.isfinite(us)
    lo_r, pba_r = pair_stats(B_ref, pairs_k)
    lo_s, pba_s = pair_stats(B_syn, pairs_k)
    off = ~np.eye(pairs_k, dtype=bool)
    pm = off & np.isfinite(pba_r) & np.isfinite(pba_s)
    return {
        "n_ref": int(B_ref.shape[0]), "n_syn": int(B_syn.shape[0]),
        "marg_pearson": _pearson(p_r, p_s),
        "cooc_corr": _pearson(_ut(C_r), _ut(C_s)),
        "cooc_l1": float(np.mean(np.abs(_ut(C_r) - _ut(C_s)))),
        "phi_corr": _pearson(ur, us),
        "phi_mae": float(np.mean(np.abs(ur[m] - us[m]))) if m.any() else float("nan"),
        "phi_abs_ref": float(np.nanmean(np.abs(ur))),
        "phi_abs_syn": float(np.nanmean(np.abs(us))),
        "phi_pairs_finite": int(m.sum()),
        "logor_mae": float(np.mean(np.abs(lo_r - lo_s))),
        "logor_corr": _pearson(lo_r, lo_s),
        "logor_abs_ref": float(np.mean(np.abs(lo_r))),
        "logor_abs_syn": float(np.mean(np.abs(lo_s))),
        "logor_mae_indep": float(np.mean(np.abs(lo_r))),
        "pba_mae": float(np.mean(np.abs(pba_r[pm] - pba_s[pm]))) if pm.any() else float("nan"),
        "pba_mae_indep": float(np.mean(np.abs(pba_r[pm] - p_r[None, :pairs_k].repeat(pairs_k, 0)[pm]))) if pm.any() else float("nan"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--pairs-k", type=int, default=40)
    ap.add_argument("--save-phi-k", type=int, default=50,
                    help="save the top-k phi matrices per cell for plotting (0 = off)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    out = args.out or (args.results_dir / "analysis" / f"joint_{args.dataset}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    phi_dir = args.results_dir / "analysis" / "phi" / args.dataset
    if args.save_phi_k:
        phi_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_sets, test_sets, code_col = load_real_sets(args.dataset, args.data_dir)
    print(f"[real] {len(train_sets)} train / {len(test_sets)} test patients "
          f"({time.time()-t0:.0f}s)")
    counts = {}
    for s in train_sets.values():
        for c in s:
            counts[c] = counts.get(c, 0) + 1
    codes = sorted(counts, key=lambda c: (-counts[c], c))[: args.top_k]
    code_index = {c: i for i, c in enumerate(codes)}
    B_tr = binary_matrix(list(train_sets.values()), code_index)
    B_te = binary_matrix(list(test_sets.values()), code_index)
    refs = {"test": B_te, "train": B_tr}

    rows = []
    ceil = score(B_te, B_tr, args.pairs_k)
    rows.append({"model": "real", "variant": "train", "variant_base": "train",
                 "seed": 0, "reference": "test", **ceil})
    print(f"[ceiling] real train vs test: phi_corr={ceil['phi_corr']:.3f} "
          f"logor_mae={ceil['logor_mae']:.3f} (indep {ceil['logor_mae_indep']:.3f})")
    if args.save_phi_k:
        k = args.save_phi_k
        for name, B in refs.items():
            C, p = cooccur(B[:, :k])
            lo, pba = pair_stats(B, args.pairs_k)
            np.savez(phi_dir / f"real__{name}.npz", phi=phi_matrix(C, p), p=p,
                     codes=np.array(codes[:k]), logor=lo, pba=pba)

    for model, vdir, path in discover_cells(args.results_dir, args.dataset,
                                            args.models, args.variants):
        t1 = time.time()
        recs = load_synth_records(path / "synth.csv", code_col=code_col)
        B_s = binary_matrix(record_sets(recs), code_index)
        base = vdir.rsplit("__s", 1)[0]
        for ref_name, B_ref in refs.items():
            r = score(B_ref, B_s, args.pairs_k)
            rows.append({"model": model, "variant": vdir, "variant_base": base,
                         "seed": seed_of(vdir), "reference": ref_name, **r})
        rt = rows[-2]  # vs test
        print(f"[{model}/{vdir}] n={B_s.shape[0]} phi_corr={rt['phi_corr']:.3f} "
              f"phi_abs={rt['phi_abs_syn']:.3f} logor_mae={rt['logor_mae']:.3f} "
              f"pba_mae={rt['pba_mae']:.3f} ({time.time()-t1:.0f}s)")
        if args.save_phi_k:
            k = args.save_phi_k
            C, p = cooccur(B_s[:, :k])
            lo, pba = pair_stats(B_s, args.pairs_k)
            np.savez(phi_dir / f"{model}__{vdir}.npz", phi=phi_matrix(C, p), p=p,
                     codes=np.array(codes[:k]), logor=lo, pba=pba)

    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        key = ["model", "variant", "reference"]
        old = old[~old.set_index(key).index.isin(df.set_index(key).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")
    summ = (df[df.reference == "test"].groupby(["model", "variant_base"])
            [["phi_corr", "phi_abs_syn", "logor_mae", "pba_mae"]].mean().round(3))
    print(summ.to_string())


if __name__ == "__main__":
    main()
