"""C7 --- does the exponent survive its own definition?

The headline rule ``K95 = 1.38 m^0.43`` rests on three stacked choices a reader
has to accept on faith: the 95% threshold, the estimator for the response the
threshold is applied to (the stratum files carry two, ``K95_phi`` and
``K95_gain``), and the saturating form selected per stratum. This script varies
the first two and refits, so the paper can say whether the exponent is stable
rather than asking to be believed.

For each threshold in {0.90, 0.95, 0.99} and each estimator in {phi, gain}:

    1. Re-read the per-stratum R(K) curves from the visit-length ladder CSVs.
    2. Re-read the budget off the same three pre-registered saturating forms
       (identical code path to ``k95_from_fit``, threshold generalised).
    3. Refit ``K_theta = a m^b`` in log-log over the resulting strata, with the
       same 2000-resample bootstrap CI on the exponent.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/refit_threshold.py \
        --ladders 'results/eval/paper1_iclr/e13_mladder_*.csv' \
        --out results/eval/paper1_iclr/c7_threshold_refit.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "scripts"))

from make_fig2_law import fit_law                                      # noqa: E402

THRESHOLDS = (0.90, 0.95, 0.99)
ESTIMATORS = {"phi": "cooccur_pearson_phi", "gain": "phi_gain_over_selfscramble"}


def budget_from_fit(ks, q, theta, forms=("coverage", "power", "exponential")):
    """``k95_from_fit`` with the threshold as an argument rather than a literal.

    Same three pre-registered forms, same winner-by-rmse selection, same read off
    a dense grid rather than off a raw crossing --- only 0.95 is generalised.
    """
    from scipy.optimize import curve_fit
    ks = np.asarray(ks, float); q = np.asarray(q, float)
    q1, qm = q[0], q[-1]
    if abs(qm - q1) < 1e-12:
        return float("nan"), None
    R = (q - q1) / (qm - q1)
    m = ks[-1]
    models = {
        "coverage": (lambda K, b: 1 - (1 - (K - 1) / (m - 1)) ** b, [1.0]),
        "power": (lambda K, c, al: 1 - c * K ** (-al), [1.0, 1.0]),
        "exponential": (lambda K, kap: 1 - np.exp(-(K - 1) / kap), [2.0]),
    }
    grid = np.linspace(1, m, 4000)
    best, best_err, best_k = None, np.inf, float("nan")
    for name in forms:
        f, p0 = models[name]
        try:
            popt, _ = curve_fit(f, ks, R, p0=p0, maxfev=20000)
        except Exception:                                              # noqa: BLE001
            continue
        err = float(np.sqrt(np.mean((f(ks, *popt) - R) ** 2)))
        if err < best_err:
            hit = grid[f(grid, *popt) >= theta]
            best, best_err = name, err
            best_k = float(hit[0]) if hit.size else float(m)
    return best_k, best


def budget_direct(ks, q, theta):
    """plan6 §8: the budget read directly off the seed-mean curve, log-linear
    interpolation inside the first grid interval that crosses ``theta``."""
    from make_iclr_figs import k95_direct
    return k95_direct(ks, q, theta)["K95"], "direct"


def read_budget(ks, q, theta, protocol="direct"):
    """Dispatch on the reading protocol; every refit script takes ``--protocol``."""
    if protocol == "direct":
        return budget_direct(ks, q, theta)
    if protocol == "fitted":
        return budget_from_fit(ks, q, theta)
    raise ValueError(f"unknown budget protocol {protocol!r}")


def strata_points(ladder_files, col, theta, protocol="direct"):
    """One (corpus, band, m, budget) point per visit-length stratum."""
    pts = []
    for f in ladder_files:
        ds = re.sub(r"^e13_mladder_", "", Path(f).stem)
        df = pd.read_csv(f)
        if col not in df.columns:
            continue
        for band, g in df.groupby("band"):
            agg = (g.groupby("K")
                    .agg(q=(col, "mean"), m=("m_band_mean", "first"))
                    .reset_index().sort_values("K"))
            if len(agg) < 3 or not np.isfinite(agg.q).all():
                continue
            k, winner = read_budget(agg.K.to_numpy(), agg.q.to_numpy(), theta, protocol)
            pts.append({"dataset": ds, "band": band, "m": float(agg.m.iloc[0]),
                        "budget": k, "winner": winner})
    return pd.DataFrame(pts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ladders", nargs="+",
                    default=[str(REPO / "results/eval/paper1_iclr/e13_mladder_*.csv")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct")
    a = ap.parse_args(argv)

    # The two training-seed re-runs of MIMIC-III (_ts1, _ts2) are E5.3's
    # control, not extra bands: the rule is fitted on the 28 bands of the four
    # corpora, as refit_bands.py and band_heterogeneity.py already enforce.
    files = sorted({f for p in a.ladders for f in glob.glob(p)
                    if not f.endswith("_k95.csv") and not f.endswith("_fitted.csv")
                    and "_ts" not in Path(f).stem})
    if not files:
        raise SystemExit(f"no ladder CSVs matched {a.ladders}")
    print(f"[c7] ladders: {[Path(f).name for f in files]}")

    rows, points = [], []
    for est, col in ESTIMATORS.items():
        for theta in THRESHOLDS:
            pts = strata_points(files, col, theta, a.protocol)
            law = fit_law(pts.m, pts.budget)
            rows.append({"estimator": est, "threshold": theta, "protocol": a.protocol,
                         "n_strata": law["n"], "a": law["a"], "b": law["b"],
                         "b_lo": law["b_ci"][0], "b_hi": law["b_ci"][1],
                         "rmse_log": law["rmse_log"],
                         "budget_at_m_2_14": law["a"] * 2.14 ** law["b"],
                         "budget_at_m_11_82": law["a"] * 11.82 ** law["b"]})
            pts = pts.assign(estimator=est, threshold=theta)
            points.append(pts)
            print(f"[c7] {est:<5} theta={theta:.2f}  n={law['n']:>2}  "
                  f"a={law['a']:.3f}  b={law['b']:.3f} "
                  f"[{law['b_ci'][0]:.2f}, {law['b_ci'][1]:.2f}]  "
                  f"rmse(log)={law['rmse_log']:.3f}")

    res = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    pd.concat(points).to_csv(out.with_name(out.stem + "_points.csv"), index=False)

    print("\n[c7] exponent across all six (threshold, estimator) settings")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    b = res.b.to_numpy()
    print(f"\n[c7] exponent range {b.min():.3f}--{b.max():.3f}; "
          f"every setting's own 95% CI covers "
          f"{'yes' if ((res.b_lo <= 0.5) & (res.b_hi >= 0.5)).all() else 'NO'} "
          f"the value 1/2, and excludes 0 "
          f"{'everywhere' if (res.b_lo > 0).all() else 'NOT everywhere'} "
          f"and 1 {'everywhere' if (res.b_hi < 1).all() else 'NOT everywhere'}")
    out.with_suffix(".json").write_text(json.dumps(
        {"settings": rows,
         "b_min": float(b.min()), "b_max": float(b.max()),
         "headline": {"estimator": "phi", "threshold": 0.95, "protocol": a.protocol}},
        indent=2))
    print(f"[c7] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
