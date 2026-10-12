"""B1 --- the step budget as a function of visit length and scored coverage.

Inputs (all direct-reading budgets at the 95% target, co-occurrence estimator):
  corpus level  results/eval/paper1_iclr/c21_topk_<corpus>_k95.csv   (top_k, K95_phi, ...)
                plus c12_topk_mimic_k95.csv as the published MIMIC-III ladder for a check
  band level    results/eval/paper1_iclr/c22_vladder_<corpus>_k95.csv (top_k, band, m, K95_phi)

Fits
  1. per corpus, log K95 on log(V/200) over the three coverages: the coverage exponent c
  2. pooled over bands, log K95 = log a + b log m + c log(V/200): the two-statistic rule,
     with a band bootstrap and a cluster bootstrap over corpora on (b, c), and the same
     fit restricted to V = 200 as a check against the printed rule
  3. the rule evaluated at m = 11.82 for V = 100, 200, 500

Writes c23_coverage_rule.csv (fits) and c23_coverage_rule_points.csv (the points).

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/coverage_rule.py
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
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "results/eval/paper1_iclr"
V0 = 200.0
M_REPORT = 11.82


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    n, k = X.shape
    rss = float(res @ res)
    se = np.sqrt((rss / (n - k)) * np.linalg.inv(X.T @ X).diagonal()) if n > k else np.full(k, np.nan)
    t = stats.t.ppf(0.975, n - k) if n > k else np.nan
    return beta, se, t, float(np.sqrt(np.mean(res ** 2)))


def design(df, interaction=False):
    lm, lv = np.log(df.m.to_numpy()), np.log(df.V.to_numpy() / V0)
    cols = [np.ones(len(df)), lm, lv] + ([lm * lv] if interaction else [])
    return np.column_stack(cols)


def two_stat(df, label, n_boot=2000, seed=0, interaction=False):
    X, y = design(df, interaction), np.log(df.K95.to_numpy())
    beta, se, t, rmse = ols(X, y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(X[i, 1])) < 2 or len(np.unique(X[i, 2])) < 2:
            continue
        bb, *_ = np.linalg.lstsq(X[i], y[i], rcond=None)
        boot.append(bb)
    boot = np.asarray(boot)
    corpora = sorted(df.corpus.unique())
    idx = {c: np.where(df.corpus.to_numpy() == c)[0] for c in corpora}
    cboot = []
    for _ in range(4000):
        pick = rng.choice(corpora, len(corpora))
        i = np.concatenate([idx[c] for c in pick])
        if len(np.unique(X[i, 1])) < 2 or len(np.unique(X[i, 2])) < 2:
            continue
        bb, *_ = np.linalg.lstsq(X[i], y[i], rcond=None)
        cboot.append(bb)
    cboot = np.asarray(cboot)
    row = {"fit": label, "n": len(y), "a": float(np.exp(beta[0])), "b": float(beta[1]), "c": float(beta[2]),
           "b_lo_bands": float(np.percentile(boot[:, 1], 2.5)), "b_hi_bands": float(np.percentile(boot[:, 1], 97.5)),
           "c_lo_bands": float(np.percentile(boot[:, 2], 2.5)), "c_hi_bands": float(np.percentile(boot[:, 2], 97.5)),
           "b_lo_cluster": float(np.percentile(cboot[:, 1], 2.5)), "b_hi_cluster": float(np.percentile(cboot[:, 1], 97.5)),
           "c_lo_cluster": float(np.percentile(cboot[:, 2], 2.5)), "c_hi_cluster": float(np.percentile(cboot[:, 2], 97.5)),
           "rmse_log": rmse}
    if interaction:
        row.update(d=float(beta[3]),
                   d_lo_bands=float(np.percentile(boot[:, 3], 2.5)), d_hi_bands=float(np.percentile(boot[:, 3], 97.5)),
                   d_lo_cluster=float(np.percentile(cboot[:, 3], 2.5)), d_hi_cluster=float(np.percentile(cboot[:, 3], 97.5)))
    for V in (100, 200, 500):
        lv = np.log(V / V0)
        pred = beta[0] + beta[1] * np.log(M_REPORT) + beta[2] * lv + (beta[3] * np.log(M_REPORT) * lv if interaction else 0.0)
        row[f"K95_at_11_82_V{V}"] = float(np.exp(pred))
        if interaction:
            row[f"b_at_V{V}"] = float(beta[1] + beta[3] * lv)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval", default=str(EVAL))
    a = ap.parse_args(argv)
    E = Path(a.eval)

    # ---- corpus level ------------------------------------------------------
    pts, rows = [], []
    files = {re.sub(r"^c21_topk_(.*)_k95$", r"\1", Path(f).stem): f
             for f in glob.glob(str(E / "c21_topk_*_k95.csv"))}
    if (E / "c12_topk_mimic_k95.csv").exists():
        files["mimic (published c12)"] = str(E / "c12_topk_mimic_k95.csv")
    for corpus, f in sorted(files.items()):
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            pts.append({"level": "corpus", "corpus": corpus, "band": "all", "m": np.nan,
                        "V": int(r.top_k), "K95": float(r.K95_phi),
                        "K95_perseed_sd": float(r.get("K95_phi_perseed_sd", np.nan))})
        x, y = np.log(d.top_k.to_numpy() / V0), np.log(d.K95_phi.to_numpy())
        beta, se, t, rmse = ols(np.column_stack([np.ones_like(x), x]), y)
        rows.append({"fit": f"corpus-level coverage exponent, {corpus}", "n": len(d),
                     "a": float(np.exp(beta[0])), "b": np.nan, "c": float(beta[1]),
                     "c_lo_bands": float(beta[1] - t * se[1]), "c_hi_bands": float(beta[1] + t * se[1]),
                     "rmse_log": rmse})
        print(f"[cov] {corpus}: K95 at 100/200/500 = "
              + " / ".join(f"{v:.2f}" for v in d.sort_values('top_k').K95_phi) + f"; c = {beta[1]:.3f}")

    # ---- band level ----------------------------------------------------------
    bands = []
    for f in sorted(glob.glob(str(E / "c22_vladder_*_k95.csv"))):
        corpus = re.sub(r"^c22_vladder_(.*)_k95$", r"\1", Path(f).stem)
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            bands.append({"level": "band", "corpus": corpus, "band": r.band, "m": float(r.m_band_mean),
                          "V": int(r.top_k), "K95": float(r.K95_phi),
                          "K95_holdout": float(r.get("K95_phi_holdout", np.nan)),
                          "max_k_eff": float(r.get("max_k_eff", np.nan))})
    out_pts = pd.DataFrame(pts + bands)
    out_pts.to_csv(E / "c23_coverage_rule_points.csv", index=False)
    if bands:
        b = pd.DataFrame(bands).dropna(subset=["K95"])
        b = b[b.K95 > 0]
        rows.append(two_stat(b, "two-statistic rule, all bands and coverages"))
        rows.append(two_stat(b[b.band != "1-2"], "two-statistic rule, drop 1-2 bands"))
        rows.append(two_stat(b[b.K95 <= b.max_k_eff], "two-statistic rule, spendable bands only"))
        rows.append(two_stat(b, "with interaction (log m x log V/200), all bands", interaction=True))
        rows.append(two_stat(b[b.band != "1-2"], "with interaction, drop 1-2 bands", interaction=True))
        for (corpus, V), g in b.groupby(["corpus", "V"]):
            x, y = np.log(g.m.to_numpy()), np.log(g.K95.to_numpy())
            beta, se, t, rmse = ols(np.column_stack([np.ones_like(x), x]), y)
            rows.append({"fit": f"visit-length exponent, {corpus}, V = {V}", "n": len(g),
                         "a": float(np.exp(beta[0])), "b": float(beta[1]), "c": np.nan,
                         "b_lo_bands": float(beta[1] - t * se[1]), "b_hi_bands": float(beta[1] + t * se[1]),
                         "rmse_log": rmse})
        v200 = b[b.V == 200]
        x, y = np.log(v200.m.to_numpy()), np.log(v200.K95.to_numpy())
        beta, se, t, rmse = ols(np.column_stack([np.ones_like(x), x]), y)
        rows.append({"fit": "V = 200 only, hospital bands (check against the printed rule)",
                     "n": len(v200), "a": float(np.exp(beta[0])), "b": float(beta[1]), "c": np.nan,
                     "b_lo_bands": float(beta[1] - t * se[1]), "b_hi_bands": float(beta[1] + t * se[1]),
                     "rmse_log": rmse, "K95_at_11_82_V200": float(np.exp(beta[0]) * M_REPORT ** beta[1])})
        for V, g in b.groupby("V"):
            x, y = np.log(g.m.to_numpy()), np.log(g.K95.to_numpy())
            beta, se, t, rmse = ols(np.column_stack([np.ones_like(x), x]), y)
            rows.append({"fit": f"visit-length rule at V = {V} only", "n": len(g),
                         "a": float(np.exp(beta[0])), "b": float(beta[1]), "c": np.nan,
                         "b_lo_bands": float(beta[1] - t * se[1]), "b_hi_bands": float(beta[1] + t * se[1]),
                         "rmse_log": rmse, f"K95_at_11_82_V{V}": float(np.exp(beta[0]) * M_REPORT ** beta[1])})
    res = pd.DataFrame(rows)
    res.to_csv(E / "c23_coverage_rule.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    (E / "c23_coverage_rule.json").write_text(json.dumps(res.to_dict("records"), indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
