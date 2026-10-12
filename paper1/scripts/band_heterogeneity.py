"""plan5 Part 3 + E5.2 -- is the pooled slope a common slope, and is m confounded with band size?

Two questions the 28-band fit never asks of itself, both answerable from the
CSVs already shipped. No GPU, no new generation.

**Part 3 -- slope heterogeneity.** ``K95 = 1.38 m^0.43`` pools 28 bands drawn
from four corpora. If the four corpora do not share a slope, the pooled exponent
is a transfer rule over heterogeneous units and not one law, and a reviewer
refitting our own shipped CSV will find that before we say it. So: fit each
corpus separately, test the common-slope restriction with a standard F-test on
nested least squares, and -- the part that decides how much it matters -- report
what the heterogeneity costs in *steps*, against the held-out error the paper
already prints.

**E5.2 -- the band-size confound.** Visit lengths are right-skewed, so high-m
bands hold fewer visits, and Section 3 says the co-occurrence score has not
converged at 50k visits. Band size is therefore confounded with m across the
very points the exponent is fitted on. The clean test that needs no new compute
is adjustment, not subsampling: add log(band size) to the regression and see
whether the m exponent survives. Re-scoring size-matched subsamples would need
fresh cohorts *and* would compare phi across cohort sizes, which this paper
forbids everywhere else.

    conda run -n longehr python paper1/scripts/band_heterogeneity.py \
        --k95 'results/eval/paper1_iclr/e13_mladder_*_k95.csv' \
        --out results/eval/paper1_iclr/c10_heterogeneity.csv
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

PRETTY = {"mimic": "MIMIC-III", "mimic_iv": "MIMIC-IV", "eicu": "eICU",
          "synthea_covid_10k": "Synthea-COVID"}
# the corpus-mean visit lengths the body quotes
CORPUS_M = {"mimic": 11.82, "mimic_iv": 9.99, "eicu": 4.04,
            "synthea_covid_10k": 2.14}


def load(k95_files):
    rows = []
    for f in sorted(k95_files):
        corpus = re.sub(r"^e13_mladder_(.*)_k95$", r"\1", Path(f).stem)
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            rows.append({"corpus": corpus, "band": r.band, "m": r.m_band_mean,
                         "budget": r.K95_phi, "winner": r.winner,
                         "n_syn": r.get("n_syn_visits", np.nan)})
    return pd.DataFrame(rows)


def ols(X, y):
    """Least squares with t-intervals on every coefficient."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(resid @ resid)
    dof = n - k
    if dof > 0:
        cov = (rss / dof) * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        t = stats.t.ppf(0.975, dof)
    else:
        se = np.full(k, np.nan)
        t = np.nan
    return beta, se, beta - t * se, beta + t * se, rss, n


def loglog(pts):
    x = np.log(pts.m.to_numpy())
    y = np.log(pts.budget.to_numpy())
    X = np.column_stack([np.ones(len(x)), x])
    beta, se, lo, hi, rss, n = ols(X, y)
    return {"a": float(np.exp(beta[0])), "b": float(beta[1]),
            "b_lo": float(lo[1]), "b_hi": float(hi[1]),
            "rss": rss, "n": n, "rmse_log": float(np.sqrt(rss / n))}


def f_test(bands, label):
    """Pooled (2 params) against per-corpus slopes+intercepts (4x2 params)."""
    pooled = loglog(bands)
    sep = {c: loglog(g) for c, g in bands.groupby("corpus")}
    rss_sep = sum(v["rss"] for v in sep.values())
    n = len(bands)
    k_sep = 2 * len(sep)
    df1, df2 = k_sep - 2, n - k_sep
    F = ((pooled["rss"] - rss_sep) / df1) / (rss_sep / df2)
    p = float(1 - stats.f.cdf(F, df1, df2))
    print(f"\n=== {label} ===")
    print(f"{'corpus':16s} {'n':>3s} {'a':>7s} {'b':>7s} {'95% CI':>18s} {'rmse':>7s}")
    for c, v in sorted(sep.items(), key=lambda kv: kv[1]["b"]):
        print(f"{PRETTY.get(c, c):16s} {v['n']:3d} {v['a']:7.3f} {v['b']:7.3f} "
              f"  [{v['b_lo']:+.3f}, {v['b_hi']:+.3f}] {v['rmse_log']:7.3f}")
    print(f"{'pooled':16s} {pooled['n']:3d} {pooled['a']:7.3f} {pooled['b']:7.3f} "
          f"  [{pooled['b_lo']:+.3f}, {pooled['b_hi']:+.3f}] {pooled['rmse_log']:7.3f}")
    print(f"F({df1},{df2}) = {F:.3f}, p = {p:.4f}   "
          f"[RSS pooled {pooled['rss']:.3f} on 2 params vs {rss_sep:.3f} on {k_sep}]")
    return {"label": label, "pooled": pooled, "per_corpus": sep,
            "F": float(F), "df": [df1, df2], "p": p, "rss_sep": rss_sep}


def practical_cost(bands, res):
    """What the heterogeneity costs in steps -- the number that decides it.

    A significant F-test says the slopes differ; it does not say the pooled rule
    is unusable. The quantity a reader spends is the ratio between what the
    pooled rule predicts and what that corpus's own fit predicts, and the
    reference it has to be judged against is the held-out error the paper
    already reports (rmse(log) 0.357 = a 1.43x typical error).
    """
    P = res["pooled"]
    print("\n--- what the heterogeneity costs, in steps ---")
    worst = 1.0
    out = []
    for c, v in sorted(res["per_corpus"].items()):
        ms = bands[bands.corpus == c].m.to_numpy()
        ratio = (P["a"] * ms ** P["b"]) / (v["a"] * ms ** v["b"])
        mm = CORPUS_M[c]
        at_mean = (P["a"] * mm ** P["b"]) / (v["a"] * mm ** v["b"])
        worst = max(worst, ratio.max(), 1 / ratio.min())
        out.append({"corpus": c, "at_corpus_mean": float(at_mean),
                    "ratio_lo": float(ratio.min()), "ratio_hi": float(ratio.max())})
        print(f"  {PRETTY.get(c, c):16s} m={ms.min():5.1f}-{ms.max():5.1f}  "
              f"pooled/own at corpus mean {at_mean:.2f}x  "
              f"across bands {ratio.min():.2f}-{ratio.max():.2f}x")
    print(f"  worst disagreement anywhere: {worst:.2f}x, "
          f"against the paper's held-out typical error of 1.43x")
    return out, float(worst)


def size_confound(bands):
    """E5.2: is m confounded with band size, and does the exponent survive it?"""
    print("\n=== E5.2 -- the band-size confound ===")
    b = bands.dropna(subset=["n_syn"])
    if b.empty:
        print("  no band-size column found; skipped")
        return None
    x, y = np.log(b.m.to_numpy()), np.log(b.budget.to_numpy())
    z = np.log(b.n_syn.to_numpy())
    r_pearson = float(np.corrcoef(x, z)[0, 1])
    r_spear = float(stats.spearmanr(b.m, b.n_syn).statistic)
    print(f"  band size vs m: Pearson(log,log) {r_pearson:+.3f}, "
          f"Spearman {r_spear:+.3f} over {len(b)} bands "
          f"(n from {int(b.n_syn.min()):,} to {int(b.n_syn.max()):,} visits)")

    beta1, se1, lo1, hi1, _, _ = ols(np.column_stack([np.ones(len(x)), x]), y)
    X2 = np.column_stack([np.ones(len(x)), x, z])
    beta2, se2, lo2, hi2, _, _ = ols(X2, y)
    print(f"  unadjusted   b(m) = {beta1[1]:.3f}  [{lo1[1]:+.3f}, {hi1[1]:+.3f}]")
    print(f"  + log(band n) b(m) = {beta2[1]:.3f}  [{lo2[1]:+.3f}, {hi2[1]:+.3f}]"
          f"   b(n) = {beta2[2]:+.3f}  [{lo2[2]:+.3f}, {hi2[2]:+.3f}]")
    verdict = ("survives" if lo2[1] > 0 and hi2[1] < 1 else "does NOT survive")
    print(f"  the m exponent {verdict} adjustment (still excludes 0 and 1)")
    return {"pearson_logm_logn": r_pearson, "spearman_m_n": r_spear,
            "b_unadjusted": float(beta1[1]),
            "b_adjusted": float(beta2[1]),
            "b_adjusted_ci": [float(lo2[1]), float(hi2[1])],
            "b_size": float(beta2[2]),
            "b_size_ci": [float(lo2[2]), float(hi2[2])],
            "excludes_0_and_1_after_adjustment": bool(lo2[1] > 0 and hi2[1] < 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k95", nargs="+",
                    default=[str(REPO / "results/eval/paper1_iclr/e13_mladder_*_k95.csv")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Corpora to drop before fitting (plan5_reviews2 A2: "
                         "'synthea_covid_10k' gives the clinical-only F-test).")
    a = ap.parse_args(argv)

    files = sorted({f for p in a.k95 for f in glob.glob(p)})
    files = [f for f in files if "_ts" not in Path(f).stem]     # E5.3 seeds are separate
    files = [f for f in files
             if not any(Path(f).stem == f"e13_mladder_{x}_k95" for x in a.exclude)]
    if not files:
        raise SystemExit(f"no _k95 CSVs matched {a.k95}")
    bands = load(files)
    print(f"[c10] {len(bands)} bands from {bands.corpus.nunique()} corpora")

    all28 = f_test(bands, f"all {len(bands)} bands (the pre-specified fit)"
                   if not a.exclude else
                   f"all {len(bands)} bands, excluding {', '.join(a.exclude)}")
    cost, worst = practical_cost(bands, all28)

    spend = bands[bands.budget <= bands.m]
    sp = f_test(spend, f"the {len(spend)} spendable bands (K95 <= m)")
    print("  NOTE: dropping the four unspendable bands makes heterogeneity "
          "worse, not better -- do not present it as the cleaner fit here.")

    conf = size_confound(bands)

    rows = []
    for res in (all28, sp):
        for c, v in res["per_corpus"].items():
            rows.append({"subset": res["label"], "corpus": c, **v})
        rows.append({"subset": res["label"], "corpus": "POOLED", **res["pooled"],
                     "F": res["F"], "p": res["p"]})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps({
        "all_bands": {k: v for k, v in all28.items() if k != "per_corpus"},
        "all_bands_per_corpus": all28["per_corpus"],
        "spendable": {k: v for k, v in sp.items() if k != "per_corpus"},
        "spendable_per_corpus": sp["per_corpus"],
        "practical_cost": cost, "worst_ratio": worst,
        "size_confound": conf,
    }, indent=2))
    print(f"\n[c10] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
