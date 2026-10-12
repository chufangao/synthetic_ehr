"""Recovery-share tables and the Figure 1 middle-panel curves (plan6 §2 item 1).

Reads the sweep files already on disk; nothing re-runs on GPU.

  per corpus   results/eval/paper1_iclr/rk_<corpus>_random_s*.csv
  per band     results/eval/paper1_iclr/e13_mladder_<corpus>.csv
  budgets      paper1/images/fig2_law_table.csv (cross-corpus rows; direct reading since plan6 pass 2)

R(K) = (Q(K) - Q(1)) / (Q(K_max) - Q(1)) with Q the count-matched categorical head's
co-occurrence score (family == categorical, decode_order == random), mean over the
(train seed x generation seed) rows per K, normalised by each cohort's own endpoints.
This is tools/e16_e17_law.py::load_curves without the fit. Values above one at large K
are seed noise past the ceiling and are printed as measured.

Writes (all under --images):
  tab_recovery.csv            one row per corpus: codes/visit, R at 2,3,4,8 steps, budgets at
                              the 90/95/99% targets (direct reading; K95 checked against
                              fig2_law_table.csv)
  tab_bandrecovery.csv        one row per visit-length band: codes/visit, R at 2,4,8 steps
  fig0_headline_m_table.csv   per corpus and K: R(K), for the middle panel of Figure 1
and prints the two tabular bodies to paste into latex/main.tex.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/make_recovery_tables.py
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

CORPORA = [  # order by codes per visit, as Section 3 lists them
    ("synthea_covid_10k", "Synthea"),
    ("eicu", "eICU"),
    ("mimic_iv", "MIMIC-IV"),
    ("mimic", "MIMIC-III"),
    ("movielens", "MovieLens"),
]
CLINICAL = [k for k, _ in CORPORA if k != "movielens"]
GRID = [2, 3, 4, 8]
TARGETS = [0.90, 0.95, 0.99]
# The 1-2 bands are omitted from the per-band table as nearly empty (App. E,
# "Band set"). The "unspendable" marking went with plan6 pass 2: a budget read
# directly off the grid cannot exceed the grid.
OMIT_BANDS = {"1-2"}


def direct(ks, R, tau):
    """First grid interval whose upper end reaches tau, interpolated in log K
    (make_iclr_figs.k95_direct, the paper's one budget-reading protocol)."""
    ks = np.asarray(ks, float); R = np.asarray(R, float)
    for i in range(1, len(ks)):
        if R[i] >= tau:
            f = (tau - R[i - 1]) / (R[i] - R[i - 1])
            return float(np.exp(np.log(ks[i - 1]) + f * (np.log(ks[i]) - np.log(ks[i - 1]))))
    return float("nan")


def recovery(df, kcol="K", qcol="cooccur_pearson_phi"):
    g = df.groupby(kcol)[qcol].mean().sort_index()
    q1, qm = g.iloc[0], g.iloc[-1]
    if abs(qm - q1) < 1e-9:
        return None
    return (g - q1) / (qm - q1)


def per_corpus(evaldir):
    rows, curves = [], []
    for key, name in CORPORA:
        fs = sorted(glob.glob(str(evaldir / f"rk_{key}_random_s*.csv")))
        d = pd.concat([pd.read_csv(f) for f in fs])
        d = d[(d.family == "categorical") & (d.decode_order == "random")]
        r = recovery(d)
        m = float(d.mean_codes_real.mean())
        row = {"corpus": name, "key": key, "codes_per_visit": round(m, 2), "n_files": len(fs)}
        for k in GRID:
            row[f"R{k}"] = round(float(r.loc[k]), 3) if k in r.index else float("nan")
        for tau in TARGETS:
            row[f"K{int(round(tau * 100))}"] = round(direct(r.index.values, r.values, tau), 2)
        rows.append(row)
        for k, v in r.items():
            curves.append({"corpus": name, "key": key, "K": int(k), "R": float(v)})
    return pd.DataFrame(rows), pd.DataFrame(curves)


def per_band(evaldir):
    rows = []
    for key in CLINICAL:
        name = dict(CORPORA)[key]
        d = pd.read_csv(evaldir / f"e13_mladder_{key}.csv")
        for band, g in d.groupby("band", sort=False):
            if band in OMIT_BANDS:
                continue
            r = recovery(g)
            if r is None:
                continue
            row = {"corpus": name, "key": key, "band": band,
                   "codes_per_visit": round(float(g.m_band_mean.iloc[0]), 1),
                   "scored_visits": int(g.n_syn_visits.iloc[0])}
            for k in (2, 4, 8):
                row[f"R{k}"] = round(float(r.loc[k]), 2) if k in r.index else float("nan")
            rows.append(row)
    out = pd.DataFrame(rows)
    order = {k: i for i, (k, _) in enumerate(CORPORA)}
    return out.assign(_o=out.key.map(order)).sort_values(["_o", "codes_per_visit"]).drop(columns="_o")


def budgets(law_csv):
    t = pd.read_csv(law_csv)
    t = t[t.source.isin(["cross-corpus", "non-EHR (MovieLens)"])]
    return dict(zip(t.dataset, t.K95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/eval/paper1_iclr")
    ap.add_argument("--images", default="paper1/images")
    a = ap.parse_args()
    evaldir, img = Path(a.eval), Path(a.images)

    corp, curves = per_corpus(evaldir)
    b = budgets(img / "fig2_law_table.csv")
    corp["budget"] = corp.key.map(lambda k: round(float(b[k]), 2))
    off = corp[(corp.K95 - corp.budget).abs() > 0.005]
    assert off.empty, f"K95 read here disagrees with fig2_law_table.csv:\n{off}"
    corp.to_csv(img / "tab_recovery.csv", index=False)
    curves.to_csv(img / "fig0_headline_m_table.csv", index=False)

    band = per_band(evaldir)
    band.to_csv(img / "tab_bandrecovery.csv", index=False)

    print("% tab:recovery body (Corpus & Codes/visit & 2 & 3 & 4 & 8 steps & K90 & K95 & K99)")
    for _, r in corp.iterrows():
        print(f"{r.corpus} & {r.codes_per_visit:.2f} & {r.R2:.2f} & {r.R3:.2f} & {r.R4:.2f} & {r.R8:.2f} "
              f"& ${r.K90:.2f}$ & ${r.K95:.2f}$ & ${r.K99:.2f}$ \\\\")
    print("\n% tab:bandrecovery body (Corpus & Band & Codes/visit & 2 & 4 & 8 steps)")
    last = None
    for _, r in band.iterrows():
        c = r.corpus if r.corpus != last else ""
        last = r.corpus
        print(f"{c} & ${r.band.replace('-', '$--$')}$ & {r.codes_per_visit:.1f} & {r.R2:.2f} & {r.R4:.2f} & {r.R8:.2f} \\\\")
    print(f"\nwrote {img}/tab_recovery.csv, tab_bandrecovery.csv, fig0_headline_m_table.csv "
          f"({len(corp)} corpora, {len(band)} bands, {len(curves)} curve points)")


if __name__ == "__main__":
    main()
