"""C8 --- is the exponent, or the prediction, the thing that survives?

``refit_threshold.py`` varies the threshold and the estimator. This varies the
*band set* and the *resampling unit*, which are the two remaining degrees of
freedom in the headline fit, and it reports the predicted budget alongside the
exponent so the paper can say which of the two is stable.

Five fits, all at the pre-registered 95% threshold on ``K95_phi``:

    all 28 bands              the fit the paper prints
    drop the four `1-2` bands the smallest band of every corpus
    drop every band m < 4     the whole low-m end of the log-log lever arm
    power-form winners only   the 22 bands whose winning form is the modal one
    admissible bands only     Verification 14: a band is inadmissible if its
                              fitted budget exceeds the largest effective step
                              count the band ever realises, so the budget is an
                              extrapolation past the schedule's own K <= m clamp

plus a cluster bootstrap that resamples the four *corpora* with replacement
rather than the 28 bands, which is the interval Limitations already says the
i.i.d. one is too narrow to be.

Two rows added for the round-2 reviews (plan5_reviews2 A2, A3):

    clinical corpora only     drop Synthea, a rule-based simulator, so the fit
                              rests on the three hospital corpora (23 bands)
    constrained, K95(1) = 1   the pre-specified power form ignores the hard
                              constraint K95 <= m and exceeds m below
                              m = 1.76; ``K95 = m^b`` fixes the prefactor at 1
                              so a one-code visit costs one step, and
                              ``K95 = 1 + a (m-1)^b`` does the same with a
                              free scale. Both fitted to the same 28 bands.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/refit_bands.py \
        --k95 'results/eval/paper1_iclr/e13_mladder_*_k95.csv' \
        --ladders 'results/eval/paper1_iclr/e13_mladder_*.csv' \
        --out results/eval/paper1_iclr/c8_band_refit.csv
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

M_REPORT = (2.14, 11.82)     # the two ends of the corpus range the body quotes
FITTED_ROUTE = "pre-specified saturating-fit route"
N_CLUSTER_BOOT = 4000


def load_bands(k95_files, ladder_files):
    """One row per visit-length band, with the largest effective K it realises.

    ``K_eff`` is the per-visit mean of ``min(K, m)``, so it is the honest upper
    bound on what a band's decode ever spent -- a band whose fitted budget sits
    above its own max ``K_eff`` reports a step count no visit in it can take.
    """
    ladders = {re.sub(r"^e13_mladder_", "", Path(f).stem): f for f in ladder_files}
    rows = []
    for f in sorted(k95_files):
        corpus = re.sub(r"^e13_mladder_(.*)_k95$", r"\1", Path(f).stem)
        df = pd.read_csv(f)
        keff = {}
        if corpus in ladders:
            lad = pd.read_csv(ladders[corpus])
            if "K_eff" in lad.columns:
                keff = lad.groupby("band").K_eff.max().to_dict()
        for _, r in df.iterrows():
            rows.append({"corpus": corpus, "band": r.band, "m": r.m_band_mean,
                         "budget": r.K95_phi, "winner": r.winner,
                         "max_k_eff": keff.get(r.band, np.nan)})
    b = pd.DataFrame(rows)
    b["admissible"] = ~(b.budget > b.max_k_eff)      # NaN max_k_eff -> admissible
    return b


def cluster_ci(bands, n_boot=N_CLUSTER_BOOT, seed=0):
    """Bootstrap the exponent by resampling corpora, not bands.

    Sixteen of the 28 bands come from one institution over overlapping years, so
    the i.i.d. interval treats clustered points as independent (Limitations).
    """
    rng = np.random.default_rng(seed)
    corpora = sorted(bands.corpus.unique())
    x, y = np.log(bands.m.to_numpy()), np.log(bands.budget.to_numpy())
    corp = bands.corpus.to_numpy()
    idx_by_corpus = {c: np.where(corp == c)[0] for c in corpora}
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(corpora, len(corpora))
        i = np.concatenate([idx_by_corpus[c] for c in pick])
        if len(np.unique(x[i])) < 2:
            continue
        bb, _ = np.polyfit(x[i], y[i], 1)
        boot.append(bb)
    boot = np.asarray(boot)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def summarise(bands, label, mask=None):
    sub = bands if mask is None else bands[mask]
    law = fit_law(sub.m, sub.budget)
    row = {"subset": label, "n": law["n"], "a": law["a"], "b": law["b"],
           "b_lo": law["b_ci"][0], "b_hi": law["b_ci"][1],
           "rmse_log": law["rmse_log"]}
    for m in M_REPORT:
        row[f"budget_at_m_{str(m).replace('.', '_')}"] = law["a"] * m ** law["b"]
    return row


def _boot_ci(fn, x, y, n_boot=2000, seed=0):
    """Percentile bootstrap on the exponent returned by ``fn(x, y) -> (a, b)``."""
    rng = np.random.default_rng(seed)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) < 2:
            continue
        try:
            boot.append(fn(x[i], y[i])[1])
        except Exception:                                              # noqa: BLE001
            continue
    boot = np.asarray(boot)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fitted_route_bands(ladder_files, theta=0.95):
    """The pre-specified route (three saturating forms, winner by fit error) on
    the same 28 bands, kept as the appendix check of plan6 §8.6."""
    from refit_threshold import strata_points
    pts = strata_points(ladder_files, "cooccur_pearson_phi", theta, protocol="fitted")
    return pts.rename(columns={"dataset": "corpus"})


def constrained_fits(bands):
    """Forms with ``K95(1) = 1`` on the same bands (plan5_reviews2 A3).

    ``K95 = m^b``: log K95 = b log m, least squares through the origin.
    ``K95 = 1 + a (m - 1)^b``: nonlinear least squares in log space; bands
    with m <= 1 cannot enter (none do, the smallest band mean is 1.12).
    """
    from scipy.optimize import curve_fit
    m = bands.m.to_numpy(float)
    y = bands.budget.to_numpy(float)

    def fit_origin(x, yy):
        lx, ly = np.log(x), np.log(yy)
        b = float((lx * ly).sum() / (lx * lx).sum())
        return 1.0, b

    def fit_shifted(x, yy):
        f = lambda mm, a, b: np.log(1 + a * (mm - 1) ** b)               # noqa: E731
        (a, b), _ = curve_fit(f, x, np.log(yy), p0=[0.5, 0.5], maxfev=20000)
        return float(a), float(b)

    rows = []
    for label, fn, pred in (
            ("constrained K95(1)=1: K95 = m^b", fit_origin,
             lambda a, b, mm: mm ** b),
            ("constrained K95(1)=1: K95 = 1 + a (m-1)^b", fit_shifted,
             lambda a, b, mm: 1 + a * (mm - 1) ** b)):
        a, b = fn(m, y)
        lo, hi = _boot_ci(fn, m, y)
        rmse = float(np.sqrt(np.mean((np.log(pred(a, b, m)) - np.log(y)) ** 2)))
        row = {"subset": label, "n": len(m), "a": a, "b": b, "b_lo": lo, "b_hi": hi,
               "rmse_log": rmse}
        for mm in M_REPORT:
            row[f"budget_at_m_{str(mm).replace('.', '_')}"] = pred(a, b, mm)
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k95", nargs="+",
                    default=[str(REPO / "results/eval/paper1_iclr/e13_mladder_*_k95.csv")])
    ap.add_argument("--ladders", nargs="+",
                    default=[str(REPO / "results/eval/paper1_iclr/e13_mladder_*.csv")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct",
                    help="the protocol the _k95 files were written under; under "
                         "'direct' the winner/admissible rows are replaced by the "
                         "pre-specified saturating-fit route as one comparison row")
    a = ap.parse_args(argv)

    k95_files = sorted({f for p in a.k95 for f in glob.glob(p)
                        if not f.endswith("_fitted.csv") and "_ts" not in Path(f).stem})
    ladder_files = sorted({f for p in a.ladders for f in glob.glob(p)
                           if not f.endswith("_k95.csv") and not f.endswith("_fitted.csv")
                           and "_ts" not in Path(f).stem})
    if not k95_files:
        raise SystemExit(f"no _k95 CSVs matched {a.k95}")

    bands = load_bands(k95_files, ladder_files)
    print(f"[c8] {len(bands)} bands from {bands.corpus.nunique()} corpora")

    bad = bands[~bands.admissible]
    if len(bad):
        print("[c8] inadmissible bands (fitted budget > largest realised K_eff):")
        print(bad[["corpus", "band", "m", "budget", "max_k_eff"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    rows = [
        summarise(bands, "all 28 bands (as printed)"),
        summarise(bands, "drop the four `1-2` bands", bands.band != "1-2"),
        summarise(bands, "drop every band m < 4", bands.m >= 4),
    ]
    if a.protocol == "fitted":
        rows += [summarise(bands, "power-form winners only", bands.winner == "power"),
                 summarise(bands, "admissible bands only", bands.admissible)]
    rows.append(summarise(bands, "clinical corpora only (drop Synthea)",
                          bands.corpus != "synthea_covid_10k"))
    rows += constrained_fits(bands)
    fitted = None
    if a.protocol == "direct":
        fitted = fitted_route_bands(ladder_files)
        rows.append(summarise(fitted, FITTED_ROUTE))
    res = pd.DataFrame(rows)

    lo, hi = cluster_ci(bands)
    clin = bands[bands.corpus != "synthea_covid_10k"]
    lo_c, hi_c = cluster_ci(clin)
    clin_row = res[res.subset == "clinical corpora only (drop Synthea)"].iloc[0]
    if a.protocol == "fitted":
        alt = bands[bands.admissible]
        alt_label = "admissible bands only, cluster bootstrap over corpora"
        adm_row = res[res.subset == "admissible bands only"].iloc[0]
    else:
        alt = fitted
        alt_label = FITTED_ROUTE + ", cluster bootstrap over corpora"
        adm_row = res[res.subset == FITTED_ROUTE].iloc[0]
    lo_a, hi_a = cluster_ci(alt)
    base = res.iloc[0]
    res = pd.concat([res, pd.DataFrame([{
        "subset": "all 28 bands, cluster bootstrap over corpora",
        "n": base.n, "a": base.a, "b": base.b, "b_lo": lo, "b_hi": hi,
        "rmse_log": base.rmse_log,
        "budget_at_m_2_14": base.budget_at_m_2_14,
        "budget_at_m_11_82": base.budget_at_m_11_82}, {
        "subset": "clinical corpora only, cluster bootstrap over 3 corpora",
        "n": clin_row.n, "a": clin_row.a, "b": clin_row.b, "b_lo": lo_c, "b_hi": hi_c,
        "rmse_log": clin_row.rmse_log,
        "budget_at_m_2_14": clin_row.budget_at_m_2_14,
        "budget_at_m_11_82": clin_row.budget_at_m_11_82}, {
        "subset": alt_label,
        "n": adm_row.n, "a": adm_row.a, "b": adm_row.b, "b_lo": lo_a, "b_hi": hi_a,
        "rmse_log": adm_row.rmse_log,
        "budget_at_m_2_14": adm_row.budget_at_m_2_14,
        "budget_at_m_11_82": adm_row.budget_at_m_11_82}])], ignore_index=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    bands.to_csv(out.with_name(out.stem + "_bands.csv"), index=False)

    print("\n[c8] the exponent against the prediction, over every band subset")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    b, pred = res.b.to_numpy(), res.budget_at_m_11_82.to_numpy()
    print(f"\n[c8] exponent  {b.min():.3f}--{b.max():.3f}  (spread {b.max() - b.min():.3f})")
    print(f"[c8] budget at m=11.82  {pred.min():.2f}--{pred.max():.2f}  "
          f"(spread {pred.max() - pred.min():.2f})")
    print(f"[c8] cluster-bootstrap CI on the exponent: [{lo:.2f}, {hi:.2f}] "
          f"against the i.i.d. [{base.b_lo:.2f}, {base.b_hi:.2f}]")

    out.with_suffix(".json").write_text(json.dumps({
        "protocol": a.protocol,
        "subsets": res.to_dict("records"),
        "cluster_ci": [lo, hi],
        "cluster_ci_clinical_only": [lo_c, hi_c],
        ("cluster_ci_admissible_only" if a.protocol == "fitted"
         else "cluster_ci_fitted_route"): [lo_a, hi_a],
        "b_range": [float(b.min()), float(b.max())],
        "budget_at_m_11_82_range": [float(pred.min()), float(pred.max())],
        "inadmissible": bad[["corpus", "band", "m", "budget", "max_k_eff"]]
                        .to_dict("records"),
    }, indent=2))
    print(f"[c8] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
