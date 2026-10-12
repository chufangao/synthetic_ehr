"""Response analyses for the ML4H 2026 reviews (paper1/plan_review_response.md, Section 3A).

CSV re-reads of files already on disk; the only data loading is the real splits
for the per-corpus held-out ceilings (CPU, no checkpoint, no generation).

  A1  c17_feasible_refit.csv (+ _bands.csv, .json)
      the 28-band rule refitted with every band's budget constrained to its
      feasible range (clamped at the largest realised K_eff, or at the band's
      largest visit length) and on spendable bands only (645r)
  A2  c18_holdout_corpus.csv, c18_holdout_bands.csv, c18_holdout_refit.csv,
      c18_holdout_ceiling.csv
      every budget re-read against the held-out real reference
      (``cooccur_pearson_phi_holdout``: the same cohort scored against the 1,000
      held-out patients), the rule refitted on the held-out band budgets, and
      the real-train-against-held-out ceiling per corpus (645r)
  A3  c19_percorpus_thresholds.csv
      per-corpus exponents and the common-slope F test at the 90 / 95 / 99%
      targets (3oUN)
  A4  c20_wallclock.csv
      generation wall-clock per step count and corpus, patients per second, and
      the HALO rows (4y3Q, NAaf)

Budgets are read by the paper's one protocol (make_recovery_tables.direct on the
seed-mean curve normalised by its own endpoints); fits by make_fig2_law.fit_law
(band bootstrap) and refit_bands.cluster_ci (corpus bootstrap).

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/response_analyses.py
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
for sub in ("src", "paper1/code", "paper1/tools", "paper1/scripts"):
    sys.path.insert(0, str(REPO / sub))

from make_fig2_law import fit_law                                      # noqa: E402
from make_recovery_tables import direct, recovery, CORPORA, CLINICAL   # noqa: E402
from refit_bands import cluster_ci                                     # noqa: E402

EVAL = REPO / "results/eval/paper1_iclr"
M_REPORT = (2.14, 11.82)
TARGETS = (0.90, 0.95, 0.99)
COLS = {"train": {"phi": "cooccur_pearson_phi", "gain": "phi_gain_over_selfscramble"},
        "holdout": {"phi": "cooccur_pearson_phi_holdout",
                    "gain": "phi_gain_over_selfscramble_holdout"}}
LEN_BANDS = [(1, 2), (3, 4), (5, 6), (7, 9), (10, 13), (14, 18), (19, 25), (26, 39)]


def _sel(d):
    return d[(d.family == "categorical") & (d.decode_order == "random")]


def _k(df, col, tau):
    """Direct reading of the budget off the seed-mean curve in ``col``."""
    g = df.groupby("K")[col].mean().sort_index()
    if not np.isfinite(g).all() or abs(g.iloc[-1] - g.iloc[0]) < 1e-9:
        return float("nan")
    r = (g - g.iloc[0]) / (g.iloc[-1] - g.iloc[0])
    return direct(r.index.values, r.values, tau)


def fit_row(sub, label):
    law = fit_law(sub.m, sub.budget)
    lo, hi = cluster_ci(sub)
    row = {"subset": label, "n": law["n"], "a": law["a"], "b": law["b"],
           "b_lo_bands": law["b_ci"][0], "b_hi_bands": law["b_ci"][1],
           "b_lo_cluster": lo, "b_hi_cluster": hi, "rmse_log": law["rmse_log"]}
    for m in M_REPORT:
        row[f"budget_at_m_{str(m).replace('.', '_')}"] = law["a"] * m ** law["b"]
    return row


# ---------------------------------------------------------------- A1 --------
def a1_feasible():
    rows = []
    for f in sorted(glob.glob(str(EVAL / "e13_mladder_*_k95.csv"))):
        if "_ts" in Path(f).stem or f.endswith("_fitted.csv"):
            continue
        corpus = re.sub(r"^e13_mladder_(.*)_k95$", r"\1", Path(f).stem)
        lad = pd.read_csv(EVAL / f"e13_mladder_{corpus}.csv")
        keff = lad.groupby("band").K_eff.max().to_dict()
        for _, r in pd.read_csv(f).iterrows():
            rows.append({"corpus": corpus, "band": r.band, "m": r.m_band_mean,
                         "budget": r.K95_phi, "max_k_eff": keff[r.band],
                         "band_max_m": int(str(r.band).split("-")[1])})
    b = pd.DataFrame(rows)
    b["above_k_eff"] = b.budget > b.max_k_eff
    b["above_band_max"] = b.budget > b.band_max_m
    assert len(b) == 28, len(b)

    clamp_keff = b.assign(budget=np.minimum(b.budget, b.max_k_eff))
    clamp_max = b.assign(budget=np.minimum(b.budget, b.band_max_m))
    res = pd.DataFrame([
        fit_row(b, "all 28 bands (as printed)"),
        fit_row(clamp_max, "constrained: clamp each band at its largest visit length (28)"),
        fit_row(clamp_keff, "constrained: clamp each band at its largest realised K_eff (28)"),
        fit_row(b[~b.above_band_max], "drop bands whose budget exceeds the largest visit length"),
        fit_row(b[~b.above_k_eff], "spendable only: drop bands whose budget exceeds the largest realised K_eff"),
        fit_row(b[b.band != "1-2"], "drop the four 1-2 bands (tab:bandsets row)"),
    ])
    res.to_csv(EVAL / "c17_feasible_refit.csv", index=False)
    b.to_csv(EVAL / "c17_feasible_refit_bands.csv", index=False)
    (EVAL / "c17_feasible_refit.json").write_text(json.dumps({
        "above_k_eff": b[b.above_k_eff][["corpus", "band", "m", "budget", "max_k_eff"]].to_dict("records"),
        "above_band_max": b[b.above_band_max][["corpus", "band", "m", "budget", "band_max_m"]].to_dict("records"),
        "fits": res.to_dict("records")}, indent=2))
    print("\n[A1] bands above their largest realised K_eff:")
    print(b[b.above_k_eff][["corpus", "band", "m", "budget", "max_k_eff", "band_max_m"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("[A1] feasible-range refits:")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return b


# ---------------------------------------------------------------- A2 --------
def a2_corpus():
    rows, perseed = [], []
    for key, name in CORPORA:
        fs = sorted(glob.glob(str(EVAL / f"rk_{key}_random_s*.csv")))
        d = _sel(pd.concat([pd.read_csv(f) for f in fs]))
        for ref in ("train", "holdout"):
            for est in ("phi", "gain"):
                col = COLS[ref][est]
                g = d.groupby("K")[col].mean().sort_index()
                r = recovery(d, qcol=col)
                row = {"corpus": name, "key": key, "reference": ref, "estimator": est,
                       "n_train_seeds": d.ckpt.nunique(), "n_gen_seeds": d.gen_seed.nunique(),
                       "Q1": g.iloc[0], "Qmax": g.iloc[-1], "Kmax": int(g.index[-1])}
                for k in (2, 3, 4, 8):
                    row[f"R{k}"] = float(r.loc[k]) if k in r.index else float("nan")
                for tau in TARGETS:
                    row[f"K{int(round(tau * 100))}"] = direct(r.index.values, r.values, tau)
                ks = []
                for (ck, gs), gg in d.groupby(["ckpt", "gen_seed"]):
                    k95 = _k(gg, col, 0.95)
                    ks.append(k95)
                    perseed.append({"corpus": name, "reference": ref, "estimator": est,
                                    "ckpt": Path(ck).parent.name, "gen_seed": int(gs), "K95": k95})
                ks = np.asarray(ks, float)
                row.update(K95_perseed_min=np.nanmin(ks), K95_perseed_max=np.nanmax(ks),
                           K95_perseed_sd=np.nanstd(ks, ddof=1) if len(ks) > 1 else np.nan)
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(EVAL / "c18_holdout_corpus.csv", index=False)
    pd.DataFrame(perseed).to_csv(EVAL / "c18_holdout_corpus_perseed.csv", index=False)
    print("\n[A2] corpus-level budgets, train against held-out reference (phi estimator):")
    print(out[out.estimator == "phi"][["corpus", "reference", "Q1", "Qmax", "R2", "R4",
                                       "K90", "K95", "K99", "K95_perseed_min",
                                       "K95_perseed_max"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return out


def a2_bands(real_test_sizes):
    rows = []
    for key in CLINICAL:
        d = pd.read_csv(EVAL / f"e13_mladder_{key}.csv")
        sizes = real_test_sizes[key]
        for band, g in d.groupby("band", sort=False):
            lo, hi = (int(x) for x in band.split("-"))
            row = {"corpus": key, "band": band, "m": float(g.m_band_mean.iloc[0]),
                   "n_train_band_visits": int(g.n_real_band_visits.iloc[0]),
                   "n_syn_band_visits": int(g.n_syn_band_visits.iloc[0]),
                   "n_holdout_band_visits": int(((sizes >= lo) & (sizes <= hi)).sum()),
                   "max_k_eff": float(g.K_eff.max())}
            for ref in ("train", "holdout"):
                col = COLS[ref]["phi"]
                q = g.groupby("K")[col].mean().sort_index()
                row[f"{ref}_Q1"] = q.iloc[0]
                row[f"{ref}_Qmax"] = q.iloc[-1]
                row[f"{ref}_K95"] = _k(g, col, 0.95)
            rows.append(row)
    b = pd.DataFrame(rows)
    b.to_csv(EVAL / "c18_holdout_bands.csv", index=False)

    tr = b.rename(columns={"train_K95": "budget"})
    ho = b.rename(columns={"holdout_K95": "budget"}).dropna(subset=["budget"])
    res = pd.DataFrame([
        fit_row(tr, "training reference, 28 bands (as printed)"),
        fit_row(ho, "held-out reference, every band with a held-out reading"),
        fit_row(ho[ho.band != "1-2"], "held-out reference, drop the 1-2 bands"),
        fit_row(ho[ho.corpus != "synthea_covid_10k"], "held-out reference, clinical corpora only"),
    ])
    res.to_csv(EVAL / "c18_holdout_refit.csv", index=False)
    print("\n[A2] per-band budgets, train against held-out reference:")
    print(b[["corpus", "band", "m", "n_holdout_band_visits", "train_Qmax", "holdout_Qmax",
             "train_K95", "holdout_K95"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("[A2] rule refits:")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return b, res


def a2_ceilings():
    """Real training split scored against the held-out reference, per corpus:
    the ceiling a perfect generator of the training distribution would reach
    on the held-out reference at this reference size."""
    import cooccur_metrics as cm
    from rk_estimator import _EvalArgs, holdout_reference, real_reference
    rows, sizes = [], {}
    for key, name in CORPORA:
        real_train, real_test, code_index, ref, _sk, _cc = real_reference(key, REPO / "data", 200)
        sizes[key] = np.asarray(real_test.sizes)
        ref_ho = holdout_reference(real_test, code_index)
        args = _EvalArgs(self_scramble=True, self_scramble_reps=3)
        h = cm.evaluate(real_test, ref_ho, code_index, real_train, args, np.random.default_rng(0))
        t = cm.evaluate(real_train, ref, code_index, real_test, args, np.random.default_rng(0))
        rows.append({"corpus": name, "key": key,
                     "n_train_visits": len(real_train), "n_train_patients": real_train.n_patients(),
                     "n_holdout_visits": len(real_test), "n_holdout_patients": real_test.n_patients(),
                     "train_vs_holdout_ref_phi": h["cooccur_pearson_phi"],
                     "train_vs_holdout_ref_gain": h["phi_gain_over_selfscramble"],
                     "holdout_vs_train_ref_phi": t["cooccur_pearson_phi"]})
        print(f"[A2] ceiling {name}: train vs held-out ref phi={h['cooccur_pearson_phi']:.3f} "
              f"(held-out {len(real_test)} visits / {real_test.n_patients()} patients)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(EVAL / "c18_holdout_ceiling.csv", index=False)
    return out, sizes


# ---------------------------------------------------------------- A3 --------
def _ols(x, y):
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    rss, n, k = float(res @ res), len(x), 2
    se = np.sqrt((rss / (n - k)) * np.linalg.inv(X.T @ X).diagonal())
    t = stats.t.ppf(0.975, n - k)
    return beta, se, t, rss


def a3_thresholds():
    pts = pd.read_csv(EVAL / "c7_threshold_refit_points.csv")
    rows = []
    for est in ("phi", "gain"):
        for tau, p in pts[pts.estimator == est].groupby("threshold"):
            x, y = np.log(p.m.to_numpy()), np.log(p.budget.to_numpy())
            beta, se, t, rss_r = _ols(x, y)
            rows.append({"estimator": est, "threshold": tau, "corpus": "pooled", "n": len(p),
                         "a": float(np.exp(beta[0])), "b": float(beta[1]),
                         "b_lo": float(beta[1] - t * se[1]), "b_hi": float(beta[1] + t * se[1])})
            rss_u, k_u = 0.0, 0
            for c, pc in p.groupby("dataset"):
                xc, yc = np.log(pc.m.to_numpy()), np.log(pc.budget.to_numpy())
                bc, sec, tc, rss_c = _ols(xc, yc)
                rss_u += rss_c
                k_u += 2
                rows.append({"estimator": est, "threshold": tau, "corpus": c, "n": len(pc),
                             "a": float(np.exp(bc[0])), "b": float(bc[1]),
                             "b_lo": float(bc[1] - tc * sec[1]), "b_hi": float(bc[1] + tc * sec[1])})
            df1, df2 = k_u - 2, len(p) - k_u
            F = ((rss_r - rss_u) / df1) / (rss_u / df2)
            rows[-len(p.dataset.unique()) - 1].update(
                F_common_slope=float(F), F_df=f"({df1},{df2})",
                p_common_slope=float(1 - stats.f.cdf(F, df1, df2)))
    out = pd.DataFrame(rows)
    out["excludes_0"] = out.b_lo > 0
    out["excludes_1"] = out.b_hi < 1
    out.to_csv(EVAL / "c19_percorpus_thresholds.csv", index=False)
    print("\n[A3] per-corpus exponents by threshold (phi estimator):")
    print(out[out.estimator == "phi"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return out


# ---------------------------------------------------------------- A4 --------
def a4_wallclock():
    rows = []
    for key, name in CORPORA:
        fs = sorted(glob.glob(str(EVAL / f"rk_{key}_random_s*.csv")))
        d = _sel(pd.concat([pd.read_csv(f) for f in fs]))
        g = d.groupby("K").agg(gen_wall_sec=("gen_wall_sec", "mean"),
                               n_patients=("n_syn_patients", "mean"),
                               n_visits=("n_syn_visits", "mean"),
                               n_runs=("gen_wall_sec", "size")).reset_index()
        g["s_per_10k_patients"] = g.gen_wall_sec / g.n_patients * 1e4
        g["patients_per_s"] = g.n_patients / g.gen_wall_sec
        g["visits_per_s"] = g.n_visits / g.gen_wall_sec
        g.insert(0, "corpus", name)
        g["model"] = "any-order (ours)"
        rows.append(g)
    halo = pd.read_csv(EVAL / "e22_halo_sweep.csv")
    hc = [c for c in halo.columns if "call" in c.lower()]
    h = halo.groupby("block").agg(gen_wall_sec=("gen_wall_sec", "mean"),
                                  n_visits=("n_syn_visits", "mean"),
                                  n_patients=("n_syn_patients", "mean"),
                                  phi=("cooccur_pearson_phi", "mean"),
                                  **({"calls_per_visit": (hc[0], "mean")} if hc else {})).reset_index()
    h["visits_per_s"] = h.n_visits / h.gen_wall_sec
    h["patients_per_s"] = h.n_patients / h.gen_wall_sec
    h["s_per_10k_patients"] = h.gen_wall_sec / h.n_patients * 1e4
    h = h.rename(columns={"block": "K"})
    h.insert(0, "corpus", "MIMIC-III")
    h["model"] = "HALO (published checkpoint)"
    out = pd.concat(rows + [h], ignore_index=True)
    out.to_csv(EVAL / "c20_wallclock.csv", index=False)
    print("\n[A4] seconds per 10,000 patients by step count (ours):")
    print(out[out.model.str.startswith("any")].pivot(index="K", columns="corpus", values="s_per_10k_patients")
          .to_string(float_format=lambda x: f"{x:.1f}"))
    print("[A4] HALO rows:")
    print(h.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-ceilings", action="store_true",
                    help="skip the data-loading ceiling pass (A2 band table then has no held-out counts)")
    a = ap.parse_args(argv)
    a1_feasible()
    a2_corpus()
    if a.skip_ceilings:
        sizes = {k: np.array([]) for k in CLINICAL}
    else:
        _ceil, sizes = a2_ceilings()
    a2_bands(sizes)
    a3_thresholds()
    a4_wallclock()
    print("\n[done] wrote c17_*, c18_*, c19_*, c20_* under", EVAL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
