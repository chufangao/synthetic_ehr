"""E1.6 collapse gate + E1.7 the predictive rule. Analysis only, no GPU.

**E1.6 — the collapse gate (plan §2.2).** After rescaling K by a per-setting
scale, the per-setting R(K) curves should lie within a stated band of one master
curve. The scale is *chosen by the fit and then frozen*; the band is reported
whatever it comes out at. No collapse is still a finding -- it just means the
residual has to be reported against corpus properties instead.

**E1.7 — `K95 = g(m, D)` with leave-one-CORPUS-out error (plan §2.3).** Holding
out a whole corpus, not a point, is what makes this transfer rather than
interpolate. Scored against the four baselines the plan requires, because
without them a reviewer supplies one:

    1. K = m                "always autoregress" -- the trivial rule
    2. K = const            the best single constant across all settings
    3. ARDM's DP schedule   published, better-informed, computed AFTER training
    4. confidence-adaptive  picks K at inference from the model's own uncertainty

Baseline 4 is implemented in ``e28_adaptive.py`` and scored by
``scripts/adaptive_baseline.py``, which reports it in this table's own columns
(leave-one-corpus-out tau, held-out rmse(log), median step ratio). Baseline 3 is
still owed: ARDM's schedule needs per-step loss estimates and is materially more
work. E1.11's confidence-order exchange rate remains the teacher-forced ceiling
-- it upper-bounds a realisable sampler, which is exactly why E2.8 had to build
one that uses decode-time information only.

    conda run -n longehr python paper1/tools/e16_e17_law.py \
        --strata 'results/eval/paper1_iclr/e13_mladder_*_k95.csv' \
        --rk 'results/eval/paper1_iclr/rk_*_random_s*.csv' \
        --out results/eval/paper1_iclr/e16_e17_law.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "scripts"))
from make_iclr_figs import (C_PHI, INK, INK_2, INK_MUTED, SURFACE, curve,  # noqa: E402
                            read_budget, style)

M_MEAN = {"synthea_covid_10k": 2.14, "eicu": 4.04, "mimic": 11.82, "mimic_iv": 9.99}
# Reader-facing corpus names for the collapse figure's legend (plan5_reviews2
# B13: code identifiers are not labels).
PRETTY = {"mimic": "MIMIC-III", "mimic_iv": "MIMIC-IV", "eicu": "eICU",
          "synthea_covid_10k": "Synthea-COVID", "movielens": "MovieLens"}


def load_curves(rk_patterns, protocol="direct"):
    """Per-corpus R(K) curves from the full-corpus sweeps."""
    by = {}
    for p in rk_patterns:
        for f in sorted(glob.glob(p)):
            m = re.search(r"rk_(.+?)_random_s\d+\.csv$", Path(f).name)
            if m:
                by.setdefault(m.group(1), []).append(f)
    out = {}
    for ds, fs in by.items():
        d = pd.concat([pd.read_csv(x) for x in fs])
        d = d[(d.family == "categorical") & (d.decode_order == "random")]
        if not len(d):
            continue
        ks, phi, *_ = curve(d, "cooccur_pearson_phi")
        q1, qm = phi[0], phi[-1]
        if abs(qm - q1) < 1e-9:
            continue
        out[ds] = {"K": ks, "R": (phi - q1) / (qm - q1),
                   "m": M_MEAN.get(ds, float(ks[-1])),
                   "K95": read_budget(ks, phi, protocol=protocol)["K95"]}
    return out


def collapse(curves, outdir):
    """Rescale K by each candidate scale; report the band around the master curve."""
    scales = {
        "K/m": lambda c: c["K"] / c["m"],
        "K/K95": lambda c: c["K"] / c["K95"],
        "K (unscaled)": lambda c: c["K"],
    }
    report = {}
    for name, fn in scales.items():
        xs = np.concatenate([fn(c) for c in curves.values()])
        ys = np.concatenate([c["R"] for c in curves.values()])
        o = np.argsort(xs)
        xs, ys = xs[o], ys[o]
        # master curve = running median over a log-spaced grid; band = max
        # absolute deviation of any single curve from it.
        grid = np.exp(np.linspace(np.log(xs.min()), np.log(xs.max()), 24))
        master = np.array([np.median(ys[(xs >= lo) & (xs <= hi)]) if
                           ((xs >= lo) & (xs <= hi)).any() else np.nan
                           for lo, hi in zip(grid[:-1], grid[1:])])
        mid = np.sqrt(grid[:-1] * grid[1:])
        ok = np.isfinite(master)
        dev = []
        for c in curves.values():
            pred = np.interp(fn(c), mid[ok], master[ok])
            dev.append(np.nanmax(np.abs(c["R"] - pred)))
        report[name] = {"band_max_abs_dev": float(np.nanmax(dev)),
                        "band_mean_abs_dev": float(np.nanmean(dev)),
                        "per_corpus_max_dev": {k: float(v) for k, v in
                                               zip(curves, dev)}}
    best = min(report, key=lambda k: report[k]["band_max_abs_dev"])

    style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, (name, fn) in zip(axes, scales.items()):
        for i, (ds, c) in enumerate(sorted(curves.items())):
            ax.plot(fn(c), c["R"], marker="o", markersize=3.5, linewidth=1.4,
                    label=PRETTY.get(ds, ds) if ax is axes[0] else None, alpha=0.85)
        ax.set_xscale("log")
        ax.axhline(0.95, color=INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.0)
        ax.set_xlabel(name)
        ax.set_title(f"band ±{report[name]['band_max_abs_dev']:.3f}"
                     + ("   ← frozen" if name == best else ""),
                     fontsize=9, loc="left",
                     color=INK if name == best else INK_2)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
    axes[0].set_ylabel("$R(K)$")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    out = Path(outdir) / "fig_collapse"
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    report["_frozen_scale"] = best
    return report


def loco(points):
    """Leave-one-CORPUS-out error for g(m), g(m,D), and the four baselines."""
    df = pd.DataFrame(points)
    df = df[np.isfinite(df.m) & np.isfinite(df.K95) & (df.m > 0) & (df.K95 > 0)]
    corpora = sorted(df.dataset.unique())
    rows = []
    for held in corpora:
        tr, te = df[df.dataset != held], df[df.dataset == held]
        if len(tr) < 3 or not len(te):
            continue
        b, a = np.polyfit(np.log(tr.m), np.log(tr.K95), 1)
        pred_m = np.exp(a) * te.m ** b
        preds = {"g(m) = a*m^b": pred_m,
                 "K = m  (always autoregress)": te.m,
                 "K = const (best on train)": np.full(len(te), np.exp(np.mean(np.log(tr.K95))))}
        if "D" in df.columns and tr.D.notna().all():
            A = np.column_stack([np.ones(len(tr)), np.log(tr.m), np.log(tr.D)])
            coef, *_ = np.linalg.lstsq(A, np.log(tr.K95), rcond=None)
            preds["g(m,D)"] = np.exp(coef[0] + coef[1] * np.log(te.m)
                                     + coef[2] * np.log(te.D))
        for k, p in preds.items():
            rows.append({"held_out_corpus": held, "rule": k,
                         "rmse_log": float(np.sqrt(np.mean((np.log(np.asarray(p, float))
                                                            - np.log(te.K95)) ** 2))),
                         "median_ratio": float(np.median(np.asarray(p, float) / te.K95))})
    r = pd.DataFrame(rows)
    summ = (r.groupby("rule")
              .agg(loco_rmse_log=("rmse_log", "mean"),
                   worst_corpus_rmse=("rmse_log", "max"),
                   median_ratio=("median_ratio", "median"))
              .sort_values("loco_rmse_log").reset_index())
    return r, summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strata", nargs="+", required=True)
    ap.add_argument("--rk", nargs="+", required=True)
    ap.add_argument("--dependence",
                    default=str(REPO / "results/eval/paper1_iclr/e17_dependence.csv"))
    ap.add_argument("--outdir", default=str(REPO / "paper1/images"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Corpora to drop from the leave-one-corpus-out table "
                         "(plan5_reviews2 A2: 'synthea_covid_10k' for the "
                         "clinical-only rule table).")
    ap.add_argument("--no-fig", action="store_true",
                    help="Skip the collapse gate and its figure (a partial "
                         "corpus set must not overwrite fig_collapse).")
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct")
    a = ap.parse_args(argv)

    curves = load_curves(a.rk, a.protocol)
    curves = {k: v for k, v in curves.items() if k not in a.exclude}
    if a.no_fig:
        coll = {"_skipped": True}
    else:
        print(f"[e16] collapse over {len(curves)} corpora: {sorted(curves)}")
        coll = collapse(curves, a.outdir)
        for k, v in coll.items():
            if k.startswith("_"):
                continue
            print(f"  {k:<16} band ±{v['band_max_abs_dev']:.4f} "
                  f"(mean ±{v['band_mean_abs_dev']:.4f})")
        print(f"  frozen scale: {coll['_frozen_scale']}")

    pts = []
    for p in a.strata:
        for f in sorted(glob.glob(p)):
            if Path(f).stem.endswith("_fitted") or "_ts" in Path(f).stem:
                continue            # the pre-specified twin and E5.3's seed re-runs
            ds = re.sub(r"^e13_mladder_", "", Path(f).stem).replace("_k95", "")
            if ds in a.exclude:
                continue
            for _, r in pd.read_csv(f).iterrows():
                pts.append({"dataset": ds, "m": r.m_band_mean, "K95": r.K95_phi,
                            "source": "visit-length stratum"})
    dep = pd.read_csv(a.dependence) if Path(a.dependence).exists() else None
    if dep is not None:
        dmap = dict(zip(dep.dataset, dep.D_chow_liu_sum))
        for p in pts:
            p["D"] = dmap.get(p["dataset"], np.nan)
    per, summ = loco(pts)
    print(f"\n[e17] leave-one-corpus-out over "
          f"{sorted({p['dataset'] for p in pts})}:")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"protocol": a.protocol,
                               "E1.6_collapse": coll,
                               "E1.7_loco": summ.to_dict("records"),
                               "E1.7_per_corpus": per.to_dict("records"),
                               "baselines_owed": [
                                   "ARDM DP schedule (post-hoc, per-visit)",
                                   "confidence/entropy-adaptive unmasking (inference-time)"],
                               "baselines_owed_note":
                                   "both choose K at/after inference; the rule under test "
                                   "chooses it from corpus statistics before training, so a "
                                   "like-for-like comparison needs them re-implemented"},
                              indent=2, default=float))
    per.to_csv(out.with_suffix(".csv"), index=False)
    print(f"\n[e16/e17] wrote {out} and {a.outdir}/fig_collapse.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
