"""Figure 2 -- the scaling law. *How many steps do you need, given your corpus?*

    y = K95, read directly off the seed-mean R(K) curve (plan6 pass 2; the
        pre-specified saturating fit is kept under --protocol fitted), log scale
    x = m, codes per visit, log scale

**Marker shape and colour both encode provenance**, because the three sources of
m are not interchangeable (plan §2.1) and pooling them silently is exactly the
kind of thing that gets caught:

  * **visit-length strata** -- primary and single-corpus: corpus, code type
    and vocabulary held fixed while m varies (visit length is not randomly
    assigned, so the conditioning regime is *not* fixed across bands; see
    plan5_reviews2 W2). These carry the fit.
  * **cross-corpus** -- one point per corpus; changes everything at once.
    Plotted, not fitted.
  * **frequency bands** -- NOT shown here. A vocabulary restriction is not a
    visit restriction: its "m" is the band's effective set size, and measured on
    MIMIC-III it trends the *opposite* way (rarer band => smaller m_band but
    LARGER K95, 4.2 for the common decile against 8-11 for the rare ones). Two
    quantities that move oppositely in m cannot share an x-axis without
    inventing a contradiction, so the frequency ladder gets its own figure
    (Figure 5) and the fit here uses visit-length strata only.

Three colour slots is the documented all-pairs limit of the reference palette
for scatter forms, and shape is carried as secondary encoding so identity never
rests on colour alone. The companion CSV is the table view.

    conda run -n longehr python paper1/scripts/make_fig2_law.py \
        --strata 'results/eval/paper1_iclr/e13_mladder_*_k95.csv' \
        --corpora 'results/eval/paper1_iclr/rk_*_random_s*.csv' \
        --outdir paper1/images
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_iclr_figs import INK, INK_2, INK_MUTED, SURFACE, curve, read_budget, style

C_STRATA = "#2a78d6"     # slot 1 -- primary, carries the fit
C_CORPUS = "#eb6834"     # slot 2 -- cross-corpus, plotted not fitted
C_FREQ = "#1baf7a"       # slot 3 -- frequency bands

# m is measured from each corpus's own training split rather than hard-coded, so
# a new rung (V-ladder, code-type, union, non-EHR) lands at its true m without an
# edit here -- and a truncated-vocabulary rung genuinely has a lower m than its
# parent, which a hard-coded table would silently get wrong.
_M_CACHE = {}


def corpus_m(ds, data_dir="data"):
    if ds in _M_CACHE:
        return _M_CACHE[ds]
    try:
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from run_benchmark import ehr_patient_split, load_dataset
        df, _n, _c, mc, sk, _i = load_dataset(ds, data_dir)
        tr, _ = ehr_patient_split(ds, df, sk, data_dir=data_dir)
        sub = df[df[sk].astype(str).isin(set(map(str, tr)))]
        _M_CACHE[ds] = float(sub[mc[0]].map(len).mean())
    except Exception:
        _M_CACHE[ds] = float("nan")
    return _M_CACHE[ds]


# Provenance of each non-strata point. §2.1 keeps these visually and
# statistically distinct because they are not interchangeable.
def provenance(ds):
    if ds.endswith("_union"):
        # No history left to condition on: this measures UNCONDITIONAL dependence
        # while every other row measures conditional. Never pooled into the fit.
        return "all of a patient's codes pooled"
    if "_v" in ds and ds.split("_v")[-1].isdigit():
        return "vocabulary sweep"
    if ds.endswith("_roll3"):
        return "coarser code groupings"
    if ds == "movielens":
        return "non-clinical (MovieLens)"
    return "whole corpora"


def corpus_points(patterns, protocol="direct"):
    """One (m, K95) point per corpus, from the full-corpus K sweeps."""
    rows = []
    by_ds = {}
    for p in patterns:
        for f in sorted(glob.glob(p)):
            mm = re.search(r"rk_(.+?)_random_s\d+\.csv$", Path(f).name)
            if not mm:
                continue
            by_ds.setdefault(mm.group(1), []).append(f)
    for ds, fs in by_ds.items():
        d = pd.concat([pd.read_csv(f) for f in fs])
        d = d[(d.family == "categorical") & (d.decode_order == "random")]
        if not len(d):
            continue
        ks, phi, *_ = curve(d, "cooccur_pearson_phi")
        fit = read_budget(ks, phi, protocol=protocol)
        rows.append({"source": provenance(ds), "label": ds,
                     "dataset": ds, "m": corpus_m(ds), "K95": fit["K95"],
                     "winner": fit["winner"]})
    return pd.DataFrame(rows)


# provenance (display) name -> the value written to the companion CSV
CSV_SOURCE = {"visit-length strata (fitted)": "visit-length strata",
              "whole corpora": "cross-corpus",
              "vocabulary sweep": "V-ladder (vocabulary)",
              "coarser code groupings": "code-type ladder",
              "non-clinical (MovieLens)": "non-EHR (MovieLens)",
              "all of a patient's codes pooled": "patient-level union"}


def strata_points(patterns, source):
    rows = []
    for p in patterns:
        for f in sorted(glob.glob(p)):
            if Path(f).stem.endswith("_fitted") or "_ts" in Path(f).stem:
                continue            # the pre-specified twin and E5.3's seed re-runs
            d = pd.read_csv(f)
            ds = re.sub(r"^e1\d+_\w+?_", "", Path(f).stem).replace("_k95", "")
            for _, r in d.iterrows():
                rows.append({"source": source, "label": f"{ds}:{r.band}",
                             "dataset": ds, "m": r.m_band_mean, "K95": r.K95_phi,
                             "winner": r.get("winner")})
    return pd.DataFrame(rows)


def fit_law(m, k95):
    """K95 = a * m^b, fitted in log-log with a bootstrap CI on the exponent."""
    m, k95 = np.asarray(m, float), np.asarray(k95, float)
    ok = np.isfinite(m) & np.isfinite(k95) & (m > 0) & (k95 > 0)
    m, k95 = m[ok], k95[ok]
    if len(m) < 3:
        return None
    # Sort the points before resampling so the bootstrap interval is a
    # property of the point set, not of the order a caller happened to pass
    # it in: three scripts fit the same 28 bands and used to print three
    # different intervals for one exponent (plan5_reviews2 B14).
    o = np.argsort(m, kind="stable")
    m, k95 = m[o], k95[o]
    b, a = np.polyfit(np.log(m), np.log(k95), 1)
    boot = []
    rng = np.random.default_rng(0)
    for _ in range(2000):
        i = rng.integers(0, len(m), len(m))
        if len(np.unique(m[i])) < 2:
            continue
        bb, aa = np.polyfit(np.log(m[i]), np.log(k95[i]), 1)
        boot.append((aa, bb))
    boot = np.asarray(boot)
    pred = np.exp(a) * m ** b
    return {"a": float(np.exp(a)), "b": float(b), "n": int(len(m)),
            "b_ci": [float(np.percentile(boot[:, 1], 2.5)),
                     float(np.percentile(boot[:, 1], 97.5))],
            "a_ci": [float(np.exp(np.percentile(boot[:, 0], 2.5))),
                     float(np.exp(np.percentile(boot[:, 0], 97.5)))],
            "rmse_log": float(np.sqrt(np.mean((np.log(pred) - np.log(k95)) ** 2))),
            "boot": boot}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strata", nargs="*", default=[])
    ap.add_argument("--freq", nargs="*", default=[])
    ap.add_argument("--corpora", nargs="*", default=[])
    ap.add_argument("--outdir", default="paper1/images")
    ap.add_argument("--from-table", default="",
                    help="replot from a previously written fig2_law_table.csv "
                         "instead of re-deriving the points from the raw sweeps")
    # Layout: the default is the single-column square the appendix uses. A
    # full-width variant (--width 6.3 --height 1.8 --legend right --name
    # fig2_law_wide) was tried in the body on 2026-09-09 and dropped because it
    # duplicates Figure 1's bottom-right panel.
    ap.add_argument("--width", type=float, default=3.35, help="figure width, inches")
    ap.add_argument("--height", type=float, default=3.35, help="figure height, inches")
    ap.add_argument("--legend", choices=["below", "right"], default="below")
    ap.add_argument("--name", default="fig2_law", help="output stem inside --outdir")
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct",
                    help="how the corpus points' budgets are read; the band points "
                         "come from the _k95.csv files, which rederive_k95.py writes")
    a = ap.parse_args(argv)
    layout = dict(width=a.width, height=a.height, legend=a.legend, stem=a.name)

    # Replot path: the companion CSV is the table view of exactly these points,
    # so the figure can be regenerated (e.g. for a label change) without the raw
    # eval tree. Falls back to it automatically when no inputs are given.
    tbl = a.from_table or str(Path(a.outdir) / "fig2_law_table.csv")
    if not (a.strata or a.freq or a.corpora) and Path(tbl).exists():
        df = pd.read_csv(tbl)
        df = df[np.isfinite(df.m) & np.isfinite(df.K95)]
        st = df[df.source == "visit-length strata"]
        return _plot(df, st, a.outdir, **layout)

    parts = []
    st = strata_points(a.strata, "visit-length strata (fitted)") if a.strata else pd.DataFrame()
    fq = strata_points(a.freq, "frequency band") if a.freq else pd.DataFrame()
    cp = corpus_points(a.corpora, a.protocol) if a.corpora else pd.DataFrame()
    for d in (st, fq, cp):
        if len(d):
            parts.append(d)
    if not parts:
        raise SystemExit("make_fig2_law: no input points")
    df = pd.concat(parts, ignore_index=True)
    df = df[np.isfinite(df.m) & np.isfinite(df.K95)]
    # The companion CSV keeps the provenance names every downstream reader
    # (make_fig0_headline.py, make_recovery_tables.py, check_readability.py)
    # selects on; the display names above are for the legend only.
    df["source"] = df.source.map(lambda v: CSV_SOURCE.get(v, v))
    st = st.assign(source=st.source.map(lambda v: CSV_SOURCE.get(v, v))) if len(st) else st
    return _plot(df, st, a.outdir, **layout)


def _plot(df, st, outdir, width=3.35, height=3.35, legend="below", stem="fig2_law"):
    style()
    # Single-column width in the pmlr,twocolumn class is ~3.3 in; draw at
    # that size so every label is >= 7 pt on the printed page. The wide
    # variant spans the text width with the legend beside the axes.
    fig, ax = plt.subplots(figsize=(width, height))
    # Three colour slots is the documented all-pairs limit for scatter forms, so
    # the five non-strata provenances share one slot and are separated by MARKER
    # SHAPE plus the legend -- identity never rests on colour alone.
    # display name -> the value in the CSV's `source` column
    SRC = {"visit-length bands (fitted)": "visit-length strata",
           "whole corpora": "cross-corpus",
           "vocabulary sweep": "V-ladder (vocabulary)",
           "coarser code groupings": "code-type ladder",
           "non-clinical (MovieLens)": "non-EHR (MovieLens)",
           "all of a patient's codes pooled": "patient-level union"}
    spec = [("visit-length bands (fitted)", C_STRATA, "o", 34, "visit-length bands, fitted"),
            ("whole corpora", C_CORPUS, "s", 58, "whole corpora"),
            ("vocabulary sweep", C_CORPUS, "P", 46, "vocabulary sweep"),
            ("coarser code groupings", C_CORPUS, "X", 46, "coarser code groupings"),
            ("non-clinical (MovieLens)", C_CORPUS, "*", 80, "non-clinical (MovieLens)"),
            ("all of a patient's codes pooled", C_FREQ, "D", 40, "patient-level union")]
    for name, col, mk, sz, short in spec:
        s = df[df.source == SRC.get(name, name)]
        if not len(s):
            continue
        ax.scatter(s.m, s.K95, s=sz * 0.6, marker=mk, facecolor="none", edgecolor=col,
                   linewidth=1.1, label=f"{short} ({len(s)})", zorder=3)

    law = fit_law(st.m, st.K95) if len(st) >= 3 else fit_law(df.m, df.K95)
    if law:
        xs = np.linspace(df.m.min() * 0.85, df.m.max() * 1.15, 200)
        ax.plot(xs, law["a"] * xs ** law["b"], color=C_STRATA, linewidth=1.4,
                zorder=2)
        # boot stores raw polyfit output, i.e. (log a, b) -- exponentiate the
        # intercept before evaluating, or the band lands a factor of a/log(a)
        # below the line it is supposed to bracket.
        band = np.array([np.exp(aa) * xs ** bb for aa, bb in law["boot"][:400]])
        ax.fill_between(xs, np.percentile(band, 2.5, axis=0),
                        np.percentile(band, 97.5, axis=0), color=C_STRATA,
                        alpha=0.14, linewidth=0, zorder=1)
        # The body quotes the interval that resamples the four corpora
        # (scripts/refit_bands.py, cluster_ci); the i.i.d. band interval is
        # printed only in the threshold table.
        c8 = Path(__file__).resolve().parents[2] / "results/eval/paper1_iclr/c8_band_refit.json"
        if c8.exists():
            lo, hi = json.loads(c8.read_text())["cluster_ci"]
            ci_txt = f"clustered 95% CI [{lo:.2f}, {hi:.2f}]"
        else:
            lo, hi = law["b_ci"]
            ci_txt = f"band-resampled 95% CI [{lo:.2f}, {hi:.2f}]"
        ax.text(0.03, 0.97,
                f"sub-linear fit, exponent {law['b']:.2f}\n{ci_txt}",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                color=INK)

    # K = m, the trivial "always autoregress" rule the law has to beat (§2.3).
    xs = np.array([df.m.min() * 0.85, df.m.max() * 1.15])
    ax.plot(xs, xs, color=INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.0, zorder=0)
    ax.text(xs[1], xs[1], "  one code per step", fontsize=7,
            color=INK_2, ha="right", va="bottom")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("codes per visit")
    ax.set_ylabel("decoding steps needed")
    ax.grid(True, which="major", zorder=0)
    ax.set_axisbelow(True)
    # Outside the axes, not inside them: an in-axes legend of six entries
    # covers the held-out points. Below at single-column width, beside the
    # axes in the full-width variant.
    if legend == "right":
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1,
                  fontsize=7, handlelength=1.0, labelspacing=0.5,
                  borderaxespad=0.0, frameon=False)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                  fontsize=7, handlelength=1.0, labelspacing=0.3,
                  columnspacing=1.0, borderaxespad=0.0)
    fig.tight_layout()

    out = Path(outdir) / stem
    Path(outdir).mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    df.to_csv(out.with_name(f"{stem}_table").with_suffix(".csv"), index=False)
    if law:
        law.pop("boot")
        Path(outdir, f"{stem}_fit.json").write_text(json.dumps(law, indent=2))
        print(json.dumps(law, indent=2))
    print(df.sort_values("m").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {out}.pdf (+ .png, + table CSV)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
