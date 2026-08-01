"""paper1 R7 — the regime map: AR minus fixed-focal gap as a function of vocabulary size V.

    conda run -n longehr python paper1/scripts/make_regime_map_fig.py

Renders ``paper1/images/fig_regime_map.pdf`` and writes the tidy per-rung table
to ``results/eval/cardinality_ladder.csv``.

WHAT IS BEING VARIED
--------------------
ONE corpus (MIMIC-III) at five vocabulary cardinalities.  Every rung has the
*same* 48,205 visits, the *same* 36,653 patients, the *same* held-out 1,000 test
patients, the same demographics/labels and the same optimisation budget
(vae_iter=30, diff_iter=5000, batch_size=64, d_token=32).  The only thing that
changes is which ICD codes survive vocabulary truncation.  See
``paper1/tools/make_cardinality_ladder.py`` for how the rungs are built and for
the two confounds truncation cannot avoid (mean codes/visit falls with V; mean
per-code prevalence rises).

THE PAIR PLOTTED IS MATCHED
---------------------------
``ar_mh`` vs ``fix_no_fft``.  Both set ``use_fft=False``; ``fix_no_fft`` carries
the R4 count-matched decoding fix.  The published ``baseline`` is NOT a matched
comparator (it leaves FFT on) and is deliberately not used here.

HONESTY ABOUT THE KNEE (read this before quoting a breakpoint)
--------------------------------------------------------------
The script fits a two-segment continuous piecewise-linear model in log2 V and
bootstraps the breakpoint over rungs.  **With five rungs this is weakly
identified and it will stay weakly identified**: a two-segment model has four
free parameters, so five points leave one residual degree of freedom, the
breakpoint can only ever land at (or between) observed rungs, and a
leave-one-out / resample bootstrap over five points produces a CI that is
essentially the rung grid itself.  Treat the output as *"the gap is flat below
X and rising above it, with X somewhere in this factor-of-4 window"*, never as
a point estimate with a standard error.  ``knee_identified`` in the printed
report is False whenever the bootstrap CI spans more than one octave, which at
n=5 is the expected outcome; the figure then annotates a *band*, not a line.
If the paper needs a defensible knee, add rungs (V in {64, 256, 1024} triples
the resolution for 6 more GPU jobs) or claim a monotone trend instead.

FAILS LOUDLY, NEVER PARTIALLY
-----------------------------
If any rung is missing either arm, the script prints exactly which
(dataset, variant, metric) rows are absent and exits non-zero without plotting.
Silently plotting three of five rungs would be a worse failure than no figure.

Style: matplotlib only (no seaborn), matched to paper1/scripts/make_figs.py
(serif, NeurIPS sizing, colorblind palette, top/right spines off).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
COOCCUR = REPO / "results/eval/cooccur_metrics.csv"
AGG = REPO / "results/eval/aggregate_metrics.csv"
DIAG = REPO / "results/eval/data_diagnostics.csv"
OUT_CSV = REPO / "results/eval/cardinality_ladder.csv"
OUT_FIG = REPO / "paper1/images/fig_regime_map.pdf"

# (dataset, nominal V). The top rung IS data/mimic — it is not rebuilt.
RUNGS = [("mimic_v32", 32), ("mimic_v128", 128), ("mimic_v512", 512),
         ("mimic_v2048", 2048), ("mimic", 6558)]
AR_VARIANT = "ar_mh"
FOCAL_VARIANTS = ("fix_no_fft", "fix_no_fft_redecode")   # first match wins

# --- style (mirrors make_figs.py, minus the seaborn dependency) --------------
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#c8c8c8",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
AR_COLOR    = "#1F4E79"   # deep blue, as in make_figs.py
FOCAL_COLOR = "#C04F15"   # deep terracotta, as in make_figs.py
GAP_COLOR   = "#029E73"   # colorblind green; the gap is its own series
CEIL_COLOR  = "#444444"
NULL_COLOR  = "#949494"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read(path, what):
    if not path.exists():
        raise SystemExit(f"[fail] {what} not found: {path}")
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise SystemExit(f"[fail] {what} is empty: {path}")


def _cell(df, dataset, variants, col, model="seqsyntab"):
    """First non-null value of `col` for any of `variants`; (value, variant)."""
    if df is None or col not in df.columns:
        return np.nan, None
    for v in (variants if isinstance(variants, (list, tuple)) else [variants]):
        hit = df[(df.model == model) & (df.dataset == dataset) & (df.variant == v)]
        if len(hit) and pd.notna(hit.iloc[0][col]):
            return float(hit.iloc[0][col]), v
    return np.nan, None


def build_table(co, ag, diag):
    """One row per rung. Records every field the figure and the caption need."""
    rows, missing = [], []
    for ds, v_nominal in RUNGS:
        row = {"dataset": ds, "V_nominal": v_nominal}

        d = diag[diag.dataset == ds] if diag is not None else pd.DataFrame()
        if len(d):
            d = d.iloc[0]
            for c in ("V", "V_eff", "codes_per_visit_mean", "tc_chowliu_bits",
                      "tc_norm", "tc_bits_per_visit", "n_visits", "n_patients"):
                row[c] = float(d[c]) if c in d.index and pd.notna(d[c]) else np.nan
        if not np.isfinite(row.get("V", np.nan)):
            row["V"] = float(v_nominal)      # data_diagnostics row absent

        for arm, variants in (("ar", AR_VARIANT), ("focal", FOCAL_VARIANTS)):
            phi, used_v = _cell(co, ds, variants, "cooccur_pearson_phi")
            mle, _ = _cell(ag, ds, variants, "MLE_Synth_Accuracy")
            row[f"phi_{arm}"] = phi
            row[f"mle_{arm}"] = mle
            row[f"variant_{arm}"] = used_v
            # Density diagnostics: the ladder's known artifact is that the
            # count-matched focal decoder cannot emit empty visits while the AR
            # head can, so the two arms differ in density by up to ~9% at V=32.
            row[f"codes_syn_{arm}"], _ = _cell(co, ds, variants, "mean_codes_syn")
            row[f"empty_syn_{arm}"], _ = _cell(co, ds, variants, "frac_empty_syn")
            row[f"phi_selfscramble_{arm}"], _ = _cell(
                co, ds, variants, "cooccur_pearson_phi_selfscramble")
            if not np.isfinite(phi):
                missing.append(f"{ds}/{variants if arm == 'ar' else FOCAL_VARIANTS[0]}"
                               f" -> cooccur_metrics.csv:cooccur_pearson_phi")
            if not np.isfinite(mle):
                missing.append(f"{ds}/{variants if arm == 'ar' else FOCAL_VARIANTS[0]}"
                               f" -> aggregate_metrics.csv:MLE_Synth_Accuracy")

        row["gap_phi"] = row["phi_ar"] - row["phi_focal"]
        row["gap_mle"] = row["mle_ar"] - row["mle_focal"]

        # PER-RUNG ceiling and floor. R1 showed phi is not comparable across
        # densities, and density falls with V by construction along this ladder
        # (11.82 -> 3.68 codes/visit), so a *constant* full-V ceiling/floor
        # would be the wrong reference at the low rungs. cooccur_metrics.py
        # emits both per dataset (--real-ceilings is on by default;
        # scrambled_null.py --dataset mimic_v{V} produces the null row).
        row["phi_ceiling"], _ = _cell(co, ds, ["train_half_vs_disjoint_half"],
                                      "cooccur_pearson_phi", model="real")
        row["phi_floor"], _ = _cell(co, ds, ["null_scrambled_colperm_bylabel"],
                                    "cooccur_pearson_phi")
        # How many codes actually entered phi at this rung: min(V, --top-k).
        # At V=32/128 that is the WHOLE vocabulary; at V>=512 it is a subset.
        row["phi_top_k"], _ = _cell(co, ds, [AR_VARIANT], "top_k")
        span = row["phi_ceiling"] - row["phi_floor"]
        row["gap_phi_normalized"] = row["gap_phi"] / span if span and span > 0 else np.nan

        rows.append(row)
    return pd.DataFrame(rows), missing


def reference_levels(co, ag):
    """Ceiling and floor, measured at full V. Constant lines, honestly labelled."""
    r = {}
    r["phi_ceiling"], _ = _cell(co, "mimic", ["train_half_vs_disjoint_half"],
                                "cooccur_pearson_phi", model="real")
    r["phi_null"], _ = _cell(co, "mimic", ["null_scrambled_colperm_bylabel"],
                             "cooccur_pearson_phi")
    r["mle_ceiling"], _ = _cell(ag, "mimic", ["baseline"], "MLE_Real_Accuracy",
                                model="halo")
    r["mle_null"], _ = _cell(ag, "mimic", ["null_scrambled_colperm_bylabel"],
                             "MLE_Synth_Accuracy")
    # Majority-class floor for the TSTR task (paper1 R1); not read from CSV.
    r["mle_majority"] = 0.633
    return r


# ---------------------------------------------------------------------------
# Knee estimation: continuous two-segment piecewise linear fit in log2 V
# ---------------------------------------------------------------------------
def _pwl_fit(x, y, brk):
    """Least squares for y = a + b*x + c*max(0, x-brk); returns (params, sse)."""
    X = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - brk)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, float(resid @ resid)


def estimate_knee(x_log2v, y, n_boot=2000, seed=0):
    """Breakpoint of a two-segment continuous PWL fit, with a bootstrap CI.

    x is log2(V). The grid is dense but the *information* is five points, so the
    returned interval is reported as a band and `identified` is almost always
    False. See the module docstring — this is by construction, not a bug.
    """
    ok = np.isfinite(x_log2v) & np.isfinite(y)
    x, y = np.asarray(x_log2v)[ok], np.asarray(y)[ok]
    n = len(x)
    if n < 4:
        return {"n_rungs": int(n), "error": "need >= 4 rungs for a 2-segment fit"}

    grid = np.linspace(x.min() + 1e-6, x.max() - 1e-6, 400)

    def best(xx, yy):
        sses = [_pwl_fit(xx, yy, b)[1] for b in grid]
        return float(grid[int(np.argmin(sses))]), float(np.min(sses))

    brk, sse = best(x, y)
    beta, _ = _pwl_fit(x, y, brk)
    sse_lin = float(np.sum((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2))

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(x[idx])) < 4:          # a degenerate resample cannot fit
            continue
        try:
            boots.append(best(x[idx], y[idx])[0])
        except np.linalg.LinAlgError:
            continue
    boots = np.asarray(boots)
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) \
        if len(boots) >= 50 else (float("nan"), float("nan"))

    return {
        "n_rungs": int(n),
        "knee_log2V": brk, "knee_V": float(2.0 ** brk),
        "knee_V_ci_lo": float(2.0 ** lo) if np.isfinite(lo) else float("nan"),
        "knee_V_ci_hi": float(2.0 ** hi) if np.isfinite(hi) else float("nan"),
        "slope_left": float(beta[1]), "slope_right": float(beta[1] + beta[2]),
        "sse_pwl": sse, "sse_linear": sse_lin,
        "r2_gain_over_linear": float(1.0 - sse / sse_lin) if sse_lin > 0 else float("nan"),
        "n_bootstrap_ok": int(len(boots)),
        # "identified" only if the 95% CI is narrower than one octave AND the
        # kink actually buys something over a straight line.
        "identified": bool(np.isfinite(lo) and (hi - lo) < 1.0
                           and sse_lin > 0 and (1.0 - sse / sse_lin) > 0.10),
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def _reference(ax, v, per_rung, constant, color, style, label):
    """Per-rung reference curve when every rung has one; else a constant line.

    The per-rung form is the correct one on this ladder (density varies with V),
    so it wins whenever cooccur_metrics.py has produced the rows.
    """
    if per_rung is not None and np.all(np.isfinite(per_rung)):
        ax.plot(v, per_rung, color=color, lw=1.0, ls=style, marker=".", ms=3,
                zorder=1, label=f"{label} (per rung)")
        y0 = per_rung[0]
    elif np.isfinite(constant):
        ax.axhline(constant, color=color, lw=1.0, ls=style, zorder=1,
                   label=f"{label} (full $V$ only)")
        y0 = constant
    else:
        return
    ax.annotate(label, (v[0], y0), xytext=(0, 2.5), textcoords="offset points",
                color=color, fontsize=6)


def _panel(ax, tab, arm_col_ar, arm_col_focal, gap_col, ceiling, floor,
           ylabel, title, knee, floor_label, ceiling_label,
           ceiling_per_rung=None, floor_per_rung=None):
    v = tab["V"].to_numpy(dtype=float)
    ax.plot(v, tab[arm_col_ar], "o-", color=AR_COLOR, lw=1.6, ms=5,
            label="AR head (`ar_mh`)", zorder=3)
    ax.plot(v, tab[arm_col_focal], "s-", color=FOCAL_COLOR, lw=1.6, ms=4.5,
            label="fixed focal head (`fix_no_fft`)", zorder=3)
    ax.plot(v, tab[gap_col], "^--", color=GAP_COLOR, lw=1.5, ms=5,
            label="AR $-$ focal gap", zorder=4)
    _reference(ax, v, ceiling_per_rung, ceiling, CEIL_COLOR, (0, (5, 2)),
               ceiling_label)
    _reference(ax, v, floor_per_rung, floor, NULL_COLOR, (0, (1, 2)),
               floor_label)
    # Only draw a knee when the bootstrap actually identifies one. Shading a
    # CI that spans the whole x-range would *look* like a localised transition
    # and is exactly the kind of thing a reviewer should catch; say "not
    # identified" instead.
    if knee and knee.get("identified"):
        lo, hi = knee["knee_V_ci_lo"], knee["knee_V_ci_hi"]
        ax.axvspan(lo, hi, color=GAP_COLOR, alpha=0.12, lw=0, zorder=0)
        ax.axvline(knee["knee_V"], color=GAP_COLOR, lw=0.9, ls=":", zorder=1)
        ax.annotate(f"knee $\\approx${knee['knee_V']:.0f}\n[{lo:.0f}, {hi:.0f}]",
                    (knee["knee_V"], ax.get_ylim()[1]), xytext=(3, -10),
                    textcoords="offset points", color=GAP_COLOR, fontsize=6)
    elif knee and np.isfinite(knee.get("knee_V", np.nan)):
        ax.annotate(f"knee not identified ($n$={knee['n_rungs']} rungs); "
                    f"best fit {knee['knee_V']:.0f}, 95% CI "
                    f"[{knee['knee_V_ci_lo']:.0f}, {knee['knee_V_ci_hi']:.0f}]",
                    (0.02, 0.02), xycoords="axes fraction",
                    color=GAP_COLOR, fontsize=5.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(v)
    ax.set_xticklabels([f"{int(t)}" for t in v])
    ax.set_xlabel("multi-hot vocabulary cardinality $V$ (log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", framealpha=0.9)


def make_figure(tab, refs, knee_phi, knee_mle):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    _panel(axes[0], tab, "phi_ar", "phi_focal", "gap_phi",
           refs["phi_ceiling"], refs["phi_null"],
           r"co-occurrence $\varphi$ (marginal-controlled)",
           "Joint structure", knee_phi,
           "scrambled null (within-label)", "real vs real ceiling",
           ceiling_per_rung=tab["phi_ceiling"].to_numpy(dtype=float),
           floor_per_rung=tab["phi_floor"].to_numpy(dtype=float))
    _panel(axes[1], tab, "mle_ar", "mle_focal", "gap_mle",
           refs["mle_ceiling"], refs["mle_majority"],
           "MLE$_{\\mathrm{Synth}}$ (TSTR accuracy)",
           "Downstream utility", knee_mle,
           "majority-class floor", "real TRTR ceiling")
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)
    print(f"[write] {OUT_FIG}")


# ---------------------------------------------------------------------------
def main(argv=None):
    co = _read(COOCCUR, "cooccur_metrics.csv")
    ag = _read(AGG, "aggregate_metrics.csv")
    diag = pd.read_csv(DIAG) if DIAG.exists() else None
    if diag is None:
        print(f"[warn] {DIAG} missing — V/TC columns will be blank", file=sys.stderr)

    tab, missing = build_table(co, ag, diag)
    if missing:
        print("[fail] the cardinality ladder is incomplete; refusing to plot a "
              "partial curve. Missing cells:", file=sys.stderr)
        for m in sorted(set(missing)):
            print(f"        {m}", file=sys.stderr)
        print("\n  Build the rungs:  conda run -n longehr python "
              "paper1/tools/make_cardinality_ladder.py", file=sys.stderr)
        print("  Train them:       bash paper1/scripts/launch_wave3_ladder.sh",
              file=sys.stderr)
        print("  Then score:       python src/eval.py  &&  python "
              "paper1/tools/cooccur_metrics.py", file=sys.stderr)
        return 1

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_CSV, index=False)
    print(f"[write] {OUT_CSV}")

    refs = reference_levels(co, ag)
    x = np.log2(tab["V"].to_numpy(dtype=float))
    knee_phi = estimate_knee(x, tab["gap_phi"].to_numpy(dtype=float))
    knee_mle = estimate_knee(x, tab["gap_mle"].to_numpy(dtype=float))
    knee_phi_n = estimate_knee(x, tab["gap_phi_normalized"].to_numpy(dtype=float))

    show = ["dataset", "V", "V_eff", "codes_per_visit_mean", "tc_norm",
            "phi_top_k", "phi_ar", "phi_focal", "phi_ceiling", "phi_floor",
            "gap_phi", "gap_phi_normalized", "mle_ar", "mle_focal", "gap_mle",
            "codes_syn_ar", "codes_syn_focal", "empty_syn_ar", "empty_syn_focal"]
    print("\n=== R7 cardinality ladder ===")
    print(tab[[c for c in show if c in tab.columns]].to_string(index=False))
    if tab["phi_ceiling"].isna().any() or tab["phi_floor"].isna().any():
        print("\n[warn] some rungs have no real-vs-real ceiling / scrambled-null "
              "floor row. The figure falls back to the full-V constants, which "
              "is the WRONG reference at low V (density falls with V and R1 "
              "showed phi is not density-comparable). Produce them with:\n"
              "   for V in 32 128 512 2048; do\n"
              "     python paper1/tools/scrambled_null.py --dataset mimic_v$V\n"
              "     python paper1/tools/cooccur_metrics.py --dataset mimic_v$V\n"
              "   done", file=sys.stderr)
    print("\n=== reference levels (measured at full V) ===")
    for k, val in refs.items():
        print(f"  {k:<14} {val}")
    for name, k in (("phi", knee_phi),
                    ("phi, ceiling-floor normalized", knee_phi_n),
                    ("MLE_Synth", knee_mle)):
        print(f"\n=== knee estimate, {name} gap ===")
        for key, val in k.items():
            print(f"  {key:<22} {val}")
        if "error" in k:
            continue
        if not k.get("identified", False):
            print(f"  --> NOT identified. Report a monotone trend or a band, not "
                  f"a breakpoint. With {k['n_rungs']} rungs this is the expected "
                  f"outcome; see the module docstring.")

    make_figure(tab, refs, knee_phi, knee_mle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
