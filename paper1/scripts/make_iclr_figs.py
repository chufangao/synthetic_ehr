"""Figures for the ICLR submission (plan_iclr.md §0 "The figures").

Figure 1 -- the axis, with the field on it. *How much joint structure survives,
per step budget?* Two series on ONE axis (both are Pearson correlations in
[0,1], so this is not a dual-axis chart): phi climbs with K, prevalence Pearson
stays flat near 0.99. The flat one is plotted **because** it is flat -- it is
the metric the field validates on, and on that axis the entire effect is
invisible.

Every figure writes a companion CSV next to it: the table view of the same
numbers, so no cell in the paper is unbacked (plan E3.5).

Colour: categorical slots 1 (blue) and 2 (orange) of the validated reference
palette, used in fixed order. The placed published models take **no** colour
slot -- they carry identity by marker shape plus a direct label, which is also
the honest visual grammar for "placed as points, not compared as controlled
arms" (plan §5 E1.0).

    conda run -n longehr python paper1/scripts/make_iclr_figs.py \
        --rk 'results/eval/paper1_iclr/rk_mimic_random_s*.csv' \
        --field results/eval/paper1_iclr/e10_field_placed_mimic.csv \
        --outdir paper1/images
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated reference palette, light mode. Slots used in fixed order; the two
# line series are the adjacent pair, which is the pairlist these forms use.
C_PHI = "#2a78d6"        # slot 1, blue   -- the result
C_PREV = "#eb6834"       # slot 2, orange -- the field's metric, seeing nothing
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8880"
SURFACE = "#fcfcfb"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
        "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.6,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.labelcolor": INK, "text.color": INK,
        "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2.0,
        "figure.dpi": 160,
    })


def load_rk(patterns):
    fs = [f for p in patterns for f in sorted(glob.glob(p))]
    if not fs:
        raise SystemExit(f"no rk CSVs matched {patterns}")
    df = pd.concat([pd.read_csv(f).assign(_src=Path(f).stem) for f in fs],
                   ignore_index=True)
    return df


def curve(df, col):
    """Mean and a 95% CI over (train seed x generation seed) at each K."""
    g = df.groupby("K")[col]
    n = g.count().clip(lower=1)
    mean, sd = g.mean(), g.std().fillna(0.0)
    half = 1.96 * sd / np.sqrt(n)
    return mean.index.to_numpy(), mean.to_numpy(), (mean - half).to_numpy(), \
        (mean + half).to_numpy(), sd.to_numpy()


def k95_from_fit(ks, phi, forms=("coverage", "power", "exponential"), tau=0.95):
    """K95 read off a FITTED saturating curve (the pre-specified route).

    Fits the three pre-registered forms to R(K) and returns the winner's K95
    with the per-form values so the choice is auditable. Since plan6 pass 2
    (2026-09-20) this is the appendix check only; the printed budgets come
    from ``k95_direct`` below.
    """
    from scipy.optimize import curve_fit
    ks = np.asarray(ks, float); phi = np.asarray(phi, float)
    q1, qm = phi[0], phi[-1]
    if abs(qm - q1) < 1e-12:
        return {"K95": float("nan"), "winner": None, "per_form": {}}
    R = (phi - q1) / (qm - q1)
    m = ks[-1]
    models = {
        "coverage": (lambda K, b: 1 - (1 - (K - 1) / (m - 1)) ** b, [1.0]),
        "power": (lambda K, c, al: 1 - c * K ** (-al), [1.0, 1.0]),
        "exponential": (lambda K, kap: 1 - np.exp(-(K - 1) / kap), [2.0]),
    }
    out, best, best_err = {}, None, np.inf
    grid = np.linspace(1, m, 4000)
    for name in forms:
        f, p0 = models[name]
        try:
            popt, _ = curve_fit(f, ks, R, p0=p0, maxfev=20000)
            err = float(np.sqrt(np.mean((f(ks, *popt) - R) ** 2)))
            y = f(grid, *popt)
            hit = grid[y >= tau]
            k95 = float(hit[0]) if hit.size else float(m)
            out[name] = {"params": [float(x) for x in popt], "rmse": err, "K95": k95}
            if err < best_err:
                best, best_err = name, err
        except Exception as e:                                   # noqa: BLE001
            out[name] = {"error": str(e)}
    return {"K95": out[best]["K95"] if best else float("nan"),
            "winner": best, "per_form": out, "R": R.tolist(),
            "ks": ks.tolist(), "protocol": "fitted"}


def k95_direct(ks, q, tau=0.95):
    """The budget read directly off the seed-mean curve (plan6 §8, 2026-09-20).

    Normalise the curve by its own first and last grid points, find the first
    grid interval whose upper end reaches ``tau``, and interpolate linearly in
    log K inside it. No saturating form, no winner selection, no per-band fit.
    A crossing read off the grid can never exceed the grid.
    """
    ks = np.asarray(ks, float); q = np.asarray(q, float)
    q1, qm = q[0], q[-1]
    if abs(qm - q1) < 1e-12:
        return {"K95": float("nan"), "R": [], "ks": ks.tolist(), "bracket": None,
                "winner": "direct", "protocol": "direct"}
    R = (q - q1) / (qm - q1)
    k, bracket = float("nan"), None
    for i in range(1, len(ks)):
        if R[i] >= tau:
            f = (tau - R[i - 1]) / (R[i] - R[i - 1])
            k = float(np.exp(np.log(ks[i - 1]) + f * (np.log(ks[i]) - np.log(ks[i - 1]))))
            bracket = (float(ks[i - 1]), float(ks[i]))
            break
    return {"K95": k, "R": R.tolist(), "ks": ks.tolist(), "bracket": bracket,
            "winner": "direct", "protocol": "direct"}


def read_budget(ks, q, tau=0.95, protocol="direct"):
    """One entry point for both protocols; every script takes ``--protocol``."""
    if protocol == "direct":
        return k95_direct(ks, q, tau)
    if protocol == "fitted":
        return k95_from_fit(ks, q, tau=tau)
    raise ValueError(f"unknown budget protocol {protocol!r}")


def fig1(rk, field, ceilings, outdir, dataset, ar_phi=None, cost=None,
         protocol="direct"):
    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    base = rk[(rk.decode_order == "random") & (rk.family == "categorical")]

    ks, phi, lo, hi, sd = curve(base, "cooccur_pearson_phi")
    _, prev, plo, phi_hi, _ = curve(base, "prevalence_pearson")

    ax.fill_between(ks, lo, hi, color=C_PHI, alpha=0.18, linewidth=0)
    ax.plot(ks, phi, color=C_PHI, marker="o", markersize=4.5,
            markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="co-occurrence Pearson $\\varphi$  (joint structure)")

    # The K=1 anchor exists in two decode families and the paper leads with the
    # Bernoulli one: that is the sigmoid multi-hot family one-shot EHR generators
    # actually use, so "K=1 == factorized" is only literally true of it. The curve
    # itself is the categorical decode, which is the single rule that runs across
    # the whole axis -- so both K=1 points are drawn rather than one being hidden.
    bern1 = rk[(rk.decode_order == "random") & (rk.family == "bernoulli")
               & (rk.K == 1)]
    if len(bern1):
        y1 = float(bern1["cooccur_pearson_phi"].mean())
        ax.plot([1], [y1], marker="o", markersize=7, color=C_PHI,
                markerfacecolor=SURFACE, markeredgewidth=1.8, linestyle="none",
                zorder=5)
        # Below-right: the placed K=1 point and its label own the space above.
        ax.annotate("Bernoulli $K{=}1$ (factorized anchor)", (1, y1),
                    textcoords="offset points", xytext=(10, -13), ha="left",
                    va="top", fontsize=7.5, color=C_PHI)
    ax.fill_between(ks, plo, phi_hi, color=C_PREV, alpha=0.18, linewidth=0)
    ax.plot(ks, prev, color=C_PREV, marker="s", markersize=4.5,
            markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="prevalence Pearson  (the field's metric)")

    # -- reference lines, direct-labelled so identity is never colour-alone --
    # Labelled at the LEFT edge: the placed published models cluster at K=m and
    # a right-aligned reference label collides with them.
    for y, txt in ceilings:
        ax.axhline(y, color=INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.0, zorder=0)
        ax.text(1, y + 0.010, txt, ha="left", va="bottom", fontsize=7.5, color=INK_2)
    if ar_phi is not None:
        ax.axhline(ar_phi, color=INK_MUTED, linestyle=(0, (1, 2)), linewidth=1.0,
                   zorder=0)
        ax.text(1, ar_phi - 0.012, "natively autoregressive arm",
                ha="left", va="top", fontsize=7.5, color=INK_2)

    # -- K95, read off the seed-mean curve (or the fit, under --protocol fitted)
    fit = read_budget(ks, phi, protocol=protocol)
    k95 = fit["K95"]
    if np.isfinite(k95):
        y95 = np.interp(k95, ks, phi)
        ax.plot([k95], [y95], marker="o", markersize=9, color=C_PHI,
                markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=5)
        ax.annotate(f"$K_{{95}}={k95:.1f}$", (k95, y95), textcoords="offset points",
                    xytext=(6, -14), fontsize=8.5, color=C_PHI, fontweight="bold")

    # -- the published field, placed as points (shape + label, no colour slot) --
    marks = ["^", "v", "D", "P", "X", "*", "<", ">"]
    if field is not None and len(field):
        f = field[field.phi_comparable & field.K_regime.isin(["K=1", "K=m"])]
        # one point per model x regime: the best-scoring run, so the map is not
        # dominated by one model's ablation grid
        f = (f.sort_values("cooccur_pearson_phi", ascending=False)
               .groupby(["model", "K_regime"], as_index=False).first())
        m_max = int(ks[-1])
        # Stagger labels within each K column: several published models land
        # within a few hundredths of each other at K=m and would collide.
        seen = {}
        for i, (_, r) in enumerate(f.iterrows()):
            x = 1 if r.K_regime == "K=1" else m_max
            n = seen.get(x, 0)
            seen[x] = n + 1
            ax.plot([x], [r.cooccur_pearson_phi], marker=marks[i % len(marks)],
                    markersize=7, color=INK_2, markerfacecolor="none",
                    markeredgewidth=1.3, linestyle="none", zorder=4)
            ax.annotate(f"{r.model}", (x, r.cooccur_pearson_phi),
                        textcoords="offset points",
                        xytext=(11 if x == 1 else -11, 7 if n % 2 == 0 else -9),
                        ha="left" if x == 1 else "right", va="center",
                        fontsize=7.5, color=INK_2)
        ctl = field[field.K_regime == "control"]
        if len(ctl):
            y = float(ctl.cooccur_pearson_phi.max())
            ax.axhline(y, color=INK_MUTED, linestyle=(0, (2, 3)), linewidth=1.0,
                       zorder=0)
            ax.text(1, y - 0.025, "scrambled null (joint structure destroyed)",
                    ha="left", va="top", fontsize=7.5, color=INK_2)

    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(int(k)) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel("$K$ — decoding steps per visit")
    ax.set_ylabel("Pearson correlation with real data")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    # The mid-left of the panel is the only large empty region: phi rises out of
    # it and prevalence sits at the top, so the legend goes there rather than
    # over the scrambled-null reference line at the bottom.
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.42))

    if cost:
        sec = ax.secondary_xaxis("top")
        sec.set_xticks([c["K"] for c in cost])
        sec.set_xticklabels([f"{c['wall_sec']:.0f}s" for c in cost], fontsize=7.5)
        sec.set_xlabel("measured wall-clock per 10k patients", fontsize=8.5)
        sec.tick_params(colors=INK_2)

    fig.tight_layout()
    out = Path(outdir) / f"fig1_axis_{dataset}"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)

    tbl = pd.DataFrame({"K": ks, "phi": phi, "phi_ci_lo": lo, "phi_ci_hi": hi,
                        "phi_seed_sd": sd, "prevalence_pearson": prev,
                        "prevalence_ci_lo": plo, "prevalence_ci_hi": phi_hi})
    tbl.to_csv(out.with_name(out.name + "_table").with_suffix(".csv"), index=False)
    return fit, tbl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rk", nargs="+", required=True)
    ap.add_argument("--field", default=None)
    ap.add_argument("--cooccur", default=None,
                    help="cooccur CSV carrying the real-vs-real ceiling rows")
    ap.add_argument("--ar-rk", default=None, help="natively-AR arm rk CSV")
    ap.add_argument("--tier0", default=None, help="tier0_gates JSON (for E0.9 cost)")
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--outdir", default="paper1/images")
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct",
                    help="budget reading: direct crossing of the seed-mean curve "
                         "(plan6 pass 2, the printed one) or the pre-specified "
                         "saturating fit (appendix check)")
    a = ap.parse_args(argv)

    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    rk = load_rk(a.rk)
    field = pd.read_csv(a.field) if a.field else None

    ceilings = []
    if a.cooccur:
        c = pd.read_csv(a.cooccur)
        r = c[(c.model == "real") & (c.variant == "train_half_vs_disjoint_half")]
        if len(r):
            ceilings.append((float(r.cooccur_pearson_phi.iloc[0]),
                             "real vs. real (finite-sample ceiling)"))
    ar_phi = None
    if a.ar_rk and Path(a.ar_rk).exists():
        ar = pd.read_csv(a.ar_rk)
        if len(ar):
            ar_phi = float(ar.cooccur_pearson_phi.mean())
    cost = None
    if a.tier0 and Path(a.tier0).exists():
        t = json.loads(Path(a.tier0).read_text())
        cost = t.get("E0.9", {}).get("per_K")

    fit, tbl = fig1(rk, field, ceilings, a.outdir, a.dataset, ar_phi, cost,
                    protocol=a.protocol)
    Path(a.outdir, f"fig1_fit_{a.dataset}.json").write_text(json.dumps(fit, indent=2))
    print(tbl.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nK95 = {fit['K95']:.2f} (protocol: {fit['protocol']}, winner: {fit['winner']})")
    for k, v in fit.get("per_form", {}).items():
        if "rmse" in v:
            print(f"  {k:<12} rmse={v['rmse']:.4f}  K95={v['K95']:.2f}  "
                  f"params={[round(x,3) for x in v['params']]}")
    print(f"\nwrote {a.outdir}/fig1_axis_{a.dataset}.pdf (+ .png, + _table.csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
