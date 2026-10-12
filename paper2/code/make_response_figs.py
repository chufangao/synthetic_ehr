"""Figures for the ML4H review response (2026-10). Reads the joined per-cell
tables written by response_summary.py and the phi/logOR matrices saved by
joint_metrics.py; writes PDFs into paper2_old/response/figs/. Panels whose data
are not on disk yet are skipped, so the script can be re-run as cells land.

  fig_tradeoff_<ds>.pdf  marginal fidelity (held-out prevalence Jaccard, x) against
                         balanced LSTM discriminator accuracy (y, lower = less
                         separable), one marker per method, per generator;
                         thin connectors run from each generator's reference
                         decoding to its alternatives
  fig_cost_<ds>.pdf      fidelity against generator draws consumed (log x) for the
                         selection baselines at every pool size, with the
                         controller's fixed budget as a vertical rule; ESS as text
  fig_phi_<ds>.pdf       marginal-controlled phi matrices (top-50 codes), real test
                         vs reference vs calibrated vs raked, for two generators
  fig_logor_<ds>.pdf     real vs synthetic comorbidity log-odds ratios (top-40 code
                         pairs), one panel per method, MAE in the corner
  fig_sweep_<ds>.pdf     GPT-2 decoding sweep: bottom-half mass ratio and balanced
                         discriminator accuracy per (top-k, top-p, temperature),
                         reference and calibrated arms
Usage: python make_response_figs.py --dataset mimic [--out-dir ../response/figs]
"""
from __future__ import annotations
import argparse, re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

PAPER = Path(__file__).parents[1]
R = PAPER / "results"
INK, INK_MUTED, GRID = "#1a1a1a", "#5b6169", "#d9dde2"
# Identity: method hue (Okabe-Ito, CVD-safe) + marker shape + direct label, never color alone.
METHOD = {
    "reference":  dict(color="#8f98a3", marker="o", label="reference decoding"),
    "calibrated": dict(color="#1f4e79", marker="*", label="calibrated (ours)"),
    "importance": dict(color="#D55E00", marker="D", label="importance resampling"),
    "rejection":  dict(color="#D55E00", marker="d", label="rejection sampling", mfc="white"),
    "untruncated": dict(color="#8f98a3", marker="^", label="reference, no truncation"),
    "calib_untrunc": dict(color="#1f4e79", marker="P", label="calibrated, no truncation"),
}
MODEL_LABEL = {"halo": "HALO", "gpt2": "GPT-2", "promptehr": "PromptEHR", "medgan": "MedGAN",
               "corgan": "CorGAN"}
DS_LABEL = {"mimic": "MIMIC-III", "mimic_iv": "MIMIC-IV", "eicu": "eICU"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "pdf.fonttype": 42, "legend.fontsize": 6.3,
})


def method_of(vb):
    # Only the paper's two decodings and the literal selection baselines (one-shot
    # importance weights) are drawn; the strong variants (rake_/reject_/thin_, untruncated
    # pools) stay on disk.
    if vb == "vanilla": return "reference"
    if vb == "calib": return "calibrated"
    if vb.startswith("imp_"): return "importance"
    if vb.startswith("rej_"): return "rejection"
    return None


def pool_of(vb):
    m = re.search(r"_p(\d+)", vb); return int(m.group(1)) if m else None


def load_cells(ds):
    p = R / "analysis" / f"response_{ds}_cells.csv"
    if not p.exists():
        raise SystemExit(f"{p} missing: run response_summary.py --dataset {ds} first")
    df = pd.read_csv(p)
    df["method"] = df.variant_base.map(method_of)
    df["pool"] = df.variant_base.map(pool_of)
    df["untrunc"] = df.variant_base.str.contains("notrunc")
    return df


def style_axes(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)


def legend_for(ax, keys, **kw):
    handles = [Line2D([], [], linestyle="none", marker=METHOD[k]["marker"], color=METHOD[k]["color"],
                      markerfacecolor=METHOD[k].get("mfc", METHOD[k]["color"]), markersize=5.5,
                      markeredgewidth=0.8, label=METHOD[k]["label"]) for k in keys]
    ax.legend(handles=handles, frameon=False, handlelength=1.0, borderaxespad=0.2, **kw)


def fig_tradeoff(df, ds, out, models=("halo", "gpt2", "promptehr", "corgan", "medgan")):
    d = df.dropna(subset=["pj", "disc_lstm_bacc"])
    d = d[d.method.notna()]
    if d.empty:
        print(f"[tradeoff {ds}] no cells with both PJ and balanced disc yet"); return
    models = [m for m in models if m in set(d.model)]
    g = d.groupby(["model", "method", "untrunc", "pool"], dropna=False).agg(
        pj=("pj", "mean"), pj_sd=("pj", "std"), bacc=("disc_lstm_bacc", "mean"),
        bacc_sd=("disc_lstm_bacc", "std"), n=("pj", "size"), ess=("ess_frac", "mean")).reset_index()
    fig, axes = plt.subplots(1, len(models), figsize=(1.75 * len(models) + 0.4, 2.35), sharex=True, sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        style_axes(ax)
        gm = g[g.model == model]
        ref = gm[(gm.method == "reference") & (~gm.untrunc)]
        for _, r in gm.iterrows():
            st = METHOD[r.method]
            if not ref.empty and r.method != "reference":
                ax.plot([ref.pj.iloc[0], r.pj], [ref.bacc.iloc[0], r.bacc], color="#d3d7dc", linewidth=0.5, zorder=1)
            ax.errorbar(r.pj, r.bacc, xerr=r.pj_sd if r.n > 1 else None, yerr=r.bacc_sd if r.n > 1 else None,
                        fmt=st["marker"], color=st["color"], markerfacecolor=st.get("mfc", st["color"]),
                        markersize=6.5 if st["marker"] == "*" else 4.0, markeredgewidth=0.8, elinewidth=0.5,
                        capsize=0, zorder=3, alpha=0.95)
            if r.method in ("importance", "rejection") and pd.notna(r.pool):
                ax.annotate(f"{int(r.pool)//1000}k", (r.pj, r.bacc), xytext=(3, -2), textcoords="offset points",
                            fontsize=5.2, color=INK_MUTED)
        ax.axhline(0.5, color=INK, linewidth=0.6, linestyle=(0, (2, 2)))
        ax.set_title(MODEL_LABEL.get(model, model), loc="left", pad=2)
        ax.set_xlim(-0.03, 1.0); ax.set_ylim(0.45, 1.02)
    axes[0][0].set_ylabel("balanced discriminator acc.\n(lower = less separable)")
    fig.supxlabel("prevalence Jaccard against held-out test (higher = marginal matched)", fontsize=7, y=-0.04)
    axes[0][0].text(-0.02, 0.51, "chance", fontsize=5.4, color=INK_MUTED, va="bottom")
    keys = [k for k in ("reference", "calibrated", "importance", "rejection") if k in set(g.method)]
    legend_for(axes[0][0], keys, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=4)
    fig.suptitle(f"{DS_LABEL[ds]}: marginal fidelity against separability (pool size in k beside selection markers)", x=0.06, ha="left", fontsize=7.5)
    save(fig, out, f"fig_tradeoff_{ds}")
    print(f"[tradeoff {ds}] {len(g)} points over {len(models)} generators")


def fig_cost(df, ds, out, models=("gpt2", "halo")):
    d = df[df.method.notna()].copy()
    rows = []
    for model in models:
        dm = d[d.model == model]
        if dm.empty: continue
        for untrunc in (False, True):
            du = dm[dm.untrunc == untrunc]
            if du.empty or (untrunc and model != "gpt2"): continue
            rows.append((model, untrunc, du))
    if not rows:
        print(f"[cost {ds}] nothing to plot"); return
    fig, axes = plt.subplots(1, len(rows), figsize=(2.3 * len(rows), 2.3), sharey=True, squeeze=False)
    n_cal = {"mimic": 2000, "mimic_iv": 2000, "eicu": 4000}[ds]
    budget = 5 * n_cal + 6000
    for ax, (model, untrunc, du) in zip(axes[0], rows):
        style_axes(ax)
        for method in ("importance", "rejection"):
            dd = du[du.method == method].dropna(subset=["pj"])
            if dd.empty: continue
            g = dd.groupby("pool").agg(pj=("pj", "mean"), draws=("draws_consumed", "mean"),
                                       ess=("ess_frac", "mean"), uniq=("unique_delivered", "mean")).reset_index().sort_values("draws")
            st = METHOD[method]
            # raking: a curve over pool size; rejection: points only (its draw count is not
            # monotone in the pool size, so a connecting line would zig-zag)
            ax.plot(g.draws, g.pj, color=st["color"], linewidth=1.0 if method == "importance" else 0,
                    marker=st["marker"], markerfacecolor=st.get("mfc", st["color"]), markersize=4,
                    markeredgewidth=0.8, zorder=3)
            if method == "importance":
                for i, (_, r) in enumerate(g.iterrows()):
                    ess_txt = f"ESS {100*r.ess:.0f}%" if r.ess >= 0.005 else "ESS <1%"
                    ax.annotate(ess_txt, (r.draws, r.pj), xytext=(0, 5 if i % 2 == 0 else -9),
                                textcoords="offset points", fontsize=5.2, color=INK_MUTED, ha="center")
        for method, x in (("reference", 6000),):
            dd = du[du.method == method].dropna(subset=["pj"])
            if dd.empty: continue
            st = METHOD[method]
            ax.plot([x], [dd.pj.mean()], linestyle="none", marker=st["marker"], color=st["color"],
                    markerfacecolor=st.get("mfc", st["color"]), markersize=4.5, markeredgewidth=0.8, zorder=4)
        cal = du[du.method.isin(["calibrated", "calib_untrunc"])].dropna(subset=["pj"])
        if not cal.empty:
            st = METHOD["calibrated"]
            ax.plot([budget], [cal.pj.mean()], linestyle="none", marker="*", color=st["color"], markersize=8, zorder=5)
            ax.axvline(budget, color=st["color"], linewidth=0.5, linestyle=(0, (2, 2)), zorder=2)
        ax.set_xscale("log")
        ax.set_title(f"{MODEL_LABEL[model]}" + (", untruncated pool" if untrunc else ""), loc="left")
        ax.set_xlabel("generator draws consumed")
    axes[0][0].set_ylabel("prevalence Jaccard vs held-out test")
    legend_for(axes[0][0], ["reference", "calibrated", "importance", "rejection"], loc="upper left",
               bbox_to_anchor=(0, -0.3), ncol=4)
    save(fig, out, f"fig_cost_{ds}")
    print(f"[cost {ds}] {len(rows)} panels")


def fig_phi(ds, out, models=("halo", "gpt2"), k=50):
    pdir = R / "analysis" / "phi" / ds
    if not (pdir / "real__test.npz").exists():
        print(f"[phi {ds}] no matrices"); return
    cols = [("real__test", "real (held-out test)"), ("{m}__vanilla__s0", "reference"),
            ("{m}__calib__s0", "calibrated"), ("{m}__imp_p6000__s0", "importance resampling")]
    fig, axes = plt.subplots(len(models), len(cols), figsize=(1.45 * len(cols), 1.5 * len(models) + 0.3),
                             squeeze=False)
    vmax = 0.3
    for i, m in enumerate(models):
        for j, (name, title) in enumerate(cols):
            ax = axes[i][j]; ax.set_xticks([]); ax.set_yticks([])
            f = pdir / (name.format(m=m) + ".npz")
            if not f.exists():
                ax.set_axis_off(); ax.text(0.5, 0.5, "pending", ha="center", va="center", fontsize=6, color=INK_MUTED); continue
            phi = np.load(f)["phi"][:k, :k]
            np.fill_diagonal(phi, np.nan)
            im = ax.imshow(phi, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
            if i == 0: ax.set_title(title, fontsize=6.8)
            if j == 0: ax.set_ylabel(MODEL_LABEL[m], fontsize=7)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label(r"$\phi$ (code–code correlation beyond the marginals)", fontsize=6.3)
    cb.ax.tick_params(labelsize=6)
    fig.suptitle(f"{DS_LABEL[ds]}: dependence structure over the {k} most prevalent codes", x=0.1, ha="left", fontsize=7.5)
    save(fig, out, f"fig_phi_{ds}")
    print(f"[phi {ds}] written")


def fig_logor(ds, out, models=("halo", "gpt2")):
    pdir = R / "analysis" / "phi" / ds
    if not (pdir / "real__test.npz").exists() or "logor" not in np.load(pdir / "real__test.npz"):
        print(f"[logor {ds}] no logOR vectors yet (re-run joint_metrics.py)"); return
    real = np.load(pdir / "real__test.npz")["logor"]
    cols = [("{m}__vanilla__s0", "reference"), ("{m}__calib__s0", "calibrated"),
            ("{m}__imp_p6000__s0", "importance resampling")]
    fig, axes = plt.subplots(len(models), len(cols), figsize=(1.6 * len(cols), 1.6 * len(models) + 0.2),
                             squeeze=False, sharex=True, sharey=True)
    lim = (-4, 6)
    for i, m in enumerate(models):
        for j, (name, title) in enumerate(cols):
            ax = axes[i][j]; style_axes(ax)
            f = pdir / (name.format(m=m) + ".npz")
            if not f.exists() or "logor" not in np.load(f):
                ax.text(0.5, 0.5, "pending", ha="center", va="center", fontsize=6, color=INK_MUTED, transform=ax.transAxes); continue
            syn = np.load(f)["logor"]
            ax.plot(lim, lim, color=INK, linewidth=0.5, zorder=1)
            ax.scatter(real, syn, s=4, color=METHOD[{"reference": "reference", "calibrated": "calibrated", "importance resampling": "importance"}[title]]["color"],
                       alpha=0.55, linewidths=0, zorder=3)
            ax.text(0.04, 0.95, f"MAE {np.mean(np.abs(real - syn)):.2f}", transform=ax.transAxes, fontsize=6, va="top", color=INK)
            ax.set_xlim(lim); ax.set_ylim(lim)
            if i == 0: ax.set_title(title, fontsize=6.8)
            if j == 0: ax.set_ylabel(f"{MODEL_LABEL[m]}\nsynthetic log OR", fontsize=6.5)
            if i == len(models) - 1: ax.set_xlabel("real log OR (held-out test)", fontsize=6.5)
    fig.suptitle(f"{DS_LABEL[ds]}: comorbidity log-odds ratios, top-40 code pairs", x=0.1, ha="left", fontsize=7.5)
    save(fig, out, f"fig_logor_{ds}")
    print(f"[logor {ds}] written")


def fig_sweep(df, ds, out, model="gpt2"):
    d = df[(df.model == model) & df.variant_base.str.contains("_sweep_")].copy()
    if d.empty:
        print(f"[sweep {ds}] no sweep cells"); return
    pat = re.compile(r"(vanilla|calib)_sweep_k(\d+)_p([0-9.]+)_t([0-9.]+)")
    parsed = d.variant_base.str.extract(pat)
    d["arm"], d["k"], d["p"], d["t"] = parsed[0], parsed[1].astype(int), parsed[2].astype(float), parsed[3].astype(float)
    d["setting"] = d.apply(lambda r: f"k={r.k if r.k else 'off'}\np={r.p:g}", axis=1)
    settings = sorted(d.setting.unique(), key=lambda s: (int(s.split("\n")[0][2:]) if s.split("\n")[0][2:] != "off" else 10**6, s))
    temps = sorted(d.t.unique())
    panels = [("mass_bot50", "bottom-half prevalence mass ratio (1 = real)", True),
              ("disc_lstm_bacc", "balanced discriminator accuracy", False)]
    panels = [p for p in panels if p[0] in d.columns and d[p[0]].notna().any()]
    if not panels:
        print(f"[sweep {ds}] sweep cells have no scores yet"); return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 2.4), squeeze=False)
    tmark = {0.8: "v", 1.0: "o", 1.2: "^"}
    for ax, (col, ylabel, logy) in zip(axes[0], panels):
        style_axes(ax)
        for arm, st in (("vanilla", METHOD["reference"]), ("calib", METHOD["calibrated"])):
            for t in temps:
                dd = d[(d.arm == arm) & (d.t == t)].set_index("setting").reindex(settings)
                ax.plot(range(len(settings)), dd[col].values, color=st["color"], linewidth=0.8,
                        marker=tmark.get(t, "o"), markersize=3.8, markerfacecolor="white" if t != 1.0 else st["color"],
                        markeredgewidth=0.8, alpha=0.95 if t == 1.0 else 0.7)
        ax.set_xticks(range(len(settings))); ax.set_xticklabels(settings, fontsize=5.8)
        if logy:
            ax.set_yscale("symlog", linthresh=0.01); ax.set_ylim(bottom=0); ax.axhline(1.0, color=INK, linewidth=0.6, linestyle=(0, (2, 2)))
        else:
            ax.axhline(0.5, color=INK, linewidth=0.6, linestyle=(0, (2, 2)))
        ax.set_ylabel(ylabel)
    handles = [Line2D([], [], color=METHOD["reference"]["color"], label="reference arm"),
               Line2D([], [], color=METHOD["calibrated"]["color"], label="calibrated arm")] + \
              [Line2D([], [], linestyle="none", marker=tmark[t], color=INK, markerfacecolor="white" if t != 1.0 else INK,
                      markersize=4, label=f"temperature {t:g}") for t in temps]
    axes[0][0].legend(handles=handles, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.28), handlelength=1.2)
    fig.suptitle(f"{DS_LABEL[ds]}, {MODEL_LABEL[model]}: decoding sweep (seed 0)", x=0.08, ha="left", fontsize=7.5)
    save(fig, out, f"fig_sweep_{ds}")
    print(f"[sweep {ds}] {len(d)} cells")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", type=Path, default=PAPER / "response" / "figs")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_cells(args.dataset)
    fig_tradeoff(df, args.dataset, args.out_dir)
    fig_cost(df, args.dataset, args.out_dir)
    fig_phi(args.dataset, args.out_dir)
    fig_logor(args.dataset, args.out_dir)
    fig_sweep(df, args.dataset, args.out_dir)


if __name__ == "__main__":
    main()
