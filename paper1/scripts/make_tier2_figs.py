"""Figures 3 and 4 plus the E2.1 iso-quality panel (plan §0, §2.5, §6).

**Figure 3 -- named comorbidity pairs.** ~20 established Elixhauser/Charlson
associations: their phi at each K next to the group prevalence at each K. The
collapse of real comorbidities under a near-perfect prevalence score is the
single most persuasive object available to a health audience.

**Figure 4 -- the privacy-fidelity frontier.** x = phi, y = the privacy metric,
K as the path parameter. The rare-combination copy rate is plotted against its
**held-out real-data null**, because only the excess over that null is evidence
of copying -- a rate that rises but stays under the null is the generator
becoming as combination-faithful as real data, not leaking.

**E2.1 panel -- steps vs size.** phi against K, one line per code-head width at
matched training steps. Vertical separation is what parameters buy; horizontal
separation is what steps buy.

Colour: validated slots 1/2/3 in fixed order, never more than three on one
all-pairs panel. Every panel ships its companion CSV.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_iclr_figs import INK, INK_2, INK_MUTED, SURFACE, style

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"


def fig3(pairs_csv, outdir):
    d = pd.read_csv(pairs_csv)
    g = d.groupby(["pair", "K"]).agg(phi_real=("phi_real", "mean"),
                                     phi_syn=("phi_syn", "mean")).reset_index()
    ks = sorted(g.K.unique())
    lo, hi = ks[0], ks[-1]
    piv = g.pivot(index="pair", columns="K", values="phi_syn")
    real = g.groupby("pair").phi_real.first()
    order = real.sort_values(ascending=False).index
    piv, real = piv.loc[order], real.loc[order]

    style()
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    y = np.arange(len(order))
    ax.hlines(y, piv[lo], real, color=INK_MUTED, linewidth=1.0, zorder=1)
    ax.scatter(real, y, s=52, marker="o", color=INK, zorder=3, label="real data")
    ax.scatter(piv[hi], y, s=46, marker="D", facecolor="none", edgecolor=C1,
               linewidth=1.6, zorder=3, label="synthetic, one code/step")
    ax.scatter(piv[lo], y, s=52, marker="X", color=C2, zorder=3,
               label="synthetic, one step")
    ax.set_yticks(y)
    ax.set_yticklabels([p.replace("|", "  ↔  ").replace("_", " ") for p in order],
                       fontsize=7.5)
    ax.set_xlabel("how strongly the two diseases co-occur")
    ax.grid(axis="x", zorder=0); ax.set_axisbelow(True)
    # Above the axes, not inside: the strongest pairs sort to the bottom rows and a
    # lower-right legend lands on top of their three markers.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
              fontsize=8, frameon=False)
    ax.set_title("Established disease associations collapse at one decoding step",
                 fontsize=10, loc="left", pad=26, color=INK)
    fig.tight_layout()
    out = Path(outdir) / "fig3_named_pairs"
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    tbl = piv.copy(); tbl["phi_real"] = real
    tbl.to_csv(out.with_name("fig3_named_pairs_table").with_suffix(".csv"))
    err = {int(k): float(np.mean(np.abs(piv[k] - real))) for k in ks}
    print(f"[fig3] mean |phi_syn - phi_real| over {len(order)} named pairs: "
          + "  ".join(f"K={k}: {v:.4f}" for k, v in err.items()))
    return out


def fig4(priv_csv, rk_glob, outdir):
    p = pd.read_csv(priv_csv)
    rk = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(rk_glob))])
    rk = rk[(rk.family == "categorical") & (rk.decode_order == "random")]
    phi = rk.groupby("K").cooccur_pearson_phi.mean()
    g = p.groupby("K").agg(copy=("copy_rate_unique_train", "mean"),
                           null=("copy_rate_unique_train_holdout_null", "mean"),
                           aa_es=("aa_es", "mean"), aa_ts=("aa_ts", "mean")).reset_index()
    g["phi"] = g.K.map(phi)
    g["aa_gap"] = g.aa_es - g.aa_ts
    g = g.dropna(subset=["phi"]).sort_values("phi")

    # One panel, not two (plan5_reviewed R8/R9, 2026-09-04): the nearest-neighbour
    # adversarial gap spans 3.5e-4 across the axis, which is a sentence, not a
    # panel. Its values still ship in the companion CSV (aa_gap).
    style()
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    ax.plot(g.phi, g["copy"], color=C1, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)
    for _, r in g.iterrows():
        ax.annotate(f"K={int(r.K)}", (r.phi, r["copy"]), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color=INK_2)
    ax.axhline(g["null"].iloc[0], color=INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.text(g.phi.min(), g["null"].iloc[0] * 1.04,
            "held-out real-data null", fontsize=8, color=INK_2, va="bottom")
    ax.set_xlabel("do the right codes co-occur?")
    ax.set_ylabel("rare-combination copy rate")
    ax.set_ylim(0, max(g["null"].max(), g["copy"].max()) * 1.35)
    ax.grid(zorder=0); ax.set_axisbelow(True)
    ax.set_title("Copying stays under what real data does", fontsize=9.5,
                 loc="left", color=INK)
    fig.tight_layout()
    out = Path(outdir) / "fig4_privacy_frontier"
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    g.to_csv(out.with_name("fig4_privacy_frontier_table").with_suffix(".csv"), index=False)
    print(f"[fig4] copy rate {g['copy'].min():.5f}->{g['copy'].max():.5f} against a "
          f"null of {g['null'].iloc[0]:.5f}; aa gap {g.aa_gap.min():.5f}->{g.aa_gap.max():.5f}")
    return out


def fig_e21(head_glob, outdir):
    rows = []
    for f in sorted(glob.glob(head_glob)):
        hd = int(Path(f).stem.split("head")[1].split("_")[0])
        d = pd.read_csv(f)
        d = d[(d.family == "categorical") & (d.decode_order == "random")]
        for k, v in d.groupby("K").cooccur_pearson_phi.mean().items():
            rows.append({"head_d": hd, "K": k, "phi": v})
    if not rows:
        return None
    df = pd.DataFrame(rows).groupby(["head_d", "K"]).phi.mean().reset_index()
    style()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for c, (hd, g) in zip([C1, C2, C3], df.groupby("head_d")):
        g = g.sort_values("K")
        ax.plot(g.K, g.phi, color=c, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.0,
                label=f"code head width {hd}")
    ax.set_xscale("log")
    ks = sorted(df.K.unique())
    ax.set_xticks(ks); ax.set_xticklabels([str(int(k)) for k in ks]); ax.minorticks_off()
    ax.set_xlabel("decoding steps per visit")
    ax.set_ylabel("do the right codes co-occur?")
    ax.grid(zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Scaling steps moves quality; scaling width barely does", fontsize=10, loc="left",
                 color=INK, pad=10)
    fig.tight_layout()
    out = Path(outdir) / "fig_e21_steps_vs_size"
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    df.to_csv(out.with_name("fig_e21_steps_vs_size_table").with_suffix(".csv"), index=False)
    p = df.pivot(index="K", columns="head_d", values="phi")
    d_steps = float(p.loc[4].mean() - p.loc[1].mean())
    d_width = float(p[p.columns.max()].loc[4] - p[p.columns.min()].loc[4])
    print(f"[e21] K=1->4 at fixed width: {d_steps:+.4f} phi;  "
          f"width x{p.columns.max()//p.columns.min()} at fixed K=4: {d_width:+.4f} phi  "
          f"-> steps buy {d_steps/max(d_width,1e-9):.1f}x what width buys")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", default="results/eval/paper1_iclr/e24_downstream_mimic_pairs.csv")
    ap.add_argument("--privacy", default="results/eval/paper1_iclr/e25_privacy_mimic.csv")
    ap.add_argument("--rk", default="results/eval/paper1_iclr/rk_mimic_random_s*.csv")
    ap.add_argument("--heads", default="results/eval/paper1_iclr/rk_mimic_head*_s*.csv")
    ap.add_argument("--outdir", default="paper1/images")
    a = ap.parse_args(argv)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    for fn, args in ((fig3, (a.pairs, a.outdir)), (fig4, (a.privacy, a.rk, a.outdir)),
                     (fig_e21, (a.heads, a.outdir))):
        try:
            o = fn(*args)
            if o:
                print(f"  wrote {o}.pdf (+ .png, + table CSV)")
        except Exception as e:                                    # noqa: BLE001
            print(f"  {fn.__name__} skipped: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
