"""Regenerate all paper figures from results/eval/aggregate_metrics.csv.

Run from the minimal_tabular_baseline/ directory:
    conda run -n seq python paper/scripts/make_figs.py

Single-column NeurIPS sizing + seaborn whitegrid theme + colorblind palette.
"""
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from pathlib import Path

CSV = Path("results/eval/aggregate_metrics.csv")
OUT = Path("paper/images")
OUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=0.85)
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
PALETTE = sns.color_palette("colorblind")

df = pd.read_csv(CSV)
# paper1 R14: since the multi-seed fix the aggregate can contain replicate rows
# whose `variant` carries a `__s<N>` tag (seed 0 keeps the bare name). Every
# figure below is a single-point-per-variant plot, and two of them select
# variants by PREFIX (`variant.str.startswith("ar_mh")`, and the sort-all-
# variants appendix bar), so replicates would silently appear as extra bars.
# Restrict to seed 0 here; dispersion belongs in the tables, via
# paper1/tools/aggregate_seeds.py.
if "seed" in df.columns:
    df = df[df["seed"] == 0].copy()
mimic = df[(df.model == "seqsyntab") & (df.dataset == "mimic")].copy()
synth = df[(df.model == "seqsyntab") & (df.dataset == "synthea_covid_10k")].copy()
halo_mimic = df[(df.model == "halo") & (df.dataset == "mimic")].iloc[0]
prompt_mimic = df[(df.model == "promptehr") & (df.dataset == "mimic")].iloc[0]

mimic["is_ar"] = mimic.variant.str.startswith("ar_mh")

# Single canonical denominator (SeqSynTab harness; most bars are SeqSynTab).
MLE_REAL = 0.7872


_HEADLINE_VARIANTS = [
    "baseline", "no_fft", "boost_contrastive", "flow_matching",
    "pooled_latent", "no_contrastive",
    "ar_mh", "ar_mh_no_contrastive", "ar_mh_fm",
    "ar_mh_pooled_latent", "ar_mh_boost_contrastive",
]
# Display-friendly names, keyed by raw variant slug. Used wherever a variant
# label is rendered to readers; raw slugs never appear in published figures.
_PRETTY = {
    "baseline":                 "Focal (default)",
    "no_fft":                   "Focal $-$ FFT",
    "boost_contrastive":        "Focal + InfoNCE boost",
    "flow_matching":            "Focal + Flow Matching",
    "pooled_latent":            "Focal + pooled latent",
    "no_contrastive":           "Focal $-$ InfoNCE",
    "ar_mh":                    "AR (default)",
    "ar_mh_no_contrastive":     "AR $-$ InfoNCE",
    "ar_mh_fm":                 "AR + Flow Matching",
    "ar_mh_pooled_latent":      "AR + pooled latent",
    "ar_mh_boost_contrastive":  "AR + InfoNCE boost",
}


# Fixed family colours used by every paper figure that splits AR vs. focal.
_AR_COLOR    = "#1F4E79"  # deep blue
_FOCAL_COLOR = "#C04F15"  # deep terracotta


# Five focal/AR variant pairs (the only pairs where the same modifier was
# applied to both decoder heads). Each tuple is (display label, focal slug,
# AR slug). Order = top-to-bottom in each panel.
_PAIRS = [
    ("Default (EDM, sequential)",       "baseline",          "ar_mh"),
    ("$+$ Flow Matching",               "flow_matching",     "ar_mh_fm"),
    ("$+$ Pooled latent",               "pooled_latent",     "ar_mh_pooled_latent"),
    ("$+$ InfoNCE boost ($\\lambda{=}5$)","boost_contrastive","ar_mh_boost_contrastive"),
    ("$-$ InfoNCE",                     "no_contrastive",    "ar_mh_no_contrastive"),
]


def fig_headline():
    """1x4 paired-dumbbell plot: AR-head vs focal-head across five variant pairs.

    Each panel = one metric. Each row within a panel = one (focal, AR) pair,
    rendered as a dumbbell: focal-head dot (terracotta) connected to AR-head
    dot (blue) by a thin grey line. For privacy axes we plot the absolute
    deviation from the ideal so "left = better" reads consistently in every
    panel. Pair labels appear only on the leftmost panel (sharey).
    """
    rows = []
    for label, focal_v, ar_v in _PAIRS:
        f = mimic[mimic.variant == focal_v].iloc[0]
        a = mimic[mimic.variant == ar_v   ].iloc[0]
        rows.append({
            "pair":           label,
            "MLE_focal":      f.MLE_Synth_Accuracy,
            "MLE_ar":         a.MLE_Synth_Accuracy,
            "Pearson_focal":  f.Prevalence_Pearson,
            "Pearson_ar":     a.Prevalence_Pearson,
            "MIAdev_focal":   abs(f.MIA_Accuracy - 0.5),
            "MIAdev_ar":      abs(a.MIA_Accuracy - 0.5),
            "nnaarabs_focal": abs(f.nnaar),
            "nnaarabs_ar":    abs(a.nnaar),
        })
    pairs_df = pd.DataFrame(rows)

    panels = [
        ("Utility (MLE_Synth)",         "MLE_focal",      "MLE_ar",      None,        "right"),
        ("Fidelity (Prev. Pearson)",    "Pearson_focal",  "Pearson_ar",  None,        "right"),
        ("Privacy: $|$MIA $-$ 0.5$|$",  "MIAdev_focal",   "MIAdev_ar",   (0.0, None), "left"),
        ("Privacy: $|$nnaar$|$",        "nnaarabs_focal", "nnaarabs_ar", (0.0, None), "left"),
    ]

    n_pairs = len(pairs_df)
    y = np.arange(n_pairs)

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.4), sharey=True,
                             gridspec_kw={"wspace": 0.16})

    for ax, (title, fcol, acol, xlim, better_side) in zip(axes, panels):
        # Connector + dots.
        for yi, (_, r) in zip(y, pairs_df.iterrows()):
            ax.plot([r[fcol], r[acol]], [yi, yi],
                    color="0.7", lw=1.6, zorder=2)
        ax.scatter(pairs_df[fcol], y, s=110, color=_FOCAL_COLOR,
                   edgecolor="white", lw=1.4, zorder=4)
        ax.scatter(pairs_df[acol], y, s=110, color=_AR_COLOR,
                   edgecolor="white", lw=1.4, zorder=4)

        # Value labels above each dot (avoids horizontal overlap when dots close).
        for yi, (_, r) in zip(y, pairs_df.iterrows()):
            xf, xa = r[fcol], r[acol]
            ax.annotate(f"{xf:.3f}", xy=(xf, yi),
                        xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom",
                        fontsize=7.5, color=_FOCAL_COLOR)
            ax.annotate(f"{xa:.3f}", xy=(xa, yi),
                        xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom",
                        fontsize=7.5, color=_AR_COLOR,
                        fontweight="semibold")

        ax.set_title(title, fontsize=11, pad=10)
        ax.grid(axis="x", color="0.88", lw=0.6, zorder=1)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.5)
        if xlim is not None:
            ax.set_xlim(xlim)

        # Show `better →` or `← better` arrow at panel bottom-right/left.
        if better_side == "right":
            ax.text(0.99, -0.20, r"better $\rightarrow$",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=9, color="0.35", style="italic")
        else:
            ax.text(0.01, -0.20, r"$\leftarrow$ better",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=9, color="0.35", style="italic")

    # Pair labels on the leftmost panel only.
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(pairs_df["pair"].tolist(), fontsize=10.5)
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", which="both", length=0, pad=6)
    # Extra headroom so the topmost row's value labels don't get clipped.
    axes[0].set_ylim(n_pairs - 0.5, -0.7)

    legend_elems = [
        Line2D([0], [0], marker="o", linestyle="",
               markerfacecolor=_FOCAL_COLOR, markeredgecolor="white",
               markersize=10, label="Focal multi-hot head"),
        Line2D([0], [0], marker="o", linestyle="",
               markerfacecolor=_AR_COLOR, markeredgecolor="white",
               markersize=10, label="AR multi-hot head"),
    ]
    fig.legend(handles=legend_elems, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, fontsize=11.5, handletextpad=0.5,
               columnspacing=3.0)

    fig.suptitle("Decoder-head swap across five matched focal/AR variant pairs (MIMIC-III)",
                 fontsize=13, fontweight="semibold", y=0.995)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.86, bottom=0.13)
    fig.savefig(OUT / "fig_headline.pdf")
    plt.close(fig)


_BASELINE_COLOR = "#7A7A7A"  # neutral grey for HALO/PromptEHR reference markers

_PAPER_TEX = Path("paper/example_paper.tex")


def _parse_metric_cell(cell):
    """Parse a single latex metric cell like '$0.747_{0.004}$' or '$\\mathbf{0.500}_{0.006}$'.

    Returns the float mean (subscript std-dev is discarded).
    """
    s = cell.strip()
    s = s.replace("$", "")
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"_\{[^}]*\}", "", s)
    s = s.strip()
    return float(s)


def _parse_mimic_table_from_latex(tex_path=_PAPER_TEX):
    """Extract `tab:mimic_results` rows directly from the latex source.

    Single source of truth for `fig_method_scatter` — no `aggregate_metrics.csv`.
    Reads only the *active* (non-commented) AUTO_TABLE block; the alternate
    commented-out block is skipped. Returns a DataFrame with columns:
    [label, head, sampler, geometry, contrastive,
     MLE_Synth, Pearson, MIA, nnaar].
    """
    text = Path(tex_path).read_text()

    begin = re.search(r"^\s*%\s*AUTO_TABLE_BEGIN:\s*mimic\s*$", text, re.M)
    end = re.search(r"^\s*%\s*AUTO_TABLE_END:\s*mimic\s*$", text, re.M)
    if not begin or not end:
        raise RuntimeError("Could not locate AUTO_TABLE_{BEGIN,END}: mimic markers")
    block = text[begin.end():end.start()]

    rows = []
    head = "baseline"
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        if line.startswith("\\midrule") or line.startswith("\\bottomrule"):
            continue
        if "\\textit" in line:
            if "focal" in line.lower():
                head = "focal"
            elif "autoregressive" in line.lower() or "ar" in line.lower():
                head = "ar"
            continue
        if "&" not in line:
            continue
        if not line.endswith("\\\\"):
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        if len(cells) != 5:
            continue
        label = cells[0].strip()
        try:
            mle = _parse_metric_cell(cells[1])
            pearson = _parse_metric_cell(cells[2])
            mia = _parse_metric_cell(cells[3])
            nnaar = _parse_metric_cell(cells[4])
        except ValueError:
            continue

        sampler = "fm" if label.startswith("FM") else "diff"
        geometry = "pooled" if "Pooled" in label else "seq"
        if "Boost Contrastive" in label:
            contrastive = "boost"
        elif "No Contrastive" in label:
            contrastive = "no"
        else:
            contrastive = "default"

        rows.append({
            "label": label,
            "head": head,
            "sampler": sampler,
            "geometry": geometry,
            "contrastive": contrastive,
            "MLE_Synth": mle,
            "Pearson": pearson,
            "MIA": mia,
            "nnaar": nnaar,
        })

    return pd.DataFrame(rows)


def _shade_cluster(ax, xs, ys, color, pad=0.012):
    """Soft rounded background patch around a SeqSynTab cluster.

    Padded axis-aligned bbox rather than a true convex hull — cleaner for
    n=5--6 points, no scipy dependency, makes within-cluster spread legible
    without dominating the figure.
    """
    from matplotlib.patches import FancyBboxPatch
    if len(xs) == 0:
        return
    x0, x1 = float(min(xs)) - pad, float(max(xs)) + pad
    y0, y1 = float(min(ys)) - pad, float(max(ys)) + pad
    patch = FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        linewidth=0, facecolor=color, alpha=0.10, zorder=2,
    )
    ax.add_patch(patch)


def fig_method_scatter():
    """1x2 scatter centred on within-SeqSynTab structure.

    Left panel  — Utility (MLE_Synth)   vs. Fidelity (Prev. Pearson). Up-right is better.
    Right panel — Utility (MLE_Synth)   vs. Privacy (|nnaar|).         Down-right is better.

    SeqSynTab is the focus: focal-head (terracotta) and AR-head (blue) clusters
    are visually dominant, with shaded hulls and a focal-to-AR head-swap arrow
    on each panel. HALO and PromptEHR are demoted to neutral-grey reference
    markers — present for context but not the visual focus.
    """
    df = _parse_mimic_table_from_latex()
    df["nnaar_abs"] = df["nnaar"].abs()
    seq = df[df["head"].isin(["focal", "ar"])]
    focal_df = seq[seq["head"] == "focal"]
    ar_df    = seq[seq["head"] == "ar"]
    halo   = df[df["label"] == "HALO"].iloc[0]
    prompt = df[df["label"] == "PromptEHR"].iloc[0]

    # Axis ranges derived from the data so newly-added pooled rows don't clip.
    mle_min = float(min(seq["MLE_Synth"].min(), halo["MLE_Synth"], prompt["MLE_Synth"]))
    mle_max = float(max(seq["MLE_Synth"].max(), halo["MLE_Synth"], prompt["MLE_Synth"]))
    xlim = (mle_min - 0.04, mle_max + 0.04)
    pearson_min = float(min(seq["Pearson"].min(), halo["Pearson"], prompt["Pearson"]))
    pearson_lim = (max(0.0, pearson_min - 0.05), 1.02)
    nnaar_max = float(max(seq["nnaar_abs"].max(), abs(halo["nnaar"]), abs(prompt["nnaar"])))
    nnaar_lim = (-0.02, nnaar_max + 0.04)

    panels = [
        # (title, x_col, y_col, y_label, y_better_dir, y_lim)
        ("Utility vs. Fidelity",
         "MLE_Synth", "Pearson",
         "Prev. Pearson  (higher $=$ better)",
         "up",   pearson_lim),
        ("Utility vs. Privacy",
         "MLE_Synth", "nnaar_abs",
         r"$|$nnaar$|$  (lower $=$ better)",
         "down", nnaar_lim),
    ]

    halo_y_priv   = abs(halo["nnaar"])
    prompt_y_priv = abs(prompt["nnaar"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6),
                             gridspec_kw={"wspace": 0.22})

    for ax, (title, xcol, ycol, ylabel, better_dir, ylim) in zip(axes, panels):
        focal = focal_df
        ar    = ar_df

        # 1. Shaded background hulls behind each SeqSynTab cluster — make the
        #    within-SeqSynTab structure pop without overpowering the dots.
        _shade_cluster(ax, focal[xcol], focal[ycol], _FOCAL_COLOR)
        _shade_cluster(ax, ar[xcol],    ar[ycol],    _AR_COLOR)

        # 2. Baselines — neutral-grey reference markers, plotted FIRST so the
        #    SeqSynTab dots draw on top.
        if ycol == "Pearson":
            halo_y, prompt_y = halo[ycol], prompt[ycol]
        else:
            halo_y, prompt_y = halo_y_priv, prompt_y_priv
        halo_x, prompt_x = halo["MLE_Synth"], prompt["MLE_Synth"]

        # Drawn at zorder=10 (above the SeqSynTab dots at zorder=7) with a
        # white path-effect stroke so the `x` reads cleanly when it lands
        # inside the AR cluster.
        marker_pe = [pe.withStroke(linewidth=3.5, foreground="white")]
        text_pe   = [pe.withStroke(linewidth=2.0, foreground="white")]
        ax.scatter([halo_x], [halo_y], s=110, marker="x",
                   color=_BASELINE_COLOR, lw=2.2, zorder=10,
                   path_effects=marker_pe)
        ax.scatter([prompt_x], [prompt_y], s=110, marker="x",
                   color=_BASELINE_COLOR, lw=2.2, zorder=10,
                   path_effects=marker_pe)
        ax.annotate("HALO", xy=(halo_x, halo_y),
                    xytext=(7, 4), textcoords="offset points",
                    fontsize=8.5, color=_BASELINE_COLOR,
                    ha="left", va="bottom", zorder=10,
                    path_effects=text_pe)
        ax.annotate("PromptEHR", xy=(prompt_x, prompt_y),
                    xytext=(7, 4), textcoords="offset points",
                    fontsize=8.5, color=_BASELINE_COLOR,
                    ha="left", va="bottom", zorder=10,
                    path_effects=text_pe)

        # 3. SeqSynTab — visually dominant.
        ax.scatter(focal[xcol], focal[ycol], s=130, color=_FOCAL_COLOR,
                   edgecolor="white", lw=1.6, alpha=0.95, zorder=7,
                   label="SeqSynTab — focal head")
        ax.scatter(ar[xcol], ar[ycol], s=130, color=_AR_COLOR,
                   edgecolor="white", lw=1.6, alpha=0.95, zorder=7,
                   label="SeqSynTab — AR head")

        # 4. Decoder-head-swap arrow from focal centroid to AR centroid.
        fx, fy = float(focal[xcol].mean()), float(focal[ycol].mean())
        ax_, ay_ = float(ar[xcol].mean()),  float(ar[ycol].mean())
        ax.annotate(
            "", xy=(ax_, ay_), xytext=(fx, fy),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32",
                            color="0.30", lw=1.6, alpha=0.85),
            zorder=6,
        )
        # Mid-arrow label, lightly offset perpendicular to the arrow.
        midx, midy = 0.5 * (fx + ax_), 0.5 * (fy + ay_)
        dx, dy = ax_ - fx, ay_ - fy
        norm = (dx * dx + dy * dy) ** 0.5 or 1.0
        if better_dir == "up":
            off_x, off_y = -dy / norm * 0.030, dx / norm * 0.030
        else:
            off_x, off_y =  dy / norm * 0.022, -dx / norm * 0.022
        ax.text(midx + off_x, midy + off_y,
                "decoder-head\nswap",
                fontsize=8.5, color="0.22", ha="center", va="center",
                style="italic", zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white",
                          ec="none", alpha=0.85))

        ax.set_title(title, fontsize=12, pad=8, fontweight="semibold")
        ax.set_xlabel("MLE_Synth  (higher $=$ better)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, color="0.90", lw=0.6, zorder=1)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.5)

        # Direction-of-goodness arrow inside the panel (corner).
        if better_dir == "up":
            ax.text(0.985, 0.02, "↗ better", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9, color="0.30",
                    style="italic")
        else:
            ax.text(0.985, 0.97, "↘ better", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9, color="0.30",
                    style="italic")

    # 5. Within-SeqSynTab callouts on the left panel — these are the actual
    #    findings the figure exists to communicate.
    ax_left = axes[0]
    ar_top = ar_df.sort_values("Pearson").iloc[-1]
    ax_left.annotate(
        "AR cluster:\nFM $\\gtrsim$ EDM, seq $\\gg$ pooled,\n"
        "contrastive boost helps",
        xy=(ar_top["MLE_Synth"], ar_top["Pearson"]),
        xytext=(-220, -8), textcoords="offset points",
        fontsize=8.5, color=_AR_COLOR, ha="left", va="top",
        arrowprops=dict(arrowstyle="-", color=_AR_COLOR, lw=0.8,
                        shrinkA=2, shrinkB=4),
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.22", fc="white",
                  ec=_AR_COLOR, lw=0.6, alpha=0.95),
    )
    focal_centroid_x = float(focal_df["MLE_Synth"].mean())
    focal_centroid_y = float(focal_df["Pearson"].mean())
    ax_left.annotate(
        "Focal cluster:\ndecoder bottleneck caps\nutility AND fidelity",
        xy=(focal_centroid_x, focal_centroid_y),
        xytext=(120, -10), textcoords="offset points",
        fontsize=8.5, color=_FOCAL_COLOR, ha="left", va="top",
        arrowprops=dict(arrowstyle="-", color=_FOCAL_COLOR, lw=0.8,
                        shrinkA=2, shrinkB=4),
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.22", fc="white",
                  ec=_FOCAL_COLOR, lw=0.6, alpha=0.95),
    )

    # Compact legend that does not give baselines equal billing.
    legend_elems = [
        Line2D([0], [0], marker="o", linestyle="",
               markerfacecolor=_FOCAL_COLOR, markeredgecolor="white",
               markersize=11, label="SeqSynTab — focal head"),
        Line2D([0], [0], marker="o", linestyle="",
               markerfacecolor=_AR_COLOR, markeredgecolor="white",
               markersize=11, label="SeqSynTab — AR head"),
        Line2D([0], [0], marker="x", linestyle="",
               markeredgecolor=_BASELINE_COLOR, markerfacecolor=_BASELINE_COLOR,
               markersize=9, mew=1.6, label="HALO / PromptEHR (reference)"),
    ]
    fig.legend(handles=legend_elems, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               fontsize=10.5, handletextpad=0.4, columnspacing=2.2)

    fig.suptitle("MIMIC-III: SeqSynTab decoder-head swap dominates the "
                 "(utility, fidelity, privacy) frontier",
                 fontsize=12.5, fontweight="semibold", y=0.995)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.20)
    fig.savefig(OUT / "fig_method_scatter.pdf")
    plt.close(fig)


def fig_seed_sweep():
    """Bar chart of MLE_Synth across no_fft seeds, with HALO reference line. Appendix."""
    seed_variants = ["no_fft", "no_fft_seed25", "no_fft_seed50",
                     "no_fft_seed75", "no_fft_seed100"]
    sub = mimic[mimic.variant.isin(seed_variants)].copy()
    sub["seed"] = sub.variant.str.extract(r"seed(\d+)").fillna("0").astype(int)
    sub = sub.sort_values("seed")

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    sns.barplot(data=sub, x="seed", y="MLE_Synth_Accuracy",
                color=PALETTE[0], ax=ax)
    ax.axhline(halo_mimic.MLE_Synth_Accuracy, ls="--", color=PALETTE[3], lw=1.0,
               label=f"HALO MLE_Synth = {halo_mimic.MLE_Synth_Accuracy:.3f}")
    for bar in ax.patches:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=6.5)
    ax.set_xlabel("latent_seed_strength $\\times$ 100  (100 = decode real latents)")
    ax.set_ylabel("MLE_Synth on MIMIC-III")
    ax.set_ylim(0, max(halo_mimic.MLE_Synth_Accuracy, sub.MLE_Synth_Accuracy.max()) * 1.18)
    ax.set_title("Latent-seed ablation: post-encoder pathway is the bottleneck")
    ax.legend(loc="upper right", fontsize=6.5, frameon=False)
    fig.savefig(OUT / "fig_seed_sweep.pdf")
    plt.close(fig)


def fig_pearson_sorted():
    """Horizontal bar: Pearson sorted across all SeqSynTab MIMIC variants. Appendix."""
    sub = mimic.sort_values("Prevalence_Pearson").copy()
    sub["family"] = np.where(sub.is_ar, "AR head", "Focal head")

    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    sns.barplot(data=sub, y="variant", x="Prevalence_Pearson",
                hue="family", dodge=False,
                palette={"AR head": PALETTE[0], "Focal head": PALETTE[7]},
                ax=ax, orient="h")
    ax.axvline(halo_mimic.Prevalence_Pearson, ls="--", color=PALETTE[3], lw=1.0,
               label=f"HALO = {halo_mimic.Prevalence_Pearson:.3f}")
    ax.axvline(prompt_mimic.Prevalence_Pearson, ls=":", color=PALETTE[2], lw=1.0,
               label=f"PromptEHR = {prompt_mimic.Prevalence_Pearson:.3f}")
    ax.set_xlabel("Prevalence Pearson on MIMIC-III")
    ax.set_ylabel("")
    ax.set_xlim(0.3, 1.02)
    ax.set_title("All SeqSynTab variants: AR head clears the 0.99 cliff")
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)
    fig.savefig(OUT / "fig_pearson_sorted.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_headline()
    fig_method_scatter()
    fig_seed_sweep()
    fig_pearson_sorted()
    print(f"Wrote 4 figures to {OUT.resolve()}")
