"""Render the long-tailed ICD9 ablation figure from long_tailed_metrics.csv.

Run from the minimal_tabular_baseline/ directory:
    conda run -n seq python paper/scripts/make_long_tailed_figs.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

CSV = Path("results/eval/long_tailed_metrics.csv")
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

# Order, label, color per (model, variant) pair.
SERIES = [
    (("promptehr", "baseline"),               "PromptEHR",         PALETTE[0], "o"),
    (("halo",      "baseline"),               "HALO",              PALETTE[2], "s"),
    (("seqsyntab", "ar_mh_boost_contrastive"),"SeqSynTab AR+contr",PALETTE[3], "^"),
    (("seqsyntab", "ar_mh_fm"),               "SeqSynTab AR+FM",   PALETTE[1], "D"),
]

PANELS = [
    ("nnaar",              "NNAAR",                 r"$\uparrow$ better",  None),
    ("MLE_Difference",     "MLE difference",        r"$|\cdot| \downarrow$ better", 0.0),
    ("MIA_F1",             "MIA F1",                r"$\approx 0.5$ ideal", 0.5),
    ("Prevalence_Pearson", "Prevalence Pearson",    r"$\uparrow$ better", None),
]


def main():
    df = pd.read_csv(CSV)
    df["icd_bottom_pct"] = df["icd_bottom_pct"].astype(float)
    df = df.sort_values("icd_bottom_pct")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), sharex=True)
    for ax, (col, title, subtitle, ref) in zip(axes, PANELS):
        for (model, variant), label, color, marker in SERIES:
            sub = df[(df["model"] == model) & (df["variant"] == variant)]
            if sub.empty:
                continue
            ax.plot(sub["icd_bottom_pct"], sub[col],
                    marker=marker, color=color, label=label, linewidth=1.3, markersize=4)
        if ref is not None:
            ax.axhline(ref, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(f"{title}  ({subtitle})")
        ax.set_xlabel("Bottom-cumulative-count cutoff (%)")
        ax.set_xticks([75, 82.5, 90, 95, 97.5, 99])
        ax.tick_params(axis="x", labelrotation=0)
    axes[0].set_ylabel("metric value")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=len(SERIES), frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = OUT / "fig_long_tailed.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
