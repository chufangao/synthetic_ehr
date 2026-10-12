"""Figure 1, bottom row: the three data panels of the page-1 headline figure.

The top panel (the axis diagram) is TikZ, inline in latex/main.tex. This script
draws the three plots that sit under it:

  left   joint structure against decoding steps on MIMIC-III, with the field's
         own per-code metric plotted alongside because it is flat: on that
         axis the entire effect is invisible.
  middle the share of the one-step to one-code-per-step gain recovered against
         raw step count, one curve per corpus: the four clinical curves nearly
         coincide and the non-clinical control does not (plan6 §3.5).
  right  how the step budget scales with codes per visit, log-log, with the fitted
         sub-linear rule (never labelled "square root": the body says to use
         the fitted rule, not the bare root).

All three read tables already on disk, so nothing re-runs on GPU:
  images/fig1_axis_mimic_table.csv   images/fig2_law_table.csv   images/fig2_law_fit.json
  images/fig0_headline_m_table.csv   (written by scripts/make_recovery_tables.py)

House figure rules (paper2_old/plan_ml4h.md rule 9): no panel letters; each
panel carries a short plain-word title that states its part of the story, with
the data context in a muted subtitle; a thin rule separates the panels; every
line and reference mark is labelled in the panel in words a general ML reader
can follow without the caption ("visit-length band" is never printed).

Colour: categorical slots of the validated reference palette, in fixed order.
Left: slot 1 (blue) is the result, slot 2 (orange) the field's metric. Right:
one slot per corpus, blue for MIMIC-III so the two panels agree on what blue
means, plus a marker shape per corpus as the secondary encoding the four-slot
palette needs; the fitted rule is ink, not a corpus colour. Axis labels are in
words, never symbols.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/make_fig0_headline.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated reference palette, light mode (references/palette.md).
C_PHI = "#2a78d6"        # slot 1, blue   -- the result / MIMIC-III
C_PREV = "#eb6834"       # slot 2, orange -- the field's metric / Synthea
C_AQUA = "#1baf7a"       # slot 3, aqua   -- MIMIC-IV
C_VIOLET = "#4a3aa7"     # slot 7, violet -- eICU
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8880"
RULE = "#c9c8c3"
SURFACE = "#ffffff"
SCRAMBLED_NULL_PHI = 0.137   # Section 4.1: rates preserved, every combination destroyed

# Corpus order is by codes per visit, the order Section 3 lists them in. Each
# corpus keeps its colour and marker everywhere in the paper's figures.
CORPORA = [
    ("synthea_covid_10k", "Synthea",   C_PREV,   "D"),
    ("eicu",              "eICU",      C_VIOLET, "s"),
    ("mimic_iv",          "MIMIC-IV",  C_AQUA,   "^"),
    ("mimic",             "MIMIC-III", C_PHI,    "o"),
]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        # Helvetica clone, so the plots match the TikZ panel above them, which
        # is set in \fontfamily{phv}.
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans",
                            "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "legend.fontsize": 6.6, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
        "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.6,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.labelcolor": INK, "text.color": INK,
        "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.8,
        "figure.dpi": 200,
    })


def titles(ax, title, subtitle):
    """Bold plain-word title (the panel's claim) over a muted one-line context.

    Both start at the panel's left edge, the y-axis label, so a title wider
    than the axes stays inside the panel instead of stretching the figure's
    bounding box (which would shrink the plots under \\linewidth). The x
    offset is resolved from the drawn y-label in align_titles().
    """
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=13)
    ax._subtitle = ax.text(0.0, 1.035, subtitle, transform=ax.transAxes, fontsize=6.6,
                           color=INK_MUTED, ha="left", va="bottom")


def align_titles(fig, axes):
    """Move each panel's title and subtitle to start above its y-axis label."""
    fig.canvas.draw()
    for ax in axes:
        bb = ax.yaxis.label.get_window_extent()
        x0 = ax.transAxes.inverted().transform((bb.x0, 0))[0]
        # loc="left" titles live in their own Text; re-setting with x moves it.
        ax.set_title(ax.get_title(loc="left"), loc="left", x=x0, fontsize=8.5,
                     fontweight="bold", color=INK, pad=13)
        ax._subtitle.set_x(x0)


def panel_left(ax, axis_csv, fit_json):
    """Joint structure rises and saturates; the field's metric never moves."""
    d = pd.read_csv(axis_csv).sort_values("K")
    k95 = float(json.load(open(fit_json))["K95"])

    ax.fill_between(d["K"], d["phi_ci_lo"], d["phi_ci_hi"],
                    color=C_PHI, alpha=0.16, lw=0, zorder=2)
    ax.plot(d["K"], d["phi"], "-o", color=C_PHI, ms=3.0, mew=0, zorder=4)
    ax.plot(d["K"], d["prevalence_pearson"], "--s", color=C_PREV, ms=2.6, mew=0,
            lw=1.5, zorder=3)

    # Direct labels beat a legend here: two series, and the whole point is the
    # contrast between what each one does as you move right. Every label sits
    # in a region the render showed to be empty of the knee line, the curve
    # and the markers.
    ax.text(1.0, 1.20, "Per-code rates (usual metric)", color=C_PREV,
            fontsize=6.8, va="top", ha="left", fontweight="bold")
    # Two lines so the label stays inside the axes at this panel width.
    ax.text(k95 * 1.15, 0.745, "Co-occurrence\n(joint structure, ours)", color=C_PHI,
            fontsize=6.8, va="center", ha="left", fontweight="bold", linespacing=1.15)

    # The premise, in one line: destroy every combination, keep every rate.
    ax.axhline(SCRAMBLED_NULL_PHI, color=INK_MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(4.35, SCRAMBLED_NULL_PHI + 0.03, "Null: rates kept,\ncombinations destroyed",
            fontsize=6.2, color=INK_2, va="bottom", ha="left")

    # The knee: the number the whole paper is about. Drawn as a segment so it
    # stops under the per-code-rate label instead of cutting through it.
    ax.vlines(k95, 0, 0.955, color=INK_2, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(k95 * 1.12, 0.51, f"Step budget: {k95:.1f} steps", fontsize=6.8,
            color=INK, va="bottom", ha="left")
    ax.text(k95 * 1.12, 0.31, "(fewest steps recovering 95%\nof the sequential score)",
            fontsize=6.0, color=INK_2, va="bottom", ha="left", linespacing=1.15)

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 39])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.93, 46)
    ax.set_ylim(0.0, 1.22)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Decoding steps per visit")
    # Two lines: a one-line label is taller than the axes at this figure height.
    ax.set_ylabel("Agreement\nwith real data")
    titles(ax, "Joint structure saturates\nafter a few steps",
           "MIMIC-III, one checkpoint, 200 most frequent codes")
    ax.grid(axis="y", zorder=0)
    return d.assign(scrambled_null_phi=SCRAMBLED_NULL_PHI, K95=k95)


def panel_middle(ax, curves_csv):
    """The four clinical recovery curves nearly coincide in raw steps.

    Each curve is a corpus's share of the one-step to one-code-per-step
    co-occurrence gain recovered at each step count (Equation 2 of the paper),
    normalised by that corpus's own two endpoints. Colours and markers are the
    right panel's, so its legend serves both panels; the non-clinical control is
    a grey dashed line labelled in place.
    """
    t = pd.read_csv(curves_csv)
    for key, name, col, mk in CORPORA:
        s = t[t["key"] == key].sort_values("K")
        ax.plot(s["K"], s["R"], "-", color=col, lw=1.2, zorder=3)
        ax.plot(s["K"], s["R"], ls="none", marker=mk, ms=2.8, mfc="none", mec=col,
                mew=0.8, zorder=4)
    s = t[t["key"] == "movielens"].sort_values("K")
    ax.plot(s["K"], s["R"], "--", color=INK_MUTED, lw=1.1, zorder=2)
    ax.text(5.6, 0.215, "MovieLens\n(non-clinical)", fontsize=6.4, color=INK_2,
            va="top", ha="left", linespacing=1.15)
    ax.text(2.35, 0.66, "Four clinical corpora\n(markers as at right)", fontsize=6.4,
            color=INK, va="top", ha="left", linespacing=1.15)

    ax.axhline(0.95, color=INK_2, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(1.0, 1.03, "95% target", fontsize=6.2, color=INK_2, va="bottom", ha="left")

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.93, 85)
    ax.set_ylim(0.0, 1.22)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Decoding steps per visit")
    ax.set_ylabel("Share of the gain\nrecovered")
    titles(ax, "The same curve on\nevery clinical corpus",
           "One-step to one-code-per-step gain, per corpus")
    ax.grid(axis="y", zorder=0)
    return t


def panel_right(ax, law_csv, law_fit):
    """The budget grows sub-linearly with codes per visit (fitted rule).

    One open marker per visit-length band (colour and shape per corpus); its
    height is the fewest steps at which 95% of the fully sequential
    co-occurrence score is recovered, which the y-axis label states in words.
    """
    t = pd.read_csv(law_csv)
    f = json.load(open(law_fit))
    a, b = float(f["a"]), float(f["b"])

    fit = t[t["source"] == "visit-length strata"]
    held = t[~t["source"].isin(["visit-length strata", "non-EHR (MovieLens)"])]

    handles = []
    for key, name, col, mk in CORPORA:
        s = fit[fit["dataset"] == key]
        ax.scatter(s["m"], s["K95"], s=19, marker=mk, facecolors="none",
                   edgecolors=col, linewidths=0.9, zorder=3)
        handles.append(mlines.Line2D([], [], ls="none", marker=mk, ms=4.2,
                                     mfc="none", mec=col, mew=0.9, label=name))
    ax.scatter(held["m"], held["K95"], s=11, marker="o", color=INK_2,
               linewidths=0, zorder=4)
    handles.append(mlines.Line2D([], [], ls="none", marker="o", ms=3.4,
                                 color=INK_2, label="Held-out point"))

    grid = np.logspace(np.log10(0.95), np.log10(58), 80)
    ax.plot(grid, a * grid ** b, color=INK, lw=1.4, zorder=2)
    ax.plot(grid, grid, color=INK_MUTED, lw=0.8, ls="--", zorder=1)
    # Both lines labelled in place; the legend carries the markers only. The
    # rule's label sits at the line's right end, past the last band.
    ax.text(58, a * 58 ** b * 1.12, "Fitted rule", fontsize=6.8, color=INK,
            ha="right", va="bottom")
    ax.text(10.3, 11.3, "One code per step", fontsize=6.4, color=INK_2,
            ha="right", va="center")

    ax.legend(handles=handles, loc="lower right", handlelength=1.0,
              handletextpad=0.35, labelspacing=0.18, borderaxespad=0.15,
              borderpad=0.2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.9, 60)
    ax.set_ylim(0.85, 13)
    ax.set_xlabel("Codes per visit")
    # The y-axis carries the marker definition, so the panel says what a
    # budget is without the caption.
    ax.set_ylabel("Steps to reach 95% of\nsequential co-occurrence")
    titles(ax, "Longer visits need more steps,\nbut far fewer than one per code",
           "Each marker: one corpus's visits of a given length")
    for axis in (ax.get_xaxis(), ax.get_yaxis()):
        axis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([1, 2, 5, 10, 20, 40])
    ax.set_yticks([1, 2, 5, 10])
    ax.grid(zorder=0)
    return t.assign(fit_a=a, fit_b=b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="paper1/images")
    p.add_argument("--outdir", default="paper1/images")
    # Sized to the full text width of the pmlr,twocolumn class so the panels
    # render 1:1 under \includegraphics[width=\linewidth]; the height is what
    # keeps the body inside the 8-page ML4H limit.
    p.add_argument("--width", type=float, default=6.5, help="figure width, inches")
    p.add_argument("--height", type=float, default=2.5, help="figure height, inches")
    args = p.parse_args()
    img, out = Path(args.images), Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    style()
    fig, (axl, axm, axr) = plt.subplots(1, 3, figsize=(args.width, args.height),
                                        gridspec_kw=dict(wspace=0.50))
    tl = panel_left(axl, img / "fig1_axis_mimic_table.csv", img / "fig1_fit_mimic.json")
    tm = panel_middle(axm, img / "fig0_headline_m_table.csv")
    tr = panel_right(axr, img / "fig2_law_table.csv", img / "fig2_law_fit.json")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.766, bottom=0.174)
    align_titles(fig, (axl, axm, axr))
    # Thin vertical rules between the plots, placed in each gap just right of
    # the left axes so they clear the next axes' tick labels and y-label.
    for a, b in ((axl, axm), (axm, axr)):
        gap_x = a.get_position().x1 + 0.30 * (b.get_position().x0 - a.get_position().x1)
        fig.add_artist(mlines.Line2D([gap_x, gap_x], [0.0, 1.0], transform=fig.transFigure,
                                     color=RULE, lw=0.6))

    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig0_headline_bc.{ext}", bbox_inches="tight")
    # Companion CSVs: no cell in the paper without a row behind it (plan E3.5).
    tl.to_csv(out / "fig0_headline_b_table.csv", index=False)
    tr.to_csv(out / "fig0_headline_c_table.csv", index=False)
    # The middle panel's companion CSV is its input, fig0_headline_m_table.csv.
    print(f"wrote {out}/fig0_headline_bc.pdf  (+png, + 2 companion CSVs; middle panel from {len(tm)} rows)")


if __name__ == "__main__":
    main()
