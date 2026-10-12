"""Figure 1, bottom row: the two data panels of the page-1 headline figure.

The top panel (the axis diagram) is TikZ, inline in latex/main.tex. This script
draws the two plots that sit under it:

  left   joint structure against decoding steps on MIMIC-III, with the field's
         own per-code metric plotted alongside because it is flat: on that
         axis the entire effect is invisible.
  right  how the step budget scales with set size, log-log, with the fitted
         sub-linear rule (never labelled "square root": the body says to use
         the fitted rule, not the bare root).

Both read the tables already on disk, so nothing re-runs on GPU:
  images/fig1_axis_mimic_table.csv   images/fig2_law_table.csv   images/fig2_law_fit.json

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
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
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
MASK = "#e6e5e0"
SURFACE = "#ffffff"
# Five bins of the share of sequential gain recovered: ColorBrewer YlGnBu,
# 5-class (colour-blind safe). A multi-hue ramp, because five steps of one blue
# were too close to tell apart on the page; hue and lightness both step, and the
# budget bin (95% and up) is the darkest.
RAMP = ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]
# Lines over the cells carry a halo so they read on light and dark cells alike.
HALO_INK = [pe.withStroke(linewidth=3.6, foreground=INK)]
HALO_SURF = [pe.withStroke(linewidth=2.8, foreground=SURFACE)]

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
    ax.text(1.0, 1.20, "Per-code rates (the usual metric)", color=C_PREV,
            fontsize=6.8, va="top", ha="left", fontweight="bold")
    # Two lines so the label stays inside the axes at this panel width.
    ax.text(k95 * 1.15, 0.745, "Co-occurrence\n(joint-structure metric, ours)", color=C_PHI,
            fontsize=6.8, va="center", ha="left", fontweight="bold", linespacing=1.15)

    # The premise, in one line: destroy every combination, keep every rate.
    ax.axhline(SCRAMBLED_NULL_PHI, color=INK_MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(4.35, SCRAMBLED_NULL_PHI + 0.03, "Null: rates kept, combinations destroyed",
            fontsize=6.2, color=INK_2, va="bottom", ha="left")

    # The knee: the number the whole paper is about. Drawn as a segment so it
    # stops under the per-code-rate label instead of cutting through it.
    ax.vlines(k95, 0, 0.955, color=INK_2, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(k95 * 1.12, 0.51, f"Step budget: {k95:.1f} steps", fontsize=6.8,
            color=INK, va="bottom", ha="left")
    ax.text(k95 * 1.12, 0.33, "(fewest steps recovering 95% of\nthe fully sequential score)",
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


def panel_right(ax, cax, band_csv, law_fit):
    """Quality by set size and step count, MIMIC-III: the budget is the 95% boundary.

    Each cell is one visit-length band (x) decoded at one step count (y), coloured
    by the share of the one-step-to-fully-sequential co-occurrence gain recovered
    there. The darkest bin starts at 95%, and the solid step line traces its lower
    edge: the first step count at which 95% is reached, which is the step budget
    as a function of set size, read off the raw grid. (The budgets the text
    reports are read off each band's fitted curve, Section 3, and sit inside the
    same cells.) The dash-dot line is the pooled four-corpus rule. Cells above
    the diagonal would need more steps than the visits have codes.
    """
    d = pd.read_csv(band_csv)
    g = (d.groupby(["band", "band_lo", "band_hi", "m_band_mean", "K"])
           .cooccur_pearson_phi.mean().reset_index())
    bands = (g[["band", "band_lo", "band_hi", "m_band_mean"]].drop_duplicates()
              .sort_values("m_band_mean").reset_index(drop=True))
    ks = np.array(sorted(g.K.unique()))
    R = np.full((len(ks), len(bands)), np.nan)
    rows = []
    for j, b in bands.iterrows():
        c = g[g.band == b.band].set_index("K").cooccur_pearson_phi
        q1, qf = float(c.loc[ks[0]]), float(c.loc[ks[-1]])
        for i, k in enumerate(ks):
            r = (float(c.loc[k]) - q1) / (qf - q1)
            masked = k > b.band_hi              # more steps than codes: not a real schedule
            R[i, j] = np.nan if masked else float(np.clip(r, 0.0, 1.0))
            rows.append(dict(band=b.band, m_band_mean=b.m_band_mean, K=int(k),
                             phi=float(c.loc[k]), recovered=r, plotted=not masked))
    # Cell edges: bands are contiguous in codes per visit; step counts split at
    # geometric midpoints of the grid.
    xe = np.array([1.0] + [float(h) + 0.5 for h in bands.band_hi])
    ye = np.concatenate([[ks[0] * 0.85], np.sqrt(ks[:-1] * ks[1:]), [ks[-1] * 1.08]])
    bins = [0.0, 0.5, 0.8, 0.9, 0.95, 1.0001]
    cmap = matplotlib.colors.ListedColormap(RAMP)
    norm = matplotlib.colors.BoundaryNorm(bins, cmap.N)
    ax.pcolormesh(xe, ye, np.where(np.isnan(R), 0.0, R), cmap=cmap, norm=norm,
                  edgecolors=SURFACE, linewidth=0.5, zorder=2, shading="flat")
    ax.pcolormesh(xe, ye, np.ma.masked_where(~np.isnan(R), np.zeros_like(R)),
                  cmap=matplotlib.colors.ListedColormap([MASK]), edgecolors=SURFACE,
                  linewidth=0.5, zorder=3, shading="flat")

    # The budget boundary: per band, the lower edge of the first cell at 95% or
    # more. A band that runs out of codes first (its curve never reaches 95% on
    # a real schedule) gets the top edge of its last real cell.
    bx, by = [], []
    for j in range(len(bands)):
        col = R[:, j]
        hit = np.where(col >= 0.95)[0]
        y = ye[hit[0]] if len(hit) else ye[np.where(~np.isnan(col))[0][-1] + 1]
        bx += [xe[j], xe[j + 1]]; by += [y, y]
    ax.plot(bx, by, color=SURFACE, lw=1.8, solid_joinstyle="miter", path_effects=HALO_INK,
            zorder=6)
    f = json.load(open(law_fit)); a, b = float(f["a"]), float(f["b"])
    grid = np.logspace(0, np.log10(xe[-1]), 60)
    RULE_LS = (0, (3, 1.5, 1, 1.5))
    ax.plot(grid, a * grid ** b, color=INK, lw=1.2, ls=RULE_LS, path_effects=HALO_SURF,
            zorder=5)
    ax.plot(grid, grid, color=INK_2, lw=0.9, ls="--", path_effects=HALO_SURF, zorder=5)

    handles = [
        mlines.Line2D([], [], color=SURFACE, lw=1.8, path_effects=HALO_INK,
                      label="Budget: 95% first reached"),
        mlines.Line2D([], [], color=INK, lw=1.2, ls=RULE_LS, path_effects=HALO_SURF,
                      label="Fitted rule, four corpora"),
        mlines.Line2D([], [], color=INK_2, lw=0.9, ls="--", path_effects=HALO_SURF,
                      label="One code per step"),
        mpatches.Patch(facecolor=MASK, edgecolor="none", label="More steps than codes"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, facecolor=SURFACE,
              edgecolor="none", framealpha=0.92, handlelength=1.3, handletextpad=0.4,
              labelspacing=0.2, borderaxespad=0.25, borderpad=0.3, handleheight=0.8)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(ye[0], ye[-1])
    for axis in (ax.get_xaxis(), ax.get_yaxis()):
        axis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([1, 2, 5, 10, 20, 39]); ax.set_yticks([1, 2, 4, 8, 16, 39])
    ax.set_xlabel("Set size (codes per visit)"); ax.set_ylabel("Decoding steps per visit")
    titles(ax, "Larger sets need more steps,\nbut far fewer than one per code",
           "MIMIC-III, share of the sequential gain recovered")

    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, boundaries=bins,
                                          ticks=[0.5, 0.8, 0.9, 0.95], spacing="uniform")
    cb.ax.set_yticklabels(["50%", "80%", "90%", "95%"])
    cb.ax.tick_params(length=2, width=0.5, labelsize=6.0, pad=1.5)
    cb.outline.set_visible(False)
    cb.set_label("Share of sequential gain recovered", fontsize=6.0, color=INK_2,
                 rotation=270, labelpad=9)
    out = pd.DataFrame(rows)
    return out.assign(fit_a=a, fit_b=b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="paper1/images")
    p.add_argument("--eval", default="results/eval/paper1_iclr",
                   help="per-band results (e13_mladder_mimic.csv)")
    p.add_argument("--outdir", default="paper1/images")
    # Sized to the full text width of the pmlr,twocolumn class so the panels
    # render 1:1 under \includegraphics[width=\linewidth]; the height is what
    # keeps the body inside the 8-page ML4H limit.
    p.add_argument("--width", type=float, default=6.0, help="figure width, inches")
    p.add_argument("--height", type=float, default=2.34, help="figure height, inches")
    args = p.parse_args()
    img, out, ev = Path(args.images), Path(args.outdir), Path(args.eval)
    out.mkdir(parents=True, exist_ok=True)

    style()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(args.width, args.height),
                                   gridspec_kw=dict(wspace=0.42))
    fig.subplots_adjust(left=0.105, right=0.905, top=0.766, bottom=0.174)
    pos = axr.get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0 + 0.08 * pos.height, 0.013, 0.84 * pos.height])
    tl = panel_left(axl, img / "fig1_axis_mimic_table.csv", img / "fig1_fit_mimic.json")
    tr = panel_right(axr, cax, ev / "e13_mladder_mimic.csv", img / "fig2_law_fit.json")
    align_titles(fig, (axl, axr))
    # Thin vertical rule between the two plots, placed in the gap just right of
    # the left axes so it clears the right axes' tick labels and y-label.
    gap_x = axl.get_position().x1 + 0.30 * (axr.get_position().x0 - axl.get_position().x1)
    fig.add_artist(mlines.Line2D([gap_x, gap_x], [0.0, 1.0], transform=fig.transFigure,
                                 color=RULE, lw=0.6))

    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig0_headline_bc.{ext}", bbox_inches="tight")
    # Companion CSVs: no cell in the paper without a row behind it (plan E3.5).
    tl.to_csv(out / "fig0_headline_b_table.csv", index=False)
    tr.to_csv(out / "fig0_headline_c_table.csv", index=False)
    print(f"wrote {out}/fig0_headline_bc.pdf  (+png, + 2 companion CSVs)")


if __name__ == "__main__":
    main()
