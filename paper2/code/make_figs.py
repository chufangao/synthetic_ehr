"""Auto-generate the paper's figures from paper2_old/results/ (no hand-drawn data).

Writes latex/figures/:

  fig_hero.pdf        -- Figure 1 hero, three titled stages separated by
                         rules (no panel letters): the failure mode
                         (schematic, the one drawn panel), the
                         measure-and-nudge loop, and measured rank-vs-
                         prevalence spectra (real vs reference decoding vs
                         calibrated) for two generators on MIMIC-III, mean
                         over 3 seeds, from each cell's synth.csv and the
                         frozen train split; binned spectra are cached in
                         results/analysis/hero_spectrum_mimic.csv (delete
                         it to recompute)
  fig_mass.pdf        -- headline small-multiples: per-stratum emitted/real
                         prevalence-mass ratio, reference vs calibrated
                         decoding, generators x {MIMIC-III, MIMIC-IV, eICU}
                         (mean over seeds, from results/analysis/tail_mass_*.csv)
  fig_trace.pdf       -- the loop as measured: two titled panels separated
                         by a thin rule (no panel letters): per-round
                         full-vocabulary mass ratio traces (left) and mean |bias|
                         per round (right), both from
                         results/<model>/mimic/calib__s0/calib_trace.json

Usage: python make_figs.py [--out-dir ../latex/figures]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PAPER_ROOT = Path(__file__).parents[1]

# Print-safe two-tone: identity is carried by lightness (survives grayscale
# rendering and every CVD type), not hue.
C_REF = "#b8bfc7"    # reference decoding: light gray
C_CAL = "#1f4e79"    # calibrated: dark blue
# Okabe-Ito subset for the trace lines (CVD-safe), plus per-line markers and
# direct labels so identity never rides on color alone.
TRACE_STYLE = {
    "halo":      dict(color="#0072B2", marker="o", label="HALO", dy=6),
    "gpt2":      dict(color="#000000", marker="v", label="GPT-2", dy=7),
    "promptehr": dict(color="#D55E00", marker="s", label="PromptEHR", dy=-7),
    "medgan":    dict(color="#CC79A7", marker="^", label="MedGAN", dy=0,
                      dy_b=-7),
    # CorGAN converges to the same point as HALO; label it mid-line instead.
    "corgan":    dict(color="#009E73", marker="D", label="CorGAN", dy=-8,
                      lx=1),
}

MODEL_LABEL = {"halo": "HALO", "gpt2": "GPT-2", "promptehr": "PromptEHR",
               "medgan": "MedGAN", "corgan": "CorGAN"}
PANEL_ORDER = ["halo", "gpt2", "promptehr", "medgan", "corgan"]
STRATA = ["bot5", "bot25", "bot50", "mid25_75", "top25"]
STRATA_LABEL = ["5", "25", "50", "mid", "top"]

FLOOR = 3e-4  # log-axis floor; exact zeros are drawn as a "0" marker, no bar

plt.rcParams.update({
    # Serif + STIX math to sit naturally next to the paper's Computer Modern.
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})

INK = "#3a3f45"       # primary annotation ink
INK_MUTED = "#6b7280"  # secondary annotation ink

# Decoder-family grouping drawn above the panels (indices into PANEL_ORDER).
FAMILY_GROUPS = [
    (0, 0, "sigmoid–Bernoulli AR"),
    (1, 2, "truncated-softmax AR"),
    (3, 4, "GAN, threshold decode"),
]
# One-line diagnosis of the reference decoding, printed inside each panel.
PANEL_TAG = {
    "halo": "over-emits 2–3.5×",
    "gpt2": "tail deleted",
    "promptehr": "tail deleted",
    "medgan": "over-emits up to 344×",
    "corgan": "tail zeroed exactly",
}


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#d9dde2", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


# Row order, label, and y-range per dataset (MIMIC-IV needs headroom for
# MedGAN's 4e4x over-emission; eICU's shallow tail stays near 1).
MASS_DATASETS = [
    ("mimic", "MIMIC-III\n6,955 codes", (FLOOR, 5e3), [1e-3, 1e-1, 1e1, 1e3]),
    ("mimic_iv", "MIMIC-IV\n9,155 codes", (FLOOR, 8e4),
     [1e-3, 1e-1, 1e1, 1e3]),
    ("eicu", "eICU\n941 codes", (3e-3, 3e1), [1e-2, 1e-1, 1, 1e1]),
]


def fig_mass(analysis_dir: Path, out: Path):
    nrows, ncols = len(MASS_DATASETS), len(PANEL_ORDER)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4, 4.0), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.995, top=0.855, bottom=0.115,
                        wspace=0.12, hspace=0.22)
    x = np.arange(len(STRATA))
    w = 0.36
    for row, (ds, ds_label, ylim, yticks) in enumerate(MASS_DATASETS):
        df = pd.read_csv(analysis_dir / f"tail_mass_{ds}.csv")
        df["variant_base"] = df["variant"].str.replace(r"__s\d+$", "",
                                                       regex=True)
        g = (df.groupby(["model", "variant_base", "stratum"])["mass_ratio"]
               .mean().unstack("stratum"))
        floor = ylim[0]
        for col, model in enumerate(PANEL_ORDER):
            ax = axes[row, col]
            _style_axis(ax)
            missing = not any((model, v) in g.index
                              for v in ("vanilla", "calib"))
            if missing:
                # Missing cell (HALO x MIMIC-IV): keep the frame, say why.
                ax.text(0.5, 0.5, "not run\n(sampler cost)",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=5.6, color=INK_MUTED, style="italic")
            for dx, (variant, color, name) in enumerate(
                    [("vanilla", C_REF, "reference decoding"),
                     ("calib", C_CAL, "calibrated")]):
                if (model, variant) not in g.index:
                    continue
                vals = np.array([g.loc[(model, variant)].get(s, np.nan)
                                 for s in STRATA], dtype=float)
                pos = x + (dx - 0.5) * (w + 0.07)
                drawable = vals > floor
                ax.bar(pos[drawable], np.maximum(vals[drawable], floor),
                       width=w, color=color, zorder=3, edgecolor="white",
                       linewidth=0.3,
                       label=name if (row, col) == (0, 0) else None)
                for xi, v in zip(pos, vals):
                    if v <= floor:  # exact-zero (or sub-floor) annihilation
                        ax.text(xi, floor * 1.35, "0", ha="center",
                                va="bottom", fontsize=5.2, color=INK_MUTED,
                                zorder=4)
            if not missing:
                ax.axhline(1.0, color=INK, linewidth=0.7,
                           linestyle=(0, (4, 2)), zorder=2)
            ax.set_yscale("log")
            ax.set_ylim(*ylim)
            ax.set_xticks(x, STRATA_LABEL)
            ax.set_xlim(-0.62, len(STRATA) - 0.38)
            ax.tick_params(length=2)
            if row == 0:
                ax.set_title(MODEL_LABEL[model], pad=1.5, fontsize=7.5)
                ax.text(0.5, 0.965, PANEL_TAG[model], transform=ax.transAxes,
                        ha="center", va="top", fontsize=5.6, style="italic",
                        color=INK_MUTED)
            if col == 0:
                ax.set_yticks(yticks)
                ax.yaxis.set_minor_formatter(plt.NullFormatter())
                ax.set_ylabel(ds_label, fontsize=6.5)
            else:
                ax.set_yticks(yticks)
                ax.set_yticklabels([])
                ax.yaxis.set_minor_formatter(plt.NullFormatter())
    fig.text(0.012, (0.855 + 0.115) / 2, "emitted/real prevalence mass "
             "(dashed: ideal = 1)", fontsize=6.5, color=INK, rotation=90,
             ha="left", va="center")
    fig.supxlabel("code stratum by training-prevalence rank "
                  "(bottom 5% / 25% / 50% of codes, mid 25–75%, top 25%)",
                  fontsize=6.3, y=0.012, color=INK)
    fig.legend(loc="upper right", bbox_to_anchor=(0.998, 1.005), ncol=2,
               frameon=False, fontsize=6.3, handlelength=1.1,
               handleheight=0.9, columnspacing=0.9)
    # Decoder-family brackets above the top-row panel titles.
    for i0, i1, label in FAMILY_GROUPS:
        b0 = axes[0, i0].get_position()
        b1 = axes[0, i1].get_position()
        xm = (b0.x0 + b1.x1) / 2
        y = 0.925
        fig.add_artist(plt.Line2D([b0.x0 + 0.004, b1.x1 - 0.004], [y, y],
                                  color=INK_MUTED, linewidth=0.6,
                                  transform=fig.transFigure))
        fig.text(xm, y + 0.012, label, ha="center", va="bottom",
                 fontsize=6.2, color=INK)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_mass] wrote {out}")


BOX_PAD = 0.012   # FancyBboxPatch pad (data units); arrows start/end here


def _box(ax, xy, w, h, text, fc="#eef1f4", ec="#4a4f55", fs=6.3,
         pad=BOX_PAD, tc=None):
    """Rounded box centred at xy. The drawn box is the nominal (w, h) plus
    `pad` on every side, so callers that attach arrows must use the padded
    edges (see _edges)."""
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad={pad},rounding_size=0.04",
                                linewidth=0.7, facecolor=fc, edgecolor=ec,
                                zorder=3, clip_on=False))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4,
            color=tc if tc else "black", linespacing=1.15)


def _edges(xy, w, h, pad=BOX_PAD):
    """(left, right, top, bottom) of the drawn (padded) box."""
    x, y = xy
    return x - w / 2 - pad, x + w / 2 + pad, y + h / 2 + pad, y - h / 2 - pad


def _arrow(ax, a, b, text=None, ts=5.4, rad=0.0, toff=(0, 0.055),
           color=INK, lw=0.9, ms=7.5, ha="center"):
    """Arrow from a to b, drawn ABOVE the boxes so the head is never hidden.
    Endpoints should sit on the padded box edges; no extra shrink."""
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms,
                                 linewidth=lw, color=color, zorder=6,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0.5, shrinkB=0.5, clip_on=False))
    if text:
        mx, my = (a[0] + b[0]) / 2 + toff[0], (a[1] + b[1]) / 2 + toff[1]
        ax.text(mx, my, text, ha=ha, va="center", fontsize=ts,
                color=INK_MUTED, zorder=7)



C_VAN = "#D55E00"   # reference (published) decoding, Okabe-Ito vermillion
HERO_MODELS = [("gpt2", "GPT-2 (softmax, top-$k$ truncation)"),
               ("corgan", "CorGAN (0.5 threshold)")]
HERO_BINS = 50
HERO_FLOOR = 8e-6   # exactly-zero bins are drawn on this floor


def hero_spectrum(results_root: Path, data_dir: Path, cache: Path):
    """Binned rank-vs-prevalence spectra on MIMIC-III.

    Codes are ranked by training prevalence and cut into HERO_BINS
    equal-count bins; per bin we store the mean real prevalence and the mean
    synthetic prevalence for every (model, variant, seed). Cached to
    results/analysis so the figure rebuilds without touching the data."""
    if cache.exists():
        return pd.read_csv(cache)
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_to_pyhealth import _parse_multicat, ehr_patient_split, load_dataset
    from tail_mass import patient_prevalence

    df, _, _, multi_cols, seq_key, _ = load_dataset("mimic", data_dir)
    code_col = multi_cols[0]
    train_ids, _ = ehr_patient_split("mimic", df, seq_key)
    train_df = df[df[seq_key].astype(str).isin(set(train_ids))]
    pi_star, _ = patient_prevalence(train_df, seq_key, code_col)
    codes = sorted(pi_star, key=lambda c: -pi_star[c])   # common -> rare
    ps = np.array([pi_star[c] for c in codes])
    edges = np.linspace(0, len(codes), HERO_BINS + 1).astype(int)
    rows = []
    for model, _ in HERO_MODELS:
        for variant in ("vanilla", "calib"):
            for seed in (0, 1, 2):
                f = (results_root / model / "mimic" / f"{variant}__s{seed}"
                     / "synth.csv")
                if not f.exists():
                    continue
                syn = pd.read_csv(f)
                syn[code_col] = syn[code_col].map(_parse_multicat)
                ph_d, _ = patient_prevalence(syn, "SUBJECT_ID", code_col)
                ph = np.array([ph_d.get(c, 0.0) for c in codes])
                for b in range(HERO_BINS):
                    lo, hi = edges[b], edges[b + 1]
                    rows.append(dict(model=model, variant=variant, seed=seed,
                                     bin=b, rank_lo=lo, rank_hi=hi,
                                     real_mean=ps[lo:hi].mean(),
                                     syn_mean=ph[lo:hi].mean()))
    out = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    print(f"[fig_hero] cached spectra -> {cache}")
    return out


def fig_hero(results_root: Path, data_dir: Path, out: Path):
    """Figure 1: the paper's story in three stages, no panel letters.

    Left: what goes wrong (schematic). Middle: the measure-and-nudge loop.
    Right: measured rank-vs-prevalence spectra, reference vs calibrated,
    for a truncated-softmax and a threshold decoder.
    """
    spec = hero_spectrum(results_root, data_dir,
                         results_root / "analysis" / "hero_spectrum_mimic.csv")
    fig = plt.figure(figsize=(6.5, 2.5))
    L, R, TOP, BOT = 0.012, 0.995, 0.855, 0.16
    w1, w2, gap = 0.235, 0.31, 0.048
    x1 = L
    x2 = x1 + w1 + gap
    x3 = x2 + w2 + gap
    w3 = R - x3
    r1, r2 = x2 - gap / 2, x3 - gap / 2          # the two vertical rules
    c1, c2, c3 = r1 / 2, (r1 + r2) / 2, (r2 + 1.0) / 2
    ttl = dict(fontsize=7.6, color=INK, ha="center", va="bottom")
    foot = dict(fontsize=6.0, color=INK_MUTED, ha="center", va="top")

    # ---- stage 1: what goes wrong (schematic) -----------------------------
    fig.text(c1, 0.915, "Rare codes are dropped or inflated", **ttl)
    ax = fig.add_axes([x1, BOT, w1, TOP - BOT])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x0, xe, yb, yh = 0.13, 0.99, 0.20, 0.50
    t = np.linspace(0, 1, 240)
    real = yb + yh * np.exp(-3.4 * t)
    ax.fill_between(x0 + (xe - x0) * t, yb, real, color=C_REF, alpha=0.6,
                    linewidth=0, zorder=2)
    # a decoder that keeps the head and loses the tail
    cut = 0.45
    tm = t[t <= cut]
    xs = np.concatenate([x0 + (xe - x0) * tm, [x0 + (xe - x0) * cut, xe]])
    ys = np.concatenate([yb + yh * np.exp(-3.4 * tm) * 1.05, [yb, yb]])
    ax.plot(xs, ys, color=C_VAN, linewidth=1.3, zorder=4)
    # a decoder that inflates the tail: branches off the real curve
    t_end, t_br = 0.72, 0.28
    tt = t[(t >= t_br) & (t <= t_end)]
    mult = 1.0 + 2.6 * (tt - t_br) / (t_end - t_br)
    ax.plot(x0 + (xe - x0) * tt, yb + yh * np.exp(-3.4 * tt) * mult,
            color=C_VAN, linewidth=1.0, linestyle=(0, (1.6, 1.6)), zorder=4)
    ax.plot([x0, xe], [yb, yb], color=INK, linewidth=0.6, zorder=3)
    ax.text(x0 + 0.045, yb + yh * 0.13, "Real data", fontsize=6.0,
            color="#5b6169", zorder=5)
    ax.annotate("Too many", xy=(x0 + (xe - x0) * 0.54,
                                yb + yh * np.exp(-3.4 * 0.54) * 2.5),
                xytext=(x0 + (xe - x0) * 0.46, yb + yh * 0.84),
                fontsize=6.0, color=C_VAN, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", linewidth=0.5, color=C_VAN,
                                shrinkA=1, shrinkB=2))
    ax.annotate("None at all", xy=(x0 + (xe - x0) * 0.87, yb),
                xytext=(x0 + (xe - x0) * 0.87, yb + 0.10),
                fontsize=6.0, color=C_VAN, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", linewidth=0.5, color=C_VAN,
                                shrinkA=1, shrinkB=2))
    ax.text(x0 + 0.03, yb + yh + 0.035, "Published decoding",
            fontsize=6.0, color=C_VAN, ha="left", va="bottom", zorder=5)
    ax.text((x0 + xe) / 2, yb - 0.075,
            "Diagnosis codes, common $\\rightarrow$ rare",
            fontsize=6.0, color=INK_MUTED, ha="center", va="top")
    ax.text(0.5, -0.07, "The decoding rule sets which way each model errs",
            transform=ax.transAxes, **foot)

    # ---- stage 2: the calibration loop --------------------------------------
    # Vertical pipeline: frozen generator (input, not a step) -> three steps
    # -> return arc on the left ("repeat 5 rounds") -> exit arrow on the
    # right from the sampling step ("after round 5: final dataset"). Boxes
    # are laid out from a gap budget so every arrow has a visible shaft and
    # head; arrows are drawn above the boxes (zorder 6).
    fig.text(c2, 0.915, "Measure and nudge at sampling time", **ttl)
    ax = fig.add_axes([x2, BOT, w2, TOP - BOT])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    cx, bw = 0.5, 0.54
    gap, y_top = 0.095, 0.975          # gap between padded edges; top edge
    steps = [  # (nominal height, text, style)
        (0.10, "Trained generator (frozen)",
         dict(fc="#dbe4ee", ec="#1f4e79")),
        (0.14, "Add a per-code bias\nto the decoder logits",
         dict(fc=C_CAL, ec=C_CAL, tc="white")),
        (0.14, "Sample 2,000 patients,\ncount each code", {}),
        (0.19, "Compare each count with\nthe training rate, nudge\n"
               "the bias by the log-ratio", {}),
    ]
    ys, y = [], y_top
    for h, _, _ in steps:
        yc = y - BOX_PAD - h / 2
        ys.append(yc)
        y = yc - h / 2 - BOX_PAD - gap
    boxes = []
    for (h, text, style), yc in zip(steps, ys):
        _box(ax, (cx, yc), bw, h, text, fs=5.8, **style)
        boxes.append(_edges((cx, yc), bw, h))
    # straight arrows between consecutive boxes, labelled with what flows
    flow = ["Code logits", "Samples", "Per-code counts"]
    for up, down, lab in zip(boxes, boxes[1:], flow):
        # up/down are (left, right, top, bottom) of the padded boxes; do
        # not unpack into r1/r2, those are the stage-rule positions.
        _arrow(ax, (cx, up[3]), (cx, down[2]))
        ax.text(cx + 0.035, (up[3] + down[2]) / 2, lab, ha="left",
                va="center", fontsize=5.3, color=INK_MUTED, zorder=7)
    # the loop closes on the bias box: the only thing that changes
    gl, gr, gt, gb = boxes[1]
    nl, nr, nt, nb = boxes[3]
    _arrow(ax, (nl, ys[3]), (gl, ys[1]), rad=-0.45)
    ax.text(0.105, (boxes[0][3] + gt) / 2 + 0.005, "Repeat\n5 rounds",
            ha="center", va="center", fontsize=5.8, color=C_CAL, zorder=7,
            linespacing=1.1)
    ax.text(gr + 0.02, ys[1], "The only\nthing tuned", ha="left",
            va="center", fontsize=5.3, color=C_CAL, zorder=7,
            linespacing=1.1)
    # exit: after the last round the sampling step writes the final dataset
    sr, x_exit = boxes[2][1], 0.985
    _arrow(ax, (sr, ys[2]), (x_exit, ys[2]))
    # right-aligned at the arrow tip so the label clears the box edge
    ax.text(x_exit, ys[2] + 0.035, "After round 5:\nfinal dataset",
            ha="right", va="bottom", fontsize=5.3, color=INK_MUTED,
            zorder=7, linespacing=1.1)
    ax.text(0.5, -0.07, "No gradients, no retraining, five small batches",
            transform=ax.transAxes, **foot)

    # ---- stage 3: measured spectra, reference vs calibrated ---------------
    fig.text(c3, 0.915, "Calibration restores the rare-code tail", **ttl)
    g = (spec.groupby(["model", "variant", "bin"])
         [["real_mean", "syn_mean", "rank_lo", "rank_hi"]].mean()
         .reset_index())
    n = len(HERO_MODELS)
    sgap = 0.05
    sh = (TOP - BOT - sgap * (n - 1)) / n
    m3 = 0.055                        # equal margins around the plot box
    xl, xr = r2 + m3, 1.0 - m3
    for i, (model, label) in enumerate(HERO_MODELS):
        y0 = TOP - (i + 1) * sh - i * sgap
        ax = fig.add_axes([xl, y0, xr - xl, sh])
        _style_axis(ax)
        ax.grid(False)
        sub = g[g.model == model]
        van = sub[sub.variant == "vanilla"].sort_values("bin")
        cal = sub[sub.variant == "calib"].sort_values("bin")
        xc = (van.rank_lo.values + van.rank_hi.values) / 2
        real = van.real_mean.values
        ax.fill_between(xc, HERO_FLOOR, real, color=C_REF, alpha=0.6,
                        linewidth=0, zorder=2, label="Real data")
        ax.plot(xc, np.maximum(van.syn_mean.values, HERO_FLOOR), color=C_VAN,
                linewidth=1.1, zorder=3, label="Published decoding")
        ax.plot(xc, np.maximum(cal.syn_mean.values, HERO_FLOOR), color=C_CAL,
                linewidth=1.2, zorder=4, label="After calibration")
        ax.set_yscale("log")
        ax.set_ylim(HERO_FLOOR * 0.28, 1.6)
        ax.set_xlim(0, van.rank_hi.max())
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks([1e-4, 1e-2])
        ax.set_yticklabels(["0.01%", "1%"], fontsize=5.6)
        ax.set_xticks([])
        ax.tick_params(length=2, pad=1.5)
        ax.text(0.98, 0.94, label, transform=ax.transAxes, fontsize=5.8,
                color=INK, ha="right", va="top", zorder=5)
        zero = van.syn_mean.values <= 0
        if zero.any():
            ax.text(xc[zero].mean(), HERO_FLOOR * 0.78, "Nothing emitted",
                    fontsize=5.3, color=C_VAN, ha="center", va="top",
                    zorder=5)
        if i == 0:
            ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.84),
                      frameon=False, fontsize=5.6, handlelength=1.3,
                      handletextpad=0.5, labelspacing=0.3, borderaxespad=0.0)
        if i == n - 1:
            ax.set_xlabel("Diagnosis codes, common $\\rightarrow$ rare",
                          fontsize=6.0, labelpad=2.0, color=INK_MUTED)
    fig.text(xl - 0.042, TOP + 0.006, "Patients carrying the code",
             ha="left", va="bottom", fontsize=5.8, color=INK_MUTED)

    # ---- thin rules between the three stages ------------------------------
    for xr_ in (r1, r2):
        fig.add_artist(Line2D([xr_, xr_], [0.03, 0.95], color="#c6ccd2",
                              linewidth=0.7, transform=fig.transFigure,
                              zorder=1))

    # Crop vertically to the ink but keep the full width, so every stage's
    # region is exactly rule-to-rule (or rule-to-edge) and stays centred.
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    crop = Bbox([[0.0, tb.y0 - 0.02], [fig.get_figwidth(), tb.y1 + 0.02]])
    fig.savefig(out, bbox_inches=crop)
    plt.close(fig)
    print(f"[fig_hero] wrote {out}")


def fig_trace(results_root: Path, out: Path):
    fig, (ax_r, ax_b) = plt.subplots(1, 2, figsize=(6.4, 1.9))
    traces = {}
    for model in TRACE_STYLE:
        f = results_root / model / "mimic" / "calib__s0" / "calib_trace.json"
        if f.exists():
            traces[model] = json.load(open(f))

    # ---- left: full-vocabulary mass ratio per round ------------------------------
    _style_axis(ax_r)
    ax_r.set_title("Emitted mass converges toward real", fontsize=7.5, pad=2)
    for model, t in traces.items():
        st = TRACE_STYLE[model]
        r = [e["pi_hat_tail_mean"] / max(e["pi_star_tail_mean"], 1e-12)
             for e in t]
        rounds = [e["round"] for e in t]
        ax_r.plot(rounds, r, color=st["color"], marker=st["marker"],
                  markersize=3, linewidth=1.2, zorder=3)
        li = st.get("lx", len(rounds) - 1)
        ax_r.annotate(st["label"], (rounds[li], r[li]),
                      xytext=(4 if li == len(rounds) - 1 else 0,
                              st.get("dy", 0)),
                      textcoords="offset points", fontsize=6.0,
                      color=st["color"], va="center",
                      ha="left" if li == len(rounds) - 1 else "center")
    ax_r.axhline(1.0, color="#4a4f55", linewidth=0.7, linestyle="--",
                 zorder=2)
    ax_r.set_yscale("log")
    ax_r.set_xlabel("calibration round $k$", fontsize=6.5)
    ax_r.set_ylabel("$\\hat{\\pi}/\\pi^{*}$ (all codes)", fontsize=6.5)
    ax_r.set_xticks(range(5))
    ax_r.set_xlim(-0.2, 5.4)
    ax_r.margins(x=0.12)
    ax_r.tick_params(length=2)

    # ---- right: how hard the controller pushes -----------------------------
    _style_axis(ax_b)
    ax_b.set_title("Bias each decoder needs", fontsize=7.5, pad=2)
    for model, t in traces.items():
        st = TRACE_STYLE[model]
        b = [e["bias_abs_mean"] for e in t]
        rounds = [e["round"] for e in t]
        ax_b.plot(rounds, b, color=st["color"], marker=st["marker"],
                  markersize=3, linewidth=1.2, zorder=3)
        ax_b.annotate(st["label"], (rounds[-1], b[-1]),
                      xytext=(4, st.get("dy_b", st.get("dy", 0))),
                      textcoords="offset points",
                      fontsize=6.0, color=st["color"], va="center", ha="left")
    ax_b.axhline(4.0, color="#4a4f55", linewidth=0.7, linestyle="--",
                 zorder=2)
    ax_b.text(0.02, 4.0, "clamp $C=4$", fontsize=5.8, color="#4a4f55",
              va="bottom")
    ax_b.set_xlabel("calibration round $k$", fontsize=6.5)
    ax_b.set_ylabel("mean $|b_k|$ over codes", fontsize=6.5)
    ax_b.set_xticks(range(5))
    ax_b.set_xlim(-0.2, 5.4)
    ax_b.set_ylim(0, 4.6)
    ax_b.margins(x=0.12)
    ax_b.tick_params(length=2)

    fig.tight_layout()
    # Thin vertical rule between the two panels (house figure convention:
    # titled panels separated by rules instead of (a)/(b) letters).
    xm = 0.5 * (ax_r.get_position().x1 + ax_b.get_position().x0)
    fig.add_artist(Line2D([xm, xm], [0.02, 0.98], color="#c6ccd2",
                          linewidth=0.7, transform=fig.transFigure,
                          zorder=1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig_trace] wrote {out}")


SCATTER_MODELS = PANEL_ORDER  # all five generators
SCATTER_FLOOR = 5e-5  # rail where pi_hat = 0 codes are drawn


def fig_scatter(results_root: Path, data_dir: Path, out: Path):
    """Per-code prevalence scatter (train pi* vs synthetic pi_hat), MIMIC-III,
    reference vs calibrated, for every generator (S4)."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_to_pyhealth import _parse_multicat, ehr_patient_split, load_dataset
    from tail_mass import patient_prevalence

    df, _, _, multi_cols, seq_key, _ = load_dataset("mimic", data_dir)
    code_col = multi_cols[0]
    train_ids, _ = ehr_patient_split("mimic", df, seq_key)
    train_df = df[df[seq_key].astype(str).isin(set(train_ids))]
    pi_star, _ = patient_prevalence(train_df, seq_key, code_col)
    codes = sorted(pi_star)
    ps = np.array([pi_star[c] for c in codes])

    fig, axes = plt.subplots(2, len(SCATTER_MODELS), figsize=(6.4, 2.75),
                             sharex=True, sharey=True)
    for col, model in enumerate(SCATTER_MODELS):
        for row, (variant, label) in enumerate(
                [("vanilla", "reference"), ("calib", "calibrated")]):
            ax = axes[row, col]
            _style_axis(ax)
            f = results_root / model / "mimic" / f"{variant}__s0" / "synth.csv"
            if not f.exists():
                ax.set_axis_off()
                continue
            syn = pd.read_csv(f)
            syn[code_col] = syn[code_col].map(_parse_multicat)
            pi_hat_d, _ = patient_prevalence(syn, "SUBJECT_ID", code_col)
            ph = np.array([pi_hat_d.get(c, 0.0) for c in codes])
            zero = ph <= 0
            ax.plot([SCATTER_FLOOR, 1], [SCATTER_FLOOR, 1], color="#4a4f55",
                    linewidth=0.7, linestyle="--", zorder=2)
            ax.scatter(ps[~zero], ph[~zero], s=2, color=C_CAL, alpha=0.25,
                       linewidths=0, zorder=3, rasterized=True)
            ax.scatter(ps[zero], np.full(zero.sum(), SCATTER_FLOOR), s=2,
                       color="#b8bfc7", alpha=0.35, linewidths=0, zorder=3,
                       rasterized=True)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(2e-5, 1)
            ax.set_ylim(3e-5, 1)
            n0 = int(zero.sum())
            ax.text(0.04, 0.95, f"{n0:,} unemitted",
                    transform=ax.transAxes, fontsize=5.4, color="#4a4f55",
                    va="top")
            if row == 0:
                ax.set_title(MODEL_LABEL[model], pad=2)
            if col == 0:
                ax.set_ylabel(f"{label}\n$\\hat{{\\pi}}$ (synthetic)",
                              fontsize=6.5)
            if row == 1:
                ax.set_xlabel("$\\pi^{*}$ (real train)", fontsize=6.5)
            ax.tick_params(length=2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[fig_scatter] wrote {out}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=PAPER_ROOT / "results")
    p.add_argument("--data-dir", type=Path, default=PAPER_ROOT.parent / "data")
    p.add_argument("--out-dir", type=Path,
                   default=PAPER_ROOT / "latex" / "figures")
    p.add_argument("--skip-scatter", action="store_true",
                   help="skip the (slower) per-code scatter figure")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_hero(args.results_dir, args.data_dir,
             args.out_dir / "fig_hero.pdf")
    fig_mass(args.results_dir / "analysis", args.out_dir / "fig_mass.pdf")
    fig_trace(args.results_dir, args.out_dir / "fig_trace.pdf")
    if not args.skip_scatter:
        fig_scatter(args.results_dir, args.data_dir,
                    args.out_dir / "fig_scatter_mimic.pdf")


if __name__ == "__main__":
    main()
