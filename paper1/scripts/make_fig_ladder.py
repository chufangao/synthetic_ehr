"""fig:ladder -- the scaling exponent against the recovery target (plan6 §8.3).

One curve per instrument. At every target from 80% to 99%, each of the 28
visit-length bands' budgets is read directly off its seed-mean recovery curve
(``make_iclr_figs.k95_direct``), one power law is fitted across the bands, and
its slope is the exponent at that target. Held-out likelihood is read the same
way on the 25 bands that carry it (``nllband_*_nllbands.csv``, sign flipped so
higher is better), regressed against the same codes-per-visit values as the
co-occurrence bands. The ribbon resamples bands; the companion CSV also carries
the interval that resamples corpora, which the text quotes at the 95% target.

CSV-only; nothing re-runs on GPU.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/make_fig_ladder.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "scripts"))
from make_iclr_figs import INK, INK_2, INK_MUTED, SURFACE, k95_direct, style  # noqa: E402

C_PHI = "#2a78d6"        # slot 1, blue   -- co-occurrence, as everywhere
C_PREV = "#eb6834"       # slot 2, orange -- the second series
CLINICAL = ["synthea_covid_10k", "eicu", "mimic_iv", "mimic"]
TARGETS = np.round(np.arange(0.80, 0.9901, 0.005), 3)
N_BOOT = 1000


def load_bands(ev):
    cooc, nll = [], []
    m_of = {}
    for ds in CLINICAL:
        d = pd.read_csv(ev / f"e13_mladder_{ds}.csv")
        for band, g in d.groupby("band", sort=False):
            agg = (g.groupby("K").agg(q=("cooccur_pearson_phi", "mean"),
                                      m=("m_band_mean", "first"))
                    .reset_index().sort_values("K"))
            if len(agg) < 3 or not np.isfinite(agg.q).all():
                continue
            m_of[(ds, band)] = float(agg.m.iloc[0])
            cooc.append({"ds": ds, "band": band, "m": m_of[(ds, band)],
                         "K": agg.K.to_numpy(float), "q": agg.q.to_numpy(float)})
        n = pd.read_csv(ev / f"nllband_{ds}_nllbands.csv")
        for band, g in n.groupby("band", sort=False):
            g = g.sort_values("K")
            if len(g) < 3:
                continue
            nll.append({"ds": ds, "band": band,
                        "m": m_of.get((ds, band), float(g.m_band_mean.iloc[0])),
                        "K": g.K.to_numpy(float), "q": -g.nll_per_code.to_numpy(float)})
    return cooc, nll


def budgets_at(bands, targets):
    """Budget per band and target, read once; the fits below reuse it."""
    out = np.full((len(bands), len(targets)), np.nan)
    for i, b in enumerate(bands):
        for j, t in enumerate(targets):
            out[i, j] = k95_direct(b["K"], b["q"], t)["K95"]
    return out


def slope(m, k):
    ok = np.isfinite(k) & (k > 0)
    if ok.sum() < 3 or len(np.unique(m[ok])) < 2:
        return np.nan, np.nan, np.nan, int(ok.sum())
    X = np.c_[np.ones(ok.sum()), np.log(m[ok])]
    c = np.linalg.lstsq(X, np.log(k[ok]), rcond=None)[0]
    res = np.log(k[ok]) - X @ c
    return float(c[1]), float(np.exp(c[0])), float(np.sqrt(np.mean(res ** 2))), int(ok.sum())


def ladder(bands, targets, instrument, rng):
    m = np.array([b["m"] for b in bands])
    ds = np.array([b["ds"] for b in bands])
    K = budgets_at(bands, targets)
    corpora = sorted(set(ds))
    idx_by = {c: np.where(ds == c)[0] for c in corpora}
    band_draws = [rng.integers(0, len(bands), len(bands)) for _ in range(N_BOOT)]
    corp_draws = [np.concatenate([idx_by[c] for c in rng.choice(corpora, len(corpora))])
                  for _ in range(N_BOOT)]
    rows = []
    for j, t in enumerate(targets):
        b, a, rmse, n = slope(m, K[:, j])
        bb = np.array([slope(m[i], K[i, j])[0] for i in band_draws])
        cb = np.array([slope(m[i], K[i, j])[0] for i in corp_draws])
        rows.append({"target": float(t), "instrument": instrument, "n_bands": n,
                     "exponent": b, "prefactor": a, "rmse_log": rmse,
                     "ci_bands_lo": float(np.nanpercentile(bb, 2.5)),
                     "ci_bands_hi": float(np.nanpercentile(bb, 97.5)),
                     "ci_corpora_lo": float(np.nanpercentile(cb, 2.5)),
                     "ci_corpora_hi": float(np.nanpercentile(cb, 97.5))})
    return pd.DataFrame(rows)


def plot(tbl, out, width, height):
    style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.4,
                         "ytick.labelsize": 7.4})
    fig, ax = plt.subplots(figsize=(width, height))
    spec = [("co-occurrence", INK, "-", C_PHI, "Co-occurrence"),
            ("likelihood", INK_2, (0, (4, 2)), C_PREV, "Held-out likelihood")]
    for inst, col, ls, rib, label in spec:
        s = tbl[tbl.instrument == inst].sort_values("target")
        x = 100 * s.target.to_numpy()
        ax.fill_between(x, s.ci_bands_lo, s.ci_bands_hi, color=rib, alpha=0.16, lw=0, zorder=2)
        ax.plot(x, s.exponent, color=col, ls=ls, lw=1.5, zorder=4)
        y_end = float(s.exponent.iloc[-1])
        ax.text(99.2, y_end, label, color=col, fontsize=6.8, fontweight="bold",
                ha="left", va="center")
    ax.axhline(1.0, color=INK_MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(80.3, 1.015, "One code per step", fontsize=6.4, color=INK_2, va="bottom", ha="left")
    ax.axvline(95, color=INK_2, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(94.7, 0.03, "95% target", fontsize=6.4, color=INK_2, rotation=90,
            va="bottom", ha="right")
    ax.set_xlim(79.5, 108)
    ax.set_xticks([80, 85, 90, 95, 99])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Recovery target (%)")
    ax.set_ylabel("Scaling exponent")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    # House rule 9: a plain-word title stating the panel's claim, with the data
    # context in a muted subtitle, as in Figure 1.
    ax.set_title("A stricter target reads a steeper exponent", loc="left",
                 fontsize=8.5, fontweight="bold", color=INK, pad=14)
    ax.text(0.0, 1.03, "One exponent per target, fitted across the visit-length bands",
            transform=ax.transAxes, fontsize=6.6, color=INK_MUTED, ha="left", va="bottom")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval", default=str(REPO / "results/eval/paper1_iclr"))
    ap.add_argument("--outdir", default=str(REPO / "paper1/images"))
    ap.add_argument("--width", type=float, default=3.35)
    ap.add_argument("--height", type=float, default=2.7)
    a = ap.parse_args(argv)

    cooc, nll = load_bands(Path(a.eval))
    rng = np.random.default_rng(0)
    tbl = pd.concat([ladder(cooc, TARGETS, "co-occurrence", rng),
                     ladder(nll, TARGETS, "likelihood", rng)], ignore_index=True)
    out = Path(a.outdir) / "fig_ladder"
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    tbl.to_csv(out.with_name("fig_ladder_table.csv"), index=False)
    plot(tbl, out, a.width, a.height)

    show = tbl[np.isin(np.round(tbl.target, 3), [0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99])]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {out}.pdf (+ .png, + fig_ladder_table.csv; "
          f"{len(cooc)} co-occurrence bands, {len(nll)} likelihood bands)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
