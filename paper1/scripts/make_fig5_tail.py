"""Figure 5 -- K95 by code frequency band. *The tail is the point.*

If the budget rises toward the rare codes, the practical rule is **"set K from
the tail you care about, not from the mean"** -- and rare-disease cohort
augmentation is the regime synthetic EHR is actually used for (plan §E1.10).

x = frequency band, most common (band 0) to rarest. y = K95 of the whole-visit
decode scored on that band (a vocabulary restriction, not a per-band budget).
One line per corpus, so the claim rests on more than one dataset.

``K95`` is read off ``phi_gain_over_selfscramble``, not raw phi: within-band
effective set size varies a lot (MIMIC-III's rarest band averages 0.31 band
codes per visit against 7.8 for the common one) and ``cooccur_metrics.py``'s own
docstring warns raw phi is not comparable across differing set-size
distributions. Each band's occurrence count is annotated, because a band with
few occurrences has a noisy K95 no matter which estimator is used.

    conda run -n longehr python paper1/scripts/make_fig5_tail.py \
        --k95 'results/eval/paper1_iclr/e110_freqband_*_k95.csv' --outdir paper1/images
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_iclr_figs import INK, INK_2, INK_MUTED, SURFACE, style

SERIES = ["#2a78d6", "#eb6834"]      # slots 1, 2 -- the adjacent pair for lines
PRETTY = {"mimic": "MIMIC-III", "mimic_iv": "MIMIC-IV", "eicu": "eICU",
          "synthea_covid_10k": "Synthea-COVID"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k95", nargs="+", required=True)
    ap.add_argument("--outdir", default="paper1/images")
    a = ap.parse_args(argv)

    frames = []
    for p in a.k95:
        for f in sorted(glob.glob(p)):
            ds = re.sub(r"^e110_freqband_", "", Path(f).stem).replace("_k95", "")
            d = pd.read_csv(f)
            d["dataset"] = ds
            d["rank"] = d.band.str.extract(r"(\d+)").astype(int)
            frames.append(d.sort_values("rank"))
    df = pd.concat(frames, ignore_index=True)

    style()
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    for i, (ds, g) in enumerate(df.groupby("dataset")):
        g = g.sort_values("rank")
        ax.plot(g["rank"], g.K95_gain, color=SERIES[i % len(SERIES)], marker="o",
                markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=1.0,
                label=PRETTY.get(ds, ds))
        for _, r in g.iterrows():
            occ = r.occurrences
            lab = f"{occ/1e6:.1f}M" if occ >= 1e6 else f"{int(occ/1000)}k"
            # The two corpora's band-0 budgets nearly coincide (~4 steps), so
            # their counts used to print on top of each other: stagger the
            # offset by series and colour the count like its line.
            dy = -13 if (i > 0 and r["rank"] == 0) else 9
            ax.annotate(lab, (r["rank"], r.K95_gain), textcoords="offset points",
                        xytext=(0, dy), ha="center",
                        fontsize=7, color=SERIES[i % len(SERIES)])

    common = df[df["rank"] == 0].K95_gain.mean()
    ax.axhline(common, color=INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.0, zorder=0)
    ax.text(df["rank"].max(), common - 0.35,
            f"most-common band ({common:.1f} steps)", ha="right", va="top",
            fontsize=7.5, color=INK_2)

    ax.set_xticks(sorted(df["rank"].unique()))
    ax.set_xlabel("vocabulary frequency band  (0 = most common  →  rarest)")
    # Not a per-band step budget: the whole visit is decoded and only the
    # scoring is restricted to the band (app:tail says so; the label must too).
    ax.set_ylabel("$K_{95}$ of the whole-visit decode,\nscored on that band")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    ax.set_title("Rare codes need a bigger step budget than common ones",
                 fontsize=9.5, loc="left", color=INK, pad=10)
    fig.tight_layout()

    out = Path(a.outdir) / "fig5_tail"
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    cols = ["dataset", "band", "rank", "m_band_mean", "K95_gain", "K95_phi",
            "occurrences", "phi_K1", "phi_Kmax"]
    df[cols].to_csv(out.with_name("fig5_tail_table").with_suffix(".csv"), index=False)
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {out}.pdf (+ .png, + table CSV)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
