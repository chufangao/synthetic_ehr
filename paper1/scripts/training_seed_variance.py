"""plan5 E5.3 -- how much of the step budget is training-seed noise?

Every seed standard deviation in the paper is a *generation* seed: three cohorts
drawn from one checkpoint. That is the right control for "does this cohort's
score move", and the wrong one for the law, which compares K95 *across*
checkpoints -- one training run per corpus, per band-set, per width. The width
sweep alone moved K95 by 0.68 steps, so training-seed variance could be the same
order as the effect being fitted, and nothing in the paper bounds it.

MIMIC-III was trained three times (``random_s0/s1/s2``, independent inits and
independent early stops at 7000 / 12000 / 7000 steps). Re-running the visit-length
ladder on each gives the same 8 bands three times over, which prices two things:

    1. the spread of K95 at fixed band -- the error bar the law's points lack
    2. the spread of MIMIC-III's own *exponent* -- which is what decides how much
       of the per-corpus slope heterogeneity (Part 3) could be one-checkpoint noise

    conda run -n longehr python paper1/scripts/training_seed_variance.py \
        --k95 results/eval/paper1_iclr/e13_mladder_mimic_k95.csv \
              results/eval/paper1_iclr/e13_mladder_mimic_ts1_k95.csv \
              results/eval/paper1_iclr/e13_mladder_mimic_ts2_k95.csv \
        --out results/eval/paper1_iclr/c11_training_seed.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def seed_name(p):
    m = re.search(r"_ts(\d+)_k95$", Path(p).stem)
    return f"train seed {m.group(1)}" if m else "train seed 0"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k95", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    runs = {}
    for f in a.k95:
        d = pd.read_csv(f)[["band", "m_band_mean", "K95_phi", "winner"]]
        runs[seed_name(f)] = d.set_index("band")
    names = list(runs)
    if len(names) < 2:
        raise SystemExit("need at least two training seeds")

    wide = pd.concat({k: v.K95_phi for k, v in runs.items()}, axis=1).dropna()
    m = runs[names[0]].m_band_mean.reindex(wide.index)
    wide["mean"] = wide[names].mean(1)
    wide["sd"] = wide[names].std(1, ddof=1)
    wide["range"] = wide[names].max(1) - wide[names].min(1)

    print(f"=== K95 per band across {len(names)} training seeds (MIMIC-III) ===")
    print(f"{'band':>7s} {'m':>7s} " + " ".join(f"{n:>13s}" for n in names) +
          f" {'mean':>7s} {'SD':>6s} {'range':>7s}")
    for b in wide.index:
        print(f"{b:>7s} {m[b]:7.2f} " +
              " ".join(f"{wide.loc[b, n]:13.2f}" for n in names) +
              f" {wide.loc[b, 'mean']:7.2f} {wide.loc[b, 'sd']:6.2f} "
              f"{wide.loc[b, 'range']:7.2f}")
    print(f"\n  median across-band SD  {wide.sd.median():.2f} steps")
    print(f"  largest across-band SD {wide.sd.max():.2f} steps "
          f"(band {wide.sd.idxmax()})")
    print(f"  median range           {wide['range'].median():.2f} steps")
    print(f"  for reference, the 4x width sweep moved K95 by 0.68 steps")

    print(f"\n=== MIMIC-III's own exponent, refitted per training seed ===")
    bs = {}
    x = np.log(m.to_numpy())
    for n in names:
        b, loga = np.polyfit(x, np.log(wide[n].to_numpy()), 1)
        bs[n] = float(b)
        print(f"  {n:14s} b = {b:.3f}   a = {np.exp(loga):.3f}")
    vals = np.array(list(bs.values()))
    print(f"  spread {vals.min():.3f}--{vals.max():.3f}  "
          f"(SD {vals.std(ddof=1):.3f})")
    print(f"\n  Part 3's per-corpus exponents span 0.07 (Synthea) to 0.59 "
          f"(MIMIC-III, eICU): a gap of 0.52,")
    print(f"  against a training-seed SD of {vals.std(ddof=1):.3f} on the same "
          f"quantity.")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "seeds": names,
        "per_band": {b: {n: float(wide.loc[b, n]) for n in names} |
                     {"m": float(m[b]), "sd": float(wide.loc[b, "sd"]),
                      "range": float(wide.loc[b, "range"])}
                     for b in wide.index},
        "median_sd_steps": float(wide.sd.median()),
        "max_sd_steps": float(wide.sd.max()),
        "median_range_steps": float(wide["range"].median()),
        "exponent_per_seed": bs,
        "exponent_sd": float(vals.std(ddof=1)),
        "exponent_range": [float(vals.min()), float(vals.max())],
    }, indent=2))
    print(f"\n[c11] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
