"""Tail-mass diagnostics: per-stratum prevalence mass, real vs synthetic.

Per-code Prevalence-Pearson is resolution-limited in the extreme tail: MIMIC's
bottom-10% codes are single-patient codes (pi* = 1/36653), so at n_gen=6000 a
PERFECT generator emits them in 0.16 patients in expectation and the stratum
Pearson is ~0 by sample size alone. The family-direction finding (truncated
softmax under-emits, sigmoid-Bernoulli is two-sided, GAN threshold decode
annihilates) is a statement about MASS, which pools codes and stays measurable:

    mass ratio(stratum) = sum_c pihat[c] / sum_c pi*[c]   (1.0 = calibrated)

plus the signed per-code L1 split into under-/over-emission components.

Usage:
    python tail_mass.py --dataset mimic [--results-dir ../results]
Writes results/analysis/tail_mass_<dataset>.csv, one row per
(model, variant_dir, stratum).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_to_pyhealth import (_parse_multicat, ehr_patient_split,  # noqa: E402
                              load_dataset)

PAPER_ROOT = Path(__file__).parents[1]
STRATA = [("bot1", 0, 1), ("bot5", 0, 5), ("bot10", 0, 10), ("bot25", 0, 25),
          ("bot50", 0, 50), ("mid25_75", 25, 75), ("top25", 75, 100),
          ("full", 0, 100)]


def patient_prevalence(df, seq_key, code_col):
    """Patient-level prevalence dict code -> fraction of patients carrying it."""
    d = df.copy()
    d[seq_key] = d[seq_key].astype(str)
    n_pat = d[seq_key].nunique()
    seen = {}
    for pid, sub in d.groupby(seq_key, sort=False):
        bag = set()
        for cell in sub[code_col]:
            bag.update(str(c) for c in (cell or []))
        for c in bag:
            seen[c] = seen.get(c, 0) + 1
    return {c: k / n_pat for c, k in seen.items()}, n_pat


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-dir", type=Path, default=PAPER_ROOT.parent / "data")
    p.add_argument("--results-dir", type=Path, default=PAPER_ROOT / "results")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    df, _, _, multi_cols, seq_key, seq_idx = load_dataset(args.dataset, args.data_dir)
    code_col = multi_cols[0]
    train_ids, _ = ehr_patient_split(args.dataset, df, seq_key)
    train_df = df[df[seq_key].astype(str).isin(set(train_ids))]
    pi_star, n_tr = patient_prevalence(train_df, seq_key, code_col)

    # Rank codes ascending by real prevalence; stratum = quantile band of the
    # unique-code rank (same convention as eval_lib._bottom_pct_codes).
    codes = sorted(pi_star, key=lambda c: (pi_star[c], c))
    n = len(codes)
    ps = np.array([pi_star[c] for c in codes])

    rows = []
    for run in sorted(args.results_dir.glob(f"*/{args.dataset}/*/synth.csv")):
        model, _, variant = run.parts[-4], run.parts[-3], run.parts[-2]
        if model == "eval":
            continue
        syn = pd.read_csv(run)
        syn[code_col] = syn[code_col].map(_parse_multicat)
        pi_hat_d, n_syn = patient_prevalence(syn, "SUBJECT_ID", code_col)
        ph = np.array([pi_hat_d.get(c, 0.0) for c in codes])
        for name, lo, hi in STRATA:
            i0, i1 = int(n * lo / 100), int(n * hi / 100)
            s, h = ps[i0:i1], ph[i0:i1]
            real_mass, syn_mass = float(s.sum()), float(h.sum())
            d = h - s
            rows.append({
                "model": model, "variant": variant, "stratum": name,
                "n_codes": i1 - i0,
                "n_codes_emitted": int((h > 0).sum()),
                "real_mass": real_mass, "syn_mass": syn_mass,
                "mass_ratio": syn_mass / real_mass if real_mass else np.nan,
                "L1": float(np.abs(d).sum()),
                "under_mass": float(-d[d < 0].sum()),
                "over_mass": float(d[d > 0].sum()),
                "n_syn_patients": n_syn,
            })
        print(f"{model}/{variant}: full mass_ratio="
              f"{rows[-1]['syn_mass']/rows[-1]['real_mass']:.3f}")

    out = args.out or (args.results_dir / "analysis" / f"tail_mass_{args.dataset}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows, {n} codes, {n_tr} train patients)")


if __name__ == "__main__":
    main()
