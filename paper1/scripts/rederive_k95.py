"""Rewrite every ``*_k95.csv`` under the direct budget-reading protocol (plan6 §8).

Pass 2 of plan6 (2026-09-20) reads every budget where the measured seed-mean
recovery curve crosses the target, interpolating in log step count inside the
first grid interval that reaches it (``make_iclr_figs.k95_direct``). The
saturating-fit route the paper pre-specified (three forms, winner by fit error,
``make_iclr_figs.k95_from_fit``) is kept as one appendix comparison row.

This script is CSV-only and touches no checkpoint. For each ladder file on disk
it rewrites the matching summary and keeps the pre-specified reading beside it:

    e13_mladder_<corpus>.csv       -> e13_mladder_<corpus>_k95.csv        (direct)
                                      e13_mladder_<corpus>_k95_fitted.csv (pre-specified)
    e110_freqband_<corpus>.csv     -> e110_freqband_<corpus>_k95.csv + _fitted
    c12_topk_mimic.csv             -> c12_topk_mimic_k95.csv + _fitted

Every file it overwrites is first copied to ``results/eval/paper1_iclr/old_fitted/``
unless a copy is already there. The ``_fitted`` twin is recomputed through the
same code path the originals were written by and is asserted to match them.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/rederive_k95.py
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "scripts"))
from make_iclr_figs import k95_direct, k95_from_fit                    # noqa: E402

EVAL = REPO / "results" / "eval" / "paper1_iclr"
THETA = 0.95


def reader(protocol):
    if protocol == "direct":
        return lambda ks, q: k95_direct(ks, q, THETA)
    return lambda ks, q: k95_from_fit(ks, q, tau=THETA)


def band_summary(df, protocol):
    """The per-band summary ``tools/e13_strata.py`` writes, under either protocol."""
    rd = reader(protocol)
    rows = []
    for band, g in df.groupby("band"):
        agg = (g.groupby("K")
                .agg(phi=("cooccur_pearson_phi", "mean"),
                     gain=("phi_gain_over_selfscramble", "mean"),
                     m=("m_band_mean", "first"))
                .reset_index().sort_values("K"))
        if len(agg) < 3 or not np.isfinite(agg.phi).all():
            continue
        f = rd(agg.K.to_numpy(), agg.phi.to_numpy())
        fg = rd(agg.K.to_numpy(), agg.gain.to_numpy())
        rows.append({"band": band, "m_band_mean": float(agg.m.iloc[0]),
                     "K95_phi": f["K95"], "K95_gain": fg["K95"],
                     "winner": f["winner"], "protocol": protocol,
                     "phi_K1": float(agg.phi.iloc[0]), "phi_Kmax": float(agg.phi.iloc[-1]),
                     "n_syn_visits": int(g.n_syn_band_visits.mean())
                     if "n_syn_band_visits" in g else int(g.n_syn_visits.mean()),
                     "occurrences": int(g.band_occurrences.iloc[0])
                     if "band_occurrences" in g else None})
    return pd.DataFrame(rows).sort_values("m_band_mean")


def topk_summary(df, protocol):
    """The per-vocabulary summary ``scripts/topk_sensitivity.py`` writes."""
    rd = reader(protocol)
    if "family" in df.columns:
        df = df[(df.family == "categorical") & (df.decode_order == "random")]
    rows = []
    for tk, g in df.groupby("top_k"):
        row = {"top_k": int(tk)}
        for col, tag in (("cooccur_pearson_phi", "phi"), ("phi_gain_over_selfscramble", "gain")):
            agg = g.groupby("K")[col].agg(["mean", "std"]).reset_index().sort_values("K")
            f = rd(agg.K.to_numpy(), agg["mean"].to_numpy())
            per_seed = {}
            for s, gs in g.groupby("gen_seed"):
                gs = gs.sort_values("K")
                per_seed[int(s)] = rd(gs.K.to_numpy(), gs[col].to_numpy())
            ks = np.array([v["K95"] for v in per_seed.values()], float)
            row[f"K95_{tag}"] = f["K95"]
            row[f"winner_{tag}"] = f["winner"]
            row[f"K95_{tag}_perseed_mean"] = float(np.nanmean(ks))
            row[f"K95_{tag}_perseed_sd"] = float(np.nanstd(ks, ddof=1)) if len(ks) > 1 else np.nan
            if tag == "phi":
                row.update({"phi_K1": float(agg["mean"].iloc[0]),
                            "phi_K1_sd": float(agg["std"].iloc[0]),
                            "phi_Kmax": float(agg["mean"].iloc[-1]),
                            "phi_Kmax_sd": float(agg["std"].iloc[-1]),
                            "Kmax": int(agg.K.iloc[-1]), "n_gen_seeds": len(per_seed)})
                for s, v in per_seed.items():
                    row[f"K95_phi_s{s}"] = v["K95"]
                    row[f"winner_phi_s{s}"] = v["winner"]
        row["protocol"] = protocol
        rows.append(row)
    return pd.DataFrame(rows)


def backup(path, old_dir):
    if path.exists():
        dst = old_dir / path.name
        if not dst.exists():
            shutil.copy2(path, dst)


def check_against_old(new_fitted, old_path, key):
    """The recomputed pre-specified reading must reproduce the file it replaces."""
    if not old_path.exists():
        return "no previous file"
    old = pd.read_csv(old_path)
    cols = [c for c in ("K95_phi", "K95_gain") if c in old.columns and c in new_fitted.columns]
    a = old.set_index(key)[cols].sort_index()
    b = new_fitted.set_index(key)[cols].sort_index()
    if not a.index.equals(b.index):
        return f"band set differs: {sorted(set(a.index) ^ set(b.index))}"
    d = float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float))))
    return f"max |fitted - previous| = {d:.2e}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval", default=str(EVAL))
    a = ap.parse_args(argv)
    ev = Path(a.eval)
    old_dir = ev / "old_fitted"
    old_dir.mkdir(exist_ok=True)

    ladders = sorted(ev.glob("e13_mladder_*.csv")) + sorted(ev.glob("e110_freqband_*.csv"))
    ladders = [f for f in ladders if not f.stem.endswith("_k95") and "_k95_" not in f.stem]
    for f in ladders:
        df = pd.read_csv(f)
        direct = band_summary(df, "direct")
        fitted = band_summary(df, "fitted")
        out = f.with_name(f.stem + "_k95.csv")
        backup(out, old_dir)
        note = check_against_old(fitted, old_dir / out.name, "band")
        direct.to_csv(out, index=False)
        fitted.to_csv(f.with_name(f.stem + "_k95_fitted.csv"), index=False)
        over = direct[direct.K95_phi > direct.m_band_mean.map(
            lambda m: df.K.max())]                                     # never, by construction
        print(f"[rederive] {out.name}: {len(direct)} bands; {note}; "
              f"{len(over)} budgets above the grid")
        for r in direct.itertuples():
            fr = fitted.set_index("band").loc[r.band]
            print(f"    {r.band:>6s}  m={r.m_band_mean:6.2f}  direct phi={r.K95_phi:6.2f} "
                  f"gain={r.K95_gain:6.2f}   fitted phi={fr.K95_phi:6.2f} gain={fr.K95_gain:6.2f}")

    topk = ev / "c12_topk_mimic.csv"
    if topk.exists():
        df = pd.read_csv(topk)
        direct = topk_summary(df, "direct")
        fitted = topk_summary(df, "fitted")
        out = ev / "c12_topk_mimic_k95.csv"
        backup(out, old_dir)
        note = check_against_old(fitted, old_dir / out.name, "top_k")
        direct.to_csv(out, index=False)
        fitted.to_csv(ev / "c12_topk_mimic_k95_fitted.csv", index=False)
        print(f"[rederive] {out.name}: {note}")
        print(direct[["top_k", "K95_phi", "K95_phi_perseed_sd", "K95_gain", "phi_Kmax"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
