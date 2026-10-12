"""Aggregate per-seed `fk_g_probe.py` JSONs into mean (+/- std) per cell.

The probe writes one JSON per process ({config, rows}); for the n=6000
confirmation we split seeds across GPUs, so each seed lands in its own file.
This merges them, groups rows by `cell`, and reports mean/std over seeds for
every metric the two manuscript tables consume (tab:fkg, tab:temper) plus the
Prop-1 1/M-wall sweep. No GPU, no model -- pure JSON reduction.

Usage:
  python paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_probe_n6k_s*.json' \
      --out paper2/figures/fk_g_probe_n6k_agg.json
  python paper2/figures/aggregate_fkg.py 'paper2/figures/fk_g_temper_n6k_s*.json' --temper
"""
from __future__ import annotations
import argparse, glob, json
import numpy as np

# metrics carried through; missing keys (e.g. fires/log_Z on non-SMC cells) skip
KEYS = ["PJ_full", "PJ_bot1", "PJ_bot5", "PJ_bot25", "distinct_bot25", "uniq_pt",
        "cpt", "tail_pi_bias", "tail_pi_syn", "tail_pi_real", "fires", "log_Z", "sec"]


def _stat(vals):
    a = np.array([v for v in vals if v is not None], dtype=float)
    a = a[~np.isnan(a)]
    if not a.size:
        return None
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "n": int(a.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="per-seed fk_g_probe JSON files (globs ok)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--temper", action="store_true", help="print the alpha-bridge layout (tab:temper)")
    args = ap.parse_args()

    files = []
    for pat in args.inputs:
        hits = sorted(glob.glob(pat))
        files.extend(hits if hits else [pat])
    rows, cfgs = [], []
    for f in files:
        d = json.load(open(f))
        cfgs.append(d.get("config", {}))
        rows.extend(d.get("rows", []))
    if not rows:
        raise SystemExit(f"no rows in {files}")

    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    agg = {}
    for c in cells:
        sub = [r for r in rows if r["cell"] == c]
        seeds = sorted({r.get("seed") for r in sub if r.get("seed") is not None})
        entry = {"n_seeds": len(seeds), "seeds": seeds}
        for k in KEYS:
            s = _stat([r.get(k) for r in sub])
            if s is not None:
                entry[k] = s
        agg[c] = entry

    print(f"[agg] {len(files)} file(s), {len(rows)} rows, {len(cells)} cells")
    print(f"[agg] inputs: {files}")
    hdr = f"  {'cell':<26} {'seeds':>5}  {'PJ_full':>16}  {'bot25':>16}  {'uniqPt':>12}  {'tailBias':>12}  {'fires':>10}"
    print(hdr)

    def fmt(e, k, w=16, sci=False):
        if k not in e:
            return " " * w
        m, sd = e[k]["mean"], e[k]["std"]
        s = f"{m:.2e}±{sd:.1e}" if sci else f"{m:.4f}±{sd:.4f}"
        return f"{s:>{w}}"

    for c in cells:
        e = agg[c]
        print(f"  {c:<26} {e['n_seeds']:>5}  {fmt(e,'PJ_full')}  {fmt(e,'PJ_bot25')}  "
              f"{fmt(e,'uniq_pt',12)}  {fmt(e,'tail_pi_bias',12,sci=True)}  {fmt(e,'fires',10)}")

    out = {"files": files, "n_files": len(files), "config_sample": cfgs[0] if cfgs else {}, "cells": agg}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n[agg] wrote {args.out}")


if __name__ == "__main__":
    main()
