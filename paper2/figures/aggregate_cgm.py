"""Aggregate per-seed `cgm_baseline.py` JSONs into mean (+/- std) per cell.

B1 / plan5 §5.3: the CGM-objective-on-our-actuator head-to-head writes one JSON
per seed (split across GPUs). This merges them, groups rows by `cell`, and reports
mean/std over seeds for the metrics the tab:priorart comparison consumes
(held-out-test PJ, rare-tail coverage/bias, codes-per-patient, the compute
`draws` column). No GPU, no model -- pure JSON reduction. Mirrors aggregate_fkg.py.

Usage:
  python paper2/figures/aggregate_cgm.py 'paper2/figures/cgm_n6k_*_s*.json' \
      --out paper2/figures/cgm_n6k_agg.json
"""
from __future__ import annotations
import argparse, glob, json
import numpy as np

KEYS = ["PJ_full_test", "PJ_full", "PJ_bot25_test", "PJ_bot5_test",
        "tail_pi_bias_test", "full_pi_L1_test", "uniq_pt", "cpt", "draws", "sec"]


def _stat(vals):
    a = np.array([v for v in vals if v is not None], dtype=float)
    a = a[~np.isnan(a)]
    if not a.size:
        return None
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "n": int(a.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="per-seed cgm_baseline JSON files (globs ok)")
    ap.add_argument("--out", default=None)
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
    hdr = (f"  {'cell':<24} {'sd':>3}  {'PJfull_te':>15}  {'bot25_te':>15}  "
           f"{'cpt':>13}  {'tailBias_te':>13}  {'fullL1_te':>13}  {'draws':>8}")
    print(hdr)

    def fmt(e, k, w=15, sci=False, ints=False):
        if k not in e:
            return " " * w
        m, sd = e[k]["mean"], e[k]["std"]
        if ints:
            s = f"{m:.0f}"
        elif sci:
            s = f"{m:.2e}±{sd:.1e}"
        else:
            s = f"{m:.4f}±{sd:.4f}"
        return f"{s:>{w}}"

    for c in cells:
        e = agg[c]
        print(f"  {c:<24} {e['n_seeds']:>3}  {fmt(e,'PJ_full_test')}  {fmt(e,'PJ_bot25_test')}  "
              f"{fmt(e,'cpt',13)}  {fmt(e,'tail_pi_bias_test',13,sci=True)}  "
              f"{fmt(e,'full_pi_L1_test',13)}  {fmt(e,'draws',8,ints=True)}")

    out = {"files": files, "n_files": len(files), "config_sample": cfgs[0] if cfgs else {}, "cells": agg}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n[agg] wrote {args.out}")


if __name__ == "__main__":
    main()
