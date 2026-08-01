"""plan4 W7 — aggregate the HALO calibrated-guidance grid across seeds.

Mirrors aggregate_grid.py (the MDLM aggregator) but for the 2nd real EHR
generator (HALO). Combines:
  - prevalence (de-circularized train + held-out-TEST PJ, bot25, cpt, uniqPt,
    fullL1) from the per-seed halo_calib_mimic_gpu*.json probe outputs;
  - joint-realism / utility / privacy / standard-prevalence metrics from the
    canonical src/eval.py per-cell metrics.json under paper2/eval/halo/mimic/.

Usage:  conda run -n longehr python paper2/figures/aggregate_halo.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "paper2" / "figures"
EVAL = REPO / "paper2" / "eval" / "halo" / "mimic"
PREFIX = "halo_calibrun"
METHODS = ["vanilla", "static_g0.2", "calibrated", "thinned"]


def load_prevalence():
    """(method, seed) -> probe prevalence row (PJ_train/test, bot25, cpt...)."""
    out = {}
    ceiling = None
    for jp in sorted(glob.glob(str(FIG / "halo_calib_mimic_gpu*.json"))):
        blob = json.load(open(jp))
        ceiling = blob.get("config", {}).get("ceiling_test_pj", ceiling)
        for r in blob.get("rows", []):
            cell = r.get("cell", "")
            if not cell.startswith(PREFIX + "_"):
                continue
            m = cell[len(PREFIX) + 1:]
            out[(m, int(r["seed"]))] = {
                "PJ_train": r["PJ_full"], "PJ_test": r["PJ_full_test"],
                "bot25_test": r.get("PJ_bot25_test", float("nan")),
                "cpt": r["cpt"], "uniqPt": r["uniq_pt"],
                "fullL1_test": r.get("full_pi_L1_test", float("nan")),
            }
    return out, ceiling


def load_e2():
    """(method, seed) -> eval metrics.json (utility/privacy/joint/prevalence)."""
    out = {}
    for d in sorted(EVAL.glob(f"{PREFIX}_*_s*")):
        mp = d / "metrics.json"
        if not mp.exists():
            continue
        name = d.name[len(PREFIX) + 1:]  # e.g. "calibrated_s3"
        m, _, s = name.rpartition("_s")
        try:
            out[(m, int(s))] = json.load(open(mp))
        except Exception:
            pass
    return out


def msd(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return (float("nan"), float("nan"), 0)
    return (float(np.mean(v)), float(np.std(v)), len(v))


def fmt(t):
    m, s, n = t
    if n == 0:
        return "   n/a   "
    return f"{m:.3f}±{s:.3f}"


def main():
    prev, ceiling = load_prevalence()
    e2 = load_e2()
    seeds = sorted({s for (_, s) in prev} | {s for (_, s) in e2})
    print(f"\n=== HALO calibrated-guidance grid (W7) — mimic-III, {len(seeds)} seeds {seeds} ===")
    if ceiling is not None:
        print(f"ceiling_test_PJ (perfect train-copier vs test marginal) = {float(ceiling):.4f}")

    print("\n== PREVALENCE (de-circularized) ==  PJ=Prevalence-Jaccard (weighted), higher=better")
    hdr = ["method", "PJ_train", "PJ_test", "bot25_test", "fullL1_test", "cpt", "uniqPt", "n"]
    print("  " + "  ".join(f"{h:>11}" for h in hdr))
    for m in METHODS:
        ss = [s for s in seeds if (m, s) in prev]
        if not ss:
            print(f"  {m:>11}  (no probe rows — eval-only, see below)")
            continue
        row = [m,
               fmt(msd([prev[(m, s)]["PJ_train"] for s in ss])),
               fmt(msd([prev[(m, s)]["PJ_test"] for s in ss])),
               fmt(msd([prev[(m, s)]["bot25_test"] for s in ss])),
               fmt(msd([prev[(m, s)]["fullL1_test"] for s in ss])),
               fmt(msd([prev[(m, s)]["cpt"] for s in ss])),
               fmt(msd([prev[(m, s)]["uniqPt"] for s in ss])),
               str(len(ss))]
        print("  " + "  ".join(f"{c:>11}" for c in row))

    print("\n== JOINT / UTILITY / PRIVACY (src/eval.py) ==")
    print("  Disc_acc: joint realism (0.5=indistinguishable, lower=better)")
    print("  MLE_syn: TSTR mortality AUC (real ceiling ~0.83, higher=better)")
    print("  MIA_acc: 0.5=no leak   nnaar: ~0=ok")
    hdr = ["method", "PJ_jac(ev)", "Disc_acc", "MLE_syn", "MLE_dif", "nnaar", "MIA_acc", "n"]
    print("  " + "  ".join(f"{h:>13}" for h in hdr))
    for m in METHODS:
        ss = [s for s in seeds if (m, s) in e2]
        if not ss:
            print(f"  {m:>13}  (no eval metrics found)")
            continue

        def col(k):
            return msd([e2[(m, s)].get(k) for s in ss])
        row = [m, fmt(col("Prevalence_Jaccard")), fmt(col("Privacy_Discriminator_Accuracy")),
               fmt(col("MLE_Synth_Accuracy")), fmt(col("MLE_Difference")),
               fmt(col("nnaar")), fmt(col("MIA_Accuracy")), str(len(ss))]
        print("  " + "  ".join(f"{c:>13}" for c in row))

    print("\n== STANDARD PREVALENCE METRICS (anchor the non-standard PJ) ==")
    hdr = ["method", "PJ", "Pearson", "R2", "RMSE", "n"]
    print("  " + "  ".join(f"{h:>13}" for h in hdr))
    for m in METHODS:
        ss = [s for s in seeds if (m, s) in e2]
        if not ss:
            continue

        def col(k):
            return msd([e2[(m, s)].get(k) for s in ss])
        row = [m, fmt(col("Prevalence_Jaccard")), fmt(col("Prevalence_Pearson")),
               fmt(col("Prevalence_R2")), fmt(col("Prevalence_RMSE")), str(len(ss))]
        print("  " + "  ".join(f"{c:>13}" for c in row))

    print("\n== PAIRED Δ (calibrated − reference), per-seed paired ==")
    for ref in ("vanilla", "thinned"):
        cs = [s for s in seeds if ("calibrated", s) in e2 and (ref, s) in e2]
        ps = [s for s in seeds if ("calibrated", s) in prev and (ref, s) in prev]
        if ps:
            dpj = msd([prev[("calibrated", s)]["PJ_test"] - prev[(ref, s)]["PJ_test"] for s in ps])
            print(f"  vs {ref:>8}: ΔPJ_test={fmt(dpj)} (pos=calibrated better marginal)  paired n={len(ps)}")
        if cs:
            dd = msd([e2[("calibrated", s)]["Privacy_Discriminator_Accuracy"]
                      - e2[(ref, s)]["Privacy_Discriminator_Accuracy"] for s in cs])
            du = msd([e2[("calibrated", s)]["MLE_Synth_Accuracy"]
                      - e2[(ref, s)]["MLE_Synth_Accuracy"] for s in cs])
            print(f"            ΔDisc={fmt(dd)} (neg=calibrated more realistic)  "
                  f"ΔMLE_syn={fmt(du)} (pos=more useful)  paired n={len(cs)}")
    print()


if __name__ == "__main__":
    main()
