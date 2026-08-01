"""plan4 E2/E3 — aggregate the multi-seed grid into mean±std tables (Gate M-A/M-B).

Merges two per-seed sources keyed by (method, seed):
  - prevalence (train + held-out-test PJ, bot25, cpt, uniqPt) from the probe JSONs
    (calib_e1_n6k.json = seed 0; calib_grid_gpu{1,2}.json = seeds 1-4)
  - utility / privacy / joint-realism from src/eval.py per-cell metrics.json
    (seed 0: calibrun_{m}/ ; seeds 1-4: calibrun_{m}_s{seed}/)

Prints a mean±std comparison across methods. No args; reads from the repo tree.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "paper2/eval/mdlm_ehr/mimic"
FIG = REPO / "paper2/figures"

# probe-cell tag -> canonical method name
PROBE_TAG = {"vanilla": "vanilla", "static-g0.2": "static_g0.2",
             "static-g0.4": "static_g0.4", "calibrated": "calibrated"}
METHODS = ["vanilla", "static_g0.2", "calibrated", "thinned"]  # thinned has no probe prevalence row


def load_prevalence():
    """(method, seed) -> dict of train/test prevalence metrics from probe JSONs."""
    out = {}
    for jp in [FIG / "calib_e1_n6k.json", FIG / "calib_grid_gpu1.json", FIG / "calib_grid_gpu2.json"]:
        if not jp.exists():
            continue
        rows = json.load(open(jp)).get("rows", [])
        for r in rows:
            m = PROBE_TAG.get(r.get("cell"))
            if m is None:
                continue
            out[(m, int(r["seed"]))] = {
                "PJ_train": r["PJ_full"], "PJ_test": r["PJ_full_test"],
                "bot25_train": r["PJ_bot25"], "bot25_test": r["PJ_bot25_test"],
                "cpt": r["cpt"], "uniqPt": r["uniq_pt"],
                "tail_bias": r.get("tail_pi_bias", float("nan")),
            }
    return out


def load_e2():
    """(method, seed) -> eval metrics.json (utility/privacy/joint)."""
    out = {}
    for m in METHODS:
        # seed 0 cell has no suffix; seeds 1-4 use _s{seed}
        for seed in range(8):
            cell = f"calibrun_{m}" if seed == 0 else f"calibrun_{m}_s{seed}"
            mp = EVAL / cell / "metrics.json"
            if mp.exists():
                out[(m, seed)] = json.load(open(mp))
    return out


def msd(vals):
    a = np.array([v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    if a.size == 0:
        return None
    return a.mean(), (a.std(ddof=1) if a.size > 1 else 0.0), a.size


def fmt(t):
    return "   n/a   " if t is None else f"{t[0]:.3f}±{t[1]:.3f}"


def main():
    prev = load_prevalence()
    e2 = load_e2()
    seeds_seen = sorted({s for (_, s) in {**prev, **e2}})
    print(f"grid aggregate — seeds present: {seeds_seen}\n")

    # prevalence table (train + held-out test)
    print("== PREVALENCE (Gate M-A) ==  PJ=Prevalence-Jaccard")
    hdr = ["method", "PJ_train", "PJ_test", "bot25_test", "cpt", "uniqPt", "n"]
    print("  ".join(f"{h:>11}" for h in hdr))
    for m in METHODS:
        seeds = [s for s in seeds_seen if (m, s) in prev]
        if not seeds:
            print(f"{m:>11}  (no probe prevalence rows — see eval PJ below)")
            continue
        pj = msd([prev[(m, s)]["PJ_train"] for s in seeds])
        pjt = msd([prev[(m, s)]["PJ_test"] for s in seeds])
        b25t = msd([prev[(m, s)]["bot25_test"] for s in seeds])
        cpt = msd([prev[(m, s)]["cpt"] for s in seeds])
        up = msd([prev[(m, s)]["uniqPt"] for s in seeds])
        print(f"{m:>11}  {fmt(pj)}  {fmt(pjt)}  {fmt(b25t)}  {fmt(cpt)}  {fmt(up)}  {len(seeds):>9}")

    # E2 table (utility / privacy / joint)
    print("\n== UTILITY / PRIVACY / JOINT (Gate M-B) ==")
    print("  Disc_acc: real-vs-syn classifier (0.5=indistinguishable BEST, lower=better joint)")
    print("  MLE_syn: TSTR mortality AUC (real ceiling ~0.828, higher=better)")
    print("  MLE_dif: |real-syn| (lower=better)   MIA_acc: 0.5=no leak   nnaar: ~0=ok")
    hdr = ["method", "PJ_jac(ev)", "Disc_acc", "MLE_syn", "MLE_dif", "nnaar", "MIA_acc", "n"]
    print("  ".join(f"{h:>11}" for h in hdr))
    for m in METHODS:
        seeds = [s for s in seeds_seen if (m, s) in e2]
        if not seeds:
            print(f"{m:>11}  (no eval cells yet)")
            continue
        def col(k):
            return msd([e2[(m, s)].get(k) for s in seeds])
        print(f"{m:>11}  {fmt(col('Prevalence_Jaccard'))}  {fmt(col('Privacy_Discriminator_Accuracy'))}  "
              f"{fmt(col('MLE_Synth_Accuracy'))}  {fmt(col('MLE_Difference'))}  {fmt(col('nnaar'))}  "
              f"{fmt(col('MIA_Accuracy'))}  {len(seeds):>9}")

    # W6 [T3-#11]: standard prevalence metrics ALONGSIDE the non-standard PJ, to anchor
    # reviewers who distrust Prevalence-Jaccard. All already computed by src/eval.py
    # (compute_prevalence_metrics); this just surfaces them. Same columns apply to the
    # eICU / MIMIC-IV eval JSONs (calib_grid_calibrun_{eicu,mimic_iv}_*.csv aggregators).
    print("\n== STANDARD PREVALENCE METRICS (W6 — anchor the non-standard PJ) ==")
    print("  Pearson/R2 over per-code prevalence (real-vs-syn), RMSE in prevalence units.")
    print("  Pearson↑ R2↑ RMSE↓ = better. (R2 can go negative when syn variance is off.)")
    hdr = ["method", "PJ", "Pearson", "R2", "RMSE", "n"]
    print("  ".join(f"{h:>11}" for h in hdr))
    for m in METHODS:
        seeds = [s for s in seeds_seen if (m, s) in e2]
        if not seeds:
            print(f"{m:>11}  (no eval cells yet)")
            continue
        def col(k):
            return msd([e2[(m, s)].get(k) for s in seeds])
        print(f"{m:>11}  {fmt(col('Prevalence_Jaccard'))}  {fmt(col('Prevalence_Pearson'))}  "
              f"{fmt(col('Prevalence_R2'))}  {fmt(col('Prevalence_RMSE'))}  {len(seeds):>9}")

    # paired calibrated-vs-thinned and calibrated-vs-vanilla deltas on the joint axis
    print("\n== KEY DELTAS (joint realism, the headline pivot) ==")
    for ref in ["thinned", "vanilla", "static_g0.2"]:
        cs = [s for s in seeds_seen if (("calibrated", s) in e2 and (ref, s) in e2)]
        if not cs:
            continue
        dd = msd([e2[("calibrated", s)]["Privacy_Discriminator_Accuracy"]
                  - e2[(ref, s)]["Privacy_Discriminator_Accuracy"] for s in cs])
        du = msd([e2[("calibrated", s)]["MLE_Synth_Accuracy"]
                  - e2[(ref, s)]["MLE_Synth_Accuracy"] for s in cs])
        print(f"  calibrated - {ref:>11}:  ΔDisc_acc={fmt(dd)} (neg=calibrated more realistic)  "
              f"ΔMLE_syn={fmt(du)} (pos=calibrated more useful)  paired n={len(cs)}")


if __name__ == "__main__":
    main()
