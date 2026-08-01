"""plan4 W8 — aggregate the wk4-C8 multi-seed rescue into mean±std (removes the single-seed
asterisk on the E3 ladder-rescue / Gate M-A on the SEVERE 16x over-emitter).

Prevalence (PJ_train/test, cpt, uniqPt) from the calib probe JSONs:
  seed 0  -> calib_grid_calibrun_wk4c8_gpu2.json
  seeds 1,2 -> calib_grid_calibrun_wk4c8_mimic_gpu1.json
  seeds 3,4 -> calib_grid_calibrun_wk4c8_mimic_gpu5.json
Joint/utility/privacy from src/eval.py per-cell metrics.json (calibrun_wk4c8_{m}_s{seed}/).

Usage:  python paper2/figures/aggregate_wk4c8.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "paper2/figures"
EVAL = REPO / "paper2/eval/mdlm_ehr/mimic"
PROBE_TAG = {"vanilla": "vanilla", "static-g0.2": "static_g0.2", "calibrated": "calibrated"}
METHODS = ["vanilla", "static_g0.2", "calibrated", "thinned"]


def load_prevalence():
    out = {}
    for jp in ["calib_grid_calibrun_wk4c8_gpu2.json",
               "calib_grid_calibrun_wk4c8_mimic_gpu1.json",
               "calib_grid_calibrun_wk4c8_mimic_gpu5.json"]:
        p = FIG / jp
        if not p.exists():
            continue
        for r in json.load(open(p)).get("rows", []):
            m = PROBE_TAG.get(r.get("cell"))
            if m is None:
                continue
            out[(m, int(r["seed"]))] = {
                "PJ_train": r.get("PJ_full"), "PJ_test": r.get("PJ_full_test"),
                "cpt": r.get("cpt"), "uniqPt": r.get("uniq_pt"),
                "fullL1_test": r.get("fullL1_te", r.get("full_l1_test")),
                "tail_bias": r.get("tail_pi_bias"),
            }
    return out


def load_eval():
    out = {}
    for m in METHODS:
        for s in range(5):
            mp = EVAL / f"calibrun_wk4c8_{m}_s{s}" / "metrics.json"
            if mp.exists():
                out[(m, s)] = json.load(open(mp))
    return out


def msd(vals):
    a = np.array([v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    return (a.mean(), a.std(ddof=1) if a.size > 1 else 0.0, a.size) if a.size else (None, None, 0)


def fmt(t):
    return "   n/a   " if t[0] is None else f"{t[0]:.3f}±{t[1]:.3f}"


def main():
    prev, ev = load_prevalence(), load_eval()
    seeds = sorted({s for (_, s) in {**prev, **ev}})
    print(f"wk4-C8 (severe 16x over-emitter, C=8, 10 rounds) — seeds present: {seeds}\n")

    print("== PREVALENCE (Gate M-A on the severe ckpt) ==")
    hdr = ["method", "PJ_train", "PJ_test", "cpt", "uniqPt", "n"]
    print("  ".join(f"{h:>12}" for h in hdr))
    for m in ["vanilla", "static_g0.2", "calibrated"]:
        ss = [s for s in seeds if (m, s) in prev]
        if not ss:
            print(f"{m:>12}  (no probe rows)"); continue
        print(f"{m:>12}  {fmt(msd([prev[(m,s)]['PJ_train'] for s in ss]))}  "
              f"{fmt(msd([prev[(m,s)]['PJ_test'] for s in ss]))}  "
              f"{fmt(msd([prev[(m,s)]['cpt'] for s in ss]))}  "
              f"{fmt(msd([prev[(m,s)]['uniqPt'] for s in ss]))}  {len(ss):>10}")

    print("\n== JOINT / UTILITY / PRIVACY (Gate M-B on the severe ckpt) ==")
    hdr = ["method", "Disc_acc", "MLE_syn", "nnaar", "MIA_acc", "n"]
    print("  ".join(f"{h:>12}" for h in hdr))
    for m in METHODS:
        ss = [s for s in seeds if (m, s) in ev]
        if not ss:
            print(f"{m:>12}  (no eval cells)"); continue
        def col(k): return msd([ev[(m, s)].get(k) for s in ss])
        print(f"{m:>12}  {fmt(col('Privacy_Discriminator_Accuracy'))}  {fmt(col('MLE_Synth_Accuracy'))}  "
              f"{fmt(col('nnaar'))}  {fmt(col('MIA_Accuracy'))}  {len(ss):>10}")

    # headline deltas calibrated - vanilla, paired over seeds
    print("\n== HEADLINE (calibrated vs vanilla, paired over seeds) ==")
    cs = [s for s in seeds if (("calibrated", s) in prev and ("vanilla", s) in prev)]
    dpj = msd([prev[("calibrated", s)]["PJ_test"] - prev[("vanilla", s)]["PJ_test"] for s in cs])
    print(f"  ΔPJ_test = {fmt(dpj)} (paired n={len(cs)})  "
          f"[single-seed plan: 0.087→0.396 = +0.31]")
    ce = [s for s in seeds if (("calibrated", s) in ev and ("vanilla", s) in ev)]
    if ce:
        dd = msd([ev[("calibrated", s)]["Privacy_Discriminator_Accuracy"]
                  - ev[("vanilla", s)]["Privacy_Discriminator_Accuracy"] for s in ce])
        du = msd([ev[("calibrated", s)]["MLE_Synth_Accuracy"]
                  - ev[("vanilla", s)]["MLE_Synth_Accuracy"] for s in ce])
        print(f"  ΔDisc_acc = {fmt(dd)} (neg=calibrated more realistic; joint IMPROVES on severe ckpt)")
        print(f"  ΔMLE_syn  = {fmt(du)} (pos=calibrated more useful)  paired n={len(ce)}")

    out = FIG / "wk4c8_5seed_agg.json"
    json.dump({"seeds": seeds,
               "prevalence": {f"{m}_s{s}": prev[(m, s)] for (m, s) in prev},
               "eval": {f"{m}_s{s}": {k: ev[(m, s)].get(k) for k in
                        ("Privacy_Discriminator_Accuracy", "MLE_Synth_Accuracy", "nnaar", "MIA_Accuracy")}
                        for (m, s) in ev}}, open(out, "w"), indent=2)
    print(f"\n[wk4c8] wrote {out}")


if __name__ == "__main__":
    main()
