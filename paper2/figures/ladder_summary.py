"""plan4 §3 E3 — over-emission ladder summary.

Compares the calibrated-guidance win across checkpoints of increasing over-emission
severity (wk5 ~6x, wk4 ~16x, fm05 ~17x). For each checkpoint reports vanilla vs
calibrated cpt + held-out-test PJ (mean±std over seeds) and the calibrated−vanilla
deltas, so we can see whether the win grows or saturates with severity (it saturates:
the controller is clamp-limited on severe over-emitters).

Reads probe prevalence JSONs (paper2/figures/calib_grid*.json) + eval metrics.json.
No args. Add/adjust CKPTS below if cell names change.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "paper2/eval/mdlm_ehr/mimic"
FIG = REPO / "paper2/figures"
PROBE_TAG = {"vanilla": "vanilla", "static-g0.2": "static_g0.2", "calibrated": "calibrated"}

# (label, cell-prefix, [probe json files])
CKPTS = [
    ("wk5 (~6x)",  "calibrun",      ["calib_grid_gpu1.json", "calib_grid_gpu2.json"]),
    ("wk4 (~16x)", "calibrun_wk4",  ["calib_grid_calibrun_wk4_gpu2.json"]),
    ("fm05 (~17x)", "calibrun_fm05", ["calib_grid_calibrun_fm05_gpu1.json"]),
]


def msd(vals):
    a = np.array([v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    return (a.mean(), a.std(ddof=1) if a.size > 1 else 0.0, a.size) if a.size else None


def fmt(t):
    return "  n/a  " if t is None else f"{t[0]:.3f}±{t[1]:.3f}"


def load_prevalence(jsons):
    out = {}
    for jn in jsons:
        jp = FIG / jn
        if not jp.exists():
            continue
        for r in json.load(open(jp)).get("rows", []):
            m = PROBE_TAG.get(r.get("cell"))
            if m:
                out[(m, int(r["seed"]))] = r
    return out


def e2_cell(prefix, m, seed):
    for cand in ([f"{prefix}_{m}_s{seed}"] + ([f"{prefix}_{m}"] if seed == 0 else [])):
        mp = EVAL / cand / "metrics.json"
        if mp.exists():
            return json.load(open(mp))
    return None


def main():
    print("== E3 OVER-EMISSION LADDER ==  (PJ = held-out-test Prevalence-Jaccard; Disc lower=better)\n")
    hdr = ["ckpt", "van_cpt", "cal_cpt", "van_PJte", "cal_PJte", "ΔPJte", "van_Disc", "cal_Disc", "ΔDisc", "n"]
    print("  ".join(f"{h:>11}" for h in hdr))
    for label, prefix, jsons in CKPTS:
        prev = load_prevalence(jsons)
        seeds = sorted({s for (_, s) in prev})
        if not seeds:
            print(f"{label:>11}  (no probe rows yet)")
            continue
        def pv(m, k):
            return msd([prev[(m, s)][k] for s in seeds if (m, s) in prev])
        # E2 discriminator per method (seeds may differ from prevalence seeds)
        def disc(m):
            vals = []
            for s in range(8):
                c = e2_cell(prefix, m, s)
                if c:
                    vals.append(c.get("Privacy_Discriminator_Accuracy"))
            return msd(vals)
        vcpt, ccpt = pv("vanilla", "cpt"), pv("calibrated", "cpt")
        vpj, cpj = pv("vanilla", "PJ_full_test"), pv("calibrated", "PJ_full_test")
        vd, cd = disc("vanilla"), disc("calibrated")
        dpj = msd([prev[("calibrated", s)]["PJ_full_test"] - prev[("vanilla", s)]["PJ_full_test"]
                   for s in seeds if ("calibrated", s) in prev and ("vanilla", s) in prev])
        ddisc = None
        if vd and cd:
            ddisc = (cd[0] - vd[0], (vd[1]**2 + cd[1]**2)**0.5, min(vd[2], cd[2]))
        print(f"{label:>11}  {fmt(vcpt)}  {fmt(ccpt)}  {fmt(vpj)}  {fmt(cpj)}  {fmt(dpj)}  "
              f"{fmt(vd)}  {fmt(cd)}  {fmt(ddisc)}  {seeds and len(seeds):>9}")
    print("\nRead: ΔPJte = calibrated − vanilla held-out-test PJ (bigger = bigger calibration win);")
    print("      ΔDisc < 0 = calibrated more realistic. Win SHRINKS as over-emission grows")
    print("      (controller is clamp±C / rounds limited on severe over-emitters — see E6).")


if __name__ == "__main__":
    main()
