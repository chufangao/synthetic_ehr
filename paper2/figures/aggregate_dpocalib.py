"""plan5 v6 — aggregate the temp-0.7 DPO-then-calibrate robustness experiments into the
two appendix tables.

Exp A: 5-seed calibrate-on-vanilla vs DPO-then-calibrate at C=4 and C=8.
Exp B: DPO-strength ladder (steps 500/1500/3000) at C=4, with each ckpt's measured
       unbiased temp-0.7 cpt inflation.

Reads the per-seed calib_guidance_probe JSONs (PJ_full_test + cpt of the 'calibrated'
and 'vanilla' rows) and the mdlm_dpo_meta*.json (DPO cpt inflation). Prints a summary
and writes aggregate_dpocalib.json.
"""
import json, glob, os
from pathlib import Path
import numpy as np

FIG = Path(__file__).resolve().parent


def cell(fp, kind):
    """Return (PJ_full_test, cpt) for the given row kind, or None if absent."""
    try:
        d = json.load(open(fp))
    except Exception:
        return None
    for r in d.get("rows", []):
        if r.get("kind") == kind:
            return float(r["PJ_full_test"]), float(r["cpt"])
    return None


def collect(prefix_glob, kind="calibrated"):
    """Aggregate PJ_test and cpt over all seed files matching prefix_glob."""
    pjs, cpts, files = [], [], []
    for fp in sorted(glob.glob(str(FIG / prefix_glob))):
        c = cell(fp, kind)
        if c is None:
            continue
        pjs.append(c[0]); cpts.append(c[1]); files.append(os.path.basename(fp))
    return np.array(pjs), np.array(cpts), files


def ms(a):
    return (float(np.mean(a)), float(np.std(a))) if len(a) else (float("nan"), float("nan"))


def line(name, pj, cpt, files):
    if len(pj) == 0:
        print(f"  {name:28s}  (no files)"); return None
    m, s = ms(pj); cm, cs = ms(cpt)
    print(f"  {name:28s}  PJ_test {m:.3f}±{s:.3f}  cpt {cm:.1f}±{cs:.1f}  (n={len(pj)}: {files})")
    return {"pj_mean": m, "pj_std": s, "cpt_mean": cm, "cpt_std": cs, "n": int(len(pj)),
            "pj_all": [round(x, 4) for x in pj.tolist()], "files": files}


out = {}
print("=" * 100)
print("Exp A — 5-seed calibrate-on-vanilla vs DPO-then-calibrate (temp 0.7 MDLM)")
print("=" * 100)
# C=4: calibrate-on-vanilla = t07_t07van_s*; DPO-then-calibrate = t07_t07dpo_s*
print("C=4:")
out["c4_calibvan"] = line("calibrate-on-vanilla", *collect("t07_t07van_s*.json"))
out["c4_dpocalib"] = line("DPO-then-calibrate",  *collect("t07_t07dpo_s*.json"))
# C=8: t07van_c8_s*, t07dpo_c8_s*
print("C=8:")
out["c8_calibvan"] = line("calibrate-on-vanilla", *collect("t07van_c8_s*.json"))
out["c8_dpocalib"] = line("DPO-then-calibrate",  *collect("t07dpo_c8_s*.json"))
# vanilla (uncalibrated) temp-0.7 baseline for reference (from the C=4 van files)
out["vanilla_t07"] = line("vanilla (uncalibrated)", *collect("t07_t07van_s*.json", kind="vanilla"))

print()
print("=" * 100)
print("Exp B — DPO-strength ladder at C=4 (does ANY DPO strength beat calibrate-on-vanilla?)")
print("=" * 100)


def dpo_cpt(tag):
    """Measured unbiased temp-0.7 cpt after DPO, from the training meta."""
    cand = [FIG / f"mdlm_dpo_meta_{tag}.json"] if tag else []
    if not tag:
        cand = [FIG / "mdlm_dpo_meta.json"]
    for fp in cand:
        if fp.exists():
            m = json.load(open(fp))
            return float(m.get("cpt_dpo", float("nan"))), float(m.get("cpt_vanilla", float("nan"))), \
                   float(m.get("target_prev_dpo", float("nan"))), float(m.get("target_prev_real", float("nan")))
    return (float("nan"),) * 4


# strength ladder: (label, steps, ckpt-tag, probe-glob)
LADDER = [
    ("none (calibrate-on-vanilla)", 0,    None,    "t07_t07van_s*.json"),
    ("DPO 500 steps (weak)",        500,  "s500",  "t07dpo_s500_s*.json"),
    ("DPO 1500 steps (default)",    1500, "",      "t07_t07dpo_s*.json"),
    ("DPO 3000 steps (strong)",     3000, "s3000", "t07dpo_s3000_s*.json"),
]
out["strength"] = []
for label, steps, tag, gl in LADDER:
    pj, cpt, files = collect(gl)
    if steps == 0:
        infl, base = float("nan"), float("nan")
    else:
        cdpo, cvan, tpd, tpr = dpo_cpt(tag)
        infl, base = cdpo, cvan
    if len(pj):
        m, s = ms(pj); cm, _ = ms(cpt)
        infl_s = f"{infl:.1f}" if infl == infl else " n/a"
        print(f"  {label:30s} steps={steps:<5d} DPO-unbiased-cpt={infl_s:>5s}  "
              f"->  PJ_test {m:.3f}±{s:.3f}  (post-calib cpt {cm:.1f})  n={len(pj)}")
        out["strength"].append({"label": label, "steps": steps, "dpo_unbiased_cpt": None if infl != infl else round(infl, 1),
                                "pj_mean": round(m, 4), "pj_std": round(s, 4), "postcalib_cpt": round(cm, 1),
                                "n": int(len(pj)), "pj_all": [round(x, 4) for x in pj.tolist()]})
    else:
        print(f"  {label:30s} steps={steps:<5d}  (no probe files yet: {gl})")

json.dump(out, open(FIG / "aggregate_dpocalib.json", "w"), indent=2)
print(f"\nwrote {FIG / 'aggregate_dpocalib.json'}")
