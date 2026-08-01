"""plan4 W8 — aggregate the 5-seed toy-LM ladder into mean±std (E8a CIs + §6 theory CIs).

Reads e8_toy_lm_s{S}_T{T}.json (seeds x temperature ladder) and reports, per temperature:
  - L1 of vanilla / static one-shot / calibrated  (the generality headline)
  - one-shot/calibrated L1 ratio (the "gap widens with severity")
  - §6 theory: Jacobian diag-gain on M, off-diag fraction, one-shot residual≈(J−I)b1 corr,
    contraction ρ(I−ηJ) predicted vs empirical fixed-η rate
across seeds, so the single-seed numbers in §2/E8a get error bars.

Usage:  python paper2/figures/aggregate_toy.py
"""
from __future__ import annotations
import json, glob, re
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "paper2/figures"
# under-emission (low temp) ··· calibrated ··· over-emission (high temp). The 0.7/0.85
# points are the plan5 A2 mirror (_toy_undersweep_5seed.sh); 1.0/1.3/1.6 are the original
# over-emission ladder. Temps with no JSONs on disk are skipped (see main()).
TEMPS = ["0.7", "0.85", "1.0", "1.3", "1.6"]


def _l1(d, tag):
    for r in d.get("rows", []):
        if r["tag"] == tag:
            return r["L1"]
    return None


def msd(xs):
    a = np.array([x for x in xs if x is not None], float)
    return (float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0, a.size) if a.size else (None, None, 0)


def fmt(t):
    return "  n/a  " if t[0] is None else f"{t[0]:.3f}±{t[1]:.3f}"


def main():
    rows = {}
    for T in TEMPS:
        files = sorted(glob.glob(str(FIG / f"e8_toy_lm_s*_T{T}.json")))
        ds = [json.load(open(f)) for f in files]
        seeds = [int(re.search(r"_s(\d+)_T", f).group(1)) for f in files]
        if not ds:
            print(f"[toy-agg] T={T}: no files"); continue
        van = msd([_l1(d, "vanilla") for d in ds])
        one = msd([_l1(d, "static one-shot") for d in ds])
        cal = msd([_l1(d, "calibrated") for d in ds])
        gap = msd([(_l1(d, "static one-shot") / _l1(d, "calibrated"))
                   for d in ds if _l1(d, "calibrated")])
        th = [d.get("theory", {}) for d in ds]
        diag = msd([t.get("jac_diag_mean_M") for t in th])
        off = msd([t.get("offdiag_frac_M") for t in th])
        rcorr = msd([t.get("oneshot_residual_corr_M") for t in th])
        rho_p = msd([t.get("contraction_rho_pred_M") for t in th])
        rho_e = msd([t.get("contraction_rate_emp_M") for t in th])
        rows[T] = {"n_seeds": len(ds), "seeds": seeds,
                   "L1_vanilla": van, "L1_oneshot": one, "L1_calibrated": cal, "gap_oneshot_over_cal": gap,
                   "jac_diag_mean_M": diag, "offdiag_frac_M": off,
                   "oneshot_residual_corr_M": rcorr, "rho_pred_M": rho_p, "rate_emp_M": rho_e}

    print("\n== TOY-LM 5-SEED LADDER (E8a) ==  L1 (lower=better); gap = one-shot/calibrated")
    print(f"{'temp':>5} {'n':>3} | {'van L1':>13} {'one-shot L1':>13} {'calib L1':>13} | {'gap x':>12}")
    for T in TEMPS:
        if T not in rows: continue
        r = rows[T]
        print(f"{T:>5} {r['n_seeds']:>3} | {fmt(r['L1_vanilla']):>13} {fmt(r['L1_oneshot']):>13} "
              f"{fmt(r['L1_calibrated']):>13} | {fmt(r['gap_oneshot_over_cal']):>12}")

    print("\n== §6 THEORY VERIFICATION, 5-SEED (E8a) ==")
    print(f"{'temp':>5} | {'diag-gain(<1)':>14} {'offdiag/||J||':>14} {'(J-I)b1 corr':>14} "
          f"{'rho pred':>12} {'rate emp':>12}")
    for T in TEMPS:
        if T not in rows: continue
        r = rows[T]
        print(f"{T:>5} | {fmt(r['jac_diag_mean_M']):>14} {fmt(r['offdiag_frac_M']):>14} "
              f"{fmt(r['oneshot_residual_corr_M']):>14} {fmt(r['rho_pred_M']):>12} {fmt(r['rate_emp_M']):>12}")

    out = FIG / "e8_toy_lm_5seed_agg.json"
    json.dump(rows, open(out, "w"), indent=2, default=lambda o: list(o) if isinstance(o, tuple) else o)
    print(f"\n[toy-agg] wrote {out}")
    print("[toy-agg] diag-gain<1 ⇒ one-shot under-shoots; (J-I)b1 corr high ⇒ §6 Lemma 6.2 holds; "
          "rho_pred & rate_emp both <1 ⇒ §6 Thm 6.3 contraction holds — now with seed CIs.")


if __name__ == "__main__":
    main()
