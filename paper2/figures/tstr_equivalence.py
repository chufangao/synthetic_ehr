"""plan5 B5 — quantify the TSTR no-harm claim as a paired equivalence (TOST) bound.

The reviewer comment (B5): "no significant utility degradation" is an absence of
evidence, not evidence of absence — the TSTR (train-on-synth, test-on-real) mortality
AUC has high seed variance, so a non-significant difference does not prove no-harm.
This script converts that into a QUANTIFIED statement: a paired (per-seed) two-one-sided-
tests (TOST) equivalence analysis of calibrated − vanilla TSTR AUC.

For each setting it reports the paired mean difference, the 90% CI (the CI whose
containment in [−Δ,Δ] is equivalent to a TOST rejection at α=0.05), the TOST verdict at
a stated equivalence margin Δ, and the ACHIEVED margin Δ* = max(|CI90 bounds|) — the
tightest margin at which equivalence holds given the data. The honest read: Δ* is large
(the AUC metric is underpowered at n=5 seeds), so we can rule out degradations bigger
than Δ* but cannot certify a tighter margin — exactly the "no detectable degradation, not
proven harmless" framing, now numeric.

GPU-free; reads only the saved src/eval.py metrics.json cells.

Usage:
  conda run -n longehr python paper2/figures/tstr_equivalence.py --margin 0.05
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
METRIC = "MLE_Synth_Accuracy"   # TSTR: train-on-synth, test-on-real mortality AUC

# (label, eval_dir relative to paper2/eval, prefix, seeds, seed0_unsuffixed)
SETTINGS = [
    ("MIMIC-III", "mdlm_ehr/mimic", "calibrun", [0, 1, 2, 3, 4], True),
    ("eICU", "mdlm_ehr/eicu", "calibrun", [0, 1, 2, 3, 4], False),
    ("MIMIC-IV", "mdlm_ehr/mimic_iv", "calibrun", [0, 1, 2, 3, 4], False),
    ("HALO", "halo/mimic", "halo_calibrun", [0, 1, 2, 3, 4], False),
]


def _t_sf(t, dfree):
    """Upper-tail P(T>t) for Student-t, dfree dof. Uses scipy if present, else a
    regularized-incomplete-beta fallback (no scipy dependency required)."""
    try:
        from scipy import stats
        return float(stats.t.sf(t, dfree))
    except Exception:
        # P(T>t) = 1 - CDF; use the incomplete beta identity via math.lgamma-based betainc.
        x = dfree / (dfree + t * t)

        def _betacf(a, b, x, itmax=200, eps=3e-12):
            qab, qap, qam = a + b, a + 1.0, a - 1.0
            c = 1.0; d = 1.0 - qab * x / qap
            d = 1.0 / (d if abs(d) > 1e-30 else 1e-30); h = d
            for m in range(1, itmax):
                m2 = 2 * m
                aa = m * (b - m) * x / ((qam + m2) * (a + m2))
                d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
                c = 1.0 + aa / (c if abs(c) > 1e-30 else 1e-30); h *= d * c
                aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
                d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
                c = 1.0 + aa / (c if abs(c) > 1e-30 else 1e-30)
                de = d * c; h *= de
                if abs(de - 1.0) < eps:
                    break
            return h

        def _betai(a, b, x):
            if x <= 0:
                return 0.0
            if x >= 1:
                return 1.0
            lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
            front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
            if x < (a + 1) / (a + b + 2):
                return front * _betacf(a, b, x) / a
            return 1.0 - front * _betacf(b, a, 1 - x) / b

        ib = _betai(dfree / 2.0, 0.5, x)          # = P(|T| > |t|) for t>0 path
        cdf = 1.0 - 0.5 * ib if t > 0 else 0.5 * ib
        return 1.0 - cdf


def _t_crit(dfree, conf):
    """Two-sided critical t for the given confidence (e.g. 0.90 -> t_{0.95})."""
    try:
        from scipy import stats
        return float(stats.t.ppf(0.5 + conf / 2.0, dfree))
    except Exception:
        lo, hi = 0.0, 100.0                      # bisection on the upper-tail sf
        target = (1.0 - conf) / 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if _t_sf(mid, dfree) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def _read(eval_base, eval_dir, prefix, method, seed, seed0_unsuffixed):
    cell = f"{prefix}_{method}"
    if not (seed == 0 and seed0_unsuffixed):
        cell = f"{cell}_s{seed}"
    p = Path(eval_base) / eval_dir / cell / "metrics.json"
    if not p.exists():
        return None
    return json.load(open(p)).get(METRIC)


def analyse(label, diffs, margin):
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var); se = sd / math.sqrt(n); dfree = n - 1
    if se == 0.0:
        # Degenerate: every paired diff identical (a saturated/heavily-rounded AUC).
        # Equivalence is decided exactly by |mean| vs Δ; flag it so the metric's lack of
        # spread (not statistical power) is reported honestly.
        achieved = abs(mean)
        return {
            "label": label, "n_seeds": n, "mean_diff": mean, "sd": 0.0, "se": 0.0,
            "ci90": [mean, mean], "ci95": [mean, mean], "margin": margin,
            "tost_p": 0.0 if abs(mean) < margin else 1.0,
            "equiv_at_margin": bool(abs(mean) < margin),
            "achieved_margin": achieved, "diffs": diffs, "zero_variance": True,
        }
    t90 = _t_crit(dfree, 0.90); t95 = _t_crit(dfree, 0.95)
    ci90 = (mean - t90 * se, mean + t90 * se)
    ci95 = (mean - t95 * se, mean + t95 * se)
    # TOST at margin Δ: equivalence iff both one-sided tests reject at α=0.05
    t_lo = (mean + margin) / se; p_lo = _t_sf(t_lo, dfree)            # H: μ ≤ −Δ
    t_hi = (margin - mean) / se; p_hi = _t_sf(t_hi, dfree)            # H: μ ≥ +Δ
    tost_p = max(p_lo, p_hi)
    achieved = max(abs(ci90[0]), abs(ci90[1]))                       # tightest equiv margin
    return {
        "label": label, "n_seeds": n, "mean_diff": mean, "sd": sd, "se": se,
        "ci90": list(ci90), "ci95": list(ci95), "margin": margin,
        "tost_p": tost_p, "equiv_at_margin": bool(tost_p < 0.05),
        "achieved_margin": achieved, "diffs": diffs, "zero_variance": False,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-base", default=str(REPO / "paper2/eval"))
    ap.add_argument("--margin", type=float, default=0.05, help="equivalence margin Δ in AUC units")
    ap.add_argument("--out", default=str(REPO / "paper2/figures/tstr_equivalence.json"))
    args = ap.parse_args()

    results = []
    print(f"[tost] TSTR ({METRIC}) calibrated−vanilla paired equivalence, Δ={args.margin}", flush=True)
    print(f"[tost] {'setting':<11}{'n':>3}{'mean Δ':>9}{'90% CI':>20}{'TOST p':>9}{'equiv?':>8}{'Δ*(achieved)':>14}", flush=True)
    for label, eval_dir, prefix, seeds, s0u in SETTINGS:
        diffs = []
        for s in seeds:
            v = _read(args.eval_base, eval_dir, prefix, "vanilla", s, s0u)
            c = _read(args.eval_base, eval_dir, prefix, "calibrated", s, s0u)
            if v is not None and c is not None:
                diffs.append(round(c - v, 6))
        if len(diffs) < 3:
            print(f"[tost] {label:<11} missing cells (paired n={len(diffs)}); skip", flush=True)
            continue
        r = analyse(label, diffs, args.margin)
        results.append(r)
        ci = f"[{r['ci90'][0]:+.3f},{r['ci90'][1]:+.3f}]"
        print(f"[tost] {label:<11}{r['n_seeds']:>3}{r['mean_diff']:>+9.3f}{ci:>20}"
              f"{r['tost_p']:>9.3f}{('yes' if r['equiv_at_margin'] else 'no'):>8}{r['achieved_margin']:>14.3f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"metric": METRIC, "margin": args.margin, "results": results}, open(args.out, "w"), indent=2)
    print(f"[tost] wrote {args.out}", flush=True)
    print("[tost] read: Δ* is the tightest margin equivalence holds at; a large Δ* means the AUC "
          "is underpowered at 5 seeds — we rule out degradations > Δ* but cannot certify a tighter margin.", flush=True)


if __name__ == "__main__":
    main()
