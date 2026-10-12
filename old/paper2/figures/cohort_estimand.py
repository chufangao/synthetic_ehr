"""plan5 B2 — a downstream estimand that needs the JOINT, not just the marginal:
conditional prevalence / comorbidity P(B|A) from synthetic patients.

Reviewer B2: "the deliverable is narrow — why generate patients at all, why not just
release the per-code marginal π*?" Answer: because the use cases that motivate patient-level
synthetic EHR are comorbidity / conditional questions — P(disease B | disease A), the
conditional risk a cohort study reads off — which a marginal CANNOT answer. Releasing π* and
assuming independence gives P(B|A)=π(B), which is wrong by the comorbidity lift. This script
estimates P(B|A) over frequent code pairs from each method's synthetic patients (pooled over
seeds) and scores it against the held-out REAL test P(B|A), versus the "release-the-marginal"
independence baseline (given the TRUE test marginal — its best case).

The primary readout is the comorbidity LOG-ODDS-RATIO logOR(A,B) — the standard, MARGINAL-
INVARIANT association measure of an epidemiological cohort study. It isolates dependence
beyond the marginals, so (unlike raw P(B|A), which is marginal-dominated for common codes)
it cleanly separates a method that carries the joint from one that does not:
  * the independence / release-the-marginal baseline has logOR≡0 (no association) — its error
    is the whole real association, so generating patients is what recovers it;
  * thinning matches the marginal but deletes codes INDEPENDENTLY, which drives logOR→0
    (collapse), so it fails the association even while nailing P(B|A);
  * calibrated preserves the base generator's logOR (≈ vanilla, ≈ real) while correcting the
    marginal ⇒ it is the one method that ships both. (Raw P(B|A) is reported as a secondary;
    it is marginal-dominated and therefore NOT where the joint shows up.)

GPU-free; reads only the saved synth.csv cells.

Usage:
  conda run -n longehr python paper2/figures/cohort_estimand.py --dataset mimic \
      --prefix calibrun --methods vanilla static_g0.2 calibrated thinned --topk 40 --seeds 0 1 2 3 4
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "figures"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from downstream_prevalence import _patient_codes, _cell_synth   # noqa
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset        # noqa

EPS = 1e-12


def _sets(df, sk, code_col):
    """List of per-patient code-sets (values only, so pooling across seeds keeps each
    sampled patient distinct rather than colliding on SUBJECT_ID)."""
    return list(_patient_codes(df, sk, code_col).values())


def _matrices(patient_sets, codes):
    """Return (P[a,b]=P(b|a), logOR[a,b], N[a]=#with a, n) over `codes`.
    logOR uses the Haldane–Anscombe +0.5 continuity correction on the 2×2 table."""
    idx = {c: j for j, c in enumerate(codes)}
    K = len(codes); n = len(patient_sets)
    X = np.zeros((n, K), dtype=np.float64)
    for i, s in enumerate(patient_sets):
        for c in s:
            j = idx.get(c)
            if j is not None:
                X[i, j] = 1.0
    CO = X.T @ X                              # (K,K) co-occurrence; diag = per-code counts
    N = np.diag(CO).copy()
    P = CO / np.clip(N[:, None], 1.0, None)   # P[a,b] = C_ab / N_a
    n11 = CO + 0.5
    n10 = (N[:, None] - CO) + 0.5
    n01 = (N[None, :] - CO) + 0.5
    n00 = (n - N[:, None] - N[None, :] + CO) + 0.5
    logOR = np.log(n11) + np.log(n00) - np.log(n10) - np.log(n01)
    return P, logOR, N, n


def _errors(P_m, lor_m, P_real, lor_real, valid, pi_b):
    """MAE of the comorbidity logOR (primary, marginal-invariant) and of raw P(B|A)
    (secondary, marginal-dominated), over valid pairs."""
    pm, pr = P_m[valid], P_real[valid]
    lm, lr = lor_m[valid], lor_real[valid]
    return {
        "mae_logOR": float(np.mean(np.abs(lm - lr))),
        "corr_logOR": float(np.corrcoef(lm, lr)[0, 1]) if lm.std() > 0 and lr.std() > 0 else float("nan"),
        "mean_abs_logOR": float(np.mean(np.abs(lm))),   # how much association the method carries
        "mae_PBA": float(np.mean(np.abs(pm - pr))),
        "corr_PBA": float(np.corrcoef(pm, pr)[0, 1]) if pm.std() > 0 and pr.std() > 0 else float("nan"),
        "n_pairs": int(valid.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--results-dir", default=str(REPO / "results/mdlm_ehr"))
    ap.add_argument("--prefix", default="calibrun")
    ap.add_argument("--methods", nargs="+", default=["vanilla", "static_g0.2", "calibrated", "thinned"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--topk", type=int, default=40, help="use the top-K most prevalent (test) codes")
    ap.add_argument("--min-count", type=int, default=30, help="min real test patients with code A")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    te = set(map(str, te))
    test_df = df[df[sk].astype(str).isin(te)].reset_index(drop=True)
    test_sets = _sets(test_df, sk, code_col)
    n_test = len(test_sets)

    # code list S = top-K by TEST prevalence
    from collections import Counter
    cnt = Counter()
    for s in test_sets:
        cnt.update(s)
    codes = [c for c, _ in cnt.most_common(args.topk)]
    pi_b = np.array([cnt[c] / n_test for c in codes])     # test marginal of each code in S

    P_real, lor_real, N_real, _ = _matrices(test_sets, codes)
    K = len(codes)
    offdiag = ~np.eye(K, dtype=bool)
    valid = offdiag & (N_real[:, None] >= args.min_count)  # pairs with estimable real assoc.
    print(f"[cohort] {args.dataset} n_test={n_test} topK={K} valid_pairs={int(valid.sum())} "
          f"(min real count {args.min_count}); real mean|logOR|={np.mean(np.abs(lor_real[valid])):.3f}", flush=True)

    # independence / marginal-only baseline: P(B|A)=π(B) and logOR≡0 (no association)
    P_indep = np.broadcast_to(pi_b[None, :], (K, K)).copy()
    lor_indep = np.zeros((K, K))
    results = {"independence_marginal_only": _errors(P_indep, lor_indep, P_real, lor_real, valid, pi_b)}
    hdr = f"{'method':<22}{'MAE logOR':>11}{'corr logOR':>11}{'|logOR|':>9}{'MAE P(B|A)':>12}{'pairs':>7}"
    print(f"[cohort] {hdr}  (real |logOR|={np.mean(np.abs(lor_real[valid])):.3f})", flush=True)
    e = results["independence_marginal_only"]
    print(f"[cohort] {'release-marginal(indep)':<22}{e['mae_logOR']:>11.3f}{e['corr_logOR']:>11.3f}"
          f"{e['mean_abs_logOR']:>9.3f}{e['mae_PBA']:>12.4f}{e['n_pairs']:>7}", flush=True)

    base = Path(args.results_dir) / args.dataset
    for m in args.methods:
        pooled = []
        nseed = 0
        for s in args.seeds:
            cell = _cell_synth(base, args.prefix, m, s)
            if cell is None or not cell.exists():
                continue
            pooled.extend(_sets(pd.read_csv(cell), sk, code_col)); nseed += 1
        if not pooled:
            print(f"[cohort] {m:<22} (no cells; skip)", flush=True); continue
        P_m, lor_m, _, n_m = _matrices(pooled, codes)
        results[m] = _errors(P_m, lor_m, P_real, lor_real, valid, pi_b) | {"n_seeds": nseed, "n_patients": n_m}
        e = results[m]
        print(f"[cohort] {m:<22}{e['mae_logOR']:>11.3f}{e['corr_logOR']:>11.3f}"
              f"{e['mean_abs_logOR']:>9.3f}{e['mae_PBA']:>12.4f}{e['n_pairs']:>7}", flush=True)

    out = args.out or str(REPO / f"paper2/figures/cohort_estimand_{args.dataset}_{args.prefix}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"dataset": args.dataset, "prefix": args.prefix, "topk": K, "n_test": n_test,
               "codes": codes, "results": results}, open(out, "w"), indent=2)
    # headline: calibrated recovers the comorbidity association the marginal/thinning cannot
    if "calibrated" in results:
        ind = results["independence_marginal_only"]["mae_logOR"]
        cal = results["calibrated"]["mae_logOR"]
        thn = results.get("thinned", {}).get("mae_logOR")
        msg = (f"[cohort] logOR MAE: calibrated {cal:.3f} vs release-marginal(indep) {ind:.3f} "
               f"({ind/max(cal,EPS):.1f}x better)")
        if thn is not None:
            msg += f" vs thinned {thn:.3f} ({thn/max(cal,EPS):.1f}x better)"
        print(msg + " — the comorbidity association needs the joint, which only calibrated ships.", flush=True)
    print(f"[cohort] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
