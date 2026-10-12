"""plan4 P0 #2 (audit blocker) — code-code co-occurrence / joint metric.

The "preserves the joint" claim currently rests on ONE proxy (the real-vs-syn
discriminator, all AUCs 0.96-0.99). This adds an explicit, interpretable joint metric and
runs it POST-HOC over the already-saved synth.csv cells (no re-generation), for every
method on every dataset.

Two levels, because raw co-occurrence is confounded by marginals (trivial thinning matches
marginals ⇒ partly matches co-occurrence too):
  (1) RAW co-occurrence rate  C[i,j] = P(patient carries both i and j)  — Pearson + L1
      of the upper triangle, real vs syn.
  (2) MARGINAL-CONTROLLED φ (the load-bearing one) — the phi/correlation coefficient
      between code indicators, φ[i,j] = (C[i,j] − p_i p_j) / sqrt(p_i(1−p_i) p_j(1−p_j)),
      which isolates the DEPENDENCE structure beyond the marginals. Independent Bernoulli
      thinning can only inherit/attenuate vanilla's φ; it cannot recover the real joint, so
      this is where calibrated-while-preserving-the-joint must beat thinning.

Computed over the top-K codes by REAL (train-split) prevalence. GPU-free.

Usage:
  conda run -n longehr python paper2/figures/cooccur_eval.py --dataset mimic \
      --prefix calibrun --seeds 0 1 2 3 4 --top-k 200
"""
from __future__ import annotations
import argparse, ast, json, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset  # noqa


def _patient_codes(df, sk="SUBJECT_ID", code_col="ICD9_CODE"):
    """dict SUBJECT_ID -> set(str codes), from the stringified-list multicat column."""
    out = {}
    for sid, codes in zip(df[sk], df[code_col]):
        if isinstance(codes, str):
            lst = ast.literal_eval(codes)
        elif isinstance(codes, (list, tuple, np.ndarray)):
            lst = codes
        else:                       # scalar NaN / None
            continue
        out.setdefault(sid, set()).update(map(str, lst))
    return out


def _binary_matrix(pt_codes, code_index):
    """n_pt x K uint8 presence matrix over the chosen code list."""
    K = len(code_index)
    B = np.zeros((len(pt_codes), K), dtype=np.float32)
    for r, codes in enumerate(pt_codes.values()):
        for c in codes:
            j = code_index.get(c)
            if j is not None:
                B[r, j] = 1.0
    return B


def _cooccur(B):
    """return (marginals p[K], cooccur C[K,K] = P(both), phi[K,K])."""
    n = max(B.shape[0], 1)
    p = B.mean(0)
    C = (B.T @ B) / n
    denom = np.sqrt(np.clip(p * (1 - p), 1e-12, None))
    phi = (C - np.outer(p, p)) / np.outer(denom, denom)
    return p, C, phi


def _ut(M):
    iu = np.triu_indices(M.shape[0], k=1)
    return M[iu]


def metrics_vs_real(B_real, real_ref, B_syn):
    p_r, C_r, phi_r = real_ref
    p_s, C_s, phi_s = _cooccur(B_syn)
    c_r, c_s = _ut(C_r), _ut(C_s)
    f_r, f_s = _ut(phi_r), _ut(phi_s)
    ok = np.isfinite(f_r) & np.isfinite(f_s)
    return {
        "cooccur_pearson": float(np.corrcoef(c_r, c_s)[0, 1]),
        "cooccur_L1": float(np.abs(c_r - c_s).mean()),
        "phi_pearson": float(np.corrcoef(f_r[ok], f_s[ok])[0, 1]),
        "phi_L1": float(np.abs(f_r[ok] - f_s[ok]).mean()),
        "phi_real_mean_abs": float(np.abs(f_r[ok]).mean()),
        "phi_syn_mean_abs": float(np.abs(f_s[ok]).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--results-dir", default=str(REPO / "results/mdlm_ehr"))
    ap.add_argument("--prefix", default="calibrun")
    ap.add_argument("--methods", nargs="+", default=["vanilla", "static_g0.2", "calibrated", "thinned"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr))
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    real_pc = _patient_codes(trdf, sk, code_col)
    # top-K codes by real (train) prevalence
    cnt = {}
    for codes in real_pc.values():
        for c in codes:
            cnt[c] = cnt.get(c, 0) + 1
    top = [c for c, _ in sorted(cnt.items(), key=lambda kv: -kv[1])[:args.top_k]]
    code_index = {c: j for j, c in enumerate(top)}
    B_real = _binary_matrix(real_pc, code_index)
    real_ref = _cooccur(B_real)
    print(f"[cooccur] {args.dataset}: real_train_pts={len(real_pc)} vocab_topK={len(top)} "
          f"real_phi_mean|.|={np.abs(_ut(real_ref[2])[np.isfinite(_ut(real_ref[2]))]).mean():.4f}", flush=True)

    rows = {}
    base = Path(args.results_dir) / args.dataset
    for m in args.methods:
        per_seed = []
        for s in args.seeds:
            cell = base / f"{args.prefix}_{m}_s{s}" / "synth.csv"
            if not cell.exists():
                continue
            syn_pc = _patient_codes(pd.read_csv(cell), sk, code_col)
            mvals = metrics_vs_real(B_real, real_ref, _binary_matrix(syn_pc, code_index))
            mvals["seed"] = s
            per_seed.append(mvals)
        if not per_seed:
            print(f"[cooccur] {m:<14} (no cells found)", flush=True); continue
        agg = {k: (float(np.mean([d[k] for d in per_seed])), float(np.std([d[k] for d in per_seed])))
               for k in per_seed[0] if k != "seed"}
        rows[m] = {"n_seeds": len(per_seed), "mean_std": agg, "per_seed": per_seed}
        print(f"[cooccur] {m:<14} (n={len(per_seed)})  "
              f"phi_pearson={agg['phi_pearson'][0]:.3f}±{agg['phi_pearson'][1]:.3f}  "
              f"phi_L1={agg['phi_L1'][0]:.4f}  cooccur_pearson={agg['cooccur_pearson'][0]:.3f}  "
              f"cooccur_L1={agg['cooccur_L1'][0]:.4f}  (syn φ|.|={agg['phi_syn_mean_abs'][0]:.3f})", flush=True)

    out = args.out or str(REPO / f"paper2/figures/cooccur_{args.dataset}_{args.prefix}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"dataset": args.dataset, "top_k": len(top),
                   "real_phi_mean_abs": float(np.abs(_ut(real_ref[2])[np.isfinite(_ut(real_ref[2]))]).mean()),
                   "rows": rows}, f, indent=2)
    print(f"[cooccur] wrote {out}", flush=True)
    print("[cooccur] joint preserved best ⇒ highest phi_pearson / lowest phi_L1 "
          "(thinning should be WORST here despite matching marginals).", flush=True)


if __name__ == "__main__":
    main()
