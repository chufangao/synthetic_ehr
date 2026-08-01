"""plan4 §3 E4 -- trivial post-hoc thinning baseline (the marginal-matcher the
calibrated-guidance loop must beat to earn its keep).

Takes a vanilla mdlm-ehr synth.csv and independently *deletes* codes to drive each
code's patient-level prevalence down to the real TRAIN marginal pi*. For a code c
over-emitted at pi_hat(c) > pi*(c), each patient carrying c keeps it with prob
pi*(c)/pi_hat(c) (else all of that patient's occurrences of c are removed) -- so the
expected post-thinning prevalence is pi_hat * (pi*/pi_hat) = pi*. Codes with pi*=0
are dropped entirely; under-emitted codes (pi_hat < pi*) cannot be fixed by deletion
and are left untouched (the structural limitation we expect to expose vs calibrated
guidance, which *can* add under-emitted mass).

This is the one-line post-processor of plan4 E4: same eval harness (src/eval.py),
saved as results/mdlm_ehr/mimic/calibrun_thinned/synth.csv for E2 utility/privacy.

Usage:
  conda run -n longehr python paper2/figures/thin_baseline.py \
      --vanilla results/mdlm_ehr/mimic/calibrun_vanilla/synth.csv \
      --out results/mdlm_ehr/mimic/calibrun_thinned/synth.csv --seed 0
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset  # noqa
import eval as E  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--vanilla", default=str(REPO / "results/mdlm_ehr/mimic/calibrun_vanilla/synth.csv"))
    ap.add_argument("--out", default=str(REPO / "results/mdlm_ehr/mimic/calibrun_thinned/synth.csv"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir)
    code_col = mc[0]
    tr, _ = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir); tr = set(map(str, tr))
    real_long = E._explode_multicat_for_ehr(df, code_col, sk, si, None)
    tr_long = real_long[real_long[sk].astype(str).isin(tr)].reset_index(drop=True)
    n_tr = tr_long[sk].nunique()
    pi_star = (tr_long.groupby(code_col)[sk].nunique() / n_tr).to_dict()  # patient-level train prevalence

    syn = pd.read_csv(args.vanilla)
    syn_long = E._explode_multicat_for_ehr(syn, code_col, sk, si, None)
    n_sy = syn_long[sk].nunique()
    pi_hat = (syn_long.groupby(code_col)[sk].nunique() / n_sy).to_dict()

    # keep-prob per (patient, code): min(1, pi*/pi_hat); pi*=0 -> 0 (drop).
    pairs = syn_long[[sk, code_col]].drop_duplicates().reset_index(drop=True)
    ps = pairs[code_col].map(lambda c: pi_star.get(c, 0.0)).to_numpy()
    ph = pairs[code_col].map(lambda c: pi_hat.get(c, 1.0)).to_numpy()
    keep_prob = np.where(ps <= 0, 0.0, np.minimum(1.0, ps / np.clip(ph, 1e-12, None)))
    keep = rng.random(len(pairs)) < keep_prob
    drop_pairs = set(map(tuple, pairs.loc[~keep, [sk, code_col]].to_numpy()))
    print(f"[thin] codes={len(pi_hat)} (patient,code) pairs={len(pairs)} "
          f"dropped_pairs={(~keep).sum()} ({100*(~keep).mean():.1f}%)", flush=True)

    # filter exploded rows, then re-aggregate to per-visit ICD9_CODE lists.
    key = list(zip(syn_long[sk].to_numpy(), syn_long[code_col].to_numpy()))
    mask = np.array([k not in drop_pairs for k in key])
    kept = syn_long[mask]

    # rebuild synth.csv schema: one row per (patient, visit) with ICD9_CODE list +
    # the patient-level cat/num columns carried through from the original synth.
    meta_cols = [c for c in syn.columns if c not in (code_col,)]
    codes_per_visit = (kept.groupby([sk, si])[code_col]
                       .apply(lambda s: [str(x) for x in s]).rename(code_col).reset_index())
    base = syn[[c for c in meta_cols]].drop_duplicates([sk, si]).copy()
    # _explode_multicat_for_ehr casts seq_key->str, so codes_per_visit[sk] is str while
    # the raw csv keeps it int; align before the merge, then restore the int key.
    sk_dtype = base[sk].dtype
    base[sk] = base[sk].astype(str)
    out = base.merge(codes_per_visit, on=[sk, si], how="left")
    out[code_col] = out[code_col].apply(lambda v: v if isinstance(v, list) else [])
    out[sk] = out[sk].astype(sk_dtype)
    out = out[list(syn.columns)]  # original column order
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    # report achieved marginals
    out_long = E._explode_multicat_for_ehr(out, code_col, sk, si, None)
    pj = E.compute_prevalence_metrics(tr_long, out_long, sk, code_col)["Prevalence_Jaccard"]
    cpt = len(out_long) / max(out_long[sk].nunique(), 1)
    pj0 = E.compute_prevalence_metrics(tr_long, syn_long, sk, code_col)["Prevalence_Jaccard"]
    cpt0 = len(syn_long) / max(n_sy, 1)
    print(f"[thin] vanilla  PJ_full(train)={pj0:.4f} cpt={cpt0:.1f}", flush=True)
    print(f"[thin] thinned  PJ_full(train)={pj:.4f} cpt={cpt:.1f}  -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
