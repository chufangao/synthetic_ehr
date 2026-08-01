"""plan4 W2 / T1-#1 (audit Tier-1 ceiling) — the downstream VALUE of calibration:
prevalence / epidemiological estimation from synthetic EHR.

The audit's single biggest hole: utility (TSTR/MLE) is FLAT, so the paper currently argues
NO-HARM, not VALUE ("if no downstream task benefits from calibrated marginals, why care?").
This script demonstrates the use case where calibrated marginals ARE the deliverable: a data
holder releases synthetic EHR and a downstream user estimates per-code disease prevalence
from it. A miscalibrated (over-emitting) generator reports prevalence wrong by the
over-emission factor; calibration removes exactly that error — and the over-emission ladder
already quantifies how much is removed.

De-circularization: scored against the HELD-OUT TEST prevalence. The controller targets the
TRAIN π*, so recovering the TEST π* is genuine generalization, not the circular train-target.
We report the TRAIN-scored number too, but the headline is the TEST-scored one.

Post-hoc over the already-saved synth.csv cells (NO re-generation, GPU-free).

Metrics per method, aggregated over seeds (mean±std):
  - rel_err_{stratum}   mean over codes of |π_syn-π*_test| / π*_test           (relative error)
  - fold_err_{stratum}  median symmetric fold error max(π_syn/π*, π*/π_syn)    (the "off by 4-16x")
  - screen_mult_relerr  median relative error in the SCREENING COHORT SIZE 1/π a downstream
                        user computes to find one case (decision-relevant readout)
  - mass_ratio          Σπ_syn / Σπ*_test over resolvable codes  (mean-codes-per-patient ratio,
                        i.e. the raw over-emission factor calibration is meant to remove)
Rarity strata by TEST prevalence: common ≥0.05, mid [0.01,0.05), rare [floor,0.01), where
floor = 0.5/n_test. Codes below floor are sub-resolution on the test set and EXCLUDED with a
logged count (no silent truncation — plan4 "no silent caps").

Usage:
  conda run -n longehr python paper2/figures/downstream_prevalence.py --dataset mimic \
      --prefix calibrun --methods vanilla static_g0.2 calibrated thinned --seeds 0 1 2 3 4
"""
from __future__ import annotations
import argparse, ast, json, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset  # noqa

EPS = 1e-12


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


def _prevalence(pt_codes, code_index):
    """per-code patient-level prevalence over code_index, from sid->set(codes)."""
    K = len(code_index); n = max(len(pt_codes), 1)
    cnt = np.zeros(K)
    for codes in pt_codes.values():
        for c in codes:
            j = code_index.get(c)
            if j is not None:
                cnt[j] += 1
    return cnt / n


def _strata(pi_test, floor):
    """boolean masks over the code vocab, keyed by TEST-prevalence rarity band."""
    resolvable = pi_test >= floor
    return {
        "common": pi_test >= 0.05,
        "mid":   (pi_test >= 0.01) & (pi_test < 0.05),
        "rare":  (pi_test >= floor) & (pi_test < 0.01),
        "all":    resolvable,            # every resolvable code
    }, resolvable


def estimation_metrics(pi_test, pi_syn, strata, resolvable):
    """Prevalence-estimation error of pi_syn against the held-out pi_test."""
    out = {}
    for name, mask in strata.items():
        if mask.sum() == 0:
            continue
        pt = np.clip(pi_test[mask], EPS, None)
        ps = np.clip(pi_syn[mask], EPS, None)
        out[f"rel_err_{name}"] = float(np.mean(np.abs(ps - pt) / pt))
        out[f"fold_err_{name}"] = float(np.median(np.maximum(ps / pt, pt / ps)))
    pt = np.clip(pi_test[resolvable], EPS, None)
    ps = np.clip(pi_syn[resolvable], EPS, None)
    # screening cohort size to find one case ≈ 1/prevalence; relative error of that estimate.
    out["screen_mult_relerr"] = float(np.median(np.abs(1.0 / ps - 1.0 / pt) / (1.0 / pt)))
    # raw over-emission factor a naive prevalence-summing user would carry (Σπ = mean cpt).
    out["mass_ratio"] = float(ps.sum() / pt.sum())
    return out


def _cell_synth(base, prefix, m, s):
    """Resolve a cell's synth.csv: prefer {prefix}_{m}_s{s}; seed 0 falls back to bare {prefix}_{m}."""
    p = base / f"{prefix}_{m}_s{s}"
    if p.exists():
        return p / "synth.csv"
    if s == 0:
        p0 = base / f"{prefix}_{m}"
        if p0.exists():
            return p0 / "synth.csv"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--results-dir", default=str(REPO / "results/mdlm_ehr"))
    ap.add_argument("--prefix", default="calibrun")
    ap.add_argument("--methods", nargs="+",
                    default=["vanilla", "static_g0.2", "calibrated", "thinned"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr)); te = set(map(str, te))
    sid_str = df[sk].astype(str)
    train_pc = _patient_codes(df[sid_str.isin(tr)].reset_index(drop=True), sk, code_col)
    test_pc = _patient_codes(df[sid_str.isin(te)].reset_index(drop=True), sk, code_col)
    n_test = len(test_pc); floor = 0.5 / max(n_test, 1)

    # vocab = codes appearing in train or test (the codes a downstream user might estimate)
    vocab = set()
    for codes in train_pc.values(): vocab |= codes
    for codes in test_pc.values():  vocab |= codes
    code_index = {c: j for j, c in enumerate(sorted(vocab))}
    inv_code = {j: c for c, j in code_index.items()}
    pi_test = _prevalence(test_pc, code_index)
    pi_train = _prevalence(train_pc, code_index)
    strata, resolvable = _strata(pi_test, floor)
    n_sub = int((~resolvable).sum())
    print(f"[epi] {args.dataset}: n_train_pt={len(train_pc)} n_test_pt={n_test} "
          f"vocab={len(vocab)} test_floor={floor:.2e}  "
          f"strata: common={int(strata['common'].sum())} mid={int(strata['mid'].sum())} "
          f"rare={int(strata['rare'].sum())}  EXCLUDED(sub-floor incl. test-absent)={n_sub}",
          flush=True)

    # representative codes for the panel: nearest TEST-prevalence to the 90/50/10th pct of
    # resolvable codes (deterministic).
    res_idx = np.where(resolvable)[0]
    panel_idx = []
    if res_idx.size:
        for q in (90, 50, 10):
            tgt = np.percentile(pi_test[res_idx], q)
            panel_idx.append(int(res_idx[np.argmin(np.abs(pi_test[res_idx] - tgt))]))

    rows, mean_syn = {}, {}
    base = Path(args.results_dir) / args.dataset
    for m in args.methods:
        per_seed, syn_vecs = [], []
        for s in args.seeds:
            cell = _cell_synth(base, args.prefix, m, s)
            if cell is None or not cell.exists():
                continue
            pi_syn = _prevalence(_patient_codes(pd.read_csv(cell), sk, code_col), code_index)
            syn_vecs.append(pi_syn)
            mv = estimation_metrics(pi_test, pi_syn, strata, resolvable)
            mv["rel_err_all_TRAINtarget"] = float(np.mean(
                np.abs(np.clip(pi_syn[resolvable], EPS, None) - np.clip(pi_train[resolvable], EPS, None))
                / np.clip(pi_train[resolvable], EPS, None)))
            mv["seed"] = s
            per_seed.append(mv)
        if not per_seed:
            print(f"[epi] {m:<14} (no cells found)", flush=True); continue
        agg = {k: (float(np.mean([d[k] for d in per_seed])),
                   float(np.std([d[k] for d in per_seed])))
               for k in per_seed[0] if k != "seed"}
        rows[m] = {"n_seeds": len(per_seed), "mean_std": agg, "per_seed": per_seed}
        mean_syn[m] = np.mean(syn_vecs, axis=0)
        print(f"[epi] {m:<14} (n={len(per_seed)})  "
              f"rel_err[common/mid/rare]={agg['rel_err_common'][0]:.2f}/"
              f"{agg['rel_err_mid'][0]:.2f}/{agg['rel_err_rare'][0]:.2f}  "
              f"fold_all={agg['fold_err_all'][0]:.2f}  "
              f"screen_relerr={agg['screen_mult_relerr'][0]:.2f}  "
              f"mass_ratio={agg['mass_ratio'][0]:.2f}", flush=True)

    # headline: how much LOWER is calibrated's TEST rel-err vs vanilla, per stratum
    headline = {}
    if "vanilla" in rows and "calibrated" in rows:
        for st in ("common", "mid", "rare", "all"):
            v = rows["vanilla"]["mean_std"][f"rel_err_{st}"][0]
            c = rows["calibrated"]["mean_std"][f"rel_err_{st}"][0]
            headline[f"rel_err_{st}_vanilla_over_calibrated"] = float(v / c) if c > 0 else None
        print(f"[epi] HEADLINE rel-err vanilla/calibrated: "
              + "  ".join(f"{st}={headline[f'rel_err_{st}_vanilla_over_calibrated']:.1f}x"
                          for st in ("common", "mid", "rare", "all")
                          if headline.get(f'rel_err_{st}_vanilla_over_calibrated')), flush=True)

    # panel: estimated vs true prevalence for representative codes
    panel = []
    for j in panel_idx:
        entry = {"code": inv_code[j], "pi_test": float(pi_test[j]), "pi_train": float(pi_train[j]),
                 "est": {m: float(mean_syn[m][j]) for m in mean_syn}}
        panel.append(entry)
        ests = "  ".join(f"{m}={entry['est'][m]:.4f}({entry['est'][m]/max(pi_test[j],EPS):.1f}x)"
                         for m in mean_syn)
        print(f"[epi] panel code={entry['code']:<8} true_test={pi_test[j]:.4f}  {ests}", flush=True)

    out = args.out or str(REPO / f"paper2/figures/downstream_prevalence_{args.dataset}_{args.prefix}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"dataset": args.dataset, "n_train_pt": len(train_pc), "n_test_pt": n_test,
                   "test_floor": floor, "vocab": len(vocab), "n_excluded_subfloor": n_sub,
                   "strata_sizes": {k: int(v.sum()) for k, v in strata.items()},
                   "headline": headline, "panel": panel, "rows": rows}, f, indent=2)
    print(f"[epi] wrote {out}", flush=True)
    print("[epi] VALUE claim: calibrated recovers the held-out TEST prevalence; vanilla is "
          "wrong by ~mass_ratio× (over-emission). Lower rel_err / fold_err / screen_relerr = better.",
          flush=True)


if __name__ == "__main__":
    main()
