"""Marginal metrics only, for every cell without a metrics.json: prevalence
Pearson / R2 / RMSE / Jaccard against the held-out TEST patients (the paper's
reference since 2026-09-09) and against the TRAIN patients (*_train keys),
plus codes per patient and the unique-patient rate. Same functions as
eval_lib (compute_prevalence_metrics on the exploded long frames), seconds
per cell, CPU only. Writes results/eval/<model>/<ds>/<variant>/prev_metrics.json;
response_summary.py falls back to it when metrics.json is absent.

Usage: python prevalence_only.py --dataset mimic_iv [--models ..] [--variants ..] [--force]
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import pandas as pd

import eval_lib as EL
from response_common import DEFAULT_DATA, DEFAULT_EVAL_OUT, DEFAULT_RESULTS, discover_cells


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    ap.add_argument("--exclude", nargs="*", default=["_pool"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    real_df, _, _, multi_cols, seq_key, seq_idx = EL.load_dataset(args.dataset, args.data_dir)
    code_col = multi_cols[0]
    real_long = EL._explode_multicat_for_ehr(real_df, code_col, seq_key, seq_idx, None)
    tr_ids, te_ids = EL.ehr_patient_split(args.dataset, real_df, seq_key, args.data_dir)
    tr_ids, te_ids = set(map(str, tr_ids)), set(map(str, te_ids))
    train_ehr = real_long[real_long[seq_key].isin(tr_ids)].reset_index(drop=True)
    test_ehr = real_long[real_long[seq_key].isin(te_ids)].reset_index(drop=True)
    print(f"[real] {train_ehr[seq_key].nunique()} train / {test_ehr[seq_key].nunique()} test ({time.time()-t0:.0f}s)")

    n = 0
    for model, vdir, path in discover_cells(args.results_dir, args.dataset, args.models, args.variants):
        if any(x in vdir for x in (args.exclude or [])):
            continue
        out_dir = args.eval_out / model / args.dataset / vdir
        if (out_dir / "metrics.json").exists() or ((out_dir / "prev_metrics.json").exists() and not args.force):
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        syn_df = pd.read_csv(path / "synth.csv")
        syn = EL._explode_multicat_for_ehr(syn_df, code_col, seq_key, seq_idx, None)
        res = EL.compute_prevalence_metrics(test_ehr, syn, seq_key, code_col)
        res.update({f"{k}_train": v for k, v in EL.compute_prevalence_metrics(train_ehr, syn, seq_key, code_col).items()})
        res["prevalence_reference"] = "test"
        res["n_syn_subjects"] = int(syn_df["SUBJECT_ID"].nunique())
        bags = syn.groupby(seq_key)[code_col].apply(lambda s: frozenset(s))
        res["codes_per_patient"] = float(bags.map(len).mean()) if len(bags) else 0.0
        res["unique_patient_rate"] = float(bags.nunique() / len(bags)) if len(bags) else 0.0
        json.dump(res, open(out_dir / "prev_metrics.json", "w"), indent=1)
        n += 1
        print(f"[{model}/{vdir}] PJ={res['Prevalence_Jaccard']:.3f} pearson={res['Prevalence_Pearson']:.3f} "
              f"R2={res['Prevalence_R2']:.3f} cpt={res['codes_per_patient']:.1f} uniq={res['unique_patient_rate']:.2f}")
    print(f"wrote {n} prev_metrics.json files in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
