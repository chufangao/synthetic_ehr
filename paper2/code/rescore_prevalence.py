"""One-off (2026-09-09): rescore Prevalence_{Pearson,R2,RMSE,Jaccard} in every
results/eval/<model>/<dataset>/<variant>/metrics*.json against the HELD-OUT
test patients, as the paper states, instead of the training split that the
vendored eval used until today.

Safety: for every file the training-referenced values are recomputed first
and must reproduce the stored numbers (|diff| <= --tol), which proves this
script walks the same explode/split/count path as eval_lib.eval_ehr. Only
then are the main keys overwritten; the old values are kept as *_train keys
and `prevalence_reference` is set to "test". Nothing else in the JSON changes.
Finally the aggregate CSV is rebuilt from disk. No GPU, minutes.

Usage: python rescore_prevalence.py [--write] [--tol 1e-6]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_lib as EL  # noqa: E402

PAPER_ROOT = Path(__file__).resolve().parent.parent
PREV_KEYS = ["Prevalence_R2", "Prevalence_Pearson", "Prevalence_RMSE",
             "Prevalence_Jaccard"]
PCTS = [1, 5, 10, 25]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=PAPER_ROOT / "results")
    p.add_argument("--data-dir", type=Path, default=PAPER_ROOT.parent / "data")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--write", action="store_true",
                   help="overwrite metrics*.json and rebuild the aggregate")
    args = p.parse_args(argv)
    eval_out = args.results_dir / "eval"

    real_cache = {}      # ds -> (real_long, code_col, seq_key, seq_idx, tr_ids, te_ids)
    keep_cache = {}      # (ds, pct) -> set of codes
    n_files = n_ok = n_missing = 0
    mismatches = []
    changes = []

    for model, ds, var, synth_path, config in EL.discover_runs(args.results_dir):
        out_dir = eval_out / model / ds / var
        if not (out_dir / "metrics.json").exists():
            n_missing += 1
            continue
        if ds not in real_cache:
            real_df, num_cols, cat_cols, multi_cols, seq_key, seq_idx = EL.load_dataset(ds, args.data_dir)
            code_col = multi_cols[0]
            label = EL.PER_DATASET_LABEL.get(ds, "EXPIRE_FLAG")
            has_label = label in real_df.columns
            real_long = EL._explode_multicat_for_ehr(real_df, code_col, seq_key, seq_idx,
                                                     label if has_label else None)
            tr_ids, te_ids = EL.ehr_patient_split(ds, real_df, seq_key, args.data_dir)
            real_cache[ds] = (real_long, code_col, seq_key, seq_idx,
                              set(map(str, tr_ids)), set(map(str, te_ids)),
                              label if has_label else None)
            print(f"[{ds}] real rows={len(real_long)} train={len(tr_ids)} test={len(te_ids)}")
        real_long, code_col, seq_key, seq_idx, tr_ids, te_ids, label = real_cache[ds]
        syn_df = pd.read_csv(synth_path)
        syn_long = EL._explode_multicat_for_ehr(syn_df, code_col, seq_key, seq_idx, label)

        for pct in [None] + PCTS:
            fname = "metrics.json" if pct is None else f"metrics_bot{pct}.json"
            f = out_dir / fname
            if not f.exists():
                continue
            m = json.load(open(f))
            rl, sl = real_long, syn_long
            if pct is not None:
                if (ds, pct) not in keep_cache:
                    keep_cache[(ds, pct)] = EL._bottom_pct_codes(real_long, code_col, pct)
                keep = keep_cache[(ds, pct)]
                rl = rl[rl[code_col].isin(keep)]
                sl = sl[sl[code_col].isin(keep)]
            train_ehr = rl[rl[seq_key].isin(tr_ids)]
            test_ehr = rl[rl[seq_key].isin(te_ids)]
            # If this file was already rescored, the stored train values live
            # under *_train; compare against those instead.
            stored = {k: m.get(f"{k}_train", m.get(k)) for k in PREV_KEYS}
            got_train = EL.compute_prevalence_metrics(train_ehr, sl, seq_key, code_col)
            got_test = EL.compute_prevalence_metrics(test_ehr, sl, seq_key, code_col)
            n_files += 1
            bad = {k: (stored[k], got_train[k]) for k in PREV_KEYS
                   if stored[k] is None or abs(float(stored[k]) - got_train[k]) > args.tol}
            if bad:
                mismatches.append((str(f.relative_to(eval_out)), bad))
                continue
            n_ok += 1
            changes.append(dict(model=model, dataset=ds, variant=var, pct=pct,
                                pearson_train=got_train["Prevalence_Pearson"],
                                pearson_test=got_test["Prevalence_Pearson"],
                                r2_train=got_train["Prevalence_R2"],
                                r2_test=got_test["Prevalence_R2"]))
            if args.write:
                for k in PREV_KEYS:
                    m[f"{k}_train"] = got_train[k]
                    m[k] = got_test[k]
                m["prevalence_reference"] = "test"
                with open(f, "w") as fh:
                    json.dump(m, fh, indent=2, default=str)

    print(f"\nfiles checked={n_files} reproduced={n_ok} mismatches={len(mismatches)} "
          f"runs without eval={n_missing}")
    for f, bad in mismatches[:20]:
        print("  MISMATCH", f, bad)
    ch = pd.DataFrame(changes)
    if not ch.empty:
        summ = ch[ch.pct.isna()].copy()
        summ["d_pearson"] = summ.pearson_test - summ.pearson_train
        print("\nfull-vocab cells: Pearson train -> test (mean over seeds per model/dataset/variant_base)")
        summ["vb"] = summ.variant.str.replace(r"__s\d+$", "", regex=True)
        g = summ.groupby(["dataset", "model", "vb"])[["pearson_train", "pearson_test", "r2_train", "r2_test"]].mean()
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(g.round(3))
        out_csv = PAPER_ROOT / "results" / "analysis" / "prevalence_rescore_2026-09-09.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        ch.to_csv(out_csv, index=False)
        print(f"\nper-file before/after written to {out_csv}")
    if mismatches:
        print("\nABORT: not every file reproduced; nothing was written."
              if not args.write else "\nWARNING: mismatching files were left untouched.")
        return 1
    if args.write:
        EL._write_aggregate(eval_out, results_dir=args.results_dir)
        print("aggregate rebuilt")
    else:
        print("\ndry run: pass --write to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
