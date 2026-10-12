"""Review response: one table per dataset joining every score for every cell.

Sources (all post hoc, nothing recomputed here):
  results/eval/<model>/<ds>/<variant>/metrics.json       paper eval (eval_lib)
  results/eval/<model>/<ds>/<variant>/disc_metrics.json  balanced discriminator (disc_rerun.py)
  results/<model>/<ds>/<variant>/resample_meta.json       selection diagnostics (resample_baseline.py)
  results/analysis/joint_<ds>.csv                         co-occurrence metrics (joint_metrics.py)
  results/analysis/tail_mass_<ds>.csv                     per-stratum mass ratios (tail_mass.py)

Writes results/analysis/response_<ds>_cells.csv (one row per cell) and
results/analysis/response_<ds>.csv (mean and sd over seeds per model x variant),
and prints a compact view. Usage: python response_summary.py --dataset mimic
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).parents[1]
R = PAPER / "results"

EVAL_KEYS = {"Prevalence_Pearson": "pearson", "Prevalence_R2": "r2", "Prevalence_Jaccard": "pj",
             "TSTR_Difference": "tstr_gap_acc", "Privacy_Discriminator_Accuracy": "disc_legacy_acc",
             "nnaar": "nnaar", "MIA_F1": "mia_f1", "n_syn_subjects": "n_syn"}
DISC_KEYS = ["disc_lstm_acc", "disc_lstm_bacc", "disc_lstm_auroc", "disc_lstm_f1",
             "disc_lr_bacc", "disc_lr_auroc", "disc_rf_bacc", "disc_rf_auroc",
             "tstr_real_auroc", "tstr_syn_auroc", "tstr_gap_auroc", "tstr_gap_bacc"]
META_KEYS = ["P", "ess", "ess_frac", "unique_delivered", "dup_fraction", "max_share",
             "draws_consumed", "acceptance_rate", "n_zero_support", "unreachable_target_mass",
             "final_pj_w", "pj_pool", "pj_delivered", "codes_per_patient", "deleted_fraction",
             "sweeps", "final_max_abs_logratio"]
JOINT_KEYS = ["phi_corr", "phi_abs_syn", "phi_mae", "logor_mae", "logor_abs_syn", "pba_mae", "cooc_corr"]
TAIL_STRATA = ["bot5", "bot25", "bot50", "mid25_75", "top25", "full"]


def seed_of(v):
    m = re.search(r"__s(\d+)$", v); return int(m.group(1)) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args(argv)
    ds = args.dataset
    rows = {}
    for mdir in sorted(p for p in R.iterdir() if p.is_dir() and p.name not in ("eval", "analysis", "logs", "tables")):
        if args.models and mdir.name not in args.models:
            continue
        ddir = mdir / ds
        if not ddir.is_dir():
            continue
        for vdir in sorted(p for p in ddir.iterdir() if p.is_dir() and (p / "synth.csv").exists()):
            key = (mdir.name, vdir.name)
            row = {"model": mdir.name, "variant": vdir.name,
                   "variant_base": re.sub(r"__s\d+$", "", vdir.name), "seed": seed_of(vdir.name)}
            mp = R / "eval" / mdir.name / ds / vdir.name / "metrics.json"
            pp = R / "eval" / mdir.name / ds / vdir.name / "prev_metrics.json"
            if mp.exists():
                m = json.load(open(mp)); row.update({v: m.get(k) for k, v in EVAL_KEYS.items()}); row["eval_source"] = "full"
            elif pp.exists():   # marginal-only pass (prevalence_only.py)
                m = json.load(open(pp)); row.update({v: m.get(k) for k, v in EVAL_KEYS.items() if k in m}); row["eval_source"] = "prevalence_only"
                row["cpt"] = m.get("codes_per_patient"); row["uniq_rate"] = m.get("unique_patient_rate")
            dp = R / "eval" / mdir.name / ds / vdir.name / "disc_metrics.json"
            if dp.exists():
                d = json.load(open(dp)); row.update({k: d.get(k) for k in DISC_KEYS})
            rp = vdir / "resample_meta.json"
            if rp.exists():
                r = json.load(open(rp)); row.update({k: r.get(k) for k in META_KEYS})
            st = vdir / "status.json"
            if st.exists():
                row["n_patients"] = json.load(open(st)).get("n_patients")
            rows[key] = row
    df = pd.DataFrame(list(rows.values()))

    jp = R / "analysis" / f"joint_{ds}.csv"
    if jp.exists():
        j = pd.read_csv(jp); j = j[j.reference == "test"][["model", "variant"] + JOINT_KEYS]
        df = df.merge(j, on=["model", "variant"], how="left")
    tp = R / "analysis" / f"tail_mass_{ds}.csv"
    if tp.exists():
        t = pd.read_csv(tp)
        if "mass_ratio" in t.columns:
            piv = t.pivot_table(index=["model", "variant"], columns="stratum", values="mass_ratio").reset_index()
            piv.columns = ["model", "variant"] + [f"mass_{c}" for c in piv.columns[2:]]
            df = df.merge(piv, on=["model", "variant"], how="left")

    out_cells = R / "analysis" / f"response_{ds}_cells.csv"
    df.to_csv(out_cells, index=False)
    num = [c for c in df.columns if c not in ("model", "variant", "variant_base", "seed") and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(["model", "variant_base"])[num]
    agg = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_sd")).join(g.size().rename("n_seeds"))
    out_agg = R / "analysis" / f"response_{ds}.csv"
    agg.reset_index().to_csv(out_agg, index=False)
    show = [c for c in ["n_seeds", "pj_mean", "pearson_mean", "r2_mean", "mass_bot50_mean", "disc_legacy_acc_mean",
                        "disc_lstm_bacc_mean", "disc_lstm_auroc_mean", "disc_lr_bacc_mean", "phi_corr_mean",
                        "logor_mae_mean", "pba_mae_mean", "tstr_gap_auroc_mean", "nnaar_mean",
                        "ess_frac_mean", "unique_delivered_mean", "draws_consumed_mean"] if c in agg.columns]
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(agg[show].round(3).to_string())
    print(f"\nwrote {out_cells} ({len(df)} cells) and {out_agg}")


if __name__ == "__main__":
    main()
