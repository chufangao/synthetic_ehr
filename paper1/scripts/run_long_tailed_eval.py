"""Long-tailed ICD9 ablation: re-evaluate without retraining.

For each (model, variant) and each cutoff `pct`, restrict both real and synth
explosion rows to the rarest ICD9 codes covering the bottom `pct`% of all real
visit-code occurrences, then run the full EHR metric set. Writes one row per
(model, variant, pct) to results/eval/long_tailed_metrics.csv.

Run from the minimal_tabular_baseline/ directory:
    conda run -n seq python paper/scripts/run_long_tailed_eval.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from eval import eval_ehr                      # noqa: E402
from run_benchmark import load_dataset         # noqa: E402

DATASET     = "mimic"
LABEL_COL   = "EXPIRE_FLAG"
DATA_DIR    = REPO / "data"
RESULTS_DIR = REPO / "results"
OUT_CSV     = REPO / "results" / "eval" / "long_tailed_metrics.csv"

MODELS = [
    ("promptehr", "baseline"),
    ("halo",      "baseline"),
    ("seqsyntab", "ar_mh_boost_contrastive"),
    ("seqsyntab", "ar_mh_fm"),
]
PERCENTILES = [75, 82.5, 90, 95, 97.5, 99]


def _load_existing(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _save_row(path, row):
    """Idempotent on (model, variant, pct): drop+append, write back."""
    existing = _load_existing(path)
    key = ("model", "variant", "icd_bottom_pct")
    if not existing.empty and all(k in existing.columns for k in key):
        mask = ~(
            (existing["model"] == row["model"])
            & (existing["variant"] == row["variant"])
            & (existing["icd_bottom_pct"].astype(float) == float(row["icd_bottom_pct"]))
        )
        existing = existing[mask]
    out = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    out.to_csv(path, index=False)


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real_df, num_cols, cat_cols, multi_cols, seq_key, seq_idx = load_dataset(DATASET, DATA_DIR)
    print(f"[load] {DATASET}: {len(real_df)} rows, multi_cols={multi_cols}, seq_key={seq_key}")

    for model, variant in MODELS:
        synth_path = RESULTS_DIR / model / DATASET / variant / "synth.csv"
        if not synth_path.exists():
            print(f"[skip] {model}/{variant}: missing {synth_path}")
            continue
        syn_df = pd.read_csv(synth_path)
        print(f"[run]  {model}/{variant}: synth rows={len(syn_df)}")

        for pct in PERCENTILES:
            t0 = time.time()
            metrics = eval_ehr(
                real_df, syn_df, multi_cols, seq_key, seq_idx,
                label_col=LABEL_COL, device=device, smoke=False,
                icd_bottom_pct=pct,
            )
            elapsed = time.time() - t0
            row = {"model": model, "variant": variant, "dataset": DATASET, **metrics,
                   "elapsed_sec": elapsed}
            _save_row(OUT_CSV, row)
            print(f"  pct={pct:5.1f}  codes_kept={metrics.get('n_unique_codes_kept'):>4}  "
                  f"NNAAR={metrics.get('nnaar'):.3f}  MLE_diff={metrics.get('MLE_Difference'):+.3f}  "
                  f"MIA_F1={metrics.get('MIA_F1'):.3f}  Prev_R={metrics.get('Prevalence_Pearson'):.3f}  "
                  f"({elapsed:.1f}s)")

    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
