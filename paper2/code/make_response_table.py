"""LaTeX table body for the author response, from results/analysis/response_<ds>.csv
(written by response_summary.py). One row per (generator, decoding); selection
baselines keep their largest pool. Prints the tabular rows and writes
response/tables/response_<ds>.tex. Usage: python make_response_table.py --dataset mimic
"""
from __future__ import annotations
import argparse, re
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).parents[1]
MODEL_LABEL = {"halo": "HALO", "gpt2": "GPT-2", "promptehr": "PromptEHR", "medgan": "MedGAN", "corgan": "CorGAN"}
ORDER = ["halo", "gpt2", "promptehr", "corgan", "medgan"]
ROWS = [  # (variant_base regex, label)
    (r"^vanilla$", "reference"),
    (r"^calib$", "calibrated"),
    (r"^vanilla_bern$", "Bernoulli decoding, no bias"),
    (r"^imp_p6000$", "importance resampling, pool 6k"),
    (r"^imp_p(\d+)$", "importance resampling, pool {p}k"),
    (r"^rej_p(\d+)$", "rejection sampling, pool {p}k"),
]


def fmt(v, nd=3, pm=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.{nd}f}"
    if pm is not None and not np.isnan(pm) and pm > 0:
        s += f"\\,{{\\scriptsize$\\pm${pm:.{nd}f}}}"
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args(argv)
    df = pd.read_csv(PAPER / "results" / "analysis" / f"response_{args.dataset}.csv")
    lines = []
    for model in ORDER:
        dm = df[df.model == model]
        if dm.empty:
            continue
        first = True
        for pat, label in ROWS:
            cand = dm[dm.variant_base.str.match(pat)]
            if cand.empty:
                continue
            # largest pool for selection rows
            if "(\\d+)" in pat:
                cand = cand.assign(pool=cand.variant_base.str.extract(pat)[0].astype(int)).sort_values("pool")
                r = cand.iloc[-1]; label_ = label.format(p=int(r.pool) // 1000)
                if label_ == "importance resampling, pool 6k":
                    continue
            else:
                r = cand.iloc[0]; label_ = label
            g = lambda k: r.get(k, np.nan)
            draws = g("draws_consumed_mean")
            draws_s = "--" if np.isnan(draws) else (f"{draws/1000:.0f}k" if draws < 1e6 else f"{draws/1e6:.1f}M")
            if label_ == "calibrated" or label_.startswith("calibrated"):
                n_cal = {"mimic": 2000, "mimic_iv": 2000, "eicu": 4000}[args.dataset]
                draws_s = f"{(5*n_cal+6000)/1000:.0f}k"
            elif label_ == "reference" or label_.startswith("reference") or label_.startswith("Bernoulli"):
                draws_s = "6k"
            ess = g("ess_mean")
            ess_s = "--" if np.isnan(ess) else (f"{ess:.1f}" if ess < 10 else f"{ess:.0f}")
            uniq = g("unique_delivered_mean")
            uniq_s = "6000" if label_ in ("reference", "calibrated", "Bernoulli decoding, no bias") else ("--" if np.isnan(uniq) else f"{uniq:.0f}")
            cells = [fmt(g("pj_mean"), 3, g("pj_sd")), fmt(g("mass_bot50_mean"), 2),
                     fmt(g("disc_lstm_bacc_mean"), 3, g("disc_lstm_bacc_sd")),
                     fmt(g("phi_corr_mean"), 3), fmt(g("logor_mae_mean"), 2), ess_s, uniq_s, draws_s]
            lines.append(f"{MODEL_LABEL[model] if first else ''} & {label_} & " + " & ".join(cells) + r" \\")
            first = False
        lines.append(r"\addlinespace")
    if lines and lines[-1] == r"\addlinespace":
        lines.pop()           # booktabs: no \addlinespace directly before \bottomrule
    body = "\n".join(lines)
    out = PAPER / "response" / "tables"; out.mkdir(parents=True, exist_ok=True)
    (out / f"response_{args.dataset}.tex").write_text(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
