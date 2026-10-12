"""Convert generator output dicts to the real-CSV schema under paper2_old/results/.

All five PyHealth generators' `generate()` return
`[{"patient_id": str, "visits": [[code, ...], ...]}, ...]`. This module emits
`<out_dir>/synth.csv` with the columns the vendored eval_lib consumes
(SUBJECT_ID, visit_number, ICD9_CODE, EXPIRE_FLAG -- ICD9_CODE is the
stringified per-visit code list, matching data/{dataset}/{dataset}.csv), plus
`config.json` / `status.json` so eval_lib.discover_runs picks the run up
unmodified.

The LBL_DEATH pseudo-code is stripped from the visits and folded back into
EXPIRE_FLAG (patient-level: 1 iff the token appears anywhere in the patient).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from data_to_pyhealth import LBL_DEATH


def synth_dicts_to_df(synth: List[Dict], code_col: str = "ICD9_CODE",
                      label_col: str = "EXPIRE_FLAG") -> pd.DataFrame:
    """Generator output dicts -> real-CSV-schema DataFrame.

    Patients whose visits are all empty after stripping LBL_DEATH are kept as a
    single empty visit row (so n_syn_subjects reflects what the model emitted;
    eval's explode drops empty visits downstream).
    """
    rows = []
    for rec in synth:
        pid = rec["patient_id"]
        visits = rec.get("visits") or []
        died = 0
        cleaned = []
        for v in visits:
            codes = [c for c in v if c != LBL_DEATH]
            if len(codes) != len(v):
                died = 1
            if codes:
                cleaned.append(codes)
        if not cleaned:
            cleaned = [[]]
        for j, codes in enumerate(cleaned, start=1):
            rows.append({
                "SUBJECT_ID": pid,
                "visit_number": float(j),
                code_col: str(sorted(codes)),
                label_col: died,
            })
    return pd.DataFrame(rows, columns=["SUBJECT_ID", "visit_number", code_col, label_col])


def write_run(out_dir, synth: List[Dict], config: Dict,
              code_col: str = "ICD9_CODE", label_col: str = "EXPIRE_FLAG",
              elapsed_sec: float = None) -> Path:
    """Write synth.csv + config.json + status.json for one run cell."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = synth_dicts_to_df(synth, code_col=code_col, label_col=label_col)
    df.to_csv(out_dir / "synth.csv", index=False)
    cfg = dict(config)
    cfg.setdefault("multicat_cols", [code_col])
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    status = {"status": "success", "n_patients": int(df["SUBJECT_ID"].nunique()),
              "n_rows": int(len(df))}
    if elapsed_sec is not None:
        status["elapsed_sec"] = float(elapsed_sec)
    with open(out_dir / "status.json", "w") as f:
        json.dump(status, f, indent=2)
    return out_dir / "synth.csv"
