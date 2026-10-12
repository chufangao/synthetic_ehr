"""Shared loaders for the 2026-10 review-response scripts (resample_baseline,
joint_metrics, disc_rerun). Pure pandas/numpy; no torch, no PyHealth.

Patient code sets include the LBL_DEATH pseudo-code (the paper calibrates the
label like any other code), re-derived from EXPIRE_FLAG for synthetic cells
because synth_to_csv strips it from the visits.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_to_pyhealth import (LBL_DEATH, _parse_multicat, ehr_patient_split,
                              load_dataset)

PAPER_ROOT = Path(__file__).parents[1]
DEFAULT_DATA = Path(__file__).parents[2] / "data"
DEFAULT_RESULTS = PAPER_ROOT / "results"
DEFAULT_EVAL_OUT = PAPER_ROOT / "results" / "eval"
LABEL_COL = "EXPIRE_FLAG"


def load_real_sets(dataset, data_dir=DEFAULT_DATA, with_label=True):
    """Return (train_sets, test_sets, code_col): {patient_id: set(codes)}."""
    df, _, _, multi_cols, seq_key, seq_idx = load_dataset(dataset, data_dir)
    code_col = multi_cols[0]
    train_ids, test_ids = ehr_patient_split(dataset, df, seq_key)
    df["_pid"] = df[seq_key].astype(str)
    has_label = with_label and LABEL_COL in df.columns
    sets = {}
    for pid, sub in df.groupby("_pid", sort=False):
        bag = set()
        for codes in sub[code_col]:
            bag.update(str(c) for c in (codes or []))
        if has_label and pd.to_numeric(sub[LABEL_COL], errors="coerce").fillna(0).max() > 0:
            bag.add(LBL_DEATH)
        if bag:
            sets[pid] = bag
    tr = {p: sets[p] for p in map(str, train_ids) if p in sets}
    te = {p: sets[p] for p in map(str, test_ids) if p in sets}
    return tr, te, code_col


def load_synth_records(synth_csv, code_col="ICD9_CODE", with_label=True):
    """synth.csv -> [{"patient_id", "visits": [[code,...],...]}], with LBL_DEATH
    re-inserted at the head of the first visit when EXPIRE_FLAG == 1 (the
    inverse of synth_to_csv.synth_dicts_to_df). Empty patients are kept with
    visits == []."""
    df = pd.read_csv(synth_csv)
    df["SUBJECT_ID"] = df["SUBJECT_ID"].astype(str)
    df[code_col] = df[code_col].map(_parse_multicat)
    has_label = with_label and LABEL_COL in df.columns
    recs = []
    for pid, sub in df.groupby("SUBJECT_ID", sort=False):
        sub = sub.sort_values("visit_number")
        visits = [[str(c) for c in v] for v in sub[code_col] if len(v)]
        died = int(pd.to_numeric(sub[LABEL_COL], errors="coerce").fillna(0).max() > 0) if has_label else 0
        if died:
            if visits:
                visits[0] = [LBL_DEATH] + visits[0]
            else:
                visits = [[LBL_DEATH]]
        recs.append({"patient_id": pid, "visits": visits})
    return recs


def record_sets(records):
    return [set(c for v in r["visits"] for c in v) for r in records]


def discover_cells(results_dir, dataset, models=None, variants=None):
    """Yield (model, variant_dir, cell_path) for successful runs of one dataset."""
    results_dir = Path(results_dir)
    for mdir in sorted(p for p in results_dir.iterdir() if p.is_dir() and p.name != "eval"):
        if models and mdir.name not in models:
            continue
        ddir = mdir / dataset
        if not ddir.is_dir():
            continue
        for vdir in sorted(p for p in ddir.iterdir() if p.is_dir()):
            if variants and vdir.name not in variants:
                continue
            if not (vdir / "synth.csv").exists() or not (vdir / "config.json").exists():
                continue
            st = vdir / "status.json"
            if st.exists():
                try:
                    if json.load(open(st)).get("status") != "success":
                        continue
                except Exception:
                    continue
            yield mdir.name, vdir.name, vdir


def seed_of(variant_dir):
    import re
    m = re.search(r"__s(\d+)$", variant_dir)
    return int(m.group(1)) if m else None
