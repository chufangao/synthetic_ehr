"""Feed the prepared EHR datasets (data/{mimic,eicu,mimic_iv}) to PyHealth generators.

Reimplements the small loader/split pieces of src/run_benchmark.py
(`load_dataset`, `ehr_patient_split`, `_parse_multicat`, the split constants)
so nothing under paper2_old/ imports from src/ at runtime, and adds the
PyHealth-side conversion:

  * `build_nested_samples`   -- per-visit code lists for HALO / GPT-2 / PromptEHR
                                (input_schema {"visits": "nested_sequence"})
  * `build_bag_samples`      -- flat patient bag-of-codes for MedGAN / CorGAN
                                (input_schema {"visits": "multi_hot"})

Both injections carry the mortality label as a pseudo-code token `LBL_DEATH`
(prepended to the FIRST visit so it survives stream truncation) so all five
unconditional generators emit labels for TSTR. The token is masked out of the
calibration target in calib_hooks.build_calibration_target.

The patient-level train/test split is byte-identical to src/run_benchmark's
`ehr_patient_split` (sorted unique ids, sklearn train_test_split, seed 42,
1000 held-out test patients) and is verified against the frozen
data/{name}/{train,test}_patient_ids.txt files at load time.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------
# Split protocol constants (mirrors src/run_benchmark.py)
# --------------------------------------------------------------------------
EHR_TEST_PATIENTS = {"mimic": 1000, "eicu": 1000, "mimic_iv": 1000}
EHR_SPLIT_SEED = 42
SEED_DIR_SEP = "__s"

# Pseudo-code token injected for the mortality label (masked out of the
# calibration target and stripped back to EXPIRE_FLAG by synth_to_csv).
LBL_DEATH = "LBL_DEATH"

DEFAULT_DATA_DIR = Path(__file__).parents[2] / "data"


def _parse_multicat(x):
    if isinstance(x, list):
        return x
    if isinstance(x, float) and pd.isna(x):
        return []
    if x == "" or x is None:
        return []
    return ast.literal_eval(x)


def load_dataset(name, data_root):
    """Load a unified dataset copy and return long-form pieces.

    Returns: (df, num_cols, cat_cols, multicat_cols, sequence_key, sequence_index)
    -- same contract as src/run_benchmark.load_dataset for the tabsyn-family
    EHR datasets used in this paper.
    """
    data_root = Path(data_root)
    folder = data_root / name

    with open(folder / "metadata_v2.json") as f:
        j = json.load(f)
    meta = j["tables"][name] if "tables" in j else j
    cols_meta = meta["columns"]
    seq_key = meta.get("sequence_key")
    seq_idx = meta.get("sequence_index")

    num_cols, cat_cols, multicat_cols = [], [], []
    for col, spec in cols_meta.items():
        st = spec["sdtype"]
        if st == "numerical":
            num_cols.append(col)
        elif st == "categorical":
            cat_cols.append(col)
        elif st == "multi-categorical":
            multicat_cols.append(col)
    for r in (seq_key, seq_idx):
        num_cols = [c for c in num_cols if c != r]
        cat_cols = [c for c in cat_cols if c != r]

    df = pd.read_csv(folder / f"{name}.csv")
    declared = set(cols_meta) | {seq_key, seq_idx}
    df = df[[c for c in df.columns if c in declared]].copy()

    for c in multicat_cols:
        df[c] = df[c].map(_parse_multicat)

    df = df.sort_values([seq_key, seq_idx]).reset_index(drop=True)
    return df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx


def ehr_patient_split(name, df, seq_key, data_dir=None):
    """Deterministic patient-level train/test split (seed 42, 1000 test).

    Identical to src/run_benchmark.ehr_patient_split. `data_dir` is accepted
    for signature parity with the vendored eval_lib but never written to --
    the frozen split files under data/ are read-only for this paper.
    Returns (train_ids, test_ids) as numpy arrays of str.
    """
    if name not in EHR_TEST_PATIENTS:
        raise KeyError(f"{name!r} is not a configured EHR dataset")
    n_test = EHR_TEST_PATIENTS[name]
    subjects = np.sort(df[seq_key].astype(str).unique())
    if len(subjects) <= n_test:
        raise ValueError(
            f"{name}: only {len(subjects)} patients, cannot hold out {n_test}")
    train_ids, test_ids = train_test_split(
        subjects, test_size=n_test, random_state=EHR_SPLIT_SEED)
    return train_ids, test_ids


def verify_frozen_split(name, data_dir, train_ids, test_ids):
    """Assert the derived split matches the frozen id files under data/{name}/."""
    folder = Path(data_dir) / name
    for fname, ids in (("train_patient_ids.txt", train_ids),
                       ("test_patient_ids.txt", test_ids)):
        f = folder / fname
        if not f.exists():
            continue
        frozen = sorted(l for l in f.read_text().splitlines() if l.strip())
        if frozen != sorted(map(str, ids)):
            raise RuntimeError(
                f"{name}: derived split does not match frozen {fname} "
                f"({len(frozen)} frozen vs {len(ids)} derived ids)")


# --------------------------------------------------------------------------
# PyHealth sample construction
# --------------------------------------------------------------------------
def _patient_frames(df, seq_key, seq_idx, keep_ids=None):
    """Yield (patient_id_str, per-patient frame sorted by visit index)."""
    df = df.copy()
    df["_pid"] = df[seq_key].astype(str)
    if keep_ids is not None:
        keep = set(map(str, keep_ids))
        df = df[df["_pid"].isin(keep)]
    for pid, sub in df.groupby("_pid", sort=True):
        yield pid, sub.sort_values(seq_idx)


def _patient_label(sub, label_col) -> int:
    if label_col is None or label_col not in sub.columns:
        return 0
    v = pd.to_numeric(sub[label_col], errors="coerce").fillna(0)
    return int(v.max() > 0)


def build_nested_samples(df, seq_key, seq_idx, code_col, label_col,
                         keep_ids=None, inject_label=True) -> List[Dict]:
    """[{"patient_id", "visits": [[code,...], ...]}] for nested_sequence models.

    Visits are per-visit sorted code lists; a positive mortality label adds the
    LBL_DEATH pseudo-code at the head of the FIRST visit (so it survives
    truncation of long token streams).
    """
    samples = []
    for pid, sub in _patient_frames(df, seq_key, seq_idx, keep_ids):
        visits = []
        for _, row in sub.iterrows():
            codes = sorted({str(c) for c in (row[code_col] or [])})
            if codes:
                visits.append(codes)
        if not visits:
            continue
        if inject_label and _patient_label(sub, label_col):
            visits[0] = [LBL_DEATH] + visits[0]
        samples.append({"patient_id": pid, "visits": visits})
    return samples


def build_bag_samples(df, seq_key, seq_idx, code_col, label_col,
                      keep_ids=None, inject_label=True) -> List[Dict]:
    """[{"patient_id", "visits": [code,...]}] flat union bags for multi_hot models.

    Following the MedGAN/CorGAN reference preprocessing, each patient is the
    union of codes across all their visits; the mortality label is the
    LBL_DEATH pseudo-code in the bag.
    """
    samples = []
    for pid, sub in _patient_frames(df, seq_key, seq_idx, keep_ids):
        bag = set()
        for _, row in sub.iterrows():
            bag.update(str(c) for c in (row[code_col] or []))
        if not bag:
            continue
        codes = sorted(bag)
        if inject_label and _patient_label(sub, label_col):
            codes = [LBL_DEATH] + codes
        samples.append({"patient_id": pid, "visits": codes})
    return samples


def val_split_ids(train_ids, val_frac=0.05, seed=EHR_SPLIT_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Carve a deterministic validation subset out of the TRAIN patients
    (test patients stay fully held out). Returns (fit_ids, val_ids)."""
    ids = np.sort(np.asarray(list(map(str, train_ids))))
    fit_ids, val_ids = train_test_split(ids, test_size=val_frac, random_state=seed)
    return fit_ids, val_ids


def make_sample_dataset(samples, schema: str):
    """Wrap raw samples in a fitted in-memory PyHealth SampleDataset.

    `schema` is "nested_sequence" (HALO/GPT2/PromptEHR) or "multi_hot"
    (MedGAN/CorGAN). Vocabulary order is deterministic because `samples` are
    ordered by patient id and each visit's codes are sorted.
    """
    from pyhealth.datasets import create_sample_dataset  # lazy: heavy import
    return create_sample_dataset(
        samples=samples,
        input_schema={"visits": schema},
        output_schema={},
    )


def load_for_training(dataset: str, family: str, data_dir=DEFAULT_DATA_DIR,
                      val_frac: float = 0.05):
    """One-stop loader for a (dataset, model-family) cell.

    family: "nested" (HALO/GPT2/PromptEHR) or "bag" (MedGAN/CorGAN).

    Returns dict with: real df pieces, (train_ids, test_ids), fitted train/val
    SampleDatasets, and the raw train samples (for pi* computation).
    """
    df, num_cols, cat_cols, multi_cols, seq_key, seq_idx = load_dataset(dataset, data_dir)
    code_col = multi_cols[0]
    label_col = "EXPIRE_FLAG" if "EXPIRE_FLAG" in df.columns else None
    train_ids, test_ids = ehr_patient_split(dataset, df, seq_key)
    verify_frozen_split(dataset, data_dir, train_ids, test_ids)
    fit_ids, val_ids = val_split_ids(train_ids, val_frac=val_frac)

    build = build_nested_samples if family == "nested" else build_bag_samples
    schema = "nested_sequence" if family == "nested" else "multi_hot"
    # Vocabulary must cover ALL train patients (fit+val), so fit processors on
    # the full train sample list and reuse them for the val subset.
    train_samples = build(df, seq_key, seq_idx, code_col, label_col, keep_ids=train_ids)
    fit_keep, val_keep = set(fit_ids), set(val_ids)
    fit_samples = [s for s in train_samples if s["patient_id"] in fit_keep]
    val_samples = [s for s in train_samples if s["patient_id"] in val_keep]

    from pyhealth.datasets import create_sample_dataset  # lazy: heavy import
    train_sds = create_sample_dataset(
        samples=train_samples, input_schema={"visits": schema}, output_schema={})
    fit_sds = create_sample_dataset(
        samples=fit_samples, input_schema={"visits": schema}, output_schema={},
        input_processors=train_sds.input_processors,
        output_processors=train_sds.output_processors)
    val_sds = create_sample_dataset(
        samples=val_samples, input_schema={"visits": schema}, output_schema={},
        input_processors=train_sds.input_processors,
        output_processors=train_sds.output_processors)

    return {
        "df": df, "seq_key": seq_key, "seq_idx": seq_idx,
        "code_col": code_col, "label_col": label_col,
        "train_ids": train_ids, "test_ids": test_ids,
        "train_samples": train_samples,
        "train_sds": train_sds, "fit_sds": fit_sds, "val_sds": val_sds,
    }


def patient_prevalence_from_samples(samples: List[Dict], code_list: List[str]) -> np.ndarray:
    """Patient-level prevalence over `code_list` from raw samples (nested or bag)."""
    idx = {c: i for i, c in enumerate(code_list)}
    pi = np.zeros(len(code_list), dtype=np.float64)
    n = 0
    for s in samples:
        visits = s["visits"]
        if visits and isinstance(visits[0], list):
            bag = {c for v in visits for c in v}
        else:
            bag = set(visits)
        for c in bag:
            j = idx.get(c)
            if j is not None:
                pi[j] += 1.0
        n += 1
    if n:
        pi /= n
    return pi.astype(np.float32)
