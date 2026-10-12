"""VENDORED from src/eval.py (frozen 2026-08-23) for the ML4H paper2_old benchmark.
Do not import src/ from here; loader/split helpers come from the local data_to_pyhealth.

Compare original vs. synthetic data for every successful run under results/.

Walks results/{model}/{dataset}/{variant}/synth.csv and runs one of two flows:
  - EHR flow (NNAAR, MIA, MLE, discriminator privacy, prevalence) when the
    dataset has multi-categorical columns (mimic).
  - Sequential flow (sdmetrics Shape/Trend on aggregated per-sequence features
    and LSTMClassifierEfficacy) for everything else.

Adapted from reference/tabsyn_seq_contra/tabsyn/eval_test.ipynb cells 4, 9, 13.
The notebook's MIMIC raw ETL (cell 11) is replaced by run_benchmark's shared
ehr_patient_split(): a deterministic patient-level split holding out 1000 test
patients (paper §3.2), identical to the split the generators are trained on.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import scipy.signal
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn import metrics as skmetrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from data_to_pyhealth import (  # noqa: E402
    EHR_TEST_PATIENTS, SEED_DIR_SEP, _parse_multicat, ehr_patient_split,
    load_dataset)

warnings.filterwarnings("ignore", category=scipy.stats.NearConstantInputWarning, module="sdmetrics")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


DEFAULT_DATA_DIR    = Path(__file__).parents[2] / "data"
DEFAULT_RESULTS_DIR = Path(__file__).parents[1] / "results"
DEFAULT_IMAGES_DIR  = Path(__file__).parents[1] / "images"
DEFAULT_EVAL_OUT    = Path(__file__).parents[1] / "results" / "eval"

SEED = 4

LSTM_PARAMS_DEFAULT = {"embed_dim": 16, "hidden_dim": 16, "batch_size": 128, "epochs": 3}
LSTM_PARAMS_SMOKE   = {"embed_dim": 8,  "hidden_dim": 8,  "batch_size": 128, "epochs": 1}
LSTM_BATCH_SIZE_CPU = 32

NNAAR_SAMPLE_SIZE        = 500
NNAAR_SAMPLE_SIZE_SMOKE  = 50

# EHR train/test split. The real split is patient-level and shared with
# run_benchmark via ehr_patient_split() (paper §3.2: 1000 held-out test
# patients). EHR_FALLBACK_TEST_FRACTION is used only when eval_ehr is called
# without an explicit split — e.g. the synthetic-data unit tests.
EHR_FALLBACK_TEST_FRACTION = 0.2
MIMIC_SPLIT_SEED           = 42

# Per-dataset binary label for EHR-flow utility metrics (MLE / discriminator).
# Datasets absent from this map fall back to args.label_col. None = no label
# available; label-dependent metrics are skipped, NNAAR/MIA/Prevalence still run.
PER_DATASET_LABEL = {
    "mimic":             "EXPIRE_FLAG",
    "eicu":              "EXPIRE_FLAG",
    "mimic_iv":          "EXPIRE_FLAG",
    "synthea_covid_10k": None,
}


# ============================ feature aggregation =============================
# (cell 4 of the notebook)


def _spectrogram_mean_coeff(signal, fs=1.0, bins=3):
    if bins > len(signal) // 2 + 1:
        bins = max(1, len(signal) // 2 + 1)
    if bins < 2:
        return {"names": ["0Hz"], "values": np.array([float(np.mean(signal**2))])}
    _, _, sxx = scipy.signal.spectrogram(signal, fs, nperseg=bins * 2 - 2)
    return {"names": [f"{i}Hz" for i in range(sxx.shape[0])], "values": sxx.mean(1)}


def _vectorized_mean_time_diff(df, sequence_key, sequence_index, col):
    """Per (sequence_key, col) group, mean of consecutive diffs of sorted sequence_index.

    Equivalent to per-group mean(diff(sort(values))) with size-1 groups → 0,
    but avoids the per-group Python lambda. Returns a Series with a (key, col)
    MultiIndex suitable for unstack.
    """
    sub = df[[sequence_key, col, sequence_index]].sort_values([sequence_key, col, sequence_index])
    diff = sub.groupby([sequence_key, col])[sequence_index].diff()
    # Mean over each group skips the leading NaN; size-1 groups have only NaN
    # → mean = NaN → fillna(0) gives 0 for size-1 groups.
    return diff.groupby([sub[sequence_key], sub[col]]).mean().fillna(0)


def _vectorized_slopes(df, sequence_key, col):
    """Per-sequence_key linear-fit slope of `col` vs row-position-within-group.

    Equivalent to df.groupby(sequence_key)[col].apply(
        lambda x: np.polyfit(np.arange(len(x)), x.values, 1)[0] if len(x) >= 2 else 0.0)
    via the closed-form slope = sum((x-x_mean)*(t-t_mean)) / (n*var(t)).

    Critical: the original uses each group's CURRENT dataframe row order (no sort
    by sequence_index). Use cumcount() to materialize the within-group position
    against `df` as-is — never pre-sort `df` here.
    """
    g_keys = df[sequence_key]
    t = df.groupby(sequence_key).cumcount().to_numpy().astype(np.float64)
    x = df[col].to_numpy().astype(np.float64)
    work = pd.DataFrame({"__x": x, "__t": t, "__xt": x * t, "__t2": t * t})
    agg = work.groupby(g_keys.values).agg(
        n=("__x", "size"), sum_x=("__x", "sum"),
        sum_xt=("__xt", "sum"), sum_t2=("__t2", "sum"),
    )
    n_arr = agg["n"].to_numpy().astype(np.float64)
    sum_x = agg["sum_x"].to_numpy()
    sum_xt = agg["sum_xt"].to_numpy()
    sum_t2 = agg["sum_t2"].to_numpy()
    x_mean = sum_x / n_arr
    t_mean = (n_arr - 1.0) / 2.0
    numerator = sum_xt - n_arr * x_mean * t_mean
    denominator = sum_t2 - n_arr * t_mean * t_mean
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(
            n_arr >= 2,
            numerator / np.where(denominator != 0, denominator, 1.0),
            0.0,
        )
    return pd.Series(slope, index=agg.index, name=f"{col}_slope")


def calculate_features(df, cat_cols, num_cols, sequence_key, sequence_index, fillna=True, cat_unique=None):
    """Aggregate per-sequence features from a long-form sequential df.

    For each categorical col: presence-of-value (bool) + mean-time-diff per value.
    For each numerical col:    mean, std, slope per sequence_key.
    Plus sequence length.
    """
    df = df[df.isna().sum(axis=1) == 0].copy()
    df[sequence_index] = df[sequence_index].astype(float)
    df[sequence_key] = df[sequence_key].astype(str)
    cat_unique = dict(cat_unique) if cat_unique else {}
    all_features = []

    for col in cat_cols:
        if col not in cat_unique:
            cat_unique[col] = sorted(df[col].astype(str).unique().tolist())
        df[col] = df[col].astype(str)

        col_counts = pd.crosstab(df[sequence_key], df[col]) > 0
        col_counts.columns = [f"{col}_{c}_count" for c in col_counts.columns]
        avg_diffs = _vectorized_mean_time_diff(df, sequence_key, sequence_index, col)
        average_indexs = avg_diffs.unstack(level=col, fill_value=0)
        average_indexs.columns = [f"{col}_{c}_mean_idx" for c in average_indexs.columns]

        for u in cat_unique[col]:
            if f"{col}_{u}_count" not in col_counts:
                col_counts[f"{col}_{u}_count"] = False
            if f"{col}_{u}_mean_idx" not in average_indexs:
                average_indexs[f"{col}_{u}_mean_idx"] = 0
        col_counts = col_counts[[f"{col}_{u}_count" for u in cat_unique[col]]]
        average_indexs = average_indexs[[f"{col}_{u}_mean_idx" for u in cat_unique[col]]]

        all_features.append(col_counts.astype(int))
        all_features.append(average_indexs)

    for col in num_cols:
        if col == sequence_index:
            continue
        col_means  = df.groupby(sequence_key)[col].mean().rename(f"{col}_mean")
        col_stds   = df.groupby(sequence_key)[col].std().rename(f"{col}_std")
        col_slopes = _vectorized_slopes(df, sequence_key, col)
        all_features.append(col_means)
        all_features.append(col_stds)
        all_features.append(col_slopes)

    length_features = df.groupby(sequence_key).size().rename("length")
    all_features.append(length_features)

    final_features = pd.DataFrame(index=df[sequence_key].unique())
    for feat in all_features:
        final_features = final_features.join(feat, how="left")

    seq_features_metadata = {
        "sequence_key": sequence_key,
        "columns": {c: {"sdtype": "numerical", "computer_representation": "Float"}
                    for c in final_features.columns},
    }
    if fillna:
        final_features = final_features.fillna(0)
    return final_features, seq_features_metadata, cat_unique


def get_quality_report(real_features, gen_features, seq_features_metadata):
    from sdmetrics.reports.single_table import QualityReport
    qr = QualityReport()
    qr.generate(real_features, gen_features, seq_features_metadata, verbose=False)
    shapes = qr.get_details(property_name="Column Shapes")
    trends = qr.get_details(property_name="Column Pair Trends")
    return shapes, trends


def _bootstrapped_mean_std(x, n_bootstraps=200):
    x = np.asarray(x)
    if len(x) == 0:
        return 0.0, 0.0
    samples = np.random.choice(x, size=(n_bootstraps, len(x)), replace=True)
    means = samples.mean(axis=1)
    return float(means.mean()), float(means.std())


# ============================ EHR LSTM primitives =============================
# (cell 9 of the notebook, ported to use --device)


def process_patient_data_for_lstm(df, subject_col, visit_col, code_col, label_col, code_to_idx):
    """Returns list of (multi_hot_tensor [seq_len, vocab], label) tuples.

    Vectorized: per patient, allocate one (seq_len, vocab) tensor and scatter all
    code indices via advanced indexing instead of stacking per-visit tensors.
    """
    vocab_size = len(code_to_idx) + 1
    df = df[[subject_col, visit_col, code_col, label_col]].copy()
    df[code_col] = df[code_col].map(code_to_idx)
    df = df[df[code_col].notna()]
    df[code_col] = df[code_col].astype(int)

    patients = []
    for _, group in df.groupby(subject_col, sort=False):
        if len(group) == 0:
            continue
        label = group[label_col].max()
        group = group.sort_values(visit_col)
        visit_codes, visit_ranks = pd.factorize(group[visit_col].values, sort=True)
        codes = group[code_col].values
        seq_len = len(visit_ranks)
        multi_hot = torch.zeros(seq_len, vocab_size)
        multi_hot[visit_codes, codes] = 1.0
        patients.append((multi_hot, float(label)))
    return patients


def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
    labels = torch.tensor(labels, dtype=torch.float32)
    return padded, lengths, labels


class EHRDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]


class EHR_LSTM_Classifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.embedding = nn.Linear(vocab_size, embed_dim)
        self.lstm = nn.LSTM(input_size=embed_dim, hidden_size=hidden_dim,
                            num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        x = self.embedding(x)
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        return torch.sigmoid(self.fc(h_n[-1])).squeeze(-1)


def train_lstm_model(train_ehr, test_ehr, subject_col, visit_col, code_col, label_col,
                     embed_dim=16, hidden_dim=16, batch_size=128, epochs=3,
                     device="cuda", num_workers=0, seed=SEED, verbose=False):
    """Train binary LSTM classifier; return (model, test_accuracy)."""
    torch.manual_seed(seed)
    all_codes = set(train_ehr[code_col].unique()) | set(test_ehr[code_col].unique())
    code_to_idx = {code: i for i, code in enumerate(all_codes, start=1)}

    train_data = process_patient_data_for_lstm(train_ehr, subject_col, visit_col, code_col, label_col, code_to_idx)
    test_data  = process_patient_data_for_lstm(test_ehr,  subject_col, visit_col, code_col, label_col, code_to_idx)

    # A degenerate generator can emit synthetic data with no codes at all
    # (empty multi-hot cells) → 0 patients. Treat that as 0 accuracy instead of
    # crashing the DataLoader's RandomSampler on an empty dataset.
    if not train_data or not test_data:
        return None, 0.0

    pin = (device == "cuda")
    train_dl = torch.utils.data.DataLoader(
        EHRDataset(train_data), batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, pin_memory=pin, num_workers=num_workers,
        persistent_workers=(num_workers > 0))
    test_dl = torch.utils.data.DataLoader(
        EHRDataset(test_data), batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, pin_memory=pin, num_workers=num_workers,
        persistent_workers=(num_workers > 0))

    model = EHR_LSTM_Classifier(len(code_to_idx) + 1, embed_dim, hidden_dim).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_x, batch_lens, batch_y in train_dl:
            batch_x = batch_x.to(device, non_blocking=pin)
            batch_y = batch_y.to(device, non_blocking=pin)
            optimizer.zero_grad()
            preds = model(batch_x, batch_lens)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if verbose:
            print(f"  epoch {epoch+1}/{epochs} loss={total_loss/max(1,len(train_dl)):.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_x, batch_lens, batch_y in test_dl:
            batch_x = batch_x.to(device, non_blocking=pin)
            preds = model(batch_x, batch_lens).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())
    if not all_labels:
        return model, 0.0
    bin_preds = [1 if p >= 0.5 else 0 for p in all_preds]
    return model, float(skmetrics.accuracy_score(all_labels, bin_preds))


def aggregate_patient_visits(df, subject_col, code_col, label_col, code_to_idx):
    Xs, ys = [], []
    for _, group in df.groupby(subject_col):
        codes = group[code_col].dropna().unique()
        v = np.zeros(len(code_to_idx) + 1)
        for c in codes:
            if c in code_to_idx:
                v[code_to_idx[c]] = 1
        Xs.append(v)
        ys.append(group[label_col].max())
    return np.array(Xs), np.array(ys)


def train_sklearn_model(train_ehr, test_ehr, subject_col, visit_col, code_col, label_col,
                        model="rf", **_):
    all_codes = set(train_ehr[code_col].unique()) | set(test_ehr[code_col].unique())
    code_to_idx = {c: i for i, c in enumerate(all_codes, start=1)}
    X_tr, y_tr = aggregate_patient_visits(train_ehr, subject_col, code_col, label_col, code_to_idx)
    X_te, y_te = aggregate_patient_visits(test_ehr,  subject_col, code_col, label_col, code_to_idx)
    if model == "rf":
        clf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    else:
        raise NotImplementedError(model)
    clf.fit(X_tr, y_tr)
    return clf, float(skmetrics.accuracy_score(y_te, clf.predict(X_te)))


# ============================ privacy primitives ==============================


def _swar_popcount_uint64(x):
    """Element-wise popcount on a uint64 ndarray; returns uint8 of the same shape.

    Standard 5-step SWAR. Allocation-free on the input (computes via temporaries).
    Sum across an axis on the uint8 result auto-promotes to a wider dtype in numpy,
    so no overflow when reducing over (max_visits, n_words).
    """
    m1  = np.uint64(0x5555555555555555)
    m2  = np.uint64(0x3333333333333333)
    m4  = np.uint64(0x0f0f0f0f0f0f0f0f)
    h01 = np.uint64(0x0101010101010101)
    one = np.uint64(1)
    two = np.uint64(2)
    four = np.uint64(4)
    fifty_six = np.uint64(56)
    x = x - ((x >> one) & m1)
    x = (x & m2) + ((x >> two) & m2)
    x = (x + (x >> four)) & m4
    return ((x * h01) >> fifty_six).astype(np.uint8)


def _build_code_to_idx(*dfs, code_col):
    """Stable code->index map over the union of code values across the given dfs."""
    seen = set()
    for d in dfs:
        seen.update(d[code_col].astype(str).unique().tolist())
    return {c: i for i, c in enumerate(sorted(seen))}


def _pack_visits(df, subject_col, visit_col, code_col, code_to_idx, max_visits, n_words):
    """Pack patients' visit-code-sets into a uint64 bitmask tensor.

    Patient ordering: sorted unique subject_id (pandas groupby default sort=True).
    Visit ordering: dense_rank ascending on visit_col within each patient.

    Returns:
      pack: uint64 (n_patients, max_visits, n_words), bit (w*64+b) of visit v of
            patient p set iff that code appears in that (p, v).
      lens: int32 (n_patients,), actual visit count per patient.
      pop:  int32 (n_patients, max_visits), popcount per visit (0 for padding).
    """
    code_col_str = df[code_col].astype(str)
    code_idx_arr = code_col_str.map(code_to_idx).to_numpy()
    keep = ~pd.isna(code_idx_arr)
    df = df.loc[keep].copy()
    df["__code_idx"] = code_idx_arr[keep].astype(np.int64)

    subjects_in_order = sorted(df[subject_col].astype(str).unique().tolist())
    subj_to_idx = {s: i for i, s in enumerate(subjects_in_order)}
    n_patients = len(subjects_in_order)

    df["__subj_str"] = df[subject_col].astype(str)
    df["__patient_idx"] = df["__subj_str"].map(subj_to_idx).astype(np.int64)
    df["__visit_rank"] = (
        df.groupby("__subj_str")[visit_col].rank(method="dense").astype(np.int64) - 1
    )

    pack = np.zeros((max(n_patients, 1), max_visits, n_words), dtype=np.uint64)
    lens = np.zeros(max(n_patients, 1), dtype=np.int32)

    if n_patients == 0 or len(df) == 0:
        pop = np.zeros((max(n_patients, 1), max_visits), dtype=np.int32)
        return pack[:n_patients], lens[:n_patients], pop[:n_patients]

    p_idx = df["__patient_idx"].to_numpy()
    v_idx = df["__visit_rank"].to_numpy()
    c_idx = df["__code_idx"].to_numpy()
    valid = v_idx < max_visits
    p_idx, v_idx, c_idx = p_idx[valid], v_idx[valid], c_idx[valid]

    word = (c_idx // 64).astype(np.int64)
    bit  = (c_idx %  64).astype(np.uint64)
    bit_value = (np.uint64(1) << bit)
    np.bitwise_or.at(pack, (p_idx, v_idx, word), bit_value)

    lens_series = df.groupby("__patient_idx")["__visit_rank"].max() + 1
    lens[lens_series.index.to_numpy().astype(np.int64)] = lens_series.to_numpy().astype(np.int32)

    pop_per_word = _swar_popcount_uint64(pack)
    pop = pop_per_word.sum(axis=2).astype(np.int32)
    return pack, lens, pop


def _compute_max_visits(*dfs, subject_col, visit_col):
    """Max number of distinct visit_col values across all patients in the given dfs."""
    best = 0
    for d in dfs:
        if len(d) == 0:
            continue
        per_pat = d.groupby(subject_col)[visit_col].nunique()
        if len(per_pat):
            best = max(best, int(per_pat.max()))
    return max(best, 1)


def _gpu_nn_enabled():
    """Decide whether to route _pairwise_min_hamming through the GPU path."""
    import os
    sel = os.environ.get("EVAL_NN_DEVICE", "auto").lower()
    if sel == "cpu":
        return False
    if sel == "cuda":
        return True
    return torch.cuda.is_available()


def _torch_popcount_int64(x):
    """SWAR popcount on an int64 torch tensor; returns int64 same shape, [0,64] per element."""
    m1  = 0x5555555555555555
    m2  = 0x3333333333333333
    m4  = 0x0f0f0f0f0f0f0f0f
    h01 = 0x0101010101010101
    x = x - ((x >> 1) & m1)
    x = (x & m2) + ((x >> 2) & m2)
    x = (x + (x >> 4)) & m4
    return (x * h01) >> 56


def _pairwise_min_hamming_gpu(q_pack, q_lens, r_pack, r_lens, q_chunk=32, r_chunk=2048):
    """GPU equivalent of _pairwise_min_hamming. Bit-exact same int64 output.

    Vendored memory fix (2026-08-23): the original implementation shipped the
    ENTIRE reference pack to the GPU up front; at MIMIC-IV scale (130k train
    patients x 169 max visits x 143 uint64 words ~ 25 GB) that plus the XOR
    block OOMs a 48 GB card. The reference pack now stays in host memory and
    streams to the GPU chunk-by-chunk (each chunk transferred once), and the
    chunk sizes adapt to the packed width so intermediates stay bounded. The
    min over the same distance set is unchanged -> output is bit-identical."""
    Q, R = q_pack.shape[0], r_pack.shape[0]
    if Q == 0 or R == 0:
        return np.zeros(Q, dtype=np.int64)
    device = torch.device("cuda")
    # uint64 -> int64 view is bit-identical; bitwise ops & SWAR ignore signedness.
    q_flat = np.ascontiguousarray(q_pack).reshape(Q, -1).view(np.int64)
    r_flat = np.ascontiguousarray(r_pack).reshape(R, -1).view(np.int64)
    F = q_flat.shape[1]
    # Keep q_chunk*r_chunk*F around <=1.5e8 int64 (~1.2 GB per intermediate;
    # the SWAR popcount materializes a few of them).
    budget = int(1.5e8)
    r_chunk = max(64, min(r_chunk, budget // max(F * q_chunk, 1)))
    q_chunk = max(4, min(q_chunk, budget // max(F * r_chunk, 1)))
    qt  = torch.from_numpy(q_flat).to(device)
    qlt = torch.from_numpy(np.ascontiguousarray(q_lens).astype(np.int64)).to(device)
    rl_flat = np.ascontiguousarray(r_lens).astype(np.int64)
    INTMAX = torch.iinfo(torch.int64).max
    out = torch.full((Q,), INTMAX, dtype=torch.int64, device=device)
    for rs in range(0, R, r_chunk):
        re = min(rs + r_chunk, R)
        rb  = torch.from_numpy(r_flat[rs:re]).to(device)          # (rc, F)
        rlb = torch.from_numpy(rl_flat[rs:re]).to(device)
        for qs in range(0, Q, q_chunk):
            qe = min(qs + q_chunk, Q)
            xor = qt[qs:qe].unsqueeze(1) ^ rb.unsqueeze(0)        # (qc, rc, F)
            d = _torch_popcount_int64(xor).sum(dim=2)             # (qc, rc) int64
            d = d + (qlt[qs:qe].unsqueeze(1) != rlb.unsqueeze(0)).to(torch.int64)
            out[qs:qe] = torch.minimum(out[qs:qe], d.min(dim=1).values)
        del rb, rlb
    return out.cpu().numpy()


def _pairwise_min_hamming_cpu(q_pack, q_lens, r_pack, r_lens, q_chunk=8, r_chunk=2048):
    Q, R = q_pack.shape[0], r_pack.shape[0]
    if Q == 0 or R == 0:
        return np.zeros(Q, dtype=np.int64)
    out = np.full(Q, np.iinfo(np.int64).max, dtype=np.int64)
    for qs in range(0, Q, q_chunk):
        qe = min(qs + q_chunk, Q)
        qp = q_pack[qs:qe]
        ql = q_lens[qs:qe]
        chunk_min = np.full(qe - qs, np.iinfo(np.int64).max, dtype=np.int64)
        for rs in range(0, R, r_chunk):
            re = min(rs + r_chunk, R)
            xor = np.bitwise_xor(qp[:, None, :, :], r_pack[None, rs:re, :, :])
            d = _swar_popcount_uint64(xor).sum(axis=(2, 3)).astype(np.int64)
            d += (ql[:, None] != r_lens[None, rs:re]).astype(np.int64)
            block_min = d.min(axis=1)
            chunk_min = np.minimum(chunk_min, block_min)
        out[qs:qe] = chunk_min
    return out


def _pairwise_min_hamming(q_pack, q_lens, r_pack, r_lens, q_chunk=8, r_chunk=2048):
    """For each query, return the min hamming distance to any ref.

    Distance definition:
      symmetric-difference summed over min(q_len, r_len) shared visits
      + total code-count over leftover visits on the longer side
      + 1 if q_len != r_len.

    The padding rows on the shorter side are all-zeros; XOR with the longer
    side's bits returns the longer's bits, whose popcount equals that visit's
    code count. So summing popcount(XOR) over all max_visits positions
    reproduces shared-diff + leftover-counts in one pass; the +1 length-mismatch
    penalty is added separately.

    Dispatches to a GPU implementation when CUDA is available (override with
    EVAL_NN_DEVICE=cpu|cuda). The two paths are bit-exact.
    """
    if _gpu_nn_enabled():
        return _pairwise_min_hamming_gpu(q_pack, q_lens, r_pack, r_lens)
    return _pairwise_min_hamming_cpu(q_pack, q_lens, r_pack, r_lens, q_chunk, r_chunk)


def _build_ehr_packs(train_ehr, test_ehr, syn_ehr, subject_col, visit_col, code_col):
    """Pack train/test/syn into shared uint64 bitmask tensors.

    A single global code_to_idx and max_visits are derived across the union, so
    the three packed tensors share dimensions and can be compared bitwise.
    """
    code_to_idx = _build_code_to_idx(train_ehr, test_ehr, syn_ehr, code_col=code_col)
    max_visits  = _compute_max_visits(train_ehr, test_ehr, syn_ehr,
                                      subject_col=subject_col, visit_col=visit_col)
    n_words = max(1, (len(code_to_idx) + 63) // 64)
    pack_args = dict(subject_col=subject_col, visit_col=visit_col, code_col=code_col,
                     code_to_idx=code_to_idx, max_visits=max_visits, n_words=n_words)
    return {
        "train": _pack_visits(train_ehr, **pack_args),
        "test":  _pack_visits(test_ehr,  **pack_args),
        "syn":   _pack_visits(syn_ehr,   **pack_args),
        "n_codes": len(code_to_idx),
        "max_visits": max_visits,
        "n_words": n_words,
    }


def calc_nnaar(train_ehr, test_ehr, syn_ehr, subject_col, visit_col, code_col, label_col,
               sample_size=500, verbose=False, packs=None):
    print(f"  NNAAR (sample_size={sample_size})")
    if packs is None:
        packs = _build_ehr_packs(train_ehr, test_ehr, syn_ehr, subject_col, visit_col, code_col)
    tr_pack, tr_lens, _ = packs["train"]
    te_pack, te_lens, _ = packs["test"]
    sy_pack, sy_lens, _ = packs["syn"]

    n = min(sample_size, len(tr_pack), len(te_pack), len(sy_pack))
    if n < 2:
        return {"nnaar": 0.0, "aa_es": 0.0, "aa_ts": 0.0}
    rng = np.random.default_rng(SEED)
    tr_idx = rng.choice(len(tr_pack), n, replace=False)
    te_idx = rng.choice(len(te_pack), n, replace=False)
    sy_idx = rng.choice(len(sy_pack), n, replace=False)

    # The reference NNAAR formulation includes self-set NN distances p ∈ ref;
    # Hamming(p, p) = 0 → that NN distance is always 0 → the > comparison reduces
    # to (cross-set NN > 0). Skip the three self-vs-self distance computations.
    d_te_to_syn   = _pairwise_min_hamming(te_pack[te_idx], te_lens[te_idx], sy_pack, sy_lens)
    d_sy_to_test  = _pairwise_min_hamming(sy_pack[sy_idx], sy_lens[sy_idx], te_pack, te_lens)
    d_tr_to_syn   = _pairwise_min_hamming(tr_pack[tr_idx], tr_lens[tr_idx], sy_pack, sy_lens)
    d_sy_to_train = _pairwise_min_hamming(sy_pack[sy_idx], sy_lens[sy_idx], tr_pack, tr_lens)

    val1 = int((d_te_to_syn   > 0).sum())
    val2 = int((d_sy_to_test  > 0).sum())
    val3 = int((d_tr_to_syn   > 0).sum())
    val4 = int((d_sy_to_train > 0).sum())

    aa_es = 0.5 * (val1 / n + val2 / n)
    aa_ts = 0.5 * (val3 / n + val4 / n)
    return {"nnaar": float(aa_es - aa_ts), "aa_es": float(aa_es), "aa_ts": float(aa_ts)}


def calc_membership_inference(train_ehr, test_ehr, syn_ehr, subject_col, visit_col, code_col, label_col,
                              num_attack_samples=500, verbose=False, packs=None):
    print(f"  MIA (n_attack={num_attack_samples})")
    if packs is None:
        packs = _build_ehr_packs(train_ehr, test_ehr, syn_ehr, subject_col, visit_col, code_col)
    tr_pack, tr_lens, _ = packs["train"]
    te_pack, te_lens, _ = packs["test"]
    sy_pack, sy_lens, _ = packs["syn"]

    n_half = min(len(tr_pack), len(te_pack), num_attack_samples) // 2
    if n_half < 1:
        return {"MIA_F1": 0.0, "MIA_Precision": 0.0, "MIA_Recall": 0.0, "MIA_Accuracy": 0.0}
    rng = np.random.default_rng(SEED)
    pos_idx = rng.choice(len(tr_pack), n_half, replace=False)
    neg_idx = rng.choice(len(te_pack), n_half, replace=False)
    attack_pack = np.concatenate([tr_pack[pos_idx], te_pack[neg_idx]], axis=0)
    attack_lens = np.concatenate([tr_lens[pos_idx], te_lens[neg_idx]], axis=0)
    labels = [1] * n_half + [0] * n_half

    distances = _pairwise_min_hamming(attack_pack, attack_lens, sy_pack, sy_lens)
    median = float(np.median(distances))
    preds = (distances < median).astype(int).tolist()
    return {
        "MIA_F1":        float(skmetrics.f1_score(labels, preds, zero_division=0)),
        "MIA_Precision": float(skmetrics.precision_score(labels, preds, zero_division=0)),
        "MIA_Recall":    float(skmetrics.recall_score(labels, preds, zero_division=0)),
        "MIA_Accuracy":  float(skmetrics.accuracy_score(labels, preds)),
    }


# ================== train-on-synthetic / discriminator / prevalence ==========


def compute_tstr(train_fn, train_ehr, test_ehr, syn_ehr, **kwargs):
    """Train-on-synthetic, test-on-real accuracy, against its train-on-real twin.

    Previously named ``compute_mle``. In a paper about likelihood models "MLE"
    reads as maximum likelihood estimation, which this is not: it fits a
    downstream classifier on one cohort and scores it on held-out real data. The
    legacy ``MLE_*`` keys are still emitted so that result CSVs already on disk
    and the readers built against them keep working; new consumers should read
    the ``TSTR_*`` keys.
    """
    print("  TSTR: train on real, test on real")
    _, real_acc = train_fn(copy.deepcopy(train_ehr), copy.deepcopy(test_ehr), **kwargs)
    print("  TSTR: train on synthetic, test on real")
    _, syn_acc  = train_fn(copy.deepcopy(syn_ehr),   copy.deepcopy(test_ehr), **kwargs)
    out = {
        "TSTR_TrainOnReal_Accuracy":      float(real_acc),
        "TSTR_TrainOnSynthetic_Accuracy": float(syn_acc),
        "TSTR_Difference":                float(real_acc - syn_acc),
    }
    out.update({
        "MLE_Real_Accuracy":  out["TSTR_TrainOnReal_Accuracy"],
        "MLE_Synth_Accuracy": out["TSTR_TrainOnSynthetic_Accuracy"],
        "MLE_Difference":     out["TSTR_Difference"],
    })
    return out


#: Deprecated alias kept for callers outside this file.
compute_mle = compute_tstr


def compute_discriminator_privacy(train_fn, train_ehr, test_ehr, syn_ehr,
                                  subject_col, visit_col, code_col, label_col, **kwargs):
    print("  Discriminator privacy")
    real_df = train_ehr.copy()
    syn_df  = syn_ehr.copy()
    real_df["__is_real"] = 1
    syn_df ["__is_real"] = 0
    real_df[subject_col] = real_df[subject_col].astype(str) + "_real"
    syn_df [subject_col] = syn_df [subject_col].astype(str) + "_syn"
    combined = pd.concat([real_df, syn_df], ignore_index=True)

    pids = combined[subject_col].unique()
    tr_ids, te_ids = train_test_split(pids, test_size=0.2, random_state=SEED)
    disc_tr = combined[combined[subject_col].isin(tr_ids)]
    disc_te = combined[combined[subject_col].isin(te_ids)]

    _, acc = train_fn(disc_tr, disc_te, subject_col=subject_col, visit_col=visit_col,
                      code_col=code_col, label_col="__is_real", **kwargs)
    return {
        "Privacy_Discriminator_Accuracy": float(acc),
        "Privacy_Score":                  float(1.0 - 2 * abs(0.5 - acc)),
    }


def compute_prevalence_metrics(train_ehr, syn_ehr, subject_col, code_col):
    print("  Prevalence")
    n_tr = train_ehr[subject_col].nunique()
    n_sy = syn_ehr[subject_col].nunique()
    if n_tr == 0 or n_sy == 0:
        return {"Prevalence_R2": 0.0, "Prevalence_Pearson": 0.0, "Prevalence_RMSE": 0.0,
                "Prevalence_Jaccard": 0.0}
    tr_counts = train_ehr.groupby(code_col)[subject_col].nunique()
    sy_counts = syn_ehr.groupby(code_col)[subject_col].nunique()
    df = pd.DataFrame({"real": tr_counts / n_tr, "syn": sy_counts / n_sy}).fillna(0)
    if df["real"].std() < 1e-12 or df["syn"].std() < 1e-12:
        rho = 0.0
    else:
        rho, _ = pearsonr(df["real"], df["syn"])
    # Weighted Jaccard over per-code prevalence vectors. Robust to the std-
    # collapse that drives Pearson to 0 when synth saturates (e.g. on
    # bot-{1,5,10}% strata under the Wk-4 fixed-slot encoding). Range [0,1];
    # 1 = identical prevalence per code, 0 = disjoint support.
    j_num = np.minimum(df["real"], df["syn"]).sum()
    j_den = np.maximum(df["real"], df["syn"]).sum()
    jaccard = float(j_num / j_den) if j_den > 0 else 0.0
    return {
        "Prevalence_R2":      float(skmetrics.r2_score(df["real"], df["syn"])),
        "Prevalence_Pearson": float(rho),
        "Prevalence_RMSE":    float(np.sqrt(skmetrics.mean_squared_error(df["real"], df["syn"]))),
        "Prevalence_Jaccard": jaccard,
    }


def calculate_all_metrics(train_ehr, test_ehr, syn_ehr,
                          subject_col, visit_col, code_col, label_col,
                          sample_size=500, mode="lstm", lstm_params=None,
                          metrics_subset="all"):
    out = {}
    if metrics_subset in ("all", "privacy"):
        # Pack train/test/syn once and share across NNAAR + MIA — packing is the
        # second-largest cost after the pairwise distances themselves.
        packs = _build_ehr_packs(train_ehr, test_ehr, syn_ehr, subject_col, visit_col, code_col)
        out.update(calc_nnaar(train_ehr, test_ehr, syn_ehr,
                              subject_col, visit_col, code_col, label_col,
                              sample_size=sample_size, packs=packs))
        out.update(calc_membership_inference(train_ehr, test_ehr, syn_ehr,
                                             subject_col, visit_col, code_col, label_col,
                                             num_attack_samples=sample_size, packs=packs))
    if metrics_subset in ("all", "utility"):
        if label_col is None:
            print("  MLE / discriminator: skipped (no label_col)")
        elif mode == "lstm":
            kwargs = {"subject_col": subject_col, "visit_col": visit_col,
                      "code_col": code_col, **(lstm_params or {})}
            out.update(compute_tstr(train_lstm_model, train_ehr, test_ehr, syn_ehr,
                                   label_col=label_col, **kwargs))
            out.update(compute_discriminator_privacy(train_lstm_model, train_ehr, test_ehr, syn_ehr,
                                                     label_col=label_col, **kwargs))
        else:
            kw = {"subject_col": subject_col, "visit_col": visit_col, "code_col": code_col, "model": "rf"}
            out.update(compute_tstr(train_sklearn_model, train_ehr, test_ehr, syn_ehr,
                                   label_col=label_col, **kw))
            out.update(compute_discriminator_privacy(train_sklearn_model, train_ehr, test_ehr, syn_ehr,
                                                     label_col=label_col, **kw))
        # Prevalence fidelity is scored against the HELD-OUT test patients so
        # the calibration controller (whose target is training prevalence)
        # never sees the quantity it is scored on. The training-referenced
        # values are kept under *_train keys for provenance. (Changed
        # 2026-09-09; every metrics.json on disk was rescored the same day
        # by rescore_prevalence.py, which reproduces the old *_train values
        # exactly before overwriting the main keys.)
        out.update(compute_prevalence_metrics(test_ehr, syn_ehr, subject_col, code_col))
        out.update({f"{k}_train": v for k, v in
                    compute_prevalence_metrics(train_ehr, syn_ehr, subject_col, code_col).items()})
        out["prevalence_reference"] = "test"
    return out


# ============================ per-flow orchestrators ==========================


def eval_tabular(real_df, syn_df, num_cols, cat_cols, seq_key, seq_idx):
    """Marginal sdmetrics QualityReport for tabular-model output that lacks
    seq_key/seq_idx (ddpm/tvae/tabsyn run on a sequential dataset). The synth
    is a flat sample, so we compare against the real dataset with seq_key/seq_idx
    dropped — straightforward Shape/Trend on (num + cat) columns.
    """
    real = real_df[num_cols + cat_cols].copy()
    syn  = syn_df[num_cols + cat_cols].copy()
    for c in num_cols:
        real[c] = pd.to_numeric(real[c], errors="coerce")
        syn [c] = pd.to_numeric(syn [c], errors="coerce")
    for c in cat_cols:
        real[c] = real[c].astype(str)
        syn [c] = syn [c].astype(str)
    real = real.dropna()
    syn  = syn.dropna()

    metadata = {"columns": {}}
    for c in num_cols:
        metadata["columns"][c] = {"sdtype": "numerical", "computer_representation": "Float"}
    for c in cat_cols:
        metadata["columns"][c] = {"sdtype": "categorical"}

    shapes_df, trends_df = get_quality_report(real, syn, metadata)
    shapes_mean, shapes_std = _bootstrapped_mean_std(shapes_df["Score"].dropna().values)
    trends_score = float(trends_df["Score"].dropna().mean()) if len(trends_df) else 0.0

    return {
        "flow":                     "tabular",
        "Shapes":                   float(shapes_mean),
        "Shapes_std":               float(shapes_std),
        "Trends":                   float(trends_score),
        "LSTM_Classifier_Efficacy": -1.0,
        "n_real_rows":              int(len(real)),
        "n_syn_rows":               int(len(syn)),
    }, shapes_df, trends_df


def eval_sequential(real_df, syn_df, num_cols, cat_cols, seq_key, seq_idx,
                    target_col=None, real_features_cache=None):
    """Cell 4 logic: aggregate features, scale, QualityReport, LSTMClassifierEfficacy."""
    from sdmetrics.timeseries import LSTMClassifierEfficacy

    syn_df = syn_df.copy()
    if "END" in syn_df.columns:
        syn_df = syn_df.drop(columns=["END"])
    for c in num_cols:
        syn_df[c] = pd.to_numeric(syn_df[c], errors="coerce")
    for c in cat_cols:
        syn_df[c] = syn_df[c].astype(str)
    syn_df = syn_df.dropna(subset=num_cols)

    if real_features_cache is not None:
        real_features, seq_features_metadata, cat_unique = real_features_cache
    else:
        real_features, seq_features_metadata, cat_unique = calculate_features(
            real_df, cat_cols, num_cols, seq_key, seq_idx)
    syn_features, _, _ = calculate_features(
        syn_df, cat_cols, num_cols, seq_key, seq_idx, cat_unique=cat_unique)

    common_cols = [c for c in real_features.columns if c in syn_features.columns]
    real_features = real_features[common_cols]
    syn_features = syn_features[common_cols]

    scaler = StandardScaler().fit(real_features)
    real_scaled = pd.DataFrame(scaler.transform(real_features), columns=common_cols)
    syn_scaled  = pd.DataFrame(scaler.transform(syn_features),  columns=common_cols)
    seq_features_metadata = {
        "sequence_key": seq_key,
        "columns": {c: {"sdtype": "numerical", "computer_representation": "Float"}
                    for c in common_cols},
    }

    shapes_df, trends_df = get_quality_report(real_scaled, syn_scaled, seq_features_metadata)
    shapes_mean, shapes_std = _bootstrapped_mean_std(shapes_df["Score"].dropna().values)
    trends_score = float(trends_df["Score"].dropna().mean()) if len(trends_df) else 0.0

    # LSTMClassifierEfficacy
    lstm_eff = -1.0
    try:
        target = target_col
        real_lstm = real_df.copy()
        syn_lstm  = syn_df.copy()
        # Match dtypes across real/syn — load_dataset() leaves cats as int when
        # the source CSV has int cells, but we cast syn cats to str above.
        for c in cat_cols:
            real_lstm[c] = real_lstm[c].astype(str)
            syn_lstm [c] = syn_lstm [c].astype(str)
        for c in num_cols:
            real_lstm[c] = pd.to_numeric(real_lstm[c], errors="coerce")
        meta_cols = {c: {"sdtype": "numerical"} for c in num_cols}
        meta_cols.update({c: {"sdtype": "categorical"} for c in cat_cols})
        # sdmetrics LSTMClassifierEfficacy validates every df column against
        # metadata, so seq_key/seq_idx must be declared too.
        meta_cols[seq_key] = {"sdtype": "id"}
        meta_cols[seq_idx] = {"sdtype": "numerical"}
        if target is None:
            if "num_col_1" in num_cols:
                target = "num_col_1"
                thr = real_lstm[target].mean()
                real_lstm[target] = real_lstm[target] > thr
                syn_lstm [target] = syn_lstm [target] > thr
                meta_cols[target] = {"sdtype": "categorical"}
            elif cat_cols:
                target = cat_cols[0]
        if target is not None:
            metadata = {"sequence_key": seq_key, "sequence_index": seq_idx, "columns": meta_cols}
            real_target_vals = set(real_lstm[target].unique())
            syn_target_vals  = set(syn_lstm [target].unique())
            for missing in real_target_vals - syn_target_vals:
                syn_lstm = pd.concat(
                    [syn_lstm, real_lstm[real_lstm[target] == missing].sample(n=1, replace=True)],
                    ignore_index=True)
            lstm_eff = float(LSTMClassifierEfficacy.compute(
                real_data=real_lstm, synthetic_data=syn_lstm,
                metadata=metadata, target=target))
    except Exception as e:
        print(f"    LSTMClassifierEfficacy failed: {type(e).__name__}: {e}")

    return {
        "flow":                     "sequential",
        "Shapes":                   float(shapes_mean),
        "Shapes_std":               float(shapes_std),
        "Trends":                   float(trends_score),
        "LSTM_Classifier_Efficacy": float(lstm_eff),
        "n_real_seqs":              int(real_df[seq_key].nunique()),
        "n_syn_seqs":               int(syn_df[seq_key].nunique()),
    }, shapes_df, trends_df


def _explode_multicat_for_ehr(df, multicat_col, seq_key, seq_idx, label_col):
    """Convert (subject, visit) rows with list-valued multicat cell → one row per code.
    `label_col=None` is allowed: the returned frame omits the label column, and
    label-dependent downstream metrics are skipped by `calculate_all_metrics`."""
    df = df.copy()
    df[multicat_col] = df[multicat_col].map(_parse_multicat)
    df = df[df[multicat_col].map(len) > 0]
    df = df.explode(multicat_col, ignore_index=True)
    df = df.dropna(subset=[multicat_col])
    df[multicat_col] = df[multicat_col].astype(str)
    df[seq_key] = df[seq_key].astype(str)
    cols = [seq_key, seq_idx, multicat_col]
    if label_col is not None:
        cols.append(label_col)
    return df[cols]


def _bottom_pct_codes(long_df, code_col, pct):
    """Set of the rarest `pct`% of unique codes by frequency rank.

    Equivalent to thresholding at the pct-th percentile of the count
    distribution: sort unique codes ascending by row count and keep the first
    pct% of them. Threshold is computed once on the real long-form table and
    reused to filter syn rows so the real and synth code vocabularies match.
    """
    counts = long_df[code_col].value_counts().sort_values(ascending=True)
    if len(counts) == 0:
        return set()
    n_keep = max(1, int(round(len(counts) * pct / 100)))
    return set(counts.index[:n_keep])


def eval_ehr(real_df, syn_df, multicat_cols, seq_key, seq_idx, label_col,
             device="cuda", smoke=False, sample_size=None, icd_bottom_pct=None,
             split_ids=None, metrics_subset="all"):
    """Cell 13 logic: explode → train/test split → calculate_all_metrics.
    `label_col=None` runs only the label-free metrics (NNAAR, MIA, prevalence)
    and skips MLE/discriminator utility, which require a binary label.
    `icd_bottom_pct` (in (0, 100]): restrict both real and synth long-form rows
    to the rarest codes covering the bottom pct% of real-row occurrences.
    `split_ids`: optional (train_ids, test_ids) tuple of str patient ids — the
    shared patient-level hold-out from run_benchmark.ehr_patient_split. When
    omitted, falls back to a deterministic EHR_FALLBACK_TEST_FRACTION split
    (used by the synthetic-data unit tests)."""
    if not multicat_cols:
        raise ValueError("eval_ehr requires at least one multi-categorical column")
    code_col = multicat_cols[0]
    has_label = label_col is not None and label_col in real_df.columns

    real_long = _explode_multicat_for_ehr(
        real_df, code_col, seq_key, seq_idx, label_col if has_label else None)
    syn_long  = _explode_multicat_for_ehr(
        syn_df,  code_col, seq_key, seq_idx, label_col if has_label else None)

    n_unique_codes_kept = None
    if icd_bottom_pct is not None:
        keep_codes = _bottom_pct_codes(real_long, code_col, icd_bottom_pct)
        real_long = real_long[real_long[code_col].isin(keep_codes)].reset_index(drop=True)
        syn_long  = syn_long [syn_long [code_col].isin(keep_codes)].reset_index(drop=True)
        n_unique_codes_kept = len(keep_codes)

    if has_label:
        real_long[label_col] = pd.to_numeric(real_long[label_col], errors="coerce").fillna(0).astype(int)
        syn_long [label_col] = pd.to_numeric(syn_long [label_col], errors="coerce").fillna(0).astype(int)

    # Train/test split by SUBJECT_ID. The real eval uses the shared patient-level
    # hold-out passed in via split_ids (run_benchmark.ehr_patient_split — the
    # same 1000 test patients excluded from the generators' training data).
    # Without split_ids (synthetic-data unit tests) fall back to a deterministic
    # fraction split.
    if split_ids is not None:
        tr_ids, te_ids = split_ids
        tr_ids, te_ids = set(map(str, tr_ids)), set(map(str, te_ids))
    else:
        subjects = real_long[seq_key].unique()
        tr_ids, te_ids = train_test_split(
            subjects, test_size=EHR_FALLBACK_TEST_FRACTION, random_state=MIMIC_SPLIT_SEED)
    train_ehr = real_long[real_long[seq_key].isin(tr_ids)].reset_index(drop=True)
    test_ehr  = real_long[real_long[seq_key].isin(te_ids)].reset_index(drop=True)

    if smoke:
        sample = sample_size or NNAAR_SAMPLE_SIZE_SMOKE
        lstm_params = dict(LSTM_PARAMS_SMOKE)
    else:
        sample = sample_size or NNAAR_SAMPLE_SIZE
        lstm_params = dict(LSTM_PARAMS_DEFAULT)
    lstm_params["device"] = device
    lstm_params["verbose"] = False
    if device != "cuda":
        lstm_params["batch_size"] = LSTM_BATCH_SIZE_CPU

    out = calculate_all_metrics(
        train_ehr=train_ehr, test_ehr=test_ehr, syn_ehr=syn_long,
        subject_col=seq_key, visit_col=seq_idx, code_col=code_col,
        label_col=label_col if has_label else None,
        sample_size=sample, mode="lstm", lstm_params=lstm_params, metrics_subset=metrics_subset,
    )
    out["flow"] = "ehr"
    out["n_real_subjects"] = int(real_long[seq_key].nunique())
    out["n_syn_subjects"]  = int(syn_long[seq_key].nunique())
    out["nnaar_sample_size"] = int(sample)
    if icd_bottom_pct is not None:
        out["icd_bottom_pct"] = float(icd_bottom_pct)
        out["n_unique_codes_kept"] = int(n_unique_codes_kept)
        out["n_real_rows_kept"] = int(len(real_long))
        out["n_syn_rows_kept"]  = int(len(syn_long))
    return out


# ============================ plot helper =====================================


def plot_first_n_sequences(df, num_cols, cat_cols, seq_key, seq_idx, out_path,
                           title, n=3):
    """Save a multi-row figure: numericals (line) + categoricals (scatter) for first n sequences."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n_rows = max(1, n)
    n_cols = 1 + (1 if cat_cols else 0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 3 * n_rows), squeeze=False)
    seqs = list(df.groupby(seq_key))[:n]
    for i, (sid, group) in enumerate(seqs):
        group = group.sort_values(seq_idx)
        ax = axes[i, 0]
        for col in num_cols:
            ax.plot(group[seq_idx], group[col], marker=".", label=col)
        ax.set_title(f"{title} — seq {sid} (numerical)")
        ax.legend(fontsize=8)
        if cat_cols:
            ax2 = axes[i, 1]
            for col in cat_cols:
                cats = sorted(map(str, df[col].unique()))
                cat_to_int = {v: j for j, v in enumerate(cats)}
                ys = group[col].astype(str).map(cat_to_int)
                ax2.scatter(group[seq_idx], ys, label=col, s=20)
                ax2.set_yticks(range(len(cats)))
                ax2.set_yticklabels(cats, fontsize=8)
            ax2.set_title(f"{title} — seq {sid} (categorical)")
            ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close(fig)


# ============================ discovery =======================================


def discover_runs(results_dir, models_filter=None, datasets_filter=None, variants_filter=None):
    """Yield (model, dataset, variant, synth_path, config) for each successful run."""
    if not results_dir.exists():
        return
    for model_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        if model_dir.name == "eval":
            continue
        if models_filter and model_dir.name not in models_filter:
            continue
        for ds_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            if datasets_filter and ds_dir.name not in datasets_filter:
                continue
            for var_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
                if variants_filter and var_dir.name not in variants_filter:
                    continue
                synth = var_dir / "synth.csv"
                cfg   = var_dir / "config.json"
                stat  = var_dir / "status.json"
                if not (synth.exists() and cfg.exists()):
                    continue
                if stat.exists():
                    try:
                        if json.load(open(stat)).get("status") != "success":
                            continue
                    except Exception:
                        continue
                config = json.load(open(cfg))
                yield model_dir.name, ds_dir.name, var_dir.name, synth, config


# ============================ CLI =============================================


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Compare original vs. synthetic data across baseline runs.")
    p.add_argument("--data-dir",    type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--images-dir",  type=Path, default=DEFAULT_IMAGES_DIR)
    p.add_argument("--eval-out",    type=Path, default=DEFAULT_EVAL_OUT)

    p.add_argument("--models",   nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--variants", nargs="+", default=None)

    p.add_argument("--device", default="cuda")
    p.add_argument("--seed",   type=int, default=SEED)
    p.add_argument("--nnaar-sample-size", type=int, default=None,
                   help=f"Override NNAAR/MIA sample size; default={NNAAR_SAMPLE_SIZE} (smoke={NNAAR_SAMPLE_SIZE_SMOKE}).")
    p.add_argument("--metrics-subset", choices=["all", "utility", "privacy"], default="all",
                   help="Subset of metric families to compute. 'utility' = "
                        "Prevalence + Jaccard + MLE (skips NNAAR/MIA, which "
                        "OOM on large vocab × large synth datasets like MIMIC-IV).")
    p.add_argument("--label-col", default="EXPIRE_FLAG",
                   help="Binary label column for the EHR flow. Per-dataset "
                        "overrides in PER_DATASET_LABEL take precedence; pass "
                        "the literal string 'none' to disable label-based "
                        "metrics globally.")

    p.add_argument("--aggregate-name", default="aggregate_metrics.csv",
                   help="Filename for the on-disk aggregate CSV written into "
                        "--eval-out at the end of the run. Default preserves "
                        "the project-wide aggregate_metrics.csv. Pass e.g. "
                        "aggregate_metrics_wk4.csv when running a sub-aggregate "
                        "so the project-wide CSV is not overwritten. The "
                        "aggregate reads every metrics*.json on disk, so if "
                        "--aggregate-models is also passed it restricts which "
                        "model dirs contribute rows.")
    p.add_argument("--aggregate-models", nargs="+", default=None,
                   help="Restrict the aggregate CSV to these model names. "
                        "Default = all models present under --eval-out.")
    p.add_argument("--icd-bottom-pct", nargs="+", type=float, default=None,
                   help="Repeat the EHR-flow eval restricted to the rarest pct%% "
                        "of codes. Per paper2/plan3.md the headline reports "
                        "bot-{1,5,10,25}. Each pct writes metrics_bot<pct>.json "
                        "alongside the unrestricted metrics.json so the existing "
                        "aggregator picks up both. Pass --icd-bottom-pct 1 5 10 25.")
    p.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True,
                   help="Skip tuples where metrics.json already exists. Pass "
                        "--no-skip-existing to force re-evaluation of every run.")
    p.add_argument("--plots", action="store_true",
                   help=f"Save first-3-sequence plots under {DEFAULT_IMAGES_DIR}.")
    p.add_argument("--smoke", action="store_true")

    p.add_argument("--shard",      type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)

    return p.parse_args(argv)


def _resolve_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; falling back to cpu")
        return "cpu"
    return requested


_SEED_TAG_RE = re.compile(re.escape(SEED_DIR_SEP) + r"(\d+)$")


def split_seed_tag(variant_dirname):
    """Split a results directory name into (variant_base, seed_or_None).

    Inverse of ``run_benchmark.seed_variant_dirname``. ``"no_fft__s2"`` ->
    ``("no_fft", 2)``; ``"no_fft"`` -> ``("no_fft", None)``.

    The separator is a DOUBLE underscore on purpose: single-underscore ``_s<N>``
    suffixes already occur inside legitimate variant names on disk
    (``halo_calibrun_vanilla_s0`` ... ``_s4``), and those must NOT be parsed as
    seed tags — they are distinct variants, not replicates.
    """
    m = _SEED_TAG_RE.search(variant_dirname)
    if not m:
        return variant_dirname, None
    return variant_dirname[: m.start()], int(m.group(1))


def _seed_from_config(results_dir, model, dataset, variant_dirname):
    """Seed actually used by a run, read from its config.json, or None.

    This is the authoritative source: ``run_benchmark.build_kwargs`` writes
    ``kwargs["random_state"] = args.seed`` for *every* run, including all the
    legacy single-seed results already on disk (which therefore correctly
    report seed 0). The ``__s<N>`` directory tag is only a fallback, for the
    case where the results tree is not co-located with the eval tree.
    """
    if results_dir is None:
        return None
    cfg = Path(results_dir) / model / dataset / variant_dirname / "config.json"
    try:
        with open(cfg) as f:
            j = json.load(f)
    except Exception:
        return None
    for v in (j.get("seed"), (j.get("kwargs") or {}).get("random_state")):
        if v is None:
            continue
        try:
            return int(v)
        except (TypeError, ValueError):
            continue
    return None


def _write_aggregate(eval_out, name="aggregate_metrics.csv", model_filter=None,
                     results_dir=None):
    """Build the aggregate CSV from every metrics*.json under eval_out.
    Always reads full-disk, so a filtered eval invocation (e.g. one --variants)
    does not clobber the table with a partial subset.

    `name` selects the output filename (default preserves the legacy
    `aggregate_metrics.csv`); pass e.g. `aggregate_metrics_wk4.csv` to keep
    a wk4 sub-aggregate separate from the project-wide one.
    `model_filter` (iterable of model names) restricts which on-disk
    metrics*.json files contribute rows — useful when writing a sub-aggregate
    that should only contain wk4 models.
    `results_dir` (the run tree, not the eval tree) lets each row's `seed`
    column be read from the run's config.json rather than inferred from the
    directory name; pass it whenever it is available."""
    all_rows = []
    filt = set(model_filter) if model_filter is not None else None
    for mp in sorted(eval_out.rglob("metrics*.json")):
        # Match both metrics.json (full vocab) and metrics_bot<pct>.json (rare
        # strata written by the --icd-bottom-pct flow). The pct column in the
        # aggregate distinguishes them.
        parts = mp.parent.relative_to(eval_out).parts
        if len(parts) != 3:
            continue
        m, d, v = parts
        if filt is not None and m not in filt:
            continue
        try:
            metrics = json.load(open(mp))
        except Exception as e:
            print(f"warn: failed to read {mp}: {e}")
            continue
        # paper1 R14 seed provenance. `variant` deliberately stays the on-disk
        # directory name, so every pre-existing consumer that looks up an
        # exact variant string ("no_fft", "ar_mh", ...) keeps selecting exactly
        # the seed-0 row it selected before. `variant_base` strips the __s<N>
        # tag and `seed` names the replicate; paper1/tools/aggregate_seeds.py
        # groups on (model, dataset, variant_base).
        v_base, tag_seed = split_seed_tag(v)
        seed = _seed_from_config(results_dir, m, d, v)
        if seed is None:
            seed = tag_seed if tag_seed is not None else 0
        all_rows.append({"model": m, "dataset": d, "variant": v,
                         "variant_base": v_base, "seed": seed, **metrics})
    if not all_rows:
        return
    agg = pd.DataFrame(all_rows)
    agg.to_csv(eval_out / name, index=False)
    print(f"\nwrote {eval_out / name}  ({len(all_rows)} rows from disk)")


def main(argv=None):
    args = parse_args(argv)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)
    args.images_dir.mkdir(parents=True, exist_ok=True)
    args.eval_out.mkdir(parents=True, exist_ok=True)

    runs = list(discover_runs(args.results_dir, args.models, args.datasets, args.variants))
    if args.num_shards > 1:
        runs = [r for i, r in enumerate(runs) if i % args.num_shards == args.shard]
        print(f"[shard {args.shard}/{args.num_shards}] running {len(runs)} runs")
    if not runs:
        print("no runs to evaluate; refreshing aggregate from existing metrics.json files")
        _write_aggregate(args.eval_out, name=args.aggregate_name,
                         model_filter=args.aggregate_models,
                         results_dir=args.results_dir)
        return

    real_cache = {}              # dataset -> (df, num, cat, multi, sk, si)
    real_features_cache = {}     # dataset -> (features_df, metadata, cat_unique)
    plotted_real = set()         # dataset names whose real plot has been written
    rows = []

    for model_name, ds, var, synth_path, config in runs:
        out_dir = args.eval_out / model_name / ds / var
        metrics_path = out_dir / "metrics.json"
        if args.skip_existing and metrics_path.exists():
            try:
                rows.append({"model": model_name, "dataset": ds, "variant": var,
                             **json.load(open(metrics_path))})
                print(f"skip {model_name}/{ds}/{var} (cached)")
                continue
            except Exception:
                pass
        out_dir.mkdir(parents=True, exist_ok=True)

        if ds not in real_cache:
            real_cache[ds] = load_dataset(ds, args.data_dir)
        real_df, num_cols, cat_cols, multi_cols, seq_key, seq_idx = real_cache[ds]
        try:
            syn_df = pd.read_csv(synth_path)
        except Exception as e:
            print(f"err  {model_name}/{ds}/{var}: read_csv failed: {e}")
            continue

        cfg_multi = config.get("multicat_cols") or []
        has_seq_cols = (seq_key in syn_df.columns) and (seq_idx in syn_df.columns)
        if cfg_multi and multi_cols and has_seq_cols:
            flow = "ehr"
        elif has_seq_cols:
            flow = "sequential"
        else:
            # Tabular model run on a sequential dataset — synth lacks seq_key/seq_idx.
            flow = "tabular"
        print(f"run  {model_name}/{ds}/{var}  flow={flow}  rows={len(syn_df)}")

        t0 = time.time()
        try:
            if flow == "ehr":
                cli_label = None if str(args.label_col).lower() == "none" else args.label_col
                ds_label = PER_DATASET_LABEL[ds] if ds in PER_DATASET_LABEL else cli_label
                # Shared patient-level hold-out — identical to the split the
                # generators were trained on (run_benchmark.ehr_patient_split).
                split_ids = (ehr_patient_split(ds, real_df, seq_key, args.data_dir)
                             if ds in EHR_TEST_PATIENTS else None)
                metrics = eval_ehr(
                    real_df, syn_df, multi_cols, seq_key, seq_idx,
                    label_col=ds_label, device=device, smoke=args.smoke,
                    sample_size=args.nnaar_sample_size, split_ids=split_ids,
                    metrics_subset=args.metrics_subset,
                )
                shapes_df = trends_df = None
                # paper2/plan3.md headline: bot-{1,5,10,25}% Prevalence-Pearson.
                # Run the rare-stratum evals *after* we've written the unrestricted
                # metrics.json below — that way a crash in the pct loop doesn't
                # eat the full-vocab metrics. Stash the work for after the write.
                _pct_jobs = list(args.icd_bottom_pct or [])
                _pct_ctx = dict(real_df=real_df, syn_df=syn_df,
                                multi_cols=multi_cols, seq_key=seq_key,
                                seq_idx=seq_idx, label_col=ds_label,
                                device=device, smoke=args.smoke,
                                sample_size=args.nnaar_sample_size,
                                split_ids=split_ids, out_dir=out_dir)
            elif flow == "sequential":
                if ds not in real_features_cache:
                    real_features_cache[ds] = calculate_features(
                        real_df, cat_cols, num_cols, seq_key, seq_idx)
                metrics, shapes_df, trends_df = eval_sequential(
                    real_df, syn_df, num_cols, cat_cols, seq_key, seq_idx,
                    real_features_cache=real_features_cache[ds],
                )
            else:
                metrics, shapes_df, trends_df = eval_tabular(
                    real_df, syn_df, num_cols, cat_cols, seq_key, seq_idx,
                )
            metrics["elapsed_sec"] = time.time() - t0
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2, default=str)
            if shapes_df is not None:
                shapes_df.to_csv(out_dir / "quality_shapes.csv", index=False)
                trends_df.to_csv(out_dir / "quality_trends.csv", index=False)
            with open(out_dir / "status.json", "w") as f:
                json.dump({"status": "success", "elapsed_sec": metrics["elapsed_sec"],
                           "flow": flow}, f, indent=2)
            rows.append({"model": model_name, "dataset": ds, "variant": var, **metrics})
            print(f"done {model_name}/{ds}/{var}  flow={flow}  elapsed={metrics['elapsed_sec']:.1f}s")
            # Rare-code stratum evals — done after the unrestricted write so a
            # crash here doesn't lose the full-vocab metrics.
            if flow == "ehr" and _pct_jobs:
                def _fmt(v):
                    return f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
                for pct in _pct_jobs:
                    label = int(pct) if pct == int(pct) else pct
                    pct_path = out_dir / f"metrics_bot{label}.json"
                    if args.skip_existing and pct_path.exists():
                        continue
                    t_pct = time.time()
                    try:
                        pct_metrics = eval_ehr(
                            real_df=_pct_ctx["real_df"], syn_df=_pct_ctx["syn_df"],
                            multicat_cols=_pct_ctx["multi_cols"],
                            seq_key=_pct_ctx["seq_key"], seq_idx=_pct_ctx["seq_idx"],
                            label_col=_pct_ctx["label_col"],
                            device=_pct_ctx["device"], smoke=_pct_ctx["smoke"],
                            sample_size=_pct_ctx["sample_size"],
                            split_ids=_pct_ctx["split_ids"],
                            icd_bottom_pct=pct,
                        )
                        pct_metrics["elapsed_sec"] = time.time() - t_pct
                        with open(pct_path, "w") as f:
                            json.dump(pct_metrics, f, indent=2, default=str)
                        print(f"  bot{pct:g}% Prevalence_Pearson="
                              f"{_fmt(pct_metrics.get('Prevalence_Pearson'))}  "
                              f"nnaar={_fmt(pct_metrics.get('nnaar'))}  "
                              f"n_codes_kept={pct_metrics.get('n_unique_codes_kept','?')}  "
                              f"({pct_metrics['elapsed_sec']:.1f}s)")
                    except Exception as ee:
                        print(f"  bot{pct:g}% FAILED: {type(ee).__name__}: {ee}")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            elapsed = time.time() - t0
            with open(out_dir / "status.json", "w") as f:
                json.dump({"status": "failure", "flow": flow, "elapsed_sec": elapsed,
                           "exception_type": type(e).__name__, "exception_msg": str(e),
                           "traceback": traceback.format_exc()}, f, indent=2)
            print(f"fail {model_name}/{ds}/{var}: {type(e).__name__}: {e}")

        if args.plots:
            try:
                if ds not in plotted_real:
                    plot_first_n_sequences(
                        real_df, num_cols, cat_cols, seq_key, seq_idx,
                        args.images_dir / f"seq_real_{ds}.png",
                        title=f"{ds} (real)")
                    plotted_real.add(ds)
                plot_first_n_sequences(
                    syn_df, num_cols, cat_cols, seq_key, seq_idx,
                    args.images_dir / f"seq_syn_{model_name}_{ds}_{var}.png",
                    title=f"{ds} {model_name}/{var} (syn)")
            except Exception as e:
                print(f"plot fail {model_name}/{ds}/{var}: {type(e).__name__}: {e}")

    _write_aggregate(args.eval_out, name=args.aggregate_name,
                     model_filter=args.aggregate_models,
                     results_dir=args.results_dir)


if __name__ == "__main__":
    main()
