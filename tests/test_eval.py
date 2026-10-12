"""Smoke tests for eval.py orchestrators."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from conftest import synth_sequential, synth_sequential_multihot
from eval import (
    _build_code_to_idx,
    _compute_max_visits,
    _pack_visits,
    _pairwise_min_hamming,
    _vectorized_mean_time_diff,
    _vectorized_slopes,
    eval_ehr,
    eval_sequential,
)


# Legacy reference implementations — kept here only as the slow ground truth
# for the parity tests below; the production paths in eval.py use vectorized
# replacements.


def _mean_time_diff(x):
    if len(x) < 2:
        return 0
    return float(np.mean(np.diff(np.sort(x.values))))


def _convert_visits_to_sets(df, subject_col, visit_col, code_col):
    return df.groupby(subject_col)[[visit_col, code_col]].apply(
        lambda x: x.groupby(visit_col)[code_col].apply(set).tolist()
    ).tolist()


def _calculate_hamming_distance(visits1, visits2):
    dist = 0 if len(visits1) == len(visits2) else 1
    min_len = min(len(visits1), len(visits2))
    for i in range(min_len):
        s1, s2 = visits1[i], visits2[i]
        dist += len(s1) + len(s2) - 2 * len(s1 & s2)
    longer = visits1 if len(visits1) > len(visits2) else visits2
    for i in range(min_len, len(longer)):
        dist += len(longer[i])
    return dist


def _find_nearest_neighbor_dist(query, ref):
    min_d = float("inf")
    for r in ref:
        d = _calculate_hamming_distance(query, r)
        if d == 0:
            return 0
        if d < min_d:
            min_d = d
    return min_d


def _jitter(df: pd.DataFrame, num_cols, seed: int = 1) -> pd.DataFrame:
    """Return a 'synthetic' copy: same schema but with numerical jitter."""
    rng = np.random.default_rng(seed)
    syn = df.copy()
    for c in num_cols:
        syn[c] = syn[c] + rng.normal(0, 0.1, size=len(syn))
    return syn


def test_eval_sequential_returns_finite_metrics():
    real, num_cols, cat_cols, seq_key, seq_idx = synth_sequential(
        n_seqs=12, seq_len=20, n_num=2, n_cat=1, cat_k=3, seed=0)
    syn = _jitter(real, num_cols, seed=1)

    out, shapes_df, trends_df = eval_sequential(
        real, syn, num_cols, cat_cols, seq_key, seq_idx)

    assert out["flow"] == "sequential"
    for k in ("Shapes", "Trends", "Shapes_std", "LSTM_Classifier_Efficacy"):
        assert k in out, f"missing key {k}"
        assert isinstance(out[k], float) and math.isfinite(out[k]), f"{k}={out[k]!r}"
    assert out["n_real_seqs"] == 12
    assert out["n_syn_seqs"] == 12
    assert 0.0 <= out["Shapes"] <= 1.0
    assert 0.0 <= out["Trends"] <= 1.0
    assert len(shapes_df) > 0
    assert "Score" in shapes_df.columns


def test_eval_ehr_returns_full_metric_set(device_arg):
    real, num_cols, cat_cols, multi_cols, seq_key, seq_idx = synth_sequential_multihot(
        n_seqs=40, seq_len=8, n_num=1, n_cat=1, cat_k=2,
        multi_vocab_size=6, max_active=3, seed=0)
    syn = real.copy()
    rng = np.random.default_rng(1)
    syn[multi_cols[0]] = syn[multi_cols[0]].apply(
        lambda lst: sorted(set(int(x) for x in rng.choice(6, size=len(lst), replace=False))))

    label_col = "label"
    real[label_col] = (real[seq_key].astype(int) % 2).astype(int)
    syn [label_col] = (syn [seq_key].astype(int) % 2).astype(int)

    out = eval_ehr(real, syn, multi_cols, seq_key, seq_idx, label_col=label_col,
                   device=device_arg, smoke=True)

    expected_keys = {
        "flow", "n_real_subjects", "n_syn_subjects", "nnaar_sample_size",
        "nnaar", "aa_es", "aa_ts",
        "MIA_F1", "MIA_Precision", "MIA_Recall", "MIA_Accuracy",
        "TSTR_TrainOnReal_Accuracy", "TSTR_TrainOnSynthetic_Accuracy",
        "TSTR_Difference",
        # Legacy aliases, still emitted so readers built against the old CSVs work.
        "MLE_Real_Accuracy", "MLE_Synth_Accuracy", "MLE_Difference",
        "Privacy_Discriminator_Accuracy", "Privacy_Score",
        "Prevalence_R2", "Prevalence_Pearson", "Prevalence_RMSE",
    }
    assert expected_keys.issubset(out.keys()), expected_keys - out.keys()
    assert out["flow"] == "ehr"
    for k in expected_keys - {"flow", "n_real_subjects", "n_syn_subjects", "nnaar_sample_size"}:
        v = out[k]
        assert isinstance(v, float) and math.isfinite(v), f"{k}={v!r}"
    assert 0.0 <= out["TSTR_TrainOnReal_Accuracy"]      <= 1.0
    assert 0.0 <= out["TSTR_TrainOnSynthetic_Accuracy"] <= 1.0
    assert out["MLE_Synth_Accuracy"] == out["TSTR_TrainOnSynthetic_Accuracy"]
    assert 0.0 <= out["Privacy_Discriminator_Accuracy"] <= 1.0


def test_discover_runs_skips_non_success(tmp_path):
    from eval import discover_runs

    (tmp_path / "modelA" / "ds1" / "v1").mkdir(parents=True)
    (tmp_path / "modelA" / "ds1" / "v1" / "synth.csv").write_text("a,b\n1,2\n")
    (tmp_path / "modelA" / "ds1" / "v1" / "config.json").write_text('{"multicat_cols": []}')
    (tmp_path / "modelA" / "ds1" / "v1" / "status.json").write_text('{"status": "success"}')

    (tmp_path / "modelA" / "ds1" / "v2").mkdir(parents=True)
    (tmp_path / "modelA" / "ds1" / "v2" / "synth.csv").write_text("a,b\n1,2\n")
    (tmp_path / "modelA" / "ds1" / "v2" / "config.json").write_text('{"multicat_cols": []}')
    (tmp_path / "modelA" / "ds1" / "v2" / "status.json").write_text('{"status": "failure"}')

    runs = list(discover_runs(tmp_path))
    assert len(runs) == 1
    assert runs[0][:3] == ("modelA", "ds1", "v1")


@pytest.mark.parametrize("filter_kw", [
    {"models_filter": ["modelB"]},
    {"datasets_filter": ["dsX"]},
    {"variants_filter": ["nope"]},
])
def test_discover_runs_filter_excludes_all(tmp_path, filter_kw):
    from eval import discover_runs

    (tmp_path / "modelA" / "ds1" / "v1").mkdir(parents=True)
    (tmp_path / "modelA" / "ds1" / "v1" / "synth.csv").write_text("a,b\n1,2\n")
    (tmp_path / "modelA" / "ds1" / "v1" / "config.json").write_text('{"multicat_cols": []}')
    (tmp_path / "modelA" / "ds1" / "v1" / "status.json").write_text('{"status": "success"}')

    assert list(discover_runs(tmp_path, **filter_kw)) == []


def test_bitmask_parity_against_legacy():
    rng_py = np.random.default_rng(0)
    n_patients = 60
    vocab = [f"C{i:03d}" for i in range(40)]
    rows = []
    for sid in range(n_patients):
        n_visits = int(rng_py.integers(0, 6))
        for v in range(n_visits):
            n_codes = int(rng_py.integers(1, 5))
            for c in rng_py.choice(vocab, size=n_codes, replace=False):
                rows.append((str(sid), int(v * 7 + rng_py.integers(0, 3)), c))
    df = pd.DataFrame(rows, columns=["sid", "vid", "code"])

    legacy = _convert_visits_to_sets(df, "sid", "vid", "code")
    code_to_idx = _build_code_to_idx(df, code_col="code")
    max_visits = _compute_max_visits(df, subject_col="sid", visit_col="vid")
    n_words = max(1, (len(code_to_idx) + 63) // 64)
    pack, lens, _ = _pack_visits(df, "sid", "vid", "code", code_to_idx, max_visits, n_words)

    assert len(legacy) == len(pack)
    for q in range(min(20, len(pack))):
        legacy_min = _find_nearest_neighbor_dist(legacy[q], legacy)
        vec_min = int(_pairwise_min_hamming(pack[q:q+1], lens[q:q+1], pack, lens)[0])
        assert legacy_min == vec_min, f"q={q}: legacy={legacy_min} vec={vec_min}"


def test_ehr_patient_split_holds_out_exactly_1000():
    from run_benchmark import EHR_TEST_PATIENTS, ehr_patient_split

    n_patients = EHR_TEST_PATIENTS["mimic"] + 250
    df = pd.DataFrame({
        "SUBJECT_ID": np.repeat(np.arange(n_patients), 2),
        "visit_number": np.tile([0, 1], n_patients),
    })

    train_ids, test_ids = ehr_patient_split("mimic", df, "SUBJECT_ID", data_dir=None)

    # Exactly 1000 held out, ids are str, the two splits partition all patients.
    assert len(test_ids) == EHR_TEST_PATIENTS["mimic"]
    assert all(isinstance(x, str) for x in test_ids)
    train_set, test_set = set(train_ids), set(test_ids)
    assert train_set.isdisjoint(test_set)
    assert train_set | test_set == set(df["SUBJECT_ID"].astype(str))

    # Deterministic: a second call yields an identical split.
    train2, test2 = ehr_patient_split("mimic", df, "SUBJECT_ID", data_dir=None)
    assert np.array_equal(train_ids, train2)
    assert np.array_equal(test_ids, test2)


def test_ehr_patient_split_rejects_too_few_patients():
    from run_benchmark import ehr_patient_split

    df = pd.DataFrame({"SUBJECT_ID": np.arange(10), "visit_number": 0})
    with pytest.raises(ValueError):
        ehr_patient_split("mimic", df, "SUBJECT_ID", data_dir=None)


def test_features_parity_against_legacy():
    rng_py = np.random.default_rng(1)
    rows = []
    for sid in range(40):
        n = int(rng_py.integers(1, 12))
        for r in range(n):
            rows.append({
                "sid":  str(sid),
                "tidx": float(r * 1.7 + rng_py.normal(0, 0.3)),
                "cat":  rng_py.choice(["a", "b", "c"]),
                "num":  float(rng_py.normal(0, 1)),
            })
    df = pd.DataFrame(rows)

    legacy_diff = df.groupby(["sid", "cat"])["tidx"].apply(_mean_time_diff)
    vec_diff = _vectorized_mean_time_diff(df, "sid", "tidx", "cat")
    pd.testing.assert_series_equal(
        legacy_diff.sort_index().astype(float),
        vec_diff.sort_index().astype(float),
        check_names=False, rtol=1e-9, atol=1e-12)

    legacy_slope = df.groupby("sid")["num"].apply(
        lambda x: np.polyfit(np.arange(len(x)), x.values, 1)[0] if len(x) >= 2 else 0.0
    )
    vec_slope = _vectorized_slopes(df, "sid", "num")
    pd.testing.assert_series_equal(
        legacy_slope.sort_index().astype(float),
        vec_slope.sort_index().astype(float),
        check_names=False, rtol=1e-9, atol=1e-12)
