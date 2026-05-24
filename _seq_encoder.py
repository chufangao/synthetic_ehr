"""
Port of synthcity.plugins.core.models.tabular_encoder.TimeSeriesTabularEncoder,
stripped of static-data and pydantic machinery. Provides:

1. Splitting a flat DataFrame (with sequence_key + sequence_index columns) into
   per-sequence lists of DataFrames + per-sequence observation-time lists —
   this replaces synthcity's TimeSeriesDataLoader for our simpler use case.
2. Padding/truncation to a fixed `max_seq_len` so a plain torch.Tensor batch
   can be built.
3. A per-column TabularEncoder fit on all timesteps pooled together (same as
   synthcity's fit_temporal path).
4. MinMaxScaler on observation times.
5. Inverse path: decode each sequence's features back to its original schema
   and re-emit a long-form DataFrame with sequence_key / sequence_index.

Used by run_timegan and run_fflows.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from _encoder import TabularEncoder


def split_sequences(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
) -> Tuple[List[pd.DataFrame], List[List[float]], List]:
    """Partition a long-form DataFrame into per-sequence sub-DataFrames sorted
    by `sequence_index`. Returns (temporal_dfs, observation_times, keys)."""
    if sequence_key not in df.columns:
        raise ValueError(f"sequence_key {sequence_key!r} not in dataframe columns")
    if sequence_index not in df.columns:
        raise ValueError(f"sequence_index {sequence_index!r} not in dataframe columns")
    feat_cols = list(num_cols) + list(cat_cols)
    temporal: List[pd.DataFrame] = []
    horizons: List[List[float]] = []
    keys = []
    for key, group in df.groupby(sequence_key, sort=True):
        group = group.sort_values(sequence_index)
        temporal.append(group[feat_cols].reset_index(drop=True))
        horizons.append(group[sequence_index].astype(float).tolist())
        keys.append(key)
    return temporal, horizons, keys


def pad_truncate(
    temporal: List[np.ndarray],
    horizons: List[List[float]],
    max_seq_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Right-pad each sequence with its last-step values (and last horizon)
    or truncate to `max_seq_len`. Returns (X, H, mask, original_lengths)."""
    n = len(temporal)
    d = temporal[0].shape[1]
    X = np.zeros((n, max_seq_len, d), dtype=np.float32)
    H = np.zeros((n, max_seq_len), dtype=np.float32)
    mask = np.zeros((n, max_seq_len), dtype=np.float32)
    lengths = []
    for i, (seq, hz) in enumerate(zip(temporal, horizons)):
        L = min(len(seq), max_seq_len)
        X[i, :L] = seq[:L]
        H[i, :L] = hz[:L]
        mask[i, :L] = 1.0
        if L < max_seq_len:
            X[i, L:] = seq[L - 1] if L > 0 else 0.0
            H[i, L:] = hz[L - 1] if L > 0 else 0.0
        lengths.append(L)
    return X, H, mask, lengths


class TimeSeriesTabularEncoder:
    """Port of synthcity TimeSeriesTabularEncoder's temporal path."""

    def __init__(
        self,
        continuous_encoder: str = "bayesian_gmm",
        categorical_encoder: str = "onehot",
        n_components: int = 10,
        random_state: int = 0,
    ) -> None:
        self.tab_encoder = TabularEncoder(
            continuous_encoder=continuous_encoder,
            categorical_encoder=categorical_encoder,
            n_components=n_components,
            random_state=random_state,
        )
        self.horizon_scaler = MinMaxScaler()

    def fit(
        self,
        temporal_data: List[pd.DataFrame],
        observation_times: List[List[float]],
        num_cols: List[str],
        cat_cols: List[str],
    ) -> "TimeSeriesTabularEncoder":
        flat = pd.concat(temporal_data, axis=0, ignore_index=True)
        # Use the column order of the first DataFrame so inverse_transform
        # re-emits columns in the same order users gave us.
        self.feat_cols = list(temporal_data[0].columns)
        self.tab_encoder.fit(flat[self.feat_cols], num_cols, cat_cols)
        self.horizon_scaler.fit(
            np.asarray(sum(observation_times, []), dtype=float).reshape(-1, 1)
        )
        return self

    def transform_temporal(
        self,
        temporal_data: List[pd.DataFrame],
        observation_times: List[List[float]],
    ) -> Tuple[List[np.ndarray], List[List[float]]]:
        temporal_enc = [self.tab_encoder.transform(df) for df in temporal_data]
        horizons_enc = []
        for hz in observation_times:
            scaled = self.horizon_scaler.transform(
                np.asarray(hz, dtype=float).reshape(-1, 1)
            ).reshape(-1)
            horizons_enc.append(scaled.tolist())
        return temporal_enc, horizons_enc

    def inverse_transform_temporal(
        self,
        temporal_enc: List[np.ndarray],
        lengths: List[int],
    ) -> List[pd.DataFrame]:
        out = []
        for arr, L in zip(temporal_enc, lengths):
            arr = arr[:L]
            out.append(self.tab_encoder.inverse_transform(arr))
        return out

    def inverse_transform_horizons(
        self,
        horizons_enc: List[List[float]],
        lengths: List[int],
    ) -> List[np.ndarray]:
        out = []
        for hz, L in zip(horizons_enc, lengths):
            hz = np.asarray(hz, dtype=float)[:L].reshape(-1, 1)
            out.append(self.horizon_scaler.inverse_transform(hz).reshape(-1))
        return out

    @property
    def n_features_out(self) -> int:
        return self.tab_encoder.n_features_out

    def activation_layout(self):
        return self.tab_encoder.activation_layout()
