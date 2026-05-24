"""
Port of synthcity.plugins.core.models.tabular_encoder without the synthcity
dependency chain. Only the encoder modes actually used by the four baselines
(ddpm / tvae / timegan / fflows) are implemented here:

- BayesianGMMEncoder (continuous): matches synthcity's "bayesian_gmm" — emits
  (value_scalar, one_hot_component) per row. Used by tvae / timegan / fflows.
- QuantileEncoder (continuous): Gaussian QuantileTransformer. Used by ddpm.
- OneHotCategoricalEncoder (categorical): sklearn OneHotEncoder. Used by
  tvae / timegan / fflows.
- PassthroughCategoricalEncoder (categorical, "none"): sort-unique integer
  mapping retained as a single column. Used by ddpm — the multinomial diffusion
  takes raw class indices rather than one-hots.

TabularEncoder is the container matching synthcity's behavior: fit per-column,
concat to a single dataframe, inverse-transform by slicing by per-column
output_dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer


class _BaseEncoder:
    """Common interface. Every encoder fits on a 1-D pd.Series and transforms
    into a 2-D np.ndarray with `output_dim` columns.
    `activation_kinds` labels each output column for downstream activation
    layout ("tanh" for normalized continuous scalars, "softmax" for one-hot
    components or categorical one-hots, "passthrough" for raw-int columns).
    """

    output_dim: int
    activation_kinds: List[str]
    feature_type: str

    def fit(self, values: pd.Series) -> "_BaseEncoder":
        raise NotImplementedError

    def transform(self, values: pd.Series) -> np.ndarray:
        raise NotImplementedError

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class BayesianGMMEncoder(_BaseEncoder):
    """Bayesian GMM encoder — faithful port of synthcity's BayesianGMMEncoder.
    Output layout: [normalized_value, one_hot_component_0, ..., one_hot_component_{K-1}].
    """

    feature_type = "continuous"

    def __init__(
        self,
        n_components: int = 10,
        random_state: int = 0,
        weight_threshold: float = 0.005,
        std_multiplier: float = 4.0,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.weight_threshold = weight_threshold
        self.std_multiplier = std_multiplier

    def fit(self, values: pd.Series) -> "BayesianGMMEncoder":
        x = np.asarray(values.values, dtype=float).reshape(-1, 1)
        self.min_value = float(x.min())
        self.max_value = float(x.max())
        # Guard against a single unique value (GMM would crash).
        if self.min_value == self.max_value:
            self._degenerate = True
            self._fixed_value = self.min_value
            self.output_dim = 1 + self.n_components
            self.activation_kinds = ["tanh"] + ["softmax"] * self.n_components
            return self
        self._degenerate = False
        self.model = BayesianGaussianMixture(
            n_components=self.n_components,
            random_state=self.random_state,
            weight_concentration_prior=1e-3,
            max_iter=100,
        )
        self.model.fit(x)
        self.weights = self.model.weights_
        self.means = self.model.means_.reshape(-1)
        self.stds = np.sqrt(self.model.covariances_).reshape(-1)
        self.output_dim = 1 + self.n_components
        self.activation_kinds = ["tanh"] + ["softmax"] * self.n_components
        return self

    def transform(self, values: pd.Series) -> np.ndarray:
        x = np.asarray(values.values, dtype=float).reshape(-1, 1)
        if self._degenerate:
            out = np.zeros((len(x), self.output_dim), dtype=np.float32)
            out[:, 1] = 1.0  # put the whole mass on component 0
            return out
        means = self.means.reshape(1, -1)
        stds = self.stds.reshape(1, -1)
        normalized_values = (x - means) / (self.std_multiplier * stds + 1e-8)
        component_probs = self.model.predict_proba(x)
        components = np.argmax(component_probs, axis=1)
        normalized = normalized_values[np.arange(len(x)), components]
        normalized = np.clip(normalized, -0.99, 0.99).reshape(-1, 1)
        one_hot = np.eye(self.n_components, dtype=np.float32)[components]
        return np.hstack([normalized, one_hot]).astype(np.float32)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        if self._degenerate:
            return np.full(len(arr), self._fixed_value, dtype=float)
        normalized = np.clip(arr[:, 0], -1.0, 1.0)
        components = np.argmax(arr[:, 1:], axis=1)
        mean_t = self.means[components]
        std_t = self.stds[components]
        recovered = normalized * self.std_multiplier * std_t + mean_t
        return np.clip(recovered, self.min_value, self.max_value)


class QuantileEncoder(_BaseEncoder):
    """Gaussian quantile transformer (synthcity's continuous_encoder='quantile')."""

    feature_type = "continuous"

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, values: pd.Series) -> "QuantileEncoder":
        x = np.asarray(values.values, dtype=float).reshape(-1, 1)
        n_quantiles = max(min(len(x) // 30, 1000), 10)
        self.model = QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="normal",
            random_state=self.random_state,
            copy=True,
        )
        self.model.fit(x)
        self.output_dim = 1
        self.activation_kinds = ["tanh"]  # continuous
        return self

    def transform(self, values: pd.Series) -> np.ndarray:
        x = np.asarray(values.values, dtype=float).reshape(-1, 1)
        return self.model.transform(x).astype(np.float32)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=float).reshape(-1, 1)
        return self.model.inverse_transform(x).reshape(-1)


class OneHotCategoricalEncoder(_BaseEncoder):
    """sklearn OneHotEncoder wrapper. Output columns all softmax."""

    feature_type = "discrete"

    def fit(self, values: pd.Series) -> "OneHotCategoricalEncoder":
        x = np.asarray(values.values).reshape(-1, 1)
        self.model = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.model.fit(x)
        self.categories_ = self.model.categories_[0]
        self.output_dim = len(self.categories_)
        self.activation_kinds = ["softmax"] * self.output_dim
        return self

    def transform(self, values: pd.Series) -> np.ndarray:
        x = np.asarray(values.values).reshape(-1, 1)
        return self.model.transform(x).astype(np.float32)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        idx = np.argmax(arr, axis=1)
        return self.categories_[idx]


class PassthroughCategoricalEncoder(_BaseEncoder):
    """Ordinal integer codes, emitted as a single float column.

    Mirrors synthcity's categorical_encoder='none' path used by DDPM —
    multinomial diffusion wants raw class indices per column, not one-hots.
    """

    feature_type = "discrete"

    def fit(self, values: pd.Series) -> "PassthroughCategoricalEncoder":
        self.categories_ = np.array(sorted(values.dropna().unique()))
        self._to_idx = {c: i for i, c in enumerate(self.categories_)}
        self.output_dim = 1
        self.activation_kinds = ["passthrough"]
        self.num_classes = len(self.categories_)
        return self

    def transform(self, values: pd.Series) -> np.ndarray:
        codes = values.map(self._to_idx).astype(int).values
        return codes.reshape(-1, 1).astype(np.float32)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        idx = np.clip(np.round(arr).astype(int).reshape(-1), 0, self.num_classes - 1)
        return self.categories_[idx]


@dataclass
class FeatureInfo:
    name: str
    feature_type: str  # "continuous" or "discrete"
    encoder: Any
    output_dim: int
    activation_kinds: List[str] = field(default_factory=list)


class TabularEncoder:
    """Faithful port of synthcity TabularEncoder for the encoder modes used
    by the four baselines.

    Columns are encoded independently and concatenated; `inverse_transform`
    recovers the original dataframe by slicing sequentially.
    """

    def __init__(
        self,
        continuous_encoder: str = "bayesian_gmm",
        categorical_encoder: str = "onehot",
        n_components: int = 10,
        random_state: int = 0,
    ) -> None:
        self.continuous_encoder = continuous_encoder
        self.categorical_encoder = categorical_encoder
        self.n_components = n_components
        self.random_state = random_state
        self.features: List[FeatureInfo] = []

    def _make_continuous(self) -> _BaseEncoder:
        if self.continuous_encoder == "bayesian_gmm":
            return BayesianGMMEncoder(
                n_components=self.n_components, random_state=self.random_state
            )
        elif self.continuous_encoder == "quantile":
            return QuantileEncoder(random_state=self.random_state)
        raise ValueError(f"Unknown continuous_encoder {self.continuous_encoder!r}")

    def _make_categorical(self) -> _BaseEncoder:
        if self.categorical_encoder == "onehot":
            return OneHotCategoricalEncoder()
        elif self.categorical_encoder == "none":
            return PassthroughCategoricalEncoder()
        raise ValueError(f"Unknown categorical_encoder {self.categorical_encoder!r}")

    def fit(
        self,
        df: pd.DataFrame,
        num_cols: List[str],
        cat_cols: List[str],
    ) -> "TabularEncoder":
        self.column_order = list(df.columns)
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.features = []
        for col in df.columns:
            if col in num_cols:
                enc = self._make_continuous()
            elif col in cat_cols:
                enc = self._make_categorical()
            else:
                raise ValueError(
                    f"Column {col!r} is in the dataframe but not listed in num_cols or cat_cols"
                )
            enc.fit(df[col])
            self.features.append(
                FeatureInfo(
                    name=col,
                    feature_type=enc.feature_type,
                    encoder=enc,
                    output_dim=enc.output_dim,
                    activation_kinds=list(enc.activation_kinds),
                )
            )
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for f in self.features:
            parts.append(f.encoder.transform(df[f.name]))
        return np.concatenate(parts, axis=1).astype(np.float32)

    def inverse_transform(self, arr: np.ndarray) -> pd.DataFrame:
        out = {}
        pos = 0
        for f in self.features:
            slice_ = arr[:, pos : pos + f.output_dim]
            out[f.name] = f.encoder.inverse_transform(slice_)
            pos += f.output_dim
        df = pd.DataFrame(out)
        return df[self.column_order]

    @property
    def n_features_out(self) -> int:
        return sum(f.output_dim for f in self.features)

    def activation_layout(self) -> List[Tuple[str, int]]:
        """Collapsed (activation_kind, run_length) list, matching synthcity
        `TabularEncoder.activation_layout` output used by the VAE decoder."""
        out: List[Tuple[str, int]] = []
        for f in self.features:
            current_kind = f.activation_kinds[0]
            run = 0
            for kind in f.activation_kinds:
                if kind != current_kind:
                    out.append((current_kind, run))
                    current_kind = kind
                    run = 0
                run += 1
            out.append((current_kind, run))
        return out
