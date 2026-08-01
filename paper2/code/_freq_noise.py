"""Noise schedules for MDLM training / sampling.

`LogLinearNoise` is a port of upstream
[`kuleshov-group/mdlm/noise_schedule.py::LogLinearNoise`][sahoo2024mdlm]
(lines 126-151 in the upstream file at commit time of writing).

`FrequencyInformedNoise` is the [kallini2025freqmdlm] §3 extension —
per-token mask probability and per-token NELBO weight derived from a
clean-data prevalence vector. No public upstream code as of May 2026.
Vocabulary positions whose role is structural (PAD / MASK / BOS / EOS /
VISIT markers) are pinned to weight 1.0 so the schedule degenerates to the
vanilla LogLinear schedule on those slots — only data-token slots are
re-weighted.

Both classes provide `total_noise(t)` (=σ(t), the cumulative noise) and
`rate_noise(t)` (=σ'(t), needed by the SUBS NELBO weighting
`dsigma / expm1(sigma)`).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Vanilla LogLinear schedule (sahoo2024mdlm §3.2)
# ---------------------------------------------------------------------------


class LogLinearNoise:
    """σ(t) = -log(1 - (1-eps) t). Per-token mask probability = 1 - exp(-σ(t)).

    Matches upstream mdlm.noise_schedule.LogLinearNoise. Not an nn.Module:
    pure math + a single eps constant, no learnable state.
    """

    def __init__(self, eps: float = 1e-3):
        self.eps = float(eps)

    def total_noise(self, t: Tensor) -> Tensor:
        return -torch.log1p(-(1 - self.eps) * t)

    def rate_noise(self, t: Tensor) -> Tensor:
        return (1 - self.eps) / (1 - (1 - self.eps) * t)

    def __call__(self, t: Tensor):
        return self.total_noise(t), self.rate_noise(t)

    @property
    def is_frequency_informed(self) -> bool:
        return False

    def per_token_weight(self, x0: Tensor) -> Optional[Tensor]:
        """Per-token weight w(c) for the Kallini §3 NELBO term.

        Returns None on the vanilla schedule — caller should skip the
        weighting branch (which keeps the smoke test free of needless
        multiply-by-ones ops at training time)."""
        return None


# ---------------------------------------------------------------------------
# Frequency-informed schedule (kallini2025freqmdlm §3)
# ---------------------------------------------------------------------------


def build_freq_weights(
    counts: np.ndarray,
    alpha: float,
    *,
    w_max: float = 20.0,
    structural_idx: Optional[list] = None,
    anchor: str = "pi_max",
) -> np.ndarray:
    """Per-vocab weight vector. Two anchor variants, both bounded in [1/w_max, w_max]
    after capping; map to the two intervention classes in plan3.md §1.4 T2.

    `anchor="pi_max"` (default, "rare-amplify"):
        w(c) = min(w_max, (π★_max / π★(c))^alpha).
        Common code at w=1; rare codes amplified up to w_max. Kallini-style.

    `anchor="pi_min"` ("down-weight"):
        w(c) = min(w_max, (π★(c) / π★_min)^(-alpha)).
        Rare code at w=1 (anchor); common codes down-weighted toward 1/w_max in
        the un-capped regime. The wk5-round-1 "broken" formula in plan §0; on
        MIMIC-III it empirically outperformed pi_max on every tail metric.

    The two differ only by a uniform multiplicative constant (π★_max/π★_min)^α
    in the un-capped regime, but they have **opposite** capping behaviour
    under `w_max ≥ 1`. Zero-count tokens are floored at π★_min so ratios are
    finite. `w_max=20` matches the ADASYN-style cap of [he2008adasyn].
    """
    counts = np.asarray(counts, dtype=np.float64).copy()
    pos_counts = counts[counts > 0]
    if pos_counts.size == 0:
        return np.ones_like(counts, dtype=np.float32)
    pi_star = counts / counts.sum()
    pi_min = pi_star[pi_star > 0].min()
    pi_max = pi_star.max()
    pi_star = np.where(pi_star > 0, pi_star, pi_min)
    if anchor == "pi_max":
        ratios = pi_max / pi_star
        w = np.power(ratios, float(alpha))
        w = np.minimum(w, float(w_max))
    elif anchor == "pi_min":
        ratios = pi_star / pi_min
        w = np.power(ratios, -float(alpha))
        w = np.minimum(w, float(w_max))
    else:
        raise ValueError(f"anchor must be 'pi_max' or 'pi_min', got {anchor!r}")
    if structural_idx is not None:
        for i in structural_idx:
            w[i] = 1.0
    return w.astype(np.float32)


class FrequencyInformedNoise(LogLinearNoise):
    """LogLinear schedule + per-token mask probability `σ(t) · w(c)`.

    Sampling cap. The per-token move chance `1 - exp(-σ(t) w(c))` (or its
    linear approximation `σ(t) w(c)` for small σ) can exceed 1 once `w(c)`
    is large. Per Kallini §3.2 we clamp at 1.0 — this is the source of the
    information loss that makes the resulting NELBO an upper bound rather
    than tight, but on rare tokens (where w is largest) the clip rate is
    low because those tokens are intrinsically rare.

    NELBO weighting. Per Kallini §3.2 / Theorem 1, the per-position
    cross-entropy in the reverse-KL term is multiplied by w(c) where c is
    the *target* token. This is exposed via `per_token_weight(x0)`; the
    trainer multiplies it into the SUBS loss term.
    """

    def __init__(
        self,
        weights: np.ndarray,
        *,
        eps: float = 1e-3,
        clip_move_chance: float = 1.0,
    ):
        super().__init__(eps=eps)
        w = np.asarray(weights, dtype=np.float32)
        if w.ndim != 1:
            raise ValueError(f"weights must be 1-D, got shape {w.shape}")
        self._weights_np = w
        self.weights = torch.from_numpy(w)  # (V,)
        self.clip_move_chance = float(clip_move_chance)

    @property
    def is_frequency_informed(self) -> bool:
        return True

    def to(self, device) -> "FrequencyInformedNoise":
        self.weights = self.weights.to(device)
        return self

    def per_token_weight(self, x0: Tensor) -> Tensor:
        """w(x0[b,l]) lookup. Caller multiplies into the SUBS NELBO."""
        return self.weights[x0]

    def move_chance_per_token(self, x0: Tensor, t: Tensor) -> Tensor:
        """Per-position mask probability `clip(1 - exp(-σ(t)·w(c)), 0, clip)`.

        `t` is (B,) or (B, 1); broadcasts over the length axis. Returns
        shape (B, L)."""
        if t.dim() == 1:
            t = t[:, None]
        sigma = self.total_noise(t)  # (B, 1)
        w = self.weights[x0]  # (B, L)
        move = 1.0 - torch.exp(-sigma * w)
        return torch.clamp(move, 0.0, self.clip_move_chance)
