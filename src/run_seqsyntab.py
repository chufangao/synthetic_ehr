"""
SeqSynTab — faithful port of tabsyn_seq_contra (sequential TabSyn with
contrastive learning on the VAE latent). Two-stage pipeline:
  Stage 1: Transformer VAE with
           - Windowed 1D-conv tokenizer + [CLS] token
           - Column-wise + row-wise transformers
           - FFT path (encode/decode in Fourier domain, gated blend with time-domain)
           - Per-timestep latents (seq_latent=True) OR pooled (seq_latent=False)
           - Loss = MSE(num) + 2nd-deriv MSE + spectral loss + CE(cat) + beta*KL
                 + (optional) InfoNCE contrastive between two augmented views
  Stage 2: EDM diffusion in the VAE latent space
           - DiTContainer (AdaLN-conditioned Transformer) when seq_latent=True
           - MLPDiffusion when seq_latent=False
           - Karras et al. Heun sampler with 2nd-order correction

Sources (read-only references):
  tabsyn_seq_contra/tabsyn/vae/main_seq.py    — VAE model + contrastive loss + train loop
  tabsyn_seq_contra/tabsyn/main.py            — diffusion model + DiT + train loop
  tabsyn_seq_contra/tabsyn/sample_seq.py      — sampler + decode

Intentional simplifications (documented):
  - Mamba backbone skipped (external dependency).
  - Multi-hot categorical features (MIMIC-3 style list-valued columns) are
    supported: pass list-valued columns via ``multicat_cols``. The reference
    uses focal loss for the multi-hot head; this port uses BCE-with-logits
    (the reference has the equivalent BCE line left commented-out alongside
    focal — mathematically a simpler stand-in).
  - patch_size padding rounded to next multiple of 16 (required for the FFT path
    when max_len is tiny).
  - Output dtype restoration: categoricals cast back to original dtypes when
    feasible; numeric cast to float; multi-hot cells emitted as Python lists
    of the original vocabulary values.

Entry point: `run(df, num_cols, cat_cols, sequence_key, sequence_index, ...,
                   multicat_cols=None) -> pd.DataFrame`.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _set_seed(rs: int) -> None:
    torch.manual_seed(rs)
    np.random.seed(rs)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rs)


def _round_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def _snapshot_cpu(module: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _save_checkpoint(path, ckpt: dict) -> None:
    """Save ``ckpt`` to ``path`` (parent dirs created). Tensors are moved to
    CPU first so the file isn't tied to the training device."""
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cpu_ckpt = {}
    for k, v in ckpt.items():
        if isinstance(v, torch.Tensor):
            cpu_ckpt[k] = v.detach().cpu()
        elif isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values()):
            cpu_ckpt[k] = {kk: vv.detach().cpu() for kk, vv in v.items()}
        else:
            cpu_ckpt[k] = v
    torch.save(cpu_ckpt, p)


def _load_checkpoint(path, device: torch.device) -> dict:
    """Load a checkpoint written by ``_save_checkpoint``. Tensors stay on CPU
    here; the run() loader moves them to ``device`` after reconstructing the
    modules they belong to."""
    return torch.load(path, map_location="cpu", weights_only=False)


# Auto-cap for `max_seq_len` when the user doesn't pass one — prevents the
# FFT decoder's Linear(d_model, d_token*max_len) and DiT pos_embed from
# blowing up on datasets like MIMIC-3 where individual sequences can have
# thousands of rows.
_DEFAULT_MAX_SEQ_LEN_CAP = 512

# Autoregressive multi-hot head — small causal transformer that emits ICD
# codes one-at-a-time per visit. BOS_ID and EOC_ID are resolved at runtime
# as n_multi_cats and n_multi_cats+1 (so they live just above the real vocab).
_AR_MH_CONFIG = {
    "d_ar": 64,
    "n_layers_ar": 1,
    "n_head_ar": 4,
    "dim_ff_ar": 256,
    "max_codes_per_visit": 32,
    "top_p": 0.9,
}


class _Permute(nn.Module):
    def __init__(self, dims: Tuple[int, ...]) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: Tensor) -> Tensor:
        return x.permute(self.dims)


class _ResNetBlock(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x: Tensor) -> Tensor:
        return self.module(x) + x


# ---------------------------------------------------------------------------
# Preprocessing: long-form DataFrame → (N, L, D) padded tensors
# ---------------------------------------------------------------------------

def _split_sequences(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    multicat_cols: Optional[List[str]] = None,
) -> Tuple[List[pd.DataFrame], List[np.ndarray], List]:
    """Group df by sequence_key, sort by sequence_index. Returns
    (per-seq feature frames, per-seq horizons array, seq_keys). Feature frames
    include num + regular cat + multi-hot columns (list-valued) when provided."""
    feat_cols = num_cols + cat_cols + (multicat_cols or [])
    temporal: List[pd.DataFrame] = []
    horizons: List[np.ndarray] = []
    keys: List = []
    for k, sub in df.groupby(sequence_key, sort=False):
        sub = sub.sort_values(sequence_index)
        horizons.append(sub[sequence_index].to_numpy())
        temporal.append(sub[feat_cols].copy().reset_index(drop=True))
        keys.append(k)
    return temporal, horizons, keys


def _fit_multihot_vocab(
    df: pd.DataFrame, multicat_cols: List[str]
) -> Tuple[List, dict, int]:
    """Build a shared vocabulary across all list-valued multi-hot cells.

    Returns (vocab, token_to_idx, F_multi) where vocab is a sorted list of
    unique values, token_to_idx maps value → int, and F_multi is the max
    number of active categories observed per cell (≥ 1)."""
    if len(multicat_cols) != 1:
        raise ValueError(
            "multicat_cols currently supports exactly one list-valued column"
        )
    col = multicat_cols[0]
    vocab_set = set()
    f_multi = 1
    for cell in df[col]:
        if cell is None:
            continue
        vals = list(cell)
        if len(vals) > f_multi:
            f_multi = len(vals)
        for v in vals:
            vocab_set.add(v)
    if not vocab_set:
        raise ValueError(
            f"multi-hot column {col!r} contains no values across the dataset"
        )
    vocab = sorted(vocab_set, key=lambda x: (isinstance(x, str), x))
    token_to_idx = {v: i for i, v in enumerate(vocab)}
    return vocab, token_to_idx, f_multi


def _visit_code_count_pool(
    df: pd.DataFrame, multicat_cols: List[str], token_to_idx: dict
) -> Tensor:
    """Per-visit in-vocabulary code-set sizes, for count-matched decoding.

    Returns a 1-D LongTensor with one entry per *non-empty* training visit
    (empty visits carry no information for a "how many codes to emit" prior and
    would only re-inject the degenerate empty-visit mode). Duplicated codes in
    a cell are de-duplicated, matching the dense multi-hot target built in
    `_compute_vae_loss` (scatter_add_ then clamp(max=1)).
    """
    col = multicat_cols[0]
    counts = []
    for cell in df[col]:
        if cell is None:
            continue
        n = len({v for v in cell if v in token_to_idx})
        if n > 0:
            counts.append(n)
    if not counts:
        counts = [1]
    return torch.tensor(counts, dtype=torch.long)


# Training objectives for the factorized multi-hot head.
#   "focal"         — legacy default: sigmoid focal loss (Lin et al.), the
#                     objective every published run of this port used. Focal is
#                     NOT a proper scoring rule: the (1-p_t)^gamma modulation
#                     re-weights each cell by a function of its own predicted
#                     probability, so the population optimum is the root of a
#                     transcendental equation with no closed form and no
#                     invertible link to the true probability. Empirically at
#                     V=6,519 / 11.82 codes-per-visit it compresses the fitted
#                     probabilities into roughly [0.013, 0.35] and inflates
#                     sum_v p_v by ~17x. Its *ranking* is fine; its
#                     probabilities are not, which is why plain Bernoulli
#                     decoding of a focal head emits ~200 codes/visit.
#   "bce_posweight" — BCEWithLogits with a positive-class weight `w`. Also not
#                     a proper scoring rule, but — unlike focal — its distortion
#                     is an exactly-known constant shift in LOGIT space:
#                         argmin_z E[-w*y*log s(z) - (1-y)*log(1-s(z))]
#                             =>  s(z*) = w*q / (w*q + 1 - q)
#                             =>  z*    = logit(q) + log(w)
#                     for any true cell probability q. So training with `w`
#                     and subtracting `log(w)` from the logits at decode time
#                     recovers a calibrated Bernoulli head in closed form. The
#                     offset is a *training constant* (a hyperparameter fixed
#                     before the first gradient step), not a sampling-time data
#                     statistic — which is the whole point: unlike
#                     `multihot_decode="topk_matched"`, no per-visit code-count
#                     information is injected at sampling time, so the model
#                     itself decides both which codes and how many.
_MULTIHOT_LOSS_MODES = ("focal", "bce_posweight")

# How the positive-class weight `w` for `multihot_loss="bce_posweight"` is
# derived from the training multi-hot targets. All schemes yield a weight whose
# log is subtracted from the logits at decode time (see `_decode_multihot`'s
# `logit_offset`), so all of them stay exactly invertible.
#
#   "global"          — DEFAULT. One scalar w = N_neg / N_pos over all real
#                       (visit x code) cells. At MIMIC-3 (V=6,519 codes, 11.82
#                       codes/visit, per-code positive rate 0.001813) this is
#                       w ~ 551, i.e. total positive and negative gradient mass
#                       are balanced 50/50 — the effect focal loss was reaching
#                       for, obtained instead with a proper-up-to-a-known-shift
#                       objective. Two properties make it the default:
#                       (a) the debias term log(w) is a SINGLE number, so the
#                           inverse map is one scalar subtraction and there is
#                           nothing per-code to estimate badly;
#                       (b) a constant logit shift is strictly monotone and
#                           identical for every code, so it cannot reorder the
#                           head's per-code prevalence ranking — the one part
#                           of the focal head that already worked is preserved
#                           bit-for-bit in the ordering sense.
#   "sqrt_global"     — w = sqrt(N_neg / N_pos) (~23.5 on MIMIC-3). A milder
#                       rebalance for the case where "global" over-drives the
#                       head (typical code sits at p ~ 0.5 pre-debias under
#                       "global", vs p ~ 0.04 here). Same one-scalar inverse.
#   "per_code_capped" — w_v = clip(n_neg_v / n_pos_v, 1, cap), capped by default
#                       at the "global" ratio. Uncapped per-code weights are the
#                       obvious textbook choice and are a trap at V=6.5k with a
#                       long tail: a code seen once in 47k visits gets
#                       w_v ~ 4.7e4 (log-offset ~ 10.8), estimated from a single
#                       positive, and full per-code balancing makes a
#                       once-observed code contribute as much gradient mass as
#                       a code in 30% of visits — which is precisely the signal
#                       the per-code prevalence metric measures. Capping at the
#                       global ratio means no code is boosted harder than under
#                       "global" while the frequent head of the vocabulary is
#                       boosted less; offered for ablation, not as the default.
#   "none"            — w = 1, i.e. plain BCE. A proper scoring rule with a
#                       zero debias offset, and the honest control: it is
#                       calibrated by construction but, at a 0.0018 positive
#                       rate, 99.8% of the gradient mass is negatives and the
#                       head tends to collapse onto the marginal.
_MULTIHOT_POS_WEIGHT_SCHEMES = ("global", "sqrt_global", "per_code_capped", "none")


def _multihot_pos_weight(
    X_multi: Tensor,
    lens: List[int],
    n_multi_cats: int,
    scheme: str = "global",
    cap: Optional[float] = None,
    chunk: int = 4096,
) -> Tuple[Tensor, Tensor, dict]:
    """Derive the `bce_posweight` positive-class weight from training targets.

    Counts positives exactly the way `_compute_vae_loss` builds its dense
    target — de-duplicated per cell (scatter_add_ then clamp(max=1)) and over
    REAL rows only (padding replicates the last real visit, so counting padded
    cells would over-weight patients with few visits).

    Returns ``(pos_weight, logit_offset, stats)``:
      * ``pos_weight``   — float tensor broadcastable against (B, L, V) logits:
                           shape ``()`` for the scalar schemes, ``(V,)`` for
                           ``per_code_capped``.
      * ``logit_offset`` — ``log(pos_weight)``, the exact quantity to subtract
                           from the head's logits to undo the tilt.
      * ``stats``        — dict of diagnostics for logging / the checkpoint.
    """
    if scheme not in _MULTIHOT_POS_WEIGHT_SCHEMES:
        raise ValueError(
            f"multihot_pos_weight must be one of {_MULTIHOT_POS_WEIGHT_SCHEMES}, "
            f"got {scheme!r}"
        )
    if n_multi_cats <= 0 or X_multi.numel() == 0 or X_multi.shape[-1] == 0:
        raise ValueError("_multihot_pos_weight requires a non-empty multi-hot target")

    L = X_multi.shape[1]
    lens_t = torch.as_tensor(list(lens), dtype=torch.long)
    real = torch.arange(L).unsqueeze(0) < lens_t.unsqueeze(1)   # (N, L)
    idx = X_multi[real]                                         # (n_cells, f_multi)
    n_cells = int(idx.shape[0])

    pos = torch.zeros(n_multi_cats, dtype=torch.float64)
    for s in range(0, n_cells, max(1, chunk)):
        blk = idx[s : s + chunk]
        valid = (blk != -1).float()
        dense = torch.zeros(blk.shape[0], n_multi_cats)
        dense.scatter_add_(1, blk.clamp(min=0), valid)
        pos += dense.clamp(max=1.0).sum(0).double()

    n_pos_total = float(pos.sum())
    n_cell_codes = float(n_cells) * float(n_multi_cats)
    if n_pos_total <= 0 or n_cells == 0:
        w_global = 1.0
    else:
        w_global = (n_cell_codes - n_pos_total) / n_pos_total

    if scheme == "none":
        pos_weight = torch.tensor(1.0, dtype=torch.float32)
    elif scheme == "global":
        w = w_global if cap is None else min(w_global, float(cap))
        pos_weight = torch.tensor(max(w, 1.0), dtype=torch.float32)
    elif scheme == "sqrt_global":
        w = math.sqrt(w_global)
        if cap is not None:
            w = min(w, float(cap))
        pos_weight = torch.tensor(max(w, 1.0), dtype=torch.float32)
    else:  # "per_code_capped"
        cap_v = float(cap) if cap is not None else max(w_global, 1.0)
        n_neg_v = float(n_cells) - pos
        w_v = n_neg_v / pos.clamp(min=1.0)
        # Codes never observed on a real row cannot be balanced; pin them at the
        # cap so they are treated like the rarest observed code rather than
        # dividing by zero.
        w_v = torch.where(pos > 0, w_v, torch.full_like(w_v, cap_v))
        pos_weight = w_v.clamp(min=1.0, max=cap_v).float()

    logit_offset = torch.log(pos_weight.clamp_min(1e-12))
    stats = {
        "scheme": scheme,
        "cap": None if cap is None else float(cap),
        "n_real_cells": n_cells,
        "n_pos_total": n_pos_total,
        "n_codes": int(n_multi_cats),
        "codes_per_cell": (n_pos_total / n_cells) if n_cells else 0.0,
        "positive_rate": (n_pos_total / n_cell_codes) if n_cell_codes else 0.0,
        "w_global": w_global,
        "pos_weight_mean": float(pos_weight.float().mean()),
        "pos_weight_min": float(pos_weight.float().min()),
        "pos_weight_max": float(pos_weight.float().max()),
        "logit_offset_mean": float(logit_offset.float().mean()),
        "n_codes_unobserved": int((pos <= 0).sum()),
    }
    return pos_weight, logit_offset, stats


# Decoding rules for the factorized ("focal") multi-hot head at sampling time.
#   "threshold"    — legacy: emit code v iff sigmoid(logit_v) > 0.5.  With
#                    V ≈ 7k codes and ≈ 11 positives per visit the per-code
#                    positive rate is ≈ 0.0016, so a sane model's per-code
#                    probabilities almost never cross 0.5 and the decoded set
#                    is empty for the large majority of visits.  Kept as the
#                    default so previously-published runs stay reproducible.
#   "bernoulli"    — sample each code independently from Bernoulli(sigmoid).
#                    Faithful to the head's generative semantics, but exposes
#                    the focal-loss calibration bias (probabilities are pulled
#                    toward the middle, so the expected count is far too high).
#   "topk_matched" — draw k from the empirical per-visit code-count
#                    distribution of the training data, then take the k codes
#                    with the highest (optionally Gumbel-perturbed) logits.
#                    Uses only the head's *ranking*, which is the part of a
#                    focal-trained head that is actually well-behaved.
_MULTIHOT_DECODE_MODES = ("threshold", "bernoulli", "topk_matched")


def _decode_multihot(
    logits: Tensor,
    mode: str,
    count_pool: Optional[Tensor] = None,
    temperature: float = 0.35,
    logit_offset: Optional[Tensor] = None,
) -> Tensor:
    """Turn (B, L, V) multi-hot logits into a (B, L, V) bool active-code mask.

    ``logit_offset`` (scalar or per-code, broadcast over the last axis) is
    SUBTRACTED from the logits first. It carries the exact analytic inverse of
    the `bce_posweight` tilt, ``log(pos_weight)`` — see `_MULTIHOT_LOSS_MODES`.
    It is a constant fixed at training time, not a sampling-time statistic of
    the data. ``None`` (the focal path) leaves the logits untouched.
    """
    if mode not in _MULTIHOT_DECODE_MODES:
        raise ValueError(
            f"multihot_decode must be one of {_MULTIHOT_DECODE_MODES}, got {mode!r}"
        )
    if logit_offset is not None:
        logits = logits - logit_offset.to(device=logits.device, dtype=logits.dtype)
    if mode == "threshold":
        return torch.sigmoid(logits) > 0.5
    if mode == "bernoulli":
        p = torch.sigmoid(logits)
        return torch.rand_like(p) < p
    if count_pool is None or count_pool.numel() == 0:
        raise ValueError("multihot_decode='topk_matched' requires a code-count pool")

    B, L, V = logits.shape
    flat = logits.reshape(B * L, V)
    pool = count_pool.to(flat.device)
    k = pool[torch.randint(pool.numel(), (B * L,), device=flat.device)]
    k = k.clamp(min=1, max=V)
    if temperature > 0:
        # Gumbel-perturbed top-k == sampling k codes without replacement from
        # softmax(logits / temperature). temperature → 0 recovers a hard top-k;
        # larger temperature trades ranking fidelity for code diversity.
        u = torch.rand_like(flat).clamp(1e-9, 1.0 - 1e-9)
        scores = flat / temperature - torch.log(-torch.log(u))
    else:
        scores = flat
    k_max = int(k.max().item())
    top_idx = scores.topk(k_max, dim=-1).indices               # (N, k_max)
    keep = torch.arange(k_max, device=flat.device).unsqueeze(0) < k.unsqueeze(1)
    active = torch.zeros(B * L, V, dtype=torch.bool, device=flat.device)
    active.scatter_(1, top_idx, keep)
    return active.view(B, L, V)


def _fit_preprocessors(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    random_state: int,
) -> Tuple[
    Optional[QuantileTransformer],
    Optional[OrdinalEncoder],
    List[int],
]:
    """Fit transformers on the pooled (row-level) DataFrame. Returns
    (num_transformer, cat_transformer, categories) where categories is the
    per-column vocabulary size EXCLUDING the END token (prepended separately)."""
    if num_cols:
        num_transformer = QuantileTransformer(
            n_quantiles=max(1, min(len(df), 1000)),
            output_distribution="normal",
            subsample=int(1e9),
            random_state=random_state,
        )
        num_transformer.fit(df[num_cols].to_numpy(dtype=np.float64))
    else:
        num_transformer = None

    if cat_cols:
        cat_transformer = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        )
        cat_transformer.fit(df[cat_cols].astype(str).to_numpy())
        categories = [len(c) for c in cat_transformer.categories_]
    else:
        cat_transformer = None
        categories = []

    return num_transformer, cat_transformer, categories


def _build_padded_tensors(
    temporal: List[pd.DataFrame],
    num_cols: List[str],
    cat_cols: List[str],
    num_transformer: Optional[QuantileTransformer],
    cat_transformer: Optional[OrdinalEncoder],
    max_seq_len: int,
    multicat_cols: Optional[List[str]] = None,
    multi_token_to_idx: Optional[dict] = None,
    f_multi: int = 0,
) -> Tuple[Tensor, Tensor, Tensor, List[int]]:
    """Build padded tensors:
        X_num   : (N, L, n_num) float
        X_cat   : (N, L, 1 + n_cat [+ 1 multi-hot placeholder]) int
        X_multi : (N, L, f_multi) int, -1-padded; shape (N, L, 0) if disabled
    The first cat column is the END indicator (0=real row, 1=padded). When
    multi-hot is enabled, a trailing placeholder cat column (all zeros) is
    appended — the tokenizer will overwrite that token slot with the pooled
    multi-hot embedding. Padding repeats the last real row."""
    n_num = len(num_cols)
    n_cat = len(cat_cols)
    has_multi = multicat_cols is not None and len(multicat_cols) > 0 and f_multi > 0
    X_num_list: List[np.ndarray] = []
    X_cat_list: List[np.ndarray] = []
    X_multi_list: List[np.ndarray] = []
    lens: List[int] = []

    for sub in temporal:
        L = len(sub)
        org_len = min(L, max_seq_len)
        lens.append(org_len)

        if n_num > 0:
            raw_num = sub[num_cols].to_numpy(dtype=np.float64)
            enc_num = num_transformer.transform(raw_num).astype(np.float32)
        else:
            enc_num = np.zeros((L, 0), dtype=np.float32)
        if n_cat > 0:
            raw_cat = sub[cat_cols].astype(str).to_numpy()
            enc_cat = cat_transformer.transform(raw_cat).astype(np.int64)
        else:
            enc_cat = np.zeros((L, 0), dtype=np.int64)

        if has_multi:
            enc_multi = np.full((L, f_multi), -1, dtype=np.int64)
            col = multicat_cols[0]
            for j, cell in enumerate(sub[col].tolist()):
                if cell is None:
                    continue
                for k_idx, v in enumerate(list(cell)[:f_multi]):
                    if v in multi_token_to_idx:
                        enc_multi[j, k_idx] = multi_token_to_idx[v]
        else:
            enc_multi = np.zeros((L, 0), dtype=np.int64)

        # truncate / pad to max_seq_len
        if org_len > 0:
            if L > max_seq_len:
                enc_num = enc_num[:max_seq_len]
                enc_cat = enc_cat[:max_seq_len]
                enc_multi = enc_multi[:max_seq_len]
            n_pad = max_seq_len - org_len
            if n_pad > 0:
                last_n = enc_num[-1:]
                last_c = enc_cat[-1:]
                enc_num = np.concatenate([enc_num, np.repeat(last_n, n_pad, axis=0)], axis=0)
                enc_cat = np.concatenate([enc_cat, np.repeat(last_c, n_pad, axis=0)], axis=0)
                if has_multi:
                    last_m = enc_multi[-1:]
                    enc_multi = np.concatenate(
                        [enc_multi, np.repeat(last_m, n_pad, axis=0)], axis=0
                    )
        else:
            enc_num = np.zeros((max_seq_len, n_num), dtype=np.float32)
            enc_cat = np.zeros((max_seq_len, n_cat), dtype=np.int64)
            if has_multi:
                enc_multi = np.full((max_seq_len, f_multi), -1, dtype=np.int64)
            n_pad = max_seq_len

        # Prepend END column: 0 for real rows, 1 for padding
        end_col = np.zeros((max_seq_len, 1), dtype=np.int64)
        if n_pad > 0:
            end_col[org_len:, 0] = 1
        enc_cat = np.concatenate([end_col, enc_cat], axis=1)

        if has_multi:
            # Append multi-hot placeholder column (all zeros) — tokenizer overwrites
            placeholder = np.zeros((max_seq_len, 1), dtype=np.int64)
            enc_cat = np.concatenate([enc_cat, placeholder], axis=1)

        X_num_list.append(enc_num)
        X_cat_list.append(enc_cat)
        if has_multi:
            X_multi_list.append(enc_multi)

    X_num = torch.from_numpy(np.stack(X_num_list, axis=0))
    X_cat = torch.from_numpy(np.stack(X_cat_list, axis=0))
    if has_multi:
        X_multi = torch.from_numpy(np.stack(X_multi_list, axis=0))
    else:
        N = len(temporal)
        X_multi = torch.zeros((N, max_seq_len, 0), dtype=torch.long)
    return X_num, X_cat, X_multi, lens


# ---------------------------------------------------------------------------
# VAE block — ported from tabsyn_seq_contra/tabsyn/vae/main_seq.py
# ---------------------------------------------------------------------------

class _PositionalEncoding(nn.Module):
    """Classical sin/cos positional encoding (main_seq.py:18-49)."""

    def __init__(self, max_len: int, embedding_dim: int) -> None:
        super().__init__()
        pe = torch.zeros(max_len, embedding_dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, embedding_dim, 2).float()
            / embedding_dim
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if embedding_dim > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, t: Tensor) -> Tensor:
        return self.pe[t]


class _WindowedTokenizer(nn.Module):
    """Port of WindowedTokenizer (main_seq.py:187-340). Depthwise 1D conv on
    numerical features, embedding lookup on categorical features, [CLS] token
    prepended along the feature axis. When ``num_multihot_layers > 0``, the
    tokenizer also owns a transformer that pools list-valued multi-hot inputs
    and overwrites the last categorical token slot (main_seq.py:251-257,
    311-332)."""

    def __init__(
        self,
        d_numerical: int,
        categories: List[int],
        d_token: int,
        window_size: int = 3,
        num_multihot_layers: int = 0,
        multihot_heads: int = 8,
    ) -> None:
        super().__init__()
        if window_size % 2 == 0:
            raise ValueError("window_size must be odd")
        self.d_numerical = d_numerical
        self.d_token = d_token
        self.categories = categories or []
        self.num_multihot_layers = num_multihot_layers

        if d_numerical > 0:
            self.numerical_conv = nn.Sequential(
                _Permute((0, 2, 1)),
                nn.Conv1d(
                    in_channels=d_numerical,
                    out_channels=d_token * d_numerical,
                    kernel_size=window_size,
                    groups=d_numerical,
                    padding="same",
                    padding_mode="replicate",
                ),
                _Permute((0, 2, 1)),
                nn.RMSNorm(d_token * d_numerical),
                _Permute((0, 2, 1)),
                nn.GELU(),
                _ResNetBlock(nn.Sequential(
                    nn.Conv1d(
                        in_channels=d_token * d_numerical,
                        out_channels=d_token * d_numerical,
                        groups=d_numerical,
                        kernel_size=window_size,
                        padding="same",
                        padding_mode="replicate",
                    ),
                    _Permute((0, 2, 1)),
                    nn.RMSNorm(d_token * d_numerical),
                    _Permute((0, 2, 1)),
                    nn.GELU(),
                )),
                _Permute((0, 2, 1)),
            )
        else:
            self.numerical_conv = None

        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1, d_token))
        nn.init.xavier_normal_(self.cls_token)

        if self.categories:
            # +1 padding slot, offsets per-column (main_seq.py:269-271). When
            # multi-hot is active, the caller appends n_multi_cats as the last
            # entry of `categories`, so category_offsets[-1] ends at the start
            # of the multi-hot vocabulary slice in the shared embedding table.
            category_offsets = torch.tensor([0] + list(self.categories[:-1])).cumsum(0)
            self.register_buffer("category_offsets", category_offsets)
            self.category_embeddings = nn.Embedding(
                sum(self.categories) + 1, d_token
            )
        else:
            self.category_offsets = None
            self.category_embeddings = None

        if num_multihot_layers > 0:
            # heads must divide d_token; fall back gracefully for tiny d_token
            n_head = max(1, min(multihot_heads, d_token))
            while d_token % n_head != 0 and n_head > 1:
                n_head -= 1
            self.multihot_transformer = nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(
                    d_model=d_token, nhead=n_head, batch_first=True,
                    activation="gelu", bias=False,
                ),
                num_layers=num_multihot_layers,
                norm=nn.RMSNorm(d_token),
            )
        else:
            self.multihot_transformer = None

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

    def forward(
        self,
        x_num: Optional[Tensor],
        x_cat: Optional[Tensor],
        x_multi: Optional[Tensor] = None,
    ) -> Tensor:
        assert x_num is not None or x_cat is not None
        x_some = x_num if x_num is not None else x_cat
        B, L = x_some.shape[0], x_some.shape[1]

        tokens = []
        cls = self.cls_token.expand(B, L, -1, -1)
        tokens.append(cls)

        if x_num is not None and self.numerical_conv is not None:
            out = self.numerical_conv(x_num)  # (B, L, d_num * d_token)
            out = out.view(B, L, self.d_numerical, self.d_token)
            tokens.append(out)

        if x_cat is not None and self.category_embeddings is not None:
            x_cat_shift = x_cat + self.category_offsets.unsqueeze(0)
            cat_tokens = self.category_embeddings(x_cat_shift)

            if (
                x_multi is not None
                and x_multi.shape[-1] > 0
                and self.multihot_transformer is not None
            ):
                # Look up embeddings for the multi-hot ids, offset into the
                # shared embedding table at category_offsets[-1] (start of the
                # multi-hot vocabulary slice). Replace -1 pad with 0 first so
                # the lookup is safe; padding is handled by src_key_padding_mask.
                pad_mask = (x_multi == -1)
                x_multi_safe = x_multi.masked_fill(pad_mask, 0)
                x_multi_shift = x_multi_safe + self.category_offsets[-1]
                x_multi_tokens = self.category_embeddings(x_multi_shift)
                Bm, Sm, Fm, Dm = x_multi_tokens.shape
                x_multi_tokens = x_multi_tokens.reshape(Bm * Sm, Fm, Dm)
                pad_mask_flat = pad_mask.reshape(Bm * Sm, Fm)
                # Guard: transformer softmax NaNs if a row is fully masked.
                # Unmask the first slot for any all-padded row; we zero those
                # contributions below.
                all_masked = pad_mask_flat.all(dim=-1)
                if all_masked.any():
                    pad_mask_flat = pad_mask_flat.clone()
                    pad_mask_flat[all_masked, 0] = False
                x_multi_tokens = self.multihot_transformer(
                    x_multi_tokens, src_key_padding_mask=pad_mask_flat
                )
                x_multi_tokens = x_multi_tokens.view(Bm, Sm, Fm, Dm)
                # Mean ONLY over valid (unmasked) query positions.
                # src_key_padding_mask masks padded keys, not padded queries,
                # so the encoder still emits an output value at padded query
                # positions (effectively "what would I be if I attended to
                # the unmasked codes"). Naive mean(dim=2) dilutes the real-
                # signal slots with that garbage — critical for MIMIC where
                # most visits have many fewer active codes than f_multi.
                valid = (~pad_mask).unsqueeze(-1).float()  # (B, S, F, 1)
                pooled_sum = (x_multi_tokens * valid).sum(dim=2)
                valid_count = valid.sum(dim=2).clamp_min(1.0)  # (B, S, 1)
                pooled = pooled_sum / valid_count
                any_valid = (~pad_mask).any(dim=-1, keepdim=True).float()
                pooled = pooled * any_valid  # zero fully-padded rows
                # Overwrite the last cat-column's token slot (the placeholder).
                cat_tokens = cat_tokens.clone()
                cat_tokens[:, :, -1, :] = pooled

            tokens.append(cat_tokens)

        return torch.cat(tokens, dim=-2)  # (B, L, 1+d_num+n_cat, d_token)


class _ARMultiHotHead(nn.Module):
    """Autoregressive multi-hot head: a small causal transformer over codes
    within each visit. Replaces the focal-loss independent-Bernoulli decoder
    with HALO-style autoregressive emission so co-occurrence is modeled
    directly.

    Shapes (V = n_multi_cats; B, L = visit batch & seq dims; K = max_codes):
      ctx:         (B, L, d_model) — row-decoder output, per visit
      train input: (B, L, K+2) ids — [BOS] + sorted_codes + [EOC] + (-100 pad)
      sample out:  (B, L, V) bool — active set per visit (multi-hot)

    Output logits via tied embedding (logit_v = h @ E.weight^T) so the head
    stays small at large V.
    """

    def __init__(
        self,
        n_multi_cats: int,
        d_model: int,
        d_ar: int = 64,
        n_layers: int = 1,
        n_head: int = 4,
        dim_ff: int = 256,
        max_codes: int = 32,
    ) -> None:
        super().__init__()
        self.V = n_multi_cats
        self.BOS = n_multi_cats
        self.EOC = n_multi_cats + 1
        self.IGNORE = -100
        self.max_codes = max_codes
        self.d_ar = d_ar
        self.n_layers = n_layers
        self.n_head = n_head
        self.code_emb = nn.Embedding(n_multi_cats + 2, d_ar)
        self.ctx_proj = nn.Linear(d_model, d_ar)
        # +2 = max BOS + K codes + EOC
        self.pos_emb = nn.Parameter(torch.zeros(1, max_codes + 2, d_ar))
        layer = nn.TransformerEncoderLayer(
            d_model=d_ar, nhead=n_head, dim_feedforward=dim_ff,
            batch_first=True, activation="gelu", bias=False,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm_out = nn.LayerNorm(d_ar)
        nn.init.xavier_uniform_(self.code_emb.weight)
        nn.init.xavier_uniform_(self.ctx_proj.weight)
        nn.init.normal_(self.pos_emb, std=0.02)

    def _build_target_seqs(self, x_multi: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
        """Build teacher-forced (input, target) sequences from x_multi.

        x_multi: (B, L, F_multi) int ids in [0, V) or -1 for pad.
        mask:    (B, L) float — 1.0 on real visits.

        Returns:
          input_ids:  (B, L, T) where T = max_codes + 2; positions [0..T-1] are
                      [BOS, c_0, c_1, ..., c_{m-1}, EOC, BOS_pad, BOS_pad, ...]
          target_ids: (B, L, T) where positions [0..T-1] are
                      [c_0, c_1, ..., c_{m-1}, EOC, IGNORE, IGNORE, ...]

        We feed input[:, :-1] and predict target[:-1] of the same length. Padded
        visits and post-EOC positions are masked via IGNORE_IDX = -100.
        """
        B, L, F_multi = x_multi.shape
        device = x_multi.device
        # Effective per-visit max codes = min(K, F_multi). x_multi has at most
        # F_multi slots per visit, so we never need more than that many AR steps.
        Kp = min(self.max_codes, F_multi)
        T = Kp + 2  # BOS + Kp + EOC
        valid = (x_multi != -1)  # (B, L, F_multi) bool
        # Sort active codes ascending; stable so ties keep position order.
        # Use a large sentinel for invalid positions so they sort to the end.
        sentinel = self.V + 10
        sorted_vals, _ = torch.where(valid, x_multi, torch.full_like(x_multi, sentinel)).sort(dim=-1)
        n_active = valid.sum(dim=-1).clamp_max(Kp)  # (B, L) — truncate at Kp
        # Take top-n_active (smallest) values per visit as the sorted code set.
        # Build a (B, L, Kp) tensor: positions [0..n_active-1] are real codes, rest BOS_pad.
        codes_K = sorted_vals[..., :Kp]  # (B, L, Kp); may include sentinel where n_active < Kp
        pos_idx = torch.arange(Kp, device=device).view(1, 1, Kp)
        is_real = pos_idx < n_active.unsqueeze(-1)  # (B, L, Kp)
        BOS_PAD = self.BOS
        codes_K = torch.where(is_real, codes_K, torch.full_like(codes_K, BOS_PAD))

        # Input: [BOS] + codes_K (real or BOS_pad) + [EOC]
        # Target: codes_K + [EOC] + [IGNORE]
        BOS = torch.full((B, L, 1), self.BOS, device=device, dtype=x_multi.dtype)
        EOC = torch.full((B, L, 1), self.EOC, device=device, dtype=x_multi.dtype)
        input_ids = torch.cat([BOS, codes_K, EOC], dim=-1)  # (B, L, T)

        # Build target: shift the real-codes mask by one to mark where to predict EOC
        # target[k] = codes_K[k] if k < n_active; target[n_active] = EOC; rest IGNORE.
        eoc_pos = n_active  # 0..Kp
        target = torch.full((B, L, T), self.IGNORE, device=device, dtype=x_multi.dtype)
        # Real-code positions
        target[..., :Kp] = torch.where(is_real, codes_K, torch.full_like(codes_K, self.IGNORE))
        # EOC at index n_active (clamp to T-1 just in case)
        idx_eoc = eoc_pos.unsqueeze(-1).clamp_max(T - 1)  # (B, L, 1)
        target.scatter_(dim=-1, index=idx_eoc, src=EOC)
        # Mask out padded visits entirely (IGNORE for the whole sequence)
        m = mask.unsqueeze(-1).bool()  # (B, L, 1)
        target = torch.where(m, target, torch.full_like(target, self.IGNORE))
        return input_ids, target

    def _causal_mask(self, T: int, device: torch.device) -> Tensor:
        return torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)

    def _forward_logits(self, input_ids: Tensor, ctx: Tensor) -> Tensor:
        """input_ids: (N, T); ctx: (N, d_model). Returns logits (N, T, V+2)."""
        N, T = input_ids.shape
        tok = self.code_emb(input_ids)  # (N, T, d_ar)
        ctx_a = self.ctx_proj(ctx).unsqueeze(1)  # (N, 1, d_ar)
        x = tok + ctx_a + self.pos_emb[:, :T, :]
        attn_mask = self._causal_mask(T, x.device)
        h = self.transformer(x, mask=attn_mask, is_causal=True)
        h = self.norm_out(h)
        logits = h @ self.code_emb.weight.t()  # (N, T, V+2)
        return logits

    def compute_loss(self, ctx: Tensor, x_multi: Tensor, mask: Tensor) -> Tensor:
        """ctx: (B, L, d_model); x_multi: (B, L, F_multi); mask: (B, L) float.
        Returns scalar mean cross-entropy over real-visit, real-code positions.
        Teacher-forced: feed input[:-1], predict target[:-1] (last EOC predicted
        from the (n_active-1)-th input).
        """
        B, L, _F = x_multi.shape
        input_ids, target = self._build_target_seqs(x_multi, mask)  # (B, L, T) each
        T = input_ids.shape[-1]  # = min(max_codes, F_multi) + 2
        # Flatten visits → batch of independent AR sequences.
        N = B * L
        flat_input = input_ids.reshape(N, T)
        flat_target = target.reshape(N, T)
        flat_ctx = ctx.reshape(N, ctx.shape[-1])

        # Use input[:-1] -> predict target[:-1] (positions 0..T-2). Position 0 is BOS;
        # we predict the first real code there. Standard offset.
        inp = flat_input[:, :-1]  # (N, T-1)
        tgt = flat_target[:, :-1]  # (N, T-1) — note: target[i] is what we predict at input[i]

        logits = self._forward_logits(inp, flat_ctx)  # (N, T-1, V+2)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tgt.reshape(-1),
            ignore_index=self.IGNORE,
            reduction="mean",
        )
        return loss

    @torch.no_grad()
    def sample(self, ctx: Tensor, top_p: float = 0.9) -> Tensor:
        """ctx: (B, L, d_model). Returns active-set tensor (B, L, V) bool.

        Per-(b, t) cell: start with [BOS], iteratively pick next code via
        nucleus sampling, mask already-emitted codes, stop on EOC.
        """
        B, L, _ = ctx.shape
        device = ctx.device
        K = self.max_codes
        N = B * L
        flat_ctx = ctx.reshape(N, ctx.shape[-1])
        seq = torch.full((N, 1), self.BOS, dtype=torch.long, device=device)
        active = torch.zeros(N, self.V, dtype=torch.bool, device=device)
        stopped = torch.zeros(N, dtype=torch.bool, device=device)

        # Naive recompute (no KV cache) — K is small (32) and one-shot, so
        # the inner forward over a 33-token seq with a 1-layer 64-dim
        # transformer is cheap enough.
        for _step in range(K + 1):  # +1 to allow EOC at the end
            T_cur = seq.shape[1]
            logits = self._forward_logits(seq, flat_ctx)  # (N, T_cur, V+2)
            last = logits[:, -1, :]  # (N, V+2)

            # Mask already-emitted codes (multi-hot semantics — no duplicates)
            # active is (N, V); BOS/EOC indices are V, V+1 — leave them un-masked.
            mask_dup = torch.zeros_like(last)
            mask_dup[:, : self.V] = active.float() * -1e9
            last = last + mask_dup

            # Nucleus sample
            probs = F.softmax(last, dim=-1)  # (N, V+2)
            sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
            cdf = sorted_probs.cumsum(dim=-1)
            keep = cdf <= top_p
            keep[..., 0] = True  # always keep top-1
            filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
            filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            choice = torch.multinomial(filtered, num_samples=1)  # (N, 1)
            nxt = sorted_idx.gather(-1, choice).squeeze(-1)  # (N,)

            # If the cell already stopped, force-emit EOC for shape stability
            nxt = torch.where(stopped, torch.full_like(nxt, self.EOC), nxt)
            new_eoc = (nxt == self.EOC) & (~stopped)
            stopped = stopped | (nxt == self.EOC)

            # Add real codes to active set (skip BOS/EOC indices)
            real_code = nxt < self.V
            update_idx = nxt.clamp(max=self.V - 1)  # safe index for scatter
            update_mask = real_code & (~stopped | new_eoc)
            # active[n, update_idx[n]] = True where update_mask[n]
            active.scatter_(
                dim=-1,
                index=update_idx.unsqueeze(-1),
                src=update_mask.unsqueeze(-1),
            )

            seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=-1)
            if stopped.all():
                break

        return active.view(B, L, self.V)


class _ConvReconstructor(nn.Module):
    """Port of ConvReconstructor (main_seq.py:52-185). 1D conv over the
    temporal axis for both numerical and (grouped) categorical reconstruction."""

    def __init__(
        self,
        d_numerical: int,
        categories: List[int],
        d_token: int,
        kernel_size: int = 3,
        n_multi_cats: int = 0,
        multihot_hidden: int = 256,
        d_model: int = 256,
        ar_multihot_head: bool = False,
        ar_max_codes_per_visit: int = 32,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.d_numerical = d_numerical
        self.categories = categories or []
        self.d_categorical = len(self.categories)
        self.d_token = d_token
        self.d_model = d_model
        # Last entry of `categories` is the multi-hot vocabulary when
        # n_multi_cats > 0. Route it to a dedicated wide head; everything else
        # stays on the grouped per-column conv.
        self.has_multihot = (
            n_multi_cats > 0
            and self.d_categorical > 0
            and self.categories[-1] == n_multi_cats
        )
        self.n_multi_cats = n_multi_cats if self.has_multihot else 0
        self.regular_categories = (
            self.categories[:-1] if self.has_multihot else self.categories
        )
        self.d_regular_cat = len(self.regular_categories)
        self.ar_multihot_head = bool(ar_multihot_head and self.has_multihot)

        if d_numerical > 0:
            self.numerical_conv = nn.Sequential(
                _Permute((0, 2, 1)),
                _ResNetBlock(nn.Sequential(
                    nn.Conv1d(
                        in_channels=d_numerical * d_token,
                        out_channels=d_numerical * d_token,
                        kernel_size=kernel_size,
                        padding="same",
                        padding_mode="replicate",
                    ),
                    _Permute((0, 2, 1)),
                    nn.RMSNorm(d_numerical * d_token),
                    _Permute((0, 2, 1)),
                    nn.GELU(),
                )),
                nn.Conv1d(
                    in_channels=d_numerical * d_token,
                    out_channels=d_numerical,
                    kernel_size=kernel_size,
                    padding="same",
                    padding_mode="replicate",
                ),
                _Permute((0, 2, 1)),
            )
        else:
            self.numerical_conv = None

        if self.d_regular_cat > 0:
            self.cat_conv = nn.Sequential(
                _Permute((0, 2, 1)),
                _ResNetBlock(nn.Sequential(
                    nn.Conv1d(
                        in_channels=self.d_regular_cat * d_token,
                        out_channels=self.d_regular_cat * d_token,
                        groups=self.d_regular_cat,
                        kernel_size=kernel_size,
                        padding="same",
                        padding_mode="replicate",
                    ),
                    _Permute((0, 2, 1)),
                    nn.RMSNorm(self.d_regular_cat * d_token),
                    _Permute((0, 2, 1)),
                    nn.GELU(),
                )),
                nn.Conv1d(
                    in_channels=self.d_regular_cat * d_token,
                    out_channels=sum(self.regular_categories),
                    kernel_size=kernel_size,
                    padding="same",
                    padding_mode="replicate",
                ),
                _Permute((0, 2, 1)),
            )
        else:
            self.cat_conv = None

        # Dedicated multi-hot head. Default: focal-loss independent-Bernoulli
        # over (d_token → 256 → V). When ar_multihot_head=True, replace with
        # an autoregressive transformer over codes per visit (HALO-style).
        if self.has_multihot and self.ar_multihot_head:
            self.multihot_head = None
            self.ar_head = _ARMultiHotHead(
                n_multi_cats=n_multi_cats,
                d_model=d_model,
                d_ar=_AR_MH_CONFIG["d_ar"],
                n_layers=_AR_MH_CONFIG["n_layers_ar"],
                n_head=_AR_MH_CONFIG["n_head_ar"],
                dim_ff=_AR_MH_CONFIG["dim_ff_ar"],
                max_codes=ar_max_codes_per_visit,
            )
        elif self.has_multihot:
            self.multihot_head = nn.Sequential(
                nn.Linear(d_token, multihot_hidden),
                nn.GELU(),
                nn.LayerNorm(multihot_hidden),
                nn.Linear(multihot_hidden, n_multi_cats),
            )
            self.ar_head = None
        else:
            self.multihot_head = None
            self.ar_head = None

        # Stashed at forward(); used by `_compute_vae_loss` and the sampler.
        self._last_ctx: Optional[Tensor] = None

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, h: Tensor, h_row: Optional[Tensor] = None) -> Tuple[Tensor, List[Tensor]]:
        B, L = h.shape[0], h.shape[1]
        h = h.view(B, L, -1, self.d_token)

        h_num = h[:, :, 1 : 1 + self.d_numerical, :]
        h_cat = h[:, :, 1 + self.d_numerical :, :]

        if self.numerical_conv is not None and self.d_numerical > 0:
            h_num_flat = h_num.reshape(B, L, self.d_numerical * self.d_token)
            recon_num = self.numerical_conv(h_num_flat)
        else:
            recon_num = torch.zeros(B, L, 0, device=h.device)

        if self.cat_conv is not None and self.d_regular_cat > 0:
            h_reg = h_cat[:, :, : self.d_regular_cat, :]
            h_reg_flat = h_reg.reshape(B, L, self.d_regular_cat * self.d_token)
            recon_cat_flat = self.cat_conv(h_reg_flat)
            recon_cat = list(torch.split(recon_cat_flat, self.regular_categories, dim=-1))
        else:
            recon_cat = []

        # Append the multi-hot logits last so the loss code at `idx == last_idx`
        # still picks them up as the multi-hot head.
        if self.ar_multihot_head and self.ar_head is not None:
            # Stash the row-decoder output (d_model-wide context) for the
            # AR head's loss and sampling. NOT detached — gradients flow back
            # through the row decoder during training.
            self._last_ctx = h_row
            # Sentinel zero tensor of the right shape so downstream length
            # checks (idx == last_idx) and code at run() that indexes recon_cat[-1]
            # continue to work bit-for-bit during training. The actual loss is
            # computed in _compute_vae_loss via ar_head.compute_loss(_last_ctx, ...).
            recon_cat.append(
                torch.zeros(B, L, self.n_multi_cats, device=h.device, dtype=h.dtype)
            )
        elif self.multihot_head is not None:
            h_multi = h_cat[:, :, -1, :]  # (B, L, d_token)
            recon_cat.append(self.multihot_head(h_multi))

        return recon_num, recon_cat


class _ModelVAE(nn.Module):
    """Port of Model_VAE (main_seq.py:358-670). Tokenizer + column+row
    Transformers + (optional) FFT encoder/decoder + ConvReconstructor."""

    def __init__(
        self,
        d_numerical: int,
        categories: List[int],
        num_layers: int,
        d_token: int,
        max_len: int,
        d_model: int = 256,
        d_embed: int = 16,
        n_head: int = 1,
        seq_latent: bool = True,
        use_fft: bool = True,
        no_col_encoder: bool = False,
        num_multihot_layers: int = 0,
        n_multi_cats: int = 0,
        multihot_hidden: int = 256,
        ar_multihot_head: bool = False,
        ar_max_codes_per_visit: int = 32,
    ) -> None:
        super().__init__()
        self.d_numerical = d_numerical
        self.categories = categories or []
        self.max_len = max_len
        self.d_token = d_token
        self.d_model = d_model
        self.d_embed = d_embed
        self.seq_latent = seq_latent
        self.use_fft = use_fft and d_numerical > 0
        self.no_col_encoder = no_col_encoder
        self.n_features = 1 + d_numerical + len(self.categories)  # +1 for [CLS]
        self.input_d = d_token * self.n_features

        self.Tokenizer = _WindowedTokenizer(
            d_numerical, self.categories, d_token,
            num_multihot_layers=num_multihot_layers,
        )
        self.Reconstructor = _ConvReconstructor(
            d_numerical, self.categories, d_token,
            n_multi_cats=n_multi_cats, multihot_hidden=multihot_hidden,
            d_model=d_model,
            ar_multihot_head=ar_multihot_head,
            ar_max_codes_per_visit=ar_max_codes_per_visit,
        )

        # Column + row transformers
        self.encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_head, batch_first=True,
                activation="gelu", bias=False,
            ),
            num_layers=num_layers,
            norm=nn.RMSNorm(d_model),
        )
        self.encoder_tokens = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=d_token, nhead=n_head, batch_first=True,
                activation="gelu", bias=False,
            ),
            num_layers=2,
            norm=nn.RMSNorm(d_token),
        )
        self.decoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_head, batch_first=True,
                activation="gelu", bias=False,
            ),
            num_layers=num_layers,
            norm=nn.RMSNorm(d_model),
        )

        # FFT encoder / decoder over numerical sequence
        if self.use_fft:
            self.fft_encoder = self._make_conv_encoder(d_numerical * 2, d_model)
            self.fft_decoder = self._make_conv_decoder(
                d_model, d_numerical * 2, max_len, d_token
            )
            self.gate_layer = nn.Sequential(
                nn.Linear(d_model, d_numerical),
                nn.Sigmoid(),
            )
        else:
            self.fft_encoder = None
            self.fft_decoder = None
            self.gate_layer = None

        self.token_proj = nn.Sequential(
            _ResNetBlock(nn.Sequential(nn.Linear(self.input_d, self.input_d), nn.GELU())),
            nn.Linear(self.input_d, d_model),
        )
        self.pos_enc_col = _PositionalEncoding(max_len=self.n_features + 1, embedding_dim=d_token)
        self.pos_enc_row = _PositionalEncoding(max_len=max_len, embedding_dim=d_model)

        self.encoder_mu = nn.Sequential(
            nn.RMSNorm(d_model),
            _ResNetBlock(nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())),
            nn.Linear(d_model, d_embed),
        )
        self.encoder_logvar = nn.Sequential(
            nn.RMSNorm(d_model),
            _ResNetBlock(nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())),
            nn.Linear(d_model, d_embed),
        )

        if seq_latent:
            self.decoder_proj = nn.Sequential(nn.Linear(d_embed, d_model))
            self.decoder_proj2 = None
        else:
            self.decoder_proj = nn.Sequential(
                nn.Linear(d_embed, d_token * max_len), nn.GELU()
            )
            self.decoder_proj2 = nn.Linear(d_token, d_model)

        self.decoder_token_proj = nn.Sequential(
            nn.RMSNorm(d_model),
            _ResNetBlock(nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())),
            nn.Linear(d_model, self.input_d),
        )

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def _make_conv_encoder(d_numerical: int, d_model: int, kernel_size: int = 3) -> nn.Module:
        seq = nn.Sequential(
            nn.Conv1d(d_numerical, d_model, kernel_size=kernel_size, padding="same", padding_mode="replicate"),
            nn.GELU(),
            _ResNetBlock(nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding="same", padding_mode="replicate"),
                _Permute((0, 2, 1)),
                nn.RMSNorm(d_model),
                _Permute((0, 2, 1)),
                nn.GELU(),
            )),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
        )
        return seq

    @staticmethod
    def _make_conv_decoder(d_model: int, d_numerical: int, max_len: int, hid_dim: int, kernel_size: int = 3) -> nn.Module:
        seq = nn.Sequential(
            nn.RMSNorm(d_model),
            nn.Linear(d_model, hid_dim * max_len),
            nn.Unflatten(1, (hid_dim, max_len)),
            nn.Conv1d(hid_dim, d_model, kernel_size=kernel_size, padding="same", padding_mode="replicate"),
            nn.GELU(),
            _ResNetBlock(nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding="same", padding_mode="replicate"),
                _Permute((0, 2, 1)),
                nn.RMSNorm(d_model),
                _Permute((0, 2, 1)),
                nn.GELU(),
            )),
            nn.Conv1d(d_model, d_numerical, kernel_size=kernel_size, padding="same", padding_mode="replicate"),
        )
        return seq

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def encode(
        self,
        x_num: Optional[Tensor],
        x_cat: Optional[Tensor],
        x_multi: Optional[Tensor] = None,
        mu_only: bool = True,
    ):
        x = self.Tokenizer(x_num, x_cat, x_multi)
        B, L, F_, Dt = x.shape

        if self.no_col_encoder:
            x_cols = self.token_proj(x.reshape(B, L, F_ * Dt))
        else:
            col_enc = self.pos_enc_col(torch.arange(F_, device=x.device))
            x_flat = (x + col_enc.unsqueeze(0).unsqueeze(0)).reshape(B * L, F_, Dt)
            x_flat = self.encoder_tokens(x_flat)
            x_cols = self.token_proj(x_flat.reshape(B, L, F_ * Dt))

        row_enc = self.pos_enc_row(torch.arange(L, device=x.device))
        x_rows = self.encoder(x_cols + row_enc.unsqueeze(0))

        if self.use_fft and x_num is not None:
            fft_out = torch.fft.rfft(x_num, dim=1)
            fft_out = torch.fft.fftshift(fft_out, dim=1)
            real_part = fft_out.real.permute(0, 2, 1)
            imag_part = fft_out.imag.permute(0, 2, 1)
            real_imag = torch.cat([real_part, imag_part], dim=1)
            fft_embed = self.fft_encoder(real_imag)
            x_rows = x_rows + fft_embed.unsqueeze(1)

        if self.seq_latent:
            mu_z = self.encoder_mu(x_rows)
            logvar_z = self.encoder_logvar(x_rows)
        else:
            mu_z = self.encoder_mu(x_rows[:, 0:1, :])
            logvar_z = self.encoder_logvar(x_rows[:, 0:1, :])

        if mu_only:
            return mu_z
        z = self.reparameterize(mu_z, logvar_z)
        return z, mu_z, logvar_z

    def decode(self, z: Tensor) -> Tuple[Tensor, List[Tensor]]:
        if self.seq_latent:
            h = self.decoder_proj(z)
        else:
            h = self.decoder_proj(z)  # (B, d_token * max_len)
            h = h.view(h.shape[0], self.max_len, self.d_token)
            h = self.decoder_proj2(h)
        h1 = self.decoder(h)
        h2 = self.decoder_token_proj(h1)
        recon_num_resid, recon_cat = self.Reconstructor(h2, h_row=h1)

        if self.use_fft and self.fft_decoder is not None:
            fft_recon = self.fft_decoder(h1.mean(dim=1))  # (B, 2 * d_num, max_len)
            real_r, imag_r = torch.chunk(fft_recon, 2, dim=1)
            real_p = real_r.permute(0, 2, 1)
            imag_p = imag_r.permute(0, 2, 1)
            complex_fft = torch.complex(real_p, imag_p)
            complex_fft = torch.fft.ifftshift(complex_fft, dim=1)
            fft_time = torch.fft.irfft(complex_fft, n=self.max_len, dim=1)
            fft_time = fft_time[:, : self.max_len, :]
            gate = self.gate_layer(h1.mean(dim=1)).unsqueeze(1)
            recon_num = fft_time * gate + recon_num_resid * (1 - gate)
        else:
            recon_num = recon_num_resid
        return recon_num, recon_cat

    def forward(
        self,
        x_num: Optional[Tensor],
        x_cat: Optional[Tensor],
        x_multi: Optional[Tensor] = None,
    ):
        z, mu_z, logvar_z = self.encode(x_num, x_cat, x_multi, mu_only=False)
        recon_num, recon_cat = self.decode(z)
        return recon_num, recon_cat, mu_z, logvar_z


# ---------------------------------------------------------------------------
# Losses (ported from main_seq.py)
# ---------------------------------------------------------------------------

def _spectral_loss(x: Tensor, x_recon: Tensor, cutoff_fraction: float = 0.2) -> Tensor:
    fft_x = torch.fft.rfft(x, dim=1)
    fft_r = torch.fft.rfft(x_recon, dim=1)
    n_freq = fft_x.shape[1]
    keep_n = int(n_freq * (1 - cutoff_fraction))
    mask = torch.zeros_like(fft_x.real)
    mask[:, :keep_n, :] = 1.0
    real_e = (fft_x.real - fft_r.real).abs()
    imag_e = (fft_x.imag - fft_r.imag).abs()
    return (real_e * mask).mean() + (imag_e * mask).mean()


def _sigmoid_focal_loss(
    logits: Tensor,
    target: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> Tensor:
    """Per-cell sigmoid focal loss (Lin et al.), reduction='none'."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1.0 - p) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return alpha_t * (1.0 - p_t).pow(gamma) * bce


def _compute_vae_loss(
    x_num: Tensor,
    x_cat: Tensor,
    recon_num: Tensor,
    recon_cat: List[Tensor],
    mu_z: Tensor,
    logvar_z: Tensor,
    x_multi: Optional[Tensor] = None,
    n_multi_cats: int = 0,
    multihot_loss_weight: float = 5.0,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    multihot_loss: str = "focal",
    multihot_pos_weight: Optional[Tensor] = None,
    ar_head: Optional[nn.Module] = None,
    ar_ctx: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute (mse_loss, ce_loss, kld_loss) — structurally ported from
    compute_loss_seq (main_seq.py:742-824) but with four reference-mask flaws
    corrected:

      (1) 2nd-derivative loss is computed on the UNMASKED tensors (pad rows
          replicate the last real row, so derivatives there are naturally 0)
          with a triple-conjunction pad mask so spurious real→pad boundary
          spikes don't leak in. The reference zero-masks before diff, which
          injects a discontinuity at t = real_len-1.

      (2) Spectral loss is computed on UNMASKED tensors — pad rows are flat
          (last-row-replicated), so the FFT sees no artificial discontinuity.
          The reference passes zero-masked tensors, which introduces a step
          at the pad boundary and spectral leakage.

      (3) MSE and 2nd-deriv denominators use mask.sum()*D (and the triple-
          conjunction mask sum for the 2nd derivative) so shorter sequences
          aren't artificially down-weighted. The reference uses .mean() over
          B*L*D, which dilutes per-step MSE by the pad fraction.

      (4) KL is time-masked when seq_latent=True so padded latent positions
          don't consume reg budget. The reference reduces .mean() over all
          time, regularizing padded positions to N(0, I) pointlessly.

    Multi-hot head: last entry of ``recon_cat`` is sigmoid focal loss against a
    dense (B, L, n_multi_cats) target built from ``x_multi`` (``-1``-padded
    active indices). Three changes vs the prior BCE port: (a) focal loss
    (alpha=focal_alpha, gamma=focal_gamma) so a 6,956-way head with a handful
    of positives per visit isn't dragged toward all-negative; (b) masked-mean
    pattern (sum focal*mask / mask_real_mass*n_codes), so padded cells don't
    inflate the denominator; (c) the multi-hot term is summed in with its own
    ``multihot_loss_weight`` instead of being averaged together with the small-
    cardinality CE columns at equal weight.

    ``multihot_loss="bce_posweight"`` swaps the focal term for
    ``BCEWithLogits(pos_weight=multihot_pos_weight)`` — see
    `_MULTIHOT_LOSS_MODES` for why (focal is not a proper scoring rule; the
    pos-weighted BCE is proper up to an exactly-known constant logit offset
    ``log(pos_weight)``, which `_decode_multihot` subtracts back off).

    Reduction differs between the two by design. Focal keeps the historical
    masked-mean over ``real_cells * V``. The pos-weighted BCE divides by the
    *weight mass actually applied* — ``sum over real cells of
    (pos_weight*target + (1-target))`` — i.e. it is a weighted MEAN of per-cell
    BCE values, the same convention `nn.CrossEntropyLoss(weight=...)` uses with
    ``reduction='mean'``. Without it the term would scale with ``pos_weight``
    itself (~551x on MIMIC-3) and silently swamp every other head. The
    normaliser does not depend on the logits, so it rescales the objective by a
    positive constant and leaves the population optimum — and therefore the
    ``log(pos_weight)`` inverse — exactly intact.
    """
    if multihot_loss not in _MULTIHOT_LOSS_MODES:
        raise ValueError(
            f"multihot_loss must be one of {_MULTIHOT_LOSS_MODES}, got {multihot_loss!r}"
        )
    mask = (x_cat[:, :, 0] != 1).float()  # (B, L) — 1.0 on real rows
    has_num = x_num.shape[-1] > 0
    n_recon_cat = len(recon_cat)
    has_multi = n_multi_cats > 0 and x_multi is not None and x_multi.shape[-1] > 0

    if has_num:
        D_num = x_num.shape[-1]
        m1 = mask.unsqueeze(-1)  # (B, L, 1)

        # (3) masked mean: sum over real positions only, divided by real-mass.
        err_val = (x_num - recon_num).pow(2) * m1
        denom_val = mask.sum().clamp_min(1.0) * D_num
        mse_values = err_val.sum() / denom_val

        # (1) derivatives on UNMASKED tensors + triple-conjunction mask.
        if x_num.shape[1] >= 3:
            first_d = x_num[:, 1:, :] - x_num[:, :-1, :]
            first_dr = recon_num[:, 1:, :] - recon_num[:, :-1, :]
            second_d = first_d[:, 1:, :] - first_d[:, :-1, :]
            second_dr = first_dr[:, 1:, :] - first_dr[:, :-1, :]
            m2 = (mask[:, :-2] * mask[:, 1:-1] * mask[:, 2:]).unsqueeze(-1)
            err_d = (second_dr - second_d).pow(2) * m2
            denom_d = m2.sum().clamp_min(1.0) * D_num
            mse_d = err_d.sum() / denom_d
        else:
            mse_d = torch.zeros((), device=x_num.device)

        # (2) spectral loss on unmasked tensors — pad rows are flat so no
        # artificial boundary step.
        spec = _spectral_loss(x_num, recon_num, cutoff_fraction=0.2)
        mse_loss = 0.34 * mse_values + 0.33 * mse_d + 0.33 * spec
    else:
        mse_loss = torch.zeros((), device=x_cat.device)

    ce_loss_fn = nn.CrossEntropyLoss(reduction="mean")
    ce_loss = torch.zeros((), device=x_cat.device)
    multi_loss = torch.zeros((), device=x_cat.device)
    n_ce_heads = 0
    last_idx = n_recon_cat - 1
    if n_recon_cat > 0:
        for idx, logits in enumerate(recon_cat):
            if has_multi and idx == last_idx:
                if ar_head is not None and ar_ctx is not None:
                    # Autoregressive head: cross-entropy over teacher-forced
                    # code sequences. The (B, L, V) logits in `recon_cat[-1]`
                    # are a sentinel zero tensor under the AR head — the real
                    # work is `ar_head.compute_loss(ctx, x_multi, mask)`.
                    multi_loss = ar_head.compute_loss(ar_ctx, x_multi, mask)
                else:
                    # Multi-hot head: dense (B, L, n_multi_cats) target from x_multi.
                    # scatter_add_ (not scatter_) is required here — scatter_ would
                    # let padded slots (clamped to idx 0) overwrite a genuine active
                    # code at idx 0 back to zero. scatter_add_ accumulates 1.0 at
                    # active positions; padded slots add 0 to idx 0 (no-op). Clamp
                    # caps collisions (duplicate active codes).
                    valid = (x_multi != -1).float()
                    safe_idx = x_multi.clamp(min=0)
                    target = torch.zeros_like(logits)
                    target.scatter_add_(dim=-1, index=safe_idx, src=valid)
                    target = target.clamp(max=1.0)
                    m = mask.unsqueeze(-1)  # (B, L, 1)
                    if multihot_loss == "bce_posweight":
                        pw = multihot_pos_weight
                        if pw is None:
                            pw = torch.ones((), device=logits.device)
                        pw = pw.to(device=logits.device, dtype=logits.dtype)
                        per_cell = F.binary_cross_entropy_with_logits(
                            logits, target, pos_weight=pw, reduction="none"
                        )  # (B, L, n_multi_cats)
                        # Weighted MEAN: divide by the weight mass, not the raw
                        # cell count (see the docstring). Constant w.r.t. logits.
                        w_mass = (
                            ((pw * target + (1.0 - target)) * m).sum().clamp_min(1.0)
                        )
                        multi_loss = (per_cell * m).sum() / w_mass
                    else:
                        focal_per_cell = _sigmoid_focal_loss(
                            logits, target, alpha=focal_alpha, gamma=focal_gamma
                        )  # (B, L, n_multi_cats)
                        denom = mask.sum().clamp_min(1.0) * logits.shape[-1]
                        multi_loss = (focal_per_cell * m).sum() / denom
                continue
            if idx > 0:
                preds = logits * mask.unsqueeze(-1)
                targets = x_cat[:, :, idx] * mask.long()
            else:  # END — no mask
                preds = logits
                targets = x_cat[:, :, idx]
            ce_loss = ce_loss + ce_loss_fn(
                preds.reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )
            n_ce_heads += 1
        if n_ce_heads > 0:
            ce_loss = ce_loss / n_ce_heads * 2
        ce_loss = ce_loss + multihot_loss_weight * multi_loss
        mse_loss = mse_loss / n_recon_cat

    # (4) KL: time-mask padded latent positions when seq_latent=True.
    temp = 1 + logvar_z - mu_z.pow(2) - logvar_z.exp()  # (B, T_lat, d_embed)
    if temp.shape[1] == mask.shape[1]:
        m_kl = mask.unsqueeze(-1)  # (B, L, 1)
        denom_kl = m_kl.sum().clamp_min(1.0) * temp.shape[-1]
        kld_loss = -0.5 * (temp * m_kl).sum() / denom_kl
    else:
        # pooled latent (seq_latent=False): T_lat=1, no time dim to mask.
        kld_loss = -0.5 * temp.mean()
    return mse_loss, ce_loss, kld_loss


def _sample_one_view(
    b_num: Tensor,
    b_cat: Tensor,
    b_lens: List[int],
    b_multi: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Sample a random subsequence per batch element (main_seq.py:889-920).

    Also clones and pad-replicates ``b_multi`` when provided so the multi-hot
    input tracks the view's truncation."""
    B = b_num.shape[0]
    view_nums = b_num.clone()
    view_cats = b_cat.clone()
    view_multi = b_multi.clone() if b_multi is not None else None
    for i in range(B):
        L_i = max(1, int(b_lens[i]))
        vl = int(torch.randint(low=1, high=L_i + 1, size=(1,)).item())
        vs = int(torch.randint(low=0, high=L_i - vl + 1, size=(1,)).item())
        view_nums[i, :vl] = b_num[i, vs : vs + vl]
        view_nums[i, vl:] = view_nums[i, vl - 1]
        view_cats[i, :vl] = b_cat[i, vs : vs + vl]
        view_cats[i, vl:] = view_cats[i, vl - 1]
        view_cats[i, vl:, 0] = 1  # END
        if view_multi is not None:
            view_multi[i, :vl] = b_multi[i, vs : vs + vl]
            view_multi[i, vl:] = view_multi[i, vl - 1]
    return view_nums, view_cats, view_multi


def _info_nce_loss(
    model: _ModelVAE,
    b_num: Tensor,
    b_cat: Tensor,
    b_lens: List[int],
    b_multi: Optional[Tensor] = None,
    temperature: float = 0.1,
) -> Tensor:
    """InfoNCE between a random subsequence view and the full sequence
    (main_seq.py:922-981)."""
    v1_num, v1_cat, v1_multi = _sample_one_view(b_num, b_cat, b_lens, b_multi)
    v2_num, v2_cat, v2_multi = b_num, b_cat, b_multi

    has_num = b_num.shape[-1] > 0
    has_cat = b_cat.shape[-1] > 0
    z1 = model.encode(
        v1_num if has_num else None,
        v1_cat if has_cat else None,
        v1_multi if v1_multi is not None and v1_multi.shape[-1] > 0 else None,
        mu_only=True,
    )
    z2 = model.encode(
        v2_num if has_num else None,
        v2_cat if has_cat else None,
        v2_multi if v2_multi is not None and v2_multi.shape[-1] > 0 else None,
        mu_only=True,
    )

    m1 = (v1_cat[:, :, 0] != 1).unsqueeze(-1).float()
    m2 = (v2_cat[:, :, 0] != 1).unsqueeze(-1).float()
    m1_sum = m1.sum(dim=1).clamp_min(1.0)
    m2_sum = m2.sum(dim=1).clamp_min(1.0)

    if z1.shape[1] != m1.shape[1]:
        z1p = z1.mean(dim=1)
        z2p = z2.mean(dim=1)
    else:
        z1p = (z1 * m1).sum(dim=1) / m1_sum
        z2p = (z2 * m2).sum(dim=1) / m2_sum

    f1 = F.normalize(z1p, dim=1)
    f2 = F.normalize(z2p, dim=1)
    logits = torch.matmul(f1, f2.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return loss


# ---------------------------------------------------------------------------
# Diffusion block — ported from tabsyn_seq_contra/tabsyn/main.py
# ---------------------------------------------------------------------------

_SIGMA_MIN = 0.002
_SIGMA_MAX = 80.0
_RHO = 7.0
_S_CHURN = 1.0
_S_MIN = 0.0
_S_MAX = float("inf")
_S_NOISE = 1.0


class _PositionalEmbedding(nn.Module):
    def __init__(self, num_channels: int, max_positions: int = 10000) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions

    def forward(self, x: Tensor) -> Tensor:
        freqs = torch.arange(0, self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2)
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)


class _MLPDiffusion(nn.Module):
    """Port of MLPDiffusion (tabsyn/main.py:75-128) — used when seq_len == 1
    (pooled latents). Flattens (B, T, D) → (B, T*D) internally."""

    def __init__(self, d_in: int, dim_t: int = 512, sequential_latents: bool = True) -> None:
        super().__init__()
        self.dim_t = dim_t
        self.sequential_latents = sequential_latents
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            _ResNetBlock(nn.Linear(dim_t * 2, dim_t * 2)),
            nn.SiLU(),
            _ResNetBlock(nn.Linear(dim_t * 2, dim_t * 2)),
            nn.SiLU(),
            nn.Linear(dim_t * 2, d_in),
        )
        self.map_noise = _PositionalEmbedding(dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t)
        )
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.kaiming_normal_(p)
            else:
                nn.init.zeros_(p)

    def forward(self, x: Tensor, noise_labels: Tensor) -> Tensor:
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
        emb = self.time_embed(emb)
        if self.sequential_latents:
            shape = x.shape
            x = x.view(x.shape[0], -1)
        x = self.proj(x) + emb
        x = self.mlp(x)
        if self.sequential_latents:
            x = x.view(shape)
        return x


class _DiTEncoderLayer(nn.TransformerEncoderLayer):
    """Port of DiTEncoderLayer (tabsyn/main.py:131-203): AdaLN modulation."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048,
                 dropout: float = 0.1, activation: str = "gelu", layer_norm_eps: float = 1e-5,
                 batch_first: bool = True) -> None:
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation,
                         layer_norm_eps, batch_first)
        self.norm1.elementwise_affine = False
        self.norm2.elementwise_affine = False
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    @staticmethod
    def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, src: Tensor, timestep_emb: Tensor,
                src_mask=None, src_key_padding_mask=None, **_) -> Tensor:
        chunks = self.adaLN_modulation(timestep_emb).chunk(6, dim=1)
        sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = chunks
        x_norm = self._modulate(self.norm1(src), sh_msa, sc_msa)
        attn, _ = self.self_attn(x_norm, x_norm, x_norm,
                                 attn_mask=src_mask,
                                 key_padding_mask=src_key_padding_mask,
                                 need_weights=False)
        src = src + g_msa.unsqueeze(1) * self.dropout1(attn)
        x_norm = self._modulate(self.norm2(src), sh_mlp, sc_mlp)
        mlp = self.linear2(self.dropout(self.activation(self.linear1(x_norm))))
        src = src + g_mlp.unsqueeze(1) * self.dropout2(mlp)
        return src


class _DiTContainer(nn.Module):
    """Port of DiTContainer (tabsyn/main.py:215-280)."""

    def __init__(self, d_in: int, d_model: int = 512, nhead: int = 8,
                 num_layers: int = 4, max_len: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.map_noise = _PositionalEmbedding(d_model)
        self.time_embed = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.input_proj = nn.Linear(d_in, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.layers = nn.ModuleList([
            _DiTEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(d_model, d_in)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: Tensor, noise_labels: Tensor) -> Tensor:
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
        t_emb = emb + self.time_embed(emb)
        x = self.input_proj(x) + self.pos_embed[:, : x.shape[1], :]
        for layer in self.layers:
            x = layer(x, t_emb)
        x = self.output_proj(x)
        return x


class _Precond(nn.Module):
    def __init__(self, denoise_fn: nn.Module,
                 sigma_min: float = 0.0, sigma_max: float = float("inf"),
                 sigma_data: float = 0.5) -> None:
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        x = x.to(torch.float32)
        # Always treat as sequential (B, T, D): sigma → (B, 1, 1)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1)
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        F_x = self.denoise_fn_F((c_in * x).to(torch.float32), c_noise.flatten())
        return c_skip * x + c_out * F_x.to(torch.float32)

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)


class _FMWrapper(nn.Module):
    """Pass-through wrapper for flow matching: the network output is
    interpreted directly as the velocity v_θ(x_t, t). No EDM-style
    preconditioning. Mirrors _Precond's external (x, t) signature so the
    loss/sampler look symmetric to the EDM ones."""

    def __init__(self, denoise_fn: nn.Module) -> None:
        super().__init__()
        self.denoise_fn_F = denoise_fn

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.denoise_fn_F(x.to(torch.float32), t.flatten().to(torch.float32))


class _EDMLoss:
    def __init__(self, P_mean: float = -1.2, P_std: float = 1.2, sigma_data: float = 0.5) -> None:
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, denoise_fn: nn.Module, data: Tensor) -> Tensor:
        # data: (B, T, D)
        rnd = torch.randn(data.shape[0], device=data.device)
        sigma = (rnd * self.P_std + self.P_mean).exp()
        sigma_bt = sigma.unsqueeze(1)        # (B, 1)
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        weight_bt = weight.unsqueeze(1)
        noise = torch.randn_like(data) * sigma_bt.unsqueeze(1)
        D_yn = denoise_fn(data + noise, sigma)
        loss = weight_bt.unsqueeze(1) * ((D_yn - data) ** 2)
        return loss


class _FMLoss:
    """Conditional flow matching with linear interpolant (Lipman et al., 2023).

    t=0 → data, t=1 → noise; x_t = (1-t)*data + t*noise; target = noise - data.
    Returns a per-element MSE tensor matching _EDMLoss's call shape, so the
    existing `loss(net, x).mean(-1).mean()` site is a drop-in."""

    def __init__(self, eps: float = 1e-3) -> None:
        self.eps = eps

    def __call__(self, net: nn.Module, data: Tensor) -> Tensor:
        # data: (B, T, D)
        B = data.shape[0]
        t = torch.rand(B, device=data.device) * (1.0 - 2 * self.eps) + self.eps
        t_b = t.view(-1, 1, 1)
        noise = torch.randn_like(data)
        x_t = (1.0 - t_b) * data + t_b * noise
        target = noise - data
        pred = net(x_t, t)
        return (pred - target) ** 2


@torch.no_grad()
def _edm_sample(net: _Precond, num_samples: int, dim: int, seq_len: int,
                num_steps: int, device: torch.device,
                seed_latents: Optional[Tensor] = None,
                seed_strength: float = 0.0) -> Tensor:
    """Heun-2 sampler. With ``seed_latents`` + ``seed_strength`` > 0, runs
    SDEdit-style partial diffusion: pick real (normalized) training latents,
    add noise at sigma corresponding to a truncated trajectory, and run only
    the tail of the reverse process. ``seed_strength=0`` reproduces the
    original noise-only sampler bit-for-bit (start_idx=0, no data anchor).
    ``seed_strength=1`` short-circuits to returning the seed latents directly
    (autoencoder upper bound)."""
    step_idx = torch.arange(num_steps, dtype=torch.float32, device=device)

    sig_min = max(_SIGMA_MIN, net.sigma_min)
    sig_max = min(_SIGMA_MAX, net.sigma_max)
    t_steps = (
        sig_max ** (1 / _RHO)
        + step_idx / max(num_steps - 1, 1) * (sig_min ** (1 / _RHO) - sig_max ** (1 / _RHO))
    ) ** _RHO
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    use_seed = seed_latents is not None and seed_strength > 0.0
    if use_seed and seed_strength >= 1.0:
        idx = torch.randint(0, seed_latents.shape[0], (num_samples,), device=device)
        return seed_latents[idx].to(device, dtype=torch.float32)

    start_idx = int(round(seed_strength * (num_steps - 1))) if use_seed else 0
    start_idx = max(0, min(start_idx, num_steps - 1))

    if use_seed:
        idx = torch.randint(0, seed_latents.shape[0], (num_samples,), device=device)
        x_data = seed_latents[idx].to(device, dtype=torch.float32)
        sigma_start = t_steps[start_idx]
        x_next = x_data + sigma_start * torch.randn_like(x_data)
    else:
        latents = torch.randn([num_samples, seq_len, dim], device=device)
        x_next = latents.to(torch.float32) * t_steps[0]

    for i in range(start_idx, num_steps):
        t_cur, t_next = t_steps[i], t_steps[i + 1]
        x_cur = x_next
        t_cur_f = float(t_cur)
        gamma = min(_S_CHURN / num_steps, math.sqrt(2) - 1) if _S_MIN <= t_cur_f <= _S_MAX else 0.0
        t_hat = net.round_sigma(t_cur + gamma * t_cur)
        x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * _S_NOISE * torch.randn_like(x_cur)
        denoised = net(x_hat, t_hat).to(torch.float32)
        d_cur = (x_hat - denoised) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur
        if i < num_steps - 1:
            denoised = net(x_next, t_next).to(torch.float32)
            d_prime = (x_next - denoised) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next


@torch.no_grad()
def _fm_sample(net: _FMWrapper, num_samples: int, dim: int, seq_len: int,
               num_steps: int, device: torch.device, eps: float = 1e-3,
               seed_latents: Optional[Tensor] = None,
               seed_strength: float = 0.0) -> Tensor:
    """Euler integration of the CFM ODE dx/dt = v_θ(x, t) from t=1 (noise)
    to t=eps (data side). With ``seed_latents`` + ``seed_strength`` > 0,
    starts the integration at t = 1 - seed_strength (clamped to >= eps) using
    the FM training-time interpolant ``x_t = (1-t)*data + t*noise``."""
    use_seed = seed_latents is not None and seed_strength > 0.0
    if use_seed and seed_strength >= 1.0:
        idx = torch.randint(0, seed_latents.shape[0], (num_samples,), device=device)
        return seed_latents[idx].to(device, dtype=torch.float32)

    if use_seed:
        idx = torch.randint(0, seed_latents.shape[0], (num_samples,), device=device)
        x_data = seed_latents[idx].to(device, dtype=torch.float32)
        noise = torch.randn_like(x_data)
        t_start = max(eps, 1.0 - seed_strength)
        x = (1.0 - t_start) * x_data + t_start * noise
        ts = torch.linspace(t_start, eps, num_steps + 1, device=device)
    else:
        x = torch.randn([num_samples, seq_len, dim], device=device, dtype=torch.float32)
        ts = torch.linspace(1.0, eps, num_steps + 1, device=device)
    for i in range(num_steps):
        t_cur = ts[i].expand(num_samples)
        v = net(x, t_cur).to(torch.float32)
        x = x + (ts[i + 1] - ts[i]) * v
    return x


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    *,
    multicat_cols: Optional[List[str]] = None,
    n_iter: Optional[int] = None,            # API parity with reference; ignored
    vae_n_iter: int = 1000,
    diff_n_iter: int = 5000,
    batch_size: int = 32,
    n_sequences: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    num_layers: int = 3,
    d_token: int = 8,
    d_model: int = 256,
    d_embed: int = 16,
    n_head: int = 1,
    seq_latent: bool = True,
    use_fft: bool = True,
    use_contrastive: bool = True,
    contrastive_weight: float = 1.0,
    no_col_encoder: bool = False,
    max_beta: float = 1e-2,
    min_beta: float = 1e-3,
    vae_lr: float = 1e-4,
    vae_weight_decay: float = 1e-2,
    diff_lr: float = 1e-4,
    diff_weight_decay: float = 0.0,
    diff_early_stop_patience: int = 500,
    diff_d_model: int = 512,
    diff_n_head: int = 8,
    diff_num_layers: int = 4,
    dim_t: int = 1024,
    num_steps: int = 50,
    diff_method: str = "edm",
    multihot_hidden: int = 256,
    multihot_loss_weight: float = 5.0,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    device: str = "cuda",
    random_state: int = 0,
    latent_seed_strength: float = 0.0,
    checkpoint_path: Optional[str] = None,
    save_checkpoint: bool = False,
    load_checkpoint: bool = False,
    ar_multihot_head: bool = False,
    ar_max_codes_per_visit: int = 32,
    finetune_after_load: bool = False,
    multihot_decode: str = "threshold",
    multihot_topk_temperature: float = 0.35,
    multihot_loss: str = "focal",
    multihot_pos_weight: str = "global",
    multihot_pos_weight_cap: Optional[float] = None,
) -> pd.DataFrame:
    """Port of the tabsyn_seq_contra sequential tabular synthesizer.

    Input: long-form DataFrame with `sequence_key` + `sequence_index` columns
    identifying each sequence and its row ordering. Returns a long-form
    DataFrame with the same columns and `n_sequences * max_seq_len` rows.
    Each generated sequence has its own unique value in `sequence_key`.

    `multihot_decode` selects how the factorized ("focal") multi-hot head turns
    logits into a code set at sampling time — "threshold" (legacy default,
    sigmoid > 0.5), "bernoulli", or "topk_matched" (count-matched top-k, see
    `_MULTIHOT_DECODE_MODES`); `multihot_topk_temperature` is the Gumbel
    temperature used by "topk_matched" (0 = hard top-k). Both are ignored when
    `ar_multihot_head=True`, which decodes autoregressively with its own EOC
    stop token.

    `multihot_loss` selects the multi-hot TRAINING objective — "focal" (legacy
    default, used by every published run) or "bce_posweight" (see
    `_MULTIHOT_LOSS_MODES`). `multihot_pos_weight` names the scheme used to
    derive the positive-class weight (see `_MULTIHOT_POS_WEIGHT_SCHEMES`;
    default "global"), and `multihot_pos_weight_cap` optionally overrides that
    scheme's cap. Under "bce_posweight" the constant `log(pos_weight)` is stored
    with the model and subtracted from the logits at decode time, so
    `multihot_decode="bernoulli"` samples from *calibrated* per-code
    probabilities with no sampling-time data statistic injected — the model
    itself decides both which codes and how many.

    NOTE: `multihot_loss_weight` was tuned against the focal term's magnitude
    (~0.13 at initialisation on MIMIC-3; times the default 5.0 => ~0.65). The
    weighted-mean pos-weighted BCE term starts at log 2 = 0.69 by construction,
    so `multihot_loss_weight=1.0` is the magnitude-matched setting when
    swapping the objective. It is NOT changed automatically — pass it.
    """
    del n_iter

    if sequence_key in num_cols or sequence_key in cat_cols:
        raise ValueError(f"sequence_key {sequence_key!r} must not be in num_cols/cat_cols")
    if sequence_index in num_cols or sequence_index in cat_cols:
        raise ValueError(f"sequence_index {sequence_index!r} must not be in num_cols/cat_cols")
    if not num_cols and not cat_cols and not multicat_cols:
        raise ValueError(
            "at least one of num_cols / cat_cols / multicat_cols must be non-empty"
        )
    multicat_cols = list(multicat_cols) if multicat_cols else []
    for c in multicat_cols:
        if c in num_cols or c in cat_cols or c == sequence_key or c == sequence_index:
            raise ValueError(f"multicat col {c!r} collides with another role")
    if diff_method not in ("edm", "fm"):
        raise ValueError(f"diff_method must be 'edm' or 'fm', got {diff_method!r}")
    if multihot_decode not in _MULTIHOT_DECODE_MODES:
        raise ValueError(
            f"multihot_decode must be one of {_MULTIHOT_DECODE_MODES}, "
            f"got {multihot_decode!r}"
        )
    if multihot_loss not in _MULTIHOT_LOSS_MODES:
        raise ValueError(
            f"multihot_loss must be one of {_MULTIHOT_LOSS_MODES}, "
            f"got {multihot_loss!r}"
        )
    if multihot_pos_weight not in _MULTIHOT_POS_WEIGHT_SCHEMES:
        raise ValueError(
            f"multihot_pos_weight must be one of {_MULTIHOT_POS_WEIGHT_SCHEMES}, "
            f"got {multihot_pos_weight!r}"
        )
    if multihot_pos_weight_cap is not None and multihot_pos_weight_cap < 1.0:
        raise ValueError(
            f"multihot_pos_weight_cap must be >= 1.0, got {multihot_pos_weight_cap!r}"
        )

    # Positive-class weight (and its exact decode-time inverse) for
    # multihot_loss="bce_posweight". Stays None on the focal path, which leaves
    # every existing run bit-for-bit unchanged.
    mh_pos_weight: Optional[Tensor] = None
    mh_logit_offset: Optional[Tensor] = None
    mh_pos_weight_stats: Optional[dict] = None

    _set_seed(random_state)
    dev = _resolve_device(device)
    use_cuda = dev.type == "cuda"

    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    if load_checkpoint:
        if checkpoint_path is None:
            raise ValueError("load_checkpoint=True requires checkpoint_path")
        ckpt = _load_checkpoint(checkpoint_path, dev)
        num_transformer = ckpt["num_transformer"]
        cat_transformer = ckpt["cat_transformer"]
        raw_cat_sizes = ckpt["raw_cat_sizes"]
        categories = ckpt["categories"]
        multi_vocab = ckpt["multi_vocab"]
        multi_token_to_idx = ckpt["multi_token_to_idx"]
        n_multi_cats = ckpt["n_multi_cats"]
        f_multi = ckpt["f_multi"]
        len_multihot_features = ckpt["len_multihot_features"]
        max_seq_len = ckpt["max_seq_len"]
        d_numerical = ckpt["d_numerical"]
        T_lat = ckpt["T_lat"]
        D_lat = ckpt["D_lat"]
        mean = ckpt["mean"].to(dev)
        train_z_norm = ckpt["train_z_norm"]
        diff_method = ckpt["diff_method"]
        ba = ckpt["build_args"]
        # bce_posweight checkpoints carry their own debias offset; focal
        # checkpoints (every previously-saved one) have neither key and
        # decode with logit_offset=None exactly as before.
        _saved_pw = ckpt.get("multihot_pos_weight_vec")
        _saved_off = ckpt.get("multihot_logit_offset")
        if _saved_pw is not None:
            mh_pos_weight = _saved_pw.to(dev)
        if _saved_off is not None:
            mh_logit_offset = _saved_off.to(dev)
        mh_pos_weight_stats = ckpt.get("multihot_pos_weight_stats")
        if mh_logit_offset is not None:
            print(
                f"  [ckpt] multihot_loss={ckpt.get('multihot_loss', 'focal')!r} "
                f"logit_offset mean={float(mh_logit_offset.float().mean()):.3f}",
                flush=True,
            )
        num_multihot_layers_loaded = ba["num_layers"] if len_multihot_features > 0 else 0
        # AR head flags come from caller's run() kwargs, not from the saved
        # build_args — we want the option to add an AR head on top of an
        # existing focal-trained checkpoint.
        ar_mh_load = bool(ar_multihot_head or ba.get("ar_multihot_head", False))
        ar_max_codes_load = int(ba.get("ar_max_codes_per_visit", ar_max_codes_per_visit))
        model = _ModelVAE(
            d_numerical=d_numerical, categories=categories,
            num_layers=ba["num_layers"], d_token=ba["d_token"],
            max_len=max_seq_len, d_model=ba["d_model"], d_embed=ba["d_embed"],
            n_head=ba["n_head"], seq_latent=ba["seq_latent"],
            use_fft=ba["use_fft"], no_col_encoder=ba["no_col_encoder"],
            num_multihot_layers=num_multihot_layers_loaded,
            n_multi_cats=n_multi_cats, multihot_hidden=ba["multihot_hidden"],
            ar_multihot_head=ar_mh_load,
            ar_max_codes_per_visit=ar_max_codes_load,
        ).to(dev)
        # strict=False because adding an AR head on top of a focal-trained
        # checkpoint introduces missing keys (ar_head.*) and unexpected keys
        # (multihot_head.*).
        load_res = model.load_state_dict(ckpt["vae_state"], strict=False)
        print(
            f"  [ckpt] strict=False: missing={len(load_res.missing_keys)} "
            f"unexpected={len(load_res.unexpected_keys)}",
            flush=True,
        )
        if T_lat == 1:
            denoise_fn = _MLPDiffusion(
                d_in=D_lat, dim_t=ba["dim_t"], sequential_latents=True,
            ).to(dev)
        else:
            denoise_fn = _DiTContainer(
                d_in=D_lat, d_model=ba["diff_d_model"], nhead=ba["diff_n_head"],
                num_layers=ba["diff_num_layers"], max_len=T_lat,
            ).to(dev)
        if diff_method == "edm":
            precond = _Precond(denoise_fn).to(dev)
        else:
            precond = _FMWrapper(denoise_fn).to(dev)
        precond.load_state_dict(ckpt["diff_state"])
        if n_sequences is None:
            n_sequences = int(train_z_norm.shape[0])
        batch_size = max(1, batch_size)
        print(
            f"  [ckpt] loaded {checkpoint_path}  T_lat={T_lat} D_lat={D_lat}  "
            f"diff_method={diff_method}  use_fft={ba['use_fft']}",
            flush=True,
        )

        if finetune_after_load:
            # Rebuild tensors from df using the loaded preprocessors, fine-tune
            # the VAE (incl. AR head) for `vae_n_iter` epochs, then re-encode
            # latents and update mean/train_z_norm. Diffusion is NOT retrained
            # (caller is expected to use latent_seed_strength=1.0 to short-circuit
            # sampling onto the freshly re-encoded latents).
            temporal_ft, _, _ = _split_sequences(
                df, num_cols, cat_cols, sequence_key, sequence_index, multicat_cols
            )
            n_seqs_ft = len(temporal_ft)
            if n_seqs_ft == 0:
                raise ValueError("finetune_after_load=True but no sequences found in df")

            X_num_ft, X_cat_ft, X_multi_ft, lens_ft = _build_padded_tensors(
                temporal_ft, num_cols, cat_cols, num_transformer, cat_transformer,
                max_seq_len, multicat_cols=multicat_cols,
                multi_token_to_idx=multi_token_to_idx, f_multi=f_multi,
            )

            if (
                multihot_loss == "bce_posweight"
                and n_multi_cats > 0
                and X_multi_ft.shape[-1] > 0
                and mh_pos_weight is None
                and not ar_mh_load
            ):
                # Fine-tuning a focal checkpoint under the new objective: the
                # weight has to be derived here, from the same tensors the
                # fine-tune loop trains on.
                _pw, _off, mh_pos_weight_stats = _multihot_pos_weight(
                    X_multi_ft, lens_ft, n_multi_cats,
                    scheme=multihot_pos_weight, cap=multihot_pos_weight_cap,
                )
                mh_pos_weight = _pw.to(dev)
                mh_logit_offset = _off.to(dev)
                print(
                    f"  [mh-loss] bce_posweight scheme={multihot_pos_weight} "
                    f"w_global={mh_pos_weight_stats['w_global']:.1f} "
                    f"logit_offset_mean={mh_pos_weight_stats['logit_offset_mean']:.3f}",
                    flush=True,
                )

            vae_optim_ft = torch.optim.AdamW(
                model.parameters(), lr=vae_lr, weight_decay=vae_weight_decay
            )
            vae_sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
                vae_optim_ft, T_max=max(vae_n_iter, 1), eta_min=min(5e-5, vae_lr * 0.5)
            )

            lens_tensor_ft = torch.tensor(lens_ft, dtype=torch.long)
            loader_ft = DataLoader(
                TensorDataset(X_num_ft, X_cat_ft, X_multi_ft, lens_tensor_ft),
                batch_size=batch_size,
                shuffle=True,
                pin_memory=use_cuda,
                num_workers=4 if use_cuda else 0,
                persistent_workers=use_cuda,
            )

            beta = max_beta
            model.train()
            import time as _time
            _ft_t0 = _time.time()
            d_num_ft = len(num_cols)
            for step in range(vae_n_iter):
                ep_loss_t = torch.zeros((), device=dev)
                ep_n = 0
                for bn, bc, bm, bl in loader_ft:
                    bn = bn.to(dev, non_blocking=use_cuda)
                    bc = bc.to(dev, non_blocking=use_cuda)
                    bm = bm.to(dev, non_blocking=use_cuda)
                    bl_list = bl.tolist()

                    x_num_in = bn if d_num_ft > 0 else None
                    x_cat_in = bc
                    x_multi_in = bm if bm.shape[-1] > 0 else None
                    recon_num, recon_cat, mu_z, logvar_z = model(x_num_in, x_cat_in, x_multi_in)

                    ar_head_ft = (
                        model.Reconstructor.ar_head
                        if getattr(model.Reconstructor, "ar_multihot_head", False)
                        else None
                    )
                    ar_ctx_ft = (
                        model.Reconstructor._last_ctx if ar_head_ft is not None else None
                    )

                    mse_l, ce_l, kld_l = _compute_vae_loss(
                        bn, bc, recon_num, recon_cat, mu_z, logvar_z,
                        x_multi=x_multi_in, n_multi_cats=n_multi_cats,
                        multihot_loss_weight=multihot_loss_weight,
                        focal_alpha=focal_alpha, focal_gamma=focal_gamma,
                        multihot_loss=multihot_loss,
                        multihot_pos_weight=mh_pos_weight,
                        ar_head=ar_head_ft, ar_ctx=ar_ctx_ft,
                    )
                    if use_contrastive and bn.shape[0] > 1:
                        con = _info_nce_loss(model, bn, bc, bl_list, x_multi_in)
                    else:
                        con = torch.zeros((), device=dev)

                    loss = mse_l + ce_l + beta * kld_l + contrastive_weight * con
                    if not torch.isfinite(loss):
                        continue
                    vae_optim_ft.zero_grad()
                    loss.backward()
                    vae_optim_ft.step()
                    ep_loss_t += loss.detach() * bn.shape[0]
                    ep_n += bn.shape[0]
                vae_sched_ft.step()
                if ep_n > 0:
                    avg = (ep_loss_t / ep_n).item()
                    print(
                        f"  [vae-ft] epoch {step+1}/{vae_n_iter}  loss={avg:.4f}  "
                        f"elapsed={_time.time()-_ft_t0:.1f}s",
                        flush=True,
                    )

            # Re-encode latents through the fine-tuned model and update
            # mean/train_z_norm so seed-strength sampling reads from the new
            # latent distribution.
            model.eval()
            latents_ft = []
            with torch.no_grad():
                for start in range(0, n_seqs_ft, batch_size):
                    end = min(start + batch_size, n_seqs_ft)
                    bn = X_num_ft[start:end].to(dev, non_blocking=use_cuda)
                    bc = X_cat_ft[start:end].to(dev, non_blocking=use_cuda)
                    bm = X_multi_ft[start:end].to(dev, non_blocking=use_cuda)
                    x_num_in = bn if d_num_ft > 0 else None
                    x_multi_in = bm if bm.shape[-1] > 0 else None
                    mu_z = model.encode(x_num_in, bc, x_multi_in, mu_only=True)
                    latents_ft.append(mu_z.detach().cpu())
            train_z_ft = torch.cat(latents_ft, dim=0)
            mean = train_z_ft.mean(dim=0).to(dev)
            train_z_norm = (train_z_ft - mean.cpu()) / 2.0
            n_sequences = int(train_z_norm.shape[0])
            print(
                f"  [vae-ft] re-encoded {n_sequences} latents  "
                f"shape={tuple(train_z_norm.shape)}  elapsed={_time.time()-_ft_t0:.1f}s",
                flush=True,
            )
    else:
        # --- Split into per-sequence frames -------------------------------------
        temporal, horizons, seq_keys = _split_sequences(
            df, num_cols, cat_cols, sequence_key, sequence_index, multicat_cols
        )
        n_seqs = len(temporal)
        if n_seqs == 0:
            raise ValueError("no sequences found")
        if n_sequences is None:
            n_sequences = n_seqs
        batch_size = max(1, min(batch_size, n_seqs))
    
        # Required max_seq_len (must be multiple of 16 for FFT path stability).
        nat_max_len = max(len(s) for s in temporal)
        if max_seq_len is None:
            # Cap the auto-default so MIMIC-3-style long sequences don't blow up
            # the FFT decoder's Linear(d_model, d_token*max_len) and DiT pos_embed.
            # Explicit user-passed max_seq_len bypasses the cap.
            max_seq_len = min(nat_max_len, _DEFAULT_MAX_SEQ_LEN_CAP)
        # Round up to multiple of 16 (from patch_size=16 in the reference)
        max_seq_len = _round_up(max(max_seq_len, 2), 16)
    
        # --- Preprocess ---------------------------------------------------------
        num_transformer, cat_transformer, raw_cat_sizes = _fit_preprocessors(
            df, num_cols, cat_cols, random_state
        )
    
        if multicat_cols:
            multi_vocab, multi_token_to_idx, f_multi = _fit_multihot_vocab(df, multicat_cols)
            n_multi_cats = len(multi_vocab)
            len_multihot_features = f_multi
        else:
            multi_vocab, multi_token_to_idx = [], {}
            n_multi_cats = 0
            f_multi = 0
            len_multihot_features = 0
    
        # categories: [END=2, ...regular cat sizes, n_multi_cats (if multi-hot)]
        categories = [2] + raw_cat_sizes
        if n_multi_cats > 0:
            categories = categories + [n_multi_cats]
    
        X_num, X_cat, X_multi, lens = _build_padded_tensors(
            temporal, num_cols, cat_cols, num_transformer, cat_transformer, max_seq_len,
            multicat_cols=multicat_cols, multi_token_to_idx=multi_token_to_idx,
            f_multi=f_multi,
        )
        d_numerical = len(num_cols)

        if (
            multihot_loss == "bce_posweight"
            and n_multi_cats > 0
            and X_multi.shape[-1] > 0
            and not ar_multihot_head
        ):
            _pw, _off, mh_pos_weight_stats = _multihot_pos_weight(
                X_multi, lens, n_multi_cats,
                scheme=multihot_pos_weight, cap=multihot_pos_weight_cap,
            )
            mh_pos_weight = _pw.to(dev)
            mh_logit_offset = _off.to(dev)
            print(
                f"  [mh-loss] bce_posweight scheme={multihot_pos_weight} "
                f"cells={mh_pos_weight_stats['n_real_cells']} "
                f"codes/cell={mh_pos_weight_stats['codes_per_cell']:.2f} "
                f"pos_rate={mh_pos_weight_stats['positive_rate']:.5f} "
                f"w_global={mh_pos_weight_stats['w_global']:.1f} "
                f"pos_weight[min/mean/max]="
                f"{mh_pos_weight_stats['pos_weight_min']:.1f}/"
                f"{mh_pos_weight_stats['pos_weight_mean']:.1f}/"
                f"{mh_pos_weight_stats['pos_weight_max']:.1f} "
                f"logit_offset_mean={mh_pos_weight_stats['logit_offset_mean']:.3f}",
                flush=True,
            )

        # Note: no whole-tensor pin_memory() here — DataLoader(pin_memory=use_cuda)
        # pins each batch at fetch time, which is the scalable pattern. Pinning
        # the full X_num/X_cat/X_multi would lock multi-GB of RAM on MIMIC-3-size
        # datasets and OOM on shared machines.
    
        # --- Stage 1: VAE -------------------------------------------------------
        # num_multihot_layers = num_layers when multi-hot is active (main_seq.py:436)
        num_multihot_layers = num_layers if len_multihot_features > 0 else 0
        model = _ModelVAE(
            d_numerical=d_numerical,
            categories=categories,
            num_layers=num_layers,
            d_token=d_token,
            max_len=max_seq_len,
            d_model=d_model,
            d_embed=d_embed,
            n_head=n_head,
            seq_latent=seq_latent,
            use_fft=use_fft,
            no_col_encoder=no_col_encoder,
            num_multihot_layers=num_multihot_layers,
            n_multi_cats=n_multi_cats,
            multihot_hidden=multihot_hidden,
            ar_multihot_head=ar_multihot_head,
            ar_max_codes_per_visit=ar_max_codes_per_visit,
        ).to(dev)
    
        vae_optim = torch.optim.AdamW(
            model.parameters(), lr=vae_lr, weight_decay=vae_weight_decay
        )
        vae_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            vae_optim, T_max=max(vae_n_iter, 1), eta_min=min(5e-5, vae_lr * 0.5)
        )
    
        # DataLoader over (X_num, X_cat, X_multi, lens)
        lens_tensor = torch.tensor(lens, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(X_num, X_cat, X_multi, lens_tensor),
            batch_size=batch_size,
            shuffle=True,
            pin_memory=use_cuda,
            num_workers=4 if use_cuda else 0,
            persistent_workers=use_cuda,
        )
    
        beta = max_beta
        model.train()
        import time as _time
        _vae_t0 = _time.time()
        for step in range(vae_n_iter):
            ep_loss_t = torch.zeros((), device=dev)
            ep_n = 0
            for bn, bc, bm, bl in loader:
                bn = bn.to(dev, non_blocking=use_cuda)
                bc = bc.to(dev, non_blocking=use_cuda)
                bm = bm.to(dev, non_blocking=use_cuda)
                bl_list = bl.tolist()
    
                x_num_in = bn if d_numerical > 0 else None
                x_cat_in = bc  # always has END column
                x_multi_in = bm if bm.shape[-1] > 0 else None
                recon_num, recon_cat, mu_z, logvar_z = model(x_num_in, x_cat_in, x_multi_in)

                ar_head_t = (
                    model.Reconstructor.ar_head
                    if getattr(model.Reconstructor, "ar_multihot_head", False)
                    else None
                )
                ar_ctx_t = (
                    model.Reconstructor._last_ctx if ar_head_t is not None else None
                )
                mse_l, ce_l, kld_l = _compute_vae_loss(
                    bn, bc, recon_num, recon_cat, mu_z, logvar_z,
                    x_multi=x_multi_in, n_multi_cats=n_multi_cats,
                    multihot_loss_weight=multihot_loss_weight,
                    focal_alpha=focal_alpha, focal_gamma=focal_gamma,
                    multihot_loss=multihot_loss,
                    multihot_pos_weight=mh_pos_weight,
                    ar_head=ar_head_t, ar_ctx=ar_ctx_t,
                )
                if use_contrastive and bn.shape[0] > 1:
                    con = _info_nce_loss(model, bn, bc, bl_list, x_multi_in)
                else:
                    con = torch.zeros((), device=dev)
    
                loss = mse_l + ce_l + beta * kld_l + contrastive_weight * con
                if not torch.isfinite(loss):
                    continue
                vae_optim.zero_grad()
                loss.backward()
                vae_optim.step()
                ep_loss_t += loss.detach() * bn.shape[0]
                ep_n += bn.shape[0]
            vae_sched.step()
            _ = min_beta  # reserved for future anneal schedule
            if ep_n > 0:
                avg = (ep_loss_t / ep_n).item()
                print(f"  [vae] epoch {step+1}/{vae_n_iter}  loss={avg:.4f}  "
                      f"elapsed={_time.time()-_vae_t0:.1f}s", flush=True)
    
        # --- Chunked encoding to latents ---------------------------------------
        model.eval()
        latents_list = []
        with torch.no_grad():
            for start in range(0, n_seqs, batch_size):
                end = min(start + batch_size, n_seqs)
                bn = X_num[start:end].to(dev, non_blocking=use_cuda)
                bc = X_cat[start:end].to(dev, non_blocking=use_cuda)
                bm = X_multi[start:end].to(dev, non_blocking=use_cuda)
                x_num_in = bn if d_numerical > 0 else None
                x_multi_in = bm if bm.shape[-1] > 0 else None
                mu_z = model.encode(
                    x_num_in, bc, x_multi_in, mu_only=True
                )  # (b, T_lat, d_embed)
                latents_list.append(mu_z.detach().cpu())
        train_z = torch.cat(latents_list, dim=0)  # (N, T_lat, d_embed)
        N_z, T_lat, D_lat = train_z.shape
        mean = train_z.mean(dim=0)
        train_z_norm = (train_z - mean) / 2.0
        # DataLoader(pin_memory=use_cuda) pins each batch; no whole-tensor pin.
    
        # --- Stage 2: diffusion -------------------------------------------------
        if T_lat == 1:
            denoise_fn = _MLPDiffusion(d_in=D_lat, dim_t=dim_t, sequential_latents=True).to(dev)
        else:
            denoise_fn = _DiTContainer(
                d_in=D_lat, d_model=diff_d_model, nhead=diff_n_head,
                num_layers=diff_num_layers, max_len=T_lat,
            ).to(dev)
        # Both paths share `diff_early_stop_patience`. Earlier code hard-coded
        # patience=20 for the DiT branch — backward, since DiT is the *bigger*
        # model and converges slower than MLPDiffusion. That asymmetry was likely
        # truncating sequential-latent training (e.g., MIMIC seqsyntab/baseline)
        # ~25× too early.
        max_patience = min(diff_early_stop_patience, max(1, diff_n_iter))
    
        if diff_method == "edm":
            precond = _Precond(denoise_fn).to(dev)
            diff_loss = _EDMLoss()
        else:  # "fm"
            precond = _FMWrapper(denoise_fn).to(dev)
            diff_loss = _FMLoss()
    
        diff_optim = torch.optim.Adam(
            precond.parameters(), lr=diff_lr, weight_decay=diff_weight_decay
        )
        diff_sched = ReduceLROnPlateau(diff_optim, mode="min", factor=0.95, patience=10)
    
        diff_loader = DataLoader(
            TensorDataset(train_z_norm),
            batch_size=batch_size,
            shuffle=True,
            pin_memory=use_cuda,
            num_workers=4 if use_cuda else 0,
            persistent_workers=use_cuda,
        )
    
        best_loss = float("inf")
        best_state = _snapshot_cpu(precond)
        bad_epochs = 0
    
        precond.train()
        _diff_t0 = _time.time()
        _diff_log_every = max(1, diff_n_iter // 50)
        for _ep in range(diff_n_iter):
            ep_loss_t = torch.zeros((), device=dev)
            ep_n = 0
            for (batch,) in diff_loader:
                x = batch.float().to(dev, non_blocking=use_cuda)
                loss = diff_loss(precond, x).mean(-1).mean()
                if not torch.isfinite(loss):
                    continue
                diff_optim.zero_grad()
                loss.backward()
                diff_optim.step()
                ep_loss_t += loss.detach() * x.shape[0]
                ep_n += x.shape[0]
            if ep_n == 0:
                continue
            cur = (ep_loss_t / ep_n).item()
            diff_sched.step(cur)
            if cur < best_loss - 1e-9:
                best_loss = cur
                best_state = _snapshot_cpu(precond)
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= max_patience:
                    print(f"  [diff] early stop at epoch {_ep+1}/{diff_n_iter}  "
                          f"best={best_loss:.4f}  elapsed={_time.time()-_diff_t0:.1f}s",
                          flush=True)
                    break
            if (_ep + 1) % _diff_log_every == 0 or _ep == 0:
                print(f"  [diff] epoch {_ep+1}/{diff_n_iter}  loss={cur:.4f}  "
                      f"best={best_loss:.4f}  bad={bad_epochs}/{max_patience}  "
                      f"elapsed={_time.time()-_diff_t0:.1f}s", flush=True)
        precond.load_state_dict(best_state)

        if save_checkpoint:
            if checkpoint_path is None:
                raise ValueError("save_checkpoint=True requires checkpoint_path")
            _save_checkpoint(checkpoint_path, {
                "vae_state": model.state_dict(),
                "diff_state": precond.state_dict(),
                "diff_method": diff_method,
                "num_transformer": num_transformer,
                "cat_transformer": cat_transformer,
                "raw_cat_sizes": raw_cat_sizes,
                "categories": categories,
                "multi_vocab": multi_vocab,
                "multi_token_to_idx": multi_token_to_idx,
                "n_multi_cats": n_multi_cats,
                "f_multi": f_multi,
                "len_multihot_features": len_multihot_features,
                "max_seq_len": max_seq_len,
                "d_numerical": d_numerical,
                "T_lat": T_lat,
                "D_lat": D_lat,
                "mean": mean,
                "train_z_norm": train_z_norm,
                # Multi-hot objective + its exact decode-time inverse. Absent
                # from every pre-existing checkpoint; readers must use .get().
                "multihot_loss": multihot_loss,
                "multihot_pos_weight_scheme": multihot_pos_weight,
                "multihot_pos_weight_vec": (
                    None if mh_pos_weight is None else mh_pos_weight.detach().cpu()
                ),
                "multihot_logit_offset": (
                    None if mh_logit_offset is None else mh_logit_offset.detach().cpu()
                ),
                "multihot_pos_weight_stats": mh_pos_weight_stats,
                "build_args": {
                    "num_layers": num_layers, "d_token": d_token,
                    "d_model": d_model, "d_embed": d_embed, "n_head": n_head,
                    "seq_latent": seq_latent, "use_fft": use_fft,
                    "no_col_encoder": no_col_encoder,
                    "multihot_hidden": multihot_hidden,
                    "diff_d_model": diff_d_model, "diff_n_head": diff_n_head,
                    "diff_num_layers": diff_num_layers, "dim_t": dim_t,
                    "ar_multihot_head": ar_multihot_head,
                    "ar_max_codes_per_visit": ar_max_codes_per_visit,
                },
            })
            print(f"  [ckpt] saved {checkpoint_path}", flush=True)

    # --- Stage 3: sample + decode + inverse + reassemble --------------------
    precond.eval()
    model.eval()
    mean_dev = mean.to(dev)

    seed_latents_dev = (
        train_z_norm.to(dev) if latent_seed_strength > 0.0 else None
    )

    # Count-matched decoding for the factorized head needs the empirical
    # per-visit code-count distribution. It is a *training-set* statistic
    # (same status as the preprocessors), computed straight off `df` so it
    # works identically on the train-from-scratch and load-checkpoint paths.
    code_count_pool: Optional[Tensor] = None
    if (
        multihot_decode == "topk_matched"
        and multicat_cols
        and not getattr(model.Reconstructor, "ar_multihot_head", False)
    ):
        code_count_pool = _visit_code_count_pool(df, multicat_cols, multi_token_to_idx)
        print(
            f"  [decode] multihot_decode=topk_matched  temperature="
            f"{multihot_topk_temperature}  count-pool n={code_count_pool.numel()} "
            f"mean={code_count_pool.float().mean():.2f}",
            flush=True,
        )
    if mh_logit_offset is not None:
        print(
            f"  [decode] multihot_loss=bce_posweight  debias logit_offset "
            f"mean={float(mh_logit_offset.float().mean()):.3f} "
            f"(shape={tuple(mh_logit_offset.shape)}) subtracted before decode",
            flush=True,
        )

    syn_num_parts: List[np.ndarray] = []
    syn_cat_parts: List[np.ndarray] = []
    syn_multi_parts: List[np.ndarray] = []  # boolean (b, L, n_multi_cats)
    syn_end_parts: List[np.ndarray] = []    # (b, L) bool — True where END=1 predicted

    with torch.no_grad():
        remaining = n_sequences
        while remaining > 0:
            b = min(batch_size, remaining)
            if diff_method == "edm":
                x = _edm_sample(
                    precond, b, D_lat, T_lat, num_steps=num_steps, device=dev,
                    seed_latents=seed_latents_dev,
                    seed_strength=latent_seed_strength,
                )
            else:  # "fm"
                x = _fm_sample(
                    precond, b, D_lat, T_lat, num_steps=num_steps, device=dev,
                    seed_latents=seed_latents_dev,
                    seed_strength=latent_seed_strength,
                )
            x = x * 2.0 + mean_dev.unsqueeze(0)
            recon_num, recon_cat = model.decode(x)

            if d_numerical > 0:
                syn_num_parts.append(recon_num.detach().cpu().numpy())

            # Split heads: recon_cat[0] = END (per-timestep end-of-sequence flag);
            #              recon_cat[1:1+n_reg] = regular cats (argmax);
            #              recon_cat[-1] = multi-hot logits, decoded per
            #                              `multihot_decode` (see
            #                              `_MULTIHOT_DECODE_MODES`) if enabled.
            end_pred = recon_cat[0].argmax(dim=-1).bool()  # (b, L) — True at pad
            syn_end_parts.append(end_pred.detach().cpu().numpy())
            n_reg = len(cat_cols)
            regular_heads = recon_cat[1 : 1 + n_reg]
            if regular_heads:
                cat_idx = torch.stack(
                    [lg.argmax(dim=-1) for lg in regular_heads], dim=-1
                )
                syn_cat_parts.append(cat_idx.detach().cpu().numpy())
            if n_multi_cats > 0 and len(recon_cat) >= 1:
                if getattr(model.Reconstructor, "ar_multihot_head", False):
                    # AR head: nucleus-decoded active set per visit. The row
                    # context was stashed during model.decode(x) above.
                    ar_ctx_s = model.Reconstructor._last_ctx
                    multi_active = model.Reconstructor.ar_head.sample(
                        ar_ctx_s, top_p=_AR_MH_CONFIG["top_p"]
                    )  # (b, L, V) bool
                    syn_multi_parts.append(multi_active.detach().cpu().numpy())
                else:
                    multi_logits = recon_cat[-1]  # (b, L, n_multi_cats)
                    multi_active = _decode_multihot(
                        multi_logits,
                        mode=multihot_decode,
                        count_pool=code_count_pool,
                        temperature=multihot_topk_temperature,
                        logit_offset=mh_logit_offset,
                    )
                    syn_multi_parts.append(multi_active.detach().cpu().numpy())
            remaining -= b

    syn_num = (
        np.concatenate(syn_num_parts, axis=0)[:n_sequences]
        if syn_num_parts else np.zeros((n_sequences, max_seq_len, 0), dtype=np.float32)
    )
    syn_cat = (
        np.concatenate(syn_cat_parts, axis=0)[:n_sequences]
        if syn_cat_parts else np.zeros((n_sequences, max_seq_len, 0), dtype=np.int64)
    )
    syn_multi = (
        np.concatenate(syn_multi_parts, axis=0)[:n_sequences]
        if syn_multi_parts else np.zeros((n_sequences, max_seq_len, 0), dtype=bool)
    )

    # Inverse transforms (flatten to 2D, inverse, reshape back)
    if d_numerical > 0:
        flat = syn_num.reshape(-1, d_numerical).astype(np.float64)
        flat = num_transformer.inverse_transform(flat)
        syn_num_inv = flat.reshape(n_sequences, max_seq_len, d_numerical)
    else:
        syn_num_inv = np.zeros((n_sequences, max_seq_len, 0))

    if len(cat_cols) > 0:
        # Clip to valid indices per-column
        for j, csize in enumerate(raw_cat_sizes):
            syn_cat[:, :, j] = np.clip(syn_cat[:, :, j], 0, csize - 1)
        flat_c = syn_cat.reshape(-1, len(cat_cols))
        inv_c = cat_transformer.inverse_transform(flat_c)
        syn_cat_inv = inv_c.reshape(n_sequences, max_seq_len, len(cat_cols))
    else:
        syn_cat_inv = np.zeros((n_sequences, max_seq_len, 0))

    # Per-sequence length comes from the predicted END head (recon_cat[0]):
    # the first timestep where END=1 is argmax-predicted ends the sequence.
    # If no END=1 is ever predicted, the sequence runs the full max_seq_len.
    syn_end = (
        np.concatenate(syn_end_parts, axis=0)[:n_sequences]
        if syn_end_parts else np.zeros((n_sequences, max_seq_len), dtype=bool)
    )
    # Length and timestamps both come from the model — the predicted END head
    # gives the per-sequence length, and we emit sequence_index as 0..L-1.
    # We deliberately do NOT sample any training horizon here: leaking real
    # timestamp values into synthetic output is a privacy bug.
    gen_horizons: List[np.ndarray] = []
    gen_lens: List[int] = []
    for sid in range(n_sequences):
        end_positions = np.flatnonzero(syn_end[sid])
        L_pred = int(end_positions[0]) if end_positions.size > 0 else max_seq_len
        L_pred = max(1, L_pred)
        gen_horizons.append(np.arange(L_pred))
        gen_lens.append(L_pred)

    # Reassemble long-form DataFrame
    out_frames: List[pd.DataFrame] = []
    for sid in range(n_sequences):
        L_i = min(gen_lens[sid], max_seq_len)
        rows = {}
        for j, c in enumerate(num_cols):
            rows[c] = syn_num_inv[sid, :L_i, j]
        for j, c in enumerate(cat_cols):
            rows[c] = syn_cat_inv[sid, :L_i, j]
        if n_multi_cats > 0 and multicat_cols:
            col = multicat_cols[0]
            cells = []
            for t in range(L_i):
                active = np.nonzero(syn_multi[sid, t])[0]
                cells.append([multi_vocab[int(i)] for i in active])
            rows[col] = pd.Series(cells, dtype=object)
        sub = pd.DataFrame(rows)
        sub[sequence_key] = sid
        sub[sequence_index] = gen_horizons[sid][:L_i]
        out_frames.append(sub)

    out = pd.concat(out_frames, axis=0, ignore_index=True)

    # Restore dtypes
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in cat_cols:
        try:
            out[c] = out[c].astype(df[c].dtype)
        except (TypeError, ValueError):
            pass
    try:
        out[sequence_index] = out[sequence_index].astype(df[sequence_index].dtype)
    except (TypeError, ValueError):
        pass

    return out[list(df.columns)]
