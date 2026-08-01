"""MDLM-EHR — masked-diffusion language model on EHR visit token streams.

Wk-5 encoding (post-pivot, plan3 §0): tightly packed variable-length visits.
A patient is encoded as

    [BOS] ( [VISIT] num_0 ... num_J cat_0 ... cat_C code_1 ... code_{K_v} )_v [EOS] [PAD]*

with K_v = the actual code count of visit v (no PAD slots inside a visit).
Next-[VISIT] is the implicit terminator for the previous visit; [PAD] tail
fills the stream out to `total_len`. `total_len` is auto-fit from the
training-set encoded-length distribution at quantile `seq_len_quantile`
(default 99.5%), so PAD occurs only at the patient-stream tail.

This replaces the Wk-1 fixed-slot frame (`[VISIT] num cat code_slot*K PAD-fill
[/VISIT]`) which forced the model to fill every code slot regardless of true
visit complexity → 20–250× rare-code over-emission → degenerate bot-PP. See
plan3 §0 "Wk-4 findings" for the rationale.

ENDVISIT remains in the vocab (slot 5) for backwards-compat with Wk-1
checkpoints but the Wk-5 encoder no longer emits it. The decoder tolerates
seeing it (treats as a no-op).

Vocab: PAD=0, MASK=1, BOS=2, EOS=3, VISIT=4, ENDVISIT=5, then concatenated
num-bin / cat-slot / multi-hot blocks. `_TokenLayout` records offsets so
encode and decode stay in sync.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from _mdlm import MDLM, BidirectionalTransformer
from _freq_noise import (
    FrequencyInformedNoise,
    LogLinearNoise,
    build_freq_weights,
)


# ---------------------------------------------------------------------------
# Vocabulary layout
# ---------------------------------------------------------------------------

PAD = 0
MASK = 1
BOS = 2
EOS = 3
VISIT = 4
ENDVISIT = 5
N_STRUCTURAL = 6  # number of fixed special-token positions


class _TokenLayout:
    """Slot-offset bookkeeping. Plain class (no @dataclass)."""

    def __init__(
        self,
        n_bins_per_num: List[int],
        cat_sizes: List[int],
        n_multi: int,
    ):
        self.n_bins_per_num = list(n_bins_per_num)
        self.cat_sizes = list(cat_sizes)
        self.n_multi = int(n_multi)

        offset = N_STRUCTURAL
        self.num_offsets: List[int] = []
        for k in self.n_bins_per_num:
            self.num_offsets.append(offset)
            offset += k
        self.cat_offsets: List[int] = []
        for k in self.cat_sizes:
            self.cat_offsets.append(offset)
            offset += k
        self.multi_offset = offset
        offset += self.n_multi
        self.vocab_size = offset

    def num_token(self, j: int, bin_idx: int) -> int:
        return self.num_offsets[j] + bin_idx

    def cat_token(self, j: int, cat_idx: int) -> int:
        return self.cat_offsets[j] + cat_idx

    def multi_token(self, code_idx: int) -> int:
        return self.multi_offset + code_idx

    def structural_idx(self) -> List[int]:
        return list(range(N_STRUCTURAL))


# ---------------------------------------------------------------------------
# Preprocessing — long-form DataFrame -> integer token streams
# ---------------------------------------------------------------------------


def _split_sequences(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
) -> List[pd.DataFrame]:
    feat_cols = num_cols + cat_cols + multicat_cols
    out: List[pd.DataFrame] = []
    for _, sub in df.groupby(sequence_key, sort=False):
        sub = sub.sort_values(sequence_index)
        out.append(sub[feat_cols].copy().reset_index(drop=True))
    return out


def _fit_multihot_vocab(df: pd.DataFrame, multicat_cols: List[str]):
    if len(multicat_cols) != 1:
        raise ValueError("multicat_cols currently supports exactly one column")
    col = multicat_cols[0]
    vocab_set = set()
    for cell in df[col]:
        if cell is None:
            continue
        for v in cell:
            vocab_set.add(v)
    if not vocab_set:
        raise ValueError(f"multi-hot column {col!r} is empty across the dataset")
    vocab = sorted(vocab_set, key=lambda x: (isinstance(x, str), x))
    return vocab, {v: i for i, v in enumerate(vocab)}


def _fit_preprocessors(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    K_bins: int,
):
    if num_cols:
        num_disc = KBinsDiscretizer(n_bins=K_bins, encode="ordinal", strategy="quantile")
        num_disc.fit(df[num_cols].to_numpy(dtype=np.float64))
        n_bins_per_num = [int(b) for b in num_disc.n_bins_]
        bin_centers: List[np.ndarray] = []
        for j, edges in enumerate(num_disc.bin_edges_):
            edges = np.asarray(edges, dtype=np.float64)
            centers = (edges[:-1] + edges[1:]) / 2.0
            bin_centers.append(centers[: n_bins_per_num[j]])
    else:
        num_disc = None
        n_bins_per_num = []
        bin_centers = []

    if cat_cols:
        cat_enc = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
        )
        cat_enc.fit(df[cat_cols].astype(str).to_numpy())
        cat_sizes = [len(c) for c in cat_enc.categories_]
    else:
        cat_enc = None
        cat_sizes = []

    return num_disc, cat_enc, n_bins_per_num, cat_sizes, bin_centers


def _encode_sequence(
    sub: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    num_disc: Optional[KBinsDiscretizer],
    cat_enc: Optional[OrdinalEncoder],
    multi_token_to_idx: dict,
    layout: _TokenLayout,
    max_visits: int,
    max_codes_per_visit: int,
    total_len: int,
) -> np.ndarray:
    """Encode one patient as a tightly-packed token stream of shape
    (total_len,). Layout per patient:

        [BOS] ( [VISIT] num cat code_1 ... code_{K_v} )_v [EOS] [PAD]*

    No PAD slots inside visits — next [VISIT] (or [EOS]) terminates the
    previous visit. Truncates at the visit boundary if the patient overflows
    total_len, then writes [EOS] in the remaining slot if any. Per-visit code
    counts are capped at `max_codes_per_visit` (a soft cap to bound vocab
    expansion; default = q99=32, see plan3 §0).
    """
    out = np.full(total_len, PAD, dtype=np.int64)
    pos = 0
    out[pos] = BOS
    pos += 1

    V = min(len(sub), max_visits)
    if V > 0:
        if num_cols:
            raw_num = sub.iloc[:V][num_cols].to_numpy(dtype=np.float64)
            bin_idx = num_disc.transform(raw_num).astype(np.int64)
        if cat_cols:
            raw_cat = sub.iloc[:V][cat_cols].astype(str).to_numpy()
            enc_cat = cat_enc.transform(raw_cat).astype(np.int64)

        # Per-visit overhead is constant: 1 ([VISIT]) + n_num + n_cat. Plus EOS.
        visit_overhead = 1 + len(num_cols) + len(cat_cols)

        for v in range(V):
            # Compute the visit's actual token cost; if it doesn't fit with
            # an [EOS] in the tail, stop at the visit boundary.
            if multicat_cols:
                cell = sub.iloc[v][multicat_cols[0]] or []
                code_idxs = [
                    multi_token_to_idx[c] for c in cell if c in multi_token_to_idx
                ]
                code_idxs = code_idxs[:max_codes_per_visit]
            else:
                code_idxs = []
            need = visit_overhead + len(code_idxs)
            if pos + need + 1 > total_len:  # +1 reserves [EOS]
                break

            out[pos] = VISIT
            pos += 1
            for j in range(len(num_cols)):
                b = int(np.clip(bin_idx[v, j], 0, layout.n_bins_per_num[j] - 1))
                out[pos] = layout.num_token(j, b)
                pos += 1
            for j in range(len(cat_cols)):
                c = int(enc_cat[v, j])
                if c < 0:  # unknown -> first cat (fallback; HALO does the same)
                    c = 0
                c = min(c, layout.cat_sizes[j] - 1)
                out[pos] = layout.cat_token(j, c)
                pos += 1
            for ci in code_idxs:
                out[pos] = layout.multi_token(ci)
                pos += 1

    if pos < total_len:
        out[pos] = EOS
    return out


def _decode_stream(
    stream: np.ndarray,
    layout: _TokenLayout,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    bin_centers: List[np.ndarray],
    cat_enc: Optional[OrdinalEncoder],
    multi_vocab: List,
    max_visits: int,
    max_codes_per_visit: int,
) -> dict:
    """Walk a sampled stream and emit one row per [VISIT] frame. On each
    [VISIT] we read the fixed n_num + n_cat slots, then collect multi-hot
    code tokens until the next [VISIT|EOS|PAD|BOS] (or `max_codes_per_visit`).
    [ENDVISIT] is tolerated (skipped). Returns {col_name: list_of_cells}.
    """
    rows: dict = {c: [] for c in num_cols + cat_cols + multicat_cols}
    L = len(stream)
    fixed_per_visit = len(num_cols) + len(cat_cols)
    boundary = {VISIT, EOS, PAD, BOS}

    pos = 0
    if pos < L and stream[pos] == BOS:
        pos += 1

    while pos < L:
        tok = int(stream[pos])
        if tok == EOS or tok == PAD:
            break
        if tok != VISIT:
            pos += 1
            continue

        # Found a [VISIT]; read fixed num + cat slots if they fit.
        pos += 1
        if pos + fixed_per_visit > L:
            break

        for j, c in enumerate(num_cols):
            base = layout.num_offsets[j]
            n_bins_j = layout.n_bins_per_num[j]
            b = int(np.clip(int(stream[pos]) - base, 0, n_bins_j - 1))
            rows[c].append(float(bin_centers[j][b]))
            pos += 1
        for j, c in enumerate(cat_cols):
            base = layout.cat_offsets[j]
            size_j = layout.cat_sizes[j]
            ci = int(np.clip(int(stream[pos]) - base, 0, size_j - 1))
            rows[c].append(cat_enc.categories_[j][ci])
            pos += 1

        # Collect multi-hot code tokens until the next boundary or per-visit cap.
        codes: list = []
        seen: set = set()
        if multicat_cols:
            while pos < L and len(codes) < max_codes_per_visit:
                t = int(stream[pos])
                if t in boundary:
                    break
                ci = t - layout.multi_offset
                if 0 <= ci < layout.n_multi and ci not in seen:
                    seen.add(ci)
                    codes.append(multi_vocab[ci])
                pos += 1
            # Skip past any trailing non-multi noise tokens (e.g. stray ENDVISIT,
            # num/cat tokens that wandered after the code block) up to the
            # next boundary, so the next iteration starts on [VISIT|EOS|PAD].
            while pos < L:
                t = int(stream[pos])
                if t in boundary:
                    break
                pos += 1
            rows[multicat_cols[0]].append(codes)

        if len(rows[next(iter(rows))]) >= max_visits:
            break
    return rows


# ---------------------------------------------------------------------------
# Artifact bundle — everything sampling needs that isn't model weights
# ---------------------------------------------------------------------------
#
# Pulled out of run() so `run_mdlm_fk.run` (Wk-3) can construct the same
# encode / decode / vocab state from a saved checkpoint without re-running
# the preprocessor fits. The bundle is a plain dict for two reasons: it
# round-trips through `torch.save` unchanged, and Andy's config-style
# preference is plain dicts over @dataclass.


def _fit_total_len(
    sequences: List[pd.DataFrame],
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    multi_token_to_idx: dict,
    *,
    max_visits: int,
    max_codes_per_visit: int,
    quantile: float,
) -> int:
    """Compute total_len from the empirical encoded-length distribution.
    Per-patient encoded length =
        1 (BOS) + sum_v [1 (VISIT) + n_num + n_cat + min(K_v, cap)] + 1 (EOS)
    over the first `max_visits` visits, K_v = number of in-vocab codes in
    visit v. We take the `quantile` of this distribution (default 0.995) so
    ~99.5% of patients fit without visit truncation."""
    visit_overhead = 1 + len(num_cols) + len(cat_cols)
    lengths = []
    for sub in sequences:
        V = min(len(sub), max_visits)
        L = 1  # BOS
        for v in range(V):
            if multicat_cols:
                cell = sub.iloc[v][multicat_cols[0]] or []
                K_v = sum(1 for c in cell if c in multi_token_to_idx)
                K_v = min(K_v, max_codes_per_visit)
            else:
                K_v = 0
            L += visit_overhead + K_v
        L += 1  # EOS
        lengths.append(L)
    if not lengths:
        return 1 + visit_overhead + 1
    q = float(np.quantile(lengths, quantile))
    return max(int(np.ceil(q)), visit_overhead + 2)


def _build_artifacts(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    *,
    K_bins: int,
    max_visits: int,
    max_codes_per_visit: int,
    total_len: Optional[int] = None,
    seq_len_quantile: float = 0.995,
) -> Dict[str, Any]:
    """Fit preprocessors / vocab / layout on `df`, plus auto-fit `total_len`
    from the encoded-length distribution unless an explicit value is passed.
    Pure function of inputs — no model state. Round-tripped through the
    checkpoint for sample-time."""
    num_disc, cat_enc, n_bins_per_num, cat_sizes, bin_centers = _fit_preprocessors(
        df, num_cols, cat_cols, K_bins
    )
    if multicat_cols:
        multi_vocab, multi_token_to_idx = _fit_multihot_vocab(df, multicat_cols)
        n_multi = len(multi_vocab)
    else:
        multi_vocab, multi_token_to_idx = [], {}
        n_multi = 0
    layout = _TokenLayout(
        n_bins_per_num=n_bins_per_num, cat_sizes=cat_sizes, n_multi=n_multi
    )
    if total_len is None:
        sequences = _split_sequences(
            df, num_cols, cat_cols, multicat_cols, sequence_key, sequence_index
        )
        total_len = _fit_total_len(
            sequences,
            num_cols, cat_cols, multicat_cols, multi_token_to_idx,
            max_visits=max_visits,
            max_codes_per_visit=max_codes_per_visit,
            quantile=seq_len_quantile,
        )
    return {
        "num_cols": list(num_cols),
        "cat_cols": list(cat_cols),
        "multicat_cols": list(multicat_cols),
        "K_bins": int(K_bins),
        "max_visits": int(max_visits),
        "max_codes_per_visit": int(max_codes_per_visit),
        "seq_len_quantile": float(seq_len_quantile),
        "num_disc": num_disc,
        "cat_enc": cat_enc,
        "bin_centers": bin_centers,
        "multi_vocab": multi_vocab,
        "multi_token_to_idx": multi_token_to_idx,
        "layout": layout,
        "total_len": total_len,
    }


def _encode_streams(
    df: pd.DataFrame,
    artifacts: Dict[str, Any],
    sequence_key: str,
    sequence_index: str,
) -> np.ndarray:
    """Encode a long-form `df` to a stack of (N, total_len) int64 token
    streams using preprocessors already fitted in `artifacts`."""
    temporal = _split_sequences(
        df,
        artifacts["num_cols"],
        artifacts["cat_cols"],
        artifacts["multicat_cols"],
        sequence_key,
        sequence_index,
    )
    if not temporal:
        return np.zeros((0, artifacts["total_len"]), dtype=np.int64)
    return np.stack(
        [
            _encode_sequence(
                sub,
                artifacts["num_cols"],
                artifacts["cat_cols"],
                artifacts["multicat_cols"],
                artifacts["num_disc"],
                artifacts["cat_enc"],
                artifacts["multi_token_to_idx"],
                artifacts["layout"],
                artifacts["max_visits"],
                artifacts["max_codes_per_visit"],
                artifacts["total_len"],
            )
            for sub in temporal
        ],
        axis=0,
    )


def _decode_to_long_df(
    sampled: np.ndarray,
    artifacts: Dict[str, Any],
    *,
    sequence_key: str,
    sequence_index: str,
    df_columns: List[str],
    ref_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Decode (N, total_len) sampled streams back to a long-form DataFrame
    with the same column order as the original training df. `ref_df` (if
    provided) supplies dtypes for cat / sequence_index columns."""
    num_cols = artifacts["num_cols"]
    cat_cols = artifacts["cat_cols"]
    multicat_cols = artifacts["multicat_cols"]
    layout = artifacts["layout"]
    out_frames: List[pd.DataFrame] = []
    for sid in range(len(sampled)):
        rows = _decode_stream(
            sampled[sid],
            layout,
            num_cols,
            cat_cols,
            multicat_cols,
            artifacts["bin_centers"],
            artifacts["cat_enc"],
            artifacts["multi_vocab"],
            artifacts["max_visits"],
            artifacts["max_codes_per_visit"],
        )
        L_gen = len(next(iter(rows.values()))) if rows else 0
        if L_gen == 0:
            # Empty-frame fallback — same shape as run_halo.run for
            # patients whose decoded stream produced no valid VISIT frame.
            L_gen = 1
            for j, c in enumerate(num_cols):
                rows[c] = [float(artifacts["bin_centers"][j][0])]
            for j, c in enumerate(cat_cols):
                rows[c] = [artifacts["cat_enc"].categories_[j][0]]
            if multicat_cols:
                rows[multicat_cols[0]] = [[]]
        sub = pd.DataFrame(rows)
        sub[sequence_key] = sid
        sub[sequence_index] = np.arange(L_gen)
        out_frames.append(sub)
    if not out_frames:
        return pd.DataFrame(columns=df_columns)
    out = pd.concat(out_frames, axis=0, ignore_index=True)
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    if ref_df is not None:
        for c in cat_cols:
            try:
                out[c] = out[c].astype(ref_df[c].dtype)
            except (TypeError, ValueError):
                pass
        try:
            out[sequence_index] = out[sequence_index].astype(ref_df[sequence_index].dtype)
        except (TypeError, ValueError):
            pass
    return out[df_columns]


def _build_model(
    artifacts: Dict[str, Any],
    *,
    n_embd: int,
    n_layer: int,
    n_head: int,
) -> BidirectionalTransformer:
    return BidirectionalTransformer(
        vocab_size=artifacts["layout"].vocab_size,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        n_ctx=artifacts["total_len"],
    )


def _noise_from_alpha(
    streams: Optional[np.ndarray],
    artifacts: Dict[str, Any],
    freq_alpha: float,
    freq_w_max: float,
    *,
    freq_anchor: str = "pi_max",
    cached_weights: Optional[np.ndarray] = None,
):
    """Pick noise schedule by `freq_alpha`. If freq, derive per-vocab
    weights from `streams` (when training) or accept `cached_weights`
    (when loading a checkpoint). `freq_anchor` selects the rare-amplify
    (pi_max) vs down-weight (pi_min) variant — see _freq_noise.py."""
    if freq_alpha <= 0:
        return LogLinearNoise(), None
    if cached_weights is not None:
        weights = np.asarray(cached_weights, dtype=np.float32)
    else:
        if streams is None:
            raise ValueError("freq_alpha>0 requires either streams or cached_weights")
        counts = np.bincount(streams.reshape(-1), minlength=artifacts["layout"].vocab_size)
        weights = build_freq_weights(
            counts,
            alpha=freq_alpha,
            w_max=freq_w_max,
            structural_idx=artifacts["layout"].structural_idx(),
            anchor=freq_anchor,
        )
    return FrequencyInformedNoise(weights), weights


def _save_checkpoint(
    path,
    *,
    model: BidirectionalTransformer,
    artifacts: Dict[str, Any],
    model_arch: Dict[str, int],
    freq_alpha: float,
    freq_w_max: float,
    freq_anchor: str,
    freq_weights: Optional[np.ndarray],
    sequence_key: str,
    sequence_index: str,
    df_columns: List[str],
) -> None:
    """Dump everything `run_mdlm_fk.run` needs to load a sampling-ready
    MDLM-EHR (model weights on CPU, sklearn preprocessors pickled, vocab
    + layout config). Parent dirs auto-created.

    Mirrors the `save_checkpoint` / `checkpoint_path` convention used in
    `src/run_seqsyntab.py` so the benchmark harness's existing relative-
    path resolution applies unchanged."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_arch": dict(model_arch),
        "artifacts": artifacts,
        "freq_alpha": float(freq_alpha),
        "freq_w_max": float(freq_w_max),
        "freq_anchor": str(freq_anchor),
        "freq_weights": None if freq_weights is None else np.asarray(freq_weights, dtype=np.float32),
        "sequence_key": sequence_key,
        "sequence_index": sequence_index,
        "df_columns": list(df_columns),
    }
    torch.save(ckpt, p)


def load_checkpoint(path, device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Load a checkpoint written by `_save_checkpoint`. Returns a dict with
    a constructed `model` (loaded state, on `device`), the `mdlm`
    (orchestrator) bound to a noise schedule reconstructed from the saved
    `freq_alpha` / `freq_weights`, plus the artifacts / metadata needed to
    encode and decode. Exported for `run_mdlm_fk.py`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if device is None:
        device = torch.device("cpu")
    artifacts = ckpt["artifacts"]
    model = _build_model(artifacts, **ckpt["model_arch"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    noise, _ = _noise_from_alpha(
        streams=None,
        artifacts=artifacts,
        freq_alpha=ckpt["freq_alpha"],
        freq_w_max=ckpt["freq_w_max"],
        freq_anchor=ckpt.get("freq_anchor", "pi_max"),
        cached_weights=ckpt["freq_weights"],
    )
    if hasattr(noise, "to"):
        noise = noise.to(device)
    mdlm = MDLM(model, noise, mask_idx=MASK, pad_idx=PAD)
    return {
        "model": model,
        "mdlm": mdlm,
        "noise": noise,
        "artifacts": artifacts,
        "model_arch": ckpt["model_arch"],
        "freq_alpha": ckpt["freq_alpha"],
        "freq_w_max": ckpt["freq_w_max"],
        "freq_anchor": ckpt.get("freq_anchor", "pi_max"),
        "freq_weights": ckpt["freq_weights"],
        "sequence_key": ckpt["sequence_key"],
        "sequence_index": ckpt["sequence_index"],
        "df_columns": ckpt["df_columns"],
    }


# ---------------------------------------------------------------------------
# Entry point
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


def run(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    *,
    multicat_cols: Optional[List[str]] = None,
    freq_alpha: float = 0.0,
    freq_w_max: float = 20.0,
    freq_anchor: str = "pi_max",
    n_iter: int = 25,
    batch_size: int = 32,
    n_sequences: Optional[int] = None,
    max_visits: Optional[int] = None,
    max_codes_per_visit: int = 32,
    total_len: Optional[int] = None,
    seq_len_quantile: float = 0.995,
    n_layer: int = 6,
    n_head: int = 4,
    n_embd: int = 128,
    K_bins: int = 20,
    n_sample_steps: int = 64,
    lr: float = 3e-4,
    device: str = "cuda",
    random_state: int = 0,
    checkpoint_path: Optional[str] = None,
    save_checkpoint: bool = False,
    load_checkpoint_flag: bool = False,
    loss_trace_path: Optional[str] = None,
) -> pd.DataFrame:
    """Train an MDLM-EHR on `df` and return a long-form DataFrame of
    `n_sequences` synthetic patients.

    `freq_alpha=0.0` -> vanilla absorbing-state MDLM (plan §1.1).
    `freq_alpha>0.0` -> Kallini-style frequency-informed mask + NELBO
    weighting (plan §1.2). Per-vocab weight `w(c) = min(w_max,
    (π★(c)/π★_min)^(-alpha))` with structural tokens pinned to w=1.

    `save_checkpoint=True` writes a sampling-ready bundle (model state +
    preprocessors + vocab + layout) to `checkpoint_path` after training.
    `load_checkpoint_flag=True` skips training and loads from
    `checkpoint_path` instead — used by `run_mdlm_fk.run` to share a
    trained MDLM across base / FK variants.
    """
    if sequence_key in num_cols or sequence_key in cat_cols:
        raise ValueError(f"sequence_key {sequence_key!r} must not be in num_cols/cat_cols")
    if sequence_index in num_cols or sequence_index in cat_cols:
        raise ValueError(f"sequence_index {sequence_index!r} must not be in num_cols/cat_cols")
    multicat_cols = list(multicat_cols) if multicat_cols else []
    if not num_cols and not cat_cols and not multicat_cols:
        raise ValueError("at least one of num_cols/cat_cols/multicat_cols must be non-empty")

    _set_seed(random_state)
    dev = _resolve_device(device)
    use_cuda = dev.type == "cuda"

    # Auto-load when checkpoint_path points at a non-empty file — mirrors the
    # ckpt-or-train fallback in run_mdlm_fk._train_or_load_mdlm so re-running
    # the harness after a sampler bug fix only resamples (no expensive retrain).
    # The size>0 check is what distinguishes a real saved ckpt from the empty
    # placeholder that `tempfile.NamedTemporaryFile` creates in the inline-train
    # fallback path (it pre-creates a 0-byte file, then save_checkpoint fills it).
    # Explicit load_checkpoint_flag=True keeps the strict "must exist" path.
    ckpt_ready = (
        checkpoint_path is not None
        and Path(checkpoint_path).exists()
        and Path(checkpoint_path).stat().st_size > 0
    )
    if load_checkpoint_flag or ckpt_ready:
        if checkpoint_path is None:
            raise ValueError("load_checkpoint_flag=True requires checkpoint_path")
        loaded = load_checkpoint(checkpoint_path, device=dev)
        artifacts = loaded["artifacts"]
        model = loaded["model"]
        mdlm = loaded["mdlm"]
        total_len = artifacts["total_len"]
        if n_sequences is None:
            n_sequences = int(df[sequence_key].nunique()) if sequence_key in df.columns else 1
    else:
        # --- Preprocess -----------------------------------------------------
        temporal = _split_sequences(
            df, num_cols, cat_cols, multicat_cols, sequence_key, sequence_index
        )
        n_seqs = len(temporal)
        if n_seqs == 0:
            raise ValueError("no sequences found")
        if n_sequences is None:
            n_sequences = n_seqs

        nat_max_visits = max(len(s) for s in temporal)
        if max_visits is None:
            max_visits = min(nat_max_visits, 8)
        max_visits = max(1, int(max_visits))

        artifacts = _build_artifacts(
            df,
            num_cols,
            cat_cols,
            multicat_cols,
            sequence_key,
            sequence_index,
            K_bins=K_bins,
            max_visits=max_visits,
            max_codes_per_visit=max_codes_per_visit,
            total_len=total_len,
            seq_len_quantile=seq_len_quantile,
        )
        total_len = artifacts["total_len"]
        streams = _encode_streams(df, artifacts, sequence_key, sequence_index)

        # --- Noise + model + trainer ---------------------------------------
        noise, freq_weights = _noise_from_alpha(
            streams, artifacts, freq_alpha=freq_alpha, freq_w_max=freq_w_max,
            freq_anchor=freq_anchor,
        )
        if hasattr(noise, "to"):
            noise = noise.to(dev)

        model = _build_model(artifacts, n_embd=n_embd, n_layer=n_layer, n_head=n_head).to(dev)
        optim = torch.optim.AdamW(model.parameters(), lr=lr)
        mdlm = MDLM(model, noise, mask_idx=MASK, pad_idx=PAD)

        streams_t = torch.from_numpy(streams).long()
        loader = DataLoader(
            TensorDataset(streams_t),
            batch_size=max(1, min(batch_size, n_seqs)),
            shuffle=True,
            pin_memory=use_cuda,
            num_workers=0,
        )

        model.train()
        loss_trace: List[Dict[str, float]] = []
        wall_start = time.time()
        for _ep in range(n_iter):
            ep_loss_sum = 0.0
            ep_loss_n = 0
            ep_nan = 0
            ep_start = time.time()
            for (xb,) in loader:
                xb = xb.to(dev, non_blocking=use_cuda)
                optim.zero_grad()
                loss = mdlm.loss(xb)
                if not torch.isfinite(loss):
                    ep_nan += 1
                    continue
                loss.backward()
                optim.step()
                ep_loss_sum += float(loss.item())
                ep_loss_n += 1
            ep_mean = ep_loss_sum / ep_loss_n if ep_loss_n > 0 else float("nan")
            ep_elapsed = time.time() - ep_start
            loss_trace.append({
                "epoch": _ep + 1,
                "mean_loss": ep_mean,
                "n_batches": ep_loss_n,
                "n_nan_batches": ep_nan,
                "epoch_elapsed_sec": ep_elapsed,
                "cum_elapsed_sec": time.time() - wall_start,
            })
            print(
                f"  [train] epoch {_ep + 1:>3d}/{n_iter}  "
                f"loss={ep_mean:.4f}  "
                f"batches={ep_loss_n}  nan={ep_nan}  "
                f"epoch={ep_elapsed:.1f}s  cum={loss_trace[-1]['cum_elapsed_sec']:.1f}s",
                flush=True,
            )
        if loss_trace_path is not None:
            Path(loss_trace_path).parent.mkdir(parents=True, exist_ok=True)
            with open(loss_trace_path, "w") as f:
                json.dump({
                    "n_iter": int(n_iter),
                    "batch_size": int(batch_size),
                    "n_train_sequences": int(n_seqs),
                    "freq_alpha": float(freq_alpha),
                    "freq_w_max": float(freq_w_max),
                    "freq_anchor": str(freq_anchor),
                    "per_epoch": loss_trace,
                }, f, indent=2)

        if save_checkpoint:
            if checkpoint_path is None:
                raise ValueError("save_checkpoint=True requires checkpoint_path")
            _save_checkpoint(
                checkpoint_path,
                model=model,
                artifacts=artifacts,
                model_arch={"n_embd": n_embd, "n_layer": n_layer, "n_head": n_head},
                freq_alpha=freq_alpha,
                freq_w_max=freq_w_max,
                freq_anchor=freq_anchor,
                freq_weights=freq_weights,
                sequence_key=sequence_key,
                sequence_index=sequence_index,
                df_columns=list(df.columns),
            )

    # --- Sample -------------------------------------------------------------
    model.eval()
    sampled_streams: List[np.ndarray] = []
    remaining = n_sequences
    sb = max(1, min(batch_size, n_sequences))
    while remaining > 0:
        b = min(sb, remaining)
        s = mdlm.sample(b, total_len, n_steps=n_sample_steps, device=dev)
        sampled_streams.append(s.cpu().numpy())
        remaining -= b
    sampled = np.concatenate(sampled_streams, axis=0)[:n_sequences]

    return _decode_to_long_df(
        sampled,
        artifacts,
        sequence_key=sequence_key,
        sequence_index=sequence_index,
        df_columns=list(df.columns),
        ref_df=df,
    )
