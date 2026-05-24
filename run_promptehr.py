"""PromptEHR — port of reference/PromptEHR (BART encoder-decoder, span-infilling).

PromptEHR generates synthetic EHR sequences by training a BART encoder-decoder
with a span-infilling denoising objective over per-visit token streams.
Visits are flattened to a token grammar with explicit section markers so that
the decoder can be guided per-code-type at sampling time.

This file is a faithful but minimal port. We keep:
  - The BART encoder-decoder backbone (via transformers.BartForConditionalGeneration).
  - The span-infilling training objective (random spans replaced by a single
    <mask> sentinel; decoder reconstructs the original).
  - The per-visit token grammar with section markers.
  - Code-type-aware sampling, expressed as logit masking via a single shared
    lm_head + a SectionFSM LogitsProcessor. (PromptEHR uses one lm_head per
    code type; for from-scratch training a shared head + grammar mask is
    equivalent in expressivity and far simpler.)

We drop:
  - The HuggingFace Trainer (manual torch loop instead).
  - BartTokenizer / WordLevel string roundtrips (we feed integer ids directly).
  - dill / lightning / pytrial.
  - NumericalConditionalPrompt / CategoricalConditionalPrompt — the run_*.py
    interface has no static (per-patient) features; every column varies per
    visit. Documented intentional omission.

Vocabulary layout (single integer space):
    [NUM block]   sum(n_bins_per_num[j])  — per-column numerical bin slots
    [CAT block]   sum(cat_sizes[j])       — per-column categorical value slots
    [MULTI block] n_multi                 — shared multicat-code slots
    [SPECIALS]    pad, bos, eos, mask, bov, eov,
                  sec_num_o,   sec_num_c,
                  sec_cat_o,   sec_cat_c,
                  sec_multi_o, sec_multi_c

Per-visit grammar (sections present iff the corresponding column group is
non-empty):
    <bov> <sec_num> num_tokens... </sec_num>
          <sec_cat> cat_tokens... </sec_cat>
          <sec_multi> multi_tokens... </sec_multi>
    <eov>

Whole sequence: [bos] <visit_1> <visit_2> ... <visit_L> [eos]

Entry point: `run(df, num_cols, cat_cols, sequence_key, sequence_index, ...,
                  multicat_cols=None) -> pd.DataFrame`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    LogitsProcessor,
    LogitsProcessorList,
)


# ---------------------------------------------------------------------------
# Helpers (mirror run_halo.py)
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


_DEFAULT_MAX_SEQ_LEN_CAP = 1024
_LOSS_IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

_SPECIAL_NAMES = (
    "pad", "bos", "eos", "mask", "bov", "eov",
    "sec_num_o", "sec_num_c",
    "sec_cat_o", "sec_cat_c",
    "sec_multi_o", "sec_multi_c",
)


class _Vocab:
    """Single integer vocabulary with offset blocks."""

    def __init__(
        self,
        n_bins_per_num: List[int],
        cat_sizes: List[int],
        n_multi: int,
    ) -> None:
        self.n_bins_per_num = list(n_bins_per_num)
        self.cat_sizes = list(cat_sizes)
        self.n_multi = int(n_multi)

        # NUM block
        self._num_offsets: List[int] = []
        running = 0
        for k in self.n_bins_per_num:
            self._num_offsets.append(running)
            running += k

        # CAT block
        self._cat_offsets: List[int] = []
        for k in self.cat_sizes:
            self._cat_offsets.append(running)
            running += k

        # MULTI block
        self.multi_offset = running
        running += self.n_multi

        # SPECIALS
        for name in _SPECIAL_NAMES:
            setattr(self, f"{name}_id", running)
            running += 1
        self.total_size = running

        # Cache (lo, hi) ranges for FSM masks.
        self.num_col_ranges = [
            (self._num_offsets[j], self._num_offsets[j] + self.n_bins_per_num[j])
            for j in range(len(self.n_bins_per_num))
        ]
        self.cat_col_ranges = [
            (self._cat_offsets[j], self._cat_offsets[j] + self.cat_sizes[j])
            for j in range(len(self.cat_sizes))
        ]
        self.multi_range = (self.multi_offset, self.multi_offset + self.n_multi)

        # Sanity-check: every assigned id is in [0, total_size).
        assert self.total_size == running, "vocab size mismatch"

    # Encoders --------------------------------------------------------------
    def encode_num(self, col_idx: int, bin_idx: int) -> int:
        return self._num_offsets[col_idx] + bin_idx

    def encode_cat(self, col_idx: int, val_idx: int) -> int:
        return self._cat_offsets[col_idx] + val_idx

    def encode_multi(self, code_idx: int) -> int:
        return self.multi_offset + code_idx

    # Decoder ---------------------------------------------------------------
    def decode(self, tok_id: int) -> Tuple[str, int, int]:
        """Return (kind, col_idx, val_idx). kind in
        {'num', 'cat', 'multi', 'special'}; col_idx/val_idx are -1 for
        kind='special' or 'multi' (for multi, val_idx is the within-block code)."""
        if tok_id < 0 or tok_id >= self.total_size:
            raise ValueError(f"token id {tok_id} outside vocab [0, {self.total_size})")
        for j, (lo, hi) in enumerate(self.num_col_ranges):
            if lo <= tok_id < hi:
                return ("num", j, tok_id - lo)
        for j, (lo, hi) in enumerate(self.cat_col_ranges):
            if lo <= tok_id < hi:
                return ("cat", j, tok_id - lo)
        lo, hi = self.multi_range
        if lo <= tok_id < hi:
            return ("multi", -1, tok_id - lo)
        return ("special", -1, -1)


# ---------------------------------------------------------------------------
# Preprocessing — copied from run_halo.py
# ---------------------------------------------------------------------------

def _split_sequences(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    multicat_cols: Optional[List[str]] = None,
) -> Tuple[List[pd.DataFrame], List[np.ndarray], List]:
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
) -> Tuple[List, dict]:
    if len(multicat_cols) != 1:
        raise ValueError(
            "multicat_cols currently supports exactly one list-valued column"
        )
    col = multicat_cols[0]
    vocab_set = set()
    for cell in df[col]:
        if cell is None:
            continue
        for v in list(cell):
            vocab_set.add(v)
    if not vocab_set:
        raise ValueError(
            f"multi-hot column {col!r} contains no values across the dataset"
        )
    vocab = sorted(vocab_set, key=lambda x: (isinstance(x, str), x))
    token_to_idx = {v: i for i, v in enumerate(vocab)}
    return vocab, token_to_idx


def _fit_preprocessors(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    K_bins: int,
) -> Tuple[
    Optional[KBinsDiscretizer],
    Optional[OrdinalEncoder],
    List[int],
    List[int],
    List[np.ndarray],
]:
    if num_cols:
        num_discretizer = KBinsDiscretizer(
            n_bins=K_bins, encode="ordinal", strategy="quantile",
        )
        num_discretizer.fit(df[num_cols].to_numpy(dtype=np.float64))
        n_bins_per_num = [int(b) for b in num_discretizer.n_bins_]
        bin_centers: List[np.ndarray] = []
        for j, edges in enumerate(num_discretizer.bin_edges_):
            edges = np.asarray(edges, dtype=np.float64)
            centers = (edges[:-1] + edges[1:]) / 2.0
            bin_centers.append(centers[: n_bins_per_num[j]])
    else:
        num_discretizer = None
        n_bins_per_num = []
        bin_centers = []

    if cat_cols:
        cat_transformer = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        )
        cat_transformer.fit(df[cat_cols].astype(str).to_numpy())
        cat_sizes = [len(c) for c in cat_transformer.categories_]
    else:
        cat_transformer = None
        cat_sizes = []

    return num_discretizer, cat_transformer, n_bins_per_num, cat_sizes, bin_centers


# ---------------------------------------------------------------------------
# Token encoders
# ---------------------------------------------------------------------------

def _encode_visit(
    num_bin: Optional[np.ndarray],          # (n_num,) int or None
    cat_enc: Optional[np.ndarray],          # (n_cat,) int or None (may contain -1)
    multi_cell: Optional[List[int]],        # list of code idx (already mapped) or None
    vocab: _Vocab,
    has_num: bool,
    has_cat: bool,
    has_multi: bool,
) -> List[int]:
    out: List[int] = [vocab.bov_id]
    if has_num and num_bin is not None:
        out.append(vocab.sec_num_o_id)
        for j, b in enumerate(num_bin):
            b = int(b)
            b = max(0, min(b, vocab.n_bins_per_num[j] - 1))
            out.append(vocab.encode_num(j, b))
        out.append(vocab.sec_num_c_id)
    if has_cat and cat_enc is not None:
        out.append(vocab.sec_cat_o_id)
        for j, v in enumerate(cat_enc):
            v = int(v)
            if v < 0:
                continue   # OrdinalEncoder unknown → emit nothing for this col
            v = min(v, vocab.cat_sizes[j] - 1)
            out.append(vocab.encode_cat(j, v))
        out.append(vocab.sec_cat_c_id)
    if has_multi and multi_cell is not None:
        out.append(vocab.sec_multi_o_id)
        seen = set()
        for code_idx in multi_cell:
            if code_idx in seen:
                continue
            seen.add(code_idx)
            out.append(vocab.encode_multi(code_idx))
        out.append(vocab.sec_multi_c_id)
    out.append(vocab.eov_id)
    return out


def _encode_sequence(
    sub: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    num_discretizer: Optional[KBinsDiscretizer],
    cat_transformer: Optional[OrdinalEncoder],
    multi_token_to_idx: dict,
    vocab: _Vocab,
    max_seq_len: int,
) -> List[int]:
    has_num, has_cat, has_multi = bool(num_cols), bool(cat_cols), bool(multicat_cols)
    L = len(sub)

    if has_num:
        raw_num = sub[num_cols].to_numpy(dtype=np.float64)
        bin_idx = num_discretizer.transform(raw_num).astype(np.int64)  # (L, n_num)
    else:
        bin_idx = None
    if has_cat:
        raw_cat = sub[cat_cols].astype(str).to_numpy()
        enc_cat = cat_transformer.transform(raw_cat).astype(np.int64)  # (L, n_cat)
    else:
        enc_cat = None
    if has_multi:
        col_name = multicat_cols[0]
        cells_raw = sub[col_name].tolist()
        cells_idx: List[List[int]] = []
        for cell in cells_raw:
            if cell is None:
                cells_idx.append([])
                continue
            mapped = []
            for v in list(cell):
                idx = multi_token_to_idx.get(v)
                if idx is not None:
                    mapped.append(idx)
            cells_idx.append(mapped)
    else:
        cells_idx = None

    tokens: List[int] = [vocab.bos_id]
    for r in range(L):
        v_tokens = _encode_visit(
            num_bin=bin_idx[r] if has_num else None,
            cat_enc=enc_cat[r] if has_cat else None,
            multi_cell=cells_idx[r] if has_multi else None,
            vocab=vocab,
            has_num=has_num, has_cat=has_cat, has_multi=has_multi,
        )
        # Whole-visit truncation: drop trailing visits that wouldn't fit alongside <eos>.
        if len(tokens) + len(v_tokens) + 1 > max_seq_len:
            break
        tokens.extend(v_tokens)
    tokens.append(vocab.eos_id)
    return tokens


# ---------------------------------------------------------------------------
# Span-infilling corruptor
# ---------------------------------------------------------------------------

def _corrupt_spans(
    token_ids: List[int],
    vocab: _Vocab,
    mask_ratio: float,
    mean_span_len: float,
    rng: np.random.Generator,
) -> List[int]:
    """BART-style span infilling: replace random non-overlapping spans with a
    single <mask> token. Operates on the inner range (between [bos] and [eos])
    so the sentinels are preserved.
    """
    n = len(token_ids)
    if n <= 2:
        return list(token_ids)
    inner_lo, inner_hi = 1, n - 1   # exclude bos / eos
    inner_len = inner_hi - inner_lo
    if inner_len <= 0:
        return list(token_ids)

    target_masked = int(round(mask_ratio * inner_len))
    if target_masked <= 0:
        return list(token_ids)

    spans: List[Tuple[int, int]] = []  # (start, end) half-open within inner range
    masked_so_far = 0
    # Cap attempts to avoid pathological infinite loops on tiny sequences.
    for _ in range(4 * inner_len):
        if masked_so_far >= target_masked:
            break
        span_len = max(1, int(rng.poisson(mean_span_len)))
        span_len = min(span_len, inner_len)
        start = int(rng.integers(inner_lo, inner_hi - span_len + 1))
        end = start + span_len
        # Reject overlap with existing spans.
        overlap = False
        for (s, e) in spans:
            if start < e and end > s:
                overlap = True
                break
        if overlap:
            continue
        spans.append((start, end))
        masked_so_far += span_len

    if not spans:
        return list(token_ids)

    spans.sort()
    out: List[int] = list(token_ids[:inner_lo])
    cur = inner_lo
    for (s, e) in spans:
        out.extend(token_ids[cur:s])
        out.append(vocab.mask_id)
        cur = e
    out.extend(token_ids[cur:inner_hi])
    out.extend(token_ids[inner_hi:])
    return out


# ---------------------------------------------------------------------------
# Dataset + collate
# ---------------------------------------------------------------------------

class _TokenSeqDataset(Dataset):
    """Each item resamples its corrupted encoder input on every epoch."""

    def __init__(
        self,
        token_seqs: List[List[int]],
        vocab: _Vocab,
        mask_ratio: float,
        mean_span_len: float,
        seed: int,
    ) -> None:
        self.token_seqs = token_seqs
        self.vocab = vocab
        self.mask_ratio = mask_ratio
        self.mean_span_len = mean_span_len
        self.seed = seed

    def __len__(self) -> int:
        return len(self.token_seqs)

    def __getitem__(self, i: int):
        # Use a per-call rng seeded by (epoch-ish entropy via torch.rand) so
        # that each access produces a different corruption. We simply draw a
        # fresh seed from numpy's global state, which we already seeded once
        # in run() via _set_seed.
        rng = np.random.default_rng()
        clean = self.token_seqs[i]
        corrupted = _corrupt_spans(
            clean, self.vocab, self.mask_ratio, self.mean_span_len, rng,
        )
        return corrupted, clean


def _make_collate(pad_id: int):
    def collate(batch):
        enc_list, lab_list = zip(*batch)
        enc_max = max(len(s) for s in enc_list)
        lab_max = max(len(s) for s in lab_list)
        B = len(batch)
        enc_ids = torch.full((B, enc_max), pad_id, dtype=torch.long)
        enc_mask = torch.zeros((B, enc_max), dtype=torch.long)
        labels = torch.full((B, lab_max), _LOSS_IGNORE_INDEX, dtype=torch.long)
        for b, (e, l) in enumerate(batch):
            enc_ids[b, : len(e)] = torch.tensor(e, dtype=torch.long)
            enc_mask[b, : len(e)] = 1
            labels[b, : len(l)] = torch.tensor(l, dtype=torch.long)
        return {
            "input_ids": enc_ids,
            "attention_mask": enc_mask,
            "labels": labels,
        }
    return collate


# ---------------------------------------------------------------------------
# Section state machine (decoder grammar)
# ---------------------------------------------------------------------------

class SectionFSM:
    """Per-visit grammar enforcer used at sampling time. Stateless: each
    `step` returns a fresh state dict; pure functions allow easy replay."""

    def __init__(
        self,
        vocab: _Vocab,
        num_cols: List[str],
        cat_cols: List[str],
        multicat_cols: List[str],
        max_multi_per_visit: int = 64,
    ) -> None:
        self.vocab = vocab
        self.n_num = len(num_cols)
        self.n_cat = len(cat_cols)
        self.has_multi = bool(multicat_cols)
        self.max_multi = int(max_multi_per_visit)

        # Section order = which sections are present, in fixed order.
        self.section_order: List[str] = []
        if self.n_num > 0:
            self.section_order.append("num")
        if self.n_cat > 0:
            self.section_order.append("cat")
        if self.has_multi:
            self.section_order.append("multi")
        if not self.section_order:
            raise ValueError(
                "no sections present (num_cols, cat_cols, multicat_cols all empty)"
            )

        V = vocab.total_size
        # Pre-build base masks.
        self._mask_only_bov = self._mask({vocab.bov_id})
        self._mask_only_eos = self._mask({vocab.eos_id})
        self._mask_seq = self._mask({vocab.bov_id, vocab.eos_id})
        self._mask_eov = self._mask({vocab.eov_id})

        self._mask_num_col: List[np.ndarray] = []
        for j in range(self.n_num):
            lo, hi = vocab.num_col_ranges[j]
            m = np.zeros(V, dtype=bool); m[lo:hi] = True
            self._mask_num_col.append(m)
        self._mask_num_close = self._mask({vocab.sec_num_c_id})

        self._mask_cat_col: List[np.ndarray] = []
        for j in range(self.n_cat):
            lo, hi = vocab.cat_col_ranges[j]
            m = np.zeros(V, dtype=bool); m[lo:hi] = True
            self._mask_cat_col.append(m)
        self._mask_cat_close = self._mask({vocab.sec_cat_c_id})

        self._mask_multi_close = self._mask({vocab.sec_multi_c_id})
        # multi base: range + close token
        m_multi = np.zeros(V, dtype=bool)
        lo, hi = vocab.multi_range
        m_multi[lo:hi] = True
        m_multi[vocab.sec_multi_c_id] = True
        self._mask_multi_base = m_multi

        # Visit-opener masks: only the first present section's opener.
        self._first_section_opener_id = self._opener_for(self.section_order[0])

    # ------------------------------------------------------------------
    def _mask(self, allowed_ids) -> np.ndarray:
        m = np.zeros(self.vocab.total_size, dtype=bool)
        for i in allowed_ids:
            m[int(i)] = True
        return m

    def _opener_for(self, sec: str) -> int:
        return {
            "num":   self.vocab.sec_num_o_id,
            "cat":   self.vocab.sec_cat_o_id,
            "multi": self.vocab.sec_multi_o_id,
        }[sec]

    def _closer_for(self, sec: str) -> int:
        return {
            "num":   self.vocab.sec_num_c_id,
            "cat":   self.vocab.sec_cat_c_id,
            "multi": self.vocab.sec_multi_c_id,
        }[sec]

    # ------------------------------------------------------------------
    def initial_state(self) -> dict:
        # Phase before any decoder token is consumed.
        return {
            "phase": "PRE_BOS",
            "sec_idx": 0,
            "col": 0,
            "multi_emitted": set(),
        }

    def allowed_mask(self, state: dict) -> np.ndarray:
        v = self.vocab
        phase = state["phase"]
        if phase == "PRE_BOS":
            # First decoder token must be <bos> (BART's decoder_start_token_id).
            return self._mask({v.bos_id})
        if phase == "POST_BOS":
            # Force <bov> as the first content token.
            return self._mask_only_bov
        if phase == "S_SEQ":
            return self._mask_seq                 # <bov> or <eos>
        if phase == "S_VISIT":
            sec_idx = state["sec_idx"]
            if sec_idx < len(self.section_order):
                return self._mask({self._opener_for(self.section_order[sec_idx])})
            else:
                return self._mask_eov
        if phase == "S_NUM":
            j = state["col"]
            if j < self.n_num:
                return self._mask_num_col[j]
            else:
                return self._mask_num_close
        if phase == "S_CAT":
            j = state["col"]
            if j < self.n_cat:
                return self._mask_cat_col[j]
            else:
                return self._mask_cat_close
        if phase == "S_MULTI":
            emitted = state["multi_emitted"]
            multi_count = len(emitted)
            if multi_count >= self.max_multi:
                return self._mask_multi_close
            if not emitted:
                return self._mask_multi_base
            # Subtract already-emitted multi codes.
            m = self._mask_multi_base.copy()
            for tid in emitted:
                m[tid] = False
            return m
        if phase == "S_DONE":
            # Frozen; allow only pad to keep generation cost bounded.
            return self._mask({v.pad_id})
        raise ValueError(f"unknown phase {phase!r}")

    def step(self, state: dict, tok_id: int) -> dict:
        v = self.vocab
        phase = state["phase"]
        sec_idx = state["sec_idx"]
        col = state["col"]
        multi_emitted = state["multi_emitted"]

        if phase == "PRE_BOS":
            if tok_id == v.bos_id:
                return {"phase": "POST_BOS", "sec_idx": 0, "col": 0,
                        "multi_emitted": set()}
            return state

        if phase == "POST_BOS":
            if tok_id == v.bov_id:
                return {"phase": "S_VISIT", "sec_idx": 0, "col": 0,
                        "multi_emitted": set()}
            return state

        if phase == "S_SEQ":
            if tok_id == v.bov_id:
                return {"phase": "S_VISIT", "sec_idx": 0, "col": 0,
                        "multi_emitted": set()}
            if tok_id == v.eos_id:
                return {"phase": "S_DONE", "sec_idx": 0, "col": 0,
                        "multi_emitted": set()}
            return state

        if phase == "S_VISIT":
            # Either a section opener or <eov> after all sections done.
            if sec_idx < len(self.section_order):
                expected_sec = self.section_order[sec_idx]
                if tok_id == self._opener_for(expected_sec):
                    new_phase = {"num": "S_NUM", "cat": "S_CAT", "multi": "S_MULTI"}[expected_sec]
                    return {"phase": new_phase, "sec_idx": sec_idx, "col": 0,
                            "multi_emitted": set()}
                return state
            if tok_id == v.eov_id:
                return {"phase": "S_SEQ", "sec_idx": 0, "col": 0,
                        "multi_emitted": set()}
            return state

        if phase == "S_NUM":
            if col < self.n_num:
                lo, hi = v.num_col_ranges[col]
                if lo <= tok_id < hi:
                    return {"phase": "S_NUM", "sec_idx": sec_idx, "col": col + 1,
                            "multi_emitted": multi_emitted}
                return state
            if tok_id == v.sec_num_c_id:
                return {"phase": "S_VISIT", "sec_idx": sec_idx + 1, "col": 0,
                        "multi_emitted": set()}
            return state

        if phase == "S_CAT":
            if col < self.n_cat:
                lo, hi = v.cat_col_ranges[col]
                if lo <= tok_id < hi:
                    return {"phase": "S_CAT", "sec_idx": sec_idx, "col": col + 1,
                            "multi_emitted": multi_emitted}
                return state
            if tok_id == v.sec_cat_c_id:
                return {"phase": "S_VISIT", "sec_idx": sec_idx + 1, "col": 0,
                        "multi_emitted": set()}
            return state

        if phase == "S_MULTI":
            lo, hi = v.multi_range
            if lo <= tok_id < hi:
                new_emitted = set(multi_emitted)
                new_emitted.add(tok_id)
                return {"phase": "S_MULTI", "sec_idx": sec_idx, "col": 0,
                        "multi_emitted": new_emitted}
            if tok_id == v.sec_multi_c_id:
                return {"phase": "S_VISIT", "sec_idx": sec_idx + 1, "col": 0,
                        "multi_emitted": set()}
            return state

        if phase == "S_DONE":
            return state

        raise ValueError(f"unknown phase {phase!r}")


class SectionFSMLogitsProcessor(LogitsProcessor):
    """HF LogitsProcessor that enforces per-visit grammar at sampling time.

    Stateful: tracks per-row FSM state. Advances incrementally (input_ids
    grows by 1 each call). Defensive replay-from-scratch if the consumed
    length doesn't match the input length (shouldn't happen in normal
    BART generation).
    """

    def __init__(self, fsm: SectionFSM, batch_size: int) -> None:
        self.fsm = fsm
        self.batch_size = batch_size
        self._states: Optional[List[Tuple[dict, int]]] = None  # (state, n_consumed)
        # Pre-stage masks as a single torch tensor (V,) once on first call.
        self._mask_torch_cache: dict = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        if self._states is None or len(self._states) != B:
            self._states = [(self.fsm.initial_state(), 0) for _ in range(B)]

        # Pull input_ids to CPU once (small, length-T row).
        ids_cpu = input_ids.detach().cpu().numpy()
        for b in range(B):
            state, consumed = self._states[b]
            if consumed > T:
                state, consumed = self.fsm.initial_state(), 0
            while consumed < T:
                tid = int(ids_cpu[b, consumed])
                state = self.fsm.step(state, tid)
                consumed += 1
            self._states[b] = (state, consumed)

        # Stack masks on CPU then a single H2D transfer.
        masks_np = np.stack(
            [self.fsm.allowed_mask(self._states[b][0]) for b in range(B)],
            axis=0,
        )
        masks = torch.from_numpy(masks_np).to(scores.device, non_blocking=True)
        scores = scores.masked_fill(~masks, -1e10)
        # Defensive: if a row would have no allowed token, force the safest
        # default (bos) — this only matters if the FSM has a bug.
        row_max = scores.max(dim=-1).values
        if (row_max <= -1e9).any():
            for b in range(B):
                if scores[b].max().item() <= -1e9:
                    scores[b, self.fsm.vocab.bos_id] = 0.0
        return scores


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _build_bart_model(
    vocab: _Vocab,
    n_ctx: int,
    n_layer: int,
    n_head: int,
    n_embd: int,
) -> BartForConditionalGeneration:
    if n_embd % n_head != 0:
        raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
    config = BartConfig(
        vocab_size=vocab.total_size,
        d_model=n_embd,
        encoder_layers=n_layer,
        decoder_layers=n_layer,
        encoder_attention_heads=n_head,
        decoder_attention_heads=n_head,
        encoder_ffn_dim=4 * n_embd,
        decoder_ffn_dim=4 * n_embd,
        max_position_embeddings=n_ctx,
        pad_token_id=vocab.pad_id,
        bos_token_id=vocab.bos_id,
        eos_token_id=vocab.eos_id,
        decoder_start_token_id=vocab.bos_id,
        forced_bos_token_id=None,
        forced_eos_token_id=None,
        dropout=0.1,
        attention_dropout=0.0,
        activation_dropout=0.0,
        init_std=0.02,
        scale_embedding=False,
        tie_word_embeddings=True,
        is_encoder_decoder=True,
    )
    model = BartForConditionalGeneration(config)
    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _train_model(
    model: BartForConditionalGeneration,
    loader: DataLoader,
    n_iter: int,
    lr: float,
    use_amp: bool,
    dev: torch.device,
) -> None:
    use_cuda = dev.type == "cuda"
    model.to(dev)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, n_iter * max(1, len(loader)))
    warmup = max(1, int(0.06 * total_steps))

    def lr_lambda(s: int) -> float:
        return s / warmup if s < warmup else 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for _ep in range(n_iter):
        for batch in loader:
            ids = batch["input_ids"].to(dev, non_blocking=use_cuda)
            mask = batch["attention_mask"].to(dev, non_blocking=use_cuda)
            labels = batch["labels"].to(dev, non_blocking=use_cuda)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_ids=ids, attention_mask=mask, labels=labels)
                loss = out.loss
            if loss is None or not torch.isfinite(loss):
                continue
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            sched.step()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _generate_sequences(
    model: BartForConditionalGeneration,
    vocab: _Vocab,
    fsm: SectionFSM,
    n_sequences: int,
    batch_size: int,
    max_new_tokens: int,
    top_k: int,
    top_p: float,
    temperature: float,
    dev: torch.device,
) -> List[List[int]]:
    """Returns one token-id list per generated sequence (decoder output,
    starting with <bos>, ending at <eos> or max_new_tokens)."""
    model.eval()
    out_seqs: List[List[int]] = []
    remaining = n_sequences
    while remaining > 0:
        B = min(batch_size, remaining)
        # Encoder input: a single <bos> per row (unconditional generation).
        enc_ids = torch.full((B, 1), vocab.bos_id, dtype=torch.long, device=dev)
        enc_mask = torch.ones_like(enc_ids)
        proc = LogitsProcessorList([SectionFSMLogitsProcessor(fsm, batch_size=B)])
        gen = model.generate(
            input_ids=enc_ids,
            attention_mask=enc_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=top_k if top_k > 0 else 0,
            top_p=top_p,
            temperature=temperature if temperature > 0 else 1.0,
            num_beams=1,
            decoder_start_token_id=vocab.bos_id,
            bos_token_id=vocab.bos_id,
            eos_token_id=vocab.eos_id,
            pad_token_id=vocab.pad_id,
            logits_processor=proc,
            use_cache=True,
            return_dict_in_generate=False,
        )
        gen_list = gen.cpu().tolist()
        for row in gen_list:
            out_seqs.append(row)
        remaining -= B
    return out_seqs[:n_sequences]


# ---------------------------------------------------------------------------
# Decode tokens → row dicts
# ---------------------------------------------------------------------------

def _decode_tokens_to_rows(
    token_seq: List[int],
    vocab: _Vocab,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    cat_transformer: Optional[OrdinalEncoder],
    multi_vocab: List,
    num_bin_centers: List[np.ndarray],
) -> dict:
    """Walk a generated token list and decode visits into per-column lists."""
    rows = {c: [] for c in num_cols + cat_cols + multicat_cols}
    has_num, has_cat, has_multi = bool(num_cols), bool(cat_cols), bool(multicat_cols)

    n = len(token_seq)
    i = 0
    while i < n:
        if token_seq[i] != vocab.bov_id:
            if token_seq[i] == vocab.eos_id:
                break
            i += 1
            continue
        i += 1   # consume <bov>

        # Per-visit accumulators with defaults.
        num_vals: List[Optional[float]] = [None] * len(num_cols)
        cat_vals: List[Optional[object]] = [None] * len(cat_cols)
        multi_lst: List[object] = []

        # Walk until <eov> or <eos>.
        while i < n and token_seq[i] != vocab.eov_id and token_seq[i] != vocab.eos_id:
            t = token_seq[i]
            try:
                kind, col, val = vocab.decode(t)
            except ValueError:
                i += 1
                continue
            if kind == "num" and col < len(num_vals) and num_vals[col] is None:
                bin_clip = min(val, len(num_bin_centers[col]) - 1) if num_bin_centers else 0
                if num_bin_centers and len(num_bin_centers[col]) > 0:
                    num_vals[col] = float(num_bin_centers[col][bin_clip])
            elif kind == "cat" and col < len(cat_vals) and cat_vals[col] is None:
                if cat_transformer is not None and val < len(cat_transformer.categories_[col]):
                    cat_vals[col] = cat_transformer.categories_[col][val]
            elif kind == "multi" and 0 <= val < len(multi_vocab):
                multi_lst.append(multi_vocab[val])
            i += 1

        # Consume <eov>.
        if i < n and token_seq[i] == vocab.eov_id:
            i += 1

        # Fill defaults.
        for j, c in enumerate(num_cols):
            if num_vals[j] is None:
                num_vals[j] = float(num_bin_centers[j][0]) if num_bin_centers else 0.0
            rows[c].append(num_vals[j])
        for j, c in enumerate(cat_cols):
            if cat_vals[j] is None:
                cat_vals[j] = cat_transformer.categories_[j][0] if cat_transformer is not None else ""
            rows[c].append(cat_vals[j])
        if has_multi:
            seen = set()
            dedup: List[object] = []
            for v in multi_lst:
                if v in seen:
                    continue
                seen.add(v)
                dedup.append(v)
            dedup.sort(key=lambda x: (isinstance(x, str), x))
            rows[multicat_cols[0]].append(dedup)

        if i < n and token_seq[i] == vocab.eos_id:
            break

    return rows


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
    n_iter: int = 25,
    batch_size: int = 32,
    n_sequences: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    n_layer: int = 3,
    n_head: int = 4,
    n_embd: int = 128,
    K_bins: int = 20,
    lr: float = 5e-5,
    mask_ratio: float = 0.15,
    mean_span_len: float = 3.0,
    top_k: int = 0,
    top_p: float = 1.0,
    temperature: float = 1.0,
    max_multi_per_visit: int = 64,
    use_amp: Optional[bool] = None,
    device: str = "cuda",
    random_state: int = 0,
) -> pd.DataFrame:
    """PromptEHR (BART encoder-decoder + span-infilling) for the seq-multicat
    baseline interface.

    Input: long-form DataFrame with `sequence_key` + `sequence_index` columns
    identifying each sequence and its row ordering. Returns a long-form
    DataFrame with the same columns; each generated sequence has its own
    unique value in `sequence_key`.
    """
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

    _set_seed(random_state)
    dev = _resolve_device(device)
    use_cuda = dev.type == "cuda"
    if use_amp is None:
        use_amp = use_cuda

    # --- Split + preprocess -------------------------------------------------
    temporal, horizons, _seq_keys = _split_sequences(
        df, num_cols, cat_cols, sequence_key, sequence_index, multicat_cols,
    )
    n_seqs = len(temporal)
    if n_seqs == 0:
        raise ValueError("no sequences found")
    if n_sequences is None:
        n_sequences = n_seqs
    batch_size = max(1, min(batch_size, n_seqs))

    num_discretizer, cat_transformer, n_bins_per_num, cat_sizes, num_bin_centers = (
        _fit_preprocessors(df, num_cols, cat_cols, K_bins)
    )

    if multicat_cols:
        multi_vocab, multi_token_to_idx = _fit_multihot_vocab(df, multicat_cols)
        n_multi = len(multi_vocab)
    else:
        multi_vocab, multi_token_to_idx = [], {}
        n_multi = 0

    vocab = _Vocab(
        n_bins_per_num=n_bins_per_num, cat_sizes=cat_sizes, n_multi=n_multi,
    )

    # Per-visit token length (worst case): bov + (1 + n_num + 1) + (1 + n_cat + 1)
    #   + (1 + max_active_multi + 1) + eov
    # Pad max_seq_len cap accordingly.
    if max_seq_len is None:
        # Estimate empirical token length per sequence; cap at the global default.
        sample_lens = []
        for sub in temporal[: min(64, len(temporal))]:
            seq_tokens = _encode_sequence(
                sub, num_cols, cat_cols, multicat_cols,
                num_discretizer, cat_transformer, multi_token_to_idx,
                vocab, max_seq_len=10**9,
            )
            sample_lens.append(len(seq_tokens))
        nat_max_len = max(sample_lens) if sample_lens else 64
        max_seq_len = min(nat_max_len, _DEFAULT_MAX_SEQ_LEN_CAP)
    max_seq_len = max(8, int(max_seq_len))
    n_ctx = max_seq_len + 4   # small slack for bos/eos and BART position bounds

    # --- Encode all sequences -----------------------------------------------
    token_seqs: List[List[int]] = []
    for sub in temporal:
        toks = _encode_sequence(
            sub, num_cols, cat_cols, multicat_cols,
            num_discretizer, cat_transformer, multi_token_to_idx,
            vocab, max_seq_len=max_seq_len,
        )
        token_seqs.append(toks)

    # --- Build BART model ---------------------------------------------------
    model = _build_bart_model(
        vocab=vocab, n_ctx=n_ctx, n_layer=n_layer, n_head=n_head, n_embd=n_embd,
    )

    # --- Train --------------------------------------------------------------
    dataset = _TokenSeqDataset(
        token_seqs=token_seqs, vocab=vocab,
        mask_ratio=mask_ratio, mean_span_len=mean_span_len, seed=random_state,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        pin_memory=use_cuda, num_workers=0,
        collate_fn=_make_collate(vocab.pad_id),
    )
    _train_model(
        model, loader, n_iter=n_iter, lr=lr, use_amp=use_amp, dev=dev,
    )

    # --- Sample -------------------------------------------------------------
    fsm = SectionFSM(
        vocab=vocab, num_cols=num_cols, cat_cols=cat_cols,
        multicat_cols=multicat_cols, max_multi_per_visit=max_multi_per_visit,
    )
    max_new_tokens = max_seq_len + 4
    gen_seqs = _generate_sequences(
        model=model, vocab=vocab, fsm=fsm,
        n_sequences=n_sequences, batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        top_k=top_k, top_p=top_p, temperature=temperature, dev=dev,
    )

    # --- Decode + reassemble ------------------------------------------------
    decoded: List[dict] = []
    for seq in gen_seqs:
        rows = _decode_tokens_to_rows(
            seq, vocab, num_cols, cat_cols, multicat_cols,
            cat_transformer, multi_vocab, num_bin_centers,
        )
        decoded.append(rows)

    rng = np.random.default_rng(random_state + 1)
    out_frames: List[pd.DataFrame] = []
    for sid, rows in enumerate(decoded):
        L_gen = len(next(iter(rows.values()))) if rows else 0
        if L_gen == 0:
            # Model emitted <eos> immediately — fall back to a single default visit.
            L_gen = 1
            for j, c in enumerate(num_cols):
                rows[c] = [float(num_bin_centers[j][0])]
            for j, c in enumerate(cat_cols):
                rows[c] = [cat_transformer.categories_[j][0]]
            if multicat_cols:
                rows[multicat_cols[0]] = [[]]

        src = int(rng.integers(0, len(horizons)))
        src_h = horizons[src]
        if len(src_h) >= L_gen:
            chosen_h = src_h[:L_gen]
        else:
            tile = (L_gen + len(src_h) - 1) // len(src_h)
            chosen_h = np.tile(src_h, tile)[:L_gen]

        sub = pd.DataFrame(rows)
        sub[sequence_key] = sid
        sub[sequence_index] = chosen_h
        out_frames.append(sub)

    out = pd.concat(out_frames, axis=0, ignore_index=True)

    # Restore dtypes.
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
