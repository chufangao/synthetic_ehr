"""HALO — port of the inpatient bit-vector autoregressive transformer
(reference/HALO_Inpatient/model.py + train_model.py + test_model.py).

HALO models a sequence as a stack of multi-hot bit vectors over a shared
vocabulary. A causal transformer encodes the visit sequence; a fine-grained
autoregressive head with triangular weight masking samples codes one at a
time within each visit. Special tokens (START / END_VISIT / PAD) frame each
sequence; sampling stops on END_VISIT.

Vocab layout (concatenated tail-to-head into a single bit vector per visit):
    [num bins] [regular cat values] [multi-hot vocab] [START] [END_VISIT] [PAD]
Numerical columns are discretized via sklearn KBinsDiscretizer (quantile);
each bin is a vocab slot and contributes exactly one active bit per visit.
Regular categorical columns map to one-hot blocks. Multi-hot columns
contribute one bit per active token (truly multi-hot).

Intentional simplifications vs reference:
  - No label-conditioning slot (the benchmark interface has no patient labels).
  - Numerical columns discretized into K bins (the reference inpatient model
    is purely discrete; the continuous_variables/ extension is out of scope).
  - Single-stage training (no separate label-prior model).

Entry point: `run(df, num_cols, cat_cols, sequence_key, sequence_index, ...,
                  multicat_cols=None) -> pd.DataFrame`.
"""

from __future__ import annotations

import copy
import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder


# ---------------------------------------------------------------------------
# Helpers (mirror run_seqsyntab.py)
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


_DEFAULT_MAX_SEQ_LEN_CAP = 512


# ---------------------------------------------------------------------------
# Vocabulary layout
# ---------------------------------------------------------------------------

class _VocabLayout:
    """Bit-vector vocabulary slot assignment. Plain class (not @dataclass)."""

    def __init__(
        self,
        n_bins_per_num: List[int],
        cat_sizes: List[int],
        n_multi: int,
    ) -> None:
        self.n_bins_per_num = list(n_bins_per_num)
        self.cat_sizes = list(cat_sizes)
        self.n_multi = int(n_multi)

        self._num_offsets: List[int] = []
        running = 0
        for k in self.n_bins_per_num:
            self._num_offsets.append(running)
            running += k
        self.total_num_slots = running

        self._cat_offsets: List[int] = []
        for k in self.cat_sizes:
            self._cat_offsets.append(running)
            running += k
        self.total_cat_slots = running - self.total_num_slots

        self.multi_offset = running
        running += self.n_multi

        self.start_idx = running
        self.end_idx = running + 1
        self.pad_idx = running + 2
        self.total_vocab = running + 3

    def num_offset_for(self, j: int) -> int:
        return self._num_offsets[j]

    def cat_offset_for(self, j: int) -> int:
        return self._cat_offsets[j]


# ---------------------------------------------------------------------------
# Preprocessing: long-form DataFrame → padded bit-vector tensor
# ---------------------------------------------------------------------------

def _split_sequences(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    multicat_cols: Optional[List[str]] = None,
) -> Tuple[List[pd.DataFrame], List[np.ndarray], List]:
    """Group df by sequence_key, sort by sequence_index. Mirrors
    run_seqsyntab._split_sequences."""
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
    """Build a shared vocabulary across all list-valued multi-hot cells."""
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
    """Fit row-level transformers. Returns
    (num_discretizer, cat_transformer, n_bins_per_num, cat_sizes, num_bin_centers).
    `n_bins_per_num[j]` may be < K_bins if KBinsDiscretizer collapsed bins."""
    if num_cols:
        num_discretizer = KBinsDiscretizer(
            n_bins=K_bins, encode="ordinal", strategy="quantile",
        )
        num_discretizer.fit(df[num_cols].to_numpy(dtype=np.float64))
        n_bins_per_num = [int(b) for b in num_discretizer.n_bins_]
        # Per-column bin centers (midpoint of each bin's edges) for inverse decode.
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


def _build_sparse_bits(
    temporal: List[pd.DataFrame],
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    num_discretizer: Optional[KBinsDiscretizer],
    cat_transformer: Optional[OrdinalEncoder],
    multi_token_to_idx: dict,
    layout: _VocabLayout,
    n_ctx: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Tensor, List[int]]:
    """Build per-sequence sparse (slot, vocab) coordinate arrays + loss mask.
    Layout (mirrors HALO train_model.py:33-59 minus the label slot):
        slot 0:           START
        slots 1..L:       visits (with END_VISIT bit OR'd at slot L per ref)
        slots L+1..n_ctx: PAD

    Memory: O(total_active_bits) instead of O(N * n_ctx * total_vocab) — the
    dense form is ~42 GB on full MIMIC. The collate_fn densifies one batch at
    a time (~37 MB at B=32 / V=6.6k).

    Returns:
        sparse_bits: list of N tuples (slot_idx, vocab_idx), both int32 ndarrays
        mask:        (N, n_ctx-1, 1) float32 — already left-shifted to align
                                                 with HALOModel.forward's label shift
        lens:        per-seq unpadded visit counts (clipped to n_ctx - 2)
    """
    N = len(temporal)
    sparse_bits: List[Tuple[np.ndarray, np.ndarray]] = []
    mask = np.zeros((N, n_ctx, 1), dtype=np.float32)
    lens: List[int] = []
    max_visits = n_ctx - 2  # leave room for START at slot 0 and PAD at slot L+1

    for i, sub in enumerate(temporal):
        L = min(len(sub), max_visits)
        lens.append(L)

        slot_acc: List[np.ndarray] = []
        vocab_acc: List[np.ndarray] = []

        # START at slot 0
        slot_acc.append(np.array([0], dtype=np.int32))
        vocab_acc.append(np.array([layout.start_idx], dtype=np.int32))

        if L > 0:
            sub_use = sub.iloc[:L]
            row_slots = np.arange(1, L + 1, dtype=np.int32)

            if num_cols:
                raw_num = sub_use[num_cols].to_numpy(dtype=np.float64)
                bin_idx = num_discretizer.transform(raw_num).astype(np.int64)
                for j in range(len(num_cols)):
                    base = layout.num_offset_for(j)
                    n_bins_j = layout.n_bins_per_num[j]
                    col = np.clip(bin_idx[:, j], 0, n_bins_j - 1)
                    slot_acc.append(row_slots)
                    vocab_acc.append((base + col).astype(np.int32))

            if cat_cols:
                raw_cat = sub_use[cat_cols].astype(str).to_numpy()
                enc_cat = cat_transformer.transform(raw_cat).astype(np.int64)
                for j in range(len(cat_cols)):
                    base = layout.cat_offset_for(j)
                    size_j = layout.cat_sizes[j]
                    col = enc_cat[:, j]
                    valid = col >= 0  # OrdinalEncoder unknown → -1
                    rows = np.nonzero(valid)[0]
                    if rows.size:
                        cols_clip = np.clip(col[valid], 0, size_j - 1)
                        slot_acc.append((1 + rows).astype(np.int32))
                        vocab_acc.append((base + cols_clip).astype(np.int32))

            if multicat_cols:
                col_name = multicat_cols[0]
                cells = sub_use[col_name].tolist()
                m_slots: List[int] = []
                m_vocab: List[int] = []
                for r, cell in enumerate(cells):
                    if cell is None:
                        continue
                    for v in list(cell):
                        idx = multi_token_to_idx.get(v)
                        if idx is not None:
                            m_slots.append(1 + r)
                            m_vocab.append(layout.multi_offset + idx)
                if m_slots:
                    slot_acc.append(np.asarray(m_slots, dtype=np.int32))
                    vocab_acc.append(np.asarray(m_vocab, dtype=np.int32))

            # END_VISIT bit OR'd onto last visit slot (matches reference)
            slot_acc.append(np.array([L], dtype=np.int32))
            vocab_acc.append(np.array([layout.end_idx], dtype=np.int32))

            # Mask covers visit slots [1..L] inclusive (incl. END_VISIT slot).
            mask[i, 1 : L + 1, 0] = 1.0

        # PAD slots [L+1, n_ctx)
        if L + 1 < n_ctx:
            n_pad = n_ctx - (L + 1)
            slot_acc.append(np.arange(L + 1, n_ctx, dtype=np.int32))
            vocab_acc.append(np.full(n_pad, layout.pad_idx, dtype=np.int32))

        sparse_bits.append(
            (np.concatenate(slot_acc), np.concatenate(vocab_acc))
        )

    # HALOModel.forward shifts labels by 1 (drops slot 0); align mask the same way.
    mask_t = torch.from_numpy(mask[:, 1:, :].copy())
    return sparse_bits, mask_t, lens


class _SparseBitDataset(Dataset):
    """Holds CSR-style (slot, vocab) coords + per-seq mask. Densification
    happens in the collate_fn so peak memory is O(batch * n_ctx * vocab)."""

    def __init__(
        self,
        sparse_bits: List[Tuple[np.ndarray, np.ndarray]],
        mask: Tensor,
    ) -> None:
        self.sparse_bits = sparse_bits
        self.mask = mask

    def __len__(self) -> int:
        return len(self.sparse_bits)

    def __getitem__(self, i: int):
        slots, vocab = self.sparse_bits[i]
        return slots, vocab, self.mask[i]


def _make_collate(n_ctx: int, total_vocab: int):
    def collate(batch):
        B = len(batch)
        X = torch.zeros((B, n_ctx, total_vocab), dtype=torch.float32)
        masks = torch.empty((B, n_ctx - 1, 1), dtype=torch.float32)
        for b, (slots, vocab, m) in enumerate(batch):
            if slots.size:
                X[b, torch.from_numpy(slots).long(),
                  torch.from_numpy(vocab).long()] = 1.0
            masks[b] = m
        return X, masks

    return collate


# ---------------------------------------------------------------------------
# Model — port of reference/HALO_Inpatient/model.py
# ---------------------------------------------------------------------------

def _gelu(x: Tensor) -> Tensor:
    return 0.5 * x * (
        1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3)))
    )


class _LayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class _Conv1D(nn.Module):
    def __init__(self, nf: int, nx: int) -> None:
        super().__init__()
        self.nf = nf
        w = torch.empty(nx, nf)
        nn.init.normal_(w, std=0.02)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(nf))

    def forward(self, x: Tensor) -> Tensor:
        size_out = x.size()[:-1] + (self.nf,)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        return x.view(*size_out)


class _Attention(nn.Module):
    def __init__(self, n_embd: int, n_ctx: int, n_head: int, scale: bool = True) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(n_ctx, n_ctx)).view(1, 1, n_ctx, n_ctx),
        )
        self.n_head = n_head
        self.split_size = n_embd
        self.scale = scale
        self.c_attn = _Conv1D(n_embd * 3, n_embd)
        self.c_proj = _Conv1D(n_embd, n_embd)

    def _attn(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        w = torch.matmul(q, k)
        if self.scale:
            w = w / math.sqrt(v.size(-1))
        nd, ns = w.size(-2), w.size(-1)
        b = self.bias[:, :, ns - nd : ns, :ns]
        w = w * b - 1e10 * (1 - b)
        w = F.softmax(w, dim=-1)
        return torch.matmul(w, v)

    def split_heads(self, x: Tensor, k: bool = False) -> Tensor:
        new_x_shape = x.size()[:-1] + (self.n_head, x.size(-1) // self.n_head)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 3, 1) if k else x.permute(0, 2, 1, 3)

    def merge_heads(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 1, 3).contiguous()
        new_x_shape = x.size()[:-2] + (x.size(-2) * x.size(-1),)
        return x.view(*new_x_shape)

    def forward(self, x: Tensor) -> Tensor:
        x = self.c_attn(x)
        query, key, value = x.split(self.split_size, dim=2)
        query = self.split_heads(query)
        key = self.split_heads(key, k=True)
        value = self.split_heads(value)
        a = self._attn(query, key, value)
        a = self.merge_heads(a)
        return self.c_proj(a)


class _MLP(nn.Module):
    def __init__(self, n_state: int, n_embd: int) -> None:
        super().__init__()
        self.c_fc = _Conv1D(n_state, n_embd)
        self.c_proj = _Conv1D(n_embd, n_state)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(_gelu(self.c_fc(x)))


class _Block(nn.Module):
    def __init__(
        self, n_embd: int, n_ctx: int, n_head: int, layer_norm_eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.ln_1 = _LayerNorm(n_embd, eps=layer_norm_eps)
        self.attn = _Attention(n_embd, n_ctx, n_head, scale=True)
        self.ln_2 = _LayerNorm(n_embd, eps=layer_norm_eps)
        self.mlp = _MLP(4 * n_embd, n_embd)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class _CoarseTransformer(nn.Module):
    def __init__(
        self,
        total_vocab: int,
        n_positions: int,
        n_ctx: int,
        n_embd: int,
        n_layer: int,
        n_head: int,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.vis_embed_mat = nn.Linear(total_vocab, n_embd, bias=False)
        self.pos_embed_mat = nn.Embedding(n_positions, n_embd)
        block = _Block(n_embd, n_ctx, n_head, layer_norm_eps=layer_norm_eps)
        self.h = nn.ModuleList([copy.deepcopy(block) for _ in range(n_layer)])
        self.ln_f = _LayerNorm(n_embd, eps=layer_norm_eps)

    def forward(self, input_visits: Tensor) -> Tensor:
        T = input_visits.size(1)
        position_ids = torch.arange(T, dtype=torch.long, device=input_visits.device)
        position_ids = position_ids.unsqueeze(0).expand(input_visits.size(0), T)
        h = self.vis_embed_mat(input_visits) + self.pos_embed_mat(position_ids)
        for block in self.h:
            h = block(h)
        return self.ln_f(h)


class _AutoregressiveLinear(nn.Linear):
    """Square Linear with a lower-triangular weight mask (model.py:157-164)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=True)
        self.register_buffer(
            "mask", torch.tril(torch.ones(in_features, out_features)).int()
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.mask * self.weight, self.bias)


class _FineAutoregressiveHead(nn.Module):
    def __init__(self, n_embd: int, total_vocab: int) -> None:
        super().__init__()
        d = n_embd + total_vocab
        self.auto1 = _AutoregressiveLinear(d, d)
        self.auto2 = _AutoregressiveLinear(d, d)
        self.n_embd = n_embd
        self.tot_vocab = total_vocab

    def forward(self, history: Tensor, input_visits: Tensor) -> Tensor:
        history = history[:, :-1, :]
        input_visits = input_visits[:, 1:, :]
        x = torch.cat((history, input_visits), dim=2)
        return self.auto2(torch.relu(self.auto1(x)))[:, :, self.n_embd - 1 : -1]

    def sample(self, history: Tensor, input_visits: Tensor) -> Tensor:
        history = history[:, :-1, :]
        input_visits = input_visits[:, 1:, :]
        cur = torch.cat((history, input_visits), dim=2)[:, -1, :].unsqueeze(1)
        return self.auto2(torch.relu(self.auto1(cur)))[:, :, self.n_embd - 1 : -1]


class _HALOModel(nn.Module):
    def __init__(
        self,
        layout: _VocabLayout,
        n_ctx: int,
        n_embd: int,
        n_layer: int,
        n_head: int,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.transformer = _CoarseTransformer(
            total_vocab=layout.total_vocab,
            n_positions=n_ctx,
            n_ctx=n_ctx,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            layer_norm_eps=layer_norm_eps,
        )
        self.ehr_head = _FineAutoregressiveHead(n_embd, layout.total_vocab)

    def forward(
        self,
        input_visits: Tensor,
        ehr_labels: Optional[Tensor] = None,
        ehr_masks: Optional[Tensor] = None,
        pos_loss_weight: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        h = self.transformer(input_visits)
        code_logits = self.ehr_head(h, input_visits)
        code_probs = torch.sigmoid(code_logits)
        if ehr_labels is None:
            return code_probs
        shift_labels = ehr_labels[..., 1:, :].contiguous()
        loss_weights = None
        if pos_loss_weight is not None:
            loss_weights = torch.ones_like(code_probs)
            loss_weights = loss_weights + (pos_loss_weight - 1.0) * shift_labels
        if ehr_masks is not None:
            code_probs = code_probs * ehr_masks
            shift_labels = shift_labels * ehr_masks
            if loss_weights is not None:
                loss_weights = loss_weights * ehr_masks
        bce = nn.BCELoss(weight=loss_weights)
        loss = bce(code_probs, shift_labels)
        return loss, code_probs, shift_labels

    @torch.no_grad()
    def sample(self, input_visits: Tensor, random: bool = True) -> Tensor:
        """Faithful to reference HALO sampling (model.py:216-237) — preserves
        the shared-`first` quirk where one vocab position per outer iteration
        is committed to all batch elements. Vectorized vs the reference: the
        per-bit `nonzero(...).min().item()` is replaced by a uint8 `argmax` on
        the per-column "any" mask, halving host syncs to one per outer iter."""
        h = self.transformer(input_visits)
        V = self.ehr_head.tot_vocab
        cur_pos = 0
        while cur_pos < V:
            next_logits = self.ehr_head.sample(h, input_visits)  # (B, 1, V)
            next_probs = torch.sigmoid(next_logits[:, 0, :])      # (B, V)
            visit = torch.bernoulli(next_probs) if random else torch.round(next_probs)
            # Smallest position ≥ cur_pos where any batch element has a 1.
            remaining_any = visit[:, cur_pos:].any(dim=0).to(torch.uint8)
            first_t = remaining_any.argmax()                      # 0 if no 1s
            if int(remaining_any[first_t].item()) == 0:
                break
            target = cur_pos + int(first_t.item())
            input_visits[:, -1, target] = visit[:, target]
            cur_pos = target + 1
        return input_visits


# ---------------------------------------------------------------------------
# Sampling driver
# ---------------------------------------------------------------------------

def _sample_batch(
    model: _HALOModel,
    layout: _VocabLayout,
    b: int,
    n_ctx: int,
    dev: torch.device,
    random: bool = True,
) -> Tensor:
    """Generate `b` sequences of (n_ctx, total_vocab) bit vectors. Mirrors
    reference test_model.py:169-183 sample_sequence."""
    V = layout.total_vocab
    prev = torch.zeros((b, 1, V), device=dev)
    prev[:, 0, layout.start_idx] = 1.0
    empty = torch.zeros((b, 1, V), device=dev)
    for _ in range(n_ctx - 1):
        cur_in = torch.cat([prev, empty], dim=1)
        prev = model.sample(cur_in, random=random)
        # Early-exit when every batch element has emitted END_VISIT somewhere.
        if torch.all(prev[:, :, layout.end_idx].sum(dim=1) > 0):
            break
    cur_T = prev.shape[1]
    if cur_T < n_ctx:
        pad = torch.zeros((b, n_ctx - cur_T, V), device=dev)
        pad[:, :, layout.pad_idx] = 1.0
        prev = torch.cat([prev, pad], dim=1)
    return prev


# ---------------------------------------------------------------------------
# Decode bit-vector sequences → long-form DataFrame
# ---------------------------------------------------------------------------

def _decode_sequences(
    bits: np.ndarray,                       # (N, n_ctx, V) float
    layout: _VocabLayout,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    cat_transformer: Optional[OrdinalEncoder],
    multi_vocab: List,
    num_bin_centers: List[np.ndarray],
) -> List[dict]:
    """Per generated sequence, decode bit pattern at each visit slot back into
    a row dict. Returns a list (one entry per sequence) of {col: list_of_cells}."""
    N, T, _V = bits.shape
    out: List[dict] = []
    for i in range(N):
        # Find first slot with END_VISIT bit set; otherwise full length.
        end_hits = np.nonzero(bits[i, :, layout.end_idx] > 0.5)[0]
        end_pos = int(end_hits[0]) if end_hits.size else T - 1

        rows = {c: [] for c in num_cols + cat_cols + multicat_cols}
        # Visit slots are [1, 2, ..., end_pos]; END_VISIT is OR'd onto end_pos.
        for t in range(1, end_pos + 1):
            visit = bits[i, t]

            for j, c in enumerate(num_cols):
                base = layout.num_offset_for(j)
                n_bins_j = layout.n_bins_per_num[j]
                slice_ = visit[base : base + n_bins_j]
                # Argmax on logits-shaped block; ties resolve to lowest index.
                bin_idx = int(np.argmax(slice_)) if slice_.size else 0
                bin_idx = min(bin_idx, n_bins_j - 1)
                rows[c].append(float(num_bin_centers[j][bin_idx]))

            for j, c in enumerate(cat_cols):
                base = layout.cat_offset_for(j)
                size_j = layout.cat_sizes[j]
                slice_ = visit[base : base + size_j]
                cat_idx = int(np.argmax(slice_)) if slice_.size else 0
                cat_idx = min(cat_idx, size_j - 1)
                rows[c].append(cat_transformer.categories_[j][cat_idx])

            if multicat_cols:
                col_name = multicat_cols[0]
                slice_ = visit[layout.multi_offset : layout.multi_offset + layout.n_multi]
                active = np.nonzero(slice_ > 0.5)[0]
                rows[col_name].append([multi_vocab[int(a)] for a in active])

        out.append(rows)
    return out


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
    n_layer: int = 6,
    n_head: int = 4,
    n_embd: int = 128,
    K_bins: int = 20,
    pos_loss_weight: Optional[float] = None,
    lr: float = 1e-4,
    sample_random: bool = True,
    device: str = "cuda",
    random_state: int = 0,
    save_checkpoint: bool = False,
    checkpoint_path: Optional[str] = None,
    checkpoint_epochs: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Port of HALO (reference/HALO_Inpatient) for the seq-multicat baseline
    interface.

    Input: long-form DataFrame with `sequence_key` + `sequence_index` columns
    identifying each sequence and its row ordering. Returns a long-form
    DataFrame with the same columns and `n_sequences * (≤max_seq_len)` rows.
    Each generated sequence has its own unique value in `sequence_key`.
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

    # --- Split + preprocess -------------------------------------------------
    temporal, horizons, _seq_keys = _split_sequences(
        df, num_cols, cat_cols, sequence_key, sequence_index, multicat_cols
    )
    n_seqs = len(temporal)
    if n_seqs == 0:
        raise ValueError("no sequences found")
    if n_sequences is None:
        n_sequences = n_seqs
    batch_size = max(1, min(batch_size, n_seqs))

    nat_max_len = max(len(s) for s in temporal)
    if max_seq_len is None:
        max_seq_len = min(nat_max_len, _DEFAULT_MAX_SEQ_LEN_CAP)
    max_seq_len = max(1, max_seq_len)
    n_ctx = max_seq_len + 2  # +1 for START, +1 for trailing PAD

    num_discretizer, cat_transformer, n_bins_per_num, cat_sizes, num_bin_centers = (
        _fit_preprocessors(df, num_cols, cat_cols, K_bins)
    )

    if multicat_cols:
        multi_vocab, multi_token_to_idx = _fit_multihot_vocab(df, multicat_cols)
        n_multi = len(multi_vocab)
    else:
        multi_vocab, multi_token_to_idx = [], {}
        n_multi = 0

    layout = _VocabLayout(
        n_bins_per_num=n_bins_per_num, cat_sizes=cat_sizes, n_multi=n_multi
    )

    sparse_bits, mask, _lens = _build_sparse_bits(
        temporal, num_cols, cat_cols, multicat_cols,
        num_discretizer, cat_transformer, multi_token_to_idx,
        layout, n_ctx,
    )

    # n_head must divide n_embd; the head also needs head_dim >= 1.
    if n_embd % n_head != 0:
        raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")

    # --- Train --------------------------------------------------------------
    model = _HALOModel(
        layout=layout, n_ctx=n_ctx, n_embd=n_embd, n_layer=n_layer, n_head=n_head,
    ).to(dev)
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    loader = DataLoader(
        _SparseBitDataset(sparse_bits, mask),
        batch_size=batch_size, shuffle=True, pin_memory=use_cuda, num_workers=0,
        collate_fn=_make_collate(n_ctx, layout.total_vocab),
    )

    def _save_ckpt(path):
        save_halo_checkpoint(
            path, model=model, layout=layout,
            n_ctx=n_ctx, n_embd=n_embd, n_layer=n_layer, n_head=n_head,
            num_cols=num_cols, cat_cols=cat_cols, multicat_cols=multicat_cols,
            sequence_key=sequence_key, sequence_index=sequence_index,
            cat_transformer=cat_transformer, num_bin_centers=num_bin_centers,
            multi_vocab=multi_vocab, multi_token_to_idx=multi_token_to_idx,
            df_columns=list(df.columns), sample_random=sample_random,
        )

    # plan4 W7: a *modestly*-trained HALO is the ideal calibration target — its
    # sigmoid head over-emits the rare tail. The right epoch budget (over-emits
    # but is not pathologically slow to sample) is found empirically, so we can
    # snapshot several milestones in ONE run: `checkpoint_epochs=[3,6,...]`
    # writes <stem>_ep{N}.pt alongside the final checkpoint_path.
    ckpt_eps = set(int(e) for e in (checkpoint_epochs or []))
    ckpt_stem = None
    if checkpoint_path is not None:
        from pathlib import Path as _P
        _p = _P(checkpoint_path)
        ckpt_stem = str(_p.with_suffix(""))

    model.train()
    for _ep in range(n_iter):
        for xb, mb in loader:
            xb = xb.to(dev, non_blocking=use_cuda)
            mb = mb.to(dev, non_blocking=use_cuda)
            optim.zero_grad()
            out = model(xb, ehr_labels=xb, ehr_masks=mb, pos_loss_weight=pos_loss_weight)
            loss = out[0]
            if not torch.isfinite(loss):
                continue
            loss.backward()
            optim.step()
        if (_ep + 1) in ckpt_eps and ckpt_stem is not None:
            _save_ckpt(f"{ckpt_stem}_ep{_ep + 1}.pt")
            model.train()

    # --- Save checkpoint (plan4 W7: reuse the trained model for inference-time
    #     calibrated guidance via paper2/figures/halo_calib.py) ---------------
    if save_checkpoint and checkpoint_path is not None:
        _save_ckpt(checkpoint_path)

    # --- Sample -------------------------------------------------------------
    model.eval()
    syn_parts: List[np.ndarray] = []
    remaining = n_sequences
    while remaining > 0:
        b = min(batch_size, remaining)
        bits = _sample_batch(model, layout, b, n_ctx, dev, random=sample_random)
        syn_parts.append(bits.cpu().numpy())
        remaining -= b
    syn_bits = np.concatenate(syn_parts, axis=0)[:n_sequences]

    # --- Decode + reassemble ------------------------------------------------
    decoded = _decode_sequences(
        syn_bits, layout,
        num_cols, cat_cols, multicat_cols,
        cat_transformer, multi_vocab, num_bin_centers,
    )

    # Reference HALO has no horizon column — visit position is the only
    # ordering. Emit a plain ordinal index per generated sequence; the dtype
    # restore below casts it to match the source `sequence_index` column.
    out_frames: List[pd.DataFrame] = []
    for sid, rows in enumerate(decoded):
        L_gen = len(next(iter(rows.values()))) if rows else 0
        if L_gen == 0:
            # The model produced an empty sequence (END_VISIT sampled at slot 1).
            # Fall back to length 1 so the DataFrame is well-formed; emit
            # zero-bit defaults from each column.
            L_gen = 1
            for j, c in enumerate(num_cols):
                rows[c] = [float(num_bin_centers[j][0])]
            for j, c in enumerate(cat_cols):
                rows[c] = [cat_transformer.categories_[j][0]]
            if multicat_cols:
                rows[multicat_cols[0]] = [[]]

        sub = pd.DataFrame(rows)
        sub[sequence_key] = sid
        sub[sequence_index] = np.arange(L_gen)
        out_frames.append(sub)

    out = pd.concat(out_frames, axis=0, ignore_index=True)

    # Restore dtypes (mirrors run_seqsyntab.py:1631-1642).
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


# ---------------------------------------------------------------------------
# Checkpointing (plan4 W7) — persist a trained HALO so the inference-time
# calibrated-guidance adapter (paper2/figures/halo_calib.py) can reload it and
# re-sample under a per-code logit bias without retraining. Bundles the model
# weights + arch + the full decode toolkit (layout, preprocessors, vocab) so a
# reloaded model produces synth.csv byte-compatible with run().
# ---------------------------------------------------------------------------

_HALO_CKPT_VERSION = 1


def save_halo_checkpoint(
    path: str,
    *,
    model: "_HALOModel",
    layout: _VocabLayout,
    n_ctx: int,
    n_embd: int,
    n_layer: int,
    n_head: int,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    cat_transformer,
    num_bin_centers,
    multi_vocab,
    multi_token_to_idx,
    df_columns,
    sample_random: bool,
) -> None:
    """Serialize a trained HALO + everything needed to re-sample/decode it.

    The sklearn transformer + layout (plain class) + numpy bin centers pickle
    cleanly through torch.save. Load with `load_checkpoint`."""
    from pathlib import Path as _P

    _P(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": _HALO_CKPT_VERSION,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "arch": {"n_ctx": n_ctx, "n_embd": n_embd, "n_layer": n_layer, "n_head": n_head},
            "layout": layout,
            "num_cols": list(num_cols),
            "cat_cols": list(cat_cols),
            "multicat_cols": list(multicat_cols),
            "sequence_key": sequence_key,
            "sequence_index": sequence_index,
            "cat_transformer": cat_transformer,
            "num_bin_centers": num_bin_centers,
            "multi_vocab": multi_vocab,
            "multi_token_to_idx": multi_token_to_idx,
            "df_columns": list(df_columns),
            "sample_random": bool(sample_random),
        },
        path,
    )


def load_checkpoint(path: str, device="cpu") -> dict:
    """Reconstruct a trained HALO from `save_halo_checkpoint`.

    Returns a dict with the live `model` (eval mode, on `device`), its
    `layout`, and the decode toolkit (preprocessors / vocab / column roles)."""
    dev = _resolve_device(device) if isinstance(device, str) else device
    ck = torch.load(path, map_location="cpu", weights_only=False)
    layout = ck["layout"]
    a = ck["arch"]
    model = _HALOModel(
        layout=layout, n_ctx=a["n_ctx"], n_embd=a["n_embd"],
        n_layer=a["n_layer"], n_head=a["n_head"],
    ).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ck["model"] = model
    ck["device"] = dev
    return ck
