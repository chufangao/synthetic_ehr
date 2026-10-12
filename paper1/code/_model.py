"""The paper-1 backbone (plan_iclr.md §3): three parts, no latent variable.

    1. VisitEmbedder      discretized numerics, categoricals, and the code *set*
                          as a permutation-invariant bag.
    2. HistoryEncoder     strictly causal transformer over visit vectors.
    3. AnyOrderCodeHead   given context and a revealed subset R, a distribution
                          over the V codes; permutation-invariant in R and
                          trained with random masking, so **one checkpoint
                          contains the whole K axis**.

    p(visit_t) = p(m | h_t) * p(num,cat | h_t) * p(codes | m, num, cat, h_t)

K touches only the last factor. The per-visit code count ``m`` is emitted by its
own K-independent head, so every K arm is density-matched by construction (the
claim E0.7 verifies empirically) and ``m`` is known before any code is drawn, so
the budget rule is applied per visit rather than per corpus.

Specification decisions the plan requires be made explicitly:

* **The code head conditions on ``m``.** The count head runs first, so ``m`` is
  available; feeding it in makes the factorized arm count-matched *by
  construction* rather than by a decode-time patch. Conditional independence
  across codes at K=1 is then independence **given m**, which is the family the
  count-matched protocol actually compares.
* **K=1 has a genuine Bernoulli mode.** ``bern_logits`` is a second output head
  reading the R=empty state: V independent per-code probabilities, the actual
  sigmoid multi-hot family, not a categorical sampled top-b. Both are trained at
  every checkpoint; ``decode_family`` selects which one the K=1 arm uses and
  E0.6 checks the two land in the same band.
* **No KV cache anywhere.** Generation re-encodes the visit prefix each step, so
  E0.9's wall-clock overstates the cost of a competent AR implementation and
  must say so.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _offsets(sizes):
    a = np.zeros(len(sizes), dtype=np.int64)
    if len(sizes):
        a[1:] = np.cumsum(np.asarray(sizes, dtype=np.int64))[:-1]
    return torch.from_numpy(a)


def _encoder_layer(d, n_head, d_ff, dropout):
    return nn.TransformerEncoderLayer(
        d_model=d, nhead=n_head, dim_feedforward=d_ff, dropout=dropout,
        activation="gelu", batch_first=True, norm_first=True,
    )


class _FieldEmbedder(nn.Module):
    """Sum of per-column bin/level embeddings, plus the code-count embedding."""

    def __init__(self, num_bin_counts, cat_sizes, m_max, d):
        super().__init__()
        self.num_bin_counts = list(num_bin_counts)
        self.cat_sizes = list(cat_sizes)
        self.m_max = int(m_max)
        self.register_buffer("num_off", _offsets(self.num_bin_counts))
        self.register_buffer("cat_off", _offsets(self.cat_sizes))
        self.num_emb = nn.Embedding(max(1, sum(self.num_bin_counts)), d)
        self.cat_emb = nn.Embedding(max(1, sum(self.cat_sizes)), d)
        self.count_emb = nn.Embedding(m_max + 2, d)   # +1 slot for "count unknown"

    def forward(self, num, cat, m):
        """num (...,J) cat (...,C) m (...,) -> (...,d)."""
        e = self.count_emb(m.clamp(0, self.m_max + 1))
        if self.num_bin_counts:
            e = e + self.num_emb(num + self.num_off).sum(-2)
        if self.cat_sizes:
            e = e + self.cat_emb(cat + self.cat_off).sum(-2)
        return e


class VisitEmbedder(nn.Module):
    """One vector per visit; permutation-invariant in the visit's code set."""

    def __init__(self, num_bin_counts, cat_sizes, n_codes, m_max, d):
        super().__init__()
        self.fields = _FieldEmbedder(num_bin_counts, cat_sizes, m_max, d)
        self.code_emb = nn.Embedding(n_codes + 1, d, padding_idx=n_codes)
        self.ln = nn.LayerNorm(d)

    def forward(self, num, cat, codes, m):
        """num (B,T,J) cat (B,T,C) codes (B,T,M) padded with n_codes, m (B,T)."""
        e = self.fields(num, cat, m)
        ce = self.code_emb(codes)                                   # PAD row is exactly zero
        e = e + ce.sum(-2) / m.clamp(min=1).unsqueeze(-1)           # mean-bag: perm. invariant
        return self.ln(e)


class HistoryEncoder(nn.Module):
    """Strictly causal transformer over visit vectors.

    Returns ``h`` of length ``T+1``: ``h[:, t]`` has seen visits ``< t`` only
    (position 0 sees the BOS vector alone). Position ``t = n_visits`` is the
    context for "is there another visit", so the visit-count distribution is
    modelled by a cross-visit head that K never touches (E0.8).
    """

    def __init__(self, d, n_layer=4, n_head=8, d_ff=None, dropout=0.1, max_visits=32):
        super().__init__()
        d_ff = d_ff or 4 * d
        self.bos = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.bos, std=0.02)
        self.pos = nn.Embedding(max_visits + 1, d)
        self.enc = nn.TransformerEncoder(_encoder_layer(d, n_head, d_ff, dropout), n_layer)
        self.ln = nn.LayerNorm(d)
        self.max_visits = max_visits

    def forward(self, v, vmask, history_window=None):
        """v (B,T,d), vmask (B,T) bool -> h (B,T+1,d)."""
        B, T, d = v.shape
        x = torch.cat([self.bos.expand(B, 1, d), v], dim=1)
        x = x + self.pos(torch.arange(T + 1, device=v.device).clamp(max=self.max_visits))[None]

        n = T + 1
        i = torch.arange(n, device=v.device)
        allowed = i[None, :] <= i[:, None]                          # strictly causal
        if history_window is not None:
            # Position t may attend to BOS plus the previous `history_window`
            # visits (visit j sits at position j+1). E1.9 sweeps w in {0,1,2,None}.
            allowed = allowed & ((i[:, None] - i[None, :]) <= int(history_window))
            allowed[:, 0] = True
        attn_mask = torch.zeros(n, n, device=v.device).masked_fill(~allowed, float("-inf"))

        kp = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=v.device), ~vmask], dim=1)
        h = self.enc(x, mask=attn_mask, src_key_padding_mask=kp)
        return self.ln(h)


class AnyOrderCodeHead(nn.Module):
    """q(code | context, revealed set R). Permutation-invariant in R.

    Tokens are ``[ctx] ++ [E(r) for r in R]`` through a bidirectional
    transformer with **no positional encoding on the code tokens**, so the
    readout at the ctx position is exactly invariant to permutations of R
    (E0.1 test c). The R=empty state additionally drives ``bern_logits``, the
    genuine sigmoid multi-hot family used by the natively-factorized arm.
    """

    def __init__(self, d, n_codes, n_layer=2, n_head=8, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d
        self.n_codes = int(n_codes)
        self.ctx_proj = nn.Linear(d, d)
        self.code_emb = nn.Embedding(n_codes + 1, d, padding_idx=n_codes)
        self.rev_marker = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.rev_marker, std=0.02)
        self.enc = nn.TransformerEncoder(_encoder_layer(d, n_head, d_ff, dropout), n_layer)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_codes)
        self.bern_out = nn.Linear(d, n_codes)

    def forward(self, ctx, revealed=None, revealed_mask=None):
        """ctx (N,d); revealed (N,R) padded with n_codes; revealed_mask (N,R) bool.

        Returns ``(logits, bern_logits)``, both (N, V).
        """
        N = ctx.shape[0]
        tok = self.ctx_proj(ctx).unsqueeze(1)
        kp = torch.zeros(N, 1, dtype=torch.bool, device=ctx.device)
        if revealed is not None and revealed.shape[1] > 0:
            tok = torch.cat([tok, self.code_emb(revealed) + self.rev_marker], dim=1)
            kp = torch.cat([kp, ~revealed_mask], dim=1)
        z = self.ln(self.enc(tok, src_key_padding_mask=kp)[:, 0])
        return self.out(z), self.bern_out(z)


class AnyOrderEHR(nn.Module):
    """The full backbone: embedder + causal history encoder + heads."""

    def __init__(self, num_bin_counts, cat_sizes, n_codes, m_max, max_visits=32,
                 d=256, n_layer=4, n_head=8, head_layer=2, head_d=None, dropout=0.1):
        super().__init__()
        self.n_codes = int(n_codes)
        self.m_max = int(m_max)
        self.max_visits = int(max_visits)
        self.num_bin_counts = list(num_bin_counts)
        self.cat_sizes = list(cat_sizes)
        self.d = int(d)
        head_d = int(head_d or d)
        self.head_d = head_d

        self.embed = VisitEmbedder(num_bin_counts, cat_sizes, n_codes, m_max, d)
        self.hist = HistoryEncoder(d, n_layer=n_layer, n_head=n_head, dropout=dropout,
                                   max_visits=max_visits)

        self.count_head = nn.Linear(d, m_max + 1)
        self.cont_head = nn.Linear(d, 1)
        self.num_head = nn.Linear(d, max(1, sum(self.num_bin_counts)))
        self.cat_head = nn.Linear(d, max(1, sum(self.cat_sizes)))

        # Context for the code head: history + this visit's own num/cat + its m.
        self.ctx_fields = _FieldEmbedder(num_bin_counts, cat_sizes, m_max, d)
        self.ctx_in = nn.Linear(2 * d, head_d)
        self.code_head = AnyOrderCodeHead(head_d, n_codes, n_layer=head_layer,
                                          n_head=n_head, dropout=dropout)

    # ------------------------------------------------------------------ parts
    def encode_history(self, batch, history_window=None):
        v = self.embed(batch["num"], batch["cat"], batch["codes"], batch["m"])
        return self.hist(v, batch["vmask"], history_window=history_window)

    def visit_ctx(self, h_t, num_t, cat_t, m_t):
        """h_t (N,d), num_t (N,J), cat_t (N,C), m_t (N,) -> ctx (N,head_d)."""
        e = self.ctx_fields(num_t, cat_t, m_t)
        return self.ctx_in(torch.cat([h_t, e], dim=-1))

    def code_logits(self, ctx, revealed=None, revealed_mask=None):
        return self.code_head(ctx, revealed, revealed_mask)

    def numcat_logits(self, h):
        return self.num_head(h), self.cat_head(h)

    def split_num(self, logits):
        return torch.split(logits, self.num_bin_counts, dim=-1) if self.num_bin_counts else []

    def split_cat(self, logits):
        return torch.split(logits, self.cat_sizes, dim=-1) if self.cat_sizes else []

    # ------------------------------------------------------------------ utils
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def n_code_head_params(self):
        return (sum(p.numel() for p in self.code_head.parameters())
                + sum(p.numel() for p in self.ctx_in.parameters()))


def masked_logits(logits, revealed, revealed_mask):
    """Set already-emitted codes to -inf: the exclusion in the one decode rule.

    Padded slots are routed to a scratch column rather than to column 0.
    ``scatter_`` is last-write-wins, so folding padding onto a real column would
    let a padded ``False`` erase a genuine exclusion written earlier in the same
    row -- which silently re-admits code 0 and lets it be emitted twice.
    """
    if revealed is None or revealed.shape[1] == 0:
        return logits
    N, V = logits.shape
    idx = torch.where(revealed_mask, revealed.clamp(max=V - 1),
                      torch.full_like(revealed, V))
    hit = torch.zeros(N, V + 1, dtype=torch.bool, device=logits.device)
    hit.scatter_(1, idx, torch.ones_like(idx, dtype=torch.bool))
    return logits.masked_fill(hit[:, :V], float("-inf"))
