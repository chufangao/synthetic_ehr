"""Self-contained MDLM (substitution-parameterized absorbing-state masked
diffusion) for integer token streams.

This is a re-implementation of the SUBS parameterization from
[sahoo2024mdlm] §3 — specifically of
[`kuleshov-group/mdlm/diffusion.py::Diffusion`][upstream], scoped down to:

  * SUBS parameterization only (no SEDD, no D3PM, no AR head).
  * Continuous-time training (no T-discretization).
  * `ddpm_cache` sampler — their 3-4x-faster sampler from §3.3.
  * Single-GPU plain torch (no Lightning, no Hydra, no EMA, no flash-attn).

Why re-implement rather than wrap upstream:
    The upstream repo is a Hydra-configured Lightning project bound to the
    HuggingFace text dataloader. Wrapping it to fit this project's
    `run(df, num_cols, cat_cols, ...) -> pd.DataFrame` contract would
    require a Hydra-shim layer that's larger than this re-implementation.
    Per-loss math is identical to upstream
    `_forward_pass_diffusion` (SUBS branch) and `_subs_parameterization`;
    sampler math is identical to upstream `_ddpm_caching_update`.

Frequency-informed extension (kallini2025freqmdlm §3) is wired in via the
optional `freq_w_lookup` callable; see `_freq_noise.FrequencyInformedNoise`
for the producer side.

Public API:
    BidirectionalTransformer(vocab_size, n_embd, n_layer, n_head, n_ctx)
    MDLM(model, noise, mask_idx, *, pad_idx=None, freq_loss_weight=False)
      .loss(x0)                       -> scalar tensor
      .sample(batch, n_steps, length) -> (batch, length) long tensor
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Bidirectional transformer with sinusoidal time conditioning
# ---------------------------------------------------------------------------
#
# Kept deliberately small — the goal is a working SUBS training loop, not
# matching MDLM's DiT at scale. Time conditioning is added as a sinusoidal
# embedding to the input embeddings (rather than full AdaLN-Zero) so the
# whole transformer fits in one short file.


class _SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.n_embd = n_embd
        self.proj = nn.Sequential(
            nn.Linear(n_embd, n_embd), nn.GELU(), nn.Linear(n_embd, n_embd)
        )

    def forward(self, sigma: Tensor) -> Tensor:
        # sigma shape (B,) or (B, 1); emit (B, n_embd) sinusoidal then MLP.
        s = sigma.flatten().float()  # (B,)
        half = self.n_embd // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=s.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = s[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, 2*half)
        if emb.shape[-1] < self.n_embd:  # odd n_embd
            emb = F.pad(emb, (0, self.n_embd - emb.shape[-1]))
        return self.proj(emb)


class _Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(
            n_embd, n_head, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class BidirectionalTransformer(nn.Module):
    """Bidirectional transformer with positional + sinusoidal time embeddings.

    Forward signature matches what `MDLM` expects:
        logits = backbone(x, sigma) of shape (B, L, vocab_size)
    where `x: (B, L) long`, `sigma: (B,)` or `(B, 1)`.
    """

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 128,
        n_layer: int = 6,
        n_head: int = 4,
        n_ctx: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.vocab_size = int(vocab_size)
        self.n_ctx = int(n_ctx)
        self.tok_embed = nn.Embedding(self.vocab_size, n_embd)
        self.pos_embed = nn.Embedding(self.n_ctx, n_embd)
        self.time_embed = _SinusoidalTimeEmbedding(n_embd)
        self.blocks = nn.ModuleList(
            [_Block(n_embd, n_head, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, self.vocab_size, bias=False)
        # Tie input/output token embeddings — standard MDLM trick, saves
        # ~vocab_size * n_embd parameters and helps small models.
        self.head.weight = self.tok_embed.weight

    def forward(
        self,
        x: Tensor,
        sigma: Tensor,
        *,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        B, L = x.shape
        if L > self.n_ctx:
            raise ValueError(f"input length {L} > n_ctx {self.n_ctx}")
        pos = torch.arange(L, device=x.device)
        h = self.tok_embed(x) + self.pos_embed(pos)[None, :, :]
        h = h + self.time_embed(sigma)[:, None, :]
        for blk in self.blocks:
            h = blk(h, key_padding_mask=key_padding_mask)
        h = self.ln_f(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# MDLM SUBS loss + ddpm_cache sampler
# ---------------------------------------------------------------------------


class MDLM:
    """Substitution-parameterized absorbing-state masked diffusion.

    Per [sahoo2024mdlm] §3.1: forward process replaces each x0[i] with
    `mask_idx` independently with probability `1 - exp(-σ(t))` (or per-token
    `1 - exp(-σ(t) w(c))` under freq-mask). Reverse process is parameterized
    by the SUBS posterior — masked positions get model softmax over
    non-mask tokens, unmasked positions copy x0.

    `noise` is an object exposing `.total_noise(t)` and `.rate_noise(t)`.
    A `FrequencyInformedNoise` instance also exposes `.per_token_weight(x0)`
    and `.move_chance_per_token(x0, t)` — when present, the trainer uses
    them per Kallini §3.2.

    Not an nn.Module — `model` is the only learnable component. This class
    is a thin orchestration layer around the standard MDLM math.
    """

    NEG_INF = -1e10

    def __init__(
        self,
        model: nn.Module,
        noise,
        *,
        mask_idx: int,
        pad_idx: Optional[int] = None,
        loss_eps: float = 1e-3,
        freq_loss_weight: bool = True,
    ):
        self.model = model
        self.noise = noise
        self.mask_idx = int(mask_idx)
        self.pad_idx = pad_idx
        self.loss_eps = float(loss_eps)
        self.freq_loss_weight = bool(freq_loss_weight)

    # -- training --------------------------------------------------------

    def _sample_t(self, n: int, device) -> Tensor:
        # Antithetic sampling (upstream `_sample_t`): low-discrepancy t draw.
        eps_t = torch.rand(n, device=device)
        offset = torch.arange(n, device=device, dtype=eps_t.dtype) / n
        eps_t = (eps_t / n + offset) % 1
        t = (1 - self.loss_eps) * eps_t + self.loss_eps
        return t

    def _forward_corrupt(self, x0: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        """Sample xt | x0, t. Returns (xt, mask) where mask is the (B, L) bool
        tensor of positions that got replaced with mask_idx.

        Branches by whether the noise schedule is frequency-informed:
          * vanilla: per-token mask chance = 1 - exp(-σ(t)) (scalar per row)
          * freq:    per-token mask chance = 1 - exp(-σ(t) w(c)) per Kallini §3
        """
        if getattr(self.noise, "is_frequency_informed", False):
            move_chance = self.noise.move_chance_per_token(x0, t)  # (B, L)
        else:
            sigma = self.noise.total_noise(t)  # (B,)
            move_chance = (1.0 - torch.exp(-sigma))[:, None].expand_as(x0)
        rand = torch.rand_like(move_chance)
        mask = rand < move_chance
        xt = torch.where(mask, torch.full_like(x0, self.mask_idx), x0)
        return xt, mask

    def loss(self, x0: Tensor) -> Tensor:
        """SUBS NELBO per [sahoo2024mdlm] eq 4 (continuous-time branch in
        upstream `_forward_pass_diffusion`), with optional Kallini §3.2
        per-target-token weight w(c) folded into the position term.

        Returns a scalar loss averaged over non-pad positions.
        """
        device = x0.device
        B = x0.shape[0]
        t = self._sample_t(B, device)
        sigma = self.noise.total_noise(t)
        dsigma = self.noise.rate_noise(t)

        xt, _ = self._forward_corrupt(x0, t)
        logits = self.model(xt, sigma)  # (B, L, V)
        logits = self._subs_parameterization(logits, xt)  # logp-shaped (B, L, V)

        # Per-position log p_theta(x0 | xt). For unmasked positions the SUBS
        # parameterization assigns logp=0 at the true token — those positions
        # contribute nothing to the gradient, which matches upstream behavior.
        log_p_theta = torch.gather(logits, dim=-1, index=x0[:, :, None]).squeeze(-1)

        # Continuous-time SUBS weighting: -log_p * dsigma / expm1(sigma).
        # `expm1(sigma)` is per-row; broadcast over the length axis.
        weight = (dsigma / torch.expm1(sigma))[:, None]  # (B, 1)
        per_pos = -log_p_theta * weight  # (B, L)

        # Kallini §3.2: multiply the per-position term by w(target token).
        if (
            self.freq_loss_weight
            and getattr(self.noise, "is_frequency_informed", False)
        ):
            w = self.noise.per_token_weight(x0)  # (B, L)
            per_pos = per_pos * w

        if self.pad_idx is not None:
            keep = (x0 != self.pad_idx).float()
            denom = keep.sum().clamp_min(1.0)
            return (per_pos * keep).sum() / denom
        return per_pos.mean()

    def _subs_parameterization(self, logits: Tensor, xt: Tensor) -> Tensor:
        """SUBS parameterization (upstream `_subs_parameterization`):
          * forbid the mask token in the prediction (logp(mask)=-inf),
          * normalize remaining logits to a log-probability,
          * for unmasked positions, set the distribution to a delta at xt.
        Returns a log-prob-shaped tensor (B, L, V).
        """
        logits = logits.clone()
        logits[:, :, self.mask_idx] = self.NEG_INF
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        unmasked = xt != self.mask_idx
        if unmasked.any():
            # Set unmasked positions to a delta on xt:
            #   logp(c | xt) = 0 if c == xt[b,l] else -inf
            logits[unmasked] = self.NEG_INF
            idx = xt[unmasked]
            logits[unmasked, idx] = 0.0
        return logits

    # -- sampling --------------------------------------------------------

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        length: int,
        *,
        n_steps: int = 100,
        eps: float = 1e-5,
        device=None,
    ) -> Tensor:
        """ddpm_cache sampler (upstream `_ddpm_caching_update` + `_sample`).

        Returns long tensor of shape (batch_size, length). The schedule
        steps t from 1 down to `eps` in `n_steps` uniform steps. Starts
        fully masked. At each step, predicts p_theta(x0 | xt) once (cached
        until x changes) and resamples positions that are still masked.
        """
        if device is None:
            device = next(self.model.parameters()).device
        self.model.eval()
        x = torch.full(
            (batch_size, length), self.mask_idx, dtype=torch.long, device=device
        )
        timesteps = torch.linspace(1.0, eps, n_steps + 1, device=device)
        dt = (1.0 - eps) / n_steps
        p_x0_cache: Optional[Tensor] = None

        for i in range(n_steps):
            t = timesteps[i].expand(batch_size)
            sigma = self.noise.total_noise(t)

            if p_x0_cache is None:
                logits = self.model(x, sigma)
                logits = self._subs_parameterization(logits, x)
                p_x0_cache = logits.exp()

            # ddpm caching update: q(xs | xt) under the absorbing forward.
            # move_chance interpolates from "fully masked" to "fully clean"
            # as t -> eps.
            move_t = t[:, None, None]
            move_s = (t - dt).clamp_min(0.0)[:, None, None]
            q_xs = p_x0_cache * (move_t - move_s)
            q_xs[:, :, self.mask_idx] = move_s[:, :, 0]
            x_new = _sample_categorical(q_xs)

            # Only update positions that were masked. If nothing changed,
            # keep the cached p_x0; otherwise invalidate.
            still_masked = x == self.mask_idx
            x_next = torch.where(still_masked, x_new, x)
            if not torch.equal(x_next, x):
                p_x0_cache = None
            x = x_next

        # Noise removal: argmax of p_theta(x0 | x_eps) at any remaining
        # masked positions. This is what upstream calls
        # `sampling.noise_removal` in `_sample`.
        if (x == self.mask_idx).any():
            t = timesteps[-1].expand(batch_size)
            sigma = self.noise.total_noise(t)
            logits = self.model(x, sigma)
            logits = self._subs_parameterization(logits, x)
            argmax_x = logits.argmax(dim=-1)
            x = torch.where(x == self.mask_idx, argmax_x, x)
        return x


def _sample_categorical(probs: Tensor) -> Tensor:
    """Categorical sample via Gumbel-max (upstream `_sample_categorical`).

    The Gumbel formula is `g = -log(-log u)` for u ~ Uniform(0,1). The two
    `.clamp_min(1e-10)` calls keep the inner and outer logs finite — but
    parentheses matter: Python's `-torch.log(x).clamp_min(y)` binds as
    `-(torch.log(x).clamp_min(y))`. The previous (no-parens) version clamped
    the *negative* log(u) to >= 1e-10 (no-op, log(u) <= 0 was already
    well below that threshold... but clamp_min raises log(u) to 1e-10,
    then negation gives -1e-10, then outer log(-1e-10) = NaN). g came out
    all-NaN; argmax(NaN) -> 0 -> sampler emitted PAD at every position.
    """
    u = torch.rand_like(probs).clamp_min(1e-10)
    neg_log_u = (-torch.log(u)).clamp_min(1e-10)
    g = -torch.log(neg_log_u)
    return (probs.log().clamp_min(MDLM.NEG_INF) + g).argmax(dim=-1)
