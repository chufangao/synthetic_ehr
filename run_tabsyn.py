"""
TabSyn — faithful port of the TabSyn codebase (Zhang et al., ICLR 2024),
collapsed into a single file. Two-stage pipeline: Transformer VAE with
beta-annealed KL, followed by EDM (Karras et al., 2022) diffusion in the VAE
latent space with 2nd-order Heun sampling.

Sources (read-only references used here):
  - tabsyn/tabsyn/vae/model.py      — Tokenizer, Transformer, VAE, Reconstructor
  - tabsyn/tabsyn/vae/main.py       — VAE training loop, beta schedule
  - tabsyn/tabsyn/model.py          — MLPDiffusion, Precond
  - tabsyn/tabsyn/diffusion_utils.py — EDMLoss, Karras sampling
  - tabsyn/tabsyn/main.py           — diffusion training loop
  - tabsyn/tabsyn/sample.py         — sample → decode → inverse flow

Why we don't use `_encoder.TabularEncoder`: tabsyn's Tokenizer takes a separate
float tensor for numerics and an int64 index tensor for categoricals (looked up
via nn.Embedding). The shared TabularEncoder emits a single flat one-hot /
GMM-concatenated float array — an incompatible format.

Entry point: `run(df, num_cols, cat_cols, ...) -> pd.DataFrame`.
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


def _set_seed(random_state: int) -> None:
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)


# ---------------------------------------------------------------------------
# Preprocessing (QuantileTransformer for numeric, OrdinalEncoder for cat)
# ---------------------------------------------------------------------------

def _fit_preprocessors(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    random_state: int,
) -> Tuple[
    Optional[QuantileTransformer],
    Optional[OrdinalEncoder],
    np.ndarray,
    np.ndarray,
    Optional[List[int]],
    int,
]:
    N = len(df)

    if num_cols:
        num_transformer = QuantileTransformer(
            n_quantiles=max(1, min(N, 1000)),
            output_distribution="normal",
            subsample=int(1e9),
            random_state=random_state,
        )
        X_num = num_transformer.fit_transform(
            df[num_cols].to_numpy(dtype=np.float64)
        ).astype(np.float32)
    else:
        num_transformer = None
        X_num = np.zeros((N, 0), dtype=np.float32)

    if cat_cols:
        cat_transformer = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        )
        X_cat = cat_transformer.fit_transform(
            df[cat_cols].astype(str).to_numpy()
        ).astype(np.int64)
        categories: Optional[List[int]] = [
            len(c) for c in cat_transformer.categories_
        ]
    else:
        cat_transformer = None
        X_cat = np.zeros((N, 0), dtype=np.int64)
        categories = None

    d_numerical = len(num_cols)
    return num_transformer, cat_transformer, X_num, X_cat, categories, d_numerical


# ---------------------------------------------------------------------------
# VAE block — ported from tabsyn/tabsyn/vae/model.py
# ---------------------------------------------------------------------------

class _Tokenizer(nn.Module):
    def __init__(
        self,
        d_numerical: int,
        categories: Optional[List[int]],
        d_token: int,
        bias: bool,
    ) -> None:
        super().__init__()
        if categories is None:
            d_bias = d_numerical
            self.category_offsets = None
            self.category_embeddings = None
        else:
            d_bias = d_numerical + len(categories)
            category_offsets = torch.tensor([0] + list(categories[:-1])).cumsum(0)
            self.register_buffer("category_offsets", category_offsets)
            self.category_embeddings = nn.Embedding(sum(categories), d_token)
            nn.init.kaiming_uniform_(
                self.category_embeddings.weight, a=math.sqrt(5)
            )

        # +1 row for [CLS]
        self.weight = nn.Parameter(Tensor(d_numerical + 1, d_token))
        self.bias = nn.Parameter(Tensor(d_bias, d_token)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None and self.bias.numel() > 0:
            nn.init.kaiming_uniform_(self.bias, a=math.sqrt(5))

    def forward(
        self, x_num: Optional[Tensor], x_cat: Optional[Tensor]
    ) -> Tensor:
        x_some = x_num if x_cat is None else x_cat
        assert x_some is not None
        cls_col = torch.ones(len(x_some), 1, device=x_some.device)
        x_num_full = (
            cls_col if x_num is None else torch.cat([cls_col, x_num], dim=1)
        )
        x = self.weight[None] * x_num_full[:, :, None]

        if x_cat is not None:
            x = torch.cat(
                [x, self.category_embeddings(x_cat + self.category_offsets[None])],
                dim=1,
            )
        if self.bias is not None:
            bias = torch.cat(
                [torch.zeros(1, self.bias.shape[1], device=x.device), self.bias]
            )
            x = x + bias[None]
        return x


class _MultiheadAttention(nn.Module):
    def __init__(
        self, d: int, n_heads: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if n_heads > 1:
            assert d % n_heads == 0
        self.W_q = nn.Linear(d, d)
        self.W_k = nn.Linear(d, d)
        self.W_v = nn.Linear(d, d)
        self.W_out = nn.Linear(d, d) if n_heads > 1 else None
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout) if dropout else None

        for m in [self.W_q, self.W_k, self.W_v]:
            nn.init.zeros_(m.bias)
        if self.W_out is not None:
            nn.init.zeros_(self.W_out.bias)

    def _reshape(self, x: Tensor) -> Tensor:
        batch_size, n_tokens, d = x.shape
        d_head = d // self.n_heads
        return (
            x.reshape(batch_size, n_tokens, self.n_heads, d_head)
            .transpose(1, 2)
            .reshape(batch_size * self.n_heads, n_tokens, d_head)
        )

    def forward(self, x_q: Tensor, x_kv: Tensor) -> Tensor:
        q, k, v = self.W_q(x_q), self.W_k(x_kv), self.W_v(x_kv)
        batch_size = len(q)
        d_head_key = k.shape[-1] // self.n_heads
        d_head_value = v.shape[-1] // self.n_heads
        n_q_tokens = q.shape[1]

        q = self._reshape(q)
        k = self._reshape(k)

        a = q @ k.transpose(1, 2)
        attention = F.softmax(a / math.sqrt(d_head_key), dim=-1)
        if self.dropout is not None:
            attention = self.dropout(attention)
        x = attention @ self._reshape(v)
        x = (
            x.reshape(batch_size, self.n_heads, n_q_tokens, d_head_value)
            .transpose(1, 2)
            .reshape(batch_size, n_q_tokens, self.n_heads * d_head_value)
        )
        if self.W_out is not None:
            x = self.W_out(x)
        return x


class _Transformer(nn.Module):
    def __init__(
        self,
        n_layers: int,
        d_token: int,
        n_heads: int,
        d_out: int,
        d_ffn_factor: int,
        attention_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
        residual_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        def make_norm() -> nn.Module:
            return nn.LayerNorm(d_token)

        d_hidden = int(d_token * d_ffn_factor)
        self.layers = nn.ModuleList([])
        for layer_idx in range(n_layers):
            layer = nn.ModuleDict(
                {
                    "attention": _MultiheadAttention(
                        d_token, n_heads, attention_dropout
                    ),
                    "linear0": nn.Linear(d_token, d_hidden),
                    "linear1": nn.Linear(d_hidden, d_token),
                    "norm1": make_norm(),
                }
            )
            if layer_idx:
                layer["norm0"] = make_norm()
            self.layers.append(layer)

        self.activation = nn.ReLU()
        self.last_normalization = make_norm()
        self.ffn_dropout = ffn_dropout
        self.residual_dropout = residual_dropout
        self.head = nn.Linear(d_token, d_out)

    def _start_residual(
        self, x: Tensor, layer: nn.ModuleDict, norm_idx: int
    ) -> Tensor:
        norm_key = f"norm{norm_idx}"
        if norm_key in layer:
            return layer[norm_key](x)
        return x

    def _end_residual(
        self, x: Tensor, x_residual: Tensor
    ) -> Tensor:
        if self.residual_dropout:
            x_residual = F.dropout(x_residual, self.residual_dropout, self.training)
        return x + x_residual

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x_residual = self._start_residual(x, layer, 0)
            x_residual = layer["attention"](x_residual, x_residual)
            x = self._end_residual(x, x_residual)

            x_residual = self._start_residual(x, layer, 1)
            x_residual = layer["linear0"](x_residual)
            x_residual = self.activation(x_residual)
            if self.ffn_dropout:
                x_residual = F.dropout(x_residual, self.ffn_dropout, self.training)
            x_residual = layer["linear1"](x_residual)
            x = self._end_residual(x, x_residual)
        return x


class _VAE(nn.Module):
    def __init__(
        self,
        d_numerical: int,
        categories: Optional[List[int]],
        num_layers: int,
        hid_dim: int,
        n_head: int = 1,
        factor: int = 4,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.Tokenizer = _Tokenizer(d_numerical, categories, hid_dim, bias=bias)
        self.encoder_mu = _Transformer(num_layers, hid_dim, n_head, hid_dim, factor)
        self.encoder_logvar = _Transformer(num_layers, hid_dim, n_head, hid_dim, factor)
        self.decoder = _Transformer(num_layers, hid_dim, n_head, hid_dim, factor)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x_num: Optional[Tensor], x_cat: Optional[Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor]:
        x = self.Tokenizer(x_num, x_cat)
        mu_z = self.encoder_mu(x)
        logvar_z = self.encoder_logvar(x)
        z = self.reparameterize(mu_z, logvar_z)
        h = self.decoder(z[:, 1:])
        return h, mu_z, logvar_z


class _Reconstructor(nn.Module):
    def __init__(
        self,
        d_numerical: int,
        categories: Optional[List[int]],
        d_token: int,
    ) -> None:
        super().__init__()
        self.d_numerical = d_numerical
        self.categories = categories or []
        self.d_token = d_token

        self.weight = nn.Parameter(Tensor(d_numerical, d_token))
        if d_numerical > 0:
            nn.init.xavier_uniform_(self.weight, gain=1 / math.sqrt(2))

        self.cat_recons = nn.ModuleList()
        for d in self.categories:
            recon = nn.Linear(d_token, d)
            nn.init.xavier_uniform_(recon.weight, gain=1 / math.sqrt(2))
            self.cat_recons.append(recon)

    def forward(self, h: Tensor) -> Tuple[Tensor, List[Tensor]]:
        h_num = h[:, : self.d_numerical]
        h_cat = h[:, self.d_numerical :]

        if self.d_numerical > 0:
            recon_x_num = torch.mul(h_num, self.weight.unsqueeze(0)).sum(-1)
        else:
            recon_x_num = torch.zeros(h.shape[0], 0, device=h.device)

        recon_x_cat: List[Tensor] = []
        for i, recon in enumerate(self.cat_recons):
            recon_x_cat.append(recon(h_cat[:, i]))
        return recon_x_num, recon_x_cat


class _ModelVAE(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_numerical: int,
        categories: Optional[List[int]],
        d_token: int,
        n_head: int = 1,
        factor: int = 4,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.VAE = _VAE(
            d_numerical,
            categories,
            num_layers,
            d_token,
            n_head=n_head,
            factor=factor,
            bias=bias,
        )
        self.Reconstructor = _Reconstructor(d_numerical, categories, d_token)

    def forward(
        self, x_num: Optional[Tensor], x_cat: Optional[Tensor]
    ) -> Tuple[Tensor, List[Tensor], Tensor, Tensor]:
        h, mu_z, logvar_z = self.VAE(x_num, x_cat)
        recon_x_num, recon_x_cat = self.Reconstructor(h)
        return recon_x_num, recon_x_cat, mu_z, logvar_z


# ---------------------------------------------------------------------------
# Diffusion block — ported from tabsyn/tabsyn/model.py + diffusion_utils.py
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
        freqs = torch.arange(
            start=0,
            end=self.num_channels // 2,
            dtype=torch.float32,
            device=x.device,
        )
        freqs = freqs / (self.num_channels // 2)
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


class _MLPDiffusion(nn.Module):
    def __init__(self, d_in: int, dim_t: int = 512) -> None:
        super().__init__()
        self.dim_t = dim_t
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )
        self.map_noise = _PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t),
        )

    def forward(self, x: Tensor, noise_labels: Tensor) -> Tensor:
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
        emb = self.time_embed(emb)
        x = self.proj(x) + emb
        return self.mlp(x)


class _Precond(nn.Module):
    def __init__(
        self,
        denoise_fn: nn.Module,
        sigma_min: float = 0.0,
        sigma_max: float = float("inf"),
        sigma_data: float = 0.5,
    ) -> None:
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1)

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        F_x = self.denoise_fn_F((c_in * x).to(torch.float32), c_noise.flatten())
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)


class _EDMLoss:
    def __init__(self, P_mean: float = -1.2, P_std: float = 1.2, sigma_data: float = 0.5):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, denoise_fn: nn.Module, data: Tensor) -> Tensor:
        rnd_normal = torch.randn(data.shape[0], device=data.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        y = data
        n = torch.randn_like(y) * sigma.unsqueeze(1)
        D_yn = denoise_fn(y + n, sigma)
        loss = weight.unsqueeze(1) * ((D_yn - y) ** 2)
        return loss


@torch.no_grad()
def _edm_sample(
    net: _Precond,
    num_samples: int,
    dim: int,
    num_steps: int,
    device: torch.device,
) -> Tensor:
    latents = torch.randn([num_samples, dim], device=device)
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)

    sigma_min = max(_SIGMA_MIN, net.sigma_min)
    sigma_max = min(_SIGMA_MAX, net.sigma_max)

    t_steps = (
        sigma_max ** (1 / _RHO)
        + step_indices
        / max(num_steps - 1, 1)
        * (sigma_min ** (1 / _RHO) - sigma_max ** (1 / _RHO))
    ) ** _RHO
    t_steps = torch.cat(
        [net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])]
    )

    x_next = latents.to(torch.float32) * t_steps[0]

    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        gamma = (
            min(_S_CHURN / num_steps, math.sqrt(2) - 1)
            if _S_MIN <= t_cur <= _S_MAX
            else 0.0
        )
        t_hat = net.round_sigma(t_cur + gamma * t_cur)
        x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * _S_NOISE * torch.randn_like(
            x_cur
        )

        denoised = net(x_hat, t_hat).to(torch.float32)
        d_cur = (x_hat - denoised) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur

        if i < num_steps - 1:
            denoised = net(x_next, t_next).to(torch.float32)
            d_prime = (x_next - denoised) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

    return x_next


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    *,
    n_iter: Optional[int] = None,          # kept for signature-parity; ignored
    vae_n_iter: Optional[int] = None,      # default 4000
    diff_n_iter: Optional[int] = None,     # default 10000
    batch_size: Optional[int] = None,      # default 4096
    n_samples: Optional[int] = None,
    num_layers: int = 2,
    d_token: int = 4,
    n_head: int = 1,
    factor: int = 32,
    token_bias: bool = True,
    dim_t: int = 1024,
    num_steps: int = 50,
    max_beta: float = 1e-2,
    min_beta: float = 1e-5,
    lambd: float = 0.7,
    beta_patience: int = 10,
    vae_lr: float = 1e-3,
    vae_weight_decay: float = 0.0,
    diff_lr: float = 1e-3,
    diff_weight_decay: float = 0.0,
    diff_early_stop_patience: int = 500,
    device: str = "cuda",
    random_state: int = 0,
) -> pd.DataFrame:
    """TabSyn end-to-end: fit Transformer VAE, train latent EDM diffusion,
    sample + decode back to the input DataFrame schema.

    Returns a DataFrame with the same columns as `df` and `n_samples` rows
    (default `len(df)`)."""
    del n_iter  # kept only for API parity with run_tvae.run

    _set_seed(random_state)
    dev = _resolve_device(device)
    use_cuda = dev.type == "cuda"

    N = len(df)
    if N == 0:
        raise ValueError("input DataFrame is empty")
    if not num_cols and not cat_cols:
        raise ValueError("at least one of num_cols / cat_cols must be non-empty")

    if batch_size is None:
        batch_size = 4096
    batch_size = max(1, min(batch_size, N))

    if n_samples is None:
        n_samples = N
    if vae_n_iter is None:
        vae_n_iter = 4000
    if diff_n_iter is None:
        diff_n_iter = 10000

    # ---- Stage B: preprocess -------------------------------------------------
    num_transformer, cat_transformer, X_num, X_cat, categories, d_numerical = (
        _fit_preprocessors(df, num_cols, cat_cols, random_state)
    )
    n_cat = len(cat_cols)

    X_num_cpu = torch.from_numpy(X_num)
    X_cat_cpu = torch.from_numpy(X_cat)
    if use_cuda:
        X_num_cpu = X_num_cpu.pin_memory()
        X_cat_cpu = X_cat_cpu.pin_memory()

    # ---- Stage C: VAE training ---------------------------------------------
    model = _ModelVAE(
        num_layers=num_layers,
        d_numerical=d_numerical,
        categories=categories,
        d_token=d_token,
        n_head=n_head,
        factor=factor,
        bias=token_bias,
    ).to(dev)

    vae_optimizer = torch.optim.Adam(
        model.parameters(), lr=vae_lr, weight_decay=vae_weight_decay
    )
    vae_scheduler = ReduceLROnPlateau(vae_optimizer, mode="min", factor=0.95, patience=10)

    train_loader = DataLoader(
        TensorDataset(X_num_cpu, X_cat_cpu),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=use_cuda,
        num_workers=0,
    )
    ce_loss_fn = nn.CrossEntropyLoss()

    beta = max_beta
    best_train_loss = float("inf")
    patience = 0

    model.train()
    for _epoch in range(vae_n_iter):
        curr_mse = 0.0
        curr_ce = 0.0
        curr_n = 0
        for batch_num, batch_cat in train_loader:
            batch_num = batch_num.to(dev, non_blocking=use_cuda)
            batch_cat = batch_cat.to(dev, non_blocking=use_cuda)

            x_num_in = batch_num if d_numerical > 0 else None
            x_cat_in = batch_cat if n_cat > 0 else None

            recon_x_num, recon_x_cat, mu_z, logvar_z = model(x_num_in, x_cat_in)

            if d_numerical > 0:
                loss_mse = (batch_num - recon_x_num).pow(2).mean()
            else:
                loss_mse = torch.zeros((), device=dev)

            if n_cat > 0:
                ce_terms = []
                for i, logits in enumerate(recon_x_cat):
                    ce_terms.append(ce_loss_fn(logits, batch_cat[:, i]))
                loss_ce = torch.stack(ce_terms).mean()
            else:
                loss_ce = torch.zeros((), device=dev)

            loss_kld = -0.5 * (1 + logvar_z - mu_z.pow(2) - logvar_z.exp()).mean()
            loss = loss_mse + loss_ce + beta * loss_kld

            vae_optimizer.zero_grad()
            loss.backward()
            vae_optimizer.step()

            bl = batch_num.shape[0]
            curr_mse += float(loss_mse.item()) * bl
            curr_ce += float(loss_ce.item()) * bl
            curr_n += bl

        train_loss = (curr_mse + curr_ce) / max(curr_n, 1)
        vae_scheduler.step(train_loss)

        if train_loss < best_train_loss - 1e-9:
            best_train_loss = train_loss
            patience = 0
        else:
            patience += 1
            if patience >= beta_patience and beta > min_beta:
                beta = beta * lambd
                patience = 0

    # ---- Stage D: chunked encoding to latents ------------------------------
    model.eval()
    encode_bs = batch_size
    latents = []
    with torch.no_grad():
        for start in range(0, N, encode_bs):
            end = min(start + encode_bs, N)
            x_num_b = X_num_cpu[start:end].to(dev, non_blocking=use_cuda) if d_numerical > 0 else None
            x_cat_b = X_cat_cpu[start:end].to(dev, non_blocking=use_cuda) if n_cat > 0 else None
            tokens = model.VAE.Tokenizer(x_num_b, x_cat_b)
            z_full = model.VAE.encoder_mu(tokens)
            z = z_full[:, 1:, :].reshape(end - start, -1).detach().cpu()
            latents.append(z)
    train_z = torch.cat(latents, dim=0) if latents else torch.zeros((N, 0))
    mean = train_z.mean(0)
    train_z_norm = (train_z - mean) / 2.0
    if use_cuda:
        train_z_norm = train_z_norm.pin_memory()

    # ---- Stage E: diffusion training ---------------------------------------
    in_dim = train_z_norm.shape[1]
    denoise = _MLPDiffusion(in_dim, dim_t).to(dev)
    precond = _Precond(denoise).to(dev)
    loss_fn = _EDMLoss()

    diff_optimizer = torch.optim.Adam(
        precond.parameters(), lr=diff_lr, weight_decay=diff_weight_decay
    )
    diff_scheduler = ReduceLROnPlateau(diff_optimizer, mode="min", factor=0.9, patience=20)

    diff_loader = DataLoader(
        TensorDataset(train_z_norm),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=use_cuda,
        num_workers=0,
    )

    patience_limit = min(diff_early_stop_patience, max(1, diff_n_iter))
    best_loss = float("inf")
    best_state = copy.deepcopy(precond.state_dict())
    bad_epochs = 0

    precond.train()
    for _epoch in range(diff_n_iter):
        batch_loss = 0.0
        batch_n = 0
        for (batch,) in diff_loader:
            inputs = batch.float().to(dev, non_blocking=use_cuda)
            loss_val = loss_fn(precond, inputs).mean(-1).mean()

            diff_optimizer.zero_grad()
            loss_val.backward()
            diff_optimizer.step()

            bl = inputs.shape[0]
            batch_loss += float(loss_val.item()) * bl
            batch_n += bl

        curr_loss = batch_loss / max(batch_n, 1)
        diff_scheduler.step(curr_loss)

        if curr_loss < best_loss - 1e-9:
            best_loss = curr_loss
            best_state = copy.deepcopy(precond.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience_limit:
                break

    precond.load_state_dict(best_state)

    # ---- Stage F: chunked sampling + decode + inverse ----------------------
    precond.eval()
    model.eval()
    mean_dev = mean.to(dev)

    n_tokens_out = d_numerical + n_cat  # CLS already dropped at encode time
    syn_num_parts: List[np.ndarray] = []
    syn_cat_parts: List[np.ndarray] = []

    with torch.no_grad():
        remaining = n_samples
        while remaining > 0:
            b = min(batch_size, remaining)
            x = _edm_sample(precond, b, in_dim, num_steps=num_steps, device=dev)
            x = x * 2.0 + mean_dev
            z = x.reshape(b, n_tokens_out, d_token)
            h = model.VAE.decoder(z)
            recon_x_num_b, recon_x_cat_b = model.Reconstructor(h)

            if d_numerical > 0:
                syn_num_parts.append(recon_x_num_b.detach().cpu().numpy())
            if n_cat > 0:
                cat_idx = torch.stack(
                    [lg.argmax(-1) for lg in recon_x_cat_b], dim=1
                )
                syn_cat_parts.append(cat_idx.detach().cpu().numpy())
            remaining -= b

    syn_num_full = (
        np.concatenate(syn_num_parts, axis=0)[:n_samples]
        if syn_num_parts
        else np.zeros((n_samples, 0), dtype=np.float32)
    )
    syn_cat_full = (
        np.concatenate(syn_cat_parts, axis=0)[:n_samples]
        if syn_cat_parts
        else np.zeros((n_samples, 0), dtype=np.int64)
    )

    # Inverse transforms
    if d_numerical > 0:
        syn_num_full = num_transformer.inverse_transform(
            syn_num_full.astype(np.float64)
        )
    if n_cat > 0:
        # Guard against any out-of-range indices (shouldn't occur from argmax).
        for j, c_size in enumerate(categories):
            syn_cat_full[:, j] = np.clip(syn_cat_full[:, j], 0, c_size - 1)
        syn_cat_inv = cat_transformer.inverse_transform(syn_cat_full)
    else:
        syn_cat_inv = np.zeros((n_samples, 0))

    # Reassemble DataFrame, preserving original column order.
    frames = []
    if d_numerical > 0:
        frames.append(pd.DataFrame(syn_num_full, columns=num_cols))
    if n_cat > 0:
        frames.append(pd.DataFrame(syn_cat_inv, columns=cat_cols))
    out = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=range(n_samples))

    # Restore original categorical dtypes where feasible.
    for c in cat_cols:
        src_dtype = df[c].dtype
        try:
            out[c] = out[c].astype(src_dtype)
        except (TypeError, ValueError):
            pass
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)

    return out[list(df.columns)]
