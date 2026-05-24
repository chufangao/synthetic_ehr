"""
TVAE — faithful port of synthcity's TabularVAE / VAE (plugins.generic.plugin_tvae),
minus the pydantic / callbacks / ConditionalDatasetSampler / plugin-registry
machinery. Runs on CPU or CUDA via the `device` argument.

Entry point: `run(df, num_cols, cat_cols, ...) -> pd.DataFrame`.

Architecture matches synthcity defaults (plugin_tvae.py):
  - Encoder: MLP (3 hidden layers × 500 units, leaky_relu, dropout=0.1) →
    (mu, logvar) heads of size n_units_embedding=500.
  - Decoder: MLP (3 hidden layers × 500 units, leaky_relu, residual=True) →
    MultiActivationHead: tanh for continuous scalars (BayesianGMM normalized
    values) + softmax per one-hot block (GMM component assignment + categorical
    one-hots).
  - Loss (synthcity `_loss_function_standard`): per-feature NLLLoss (softmax
    blocks, against argmax of real) + 50 * MSE (tanh blocks), summed and
    divided by batch size, scaled by loss_factor, plus KL.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from _encoder import TabularEncoder


def _get_nonlin(name: str) -> nn.Module:
    return {
        "relu": nn.ReLU(),
        "leaky_relu": nn.LeakyReLU(),
        "elu": nn.ELU(),
        "selu": nn.SELU(),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
        "silu": nn.SiLU(),
        "none": nn.Identity(),
        "passthrough": nn.Identity(),
    }[name]


class _ResidualLinear(nn.Module):
    """Linear block that concatenates its input to its output, matching
    synthcity's SkipConnection-wrapped LinearLayer used in MLP(residual=True)."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        nonlin: str = "leaky_relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(n_in, n_out))
        if batch_norm:
            layers.append(nn.BatchNorm1d(n_out))
        layers.append(_get_nonlin(nonlin))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x.float())
        return torch.cat([out, x], dim=-1)


class _PlainLinear(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_out: int,
        nonlin: str = "leaky_relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(n_in, n_out))
        if batch_norm:
            layers.append(nn.BatchNorm1d(n_out))
        layers.append(_get_nonlin(nonlin))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.float())


class _MultiActivationHead(nn.Module):
    """Piecewise activation on the decoder output, as in synthcity's
    MultiActivationHead. `layout` is a list of (kind, length) pairs."""

    def __init__(self, layout: List[Tuple[str, int]]) -> None:
        super().__init__()
        self.layout = layout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        pos = 0
        for kind, length in self.layout:
            segment = x[..., pos : pos + length]
            if kind == "softmax":
                # Synthcity routes "softmax" → GumbelSoftmax(tau=0.2, hard=False)
                # via factory.py:60; matches its training-time stochasticity.
                segment = F.gumbel_softmax(segment, tau=0.2, hard=False, dim=-1)
            elif kind == "tanh":
                segment = torch.tanh(segment)
            elif kind in ("passthrough", "none"):
                pass
            else:
                raise ValueError(f"Unknown activation {kind}")
            out[..., pos : pos + length] = segment
            pos += length
        return out


class _Encoder(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_embedding: int,
        n_hidden: int,
        n_layers: int,
        nonlin: str,
        dropout: float,
        residual: bool = False,
    ) -> None:
        super().__init__()
        block = _ResidualLinear if residual else _PlainLinear
        layers: List[nn.Module] = []
        cur = n_in
        for i in range(max(n_layers - 1, 0)):
            layers.append(block(cur, n_hidden, nonlin=nonlin, dropout=dropout))
            cur = n_hidden + (cur if residual else 0)
        self.shared = nn.Sequential(*layers)
        self.mu_fc = nn.Linear(cur, n_embedding)
        self.logvar_fc = nn.Linear(cur, n_embedding)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x.float()) if len(self.shared) > 0 else x.float()
        return self.mu_fc(h), self.logvar_fc(h)


class _Decoder(nn.Module):
    def __init__(
        self,
        n_embedding: int,
        n_out: int,
        n_hidden: int,
        n_layers: int,
        nonlin: str,
        dropout: float,
        layout: List[Tuple[str, int]],
        residual: bool = True,
    ) -> None:
        super().__init__()
        block = _ResidualLinear if residual else _PlainLinear
        layers: List[nn.Module] = []
        cur = n_embedding
        for i in range(n_layers):
            layers.append(block(cur, n_hidden, nonlin=nonlin, dropout=dropout))
            cur = n_hidden + (cur if residual else 0)
        layers.append(nn.Linear(cur, n_out))
        self.model = nn.Sequential(*layers)
        self.head = _MultiActivationHead(layout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(self.model(z.float()))


class _VAE(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_units_embedding: int,
        decoder_layout: List[Tuple[str, int]],
        encoder_n_layers_hidden: int = 3,
        encoder_n_units_hidden: int = 500,
        encoder_nonlin: str = "leaky_relu",
        encoder_dropout: float = 0.1,
        decoder_n_layers_hidden: int = 3,
        decoder_n_units_hidden: int = 500,
        decoder_nonlin: str = "leaky_relu",
        decoder_dropout: float = 0.0,
        decoder_residual: bool = True,
    ) -> None:
        super().__init__()
        self.n_units_embedding = n_units_embedding
        self.decoder_layout = decoder_layout
        self.encoder = _Encoder(
            n_in=n_features,
            n_embedding=n_units_embedding,
            n_hidden=encoder_n_units_hidden,
            n_layers=encoder_n_layers_hidden,
            nonlin=encoder_nonlin,
            dropout=encoder_dropout,
            residual=False,
        )
        self.decoder = _Decoder(
            n_embedding=n_units_embedding,
            n_out=n_features,
            n_hidden=decoder_n_units_hidden,
            n_layers=decoder_n_layers_hidden,
            nonlin=decoder_nonlin,
            dropout=decoder_dropout,
            layout=decoder_layout,
            residual=decoder_residual,
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def loss(
        self,
        x: torch.Tensor,
        loss_factor: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        # Per-block reconstruction loss (synthcity vae.py:_loss_function_standard).
        pos = 0
        recon_terms: List[torch.Tensor] = []
        for kind, length in self.decoder_layout:
            seg_recon = recon[:, pos : pos + length]
            seg_real = x[:, pos : pos + length]
            if kind == "softmax":
                # NLLLoss with reduction=sum over batch on argmax targets.
                target = torch.argmax(seg_real, dim=-1)
                term = nn.NLLLoss(reduction="sum")(torch.log(seg_recon + 1e-8), target)
            else:
                term = (50.0 * (seg_recon - seg_real) ** 2).sum()
            recon_terms.append(term)
            pos += length
        reconstruction_loss = torch.stack(recon_terms).sum() / x.shape[0]
        kl = (-0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp())) / x.shape[0]
        total = reconstruction_loss * loss_factor + kl
        return total, reconstruction_loss, kl

    @torch.no_grad()
    def generate(self, count: int, batch_size: int, device: torch.device) -> np.ndarray:
        self.eval()
        outputs = []
        remaining = count
        while remaining > 0:
            b = min(batch_size, remaining)
            z = torch.randn(b, self.n_units_embedding, device=device)
            out = self.decoder(z)
            outputs.append(out.cpu().numpy())
            remaining -= b
        return np.concatenate(outputs, axis=0)


def run(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    *,
    n_iter: Optional[int] = None,
    batch_size: Optional[int] = None,
    n_samples: Optional[int] = None,
    n_units_embedding: int = 500,
    encoder_n_layers_hidden: int = 3,
    encoder_n_units_hidden: int = 500,
    encoder_dropout: float = 0.1,
    decoder_n_layers_hidden: int = 3,
    decoder_n_units_hidden: int = 500,
    decoder_dropout: float = 0.0,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    loss_factor: float = 1.0,
    clipping_value: float = 1.0,
    encoder_max_clusters: int = 10,
    device: str = "cuda",
    random_state: int = 0,
) -> pd.DataFrame:
    """Faithful port of synthcity's TVAE: BayesianGMM+one-hot preprocessing,
    VAE with MultiActivationHead decoder, standard per-feature reconstruction
    loss, and Gaussian prior.

    Returns a DataFrame with the same column schema and row count as `df`."""
    if n_iter is None:
        n_iter = 1000  # synthcity plugin_tvae default
    if batch_size is None:
        batch_size = 200  # synthcity plugin_tvae default
    if n_samples is None:
        n_samples = len(df)

    torch.manual_seed(random_state)
    np.random.seed(random_state)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    encoder = TabularEncoder(
        continuous_encoder="bayesian_gmm",
        categorical_encoder="onehot",
        n_components=encoder_max_clusters,
        random_state=random_state,
    )
    encoder.fit(df[num_cols + cat_cols], num_cols=num_cols, cat_cols=cat_cols)
    X = encoder.transform(df[num_cols + cat_cols])

    n_features = encoder.n_features_out
    layout = encoder.activation_layout()

    model = _VAE(
        n_features=n_features,
        n_units_embedding=n_units_embedding,
        decoder_layout=layout,
        encoder_n_layers_hidden=encoder_n_layers_hidden,
        encoder_n_units_hidden=encoder_n_units_hidden,
        encoder_dropout=encoder_dropout,
        decoder_n_layers_hidden=decoder_n_layers_hidden,
        decoder_n_units_hidden=decoder_n_units_hidden,
        decoder_dropout=decoder_dropout,
    ).to(dev)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_cuda = dev.type == "cuda"
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=use_cuda,
    )

    model.train()
    for epoch in range(n_iter):
        for (batch,) in loader:
            batch = batch.to(dev, non_blocking=use_cuda)
            optimizer.zero_grad()
            total, _, _ = model.loss(batch, loss_factor=loss_factor)
            total.backward()
            if clipping_value > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clipping_value)
            optimizer.step()

    gen = model.generate(n_samples, batch_size=batch_size, device=dev)
    gen_df = encoder.inverse_transform(gen[:n_samples])
    # Restore original column order.
    return gen_df[list(df.columns)]
