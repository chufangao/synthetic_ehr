"""
TimeGAN — faithful port of synthcity's TimeGAN (plugins/time_series/plugin_timegan.py,
plugins/core/models/ts_gan.py, ts_tabular_gan.py, ts_model.py), stripped of the
tsai backbone zoo, static-data + outcome-model paths, and imbalanced
sampler machinery.

Architecture:
  - embedder:   GRU(d_feat → h) → Linear(h → h) → sigmoid        (per-step)
  - recovery:   GRU(h → h)       → MultiActivationHead            (per-step)
  - generator:  GRU(d_feat → h) → Linear(h → h) → sigmoid        (per-step)
  - supervisor: GRU(h → h)       → Linear(h → h) → sigmoid        (per-step)
  - discriminator: GRU(h → h) → Linear → sigmoid on each step

Backbone is GRU (per the original TimeGAN paper, Yoon et al. 2019).
Synthcity's TimeSeriesGAN defaults to mode='RNN' (vanilla RNN, see
plugin_timegan.py:85 / ts_gan.py:93) and is configurable via the `mode`
arg; this port hardcodes GRU as a single intentional deviation.

Training schedule — matches synthcity's ts_gan.TimeSeriesGAN._train_epoch
exactly: for every batch, perform three updates in order:
  1. Embedding step — trains [embedder, recovery, supervisor] on
     errE = embedding_penalty * sqrt(MSE(recovery(embedder(x)), x))
            + 0.1 * MSE(embedder(x)[1:], supervisor(embedder(x))[:-1])
  2. Discriminator step — trains [discriminator] on
     errD = BCE(D(h), 1) + BCE(D(h_hat), 0) + gamma * BCE(D(e_hat), 0)
     (synthcity does NOT gate this update on a loss threshold.)
  3. Generator step — trains [generator, supervisor] on
     errG = BCE(D(h_hat), 1) + gamma * BCE(D(e_hat), 1)
            + 100 * sqrt(G_loss_S) + moments_penalty * L1(var, mean)

Synthcity's version ran all three updates every batch (NOT the three-phase
recipe from the original TimeGAN paper / fflows reference).

Preprocessing: TimeSeriesTabularEncoder (BayesianGMM + one-hot), pad/truncate
to max_seq_len. Decoder output passes through MultiActivationHead (softmax for
one-hot chunks, tanh for continuous normalized scalars).

Entry point: `run(df, num_cols, cat_cols, sequence_key, sequence_index, ...)`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from _seq_encoder import TimeSeriesTabularEncoder, pad_truncate, split_sequences


class _MultiActivationHead(nn.Module):
    """Per-slice activation (matches synthcity MultiActivationHead)."""

    def __init__(self, layout: List[Tuple[str, int]]) -> None:
        super().__init__()
        self.layout = layout

    def forward(self, x: Tensor) -> Tensor:
        out = torch.empty_like(x)
        pos = 0
        for kind, length in self.layout:
            seg = x[..., pos : pos + length]
            if kind == "softmax":
                seg = torch.softmax(seg, dim=-1)
            elif kind == "tanh":
                seg = torch.tanh(seg)
            elif kind in ("passthrough", "none"):
                pass
            else:
                raise ValueError(f"Unknown activation {kind!r}")
            out[..., pos : pos + length] = seg
            pos += length
        return out


class _GRUBlock(nn.Module):
    """GRU + per-step Linear head. Used for embedder/recovery/generator/
    supervisor/discriminator — synthcity builds all five as TimeSeriesModel
    with mode='GRU' + per-step output projection."""

    def __init__(
        self,
        n_in: int,
        n_hidden: int,
        n_out: int,
        n_layers: int = 1,
        nonlin_out: str = "sigmoid",
        output_layout: Optional[List[Tuple[str, int]]] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_in,
            hidden_size=n_hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.out = nn.Linear(n_hidden, n_out)
        self.nonlin_out = nonlin_out
        self.head = _MultiActivationHead(output_layout) if output_layout else None

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.gru(x.float())
        y = self.out(h)
        if self.head is not None:
            return self.head(y)
        if self.nonlin_out == "sigmoid":
            return torch.sigmoid(y)
        if self.nonlin_out == "tanh":
            return torch.tanh(y)
        if self.nonlin_out in ("none", "identity"):
            return y
        raise ValueError(f"Unknown nonlin_out {self.nonlin_out!r}")


class _TimeGAN(nn.Module):
    def __init__(
        self,
        n_feat: int,
        n_hidden: int,
        output_layout: List[Tuple[str, int]],
        n_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_feat = n_feat
        self.n_hidden = n_hidden
        self.embedder = _GRUBlock(
            n_feat, n_hidden, n_hidden, n_layers=n_layers, nonlin_out="sigmoid",
            dropout=dropout,
        )
        self.recovery = _GRUBlock(
            n_hidden, n_hidden, n_feat, n_layers=n_layers, nonlin_out="none",
            output_layout=output_layout, dropout=dropout,
        )
        self.generator = _GRUBlock(
            n_feat, n_hidden, n_hidden, n_layers=n_layers, nonlin_out="sigmoid",
            dropout=dropout,
        )
        self.supervisor = _GRUBlock(
            n_hidden, n_hidden, n_hidden, n_layers=max(n_layers - 1, 1),
            nonlin_out="sigmoid", dropout=dropout,
        )
        self.discriminator = _GRUBlock(
            n_hidden, n_hidden, 1, n_layers=n_layers, nonlin_out="none",
            dropout=dropout,
        )


def run(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    *,
    n_iter: Optional[int] = None,
    batch_size: Optional[int] = None,
    n_sequences: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    n_units_hidden: int = 100,
    n_layers_hidden: int = 1,
    lr: float = 1e-3,
    gamma_penalty: float = 1.0,
    moments_penalty: float = 100.0,
    embedding_penalty: float = 10.0,
    clipping_value: float = 0.0,
    encoder_max_clusters: int = 20,
    device: str = "cuda",
    random_state: int = 0,
) -> pd.DataFrame:
    """Faithful port of synthcity's TimeGAN for the long-form DataFrame API.
    `n_iter` = number of outer training iterations; each iteration walks the
    full DataLoader and does E/D/G updates per batch (matches synthcity's
    `generator_n_iter` parameter semantics)."""
    if n_iter is None:
        n_iter = 1000  # synthcity plugin_timegan default
    if batch_size is None:
        batch_size = 64  # synthcity plugin_timegan default
    if sequence_key in num_cols or sequence_key in cat_cols:
        raise ValueError(f"sequence_key {sequence_key!r} must not be in num_cols/cat_cols")
    if sequence_index in num_cols or sequence_index in cat_cols:
        raise ValueError(f"sequence_index {sequence_index!r} must not be in num_cols/cat_cols")

    torch.manual_seed(random_state)
    np.random.seed(random_state)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    temporal, horizons, _ = split_sequences(
        df, num_cols=num_cols, cat_cols=cat_cols,
        sequence_key=sequence_key, sequence_index=sequence_index,
    )
    if n_sequences is None:
        n_sequences = len(temporal)

    seq_encoder = TimeSeriesTabularEncoder(
        continuous_encoder="bayesian_gmm",
        categorical_encoder="onehot",
        n_components=encoder_max_clusters,
        random_state=random_state,
    )
    seq_encoder.fit(temporal, horizons, num_cols=num_cols, cat_cols=cat_cols)
    temporal_enc, horizons_enc = seq_encoder.transform_temporal(temporal, horizons)

    if max_seq_len is None:
        max_seq_len = max(len(s) for s in temporal)

    X, H, _, _ = pad_truncate(temporal_enc, horizons_enc, max_seq_len)
    # Keep the full padded tensor on CPU (with pinned memory for fast H2D)
    # and stream mini-batches to the GPU — for hundreds+ of sequences the
    # entire (N, L, D) tensor may exceed comfortable GPU memory, while a
    # single batch is tiny.
    use_cuda = dev.type == "cuda"
    X_cpu = torch.tensor(X, dtype=torch.float32)
    if use_cuda:
        X_cpu = X_cpu.pin_memory()
    N, L, D = X_cpu.shape

    output_layout = seq_encoder.activation_layout()
    model = _TimeGAN(
        n_feat=D,
        n_hidden=n_units_hidden,
        output_layout=output_layout,
        n_layers=n_layers_hidden,
    ).to(dev)

    # Separate optimizers per-module, matching synthcity's ts_gan.py where
    # each TimeSeriesModel / MLP owns its own Adam.
    opt_emb = torch.optim.Adam(model.embedder.parameters(), lr=lr)
    opt_rec = torch.optim.Adam(model.recovery.parameters(), lr=lr)
    opt_sup = torch.optim.Adam(model.supervisor.parameters(), lr=lr)
    opt_gen = torch.optim.Adam(model.generator.parameters(), lr=lr)
    opt_dis = torch.optim.Adam(model.discriminator.parameters(), lr=lr)

    bce = nn.BCEWithLogitsLoss()  # discriminator outputs logits (nonlin_out='none')
    mse = nn.MSELoss()
    l1 = nn.L1Loss()

    def _clip(params):
        if clipping_value > 0:
            torch.nn.utils.clip_grad_norm_(params, clipping_value)

    # Mini-batch loader; synthcity uses a torch DataLoader over the encoded
    # static+temporal tensors with batch_size = 64 default.
    def _batches():
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            yield X_cpu.index_select(0, idx).to(dev, non_blocking=use_cuda)

    model.train()
    for it in range(n_iter):
        for x in _batches():
            z = torch.rand(x.shape[0], L, D, device=dev)

            # --- Embedding step (ts_gan._train_epoch_embedding).
            opt_emb.zero_grad(); opt_rec.zero_grad(); opt_sup.zero_grad()
            h = model.embedder(x)
            x_tilde = model.recovery(h)
            h_hat_sup = model.supervisor(h)
            errE_mse = mse(x_tilde, x)
            errG_supervised = mse(h[:, 1:, :], h_hat_sup[:, :-1, :])
            # Synthcity uses bare sqrt(errE_mse) (ts_gan.py:607); +1e-8 added
            # here as a NaN safety guard for the zero-MSE edge case.
            errE = embedding_penalty * torch.sqrt(errE_mse + 1e-8) + 0.1 * errG_supervised
            errE.backward()
            for p in (model.embedder.parameters(),
                      model.recovery.parameters(),
                      model.supervisor.parameters()):
                _clip(p)
            opt_emb.step(); opt_rec.step(); opt_sup.step()

            # --- Discriminator step (ts_gan._train_epoch_discriminator).
            opt_dis.zero_grad()
            with torch.no_grad():
                h_d = model.embedder(x)
                e_hat_d = model.generator(z)
                h_hat_d = model.supervisor(e_hat_d)
            y_real = model.discriminator(h_d)[..., 0]
            y_fake = model.discriminator(h_hat_d)[..., 0]
            y_fake_e = model.discriminator(e_hat_d)[..., 0]
            errD = (
                bce(y_real, torch.ones_like(y_real))
                + bce(y_fake, torch.zeros_like(y_fake))
                + gamma_penalty * bce(y_fake_e, torch.zeros_like(y_fake_e))
            )
            errD.backward()
            _clip(model.discriminator.parameters())
            opt_dis.step()

            # --- Generator step (ts_gan._train_epoch_generator).
            opt_gen.zero_grad(); opt_sup.zero_grad()
            h_g = model.embedder(x)
            e_hat = model.generator(z)
            h_hat = model.supervisor(e_hat)
            h_sup = model.supervisor(h_g)
            x_hat = model.recovery(h_hat)

            y_fake = model.discriminator(h_hat)[..., 0]
            y_fake_e = model.discriminator(e_hat)[..., 0]
            errG_discrim = bce(y_fake, torch.ones_like(y_fake))
            errG_discrim_latent = bce(y_fake_e, torch.ones_like(y_fake_e))
            errG_sup = mse(h_g[:, 1:, :], h_sup[:, :-1, :])
            # Population variance so batch=1 gives 0 rather than NaN.
            var_hat, mean_hat = torch.var_mean(x_hat, dim=0, unbiased=False)
            var_real, mean_real = torch.var_mean(x, dim=0, unbiased=False)
            errG_moments = l1(
                torch.sqrt(var_hat + 1e-6), torch.sqrt(var_real + 1e-6)
            ) + l1(mean_hat, mean_real)
            errG = (
                errG_discrim
                + gamma_penalty * errG_discrim_latent
                # Synthcity uses bare sqrt(errG_supervised) (ts_gan.py:689);
                # +1e-8 added here as a NaN safety guard for zero-MSE.
                + 100.0 * torch.sqrt(errG_sup + 1e-8)
                + moments_penalty * errG_moments
            )
            errG.backward()
            for p in (model.generator.parameters(),
                      model.supervisor.parameters()):
                _clip(p)
            opt_gen.step(); opt_sup.step()

    # ---- Generate. Chunk by `batch_size` so large n_sequences doesn't OOM.
    model.eval()
    with torch.no_grad():
        gen_parts = []
        for i in range(0, n_sequences, batch_size):
            b = min(batch_size, n_sequences - i)
            z = torch.rand(b, max_seq_len, D, device=dev)
            e_hat = model.generator(z)
            h_hat = model.supervisor(e_hat)
            x_hat = model.recovery(h_hat)
            gen_parts.append(x_hat.cpu().numpy())
    gen = np.concatenate(gen_parts, axis=0)

    # Sample horizons per generated sequence from the empirical distribution.
    rng = np.random.default_rng(random_state + 1)
    gen_horizons_enc = []
    gen_lengths = []
    for _ in range(n_sequences):
        src = rng.integers(0, len(horizons_enc))
        gen_horizons_enc.append(list(horizons_enc[src]))
        gen_lengths.append(len(horizons_enc[src]))

    temporal_enc_list = [gen[i] for i in range(n_sequences)]
    decoded_temporal = seq_encoder.inverse_transform_temporal(
        temporal_enc_list, gen_lengths
    )
    decoded_horizons = seq_encoder.inverse_transform_horizons(
        gen_horizons_enc, gen_lengths
    )

    out_rows = []
    for sid, (seq_df, hz) in enumerate(zip(decoded_temporal, decoded_horizons)):
        seq_df = seq_df.copy()
        seq_df[sequence_key] = sid
        seq_df[sequence_index] = hz
        out_rows.append(seq_df)
    out = pd.concat(out_rows, axis=0, ignore_index=True)
    return out[list(df.columns)]
