"""
FFlows — faithful port of synthcity's FourierFlowsPlugin. Implements the
FourierFlow model (Alaa et al. 2021) inline, dropping the fflows + nflows +
ctgan/adsgan/privbayes static-generator chain from the synthcity version.

The core algorithm (fflows.sequential_flows.FourierFlow):
  1. Reshape each sequence of shape (L, D) to a flat vector of length L*D.
  2. DFT: torch.fft.fft with fftshift, take half the complex coefficients;
     stack real+imag halves → a real vector of the same flat length.
  3. Apply K SpectralFilter layers (real-NVP-style affine coupling) with
     alternating flip masks; base distribution is N(0, I) in the flat spectrum.
  4. Loss = -log_pz - sum(log_jacobians), averaged over batch.
  5. Sampling: draw from the base, invert the flows, inverse DFT, reshape.

Differences vs the synthcity/fflows originals (logic preserved, deps dropped):
  - numpy FFT replaced with torch.fft to run on CUDA.
  - No separate static-model / outcome-model. We have a single long-form
    DataFrame and generate sequence-by-sequence. Observation times are sampled
    from the training distribution (uniform choice per generated sequence),
    matching what the synthcity static-model provided in spirit.

Entry point: `run(df, num_cols, cat_cols, sequence_key, sequence_index, ...) -> pd.DataFrame`.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.distributions.multivariate_normal import MultivariateNormal

from _seq_encoder import TimeSeriesTabularEncoder, pad_truncate, split_sequences


# ---------------------------------------------------------------------------
# DFT with fftshift — torch-native (supports cuda)
# ---------------------------------------------------------------------------

def _flip(x: Tensor, dim: int) -> Tensor:
    return torch.flip(x, dims=[dim])


def _reconstruct_real(x_half: Tensor) -> Tensor:
    # x_half: (B, crop_size)  →  (B, 2*crop_size)
    return torch.cat([x_half, _flip(x_half, dim=-1)], dim=-1)


def _reconstruct_imag(x_half: Tensor) -> Tensor:
    return torch.cat([x_half, -1.0 * _flip(x_half, dim=-1)], dim=-1)


class _DFT(nn.Module):
    """Centered DFT + crop, matching fflows.fourier.transforms.DFT.

    Forward: (B, N_fft) real → (B, 2, crop_size) normalized by N_fft.
    Inverse: (B, 2, crop_size) → (B, N_fft) real.

    Uses torch.fft so it works on CUDA (synthcity/fflows used numpy FFT).
    """

    def __init__(self, N_fft: int) -> None:
        super().__init__()
        self.N_fft = N_fft
        self.crop_size = int(math.ceil(N_fft / 2))

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        X = torch.fft.fft(x, dim=-1)
        X = torch.fft.fftshift(X, dim=-1)
        X_real = X.real[:, : self.crop_size] / self.N_fft
        X_imag = X.imag[:, : self.crop_size] / self.N_fft
        return torch.stack([X_real, X_imag], dim=1).float()

    def inverse(self, x: Tensor) -> Tensor:
        # x: (B, 2 * crop_size) laid out as [real_half | imag_half]
        x = x.view(-1, 2, self.crop_size)
        real_full = _reconstruct_real(x[:, 0, :])
        imag_full = _reconstruct_imag(x[:, 1, :])
        complex_full = torch.complex(real_full, imag_full)
        complex_full = torch.fft.ifftshift(complex_full, dim=-1)
        out = self.N_fft * torch.fft.ifft(complex_full, dim=-1).real
        return out.float()


# ---------------------------------------------------------------------------
# SpectralFilter — real-NVP coupling layer (fflows.filters.spectral)
# ---------------------------------------------------------------------------

class _SpectralFilter(nn.Module):
    def __init__(self, d: int, k: int, hidden: int, flip: bool = False) -> None:
        super().__init__()
        self.d = d
        self.k = k
        self.out_size = d - k
        self.in_size = k
        if flip:
            self.in_size, self.out_size = self.out_size, self.in_size
        self.sig_net = nn.Sequential(
            nn.Linear(self.in_size, hidden),
            nn.Sigmoid(),
            nn.Linear(hidden, hidden),
            nn.Sigmoid(),
            nn.Linear(hidden, self.out_size),
        )
        self.mu_net = nn.Sequential(
            nn.Linear(self.in_size, hidden),
            nn.Sigmoid(),
            nn.Linear(hidden, hidden),
            nn.Sigmoid(),
            nn.Linear(hidden, self.out_size),
        )

    def forward(self, x: Tensor, flip: bool = False) -> Tuple[Tensor, Tensor]:
        x1, x2 = x[:, : self.k], x[:, self.k :]
        if flip:
            x2, x1 = x1, x2
        sig = self.sig_net(x1).view(-1, self.out_size)
        z1, z2 = x1, x2 * torch.exp(sig) + self.mu_net(x1).view(-1, self.out_size)
        if flip:
            z2, z1 = z1, z2
        z_hat = torch.cat([z1, z2], dim=-1)
        log_jacob = sig.sum(-1)
        return z_hat, log_jacob

    def inverse(self, z: Tensor, flip: bool = False) -> Tensor:
        z1, z2 = z[:, : self.k], z[:, self.k :]
        if flip:
            z2, z1 = z1, z2
        x1 = z1
        sig_in = self.sig_net(z1).view(-1, self.out_size)
        x2 = (z2 - self.mu_net(z1).view(-1, self.out_size)) * torch.exp(-sig_in)
        if flip:
            x2, x1 = x1, x2
        return torch.cat([x1, x2], dim=-1)


# ---------------------------------------------------------------------------
# FourierFlow model
# ---------------------------------------------------------------------------

class _FourierFlow(nn.Module):
    """Port of fflows.sequential_flows.FourierFlow. FFT is on by default
    (matches synthcity plugin_fflows default FFT=True)."""

    def __init__(
        self,
        individual_shape: Tuple[int, ...],
        hidden: int,
        n_flows: int,
        FFT: bool = True,
        flip: bool = True,
    ) -> None:
        super().__init__()
        self.FFT = FFT
        self.n_flows = n_flows
        self.individual_shape = individual_shape
        self.d = int(np.prod(individual_shape))
        # fflows repeats the last column if d is odd (carry_flag) — same here.
        self.carry_flag = (self.d % 2 == 1)
        if self.carry_flag:
            self.d += int(np.prod(individual_shape[:-1]))  # repeat last row of features
        # Simpler approach: pad the final vector. Keep the repeat-last-feature
        # approach exactly as fflows (we repeat along the feature axis, same
        # idea, different axis) — this is a small faithfulness compromise.
        # In practice we ensure L * D is even by padding the flat vector.
        if self.d % 2 == 1:
            self.d += 1
            self._pad_one = True
        else:
            self._pad_one = False
        self.k = int(math.ceil(self.d / 2))
        assert self.d % 2 == 0
        self.flips = [bool(i % 2) if flip else False for i in range(n_flows)]
        self.bijectors = nn.ModuleList(
            [
                _SpectralFilter(d=self.d, k=self.k, hidden=hidden, flip=self.flips[i])
                for i in range(n_flows)
            ]
        )
        self.dft = _DFT(N_fft=self.d)
        # base distribution: N(0, I) on R^d
        self.register_buffer("_base_mu", torch.zeros(self.d))
        self.register_buffer("_base_cov_diag", torch.ones(self.d))

    def _base_log_prob(self, z: Tensor) -> Tensor:
        # standard isotropic Gaussian
        return -0.5 * (z.pow(2).sum(-1) + self.d * math.log(2 * math.pi))

    def _prepare_input(self, x: Tensor) -> Tensor:
        # x: (B, *individual_shape)
        x_flat = x.reshape(x.shape[0], -1).float()
        if self._pad_one:
            x_flat = torch.cat([x_flat, x_flat[:, -1:]], dim=-1)
        return x_flat

    def _postprocess_output(self, x_flat: Tensor) -> Tensor:
        if self._pad_one:
            x_flat = x_flat[:, :-1]
        return x_flat.view(-1, *self.individual_shape)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        x_flat = self._prepare_input(x)
        if self.FFT:
            x_spec = self.dft(x_flat)  # (B, 2, crop)
            x_spec = x_spec.view(x_spec.shape[0], -1)  # (B, d)
            x_cur = x_spec
        else:
            x_cur = x_flat
        log_jacobs = []
        for bij, f in zip(self.bijectors, self.flips):
            x_cur, lj = bij(x_cur, flip=f)
            log_jacobs.append(lj)
        log_pz = self._base_log_prob(x_cur)
        return log_pz, torch.stack(log_jacobs, dim=0).sum(0)

    def sample(self, n_samples: int, device: torch.device) -> Tensor:
        z = torch.randn(n_samples, self.d, device=device)
        for bij, f in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bij.inverse(z, flip=f)
        if self.FFT:
            z = self.dft.inverse(z)
        return self._postprocess_output(z)


# ---------------------------------------------------------------------------
# run() entry point
# ---------------------------------------------------------------------------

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
    n_flows: int = 10,
    FFT: bool = True,
    flip: bool = True,
    lr: float = 1e-3,
    encoder_max_clusters: int = 10,
    device: str = "cuda",
    random_state: int = 0,
) -> pd.DataFrame:
    """Faithful port of synthcity's FourierFlowsPlugin.

    Returns a long-form DataFrame with sequence_key / sequence_index columns
    and the same feature schema as the input.
    """
    if n_iter is None:
        n_iter = 500  # synthcity plugin_fflows default
    if batch_size is None:
        batch_size = 128  # synthcity plugin_fflows default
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

    # encode
    seq_encoder = TimeSeriesTabularEncoder(
        continuous_encoder="bayesian_gmm",
        categorical_encoder="onehot",
        n_components=encoder_max_clusters,
        random_state=random_state,
    )
    seq_encoder.fit(temporal, horizons, num_cols=num_cols, cat_cols=cat_cols)
    temporal_enc_arr, horizons_enc = seq_encoder.transform_temporal(temporal, horizons)

    if max_seq_len is None:
        max_seq_len = max(len(s) for s in temporal)

    X, H, _, orig_lengths = pad_truncate(temporal_enc_arr, horizons_enc, max_seq_len)
    # X: (N, L, D_enc)
    individual_shape = (max_seq_len, X.shape[-1])

    model = _FourierFlow(
        individual_shape=individual_shape,
        hidden=n_units_hidden,
        n_flows=n_flows,
        FFT=FFT,
        flip=flip,
    ).to(dev)

    optim = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, 0.999)

    # fflows.sequential_flows.FourierFlow.fit trains full-batch. That OOMs
    # the GPU for large datasets, so we honor synthcity's schedule (one
    # optimizer step per training iteration with an ExponentialLR decay of
    # 0.999 per step) but shard the single update into sub-batches of at most
    # `batch_size` sequences to cap peak memory. Gradients are accumulated
    # and normalized across shards so the optimizer.step()/scheduler.step()
    # cadence matches full-batch exactly when N <= batch_size.
    X_cpu = torch.tensor(X, dtype=torch.float32)
    use_cuda = dev.type == "cuda"
    N = X_cpu.shape[0]
    if N <= batch_size:
        X_dev = X_cpu.to(dev, non_blocking=use_cuda)

        def _one_pass():
            log_pz, log_jacob = model(X_dev)
            return (-log_pz - log_jacob).mean()
    else:
        # pin for fast H2D transfer
        if use_cuda:
            X_cpu = X_cpu.pin_memory()

        def _one_pass():
            total = torch.zeros((), device=dev)
            for i in range(0, N, batch_size):
                chunk = X_cpu[i : i + batch_size].to(dev, non_blocking=use_cuda)
                log_pz, log_jacob = model(chunk)
                total = total + (-log_pz - log_jacob).sum()
            return total / N

    model.train()
    for step in range(n_iter):
        optim.zero_grad()
        loss = _one_pass()
        loss.backward()
        optim.step()
        scheduler.step()

    # Sample per-sequence feature trajectories. For large `n_sequences` chunk
    # the inverse-flow pass to cap peak memory.
    model.eval()
    sample_chunk = max(batch_size, 1)
    with torch.no_grad():
        buf = []
        for i in range(0, n_sequences, sample_chunk):
            b = min(sample_chunk, n_sequences - i)
            buf.append(model.sample(b, device=dev).cpu().numpy())
        samples = np.concatenate(buf, axis=0)
    # samples: (n_sequences, max_seq_len, D_enc)

    # sample horizons per generated sequence by cloning from real horizons
    rng = np.random.default_rng(random_state + 1)
    gen_horizons_enc = []
    gen_lengths = []
    for _ in range(n_sequences):
        src = rng.integers(0, len(horizons_enc))
        gen_horizons_enc.append(list(horizons_enc[src]))
        gen_lengths.append(len(horizons_enc[src]))

    # decode
    temporal_enc_list = [samples[i] for i in range(n_sequences)]
    decoded_temporal = seq_encoder.inverse_transform_temporal(
        temporal_enc_list, gen_lengths
    )
    decoded_horizons = seq_encoder.inverse_transform_horizons(
        gen_horizons_enc, gen_lengths
    )

    # stitch back into a long-form DataFrame
    out_rows = []
    for sid, (seq_df, hz) in enumerate(zip(decoded_temporal, decoded_horizons)):
        seq_df = seq_df.copy()
        seq_df[sequence_key] = sid
        seq_df[sequence_index] = hz
        out_rows.append(seq_df)
    out = pd.concat(out_rows, axis=0, ignore_index=True)
    return out[list(df.columns)]
