"""
DDPM — faithful port of synthcity's TabDDPM plugin
(plugins/core/models/tabular_ddpm/). Implements the full
GaussianMultinomialDiffusion: Gaussian diffusion over continuous columns
(preprocessed with a Gaussian quantile transformer) + categorical multinomial
diffusion (Hoogeboom et al.) over ordinal-coded categorical columns.

Dependencies dropped: pydantic, WeightedMetrics / ValidationMixin, callbacks,
synthcity plugin registry. CUDA is fully supported via the `device` argument.

Entry point: `run(df, num_cols, cat_cols, ...) -> pd.DataFrame`.

Reference files (line numbers are from the synthcity version we ported):
  - plugin_ddpm.py: defaults (lr=2e-3, weight_decay=1e-4, batch_size=1024,
    num_timesteps=1000, cosine schedule, mlp denoiser, quantile encoder).
  - tabular_ddpm/__init__.py (TabDDPM): training loop, EMA, lr anneal,
    data layout (numericals first, then categorical ordinal ints).
  - tabular_ddpm/gaussian_multinomial_diffsuion.py: cosine beta schedule,
    joint forward/reverse for Gaussian+multinomial.
  - tabular_ddpm/modules.py: TimeStepEmbedding, DiffusionModel (MLP backbone).
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from _encoder import TabularEncoder


# ---------------------------------------------------------------------------
# utils (port of tabular_ddpm/utils.py)
# ---------------------------------------------------------------------------

def _sum_except_batch(x: Tensor) -> Tensor:
    return x.reshape(x.shape[0], -1).sum(-1)


def _mean_flat(x: Tensor) -> Tensor:
    return x.mean(dim=list(range(1, len(x.shape))))


def _ohe_to_categories(ohe: Tensor, K: np.ndarray) -> Tensor:
    K_t = torch.from_numpy(np.asarray(K))
    idx = torch.cat([torch.zeros(1, dtype=torch.long), K_t.cumsum(0)]).tolist()
    out = []
    for i in range(len(idx) - 1):
        out.append(ohe[:, idx[i] : idx[i + 1]].argmax(dim=1))
    return torch.stack(out, dim=1)


def _log_1_min_a(a: Tensor) -> Tensor:
    return torch.log(1 - a.exp() + 1e-40)


def _log_add_exp(a: Tensor, b: Tensor) -> Tensor:
    m = torch.max(a, b)
    return m + torch.log(torch.exp(a - m) + torch.exp(b - m))


def _perm_and_expand(a: Tensor, t: Tensor, shape: Tuple[int, ...]) -> Tensor:
    t = t.to(a.device)
    out = a.gather(-1, t)
    while len(out.shape) < len(shape):
        out = out[..., None]
    return out.expand(shape)


def _log_categorical(log_x_start: Tensor, log_prob: Tensor) -> Tensor:
    return (log_x_start.exp() * log_prob).sum(dim=1)


def _index_to_log_onehot(x: Tensor, num_classes: np.ndarray) -> Tensor:
    onehots = [F.one_hot(x[:, i], int(num_classes[i])) for i in range(len(num_classes))]
    ohe = torch.cat(onehots, dim=1)
    return torch.log(ohe.float().clamp(min=1e-30))


def _log_sub_exp(a: Tensor, b: Tensor) -> Tensor:
    m = torch.maximum(a, b)
    return torch.log(torch.exp(a - m) - torch.exp(b - m)) + m


def _sliced_logsumexp(x: Tensor, slices: Tensor) -> Tensor:
    lse = torch.logcumsumexp(
        F.pad(x, [1, 0, 0, 0], value=-float("inf")), dim=-1
    )
    starts = slices[:-1]
    ends = slices[1:]
    slice_lse = _log_sub_exp(lse[:, ends], lse[:, starts])
    return torch.repeat_interleave(slice_lse, (ends - starts), dim=-1)


def _get_beta_schedule(name: str, T: int) -> np.ndarray:
    if name == "linear":
        scale = 1000 / T
        return np.linspace(scale * 0.0001, scale * 0.02, T, dtype=np.float64)
    if name == "cosine":
        def alpha_bar(t: float) -> float:
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

        max_beta = 0.999
        betas = []
        for i in range(T):
            t1, t2 = i / T, (i + 1) / T
            betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
        return np.array(betas)
    raise ValueError(f"unknown schedule {name!r}")


# ---------------------------------------------------------------------------
# denoiser (port of tabular_ddpm/modules.py)
# ---------------------------------------------------------------------------

class _TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: int = 10000, n_layers: int = 2) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("embedding dim must be even")
        self.dim = dim
        self.max_period = max_period
        layers: List[nn.Module] = []
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(dim, dim))
            layers.append(nn.SiLU())
        layers.append(nn.Linear(dim, dim))
        self.fc = nn.Sequential(*layers)

    def forward(self, t: Tensor) -> Tensor:
        half = self.dim // 2
        fs = torch.exp(
            -math.log(self.max_period) / half
            * torch.arange(half, dtype=torch.float32, device=t.device)
        )
        args = t[:, None].float() * fs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.fc(emb)


class _MLP(nn.Module):
    """MLP backbone matching synthcity's get_model("mlp", ...) default —
    3 hidden blocks of 256 units, relu, no dropout on the plugin default."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        n_hidden: int = 256,
        n_layers: int = 3,
        dropout: float = 0.0,
        nonlin: str = "relu",
    ) -> None:
        super().__init__()
        act = {"relu": nn.ReLU, "silu": nn.SiLU, "leaky_relu": nn.LeakyReLU}[nonlin]
        layers: List[nn.Module] = []
        cur = n_in
        for _ in range(n_layers):
            layers.append(nn.Linear(cur, n_hidden))
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur = n_hidden
        layers.append(nn.Linear(cur, n_out))
        self.model = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x.float())


class _DiffusionModel(nn.Module):
    def __init__(self, dim_in: int, dim_emb: int = 128, n_hidden: int = 256, n_layers: int = 3) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_emb)
        self.time_emb = _TimestepEmbedding(dim_emb)
        self.model = _MLP(n_in=dim_emb, n_out=dim_in, n_hidden=n_hidden, n_layers=n_layers)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        emb = self.time_emb(t)
        h = self.proj(x.float()) + emb
        return self.model(h)


# ---------------------------------------------------------------------------
# core diffusion (port of GaussianMultinomialDiffusion, no-conditional path)
# ---------------------------------------------------------------------------

class _GaussianMultinomialDiffusion(nn.Module):
    def __init__(
        self,
        num_numerical: int,
        cat_classes: List[int],
        num_timesteps: int = 1000,
        scheduler: str = "cosine",
        gaussian_loss_type: str = "mse",
        parametrization: str = "x0",
        dim_emb: int = 128,
        model_params: Optional[dict] = None,
    ) -> None:
        super().__init__()
        if gaussian_loss_type not in ("mse", "kl"):
            raise ValueError(f"unknown gaussian_loss_type {gaussian_loss_type!r}")
        if parametrization not in ("x0", "direct"):
            raise ValueError(f"unknown parametrization {parametrization!r}")

        if not cat_classes:
            cat_classes = [0]
        self.num_numerics = num_numerical
        self.num_classes = np.asarray(cat_classes)
        num_classes_expanded = torch.from_numpy(
            np.concatenate(
                [np.repeat(k, k) for k in self.num_classes], dtype=np.float32
            )
            if self.num_classes[0] != 0
            else np.zeros(0, dtype=np.float32)
        )
        self.register_buffer("num_classes_expanded", num_classes_expanded)
        self.dim_input = self.num_numerics + int(self.num_classes.sum())

        self.slices_for_classes: List[np.ndarray] = []
        if self.num_classes[0] != 0:
            offsets = np.cumsum(self.num_classes)
            self.slices_for_classes.append(np.arange(self.num_classes[0]))
            for i in range(1, len(offsets)):
                self.slices_for_classes.append(np.arange(offsets[i - 1], offsets[i]))
            offsets_t = torch.from_numpy(np.append([0], offsets)).long()
        else:
            offsets_t = torch.zeros(1, dtype=torch.long)
        self.register_buffer("offsets", offsets_t)

        mp = dict(n_hidden=256, n_layers=3)
        if model_params:
            mp.update(model_params)
        self.denoise_fn = _DiffusionModel(
            dim_in=self.dim_input, dim_emb=dim_emb, **mp
        )

        self.gaussian_loss_type = gaussian_loss_type
        self.parametrization = parametrization
        self.num_timesteps = num_timesteps

        alphas = 1.0 - _get_beta_schedule(scheduler, num_timesteps)
        alphas = torch.tensor(alphas.astype("float64"))
        betas = 1.0 - alphas
        log_alpha = np.log(alphas)
        log_cumprod_alpha = np.cumsum(log_alpha)
        log_1_min_alpha = _log_1_min_a(log_alpha)
        log_1_min_cumprod_alpha = _log_1_min_a(log_cumprod_alpha)
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.tensor(np.append(1.0, alphas_cumprod[:-1]))
        sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)
        sqrt_recip_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod - 1)

        pv = (betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)).float()
        plvc = torch.from_numpy(
            np.log(np.append(pv[1].cpu().numpy(), pv[1:].cpu().numpy()))
        ).float()
        pmc1 = (betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)).float()
        pmc2 = (
            (1.0 - alphas_cumprod_prev) * np.sqrt(alphas.numpy()) / (1.0 - alphas_cumprod)
        ).float()

        # Register all schedule tensors as buffers so `.to(device)` on the
        # model moves the complete state — important for CUDA.
        self.register_buffer("posterior_variance", pv)
        self.register_buffer("posterior_log_variance_clipped", plvc)
        self.register_buffer("posterior_mean_coef1", pmc1)
        self.register_buffer("posterior_mean_coef2", pmc2)
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("log_alpha", log_alpha.float())
        self.register_buffer("log_1_min_alpha", log_1_min_alpha.float())
        self.register_buffer("log_1_min_cumprod_alpha", log_1_min_cumprod_alpha.float())
        self.register_buffer("log_cumprod_alpha", log_cumprod_alpha.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod.float())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod.float()
        )
        self.register_buffer("sqrt_recip_alphas_cumprod", sqrt_recip_alphas_cumprod.float())
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod", sqrt_recipm1_alphas_cumprod.float()
        )

    # Gaussian forward --------------------------------------------------
    def _gaussian_q_sample(self, x_start: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        return (
            _perm_and_expand(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _perm_and_expand(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )

    def _gaussian_q_posterior_mean(self, x_start: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        return (
            _perm_and_expand(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _perm_and_expand(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )

    def _predict_xstart_from_eps(self, x_t: Tensor, t: Tensor, eps: Tensor) -> Tensor:
        return (
            _perm_and_expand(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _perm_and_expand(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _gaussian_p_sample(self, model_out: Tensor, x: Tensor, t: Tensor) -> Tensor:
        # synthcity uses eps-parametrization for the gaussian part
        pred_xstart = self._predict_xstart_from_eps(x, t, model_out)
        mean = self._gaussian_q_posterior_mean(pred_xstart, x, t)

        model_variance = torch.cat(
            [self.posterior_variance[1].unsqueeze(0), (1.0 - self.alphas)[1:]], dim=0
        )
        model_log_variance = torch.log(model_variance)
        log_var = _perm_and_expand(model_log_variance, t, x.shape)

        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        return mean + nonzero_mask * torch.exp(0.5 * log_var) * noise

    # Multinomial forward -----------------------------------------------
    def _q_pred_one_timestep(self, log_x_t: Tensor, t: Tensor) -> Tensor:
        log_alpha_t = _perm_and_expand(self.log_alpha, t, log_x_t.shape)
        log_1_min_alpha_t = _perm_and_expand(self.log_1_min_alpha, t, log_x_t.shape)
        return _log_add_exp(
            log_x_t + log_alpha_t,
            log_1_min_alpha_t - torch.log(self.num_classes_expanded),
        )

    def _q_pred(self, log_x_start: Tensor, t: Tensor) -> Tensor:
        log_cumprod_alpha_t = _perm_and_expand(
            self.log_cumprod_alpha, t, log_x_start.shape
        )
        log_1_min_cumprod = _perm_and_expand(
            self.log_1_min_cumprod_alpha, t, log_x_start.shape
        )
        return _log_add_exp(
            log_x_start + log_cumprod_alpha_t,
            log_1_min_cumprod - torch.log(self.num_classes_expanded),
        )

    def _predict_start(self, model_out: Tensor, log_x_t: Tensor) -> Tensor:
        log_pred = torch.empty_like(model_out)
        for ix in self.slices_for_classes:
            log_pred[:, ix] = F.log_softmax(model_out[:, ix], dim=1)
        return log_pred

    def _q_posterior(self, log_x_start: Tensor, log_x_t: Tensor, t: Tensor) -> Tensor:
        tm1 = (t - 1).clamp(min=0)
        log_EV_qxtmin_x0 = self._q_pred(log_x_start, tm1)
        num_axes = (1,) * (len(log_x_start.size()) - 1)
        t_broadcast = t.to(log_x_start.device).view(-1, *num_axes) * torch.ones_like(
            log_x_start
        )
        log_EV_qxtmin_x0 = torch.where(
            t_broadcast == 0, log_x_start, log_EV_qxtmin_x0.float()
        )
        unnormed = log_EV_qxtmin_x0 + self._q_pred_one_timestep(log_x_t, t)
        return unnormed - _sliced_logsumexp(unnormed, self.offsets)

    def _p_pred(self, model_out: Tensor, log_x: Tensor, t: Tensor) -> Tensor:
        if self.parametrization == "x0":
            log_x_recon = self._predict_start(model_out, log_x)
            return self._q_posterior(log_x_recon, log_x, t)
        return self._predict_start(model_out, log_x)

    def _log_sample_categorical(self, logits: Tensor) -> Tensor:
        full: List[Tensor] = []
        for i in range(len(self.num_classes)):
            one_logit = logits[:, self.slices_for_classes[i]]
            gumbel = -torch.log(-torch.log(torch.rand_like(one_logit) + 1e-30) + 1e-30)
            full.append((gumbel + one_logit).argmax(dim=1).unsqueeze(1))
        sample = torch.cat(full, dim=1)
        return _index_to_log_onehot(sample, self.num_classes)

    def _q_sample(self, log_x_start: Tensor, t: Tensor) -> Tensor:
        return self._log_sample_categorical(self._q_pred(log_x_start, t))

    def _kl(self, log_a: Tensor, log_b: Tensor) -> Tensor:
        return (log_a.exp() * (log_a - log_b)).sum(dim=1)

    def _kl_prior(self, log_x_start: Tensor) -> Tensor:
        b = log_x_start.size(0)
        ones = torch.ones(b, device=log_x_start.device).long()
        log_qxT_prob = self._q_pred(log_x_start, t=(self.num_timesteps - 1) * ones)
        log_half_prob = -torch.log(
            self.num_classes_expanded * torch.ones_like(log_qxT_prob)
        )
        return _sum_except_batch(self._kl(log_qxT_prob, log_half_prob))

    def _compute_Lt(
        self, model_out: Tensor, log_x_start: Tensor, log_x_t: Tensor, t: Tensor
    ) -> Tensor:
        log_true = self._q_posterior(log_x_start, log_x_t, t)
        log_model = self._p_pred(model_out, log_x_t, t)
        kl = _sum_except_batch(self._kl(log_true, log_model))
        decoder_nll = _sum_except_batch(-_log_categorical(log_x_start, log_model))
        mask = (t == 0).float()
        return mask * decoder_nll + (1.0 - mask) * kl

    def _sample_time(self, b: int, device: torch.device) -> Tuple[Tensor, Tensor]:
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        pt = torch.ones_like(t).float() / self.num_timesteps
        return t, pt

    # Mixed loss + sample -----------------------------------------------
    def mixed_loss(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        b = x.shape[0]
        device = x.device
        t, pt = self._sample_time(b, device)

        x_num = x[:, : self.num_numerics]
        x_cat = x[:, self.num_numerics :]

        x_num_t = x_num
        log_x_cat_t = x_cat
        noise = torch.zeros_like(x_num)
        if x_num.shape[1] > 0:
            noise = torch.randn_like(x_num)
            x_num_t = self._gaussian_q_sample(x_num, t, noise)
        log_x_cat = None
        if x_cat.shape[1] > 0:
            log_x_cat = _index_to_log_onehot(x_cat.long(), self.num_classes)
            log_x_cat_t = self._q_sample(log_x_cat, t)

        x_in = torch.cat([x_num_t, log_x_cat_t], dim=1).float()
        model_out = self.denoise_fn(x_in, t)
        model_out_num = model_out[:, : self.num_numerics]
        model_out_cat = model_out[:, self.num_numerics :]

        loss_multi = torch.zeros(1, device=device).float()
        loss_gauss = torch.zeros(1, device=device).float()

        if x_cat.shape[1] > 0:
            kl_t = self._compute_Lt(model_out_cat, log_x_cat, log_x_cat_t, t)
            vb = kl_t / pt + self._kl_prior(log_x_cat)
            loss_multi = (vb / len(self.num_classes)).mean().reshape(1)

        if x_num.shape[1] > 0:
            loss_gauss = _mean_flat((noise - model_out_num) ** 2).mean().reshape(1)

        return loss_multi.squeeze(), loss_gauss.squeeze()

    @torch.no_grad()
    def sample(self, num_samples: int) -> Tensor:
        b = num_samples
        device = self.log_alpha.device
        z_norm = torch.randn(b, self.num_numerics, device=device)
        has_cat = self.num_classes[0] != 0
        log_z = torch.zeros(b, 0, device=device).float()
        if has_cat:
            uniform_logits = torch.zeros(b, len(self.num_classes_expanded), device=device)
            log_z = self._log_sample_categorical(uniform_logits)

        for i in reversed(range(self.num_timesteps)):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            x_in = torch.cat([z_norm, log_z], dim=1).float()
            model_out = self.denoise_fn(x_in, t)
            model_out_num = model_out[:, : self.num_numerics]
            model_out_cat = model_out[:, self.num_numerics :]
            if self.num_numerics > 0:
                z_norm = self._gaussian_p_sample(model_out_num, z_norm, t)
            if has_cat:
                log_model = self._p_pred(model_out_cat, log_z, t)
                log_z = self._log_sample_categorical(log_model)

        z_cat = log_z
        if has_cat:
            z_ohe = torch.exp(log_z).round()
            z_cat = _ohe_to_categories(z_ohe, self.num_classes).float()
        return torch.cat([z_norm, z_cat], dim=1).cpu()


# ---------------------------------------------------------------------------
# run() entry point
# ---------------------------------------------------------------------------

def run(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    *,
    n_iter: Optional[int] = None,
    batch_size: Optional[int] = None,
    n_samples: Optional[int] = None,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    num_timesteps: int = 1000,
    gaussian_loss_type: str = "mse",
    scheduler: str = "cosine",
    dim_embed: int = 128,
    model_params: Optional[dict] = None,
    ema_decay: float = 0.999,
    device: str = "cuda",
    random_state: int = 0,
) -> pd.DataFrame:
    """Faithful port of synthcity's TabDDPM. Categorical columns are ordinal-
    coded (one column per cat, synthcity's `categorical_encoder='none'`);
    numerical columns go through a Gaussian quantile transformer.

    The returned DataFrame has the same column schema and row count as `df`.
    """
    if n_iter is None:
        n_iter = 1000  # plugin_ddpm default
    if batch_size is None:
        batch_size = 1024  # plugin_ddpm default
    if n_samples is None:
        n_samples = len(df)

    torch.manual_seed(random_state)
    np.random.seed(random_state)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    encoder = TabularEncoder(
        continuous_encoder="quantile",
        categorical_encoder="none",
        random_state=random_state,
    )
    # Synthcity reorders so that numericals come first and categoricals last
    # (tabular_ddpm/__init__.py lines 99-107).
    ordered_cols = list(num_cols) + list(cat_cols)
    encoder.fit(df[ordered_cols], num_cols=num_cols, cat_cols=cat_cols)
    X = encoder.transform(df[ordered_cols])

    cat_classes: List[int] = []
    for c in cat_cols:
        info = next(f for f in encoder.features if f.name == c)
        cat_classes.append(info.encoder.num_classes)

    diffusion = _GaussianMultinomialDiffusion(
        num_numerical=len(num_cols),
        cat_classes=cat_classes,
        num_timesteps=num_timesteps,
        scheduler=scheduler,
        gaussian_loss_type=gaussian_loss_type,
        dim_emb=dim_embed,
        model_params=model_params,
    ).to(dev)

    ema_model = deepcopy(diffusion.denoise_fn)
    for p in ema_model.parameters():
        p.detach_()

    optimizer = torch.optim.AdamW(
        diffusion.parameters(), lr=lr, weight_decay=weight_decay
    )

    use_cuda = dev.type == "cuda"
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=use_cuda,
    )

    for epoch in range(n_iter):
        # lr anneal as synthcity does (TabDDPM._anneal_lr).
        frac_done = epoch / max(n_iter, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * (1 - frac_done)
        for (batch,) in loader:
            batch = batch.to(dev, non_blocking=use_cuda)
            optimizer.zero_grad()
            loss_multi, loss_gauss = diffusion.mixed_loss(batch)
            loss = loss_multi + loss_gauss
            loss.backward()
            optimizer.step()
            # EMA.
            with torch.no_grad():
                for tp, sp in zip(
                    ema_model.parameters(), diffusion.denoise_fn.parameters()
                ):
                    tp.mul_(ema_decay).add_(sp.detach(), alpha=1 - ema_decay)

    # Sample. Synthcity (TabDDPM.generate) uses `self.diffusion` — the live
    # denoise_fn, not the EMA copy — so we do the same. ema_model is kept
    # for training-side EMA only.
    del ema_model
    with torch.no_grad():
        diffusion.eval()
        samples = []
        remaining = n_samples
        while remaining > 0:
            b = min(batch_size, remaining)
            samples.append(diffusion.sample(b))
            remaining -= b
        out_arr = torch.cat(samples, dim=0).numpy()

    gen_df = encoder.inverse_transform(out_arr)
    return gen_df[list(df.columns)]
