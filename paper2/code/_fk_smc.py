"""Feynman-Kac SMC sampler over an MDLM reverse process.

Delegates particle-pool bookkeeping (resampling, ESS, product-of-potentials
correction) to upstream `FKD` from
[`zacharyhorvitz/Fk-Diffusion-Steering/discrete_diffusion/fkd_class.py`][singhal2025feynmankac]
(vendored at `paper2/code/third_party/Fk-Diffusion-Steering/`). Our
contribution is the per-step proposal: a batched MDLM `_ddpm_update`
applied to all M particles in one forward pass.

Why not reuse upstream `FKDiffusion._sample`: that wrapper is bound to
upstream MDLM's Hydra config (`config.fk_steering.*`, `config.tokenizer`,
text-style `r_fn`). Our MDLM is config-free, runs on integer streams, and
the reward is structured EHR-specific. The cleanest seam is at the `FKD`
class -- it's pure-torch and doesn't know about the model.

plan4 §P1c: the reward target can be the argmax x0 prediction (default, free
side product of the proposal) or a *sampled* draw from p(x0 | xt)
(`reward_on="sample"`), which keeps the early-step reward from collapsing onto
a single deterministic argmax. Only the reward target changes; the carried
state is always the proposed `x_next`.

ESS / log-Z diagnostics get emitted to `fk_diag.json` per plan §3 + Wk-4.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from _mdlm import MDLM, _sample_categorical

# Vendored upstream -- see plan §10 / Wk-3.
_FKD_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "third_party",
    "Fk-Diffusion-Steering",
    "discrete_diffusion",
)
if _FKD_PATH not in sys.path:
    sys.path.insert(0, _FKD_PATH)
import fkd_class as _fkd_mod  # noqa: E402
from fkd_class import FKD, PotentialType  # noqa: E402


# ---------------------------------------------------------------------------
# Systematic (low-variance) resampling -- plan4 v3 diversity fix
# ---------------------------------------------------------------------------
#
# FKD resamples with `torch.multinomial(w, M, replacement=True)`, whose high
# variance can draw one particle many times -> particle-pool collapse. On the
# coverage-bound rare-strata prevalence metric, that collapse is the dominant
# cost (bot-pct Jaccard tracks uniq-patient fraction almost monotonically).
# Systematic resampling draws ONE uniform u~U[0,1/M) and takes the M ordered
# points u + i/M against the weight CDF, so particle i is selected exactly
# floor(M*w_i) or ceil(M*w_i) times -- same expectation as multinomial, far
# lower variance, far more distinct survivors at equal steering strength. It is
# the textbook SMC resampler. We inject it by briefly swapping `torch.multinomial`
# for this drop-in ONLY around `FKD.resample`, leaving the vendored fkd_class.py
# byte-identical to upstream (its `torch.multinomial(...)` call resolves to this).
def _systematic_multinomial(input, num_samples, replacement=True, *, generator=None, out=None):
    w = input / input.sum().clamp_min(1e-12)
    M = int(num_samples)
    u = torch.rand((), device=input.device, generator=generator)
    pts = (u + torch.arange(M, device=input.device, dtype=w.dtype)) / M
    cdf = torch.cumsum(w, dim=0)
    return torch.searchsorted(cdf, pts).clamp_(max=input.numel() - 1)


def _resample_indices(w: Tensor, M: int, *, scheme: str = "systematic", generator=None) -> Tensor:
    """Resample-index draw used by the guided-proposal sampler (`fk_guided_sample`).

    Unlike the FKD path -- which resamples internally and never surfaces the
    permutation -- FK-G needs the indices so it can carry the per-particle
    SMC bookkeeping (the running-reward anchor) with the survivors. Returns M
    indices into the weight vector `w` (>=0, need not be normalized).
    'systematic' is the low-variance resampler (one uniform u, ordered points
    u+i/M against the CDF); 'multinomial' is the FKD-default high-variance draw.
    """
    if scheme == "systematic":
        return _systematic_multinomial(w, M, generator=generator)
    return torch.multinomial(w, num_samples=M, replacement=True, generator=generator)


# ---------------------------------------------------------------------------
# Guidance-twisted proposal: per-step importance correction (plan4 §9 FK-G)
# ---------------------------------------------------------------------------
#
# FK-G proposes x_{t-1} from the guidance-tilted reverse kernel
#   q(x_{t-1}|x_t) ∝ p_θ(x_{t-1}|x_t) · exp(b(x_{t-1})),
# the per-token logit bias b = γ·log(π*/π̂) added to the SUBS x0 posterior on
# masked positions (Menon 2021 / Ho 2022, cf. `_logit_guidance.py`). To keep the
# Feynman-Kac sampler asymptotically EXACT for the reward-tilted target
# π*(x0) ∝ p_θ(x0)·exp(λR(x0)) (not the biased guided model), each step carries
# the importance correction log[ p_θ(x_{t-1}|x_t) / q(x_{t-1}|x_t) ].
#
# The absorbing reverse kernel factorizes over positions. At a masked position
# the move-chance factors (move_t - move_s) and the staying-masked mass move_s
# are IDENTICAL under p_θ and q (the bias only reshapes the x0 posterior, never
# the noise schedule), so they cancel in the ratio. What survives, per masked
# position where a real token v was drawn, is
#   log p_θ/q = log p_x0(v) - log p_x0_guided(v)
#             = log p_x0(v) - [log p_x0(v) + b_v - logZ] = logZ - b_v,
# with logZ = logsumexp_v(log p_x0 + b) the per-position tilt partition. A
# position that (re)drew the mask token, or was already unmasked, contributes 0
# (both kernels agree deterministically there). Summed over positions -> (M,).
def _twist_iscorr(
    log_p_x0: Tensor,
    twist_bias: Tensor,
    x_candidate: Tensor,
    still_masked: Tensor,
    mask_idx: int,
) -> Tensor:
    """Per-particle log[p_θ(x_{t-1}|x_t)/q(x_{t-1}|x_t)] for a guidance-twisted
    proposal. Pure (model-free) so the IS-correction identity can be unit-tested.

    Args:
        log_p_x0: (M, L, V) model SUBS log-posterior log p_θ(x0|xt).
        twist_bias: (V,) additive logit bias b (the γ·log(π*/π̂) twist).
        x_candidate: (M, L) tokens drawn from the guided kernel.
        still_masked: (M, L) bool -- positions eligible to draw this step.
        mask_idx: the absorbing mask token id.
    Returns (M,) summed log importance correction.
    """
    b = twist_bias.to(log_p_x0.device)
    logZ = torch.logsumexp(log_p_x0 + b, dim=-1)          # (M, L)
    bias_drawn = b[x_candidate]                            # (M, L)
    drew_real = still_masked & (x_candidate != mask_idx)   # (M, L)
    pos = torch.where(drew_real, logZ - bias_drawn, torch.zeros_like(logZ))
    return pos.sum(dim=-1)


# ---------------------------------------------------------------------------
# Batched MDLM reverse step (M particles in one pass)
# ---------------------------------------------------------------------------
#
# Mirrors `MDLM.sample`'s inner loop without the cache (we drop caching to
# keep the FK proposal honest -- the cache invalidates on any change to x,
# which always happens between resamples). Single forward pass per step,
# shape (M, L).


@torch.no_grad()
def _mdlm_propose_step(
    mdlm: MDLM,
    x: Tensor,
    t_now: Tensor,
    t_next: Tensor,
    *,
    twist_bias: Optional[Tensor] = None,
    return_iscorr: bool = False,
):
    """One absorbing-state reverse step for a batch of M particles.

    Returns `(x_next, x0_pred, p_x0)`, or `(x_next, x0_pred, p_x0, iscorr)`
    when `return_iscorr=True`:
      * `x_next` -- (M, L) long, next-state tokens after this reverse step.
      * `x0_pred` -- (M, L) long, the argmax x0 prediction at the current x
        (always the *model* (untwisted) posterior, so the reward proxy isn't
        itself biased by the guidance twist).
      * `p_x0` -- (M, L, V) float, the posterior the proposal sampled from:
        the SUBS posterior p(x0 | xt) by default, or the guidance-tilted
        posterior when `twist_bias` is given (plan4 §9 FK-G). Used when the FK
        reward is scored on a sampled x0 (plan4 §P1c) instead of argmax.
      * `iscorr` -- (M,) log[p_θ(x_{t-1}|x_t)/q(x_{t-1}|x_t)] importance
        correction for the guided proposal (0 when `twist_bias` is None or 0).

    plan4 §9: `twist_bias` (a length-V additive logit bias, e.g. `_bias_vec`
    in `_logit_guidance.py`) tilts the x0 posterior on masked positions before
    forming q_xs, turning the proposal into the guidance-twisted reverse
    kernel. The untwisted path (twist_bias=None) is byte-identical to before.
    """
    sigma = mdlm.noise.total_noise(t_now)
    if sigma.dim() > 1:
        sigma = sigma.squeeze(-1)
    logits = mdlm.model(x, sigma)
    logits = mdlm._subs_parameterization(logits, x)  # log-probs of x0 | xt
    x0_pred = logits.argmax(dim=-1)  # model argmax (unbiased reward proxy)

    if twist_bias is not None:
        # Guidance-twisted proposal (FK-G): tilt the per-token x0 posterior on
        # masked positions and renormalize, then propose from the tilted kernel.
        tilted = logits + twist_bias.to(logits.device)          # (M, L, V)
        log_p_x0_guided = tilted - torch.logsumexp(tilted, dim=-1, keepdim=True)
        p_x0 = log_p_x0_guided.exp()
    else:
        p_x0 = logits.exp()

    move_t = (1.0 - torch.exp(-mdlm.noise.total_noise(t_now)))[:, None, None]
    move_s = (1.0 - torch.exp(-mdlm.noise.total_noise(t_next.clamp_min(0.0))))[:, None, None]
    q_xs = p_x0 * (move_t - move_s)
    q_xs[:, :, mdlm.mask_idx] = move_s[:, :, 0]
    x_candidate = _sample_categorical(q_xs)

    still_masked = x == mdlm.mask_idx
    x_next = torch.where(still_masked, x_candidate, x)
    if not return_iscorr:
        return x_next, x0_pred, p_x0

    if twist_bias is not None:
        iscorr = _twist_iscorr(logits, twist_bias, x_candidate, still_masked, mdlm.mask_idx)
    else:
        iscorr = torch.zeros(x.shape[0], device=x.device)
    return x_next, x0_pred, p_x0, iscorr


# ---------------------------------------------------------------------------
# FK SMC sampler
# ---------------------------------------------------------------------------


def fk_sample(
    mdlm: MDLM,
    *,
    length: int,
    n_particles: int,
    n_steps: int,
    reward_fn: Callable[[Tensor], Tensor],
    lmbda: float = 1.0,
    potential_type: str = "diff",
    resample_every: int = 10,
    adaptive_resampling: bool = True,
    resample_scheme: str = "multinomial",
    reward_on: str = "argmax",
    initial_x: Optional[Tensor] = None,
    device: Optional[torch.device] = None,
    eps: float = 1e-5,
    collect_diag: bool = True,
) -> Dict[str, Any]:
    """Twisted reverse process: M particles propagated through MDLM with
    periodic FK resampling driven by `reward_fn(x0_target)`.

    Args:
        mdlm: trained `_mdlm.MDLM` orchestrator (model + noise schedule).
        length: total token-stream length per particle (= artifacts.total_len).
        n_particles: SMC pool size M (plan §1.3 sweeps {16, 32, 64}).
        n_steps: number of reverse-process steps (plan default 64-100).
        reward_fn: callable (M, L) -> (M,) scalar reward per particle.
        lmbda: FK temperature beta (the twist is exp(lmbda * r)).
        potential_type: 'diff' | 'max' | 'add' | 'rt'. plan4 §P1c recommends
            'rt' (absolute potential) for population-aware rewards; the FKD
            'diff' default weights the step-to-step *change*, which is ~0 once
            the argmax x0 stabilises.
        resample_every: resample every N steps (plan §1.3: ~every 10 of 100).
        adaptive_resampling: only resample when ESS < M/2 (FKD's default).
        reward_on: 'argmax' scores the reward on the argmax x0 prediction
            (default); 'sample' scores it on a draw from p(x0 | xt) (plan4 §P1c).
        initial_x: optional (M, L) long seed tokens; None -> fully masked.
        device: explicit device override; else inferred from `mdlm.model`.
        eps: terminal time epsilon (matches upstream MDLM `_sample`).
        collect_diag: emit ESS / reward trace per resample step.

    Returns dict with 'samples' (M, L), 'rewards' (M,), 'diag' list[dict].
    """
    if reward_on not in ("argmax", "sample"):
        raise ValueError(f"reward_on must be 'argmax' or 'sample', got {reward_on!r}")
    if resample_scheme not in ("multinomial", "systematic"):
        raise ValueError(f"resample_scheme must be 'multinomial'|'systematic', got {resample_scheme!r}")
    if device is None:
        device = next(mdlm.model.parameters()).device
    mdlm.model.eval()

    if initial_x is None:
        x = torch.full((n_particles, length), mdlm.mask_idx, dtype=torch.long, device=device)
    else:
        x = initial_x.to(device).long()
        if x.shape != (n_particles, length):
            raise ValueError(f"initial_x shape {tuple(x.shape)} != ({n_particles}, {length})")

    timesteps = torch.linspace(1.0, eps, n_steps + 1, device=device)

    fkd = FKD(
        potential_type=PotentialType(potential_type),
        lmbda=float(lmbda),
        num_particles=n_particles,
        adaptive_resampling=bool(adaptive_resampling),
        adaptive_resample_at_end=bool(adaptive_resampling),
        resample_frequency=max(1, int(resample_every)),
        resampling_t_start=-1,
        resampling_t_end=n_steps - 1,
        time_steps=n_steps,
        reward_fn=lambda x0_preds: reward_fn(x0_preds),
        device=device,
    )

    diag: List[Dict[str, float]] = []

    for i in range(n_steps):
        t_now = timesteps[i].expand(n_particles)
        t_next = timesteps[i + 1].expand(n_particles)
        x_next, x0_pred, p_x0 = _mdlm_propose_step(mdlm, x, t_now, t_next)

        # plan4 §P1c: score the FK reward on the argmax x0 (default) or on a
        # sampled draw from p(x0 | xt). The carried state is always x_next.
        if reward_on == "sample":
            x0_target = _sample_categorical(p_x0)
        else:
            x0_target = x0_pred

        # FKD returns latents unchanged off-resample-steps; on resample steps a
        # resampled copy. Either way the first slot is what we carry. When
        # resample_scheme='systematic', swap in the low-variance resampler for the
        # duration of this call only (the proposal step above never calls
        # torch.multinomial, so the swap is scoped to the resampling decision).
        if resample_scheme == "systematic":
            _orig_multinomial = torch.multinomial
            torch.multinomial = _systematic_multinomial
        try:
            x_resampled, _ = fkd.resample(
                sampling_idx=i, latents=x_next, x0_preds=x0_target
            )
        finally:
            if resample_scheme == "systematic":
                torch.multinomial = _orig_multinomial
        x = x_resampled if isinstance(x_resampled, Tensor) else x_next

        if collect_diag and (i in fkd.resampling_interval):
            r = fkd.population_rs.detach().cpu()
            w_norm = torch.exp(float(lmbda) * (r - r.max()))
            w_norm = w_norm / w_norm.sum().clamp_min(1e-12)
            ess = 1.0 / w_norm.pow(2).sum().clamp_min(1e-12)
            diag.append(
                {
                    "step": int(i),
                    "t": float(timesteps[i].item()),
                    "ess": float(ess.item()),
                    "mean_r": float(r.mean().item()),
                    "max_r": float(r.max().item()),
                    "min_r": float(r.min().item()),
                    "std_r": float(r.std().item()) if r.numel() > 1 else 0.0,
                }
            )

    # Noise removal at any positions still masked at the terminal step
    # (mirrors `MDLM.sample`'s tail block).
    if (x == mdlm.mask_idx).any():
        t = timesteps[-1].expand(n_particles)
        sigma = mdlm.noise.total_noise(t)
        if sigma.dim() > 1:
            sigma = sigma.squeeze(-1)
        logits = mdlm.model(x, sigma)
        logits = mdlm._subs_parameterization(logits, x)
        argmax_x = logits.argmax(dim=-1)
        x = torch.where(x == mdlm.mask_idx, argmax_x, x)

    final_r = reward_fn(x).detach().cpu()
    return {"samples": x, "rewards": final_r, "diag": diag}


# ---------------------------------------------------------------------------
# Guided-proposal (twisted) Feynman-Kac sampler -- plan4 §9 FK-G
# ---------------------------------------------------------------------------


def fk_guided_sample(
    mdlm: MDLM,
    *,
    length: int,
    n_particles: int,
    n_steps: int,
    reward_fn: Callable[[Tensor], Tensor],
    twist_bias: Tensor,
    lmbda: float = 1.0,
    temper: float = 1.0,
    resample_every: int = 1,
    adaptive_resampling: bool = True,
    resample_scheme: str = "systematic",
    reward_on: str = "argmax",
    initial_x: Optional[Tensor] = None,
    device: Optional[torch.device] = None,
    eps: float = 1e-5,
    collect_diag: bool = True,
) -> Dict[str, Any]:
    """Guided-proposal (twisted) Feynman-Kac SMC -- plan4 §9, the novel method.

    Targets the reward-tilted distribution
        π*(x0) ∝ p_θ(x0) · exp(λ · R(x0)),  R = reward_fn (e.g. negative
    prevalence gap), using the *guidance-twisted* reverse kernel as the SMC
    proposal and self-normalized importance weighting + resampling as the
    asymptotically-exact correction.

    Contrast with `fk_sample` (reweighting-only, untwisted proposal via FKD):
    that proposes from p_θ and pays for it with high-variance weights -> ESS
    collapses -> particles duplicate -> diversity (and the coverage-bound
    rare-strata metric) tanks (the plan4 v3 wall). Here the *proposal* already
    does the token-level, sub-1/M, no-collapse steering (guidance reaches
    prevalences << 1/M that reweighting cannot), so the FK weights stay
    near-uniform: resampling rarely fires, diversity is preserved, and the
    residual weights remove guidance's bias.

    The per-step incremental log-weight is the FK potential set to the
    importance correction "target increment ÷ proposal increment":
        log w_t = λ·(R_t - R_{t-1})              # running-reward telescoping
                + log[ p_θ(x_{t-1}|x_t) / q(x_{t-1}|x_t) ]   # de-bias the twist
    accumulated since the last resample (sequential importance resampling).
    The reward differences telescope to the terminal reward λ·R(x0) and the
    IS terms to the full path-measure ratio, so the marginal targets π* exactly
    as M->∞ for ANY (γ, λ) -- whereas pure guidance is biased by the
    twist-approximation error. The running-reward anchor R_{t-1} is carried
    with the survivors across resamples; weights reset to uniform.

    Limits (sanity, plan4 §9.3): γ→0 (twist_bias==0) makes the proposal
    untwisted and the IS correction vanish -> reweighting-only FK; never
    resampling (or M=1) -> pure (biased) guidance.

    **`temper` ∈ [0, 1] -- the bias-variance bridge (plan4 §9.5).** The
    resampling decision and draw use the *power-tempered* weights
    exp(temper · log_w) (cf. annealed / power-posterior SMC). This is a single
    knob between the two endpoints discovered in §7-v4:
      * temper=1.0 (default) -> the exact FK-G correction: consistent for π*,
        but on a coverage-bound metric the IS variance forces resampling that
        collapses particle diversity.
      * temper=0.0 -> weights are flat -> ESS=M -> resampling NEVER fires ->
        no correction is realized -> the run is exactly the (biased) guided
        proposal `guided_sample`.
      * 0<temper<1 -> a partial correction: flatter weights fire less, so the
        marginal is biased toward the guided proposal (bias→0 as temper→1) but
        diversity is preserved. Sweeping `temper` traces the whole
        consistency↔coverage frontier; the right operating point depends on
        whether the downstream objective is coverage- or calibration-bound.

    Args mirror `fk_sample`; `twist_bias` is the (V,) additive logit bias
    b = γ·log(π*/π̂) on the code tokens (build via `_logit_guidance._bias_vec`).
    `resample_every` defaults to 1 (ESS-checked every step) -- with adaptive
    resampling that is the diversity-preserving config (it only fires when
    ESS < M/2). Returns dict with 'samples' (M, L), 'rewards' (M,), 'diag'
    list[dict], 'log_Z' (the SMC log normalizing-constant estimate under the
    *tempered* weights -- a within-`temper` consistency diagnostic; equals the
    true log-evidence estimator only at temper=1), and 'log_w' (final
    untempered unnormalized log-weights).
    """
    if not (0.0 <= float(temper) <= 1.0):
        raise ValueError(f"temper must be in [0, 1], got {temper!r}")
    if reward_on not in ("argmax", "sample"):
        raise ValueError(f"reward_on must be 'argmax' or 'sample', got {reward_on!r}")
    if resample_scheme not in ("multinomial", "systematic"):
        raise ValueError(f"resample_scheme must be 'multinomial'|'systematic', got {resample_scheme!r}")
    if device is None:
        device = next(mdlm.model.parameters()).device
    mdlm.model.eval()
    M = int(n_particles)

    if initial_x is None:
        x = torch.full((M, length), mdlm.mask_idx, dtype=torch.long, device=device)
    else:
        x = initial_x.to(device).long()
        if x.shape != (M, length):
            raise ValueError(f"initial_x shape {tuple(x.shape)} != ({M}, {length})")

    bias = twist_bias.to(device)
    timesteps = torch.linspace(1.0, eps, n_steps + 1, device=device)

    # Steps at which to make an ESS / resampling decision. Always include the
    # last step (close out the path). resample_every<=1 -> every step.
    rho = max(1, int(resample_every))
    resample_steps = set(range(0, n_steps, rho))
    resample_steps.add(n_steps - 1)

    # SIR state. log_w: log unnormalized incremental weight since last resample.
    # R_prev: running reward at the previous step (the diff-potential anchor),
    # initialized at the reward of the (empty-bag) initial state -- constant
    # across particles, so it cancels in the first normalization.
    log_w = torch.zeros(M, device=device)
    R_prev = reward_fn(x).detach().to(device)
    log_Z = 0.0  # SMC normalizing-constant estimate: sum of log mean-weight per leg
    diag: List[Dict[str, float]] = []

    for i in range(n_steps):
        t_now = timesteps[i].expand(M)
        t_next = timesteps[i + 1].expand(M)
        x_next, x0_pred, p_x0, iscorr = _mdlm_propose_step(
            mdlm, x, t_now, t_next, twist_bias=bias, return_iscorr=True
        )
        # Running-reward proxy: argmax x0 (default) or a draw from the proposal
        # posterior (plan4 §P1c). The carried state is always x_next.
        x0_target = _sample_categorical(p_x0) if reward_on == "sample" else x0_pred
        R_now = reward_fn(x0_target).detach().to(device)

        # FK potential = target increment ÷ proposal increment (not double
        # counted): λ·ΔR telescopes the reward, iscorr de-biases the twist.
        log_w = log_w + float(lmbda) * (R_now - R_prev) + iscorr
        R_prev = R_now
        x = x_next

        if i in resample_steps:
            # Power-tempered weights drive the resampling decision (bias-variance
            # bridge): temper=1 -> exact FK-G; temper=0 -> flat weights -> ESS=M
            # -> never fires -> pure guided proposal. log_w itself stays
            # untempered so the de-biasing telescoping is unchanged.
            eff = float(temper) * log_w
            shift = eff - eff.max()
            w = shift.exp()
            w_sum = w.sum().clamp_min(1e-12)
            w_norm = w / w_sum
            ess = 1.0 / w_norm.pow(2).sum().clamp_min(1e-12)
            fired = (not adaptive_resampling) or (float(ess) < 0.5 * M)
            if fired and M > 1:
                # Close out this SMC leg's normalizing-constant contribution
                # before resetting weights (adaptive-SMC log-Z under the tempered
                # weights -- the true evidence estimator only at temper=1).
                log_Z += float(torch.logsumexp(eff, dim=0).item() - math.log(M))
                idx = _resample_indices(w_norm, M, scheme=resample_scheme)
                x = x[idx]
                R_prev = R_prev[idx]
                log_w = torch.zeros(M, device=device)
            if collect_diag:
                diag.append(
                    {
                        "step": int(i),
                        "t": float(timesteps[i].item()),
                        "ess": float(ess.item()),
                        "fired": bool(fired and M > 1),
                        "log_w_std": float(log_w.std().item()) if log_w.numel() > 1 else 0.0,
                        "iscorr_mean": float(iscorr.mean().item()),
                        "iscorr_std": float(iscorr.std().item()) if iscorr.numel() > 1 else 0.0,
                        "log_Z": float(log_Z),
                    }
                )

    # Close out the final (unresampled) leg into the normalizing constant
    # (tempered, matching the resampling weights).
    log_Z += float(torch.logsumexp(float(temper) * log_w, dim=0).item() - math.log(M))

    # Noise removal at any positions still masked at the terminal step
    # (mirrors `MDLM.sample` / `fk_sample`). Done under the model (untwisted)
    # posterior -- it is a deterministic argmax cleanup, not a proposal draw.
    if (x == mdlm.mask_idx).any():
        t = timesteps[-1].expand(M)
        sigma = mdlm.noise.total_noise(t)
        if sigma.dim() > 1:
            sigma = sigma.squeeze(-1)
        logits = mdlm.model(x, sigma)
        logits = mdlm._subs_parameterization(logits, x)
        argmax_x = logits.argmax(dim=-1)
        x = torch.where(x == mdlm.mask_idx, argmax_x, x)

    final_r = reward_fn(x).detach().cpu()
    return {
        "samples": x,
        "rewards": final_r,
        "diag": diag,
        "log_Z": float(log_Z),
        "log_w": log_w.detach().cpu(),
    }
