"""Token-level logit-adjustment guidance for MDLM-EHR (plan4 v3, "method B").

The FK re-analysis showed inference-time SMC resampling cannot match a population
prevalence whose per-code targets sit below 1/M without collapsing particle
diversity (steering = resampling = patient duplication). Logit-adjustment
guidance sidesteps both walls: it nudges the *per-position* emission distribution
of the denoiser, so every patient is generated independently (uniqPt stays ~1) and
the nudge is a continuous probability shift (can reach sub-1/M targets).

At each reverse step the SUBS posterior log p_theta(x0 | xt) over the V-token vocab
gets a per-code bias added on the MASKED positions only (unmasked deltas are
preserved), then renormalized:

    logit'(c) = logit(c) + gamma * clamp(log(pi_star(c) / pi_hat(c)), -C, C)

This is Menon et al. 2021 "logit adjustment" / classifier-free-style guidance
(Ho & Salimans 2022) applied per token to match a target marginal; cf. Ceritli
et al. 2024 guided discrete diffusion for EHR. pi_hat is the model's own code
prevalence -- a fixed calibration estimate (`pi_hat_source="calib"`) or a running
EMA over finalized guided batches (`"ema"`, self-correcting like the FK reward).

This module is the *capability target* the FK improvements (twisted/guided-
proposal FK, plan4 §9) must match while retaining FK's unbiasedness.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor

from _mdlm import MDLM, _sample_categorical


def build_log_ratio(pi_star: np.ndarray, pi_hat: np.ndarray, clamp: float = 4.0) -> Tensor:
    """Per-code log(pi_star/pi_hat), clamped to [-clamp, clamp]. Codes with
    pi_star==0 (cannot occur in real data) are driven to -clamp (suppress)."""
    ps = np.asarray(pi_star, dtype=np.float64)
    ph = np.asarray(pi_hat, dtype=np.float64)
    lr = np.log(np.clip(ps, 1e-12, None)) - np.log(np.clip(ph, 1e-12, None))
    lr = np.clip(lr, -clamp, clamp)
    lr[ps <= 0] = -clamp
    return torch.as_tensor(lr, dtype=torch.float32)


@torch.no_grad()
def _bias_vec(log_ratio: Tensor, gamma: float, multi_offset: int, n_multi: int, V: int, device) -> Tensor:
    """Length-V additive logit bias: gamma*log_ratio on the code-token block, 0 elsewhere."""
    b = torch.zeros(V, dtype=torch.float32, device=device)
    b[multi_offset:multi_offset + n_multi] = float(gamma) * log_ratio.to(device)
    return b


@torch.no_grad()
def guided_sample(
    mdlm: MDLM,
    batch_size: int,
    length: int,
    *,
    bias: Tensor,           # (V,) additive logit bias on code tokens
    n_steps: int = 128,
    eps: float = 1e-5,
    device=None,
    gen_temp: float = 1.0,
    gen_topk: int = 0,
) -> Tensor:
    """MDLM ancestral sampler with a fixed per-token logit bias added to the SUBS
    posterior on masked positions. Mirrors `MDLM.sample` (no cache, since the
    biased posterior is recomputed every step). Returns (batch_size, length) long.

    `gen_temp`<1 and/or `gen_topk`>0 turn the FROZEN decoder into an UNDER-emitter
    (the truncated / low-temperature mode-collapse regime of AR/softmax sampling,
    Holtzman et al. 2020 — the *opposite* of wk5's over-emission). They model the
    sampler the controller must correct, NOT the controller: temperature is applied
    to the model's SUBS log-probs and the controller `bias` is added PRE-truncation,
    so a positive bias can rescue an under-emitted code back above the top-k cut —
    except where the model's logit is so low that +C cannot reach the cut, which is
    the support floor (plan5 A3, the up-direction analog of the π*=0 wall)."""
    if device is None:
        device = next(mdlm.model.parameters()).device
    mdlm.model.eval()
    x = torch.full((batch_size, length), mdlm.mask_idx, dtype=torch.long, device=device)
    timesteps = torch.linspace(1.0, eps, n_steps + 1, device=device)
    dt = (1.0 - eps) / n_steps
    bias = bias.to(device)

    def biased_logp(xt, sigma):
        logits = mdlm.model(xt, sigma)
        logits = mdlm._subs_parameterization(logits, xt)  # (B,L,V) log-probs, unmasked = deltas
        masked = xt == mdlm.mask_idx
        if masked.any():
            gl = logits[masked]
            if gen_temp != 1.0:
                gl = gl / float(gen_temp)             # frozen-decoder temperature (<1 ⇒ under-emit)
            gl = gl + bias[None, :]                    # controller bias, added PRE-cut
            if gen_topk and gen_topk < gl.shape[-1]:
                kth = torch.topk(gl, int(gen_topk), dim=-1).values[:, -1, None]
                gl = gl.masked_fill(gl < kth, float("-inf"))
            gl = gl - torch.logsumexp(gl, dim=-1, keepdim=True)
            logits = logits.clone()
            logits[masked] = gl
        return logits

    for i in range(n_steps):
        t = timesteps[i].expand(batch_size)
        sigma = mdlm.noise.total_noise(t)
        if sigma.dim() > 1:
            sigma = sigma.squeeze(-1)
        p_x0 = biased_logp(x, sigma).exp()
        move_t = t[:, None, None]
        move_s = (t - dt).clamp_min(0.0)[:, None, None]
        q_xs = p_x0 * (move_t - move_s)
        q_xs[:, :, mdlm.mask_idx] = move_s[:, :, 0]
        x_new = _sample_categorical(q_xs)
        x = torch.where(x == mdlm.mask_idx, x_new, x)

    if (x == mdlm.mask_idx).any():
        t = timesteps[-1].expand(batch_size)
        sigma = mdlm.noise.total_noise(t)
        if sigma.dim() > 1:
            sigma = sigma.squeeze(-1)
        argmax_x = biased_logp(x, sigma).argmax(dim=-1)
        x = torch.where(x == mdlm.mask_idx, argmax_x, x)
    return x


@torch.no_grad()
def run_rm_calibration(
    measure_pi_hat,
    pi_star,
    *,
    n_codes: int,
    n_rounds: int = 5,
    eta: float = 0.7,
    step_schedule: str = "fixed",
    clamp: float = 4.0,
    tail_mask=None,
    init_bias=None,
    pi_floor: Optional[float] = None,
    device=None,
    collect: bool = True,
):
    """Model-AGNOSTIC Robbins–Monro controller in per-code logit-bias space
    (plan4 §6 / §9.6). This is the controller `calibrate_bias` runs for MDLM,
    factored out so a SECOND generator (W7: HALO, an autoregressive bit-vector
    EHR transformer) drives the IDENTICAL update through its own sampler — the
    contribution is the closed loop, not the architecture it wraps.

        b_{k+1}[c] = clamp( b_k[c] + η·(log π*[c] − log π̂_k[c]), −C, C ),

    where π̂_k is supplied by `measure_pi_hat(b_codes, round_k) -> (n_codes,)`:
    a closure that assembles the model's full bias from the per-code vector
    `b_codes`, generates a fresh batch under it, and returns the realized
    patient-level prevalence. All the model-specific work (which sampler, which
    decode) lives in that closure; everything here — the fixed point π̂=π*, the
    log-residual step, the clamp, the π*=0 pinning, the per-round trace — is the
    controller itself and is shared verbatim across generators.

    Returns `(b_codes, trace)`: the converged length-`n_codes` per-code bias and
    the per-round diagnostic list. The caller assembles `b_codes` into a full
    additive logit bias for its sampler."""
    if device is None:
        device = torch.device("cpu")
    if pi_floor is None:
        pi_floor = 1e-12  # guard for direct callers; run_*_calibration defaults to ½/n_cal
    ps = torch.as_tensor(pi_star, dtype=torch.float32, device=device).reshape(-1)
    if ps.shape[0] != n_codes:
        raise ValueError(f"pi_star length {ps.shape[0]} != n_codes {n_codes}")
    log_star = torch.log(ps.clamp_min(1e-12))
    cal_mask = (
        torch.as_tensor(tail_mask, device=device).bool()
        if tail_mask is not None
        else torch.ones(n_codes, dtype=torch.bool, device=device)
    )
    if init_bias is None:
        bc = torch.zeros(n_codes, device=device)
    else:
        bc = torch.as_tensor(init_bias, dtype=torch.float32, device=device).reshape(-1).clone()
    # π*=0 codes are unattainable targets -> pin to full suppression up front.
    zero_star = ps <= 0
    bc = torch.where(zero_star, torch.full_like(bc, -float(clamp)), bc)

    trace = []
    for k in range(int(n_rounds)):
        pi_hat = measure_pi_hat(bc, k).reshape(-1).to(device)
        if collect:
            d = (pi_hat - ps)
            trace.append({
                "round": int(k),
                "tail_L1": float(d[cal_mask].abs().sum().item()),
                "tail_bias_mean": float(d[cal_mask].abs().mean().item()),
                "full_L1": float(d.abs().sum().item()),
                "pi_hat_tail_mean": float(pi_hat[cal_mask].mean().item()),
                "pi_star_tail_mean": float(ps[cal_mask].mean().item()),
                "bias_abs_mean": float(bc[cal_mask].abs().mean().item()),
            })
        # Robbins–Monro step on the log-prevalence residual (only on calib codes).
        # step_schedule: "fixed" η (converges to a neighborhood) vs a decreasing
        # schedule satisfying Σηₖ=∞, Σηₖ²<∞ ("harmonic" ηₖ=η/(k+1); "sqrt" η/√(k+1))
        # for a genuine a.s.-type contraction (E6 convergence characterization).
        if step_schedule == "harmonic":
            eta_k = float(eta) / (k + 1)
        elif step_schedule == "sqrt":
            eta_k = float(eta) / ((k + 1) ** 0.5)
        else:
            eta_k = float(eta)
        if collect:
            trace[-1]["eta_k"] = eta_k
        resid = log_star - torch.log(pi_hat.clamp_min(pi_floor))
        bc = bc + torch.where(cal_mask, eta_k * resid, torch.zeros_like(resid))
        bc = bc.clamp(-float(clamp), float(clamp))
        bc = torch.where(zero_star, torch.full_like(bc, -float(clamp)), bc)

    return bc, trace


@torch.no_grad()
def run_cgm_calibration(
    measure_pi_hat,
    pi_star,
    *,
    n_codes: int,
    n_rounds: int = 12,
    eta: float = 5.0,
    lam: float = 0.0,
    clamp: float = 4.0,
    tail_mask=None,
    init_bias=None,
    pi_floor: Optional[float] = None,
    device=None,
    collect: bool = True,
):
    """B1 baseline: the CGM objective (Smith et al. 2025, arXiv:2510.10020,
    "Calibrating Generative Models to Distributional Constraints") run on the SAME
    per-code logit-bias actuator as `run_rm_calibration`, so the ONLY thing that
    changes is the update rule — a mechanism-isolating proxy. CGM is *defined* by
    fine-tuning the generator weights θ to minimize the CGM-relax loss

        L(θ) = ‖E_{p_θ}[h] − π*‖² + λ·KL(p_θ ‖ p_base);

    here we hold the actuator fixed at our additive bias `b` (so p_b is exactly an
    exponential tilt of the frozen sampler, no weight change) and descend the SAME
    objective in `b`:

        ∇_b ‖Π(b)−π*‖² = 2·diag(J(b))·(Π(b)−π*),   diag(J)_c = ∂Π_c/∂b_c ≈ π̂_c(1−π̂_c)

    (the diagonal logit-tilt sensitivity — the per-position Bernoulli derivative,
    reusing the measured π̂ with NO extra sampling; the conclusion is insensitive to
    this choice because the linear residual itself vanishes on the rare tail). The KL
    anchor of an additive tilt is ≈ quadratic in `b`, ∇≈λ·b. The step is

        b_{k+1} = clamp( b_k − η·(2·π̂_c(1−π̂_c)·(π̂_c−π*_c) + λ·b_k), −C, C ).

    The mechanism delta this exposes vs. `run_rm_calibration`: RM drives the LOG
    residual (log π*−log π̂), equal-weight per code in log-space — a natural diagonal
    preconditioner for a heavy-tailed marginal — whereas CGM-relax drives the SQUARED
    LINEAR residual, whose gradient is dominated by common codes (for a rare code both
    π̂_c−π*_c and π̂_c(1−π̂_c) are tiny), so no single η calibrates the rare tail
    without overshooting the head. This is labeled "CGM objective on our actuator,"
    NOT "CGM": faithful full CGM fine-tunes the weights (run_cgm_finetune, B1 Part 1b).
    Same signature contract as `run_rm_calibration`; returns `(b_codes, trace)`."""
    if device is None:
        device = torch.device("cpu")
    if pi_floor is None:
        pi_floor = 1e-12  # guard for direct callers; run_*_calibration defaults to ½/n_cal
    ps = torch.as_tensor(pi_star, dtype=torch.float32, device=device).reshape(-1)
    if ps.shape[0] != n_codes:
        raise ValueError(f"pi_star length {ps.shape[0]} != n_codes {n_codes}")
    cal_mask = (
        torch.as_tensor(tail_mask, device=device).bool()
        if tail_mask is not None
        else torch.ones(n_codes, dtype=torch.bool, device=device)
    )
    bc = (torch.zeros(n_codes, device=device) if init_bias is None
          else torch.as_tensor(init_bias, dtype=torch.float32, device=device).reshape(-1).clone())
    zero_star = ps <= 0
    bc = torch.where(zero_star, torch.full_like(bc, -float(clamp)), bc)

    trace = []
    for k in range(int(n_rounds)):
        pi_hat = measure_pi_hat(bc, k).reshape(-1).to(device)
        if collect:
            d = (pi_hat - ps)
            trace.append({
                "round": int(k),
                "tail_L1": float(d[cal_mask].abs().sum().item()),
                "tail_bias_mean": float(d[cal_mask].abs().mean().item()),
                "full_L1": float(d.abs().sum().item()),
                "sq_loss": float((d[cal_mask] ** 2).sum().item()),
                "pi_hat_tail_mean": float(pi_hat[cal_mask].mean().item()),
                "pi_star_tail_mean": float(ps[cal_mask].mean().item()),
                "bias_abs_mean": float(bc[cal_mask].abs().mean().item()),
                "eta_k": float(eta), "lam": float(lam),
            })
        # CGM-relax gradient on the squared LINEAR residual + KL(ridge) anchor.
        g = (pi_hat * (1.0 - pi_hat)).clamp_min(1e-8)          # diag ∂Π/∂b ≈ π̂(1−π̂)
        grad = 2.0 * g * (pi_hat - ps) + float(lam) * bc       # ∇_b L
        bc = bc - torch.where(cal_mask, float(eta) * grad, torch.zeros_like(grad))
        bc = bc.clamp(-float(clamp), float(clamp))
        bc = torch.where(zero_star, torch.full_like(bc, -float(clamp)), bc)

    return bc, trace


@torch.no_grad()
def calibrate_bias(
    mdlm,
    pi_star,
    *,
    multi_offset: int,
    n_multi: int,
    V: int,
    length: int,
    n_steps: int = 128,
    n_cal: int = 2000,
    n_rounds: int = 5,
    eta: float = 0.7,
    step_schedule: str = "fixed",
    clamp: float = 4.0,
    tail_mask=None,
    batch: int = 256,
    device=None,
    init_bias=None,
    pi_floor: Optional[float] = None,
    seed: int = 0,
    collect: bool = True,
    gen_temp: float = 1.0,
    gen_topk: int = 0,
    controller: str = "rm",
    cgm_lam: float = 0.0,
):
    """Output-feedback stochastic-approximation calibration of the guidance bias
    (plan4 §9.6 -- the principled alternative to consistent SMC for this problem).

    Static guidance adds a FIXED bias γ·log(π*/π̂_cal) to the per-token logits and
    HOPES the patient-level prevalence lands on π*. It doesn't: the per-position
    marginal → patient-prevalence map (union over a patient's positions) plus
    intra-patient code correlation means a fixed log-ratio over-/under-shoots
    (γ=0.4 drives tail π-bias 1.6e-4→1.6e-3 in our probes). The fix is to target
    the OUTPUT statistic directly, by Robbins–Monro in bias-space:

        b_{k+1}[c] = clamp( b_k[c] + η·(log π*[c] − log π̂_k[c]), −C, C ),

    where π̂_k is the patient-level prevalence MEASURED from a fresh batch of
    `n_cal` patients generated under b_k. The fixed point is π̂ = π* — it drives
    the realized output prevalence to the real target, no resampling, so uniqPt
    stays ≈1.0. Unlike FK's hard 1/M particle-resolution wall, the resolution
    here is 1/`n_cal` (sampling budget, cheap to scale): codes with π* ≫ 1/n_cal
    calibrate cleanly; the rarest are measurement-noise-limited (push n_cal up).

    Codes with π*=0 (cannot occur in real data) are pinned to bias −C (suppress).
    `tail_mask` (bool, n_multi) restricts the controller to a code subset (others
    held at their init). Returns `(bias_V, trace)`: a length-V additive logit bias
    ready for `guided_sample`, and a per-round diagnostic list.

    This is now a thin MDLM-specific wrapper around the model-agnostic
    `run_rm_calibration`: it supplies the per-round `measure_pi_hat` closure
    (seed -> batched `guided_sample` -> `decode_streams_to_bags`) and assembles
    the converged per-code bias into the length-V token bias. The controller
    math is identical across generators (W7: HALO reuses `run_rm_calibration`)."""
    from _pearson_potential import decode_streams_to_bags

    if device is None:
        device = next(mdlm.model.parameters()).device
    mdlm.model.eval()
    if pi_floor is None:
        pi_floor = 0.5 / max(int(n_cal), 1)  # half-a-patient resolution floor

    def _assemble(bc_vec):
        b = torch.zeros(V, device=device)
        b[multi_offset:multi_offset + n_multi] = bc_vec.to(device)
        return b

    def measure_pi_hat(bc, k):
        bias = _assemble(bc)
        torch.manual_seed(int(seed) + k)  # decorrelate per-round measurement noise
        chunks, rem = [], int(n_cal)
        while rem > 0:
            b = min(int(batch), rem)
            chunks.append(guided_sample(mdlm, b, length, bias=bias, n_steps=n_steps, device=device,
                                        gen_temp=gen_temp, gen_topk=gen_topk))
            rem -= b
        streams = torch.cat(chunks, 0)[:int(n_cal)]
        return decode_streams_to_bags(streams, multi_offset=multi_offset, n_multi=n_multi).mean(dim=0)

    # The measure_pi_hat closure (actuator + measurement) is IDENTICAL across
    # controllers; only the update rule differs (RM log-residual vs CGM-relax
    # squared-loss gradient). This is what makes the B1 comparison mechanism-isolating.
    if controller == "cgm":
        bc, trace = run_cgm_calibration(
            measure_pi_hat, pi_star, n_codes=n_multi, n_rounds=n_rounds, eta=eta,
            lam=cgm_lam, clamp=clamp, tail_mask=tail_mask,
            init_bias=init_bias, pi_floor=pi_floor, device=device, collect=collect,
        )
    else:
        bc, trace = run_rm_calibration(
            measure_pi_hat, pi_star, n_codes=n_multi, n_rounds=n_rounds, eta=eta,
            step_schedule=step_schedule, clamp=clamp, tail_mask=tail_mask,
            init_bias=init_bias, pi_floor=pi_floor, device=device, collect=collect,
        )
    return _assemble(bc), trace
