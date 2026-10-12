"""VENDORED from paper2/code/_logit_guidance.py (frozen 2026-08-23).

Trimmed for the ML4H benchmark: the MDLM-specific pieces (`guided_sample`,
`_bias_vec`, `calibrate_bias`, and the `_mdlm` import) are removed; what
remains is exactly the model-AGNOSTIC controller layer that every generator
in this paper drives through its own `measure_pi_hat` closure:

  * `build_log_ratio`     -- static one-shot log(pi*/pi_hat) bias (the
                             static-gamma baseline).
  * `run_rm_calibration`  -- the Robbins-Monro logit-bias controller
                             (the paper's calibration loop).
  * `run_cgm_calibration` -- the CGM-objective baseline on the same actuator.

The controller update is, per code c:

    b_{k+1}[c] = clamp( b_k[c] + eta * (log pi*[c] - log pi_hat_k[c]), -C, C )

where pi_hat_k is the patient-level prevalence MEASURED from a fresh batch
generated under b_k, so the fixed point is pi_hat = pi*.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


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
    """Model-AGNOSTIC Robbins-Monro controller in per-code logit-bias space.

        b_{k+1}[c] = clamp( b_k[c] + eta*(log pi*[c] - log pi_hat_k[c]), -C, C ),

    where pi_hat_k is supplied by `measure_pi_hat(b_codes, round_k) -> (n_codes,)`:
    a closure that assembles the model's full bias from the per-code vector
    `b_codes`, generates a fresh batch under it, and returns the realized
    patient-level prevalence. All the model-specific work (which sampler, which
    decode) lives in that closure; everything here -- the fixed point pi_hat=pi*,
    the log-residual step, the clamp, the pi*=0 pinning, the per-round trace --
    is the controller itself and is shared verbatim across generators.

    Returns `(b_codes, trace)`: the converged length-`n_codes` per-code bias and
    the per-round diagnostic list. The caller assembles `b_codes` into a full
    additive logit bias for its sampler."""
    if device is None:
        device = torch.device("cpu")
    if pi_floor is None:
        pi_floor = 1e-12  # guard for direct callers; drivers pass 0.5/n_cal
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
    # pi*=0 codes are unattainable targets -> pin to full suppression up front.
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
        # Robbins-Monro step on the log-prevalence residual (only on calib codes).
        # step_schedule: "fixed" eta (converges to a neighborhood) vs a decreasing
        # schedule satisfying sum eta_k = inf, sum eta_k^2 < inf ("harmonic"
        # eta_k = eta/(k+1); "sqrt" eta/sqrt(k+1)).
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
    """Baseline: the CGM objective (Smith et al. 2025, arXiv:2510.10020) run on
    the SAME per-code logit-bias actuator as `run_rm_calibration`, so the ONLY
    thing that changes is the update rule -- a mechanism-isolating proxy:

        b_{k+1} = clamp( b_k - eta*(2*pi_hat_c(1-pi_hat_c)*(pi_hat_c-pi*_c)
                                    + lam*b_k), -C, C ).

    Same signature contract as `run_rm_calibration`; returns `(b_codes, trace)`."""
    if device is None:
        device = torch.device("cpu")
    if pi_floor is None:
        pi_floor = 1e-12  # guard for direct callers; drivers pass 0.5/n_cal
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
        g = (pi_hat * (1.0 - pi_hat)).clamp_min(1e-8)          # diag dPi/db ~ pi_hat(1-pi_hat)
        grad = 2.0 * g * (pi_hat - ps) + float(lam) * bc       # grad_b L
        bc = bc - torch.where(cal_mask, float(eta) * grad, torch.zeros_like(grad))
        bc = bc.clamp(-float(clamp), float(clamp))
        bc = torch.where(zero_star, torch.full_like(bc, -float(clamp)), bc)

    return bc, trace
