"""MDLM-EHR + Feynman-Kac SMC steering (plan §1.3).

`run(df, ..., k_particles, beta, base_variant, ...)` either:
  * loads a checkpoint produced by `run_mdlm_ehr.run(..., save_checkpoint=True,
    checkpoint_path=...)` — this is the "share one trained MDLM across
    base + FK variants" path the harness uses in production runs; OR
  * trains MDLM-EHR fresh inline (when `checkpoint_path` is None or the
    file doesn't exist) — convenient for smoke tests where wiring a
    sibling-variant ckpt would be overkill.

In both cases the sampling path is FK SMC with a prevalence-Pearson
reward (`_pearson_potential.PrevalencePearsonPotential`), and we dump
ESS / reward traces to `fk_diag.json` alongside the standard `synth.csv`
when `diag_path` is given (the benchmark harness wires this up by
default through the `out_dir`-resolved kwarg).

`seed_strategy="rare"` (Wk-7) and the SDEdit-style partial-mask init are
stubbed at the call site — flip on later by replacing `initial_x=None`
with a rare-code-seeded partial mask.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

import run_mdlm_ehr as _mdlm_ehr  # for _build_artifacts / _decode_to_long_df / load_checkpoint
from _fk_smc import fk_sample
from _pearson_potential import PrevalencePearsonPotential, compute_pi_star


def _resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _set_seed(rs: int) -> None:
    torch.manual_seed(rs)
    np.random.seed(rs)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rs)


def _train_or_load_mdlm(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    multicat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    *,
    checkpoint_path: Optional[str],
    train_kwargs: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Either load the MDLM-EHR ckpt at `checkpoint_path` or train fresh
    via `run_mdlm_ehr.run(..., save_checkpoint=bool(checkpoint_path))`.

    Returns the dict produced by `load_checkpoint` — has `model`, `mdlm`,
    `artifacts`, etc."""
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        return _mdlm_ehr.load_checkpoint(checkpoint_path, device=device)

    # Fresh training path: call run() in save-checkpoint mode (or no-save if
    # checkpoint_path is None), then re-load to get the structured bundle.
    # Tiny waste vs. exposing a train-only entry, but keeps the train-time
    # code path single-sourced.
    tmp_path = checkpoint_path
    if tmp_path is None:
        # Use a tempfile so we can re-load consistently.
        import tempfile
        tmp_path = tempfile.NamedTemporaryFile(
            prefix="mdlm_fk_tmp_", suffix=".pt", delete=False
        ).name
    _mdlm_ehr.run(
        df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        sequence_key=sequence_key,
        sequence_index=sequence_index,
        multicat_cols=multicat_cols or None,
        n_sequences=1,  # we discard the sample; we only need the trained ckpt
        save_checkpoint=True,
        checkpoint_path=tmp_path,
        device=str(device),
        **train_kwargs,
    )
    return _mdlm_ehr.load_checkpoint(tmp_path, device=device)


def run(
    df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    sequence_key: str,
    sequence_index: str,
    *,
    multicat_cols: Optional[List[str]] = None,
    # FK steering knobs (plan §1.3)
    k_particles: int = 64,
    beta: float = 1.0,
    potential_type: str = "diff",
    resample_every: int = 10,
    adaptive_resampling: bool = True,
    reward_mode: str = "per_particle",
    rare_frac: float = 0.25,
    pi_hat_source: str = "pool",  # 'pool' | 'ema' (plan4 v2 prevalence_gap)
    tail_only: bool = True,       # restrict gap reward to bottom-rare_frac codes
    ema_decay: float = 0.9,       # decay for the 'ema' synth-prevalence buffer
    reward_on: str = "argmax",  # 'argmax' | 'sample' (plan4 §P1c)
    seed_strategy: str = "none",  # 'none' | 'rare' (Wk-7)
    seed_s: float = 0.4,  # SDEdit-style mask fraction (Wk-7)
    # Sampling / output
    n_sequences: Optional[int] = None,
    n_sample_steps: int = 64,
    diag_path: Optional[str] = None,
    # Checkpoint loading / fresh training fallback
    checkpoint_path: Optional[str] = None,
    # Training kwargs (forwarded to run_mdlm_ehr.run when checkpoint absent)
    freq_alpha: float = 0.5,
    freq_w_max: float = 20.0,
    n_iter: int = 25,
    batch_size: int = 32,
    max_visits: Optional[int] = None,
    max_codes_per_visit: int = 32,
    total_len: Optional[int] = None,
    seq_len_quantile: float = 0.995,
    n_layer: int = 6,
    n_head: int = 4,
    n_embd: int = 128,
    K_bins: int = 20,
    lr: float = 3e-4,
    device: str = "cuda",
    random_state: int = 0,
) -> pd.DataFrame:
    """FK-steered MDLM-EHR sampler. Returns a long-form DataFrame of
    `n_sequences` synthetic patients.

    `k_particles` patients are sampled per FK SMC call; if `n_sequences >
    k_particles`, we repeat the FK sampler in batches.
    `reward_mode='running_batch'` enables the Lemma-1.2 shrinkage
    estimator; 'per_particle' is the FK-canonical per-sample reward.
    """
    multicat_cols = list(multicat_cols) if multicat_cols else []
    if not multicat_cols:
        raise ValueError(
            "FK steering requires at least one multicat_cols column "
            "(the prevalence-Pearson reward is defined on multi-hot codes)"
        )

    _set_seed(random_state)
    dev = _resolve_device(device)

    if n_sequences is None:
        n_sequences = int(df[sequence_key].nunique())

    train_kwargs = dict(
        freq_alpha=freq_alpha,
        freq_w_max=freq_w_max,
        n_iter=n_iter,
        batch_size=batch_size,
        max_visits=max_visits,
        max_codes_per_visit=max_codes_per_visit,
        total_len=total_len,
        seq_len_quantile=seq_len_quantile,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        K_bins=K_bins,
        n_sample_steps=n_sample_steps,
        lr=lr,
        random_state=random_state,
    )

    loaded = _train_or_load_mdlm(
        df,
        num_cols,
        cat_cols,
        multicat_cols,
        sequence_key,
        sequence_index,
        checkpoint_path=checkpoint_path,
        train_kwargs=train_kwargs,
        device=dev,
    )
    artifacts = loaded["artifacts"]
    mdlm = loaded["mdlm"]
    total_len = artifacts["total_len"]
    layout = artifacts["layout"]

    # --- Build reward ------------------------------------------------------
    code_col = multicat_cols[0]
    pi_star = compute_pi_star(
        df,
        subject_col=sequence_key,
        code_col=code_col,
        multi_token_to_idx=artifacts["multi_token_to_idx"],
        n_multi=layout.n_multi,
    )
    reward = PrevalencePearsonPotential(
        pi_star,
        multi_offset=layout.multi_offset,
        n_multi=layout.n_multi,
        mode=reward_mode,
        rare_frac=rare_frac,
        pi_hat_source=pi_hat_source,
        tail_only=tail_only,
        ema_decay=ema_decay,
        device=dev,
    )
    diag_collect: List[Dict[str, Any]] = []

    def _reward_with_diag(x: torch.Tensor) -> torch.Tensor:
        r = reward(x)
        if reward.last_diag is not None:
            diag_collect.append({"reward": dict(reward.last_diag)})
        return r

    # --- FK SMC sampling ---------------------------------------------------
    sampled_streams: List[np.ndarray] = []
    fk_diag: List[Dict[str, Any]] = []
    remaining = n_sequences
    while remaining > 0:
        m = min(k_particles, remaining)
        # FK SMC needs M >= 2 particles to do any resampling; fall through
        # to plain MDLM.sample when there's only one slot left.
        if m == 1:
            x = mdlm.sample(1, total_len, n_steps=n_sample_steps, device=dev)
            sampled_streams.append(x.cpu().numpy())
        else:
            initial_x = None  # seed_strategy='rare' wiring lands in Wk-7
            if seed_strategy not in ("none", "rare"):
                raise ValueError(f"unknown seed_strategy {seed_strategy!r}")
            out = fk_sample(
                mdlm,
                length=total_len,
                n_particles=m,
                n_steps=n_sample_steps,
                reward_fn=_reward_with_diag,
                lmbda=float(beta),
                potential_type=potential_type,
                resample_every=resample_every,
                adaptive_resampling=adaptive_resampling,
                reward_on=reward_on,
                initial_x=initial_x,
                device=dev,
            )
            sampled_streams.append(out["samples"].cpu().numpy())
            # plan4 v2: feed the finalized batch back into the EMA prevalence
            # buffer so the next batch's prevalence_gap reward sees the
            # population's accumulated over/under-emission (no-op unless
            # reward_mode='prevalence_gap' with pi_hat_source='ema').
            reward.update_ema(out["samples"].to(dev))
            fk_diag.append(
                {
                    "batch_size": int(m),
                    "final_rewards_mean": float(out["rewards"].mean().item()),
                    "final_rewards_max": float(out["rewards"].max().item()),
                    "resample_trace": out["diag"],
                }
            )
        remaining -= m

    sampled = np.concatenate(sampled_streams, axis=0)[:n_sequences]

    if diag_path is not None and (fk_diag or diag_collect):
        p = Path(diag_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "k_particles": int(k_particles),
                "beta": float(beta),
                "potential_type": str(potential_type),
                "resample_every": int(resample_every),
                "adaptive_resampling": bool(adaptive_resampling),
                "reward_mode": str(reward_mode),
                "rare_frac": float(rare_frac),
                "pi_hat_source": str(pi_hat_source),
                "tail_only": bool(tail_only),
                "ema_decay": float(ema_decay),
                "reward_on": str(reward_on),
                "n_sample_steps": int(n_sample_steps),
                "n_sequences": int(n_sequences),
                "seed_strategy": str(seed_strategy),
            },
            "pi_star_summary": {
                "n_multi": int(layout.n_multi),
                "mean": float(np.mean(pi_star)) if layout.n_multi > 0 else 0.0,
                "nonzero": int(np.sum(pi_star > 0)),
            },
            "per_batch": fk_diag,
            "reward_diag_trace": diag_collect,
        }
        with open(p, "w") as f:
            json.dump(payload, f, indent=2)

    return _mdlm_ehr._decode_to_long_df(
        sampled,
        artifacts,
        sequence_key=sequence_key,
        sequence_index=sequence_index,
        df_columns=list(df.columns),
        ref_df=df,
    )
