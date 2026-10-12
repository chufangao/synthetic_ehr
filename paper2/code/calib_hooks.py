"""Per-family actuators hooking the RM logit-bias controller into the 5 generators.

The controller (`_logit_guidance.run_rm_calibration`) is model-agnostic: it
only needs a `measure_pi_hat(b_codes, round_k)` closure. Everything
model-specific lives here:

  * the CALIBRATION SPACE: the ordered list of decodable code strings of the
    fitted model (processor vocab minus <pad>/<unk>; includes LBL_DEATH, whose
    prevalence -- the mortality rate -- is calibrated like any other marginal,
    see BaseActuator.tail_mask);
  * the ACTUATOR: how a per-code bias vector is assembled into the model's
    emission space and where it is added --
      - HALO:            pre-sigmoid per-code logits at every sampling step
      - GPT-2/PromptEHR: next-token logits via a HuggingFace LogitsProcessor,
                         applied BEFORE the top-k/top-p truncation
      - MedGAN/CorGAN:   decoder output probabilities, p' = sigmoid(logit(p)+b),
                         with Bernoulli decoding (random_sampling=True)
  * the MEASUREMENT: generate a fresh batch under the bias and return the
    realized patient-level code prevalence (union bag per patient).

All actuators drive the IDENTICAL controller update; the paper's contribution
is the closed loop, not any single architecture hook.
"""
from __future__ import annotations

import numpy as np
import torch

from _logit_guidance import run_rm_calibration
from data_to_pyhealth import LBL_DEATH

SPECIALS = {None, "<pad>", "<unk>"}


class BaseActuator:
    """Shared measurement logic; subclasses define the emission-space bias."""

    #: generate() kwargs used for BOTH calibration measurement and the final
    #: calibrated generation (must match, or the measured fixed point is wrong).
    gen_kwargs = {}

    def __init__(self, model):
        self.model = model
        self.code_list = self._build_code_list()
        self.code_index = {c: i for i, c in enumerate(self.code_list)}

    # -- calibration space -------------------------------------------------
    def _vocab_items(self):
        """[(code_string, emission_index), ...] -- subclass-specific."""
        raise NotImplementedError

    def _emission_dim(self):
        raise NotImplementedError

    def _build_code_list(self):
        return [c for c, _ in self._vocab_items() if c not in SPECIALS]

    @property
    def n_codes(self):
        return len(self.code_list)

    def tail_mask(self):
        """Calibrate every code INCLUDING the injected LBL_DEATH label token.

        The label's patient-level prevalence (the mortality rate) is a marginal
        like any other, and highly measurable. Masking it out is NOT neutral
        under a softmax decoder -- biasing every other token relatively
        suppresses (or, via sequence-sharpening, inflates) the label channel:
        with the label masked (--mask-label ablation, final spec, seed 0)
        PromptEHR/MIMIC-III collapses to a 0.016 death rate and GPT-2 stays
        at its vanilla 0.584 against a 0.388 target, degrading TSTR label
        balance while code marginals improve. (An earlier controller spec
        drove GPT-2 to 0.71.) Per-code RM on the label pins it to the real
        rate; per-code sigmoid families are unaffected either way.
        """
        return np.ones(len(self.code_list), dtype=bool)

    # -- actuator ----------------------------------------------------------
    def assemble_bias(self, b_codes) -> torch.Tensor:
        """Per-code bias vector -> full emission-space bias (zeros elsewhere)."""
        b_codes = torch.as_tensor(b_codes, dtype=torch.float32).reshape(-1)
        full = torch.zeros(self._emission_dim(), dtype=torch.float32)
        tok = {c: t for c, t in self._vocab_items()}
        for i, code in enumerate(self.code_list):
            full[tok[code]] = b_codes[i]
        return full

    def sample(self, n, b_codes=None, device=None):
        """Generate n patients (list of dicts) under an optional per-code bias."""
        bias = None if b_codes is None else self.assemble_bias(b_codes)
        return self.model.generate(n, device=device, logit_bias=bias,
                                   **self.gen_kwargs)

    # -- measurement -------------------------------------------------------
    def prevalence(self, synth) -> torch.Tensor:
        """Patient-level code prevalence of generated dicts over code_list."""
        pi = np.zeros(self.n_codes, dtype=np.float64)
        n = 0
        for rec in synth:
            bag = {c for v in rec["visits"] for c in v}
            for c in bag:
                j = self.code_index.get(c)
                if j is not None:
                    pi[j] += 1.0
            n += 1
        if n:
            pi /= n
        return torch.as_tensor(pi, dtype=torch.float32)


class NestedActuator(BaseActuator):
    """HALO / GPT-2 / PromptEHR: emission space indexed by the
    NestedSequenceProcessor code vocab (special tokens sit past the code block
    and get zero bias)."""

    def __init__(self, model, emission_dim):
        self._dim = int(emission_dim)
        super().__init__(model)

    def _vocab_items(self):
        return list(self.model.visits_processor.code_vocab.items())

    def _emission_dim(self):
        return self._dim


class HALOActuator(NestedActuator):
    # batch_size 16, NOT large: HALO's sampler commits one vocab position per
    # iteration and the position scan is synchronized across the batch
    # (first_nonzero = batch-min), so the per-visit loop count is the UNION of
    # code positions over the batch -- and a batch only finishes when its
    # slowest patient emits the end token. Measured on mimic_iv (9,145 codes,
    # A6000, 2026-08-30): B=16 -> 2.9 pat/s; B>=32 -> ~0.2 pat/s (the old
    # B=1024 setting was the "~12h per 2000 patients" pathology).
    gen_kwargs = {"random_sampling": True, "batch_size": 16}

    def __init__(self, model):
        super().__init__(model, model.config.total_vocab_size)


class GPT2Actuator(NestedActuator):
    def __init__(self, model):
        super().__init__(model, model.code_vocab_size + 3)


class PromptEHRActuator(NestedActuator):
    def __init__(self, model):
        super().__init__(model, model.code_vocab_size + 5)


class GANActuator(BaseActuator):
    """MedGAN / CorGAN: emission space = the MultiHotProcessor label_vocab.

    Calibrated decoding is Bernoulli (`random_sampling=True`); the reference
    threshold-0.5 decode has no per-code randomness to steer sub-0.5
    probabilities into and is reported as the annihilated-tail diagnostic.
    """
    gen_kwargs = {"random_sampling": True}

    def _vocab_items(self):
        return [(c, i) for i, c in enumerate(self.model._idx_to_code)
                if c is not None]

    def _emission_dim(self):
        return self.model.input_dim


ACTUATORS = {
    "halo": HALOActuator,
    "gpt2": GPT2Actuator,
    "promptehr": PromptEHRActuator,
    "medgan": GANActuator,
    "corgan": GANActuator,
}


def make_actuator(model_name, model) -> BaseActuator:
    return ACTUATORS[model_name](model)


def calibrate(actuator: BaseActuator, pi_star, *, n_cal=2000, n_rounds=5,
              eta=0.7, clamp=4.0, step_schedule="fixed", seed=0, device=None,
              verbose=True, subfloor="pooled", mask_label=False):
    """Run the RM loop on one fitted generator.

    pi_star: length-n_codes patient-level train prevalence aligned to
    actuator.code_list. Returns (b_codes numpy, trace list).

    subfloor: what the controller does for codes whose target pi* sits below
    its per-code measurement resolution pi_floor = 1/(2 n_cal) AND whose
    measured pi_hat is also below pi_floor (a measurable pi_hat -- e.g. an
    over-emitted rare code -- is always steered per-code, in either direction):

      "off"    -- vendored-controller behavior: the floor-clamped residual
                  log(pi*/pi_floor) < 0 drives every such code to -C,
                  actively suppressing the tail the loop is meant to fix
                  (PromptEHR/MIMIC-III: vanilla bot-50% mass 0.053 ->
                  calibrated 0.000).
      "freeze" -- report pi_hat = pi*, so the bias freezes at its current
                  value. Sufficient for per-code sigmoid/Bernoulli decoders,
                  but under a SOFTMAX decoder bias is relative: boosting the
                  measurable codes renormalizes probability away from the
                  frozen ones, and the tail still collapses.
      "pooled" -- (default) per-code control above the floor, POOLED control
                  below it: the sub-floor group's aggregate emitted mass
                  sum(pi_hat) is measurable even when its members are not
                  (hundreds of patient-code events per batch), so every group
                  member reports pi_hat_c = pi*_c * R with
                  R = sum(pi_hat)/sum(pi*) over the group. The controller then
                  applies the common log-residual -log R to the whole group --
                  a two-level (per-code + band) thermostat.
    """
    tail_mask = actuator.tail_mask()
    if mask_label and LBL_DEATH in actuator.code_list:
        # Paper ablation: exclude the injected label token from the
        # calibration target (see tail_mask docstring for why this is NOT
        # neutral under softmax decoders).
        tail_mask = tail_mask.copy()
        tail_mask[actuator.code_list.index(LBL_DEATH)] = False
    pi_floor = 0.5 / max(int(n_cal), 1)
    ps_t = torch.as_tensor(np.asarray(pi_star, dtype=np.float32))
    tm_t = torch.as_tensor(tail_mask)
    group = (ps_t < pi_floor) & tm_t & (ps_t > 0)
    grp_target = float(ps_t[group].sum())
    # Pooled measurement floor: half a patient-code event over the whole group.
    r_floor = (0.5 / max(int(n_cal), 1)) / max(grp_target, 1e-12)

    def measure_pi_hat(bc, k):
        # Decorrelate per-round measurement noise, deterministically per seed.
        torch.manual_seed(int(seed) * 1000 + k)
        np.random.seed(int(seed) * 1000 + k)
        synth = actuator.sample(int(n_cal), bc, device=device)
        pi_hat = actuator.prevalence(synth)
        note = ""
        if subfloor != "off" and grp_target > 0:
            # This closure owns ALL prevalence flooring; run_rm_calibration
            # receives pi_floor~0 below so it cannot re-clamp the adjusted
            # values (its 0.5/n_cal clamp would floor a pooled report
            # pi*_c*R < pi_floor back above target and FLIP the residual sign,
            # driving the whole sub-floor group to -C -- observed on
            # PromptEHR/MIMIC-III before this guard).
            pi_hat = torch.where(group, pi_hat,
                                 pi_hat.clamp_min(pi_floor))
            if subfloor == "freeze":
                # Freeze only codes with a zero measurement; a nonzero count
                # (>= 1/n_cal > pi_floor) is treated as per-code measurable.
                adjust = group & (pi_hat < pi_floor)
                pi_hat = torch.where(adjust, ps_t, pi_hat)
                note = f"  frozen={int(adjust.sum())}"
            else:  # pooled: one common ratio for the ENTIRE sub-floor group --
                # a member seen once has pi_hat = 1/n_cal, pure Poisson noise;
                # steering it per-code on that one count is as wrong as
                # suppressing an unseen one. Only the group aggregate is a
                # trustworthy statistic at this budget.
                got = float(pi_hat[group].sum())
                R = max(got / grp_target, r_floor)
                pi_hat = torch.where(group, ps_t * R, pi_hat)
                note = (f"  pooled: n={int(group.sum())} R={R:.3f} "
                        f"(group mass {got:.3f}/{grp_target:.3f})")
        if verbose:
            ps = np.asarray(pi_star)
            d = np.abs(pi_hat.numpy() - ps)[tail_mask]
            print(f"  [calib round {k}] measured n={n_cal}  "
                  f"pi L1={d.sum():.3f}  mean|d|={d.mean():.2e}{note}")
        return pi_hat

    # With subfloor handling on, the measurement closure applies the floor
    # itself (see above); hand the controller an inert floor so it cannot
    # override the pooled/frozen reports.
    ctrl_floor = 1e-12 if subfloor != "off" else 0.5 / max(int(n_cal), 1)
    b_codes, trace = run_rm_calibration(
        measure_pi_hat, np.asarray(pi_star, dtype=np.float32),
        n_codes=actuator.n_codes, n_rounds=int(n_rounds), eta=float(eta),
        step_schedule=step_schedule, clamp=float(clamp), tail_mask=tail_mask,
        pi_floor=ctrl_floor,
    )
    return b_codes.cpu().numpy(), trace
