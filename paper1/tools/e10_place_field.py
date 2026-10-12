"""E1.0 -- place the published field on the K axis. No GPU.

Re-scores every EHR generator output already on disk on phi and prevalence
Pearson (via ``cooccur_metrics.py``) and assigns each run the ``K`` its decoder
actually uses, so the published field becomes a set of points on the same axes
as our single-checkpoint sweep.

    K = m   one code per step: HALO, PromptEHR, and the retired backbone's
            ``ar_mh*`` variants (autoregressive multi-hot head)
    K = 1   all codes emitted conditionally independently: the retired
            backbone's ``fix_*`` variants (one-shot multi-hot head with the
            count-matched ``topk_matched`` decode -- the *competent* K=1
            anchor, plan E3.1), and medGAN's ``per_visit_rank*`` /
            ``per_visit_bernoulli*`` rows (E2.9: a published one-shot
            generator at the per-visit unit, rank- or Bernoulli-decoded)
    none    the ``null_scrambled_*`` controls and the degenerate
            threshold-decode variants (the retired backbone's, and medGAN's
            published ``per_visit_thresh*``): not generators sitting on the axis

**Honesty constraint (plan §5 E1.0, §13).** These are other models with other
training budgets. They are *placed as points*, never compared as controlled
arms; the controlled comparison is our single-checkpoint sweep. Every row
carries ``placement_caveat`` so a caption cannot lose it.

    conda run -n longehr python paper1/tools/e10_place_field.py \
        --cooccur results/eval/paper1_iclr/e10_field_mimic.csv \
        --dataset mimic --out results/eval/paper1_iclr/e10_field_placed_mimic.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


# (model, variant-prefix) -> (K regime, one-line justification)
def classify(model, variant):
    v = str(variant)
    if model == "real":
        return "reference", "real-vs-real reference row, not a generator"
    if v.startswith("null_scrambled"):
        return "control", ("marginal-preserving null: joint structure destroyed by "
                           "construction, so it has no decoding-step budget")
    if model == "halo":
        return "K=m", "HALO decodes one code per step within a visit"
    if model == "promptehr":
        return "K=m", "PromptEHR decodes the code sequence autoregressively"
    if model == "seqsyntab":
        if v.startswith("ar_mh"):
            return "K=m", "retired backbone, autoregressive multi-hot head"
        if v.startswith("fix_") or v.startswith("redecode"):
            return "K=1", ("retired backbone, one-shot multi-hot head with the "
                           "count-matched top-k decode: the competent K=1 anchor")
        return "excluded", ("retired backbone with the threshold decode that "
                            "MAP-decodes to the empty set (E3.1); a broken decode, "
                            "not a K=1 generator")
    if model == "medgan":
        # E2.9 (e29_medgan_pervisit.py): a *published* one-shot generator at the
        # per-visit unit, three decodes of the same weights.
        if v.startswith("per_visit_rank"):
            return "K=1", ("medGAN one-shot multi-hot head, per-visit unit, "
                           "count-matched rank decode")
        if v.startswith("per_visit_bernoulli") or v.startswith("per_visit_thresh"):
            # Measured (e29_medgan_pervisit.json): at the per-visit unit the
            # decoder's probabilities saturate and both of medGAN's own decodes
            # emit >300 codes per visit against 11.8 real -- the mirror image
            # of the empty-set trap, and just as much a broken decode.
            return "excluded", ("medGAN's own decode (threshold or Bernoulli at the "
                                "decoder's probabilities) emits >25x the real code "
                                "density at the per-visit unit; a broken decode, not "
                                "a K=1 generator")
    return "unknown", ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cooccur", required=True, help="cooccur_metrics.py output CSV")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--min-codes-frac", type=float, default=0.5,
                    help="Drop runs whose mean codes/visit is below this fraction of "
                         "real: phi is not comparable across very different emission "
                         "densities (cooccur_metrics.py's own warning).")
    ap.add_argument("--max-codes-frac", type=float, default=2.0,
                    help="Also drop runs whose mean codes/visit exceeds this multiple "
                         "of real: a decoder that emits hundreds of codes per visit is "
                         "as incomparable on phi as one that emits none.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.cooccur)
    reg, why = zip(*[classify(m, v) for m, v in zip(df.model, df.variant)])
    df["K_regime"], df["K_justification"] = reg, why
    df["placement_caveat"] = ("other model, other training budget: placed as a point, "
                              "not a controlled arm")

    real = df[df.model == "real"]
    m_real = float(df.mean_codes_real.dropna().iloc[0]) if df.mean_codes_real.notna().any() else np.nan
    df["density_ratio"] = df.mean_codes_syn / m_real
    df["phi_comparable"] = ((df.density_ratio >= a.min_codes_frac)
                            & (df.density_ratio <= a.max_codes_frac))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"[E1.0] {a.dataset}: real codes/visit = {m_real:.2f}\n")
    cols = ["model", "variant", "K_regime", "cooccur_pearson_phi",
            "phi_gain_over_selfscramble", "prevalence_pearson", "mean_codes_syn",
            "frac_empty_syn", "phi_comparable"]
    for regime in ["reference", "K=m", "K=1", "control", "excluded"]:
        sub = df[df.K_regime == regime]
        if not len(sub):
            continue
        print(f"--- {regime} ({len(sub)} runs) ---")
        print(sub[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print()

    ok = df[df.phi_comparable & df.K_regime.isin(["K=1", "K=m"])]
    print("=== E1.0 placement summary (phi-comparable runs only) ===")
    for regime in ["K=1", "K=m"]:
        s = ok[ok.K_regime == regime]
        if len(s):
            print(f"  {regime}: n={len(s)}  phi {s.cooccur_pearson_phi.min():.3f}"
                  f"-{s.cooccur_pearson_phi.max():.3f}  "
                  f"prevalence {s.prevalence_pearson.min():.3f}"
                  f"-{s.prevalence_pearson.max():.3f}")
    ctrl = df[df.K_regime == "control"]
    if len(ctrl):
        print(f"  control (scrambled null): phi "
              f"{ctrl.cooccur_pearson_phi.min():.3f}-{ctrl.cooccur_pearson_phi.max():.3f}"
              f"  prevalence {ctrl.prevalence_pearson.min():.3f}"
              f"-{ctrl.prevalence_pearson.max():.3f}"
              f"   <-- the §0 premise: the field's metric cannot see the difference")
    print(f"\n[E1.0] wrote {out}")

    dropped = df[(~df.phi_comparable) & df.K_regime.isin(["K=1", "K=m"])]
    if len(dropped):
        print(f"\n[E1.0] {len(dropped)} run(s) excluded from the figure for emission "
              f"density (phi is not comparable at these set sizes):")
        print(dropped[["model", "variant", "mean_codes_syn", "frac_empty_syn"]]
              .to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
