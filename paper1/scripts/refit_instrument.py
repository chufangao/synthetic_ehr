"""C9 --- the law's second instrument: does it move the exponent or the prefactor?

Equation 1 is stated for *any* higher-is-better ``Q``. The published rule
``K95 = 1.38 m^0.43`` is fitted on budgets read off one of them --- the
marginal-controlled co-occurrence score ``phi``, which scores a *generated
cohort*. Held-out likelihood is the other: it scores the *model as a density
estimator*, needs no generation at all, and is immune to the cohort-size
non-convergence that conditions every phi level in the paper.

The corpus table says the likelihood budget is consistently the larger of the
two. Five corpus points give a ratio; they cannot say whether the instrument
moves the **exponent** (a different law) or only the **prefactor** (the same law,
read at a stricter demand for structure). Only a band-level fit can, so this
script reads both budgets off the same visit-length bands and refits.

Everything here goes through ``refit_threshold.read_budget`` under one
``--protocol`` (plan6 pass 2: the direct reading of the seed-mean curve; the
pre-specified saturating fit under ``--protocol fitted``), so both instruments
and both sensitivity analyses are read the same way and cannot drift apart.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/refit_instrument.py \
        --out results/eval/paper1_iclr/c9_instrument.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "scripts"))

from make_fig2_law import fit_law                                      # noqa: E402
from refit_bands import cluster_ci                                     # noqa: E402
from refit_threshold import read_budget                                # noqa: E402

EVAL = REPO / "results" / "eval" / "paper1_iclr"
THRESHOLD = 0.95
M_REPORT = (2.14, 11.82)

# The corpora the law is fitted on, in the paper's order, plus the non-clinical
# control. `curves` is the per-train-seed R(K) sweep; `bands` its banded twin.
CORPORA = [("MIMIC-III", "mimic"), ("MIMIC-IV", "mimic_iv"), ("eICU", "eicu"),
           ("Synthea-COVID", "synthea_covid_10k"), ("MovieLens", "movielens")]
CLINICAL = {"mimic", "mimic_iv", "eicu", "synthea_covid_10k"}


def _pool(pattern):
    """Mean over train seeds of the categorical/random arm, one row per K."""
    files = sorted(glob.glob(str(EVAL / pattern)))
    if not files:
        return None, 0
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[(d.decode_order == "random") & (d.family == "categorical")]
    g = (d.groupby("K")
          .agg(phi=("cooccur_pearson_phi", "mean"),
               nll=("nll_per_code", "mean"),
               nll_sem=("nll_sem", "mean"))
          .reset_index().sort_values("K"))
    return g, len(files)


def budgets(ks, phi, nll, protocol="direct"):
    """Both budgets off the same reader. NLL is lower-is-better, hence ``-nll``."""
    kp, wp = read_budget(ks, phi, THRESHOLD, protocol)
    kn, wn = read_budget(ks, -np.asarray(nll, float), THRESHOLD, protocol)
    return kp, wp, kn, wn


def corpus_table(protocol="direct"):
    """Part 1's instrument ladder, per corpus, both budgets read the same way."""
    rows = []
    for label, key in CORPORA:
        g, n = _pool(f"rk_{key}_random_s*.csv")
        if g is None or g.nll.isna().any():
            continue
        ks = g.K.to_numpy()
        kp, wp, kn, wn = budgets(ks, g.phi.to_numpy(), g.nll.to_numpy(), protocol)
        span = float(g.nll.iloc[0] - g.nll.iloc[-1])
        rows.append({"corpus": label, "dataset": key, "n_train_seeds": n,
                     "clinical": key in CLINICAL, "protocol": protocol,
                     "K95_phi": kp, "winner_phi": wp,
                     "K95_nll": kn, "winner_nll": wn,
                     "ratio": kn / kp if kp else np.nan,
                     "phi_K1": float(g.phi.iloc[0]),
                     "phi_Kmax": float(g.phi.iloc[-1]),
                     "nll_span": span,
                     "nll_span_over_sem": span / float(g.nll_sem.mean())})
    return pd.DataFrame(rows)


def width_table(protocol="direct"):
    """Part 2's capacity ladder: is either budget a property of the checkpoint?"""
    rows = []
    for w in (64, 128, 256):
        g, n = _pool(f"rk_mimic_head{w}_s*.csv")
        if g is None or g.nll.isna().any():
            continue
        ks = g.K.to_numpy()
        kp, wp, kn, wn = budgets(ks, g.phi.to_numpy(), g.nll.to_numpy(), protocol)
        rows.append({"head_width": w, "n_train_seeds": n, "protocol": protocol,
                     "K95_phi": kp, "winner_phi": wp,
                     "K95_nll": kn, "winner_nll": wn,
                     "ratio": kn / kp if kp else np.nan,
                     "phi_K1": float(g.phi.iloc[0]),
                     "phi_Kmax": float(g.phi.iloc[-1]),
                     "nll_span": float(g.nll.iloc[0] - g.nll.iloc[-1])})
    return pd.DataFrame(rows)


def band_table(ladders, nllbands, protocol="direct"):
    """One row per visit-length band with both budgets, matched band for band.

    ``m`` is the phi ladder's band mean wherever the band exists there, so the
    two instruments are regressed against the *same* x and any difference in the
    fit is a difference in the response.
    """
    phi_rows, keff = {}, {}
    for f in ladders:
        ds = re.sub(r"^e13_mladder_", "", Path(f).stem)
        df = pd.read_csv(f)
        if "K_eff" in df.columns:
            for band, k in df.groupby("band").K_eff.max().items():
                keff[(ds, band)] = float(k)
        for band, g in df.groupby("band"):
            agg = (g.groupby("K")
                    .agg(q=("cooccur_pearson_phi", "mean"),
                         m=("m_band_mean", "first")).reset_index().sort_values("K"))
            if len(agg) < 3 or not np.isfinite(agg.q).all():
                continue
            k, w = read_budget(agg.K.to_numpy(), agg.q.to_numpy(), THRESHOLD, protocol)
            phi_rows[(ds, band)] = {"m_phi": float(agg.m.iloc[0]),
                                    "K95_phi": k, "winner_phi": w}

    nll_rows = {}
    for f in nllbands:
        df = pd.read_csv(f)
        ds = str(df.dataset.iloc[0])
        for band, g in df.groupby("band"):
            g = g.sort_values("K")
            if len(g) < 3:
                continue
            k, w = read_budget(g.K.to_numpy(), -g.nll_per_code.to_numpy(),
                               THRESHOLD, protocol)
            nll_rows[(ds, band)] = {
                "m_nll": float(g.m_band_mean.iloc[0]), "K95_nll": k,
                "winner_nll": w, "n_band_visits": int(g.n_band_visits.iloc[0]),
                "nll_span": float(g.nll_per_code.iloc[0] - g.nll_per_code.iloc[-1]),
                # The paired gain's own error bar: the same held-out visits at
                # every K, so this is what the curve is resolved against.
                "nll_span_over_sem": float(g.nll_gain_vs_k1.iloc[-1]
                                           / max(g.nll_gain_sem.iloc[-1], 1e-12)),
            }

    rows = []
    for key in sorted(set(phi_rows) | set(nll_rows)):
        ds, band = key
        r = {"dataset": ds, "band": band, "clinical": ds in CLINICAL}
        r.update(phi_rows.get(key, {}))
        r.update(nll_rows.get(key, {}))
        r["m"] = r.get("m_phi", r.get("m_nll"))
        r["matched"] = key in phi_rows and key in nll_rows
        r["max_k_eff"] = keff.get(key, np.nan)
        rows.append(r)
    b = pd.DataFrame(rows).sort_values(["dataset", "m"])
    b["ratio"] = b.K95_nll / b.K95_phi
    # Verification 14's admissibility rule, applied to both instruments: a band
    # whose fitted budget exceeds the largest effective step count it ever
    # realises is reporting a step count the schedule's own K <= m clamp makes
    # unspendable. It bites harder on the likelihood budget, because the power
    # form approaches 1 slowly and the 95% crossing is read further out.
    b["admissible_phi"] = ~(b.K95_phi > b.max_k_eff)
    b["admissible_nll"] = ~(b.K95_nll > b.max_k_eff)
    return b


def law(bands, col, label):
    sub = bands[np.isfinite(bands[col]) & (bands[col] > 0)]
    f = fit_law(sub.m, sub[col])
    lo, hi = cluster_ci(sub.rename(columns={"dataset": "corpus", col: "budget"}))
    row = {"fit": label, "n": f["n"], "a": f["a"], "b": f["b"],
           "b_lo_iid": f["b_ci"][0], "b_hi_iid": f["b_ci"][1],
           "a_lo": f["a_ci"][0], "a_hi": f["a_ci"][1],
           "b_lo_clustered": lo, "b_hi_clustered": hi,
           "rmse_log": f["rmse_log"]}
    for m in M_REPORT:
        row[f"budget_at_m_{str(m).replace('.', '_')}"] = f["a"] * m ** f["b"]
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ladders", nargs="+",
                    default=[str(EVAL / "e13_mladder_*.csv")])
    ap.add_argument("--nll-bands", nargs="+",
                    default=[str(EVAL / "nllband_*_nllbands.csv")])
    ap.add_argument("--out", default=str(EVAL / "c9_instrument.csv"))
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct")
    a = ap.parse_args(argv)

    ladders = sorted({f for p in a.ladders for f in glob.glob(p)
                      if not f.endswith("_k95.csv") and not f.endswith("_fitted.csv")
                      and "_ts" not in Path(f).stem})
    nllbands = sorted({f for p in a.nll_bands for f in glob.glob(p)})
    if not ladders or not nllbands:
        raise SystemExit(f"need both ladders and NLL bands; got "
                         f"{len(ladders)} and {len(nllbands)}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    corp = corpus_table(a.protocol)
    print(f"\n[c9] per corpus --- both budgets read the same way ({a.protocol})")
    print(corp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    corp.to_csv(out.with_name(out.stem + "_corpus.csv"), index=False)
    if a.protocol == "direct":
        # The pre-specified route's corpus budgets, kept beside the printed ones
        # so check_readability.py can assert none of them is quoted as a budget.
        corpus_table("fitted").to_csv(out.with_name(out.stem + "_corpus_fitted.csv"),
                                      index=False)

    wide = width_table(a.protocol)
    print("\n[c9] per code-head width --- MIMIC-III, two train seeds, phi pooled")
    print(wide.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    wide.to_csv(out.with_name(out.stem + "_width.csv"), index=False)

    bands = band_table(ladders, nllbands, a.protocol)
    bands.to_csv(out, index=False)
    clin = bands[bands.clinical]
    matched = clin[clin.matched]
    print(f"\n[c9] {len(clin)} clinical bands; {len(matched)} carry both instruments")
    print(matched[["dataset", "band", "m", "K95_phi", "K95_nll", "ratio",
                   "n_band_visits", "nll_span_over_sem"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    dropped = clin[~clin.matched]
    if len(dropped):
        print("\n[c9] bands with only one instrument (too few held-out visits to "
              "band the likelihood, or too few points to fit):")
        print(dropped[["dataset", "band", "m", "K95_phi", "K95_nll"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # The comparison that answers the question: same bands, same x, same fitter.
    adm = matched[matched.admissible_phi & matched.admissible_nll]
    rows = [
        law(clin, "K95_phi", "co-occurrence, all clinical bands (as printed)"),
        law(matched, "K95_phi", "co-occurrence, bands carrying both instruments"),
        law(matched, "K95_nll", "held-out likelihood, the same bands"),
    ]
    if a.protocol == "fitted":
        # Admissibility was a property of the fitted route (a fitted budget could
        # exceed the band's grid); a direct crossing never can, so the rows go.
        rows += [law(adm, "K95_phi", "co-occurrence, both budgets inside the realised K range"),
                 law(adm, "K95_nll", "held-out likelihood, the same admissible bands")]
    laws = pd.DataFrame(rows).assign(protocol=a.protocol)
    laws.to_csv(out.with_name(out.stem + "_law.csv"), index=False)
    print("\n[c9] the law under each instrument")
    print(laws.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    p, n = laws.iloc[1], laws.iloc[2]
    b_overlap = (p.b_lo_clustered <= n.b <= p.b_hi_clustered) and \
                (n.b_lo_clustered <= p.b <= n.b_hi_clustered)
    a_overlap = (p.a_lo <= n.a <= p.a_hi) and (n.a_lo <= p.a <= n.a_hi)
    verdict = ("prefactor only" if b_overlap and not a_overlap else
               "exponent too" if not b_overlap else
               "neither separably" if a_overlap else "prefactor only")
    print(f"\n[c9] exponent {p.b:.3f} -> {n.b:.3f} "
          f"(clustered {p.b_lo_clustered:.2f},{p.b_hi_clustered:.2f} vs "
          f"{n.b_lo_clustered:.2f},{n.b_hi_clustered:.2f}; overlap: {b_overlap})")
    print(f"[c9] prefactor {p.a:.3f} -> {n.a:.3f} "
          f"([{p.a_lo:.2f},{p.a_hi:.2f}] vs [{n.a_lo:.2f},{n.a_hi:.2f}]; "
          f"overlap: {a_overlap})")
    print(f"[c9] the instrument moves: {verdict.upper()}")

    if len(laws) > 4:
        ap_, an_ = laws.iloc[3], laws.iloc[4]
        print(f"[c9] on the {int(ap_.n)} bands where BOTH budgets are spendable, the "
              f"exponent is {ap_.b:.3f} vs {an_.b:.3f} "
              f"(clustered [{ap_.b_lo_clustered:.2f},{ap_.b_hi_clustered:.2f}] vs "
              f"[{an_.b_lo_clustered:.2f},{an_.b_hi_clustered:.2f}])")
    n_bad = int((~matched.admissible_nll).sum())
    print(f"[c9] {n_bad} of {len(matched)} matched bands have an inadmissible "
          f"likelihood budget against "
          f"{int((~matched.admissible_phi).sum())} for co-occurrence")

    ratios = matched.ratio.to_numpy()
    print(f"[c9] band-level ratio: median {np.median(ratios):.2f}, "
          f"range {ratios.min():.2f}-{ratios.max():.2f}")

    out.with_suffix(".json").write_text(json.dumps({
        "threshold": THRESHOLD, "protocol": a.protocol,
        "corpus": corp.to_dict("records"),
        "width": wide.to_dict("records"),
        "law": laws.to_dict("records"),
        "n_bands_clinical": int(len(clin)),
        "n_bands_matched": int(len(matched)),
        "bands_unmatched": dropped[["dataset", "band", "m"]].to_dict("records"),
        "exponent_ci_overlap": bool(b_overlap),
        "prefactor_ci_overlap": bool(a_overlap),
        "verdict": verdict,
        "n_bands_admissible_both": int(len(adm)),
        "n_inadmissible_nll": int((~matched.admissible_nll).sum()),
        "n_inadmissible_phi": int((~matched.admissible_phi).sum()),
        "band_ratio": {"median": float(np.median(ratios)),
                       "min": float(ratios.min()), "max": float(ratios.max())},
    }, indent=2))
    print(f"\n[c9] wrote {out} and its _corpus / _width / _law / .json siblings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
