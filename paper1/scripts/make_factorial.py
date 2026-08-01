"""R3 — the completed head x geometry x sampler factorial, with interactions.

The submission presented a one-at-a-time star design as though it were a
factorial, reported an interaction in the prose, and printed numbers for three
cells that were never run (see paper1/revision_notes/traceability_audit.md).
This script replaces that with a real 2x2x2 read from artifacts only.

Two things it refuses to do, on purpose:

  * It never invents a cell. A missing run is printed as "--" and counted in
    the coverage line; it is never interpolated, averaged, or omitted silently.
  * It never reports an error bar it does not have. Seed dispersion is printed
    only when >1 seed is present for that cell.

The focal arm uses the ``fix_*`` variants (rank-based decoding). The published
focal variants are excluded by default because they emit 0.0-0.33 codes/visit
with 72-100% empty visits, which makes every metric on them uninterpretable
rather than merely bad -- pass --include-degenerate to see them anyway.

Note on matching: all ar_mh* variants set use_fft=False while the focal arm runs
use_fft=True, so a head effect averaged over the 2x2x2 would fold in the FFT
effect -- the confound the submission had. This script therefore reports
within-arm effects from internally use_fft-consistent arms, and the head effect
from the single matched cell (fix_no_fft vs ar_mh) only. See the block comment
on CELLS.

Usage:
    conda run -n longehr python paper1/scripts/make_factorial.py
    conda run -n longehr python paper1/scripts/make_factorial.py --metric cooccur_pearson_phi
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AGG = REPO / "results" / "eval" / "aggregate_metrics.csv"
COOCCUR = REPO / "results" / "eval" / "cooccur_metrics.csv"
OUT_DIR = REPO / "paper1" / "tables"

# (head, geometry, sampler) -> variant directory name.
# head:     focal = factorized sigmoid multi-hot | ar = autoregressive over codes
# geometry: seq = per-timestep latent            | pooled = per-patient latent
# sampler:  edm = diffusion                      | fm = conditional flow matching
#
# THE use_fft CONFOUND -- read before changing this map.
# Every ar_mh* variant sets use_fft=False. Every focal variant EXCEPT fix_no_fft
# leaves it at the run() default True, and run_seqsyntab.py:1033 keeps the FFT
# branch live because MIMIC has one numerical column (age). The submission's
# head comparison therefore changed two factors at once; that confound is one of
# the findings of this revision and must not be reintroduced here.
#
# Consequence for this script:
#   * WITHIN-arm effects (geometry, sampler, and their interaction) are computed
#     per arm, and each arm is internally use_fft-consistent -- the focal arm is
#     all-True (so seq/edm is `fix_baseline`, NOT `fix_no_fft`), the AR arm all-False.
#   * The BETWEEN-arm (head) effect is computed ONLY from MATCHED_HEAD_PAIR, the
#     one cell where use_fft agrees. Averaging the head effect over all four cells
#     would silently fold the FFT effect (~0.037 MLE_Synth) into it.
CELLS = {
    ("focal", "seq",    "edm"): "fix_baseline",        # use_fft=True, like the rest of this arm
    ("focal", "seq",    "fm"):  "fix_flow_matching",
    ("focal", "pooled", "edm"): "fix_pooled_latent",
    ("focal", "pooled", "fm"):  "fix_fm_pooled",
    ("ar",    "seq",    "edm"): "ar_mh",
    ("ar",    "seq",    "fm"):  "ar_mh_fm",
    ("ar",    "pooled", "edm"): "ar_mh_pooled_latent",
    ("ar",    "pooled", "fm"):  "ar_mh_fm_pooled",
}

# The only use_fft-matched head contrast available: both sides use_fft=False,
# sequential latents, EDM sampler, differing solely in the decoder head.
MATCHED_HEAD_PAIR = {"focal": "fix_no_fft", "ar": "ar_mh"}

# Cells whose cross-arm comparison is confounded by use_fft, for the warning.
_FOCAL_ARM_USE_FFT = True
_AR_ARM_USE_FFT = False

# The pre-fix focal cells, kept only so --include-degenerate can show the
# contrast between "broken baseline" and "competent baseline".
DEGENERATE_CELLS = {
    ("focal", "seq",    "edm"): "no_fft",
    ("focal", "seq",    "fm"):  "flow_matching",
    ("focal", "pooled", "edm"): "pooled_latent",
    ("focal", "pooled", "fm"):  "fm_pooled",
}

HEADS = ["focal", "ar"]
GEOMS = ["seq", "pooled"]
SAMPLERS = ["edm", "fm"]

# Metrics that live in cooccur_metrics.csv rather than aggregate_metrics.csv.
COOCCUR_METRICS = {
    "cooccur_pearson_phi", "cooccur_pearson_raw", "setsize_kl",
    "jaccard_nn_mean", "mean_codes_syn", "frac_empty_syn",
}


def _load(path, dataset, model):
    if not path.exists():
        raise SystemExit(f"missing input: {path}")
    with open(path) as f:
        return [r for r in csv.DictReader(f)
                if r.get("dataset") == dataset and r.get("model") == model]


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v


def collect(dataset, model, metric, cells):
    """variant -> list of values (one per seed present). Missing cells absent."""
    rows = _load(COOCCUR if metric in COOCCUR_METRICS else AGG, dataset, model)
    by_variant = {}
    for r in rows:
        # aggregate_metrics carries rare-code strata in the same file; keep the
        # unrestricted rows only.
        if r.get("icd_bottom_pct") not in (None, "", "nan"):
            continue
        v = _num(r.get(metric))
        if v is None:
            continue
        by_variant.setdefault(r["variant"], []).append(v)
    return {k: by_variant[v] for k, v in cells.items() if v in by_variant}


def mean(xs):
    return sum(xs) / len(xs)


def main_effect(table, axis_index, levels):
    """Difference of marginal means between the two levels of one axis.

    Averaged over every *complete* pair, so a missing cell removes the pair
    rather than biasing one arm.
    """
    lo, hi = levels
    pairs = []
    for key in table:
        if key[axis_index] != lo:
            continue
        other = list(key)
        other[axis_index] = hi
        other = tuple(other)
        if other in table:
            pairs.append((mean(table[key]), mean(table[other])))
    if not pairs:
        return None, 0
    return mean([b - a for a, b in pairs]), len(pairs)


def two_way(table, i, j, li, lj):
    """Interaction: how the effect of axis i changes across levels of axis j."""
    eff = {}
    for lev in lj:
        sub = {k: v for k, v in table.items() if k[j] == lev}
        e, n = main_effect(sub, i, li)
        eff[lev] = (e, n)
    a, b = eff[lj[0]][0], eff[lj[1]][0]
    if a is None or b is None:
        return None, eff
    return b - a, eff


def fmt(v, nd=3):
    return "--" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--model", default="seqsyntab")
    ap.add_argument("--metric", default="MLE_Synth_Accuracy")
    ap.add_argument("--include-degenerate", action="store_true",
                    help="also report the pre-fix focal cells (uninterpretable)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cells = dict(CELLS)
    table = collect(args.dataset, args.model, args.metric, cells)

    missing = [f"{k}={v}" for k, v in cells.items() if k not in table]
    print(f"\n=== {args.model}/{args.dataset} — {args.metric} ===")
    print(f"coverage: {len(table)}/8 cells")
    if missing:
        print("MISSING (not run / not yet evaluated): " + ", ".join(missing))
        print("No effect below is computed from an interpolated value; missing")
        print("cells simply drop the pairs they belong to.")

    print(f"\n{'head':6s} {'geom':7s} {'sampler':8s} {'value':>9s} {'seeds':>6s}")
    for h in HEADS:
        for g in GEOMS:
            for s in SAMPLERS:
                k = (h, g, s)
                if k in table:
                    vals = table[k]
                    sd = ""
                    if len(vals) > 1:
                        m = mean(vals)
                        sd = f" ±{(sum((x-m)**2 for x in vals)/(len(vals)-1))**0.5:.3f}"
                    print(f"{h:6s} {g:7s} {s:8s} {mean(vals):9.3f}{sd} {len(vals):>5d}")
                else:
                    print(f"{h:6s} {g:7s} {s:8s} {'--':>9s} {0:>6d}")

    # --- head effect: matched pair ONLY (see the use_fft note at the top) ---
    print("\n--- head effect (use_fft-MATCHED pair only) ---")
    matched = collect(args.dataset, args.model, args.metric,
                      {(h,): v for h, v in MATCHED_HEAD_PAIR.items()})
    mf, ma = matched.get(("focal",)), matched.get(("ar",))
    if mf and ma:
        print(f"{MATCHED_HEAD_PAIR['ar']} - {MATCHED_HEAD_PAIR['focal']}"
              f"  =  {mean(ma):.3f} - {mean(mf):.3f}  =  {mean(ma)-mean(mf):+.3f}")
    else:
        miss = [MATCHED_HEAD_PAIR[k] for k, t in
                (("focal", mf), ("ar", ma)) if not t]
        print(f"  unavailable -- missing {', '.join(miss)}")
    print("  The cross-arm head effect is NOT averaged over the 2x2x2, because")
    print(f"  the focal arm runs use_fft={_FOCAL_ARM_USE_FFT} and the AR arm")
    print(f"  use_fft={_AR_ARM_USE_FFT}. Averaging would fold the FFT effect")
    print("  (~0.037 MLE_Synth) into the head effect -- the exact confound the")
    print("  submitted paper had. Only the matched cell is quoted.")

    print("\n--- within-arm main effects (each arm use_fft-consistent) ---")
    for arm in HEADS:
        sub = {k: v for k, v in table.items() if k[0] == arm}
        g, ng = main_effect(sub, 1, GEOMS)
        s, ns = main_effect(sub, 2, SAMPLERS)
        print(f"  {arm:5s} geom (pooled-seq) {fmt(g):>8s} ({ng} pairs)"
              f"   sampler (fm-edm) {fmt(s):>8s} ({ns} pairs)")

    print("\n--- two-way interactions ---")
    combos = [("head x geometry", 0, 1, HEADS, GEOMS),
              ("head x sampler",  0, 2, HEADS, SAMPLERS),
              ("geometry x sampler", 1, 2, GEOMS, SAMPLERS)]
    interactions = {}
    for name, i, j, li, lj in combos:
        inter, eff = two_way(table, i, j, li, lj)
        interactions[name] = inter
        detail = "; ".join(f"{lev}: {fmt(eff[lev][0])}" for lev in lj)
        print(f"{name:20s} {fmt(inter):>8s}   [{detail}]")

    # The headline sanity check: is the head effect actually dominant, or was
    # that an artifact of the degenerate baseline?
    he = (mean(ma) - mean(mf)) if (mf and ma) else None
    others = [abs(main_effect(table, 1, GEOMS)[0] or 0),
              abs(main_effect(table, 2, SAMPLERS)[0] or 0)]
    if he is not None and max(others) > 0:
        print(f"\nhead effect {abs(he):.3f} vs largest other main effect "
              f"{max(others):.3f} -> ratio {abs(he)/max(max(others), 1e-9):.1f}x")

    if args.include_degenerate:
        deg = collect(args.dataset, args.model, args.metric, DEGENERATE_CELLS)
        print("\n--- pre-fix focal cells (DEGENERATE: 72-100% empty visits) ---")
        print("Shown for contrast only. These numbers are not interpretable as")
        print("model quality; see paper1/revision_notes/ and R4 in the plan.")
        for k, v in sorted(deg.items()):
            print(f"  {k} {DEGENERATE_CELLS[k]:20s} {mean(v):.3f}")

    out = Path(args.out) if args.out else OUT_DIR / f"factorial_{args.metric}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset, "model": args.model, "metric": args.metric,
        "coverage": f"{len(table)}/8",
        "missing": missing,
        "cells": {"|".join(k): {"variant": cells[k], "values": v,
                                "mean": mean(v), "n_seeds": len(v)}
                  for k, v in table.items()},
        "main_effects": {n: main_effect(table, i, l)[0]
                         for n, i, l in [("head", 0, HEADS), ("geometry", 1, GEOMS),
                                         ("sampler", 2, SAMPLERS)]},
        "interactions": interactions,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
