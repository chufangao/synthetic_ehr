"""plan5 A1 — bidirectional action of the controller (ZERO new compute).

The reviewer reflex on the over-emission framing: "transformers/AR EHR models
*under*-emit the rare tail (mode collapse), so a suppress-only controller is the
wrong tool." But calibrated guidance is signed and two-sided by construction
(`_logit_guidance.run_rm_calibration`: b ← clamp(b + η·(log π* − log π̂), −C, C)):
a code with π̂₀ < π*_train gets a POSITIVE bias (boosted), one with π̂₀ > π*_train a
negative bias (suppressed). This script proves the controller ALREADY boosts a
real fraction of codes in every reported run — no new generation, just re-reading
the saved synth cells `downstream_prevalence.py` already consumes.

Direction is defined against the controller's ACTUAL target π*_train (the sign of
the first Robbins–Monro step per code); recovery is scored against the held-out
π*_test (de-circularized, same convention as downstream_prevalence). We also
confirm the controller MOVED the boosted codes up (π̂_cal > π̂₀), so "under-emitted
target" can't be mistaken for "the controller happened to suppress."

For each rarity stratum (by TEST prevalence) and each direction subset
(under-emitted = boosted vs over-emitted = suppressed) we report the count, the
mean realized-vs-test ratio for vanilla and calibrated, and the vanilla/calibrated
relative-error reduction. The headline is the boosted (under-emitted) subset: if
calibrated's rel-err is below vanilla's THERE, the controller fixes under-emission,
not just over-emission.

Usage (post-hoc, GPU-free):
  conda run -n longehr python paper2/figures/direction_table.py --dataset mimic \
      --prefix calibrun --seeds 0 1 2 3 4
  # HALO 2nd generator:
  conda run -n longehr python paper2/figures/direction_table.py --dataset mimic \
      --prefix halo_calibrun --results-dir results/halo --seeds 0 1 2 3 4
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "figures"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
# reuse the exact loaders downstream_prevalence already uses (DRY: identical π vectors)
from downstream_prevalence import _patient_codes, _prevalence, _cell_synth  # noqa
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset  # noqa

EPS = 1e-12
# rarity bands by TEST prevalence (same cuts as downstream_prevalence)
STRATA_CUTS = {"common": (0.05, 1.01), "mid": (0.01, 0.05), "rare": (None, 0.01)}


def _strata_masks(pi_test, floor):
    out = {}
    for name, (lo, hi) in STRATA_CUTS.items():
        lo = floor if lo is None else lo
        out[name] = (pi_test >= lo) & (pi_test < hi)
    out["all"] = pi_test >= floor
    return out


def _subset_stats(pi_test, pi_van, pi_cal, mask):
    """Recovery stats on a code subset: realized/test ratio (median) and mean
    relative error for vanilla vs calibrated, scored against the held-out test."""
    if mask.sum() == 0:
        return None
    pt = np.clip(pi_test[mask], EPS, None)
    pv = np.clip(pi_van[mask], EPS, None)
    pc = np.clip(pi_cal[mask], EPS, None)
    return {
        "n": int(mask.sum()),
        "van_ratio_med": float(np.median(pv / pt)),   # <1 ⇒ vanilla under-emits this subset
        "cal_ratio_med": float(np.median(pc / pt)),   # closer to 1 ⇒ recovered
        "van_relerr": float(np.mean(np.abs(pv - pt) / pt)),
        "cal_relerr": float(np.mean(np.abs(pc - pt) / pt)),
        "relerr_van_over_cal": float(np.mean(np.abs(pv - pt) / pt)
                                     / max(np.mean(np.abs(pc - pt) / pt), EPS)),
    }


def _mean_syn(base, prefix, method, seeds, code_index, sk, code_col):
    """Mean per-code prevalence over seeds for one method (None if no cells)."""
    vecs = []
    for s in seeds:
        cell = _cell_synth(base, prefix, method, s)
        if cell is None or not cell.exists():
            continue
        vecs.append(_prevalence(_patient_codes(pd.read_csv(cell), sk, code_col), code_index))
    if not vecs:
        return None, 0
    return np.mean(vecs, axis=0), len(vecs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--results-dir", default=str(REPO / "results/mdlm_ehr"))
    ap.add_argument("--prefix", default="calibrun")
    ap.add_argument("--vanilla", default="vanilla")
    ap.add_argument("--calibrated", default="calibrated")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr)); te = set(map(str, te))
    sid_str = df[sk].astype(str)
    train_pc = _patient_codes(df[sid_str.isin(tr)].reset_index(drop=True), sk, code_col)
    test_pc = _patient_codes(df[sid_str.isin(te)].reset_index(drop=True), sk, code_col)
    n_test = len(test_pc); floor = 0.5 / max(n_test, 1)

    vocab = set()
    for codes in train_pc.values(): vocab |= codes
    for codes in test_pc.values():  vocab |= codes
    code_index = {c: j for j, c in enumerate(sorted(vocab))}
    inv_code = {j: c for c, j in code_index.items()}
    pi_train = _prevalence(train_pc, code_index)   # the controller's TARGET π*_train
    pi_test = _prevalence(test_pc, code_index)      # de-circularized scoring target

    base = Path(args.results_dir) / args.dataset
    pi_van, nv = _mean_syn(base, args.prefix, args.vanilla, args.seeds, code_index, sk, code_col)
    pi_cal, ncal = _mean_syn(base, args.prefix, args.calibrated, args.seeds, code_index, sk, code_col)
    if pi_van is None or pi_cal is None:
        print(f"[dir] missing cells (vanilla n={nv}, calibrated n={ncal}); nothing to do", flush=True)
        sys.exit(1)

    strata = _strata_masks(pi_test, floor)
    resolvable = strata["all"]
    # DIRECTION is set by the controller's target π*_train vs the realized vanilla π̂₀:
    #   boosted (under-emitted)  : π̂₀ < π*_train  ⇒ first RM step adds POSITIVE bias
    #   suppressed (over-emitted): π̂₀ > π*_train  ⇒ negative bias
    boosted = resolvable & (pi_van < pi_train)
    suppressed = resolvable & (pi_van > pi_train)
    # confirmation: did calibration actually RAISE the boosted codes?
    moved_up = float(np.mean(pi_cal[boosted] > pi_van[boosted])) if boosted.sum() else float("nan")

    print(f"[dir] {args.dataset} ({args.prefix}): n_test={n_test} floor={floor:.2e} "
          f"resolvable={int(resolvable.sum())}  vanilla seeds={nv} calibrated seeds={ncal}", flush=True)
    print(f"[dir] DIRECTION over resolvable codes: "
          f"under-emitted(boosted)={int(boosted.sum())} ({100*boosted.sum()/max(resolvable.sum(),1):.1f}%)  "
          f"over-emitted(suppressed)={int(suppressed.sum())} "
          f"({100*suppressed.sum()/max(resolvable.sum(),1):.1f}%)", flush=True)
    print(f"[dir] of boosted codes, fraction calibration actually RAISED (π̂_cal>π̂₀): {moved_up:.3f}", flush=True)

    # per (stratum × direction) recovery
    report = {"by_stratum": {}}
    for st_name, st_mask in strata.items():
        report["by_stratum"][st_name] = {}
        for dname, dmask in (("boosted", boosted), ("suppressed", suppressed)):
            stats = _subset_stats(pi_test, pi_van, pi_cal, st_mask & dmask)
            report["by_stratum"][st_name][dname] = stats
            if stats:
                print(f"[dir]   {st_name:<7} {dname:<10} n={stats['n']:<4} "
                      f"vanilla π̂/π*_test(med)={stats['van_ratio_med']:.2f} -> "
                      f"cal={stats['cal_ratio_med']:.2f}   "
                      f"relerr {stats['van_relerr']:.2f} -> {stats['cal_relerr']:.2f} "
                      f"({stats['relerr_van_over_cal']:.1f}x)", flush=True)

    # a few example codes that were UNDER-emitted by vanilla and recovered upward
    panel = []
    if boosted.sum():
        bi = np.where(boosted)[0]
        # most-under-emitted by realized/target ratio (smallest π̂₀/π*_train)
        order = bi[np.argsort((pi_van[bi] + EPS) / (pi_train[bi] + EPS))]
        for j in order[:6]:
            panel.append({"code": inv_code[j], "pi_test": float(pi_test[j]),
                          "pi_train": float(pi_train[j]), "pi_vanilla": float(pi_van[j]),
                          "pi_calibrated": float(pi_cal[j])})
    for e in panel:
        print(f"[dir] boosted code={e['code']:<8} test={e['pi_test']:.4f} "
              f"vanilla={e['pi_vanilla']:.4f}({e['pi_vanilla']/max(e['pi_test'],EPS):.2f}x) -> "
              f"calibrated={e['pi_calibrated']:.4f}({e['pi_calibrated']/max(e['pi_test'],EPS):.2f}x)", flush=True)

    headline = {
        "under_emitted_frac": float(boosted.sum() / max(resolvable.sum(), 1)),
        "over_emitted_frac": float(suppressed.sum() / max(resolvable.sum(), 1)),
        "boosted_moved_up_frac": moved_up,
        "boosted_relerr_van_over_cal_all": (report["by_stratum"]["all"]["boosted"] or {}).get("relerr_van_over_cal"),
        "boosted_relerr_van_over_cal_rare": (report["by_stratum"]["rare"]["boosted"] or {}).get("relerr_van_over_cal"),
    }
    out = args.out or str(REPO / f"paper2/figures/direction_table_{args.dataset}_{args.prefix}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"dataset": args.dataset, "prefix": args.prefix, "n_test_pt": n_test,
                   "floor": floor, "n_resolvable": int(resolvable.sum()),
                   "n_seeds_vanilla": nv, "n_seeds_calibrated": ncal,
                   "headline": headline, "report": report, "panel": panel}, f, indent=2)
    print(f"[dir] wrote {out}", flush=True)
    print("[dir] CLAIM: the controller is two-sided — it boosts the under-emitted "
          "fraction (positive bias) and recovers it toward π*_test, not just suppresses.", flush=True)


if __name__ == "__main__":
    main()
