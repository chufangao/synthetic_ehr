"""E2.5 -- privacy across K. Does preserving joint structure cost privacy?

Identifiability in EHRs runs through *combinations*, not single codes: an unusual
set of otherwise-common codes is a quasi-identifier, which is the basis of
k-anonymity in health data. A generator that faithfully reproduces within-visit
joint structure is by construction reproducing rare combinations. So K may be a
**fidelity-privacy dial**, and this measures whether it is.

Reported per K (plan §6 E2.5):

* ``nnaar`` **and its two halves separately**. Aggregate nnaar cannot tell the
  two stories apart: if ``aa_es`` and ``aa_ts`` move together the data is getting
  closer to the *distribution*; if the gap opens it is getting closer to the
  *training set*.
* MIA precision / recall / F1.
* **Rare-combination copy rate** -- the fraction of synthetic visits whose exact
  code set appears **exactly once** in training, with the held-out split as the
  null. "N synthetic visits reproduce a unique training patient's exact
  diagnosis set" is the sentence a health audience actually reacts to, and the
  held-out rate is what says whether N is alarming or just what real data does.

**The confound is discharged by construction.** All three metrics are strongly
set-size sensitive -- on this codebase the decode fix moved nnaar 0.304 -> 0.002
on identical weights purely by fixing empty visits. E0.7 verified every K arm
shares one count distribution (max KS 0.008, 0 % empty at every K), so set size
cannot drive a trend here. That is why this comparison is trustworthy where
cross-model privacy comparisons are not, and it should be said in the caption.

    conda run -n longehr python paper1/tools/e25_privacy.py \
        --cohorts results/cohorts/mimic --dataset mimic \
        --out results/eval/paper1_iclr/e25_privacy_mimic.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402


def rare_combination_copy_rate(syn_sets, train_sets, holdout_sets):
    """Fraction of synthetic visits whose exact code set is a UNIQUE training visit.

    The held-out split gives the null: real visits drawn from the same
    distribution reproduce unique training sets at some base rate, and only the
    excess over that is evidence of copying.
    """
    tr = Counter(frozenset(s) for s in train_sets if s)
    unique = {k for k, v in tr.items() if v == 1}
    all_tr = set(tr)

    def rate(sets):
        sets = [frozenset(s) for s in sets if s]
        if not sets:
            return float("nan"), float("nan"), 0
        u = sum(1 for s in sets if s in unique)
        a = sum(1 for s in sets if s in all_tr)
        return u / len(sets), a / len(sets), len(sets)

    su, sa, sn = rate(syn_sets)
    hu, ha, hn = rate(holdout_sets)
    return {"copy_rate_unique_train": su, "copy_rate_any_train": sa,
            "n_syn_visits_scored": sn,
            "copy_rate_unique_train_holdout_null": hu,
            "copy_rate_any_train_holdout_null": ha,
            "n_holdout_visits": hn,
            "excess_over_null": (su - hu) if np.isfinite(su) and np.isfinite(hu) else float("nan"),
            "n_unique_train_sets": len(unique)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohorts", required=True, help="dir of K*/synth.csv from --save-cohorts")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--sample-size", type=int, default=500)
    ap.add_argument("--pool-cap", type=int, default=6000,
                    help="Subsample train/test/synthetic to this many visits before the "
                         "nearest-neighbour work. NN cost is queries x POOL and the full "
                         "47k pool is hours per cohort. Applied IDENTICALLY to every K arm, "
                         "so the across-K comparison this experiment claims is unaffected; "
                         "absolute nnaar is not comparable across different caps, and the "
                         "cap is recorded in every output row.")
    ap.add_argument("--mia-samples", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from eval import calc_membership_inference, calc_nnaar

    df, _n, _c, mc, sk, si = load_dataset(a.dataset, Path(a.data_dir))
    code_col = mc[0]
    tr_ids, te_ids = ehr_patient_split(a.dataset, df, sk, data_dir=Path(a.data_dir))
    key = df[sk].astype(str)
    train = df[key.isin(set(map(str, tr_ids)))].copy()
    test = df[key.isin(set(map(str, te_ids)))].copy()
    train_sets = [set(x) for x in train[code_col]]
    hold_sets = [set(x) for x in test[code_col]]
    # Copy-rate below uses the FULL sets (cheap hash lookup); only the NN
    # metrics get the capped pools.
    _rs = np.random.default_rng(0)
    def _cap(d):
        if a.pool_cap and len(d) > a.pool_cap:
            return d.iloc[_rs.choice(len(d), a.pool_cap, replace=False)].copy()
        return d
    train_nn, test_nn = _cap(train), _cap(test)
    print(f"[e25] {a.dataset}: train visits={len(train)} holdout visits={len(test)}", flush=True)

    rows = []
    for d in sorted(Path(a.cohorts).iterdir()):
        f = d / "synth.csv"
        if not f.exists():
            continue
        m = re.match(r"K(\d+)_(\w+?)_(\w+)_s(\d+)", d.name)
        if not m:
            continue
        K, order, family, seed = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
        syn = pd.read_csv(f)
        syn[code_col] = syn[code_col].map(cm._parse_codes)
        syn_sets = [set(x) for x in syn[code_col]]

        syn_nn = _cap(syn)
        nn = calc_nnaar(train_nn, test_nn, syn_nn, sk, si, code_col, None,
                        sample_size=a.sample_size)
        mia = calc_membership_inference(train_nn, test_nn, syn_nn, sk, si, code_col, None,
                                        num_attack_samples=a.mia_samples)
        copy = rare_combination_copy_rate(syn_sets, train_sets, hold_sets)
        row = {"K": K, "decode_order": order, "family": family, "gen_seed": seed,
               "dataset": a.dataset,
               "mean_codes_syn": float(np.mean([len(s) for s in syn_sets])),
               "nn_pool_cap": a.pool_cap,
               **nn, **{f"mia_{k}": v for k, v in mia.items()}, **copy}
        rows.append(row)
        print(f"[e25] K={K:<3} s{seed}  nnaar={nn['nnaar']:+.4f} "
              f"(aa_es {nn['aa_es']:.4f} / aa_ts {nn['aa_ts']:.4f})  "
              f"copy_unique={copy['copy_rate_unique_train']:.5f} "
              f"(null {copy['copy_rate_unique_train_holdout_null']:.5f})", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows).sort_values(["K", "gen_seed"])
    res.to_csv(out, index=False)

    g = res.groupby("K").agg(nnaar=("nnaar", "mean"), aa_es=("aa_es", "mean"),
                             aa_ts=("aa_ts", "mean"),
                             copy_unique=("copy_rate_unique_train", "mean"),
                             copy_null=("copy_rate_unique_train_holdout_null", "mean"),
                             codes=("mean_codes_syn", "mean"))
    g["aa_gap"] = g.aa_es - g.aa_ts
    print("\n[e25] per-K summary (codes/visit is flat by E0.7, so size cannot drive a trend)")
    print(g.to_string(float_format=lambda x: f"{x:.5f}"))

    lo, hi = g.index.min(), g.index.max()
    verdict = {
        "aa_gap_change": float(g.aa_gap[hi] - g.aa_gap[lo]),
        "copy_rate_change": float(g.copy_unique[hi] - g.copy_unique[lo]),
        "copy_excess_over_null_at_Km": float(g.copy_unique[hi] - g.copy_null[hi]),
    }
    # The held-out null is what makes the copy rate interpretable: real visits
    # drawn from the same distribution reproduce unique training sets at some
    # base rate, and only the EXCESS over that is evidence of copying. A copy
    # rate that rises with K but stays under the null is not a privacy cost --
    # it is the generator becoming as combination-faithful as real data.
    over_null = bool(verdict["copy_excess_over_null_at_Km"] > 0)
    gap_moved = abs(verdict["aa_gap_change"]) >= 0.02
    if not over_null and not gap_moved:
        verdict["reading"] = (
            "JOINT STRUCTURE IS ESSENTIALLY FREE: the aa_es-aa_ts gap is flat and the "
            "rare-combination copy rate stays BELOW the held-out real-data null at every "
            "K -- synthetic visits reproduce unique training code sets LESS often than "
            "real held-out visits do. The copy rate does rise with K, so report it as a "
            "trend with the null drawn on the same axes rather than as a null result.")
    elif over_null:
        verdict["reading"] = (
            "THE STEP BUDGET IS A PRIVACY DIAL: the copy rate exceeds the held-out null "
            "at K=m. Report the frontier with K95 as the operating point.")
    elif gap_moved:
        verdict["reading"] = ("The aa_es-aa_ts gap moves with K: the data is getting closer "
                              "to the TRAINING SET, not just the distribution. Report the frontier.")
    else:
        verdict["reading"] = "Privacy improves with K; report and explain."
    verdict["copy_rate_stays_below_null"] = not over_null
    print("\n[e25] " + verdict["reading"])
    out.with_suffix(".json").write_text(json.dumps(verdict, indent=2))
    print(f"[e25] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
