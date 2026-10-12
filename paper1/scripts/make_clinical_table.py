"""C1 --- the category-count statistic, read family-matched and both ways.

`e24_downstream_mimic.csv` carries a per-patient count of how many distinct
disease categories a patient's record contains, and that column orders the
generators *backwards*: it is best for the one-shot arm that destroys every
combination. That is the point --- a count of categories is a linear function of
the per-category rates, so it is blind to combinations by construction.

Two traps have to be cleared before the ordering can be printed, and this script
clears both.

**Family matching.** The cohort directory carries the decode family in its name.
At K=1 both a Bernoulli and a categorical cohort exist; K=4 and K=39 exist only
as categorical. Averaging all six K=1 rows mixes two arms the paper reports
separately on purpose, which is the same class of confound the paper is built to
remove. Every aggregate here is emitted per family, and the "matched" view keeps
only the family present at every K.

**Index definition.** The number on disk is ``groupby(pid).n.max()`` --- a
per-visit maximum over a patient's visits, not a union over their record. The
model under-generates cross-visit repetition, so the union definition is where
the ordering could flip. Both are computed.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/make_clinical_table.py \
        --cohorts results/cohorts/mimic --dataset mimic \
        --out results/eval/paper1_iclr/c1_clinical_mimic.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
from e24_downstream import (GROUPS, association_rule_recall, group_matrix,  # noqa: E402
                            phi_pairs)
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402

COHORT_RE = re.compile(r"K(\d+)_(\w+?)_(\w+)_s(\d+)$")


def index_definitions(pids, per_visit_counts, group_hits):
    """Both readings of 'how many distinct categories does this patient carry'.

    ``per_visit_max`` is the column already on disk: score each visit, then take
    the patient's largest visit. ``record_union`` pools a patient's visits first
    and scores the union, which is the definition a chart review would use.
    """
    per_visit = pd.DataFrame({"pid": pids, "n": per_visit_counts}) \
        .groupby("pid").n.max()
    union = pd.DataFrame(group_hits)
    union["pid"] = pids
    union = union.groupby("pid").max().sum(axis=1)
    return {"per_visit_max": per_visit.to_numpy(),
            "record_union": union.to_numpy()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohorts", required=True)
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from scipy import stats as st

    df, _n, _c, mc, sk, _si = load_dataset(a.dataset, Path(a.data_dir))
    code_col = mc[0]
    tr_ids, _ = ehr_patient_split(a.dataset, df, sk, data_dir=Path(a.data_dir))
    train = df[df[sk].astype(str).isin(set(map(str, tr_ids)))]
    real_sets = [set(map(str, x)) for x in train[code_col]]
    real_B, names = group_matrix(real_sets, GROUPS)
    real_phi, real_prev = phi_pairs(real_B, names)
    real_idx = index_definitions(train[sk].astype(str).to_numpy(),
                                 real_B.sum(1), real_B)
    print(f"[c1] {a.dataset}: {len(real_sets)} train visits, "
          f"{len(real_idx['per_visit_max'])} patients; real mean index "
          f"per-visit-max {real_idx['per_visit_max'].mean():.4f}, "
          f"record-union {real_idx['record_union'].mean():.4f}", flush=True)

    rows = []
    for d in sorted(Path(a.cohorts).iterdir()):
        f = d / "synth.csv"
        m = COHORT_RE.match(d.name)
        if not f.exists() or not m:
            continue
        K, order, family, seed = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
        syn = pd.read_csv(f)
        syn[code_col] = syn[code_col].map(cm._parse_codes)
        syn_B, _ = group_matrix([set(map(str, x)) for x in syn[code_col]], names and GROUPS)
        syn_phi, syn_prev = phi_pairs(syn_B, names)
        syn_idx = index_definitions(syn[sk].astype(str).to_numpy(), syn_B.sum(1), syn_B)

        pv = [(real_phi[k], syn_phi[k]) for k in real_phi
              if np.isfinite(real_phi[k]) and np.isfinite(syn_phi[k])]
        rp = np.array([x[0] for x in pv]); sp = np.array([x[1] for x in pv])
        prev_keys = [k for k in real_prev if real_prev[k] > 0 and syn_prev.get(k, 0) > 0]

        row = {"K": K, "decode_order": order, "family": family, "gen_seed": seed,
               "dataset": a.dataset,
               "named_pair_phi_pearson": float(np.corrcoef(rp, sp)[0, 1]),
               "group_prevalence_pearson": float(np.corrcoef(
                   [real_prev[k] for k in prev_keys],
                   [syn_prev[k] for k in prev_keys])[0, 1]),
               "assoc_rule_recall": association_rule_recall(real_B, syn_B, names)}
        for defn in ("per_visit_max", "record_union"):
            row[f"index_ks_{defn}"] = float(
                st.ks_2samp(real_idx[defn], syn_idx[defn]).statistic)
            row[f"index_mean_syn_{defn}"] = float(syn_idx[defn].mean())
            row[f"index_mean_real_{defn}"] = float(real_idx[defn].mean())
        rows.append(row)
        print(f"[c1] K={K:<3} {family:<12} s{seed}  "
              f"KS(per-visit-max)={row['index_ks_per_visit_max']:.4f}  "
              f"KS(record-union)={row['index_ks_record_union']:.4f}  "
              f"pair-phi={row['named_pair_phi_pearson']:.4f}", flush=True)

    res = pd.DataFrame(rows).sort_values(["K", "family", "gen_seed"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    # Family matching: keep only families present at every K, and say which.
    present = {fam: set(g.K) for fam, g in res.groupby("family")}
    all_k = set(res.K)
    matched = sorted(f for f, ks in present.items() if ks == all_k)
    print(f"\n[c1] families by K: "
          + "; ".join(f"{f}={sorted(ks)}" for f, ks in present.items()))
    print(f"[c1] matched family(ies) across all K: {matched}")

    metrics = ["index_ks_per_visit_max", "index_ks_record_union",
               "index_mean_syn_per_visit_max", "index_mean_syn_record_union",
               "named_pair_phi_pearson", "assoc_rule_recall"]
    for label, sub in (("MATCHED (%s)" % ",".join(matched),
                        res[res.family.isin(matched)]),
                       ("POOLED (mixes families at K=1)", res)):
        g = sub.groupby("K")[metrics].agg(["mean", "std"])
        print(f"\n[c1] {label}")
        print(g.to_string(float_format=lambda x: f"{x:.4f}"))

    # Per-seed values for the matched family: the ordering claim is a ~2 sigma
    # effect, so whether individual seeds invert is part of the claim.
    mt = res[res.family.isin(matched)]
    print("\n[c1] per-seed, matched family "
          "(KS per-visit-max; lower = closer to real)")
    print(mt.pivot_table(index="gen_seed", columns="K",
                         values="index_ks_per_visit_max")
            .to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n[c1] per-seed, matched family (KS record-union)")
    print(mt.pivot_table(index="gen_seed", columns="K",
                         values="index_ks_record_union")
            .to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\n[c1] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
