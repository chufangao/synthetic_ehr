"""plan6 §10 C1 -- a jackknife over corpora beside the clustered bootstrap.

The exponent interval Section 4.2 quotes resamples the four corpora with
replacement. Four clusters admit only C(7, 4) = 35 distinct resamples, so this
script also refits the rule with each corpus left out in turn and forms a
jackknife interval over the four refits (Efron & Stein). Both a normal and a
t(3) interval are written; the paper prints the t(3) one, the conservative
choice.

Reads the same 28 visit-length bands the rule is fitted on (direct reading,
plan6 pass 2) and reproduces the pooled fit and the clustered bootstrap first,
so a disagreement with the printed rule would show up here.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/jackknife_corpora.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
LAW_CSV = REPO / "paper1/images/fig2_law_table.csv"
OUT_JSON = REPO / "results/eval/paper1_iclr/c15_jackknife.json"
N_BOOT = 2000
BOOT_SEED = 0
T3_975 = 3.182          # t quantile, 3 degrees of freedom, two-sided 95%
Z_975 = 1.960


def fit(x, y):
    """Unweighted least squares of log K95 on log m; returns (prefactor, exponent)."""
    b, a = np.polyfit(x, y, 1)
    return float(math.exp(a)), float(b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--law-csv", default=str(LAW_CSV))
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    a = ap.parse_args(argv)

    t = pd.read_csv(a.law_csv)
    t = t[t.source == "visit-length strata"].reset_index(drop=True)
    ds = t.dataset.to_numpy()
    x, y = np.log(t.m.to_numpy(float)), np.log(t.K95.to_numpy(float))
    corpora = sorted(set(ds))
    assert len(t) == 28 and len(corpora) == 4, (len(t), corpora)

    pre, b = fit(x, y)

    # clustered bootstrap, for the record beside the jackknife
    rng = np.random.default_rng(a.seed)
    bs = []
    while len(bs) < a.n_boot:
        pick = rng.choice(corpora, len(corpora), replace=True)
        idx = np.concatenate([np.flatnonzero(ds == c) for c in pick])
        if len(set(x[idx])) < 2:
            continue
        bs.append(fit(x[idx], y[idx])[1])
    ci_cluster = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    # leave-one-corpus-out
    loo = {}
    for c in corpora:
        keep = ds != c
        loo[c] = fit(x[keep], y[keep])[1]
    v = np.array(list(loo.values()))
    n = len(v)
    se = math.sqrt((n - 1) / n * float(np.sum((v - v.mean()) ** 2)))
    ci_t3 = [b - T3_975 * se, b + T3_975 * se]
    ci_norm = [b - Z_975 * se, b + Z_975 * se]
    n_distinct = len(list(itertools.combinations_with_replacement(range(n), n)))

    out = {
        "n_bands": int(len(t)), "corpora": corpora,
        "pooled": {"prefactor": pre, "exponent": b, "K95_at_11.82": pre * 11.82 ** b},
        "cluster_bootstrap": {"n": a.n_boot, "seed": a.seed, "ci95": ci_cluster,
                              "distinct_resamples": n_distinct},
        "leave_one_corpus_out": loo,
        "jackknife": {"se": se, "ci95_t3": ci_t3, "ci95_normal": ci_norm,
                      "all_loo_inside_cluster_ci": bool(
                          all(ci_cluster[0] <= e <= ci_cluster[1] for e in v))},
        "tab_bandsets_row": (f"\\quad Jackknife over corpora & {len(t)} & {pre:.2f} & "
                             f"{b:.2f}\\ [{ci_t3[0]:.2f}, {ci_t3[1]:.2f}] & "
                             f"{float(np.sqrt(np.mean((y - (math.log(pre) + b * x)) ** 2))):.3f} & "
                             f"{pre * 11.82 ** b:.2f} \\\\"),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"pooled {pre:.2f} m^{b:.3f}; clustered CI {ci_cluster[0]:.2f}..{ci_cluster[1]:.2f} "
          f"({n_distinct} distinct resamples)")
    for c, e in loo.items():
        print(f"  drop {c:20s} exponent {e:.3f}")
    print(f"jackknife SE {se:.3f}; t(3) CI [{ci_t3[0]:.2f}, {ci_t3[1]:.2f}]; "
          f"normal CI [{ci_norm[0]:.2f}, {ci_norm[1]:.2f}]")
    print(out["tab_bandsets_row"])
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
