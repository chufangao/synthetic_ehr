"""plan6 §10 C3 -- does the four-step share hold at smaller cohort sizes?

The co-occurrence score has not converged in cohort size at the sizes this
paper scores (Section 3, "Protocol"), and both endpoints of the normalisation
in Equation 2 are read at one cohort size. This script re-reads the share of
the gain that four steps recover, R(4) = (phi_4 - phi_1) / (phi_39 - phi_1), on
nested subsamples of the SAME MIMIC-III cohorts at three patient counts, with
the real reference subsampled to the same patient count by the same rule, so
only cohort size moves.

Inputs are the cached cohorts under results/cohorts/mimic (K = 1, 4 and 39 at
three generation seeds; the only step counts on disk). No generation, no GPU.
The 200-code set stays the full training split's top-200, so the scored pairs
are the same at every size.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/cohort_size_sensitivity.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for sub in ("src", "paper1/code", "paper1/tools", "paper1/scripts"):
    sys.path.insert(0, str(REPO / sub))

import cooccur_metrics as cm                                            # noqa: E402
from rk_estimator import _EvalArgs, real_reference                     # noqa: E402

DATASET = "mimic"
COHORT_DIR = REPO / "results/cohorts/mimic"
OUT = REPO / "results/eval/paper1_iclr/c16_cohort_size_mimic.csv"
KS = [1, 4, 39]
GEN_SEEDS = [0, 1, 2]
FRACTIONS = [1.0, 0.5, 0.25]      # of the training patient count, nested
SUBSAMPLE_SEED = 0
TOP_K = 200


def nested_ids(ids, seed):
    """One fixed-seed shuffle of the sorted ids; a prefix of it is every subsample."""
    ids = sorted(ids, key=lambda s: (len(s), s))
    rng = np.random.default_rng(seed)
    return [ids[i] for i in rng.permutation(len(ids))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--cohort-dir", default=str(COHORT_DIR))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--ks", type=int, nargs="*", default=KS)
    ap.add_argument("--gen-seeds", type=int, nargs="*", default=GEN_SEEDS)
    ap.add_argument("--fractions", type=float, nargs="*", default=FRACTIONS)
    ap.add_argument("--subsample-seed", type=int, default=SUBSAMPLE_SEED)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    a = ap.parse_args(argv)

    t_start = time.time()
    real_train, _real_test, code_index, _ref_full, seq_key, code_col = \
        real_reference(a.dataset, Path(a.data_dir), a.top_k)
    n_full = real_train.n_patients()
    real_order = nested_ids(set(real_train.subjects.tolist()), a.subsample_seed)
    sizes = sorted({int(round(f * n_full)) for f in a.fractions}, reverse=True)
    print(f"[cohort] {a.dataset}: real train {len(real_train)} visits / {n_full} patients; "
          f"top_k={len(code_index)}; sizes={sizes}", flush=True)

    # real references, one per size, on the fixed code set
    refs = {}
    for n in sizes:
        sub = real_train.subset_by_subject(set(real_order[:n]))
        refs[n] = (sub, cm._cooccur(sub.binary_matrix(code_index)))
        print(f"[cohort] real reference at {n} patients: {len(sub)} visits", flush=True)

    eval_args = _EvalArgs(self_scramble=True, self_scramble_reps=3)
    rows = []
    for seed in a.gen_seeds:
        for K in a.ks:
            path = Path(a.cohort_dir) / f"K{K}_random_categorical_s{seed}" / "synth.csv"
            syn = pd.read_csv(path)
            tgt_full = cm.Corpus.from_df(syn, seq_key, code_col)
            syn_order = nested_ids(set(tgt_full.subjects.tolist()), a.subsample_seed)
            for n in sizes:
                sub_real, ref = refs[n]
                tgt = tgt_full.subset_by_subject(set(syn_order[:n]))
                t0 = time.time()
                r = cm.evaluate(sub_real, ref, code_index, tgt, eval_args,
                                np.random.default_rng(seed))
                r.update(K=K, gen_seed=seed, n_patients=n, frac=n / n_full,
                         n_real_visits_sub=len(sub_real), n_syn_visits_sub=len(tgt),
                         family="categorical", decode_order="random", dataset=a.dataset,
                         cohort=str(path), score_wall_sec=time.time() - t0)
                rows.append(r)
                print(f"[cohort] s{seed} K={K:<3} n={n:<6} visits real/syn "
                      f"{len(sub_real)}/{len(tgt)} phi={r['cooccur_pearson_phi']:.4f} "
                      f"gain={r['phi_gain_over_selfscramble']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)

    df = pd.DataFrame(rows)
    lead = ["n_patients", "frac", "K", "gen_seed", "cooccur_pearson_phi",
            "phi_gain_over_selfscramble", "prevalence_pearson", "n_real_visits_sub",
            "n_syn_visits_sub", "mean_codes_syn"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    df.to_csv(a.out, index=False)

    # -- R(4) per size, off the seed-mean curve and per seed ----------------------
    summary = {"dataset": a.dataset, "ks": a.ks, "gen_seeds": a.gen_seeds, "sizes": sizes,
               "n_full": int(n_full), "top_k": int(len(code_index)),
               "subsample_seed": a.subsample_seed, "per_size": {}}
    kmid, kmax = sorted(a.ks)[1], max(a.ks)
    print(f"\n[cohort] share of the gain recovered at K={kmid} by cohort size "
          f"(phi, count-matched categorical, mean over {len(a.gen_seeds)} seeds)")
    print(f"       {'patients':>8} {'visits':>7} {'phi@1':>7} {'phi@4':>7} {'phi@39':>7} "
          f"{'R(4)':>6} {'R(4) per seed':>22}")
    for n in sizes:
        g = df[df.n_patients == n]
        m = g.groupby("K").cooccur_pearson_phi.mean()
        r4 = (m[kmid] - m[1]) / (m[kmax] - m[1])
        per = []
        for s, gs in g.groupby("gen_seed"):
            ms = gs.set_index("K").cooccur_pearson_phi
            per.append(float((ms[kmid] - ms[1]) / (ms[kmax] - ms[1])))
        summary["per_size"][str(n)] = {
            "n_real_visits": int(g.n_real_visits_sub.iloc[0]),
            "phi_K1": float(m[1]), "phi_K4": float(m[kmid]), "phi_Kmax": float(m[kmax]),
            "R4_seedmean": float(r4), "R4_per_seed": per,
            "R4_perseed_sd": float(np.std(per, ddof=1)) if len(per) > 1 else float("nan"),
            "gain_K1": float(g[g.K == 1].phi_gain_over_selfscramble.mean()),
            "gain_Kmax": float(g[g.K == kmax].phi_gain_over_selfscramble.mean())}
        print(f"       {n:>8} {int(g.n_real_visits_sub.iloc[0]):>7} {m[1]:>7.4f} "
              f"{m[kmid]:>7.4f} {m[kmax]:>7.4f} {r4:>6.3f} "
              f"{' '.join(f'{p:.3f}' for p in per):>22}")
    summary["wall_sec"] = time.time() - t_start
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"[cohort] wrote {a.out} and {Path(a.out).with_suffix('.json')} "
          f"({time.time() - t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
