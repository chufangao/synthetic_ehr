"""B1 --- score the cached vocabulary-ladder cohorts per visit-length band at
100 / 200 / 500 scored codes, so the rule can carry a coverage term.

Reads the cohorts ``topk_sensitivity.py`` cached under ``--cohort-dir``
(``K<K>_random_categorical_s<seed>.csv`` + ``.json``) and scores each one the
way ``tools/e13_strata.py --mode visit-length`` scores a freshly generated
cohort: the same eight bands, the same real-train band reference, the held-out
band reference where the band has at least 50 held-out visits, and the same
``cooccur_metrics.evaluate``. No GPU, no generation.

Writes
  <out>.csv        one row per (top_k, band, K, gen_seed), e13 layout + ``top_k``
  <out>_k95.csv    one row per (top_k, band): direct budget off the seed-mean
                   curve (make_recovery_tables.direct), train and held-out

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/vocab_band_ladder.py \
        --dataset mimic_iv --cohort-dir results/scratch_topk_cohorts/mimic_iv \
        --out results/eval/paper1_iclr/c22_vladder_mimic_iv.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for sub in ("src", "paper1/code", "paper1/tools", "paper1/scripts"):
    sys.path.insert(0, str(REPO / sub))

import cooccur_metrics as cm                                            # noqa: E402
from _schedule import block_sizes                                      # noqa: E402
from make_recovery_tables import direct                                # noqa: E402
from rk_estimator import DEFAULT_LEN_BANDS, _EvalArgs, real_reference   # noqa: E402


def _restrict(corpus, lo, hi):
    idx = np.flatnonzero((corpus.sizes >= lo) & (corpus.sizes <= hi))
    return corpus.take(idx)


def _k95(g, col):
    q = g.groupby("K")[col].mean().sort_index()
    if len(q) < 3 or not np.isfinite(q).all() or abs(q.iloc[-1] - q.iloc[0]) < 1e-9:
        return float("nan"), float("nan"), float("nan")
    r = (q - q.iloc[0]) / (q.iloc[-1] - q.iloc[0])
    return direct(r.index.values, r.values, 0.95), float(q.iloc[0]), float(q.iloc[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cohort-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--top-ks", type=int, nargs="*", default=[100, 200, 500])
    ap.add_argument("--gen-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--min-band-visits", type=int, default=300)
    a = ap.parse_args(argv)

    cohort_dir = Path(a.cohort_dir)
    files = {}
    for f in sorted(cohort_dir.glob("K*_random_categorical_s*.csv")):
        m = re.match(r"K(\d+)_random_categorical_s(\d+)\.csv", f.name)
        K, s = int(m.group(1)), int(m.group(2))
        if s in a.gen_seeds and f.with_suffix(".json").exists():
            files[(K, s)] = f
    ks = sorted({K for K, _ in files})
    print(f"[vlad] {a.dataset}: {len(files)} cached cohorts, K grid {ks}", flush=True)

    refs = {tk: real_reference(a.dataset, Path(a.data_dir), tk) for tk in a.top_ks}
    real_train, real_test, _ci, _ref, seq_key, code_col = refs[a.top_ks[0]]
    ea = _EvalArgs(self_scramble=True, self_scramble_reps=3)

    band_refs = {}
    for lo, hi in DEFAULT_LEN_BANDS:
        r_band = _restrict(real_train, lo, hi)
        if len(r_band) < a.min_band_visits:
            continue
        h_band = _restrict(real_test, lo, hi)
        band_refs[(lo, hi)] = (r_band, h_band, float(r_band.sizes.mean()), {
            tk: (cm._cooccur(r_band.binary_matrix(refs[tk][2])),
                 cm._cooccur(h_band.binary_matrix(refs[tk][2])) if len(h_band) >= 50 else None)
            for tk in a.top_ks})
    print(f"[vlad] bands kept: {[f'{lo}-{hi}' for lo, hi in band_refs]}", flush=True)

    rows, t_start = [], time.time()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for (K, s), f in sorted(files.items()):
        corp = cm.Corpus.from_df(pd.read_csv(f), seq_key, code_col)
        wall = json.loads(f.with_suffix(".json").read_text()).get("gen_wall_sec", float("nan"))
        for (lo, hi), (r_band, h_band, m_mean, per_tk) in band_refs.items():
            t = _restrict(corp, lo, hi)
            if len(t) < a.min_band_visits:
                continue
            k_eff = float(np.mean([len(block_sizes(int(x), K)) for x in t.sizes]))
            for tk in a.top_ks:
                code_index = refs[tk][2]
                ref_b, ref_h = per_tk[tk]
                res = cm.evaluate(r_band, ref_b, code_index, t, ea, np.random.default_rng(s))
                if ref_h is not None:
                    hres = cm.evaluate(h_band, ref_h, code_index, t, ea, np.random.default_rng(0))
                    res["cooccur_pearson_phi_holdout"] = hres["cooccur_pearson_phi"]
                    res["phi_gain_over_selfscramble_holdout"] = hres["phi_gain_over_selfscramble"]
                else:
                    res["cooccur_pearson_phi_holdout"] = float("nan")
                    res["phi_gain_over_selfscramble_holdout"] = float("nan")
                res.update(top_k=tk, band=f"{lo}-{hi}", band_lo=lo, band_hi=hi,
                           m_band_mean=m_mean, K=K, gen_seed=s, K_eff=k_eff,
                           n_real_band_visits=len(r_band), n_holdout_band_visits=len(h_band),
                           n_syn_band_visits=len(t), dataset=a.dataset, gen_wall_sec=wall,
                           family="categorical", decode_order="random")
                rows.append(res)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[vlad] K={K:<3} s{s}: {len(rows)} rows, {time.time() - t_start:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    summ = []
    for (tk, band), g in df.groupby(["top_k", "band"]):
        k_tr, q1, qm = _k95(g, "cooccur_pearson_phi")
        k_ho, h1, hm = _k95(g, "cooccur_pearson_phi_holdout")
        k_gain, _, _ = _k95(g, "phi_gain_over_selfscramble")
        summ.append({"dataset": a.dataset, "top_k": tk, "band": band,
                     "m_band_mean": float(g.m_band_mean.iloc[0]),
                     "K95_phi": k_tr, "K95_gain": k_gain, "K95_phi_holdout": k_ho,
                     "phi_K1": q1, "phi_Kmax": qm, "phi_K1_holdout": h1, "phi_Kmax_holdout": hm,
                     "max_k_eff": float(g.K_eff.max()),
                     "n_syn_band_visits": int(g.n_syn_band_visits.mean()),
                     "n_holdout_band_visits": int(g.n_holdout_band_visits.iloc[0]),
                     "protocol": "direct"})
    s = pd.DataFrame(summ).sort_values(["top_k", "m_band_mean"])
    s.to_csv(out.with_name(out.stem + "_k95.csv"), index=False)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[vlad] wrote {out} and {out.with_name(out.stem + '_k95.csv')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
