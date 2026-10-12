"""Per-step fidelity of the generated code sets against real MIMIC-III (tab:fidelity).

Answers the plain question a health reader asks before any of the step-budget
results: *are the generated codes realistic?* At every step count of the grid,
on one checkpoint (train seed 0) and three generation seeds:

    rate corr., patients      the field's metric exactly as Table 1 and Figure 1(b)
                              print it (``cooccur_metrics.prevalence_pearson_patient``):
                              Pearson between real and synthetic *patient-level*
                              prevalence (fraction of patients with the code) over
                              the union of the two vocabularies
    rate corr., visits        Pearson between real and synthetic per-visit rates
                              (fraction of visits containing the code, the p_j of
                              Equation 1) over the whole training vocabulary
    rate corr., 200 codes     the same over the 200 most frequent codes, the set
                              the co-occurrence score is computed on
    co-occurrence             Equation 1 of the paper, from the top-k sweep's
                              scoring of the same cohorts (c12_topk_mimic.csv)
    codes reached             distinct codes the cohort generates, of the
                              training vocabulary; out-of-vocabulary codes are
                              impossible by construction and asserted to be 0
    codes per visit           against the real training split

The cohorts are the ones ``scripts/topk_sensitivity.py`` cached (train seed 0),
so every column of ``c14_fidelity_mimic.csv`` is computed on the same generated
visits. The *printed* table (``c14_fidelity_mimic_table.csv``) takes its rate,
co-occurrence and codes-per-visit columns from the ``rk_mimic_random_s*.csv``
sweeps instead -- the nine (train seed x generation seed) rows per step count
that Table 1, Figure 1(b) and every other MIMIC-III number in the paper are
read from -- so the table cannot disagree with them; only the vocabulary
coverage column, which needs the cohorts on disk, comes from the cache, and the
caption says so.

    ~/miniconda3/envs/longehr/bin/python paper1/scripts/make_fidelity_table.py \
        --cohort-dir <scratch>/topk_cohorts \
        --out results/eval/paper1_iclr/c14_fidelity_mimic.csv
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402


def patient_rates(subjects, code_sets):
    """dict code -> fraction of patients with >= 1 visit containing it."""
    seen = {}
    for sub, s in zip(subjects, code_sets):
        for c in set(s):
            seen.setdefault(c, set()).add(sub)
    n = max(len(set(subjects)), 1)
    return {c: len(v) / n for c, v in seen.items()}


def patient_rate_corr(real_rates, syn_rates):
    codes = sorted(set(real_rates) | set(syn_rates))
    r = np.array([real_rates.get(c, 0.0) for c in codes])
    s = np.array([syn_rates.get(c, 0.0) for c in codes])
    return float(np.corrcoef(r, s)[0, 1])


def rates(code_sets, vocab_index):
    """Fraction of visits containing each code of ``vocab_index``."""
    n = max(len(code_sets), 1)
    cnt = np.zeros(len(vocab_index))
    for s in code_sets:
        for c in set(s):
            j = vocab_index.get(c)
            if j is not None:
                cnt[j] += 1
    return cnt / n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--cohort-dir", required=True)
    ap.add_argument("--topk-csv",
                    default=str(REPO / "results/eval/paper1_iclr/c12_topk_mimic.csv"))
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--rk", default=str(REPO / "results/eval/paper1_iclr/rk_mimic_random_s*.csv"),
                    help="the sweeps the paper's MIMIC-III numbers are read from")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    df, _num, _cat, multi, seq_key, _idx = load_dataset(a.dataset, a.data_dir)
    code_col = multi[0]
    train_ids, _ = ehr_patient_split(a.dataset, df, seq_key, data_dir=a.data_dir)
    real = df[df[seq_key].astype(str).isin(set(map(str, train_ids)))]
    real_sets = [list(s) if isinstance(s, (list, tuple, set)) else ast.literal_eval(s)
                 for s in real[code_col]]
    vc = {}
    for s in real_sets:
        for c in set(s):
            vc[c] = vc.get(c, 0) + 1
    vocab = sorted(vc)
    vocab_index = {c: i for i, c in enumerate(vocab)}
    top = [c for c, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:a.top_k]]
    top_index = {c: i for i, c in enumerate(top)}
    p_real_all = rates(real_sets, vocab_index)
    pr_real = patient_rates(real[seq_key].astype(str).tolist(), real_sets)
    p_real_top = rates(real_sets, top_index)
    m_real = float(np.mean([len(set(s)) for s in real_sets]))
    print(f"[c14] real train: {len(real_sets):,} visits, {len(vocab):,} codes, "
          f"{m_real:.2f} codes/visit")

    phi = None
    if Path(a.topk_csv).exists():
        t = pd.read_csv(a.topk_csv)
        t = t[t.top_k == a.top_k]
        phi = {(int(r.K), int(r.gen_seed)): float(r.cooccur_pearson_phi)
               for _, r in t.iterrows()}

    rows = []
    for f in sorted(Path(a.cohort_dir).glob("K*_random_categorical_s*.csv")):
        m = re.match(r"K(\d+)_random_categorical_s(\d+)\.csv$", f.name)
        if not m:
            continue
        K, seed = int(m.group(1)), int(m.group(2))
        syn = pd.read_csv(f, usecols=[seq_key, code_col])
        syn_sets = [ast.literal_eval(s) for s in syn[code_col]]
        pr_syn = patient_rates(syn[seq_key].astype(str).tolist(), syn_sets)
        gen = set(c for s in syn_sets for c in s)
        oov = len(gen - set(vocab))
        assert oov == 0, f"{f.name}: {oov} codes outside the training vocabulary"
        rows.append({
            "K": K, "gen_seed": seed, "n_syn_visits": len(syn_sets),
            "rate_pearson_patient": patient_rate_corr(pr_real, pr_syn),
            "rate_pearson_all": float(np.corrcoef(p_real_all, rates(syn_sets, vocab_index))[0, 1]),
            "rate_pearson_top": float(np.corrcoef(p_real_top, rates(syn_sets, top_index))[0, 1]),
            "cooccur_pearson_phi": phi.get((K, seed), np.nan) if phi else np.nan,
            "codes_reached": len(gen), "vocab_size": len(vocab),
            "codes_reached_frac": len(gen) / len(vocab),
            "codes_per_visit": float(np.mean([len(set(s)) for s in syn_sets])),
            "codes_per_visit_real": m_real,
            "out_of_vocab": oov,
        })
    res = pd.DataFrame(rows).sort_values(["K", "gen_seed"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    cols = ["rate_pearson_patient", "rate_pearson_all", "rate_pearson_top", "cooccur_pearson_phi",
            "codes_reached", "codes_reached_frac", "codes_per_visit"]
    g = res.groupby("K")[cols].agg(["mean", "std"])
    summary = {"vocab_size": len(vocab), "codes_per_visit_real": m_real,
               "n_real_train_visits": len(real_sets),
               "per_K": {int(k): {c: {"mean": float(g.loc[k, (c, "mean")]),
                                      "sd": float(g.loc[k, (c, "std")])} for c in cols}
                         for k in g.index}}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))

    print("\n[c14] mean over generation seeds")
    print(g.xs("mean", axis=1, level=1).round(4).to_string())
    print("\n[c14] LaTeX rows (steps & rate patients & rate visits & rate 200 & co-occur & codes reached & codes/visit)")
    for k in g.index:
        r = g.loc[k]
        print(f"{k} & {r[('rate_pearson_patient','mean')]:.3f} & "
              f"{r[('rate_pearson_all','mean')]:.3f} & {r[('rate_pearson_top','mean')]:.3f} & "
              f"{r[('cooccur_pearson_phi','mean')]:.3f} & {r[('codes_reached','mean')]:,.0f} & "
              f"{r[('codes_per_visit','mean')]:.2f} \\\\")
    print(f"\n[c14] wrote {out} and {out.with_suffix('.json')}")

    # ---- the printed table: rk-sweep columns (9 rows per K) + cache coverage
    import glob
    rk = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(a.rk))])
    rk = rk[(rk.family == "categorical") & (rk.decode_order == "random")]
    agg = rk.groupby("K").agg(rate_patient=("prevalence_pearson", "mean"),
                              rate_top_visit=("prevalence_pearson_topk_visit", "mean"),
                              cooccur=("cooccur_pearson_phi", "mean"),
                              cooccur_sd=("cooccur_pearson_phi", "std"),
                              codes_per_visit=("mean_codes_syn", "mean"),
                              n_rows=("cooccur_pearson_phi", "size"))
    cov = res.groupby("K").agg(codes_reached=("codes_reached", "mean"),
                               codes_reached_sd=("codes_reached", "std"))
    tab = agg.join(cov, how="left")
    tab["vocab_size"] = len(vocab)
    tab["codes_per_visit_real"] = m_real
    tab.to_csv(out.with_name(out.stem + "_table.csv"))
    print("\n[c14] printed table (rk sweeps for rates/co-occurrence/codes per visit; cache for coverage)")
    print(tab.round(4).to_string())
    print("\n[c14] LaTeX rows: steps & rate all (patients) & rate 200 (visits) & co-occur & codes reached & codes/visit")
    for k, r in tab.iterrows():
        print(f"{int(k)} & {r.rate_patient:.3f} & {r.rate_top_visit:.3f} & {r.cooccur:.3f} & "
              f"{r.codes_reached:,.0f} & {r.codes_per_visit:.2f} \\\\")
    return 0


if __name__ == "__main__":
    sys.exit(main())
