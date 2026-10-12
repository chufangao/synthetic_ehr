"""A4 --- does the top-k code restriction move the step budget, or only the level?

Question (plan5_reviews2.md Part II, A4 / reviewer W8, Q7--Q8): the
co-occurrence criterion is scored over the 200 most frequent codes of the real
training split. Restricting the code set can change the *level* of phi at
every K without changing where the curve saturates; the reviewer asks for K95
at 100, 200 and 500 codes on MIMIC-III.

Protocol. One any-order checkpoint (train seed 0), the full K grid of
``_schedule.k_grid`` ({1..8, 16, 32, 39} on MIMIC-III), categorical family,
random decode order, the real training split's patient count, three
generation seeds. Every cohort is generated once and scored three times,
against a top-k reference built by ``rk_estimator.real_reference`` for each
top_k --- the same code path every ``rk_*.csv`` in the paper was scored by,
including the three-rep self-scramble floor. The budget is read off the
seed-mean phi curve with ``refit_threshold.budget_from_fit`` (the three
pre-specified saturating forms, winner by RMSE, threshold 0.95 on a dense
grid; never a raw crossing), and again per seed for a spread.

The cohorts are cached under ``--cohort-dir`` so a re-run with a different
top-k list re-scores without regenerating.

    CUDA_VISIBLE_DEVICES=6 ~/miniconda3/envs/longehr/bin/python \
        paper1/scripts/topk_sensitivity.py \
        --out results/eval/paper1_iclr/c12_topk_mimic.csv \
        --cohort-dir <scratch>/topk_cohorts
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

import run_anyorder as ao                                              # noqa: E402
from _schedule import k_grid                                           # noqa: E402
from refit_threshold import read_budget                                # noqa: E402

PROTOCOL = "direct"      # plan6 pass 2; --protocol fitted gives the pre-specified route
from rk_estimator import _EvalArgs, real_reference, score_cohort       # noqa: E402

THETA = 0.95


def load_or_generate(path, model, codec, n_pat, K, seed, dev, batch_size, hw):
    """The cohort for (K, seed): from the cache if present, else sampled and cached."""
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        syn = pd.read_csv(path)
        wall = json.loads(meta.read_text()).get("gen_wall_sec", float("nan"))
        return syn, wall, True
    t0 = time.time()
    syn = ao.generate(model, codec, n_pat, K, device=dev, seed=seed,
                      decode_order="random", family="categorical",
                      batch_size=batch_size, history_window=hw, progress=False)
    wall = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    syn.to_csv(path, index=False)
    meta.write_text(json.dumps({"K": K, "seed": seed, "family": "categorical",
                                "decode_order": "random", "n_patients": n_pat,
                                "gen_wall_sec": wall}))
    return syn, wall, False


def budgets(df, col):
    """K95 per top_k off the seed-mean curve and off each seed's own curve."""
    out = []
    for tk, g in df.groupby("top_k"):
        agg = g.groupby("K")[col].agg(["mean", "std"]).reset_index().sort_values("K")
        k_mean, winner = read_budget(agg.K.to_numpy(), agg["mean"].to_numpy(), THETA, PROTOCOL)
        per_seed = {}
        for s, gs in g.groupby("gen_seed"):
            gs = gs.sort_values("K")
            k_s, w_s = read_budget(gs.K.to_numpy(), gs[col].to_numpy(), THETA, PROTOCOL)
            per_seed[int(s)] = (k_s, w_s)
        ks = np.array([v[0] for v in per_seed.values()], float)
        out.append({"top_k": int(tk), "K95_seedmean": k_mean, "winner_seedmean": winner,
                    "K95_perseed_mean": float(np.nanmean(ks)),
                    "K95_perseed_sd": float(np.nanstd(ks, ddof=1)) if len(ks) > 1 else float("nan"),
                    "per_seed": per_seed,
                    "q_K1": float(agg["mean"].iloc[0]), "q_K1_sd": float(agg["std"].iloc[0]),
                    "q_Kmax": float(agg["mean"].iloc[-1]), "q_Kmax_sd": float(agg["std"].iloc[-1]),
                    "Kmax": int(agg.K.iloc[-1])})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=str(REPO / "results/anyorder/mimic/random_s0/checkpoint.pt"))
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--out", default=str(REPO / "results/eval/paper1_iclr/c12_topk_mimic.csv"))
    ap.add_argument("--cohort-dir", required=True,
                    help="Cache for the generated cohorts (NOT results/cohorts).")
    ap.add_argument("--top-ks", type=int, nargs="*", default=[100, 200, 500])
    ap.add_argument("--gen-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--ks", type=int, nargs="*", default=None,
                    help="K grid; default k_grid(codec.m_max).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct")
    a = ap.parse_args(argv)
    global PROTOCOL
    PROTOCOL = a.protocol

    t_start = time.time()
    dev = a.device
    model, codec, ck = ao.load_model(a.ckpt, dev)
    assert ck["train"]["dataset"] == a.dataset, (ck["train"]["dataset"], a.dataset)
    hw = ck["train"].get("history_window")
    data_dir = Path(a.data_dir)

    refs = {}
    for tk in a.top_ks:
        refs[tk] = real_reference(a.dataset, data_dir, tk)
        rt, _rtest, code_index, _ref, _sk, _cc = refs[tk]
        print(f"[topk] reference top_k={tk}: {len(code_index)} codes, real train "
              f"{len(rt)} visits / {rt.n_patients()} patients", flush=True)
    real_train = refs[a.top_ks[0]][0]
    n_pat = real_train.n_patients()
    ks = a.ks or k_grid(codec.m_max)
    eval_args = _EvalArgs(self_scramble=True, self_scramble_reps=3)
    print(f"[topk] {a.dataset} ckpt={a.ckpt} V={codec.n_codes} m_max={codec.m_max} "
          f"K grid={ks} n_patients={n_pat} gen seeds={a.gen_seeds} top_ks={a.top_ks}",
          flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cohort_dir = Path(a.cohort_dir)
    rows = []
    for seed in a.gen_seeds:
        for K in ks:
            path = cohort_dir / f"K{K}_random_categorical_s{seed}.csv"
            syn, wall, cached = load_or_generate(path, model, codec, n_pat, K, seed, dev,
                                                 a.batch_size, hw)
            msg = []
            for tk in a.top_ks:
                rt, _rtest, code_index, ref, seq_key, code_col = refs[tk]
                t0 = time.time()
                r = score_cohort(syn, rt, code_index, ref, seq_key, code_col, eval_args,
                                 np.random.default_rng(seed))
                r.update(top_k=tk, K=K, gen_seed=seed, family="categorical",
                         decode_order="random", gen_wall_sec=wall, cohort_cached=cached,
                         score_wall_sec=time.time() - t0, dataset=a.dataset,
                         ckpt=str(a.ckpt), n_patients=n_pat)
                rows.append(r)
                msg.append(f"top{tk}: phi={r['cooccur_pearson_phi']:.4f} "
                           f"gain={r['phi_gain_over_selfscramble']:.4f}")
            print(f"[topk] s{seed} K={K:<3} codes/visit={rows[-1]['mean_codes_syn']:.2f} "
                  f"gen {wall:.0f}s{' (cached)' if cached else ''} | " + " | ".join(msg),
                  flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    lead = ["top_k", "K", "gen_seed", "family", "decode_order", "cooccur_pearson_phi",
            "phi_gain_over_selfscramble", "prevalence_pearson", "mean_codes_syn", "n_syn_visits"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    df.to_csv(out, index=False)
    print(f"[topk] wrote {out} ({len(df)} rows)", flush=True)

    # -- budgets ----------------------------------------------------------------
    b_phi = budgets(df, "cooccur_pearson_phi")
    b_gain = {b["top_k"]: b for b in budgets(df, "phi_gain_over_selfscramble")}
    k95_rows, js = [], {}
    for b in b_phi:
        tk = b["top_k"]
        g = b_gain[tk]
        row = {"top_k": tk, "K95_phi": b["K95_seedmean"], "winner_phi": b["winner_seedmean"],
               "K95_phi_perseed_mean": b["K95_perseed_mean"],
               "K95_phi_perseed_sd": b["K95_perseed_sd"],
               "K95_gain": g["K95_seedmean"], "winner_gain": g["winner_seedmean"],
               "K95_gain_perseed_mean": g["K95_perseed_mean"],
               "K95_gain_perseed_sd": g["K95_perseed_sd"],
               "phi_K1": b["q_K1"], "phi_K1_sd": b["q_K1_sd"],
               "phi_Kmax": b["q_Kmax"], "phi_Kmax_sd": b["q_Kmax_sd"], "Kmax": b["Kmax"],
               "n_gen_seeds": len(b["per_seed"])}
        for s, (k_s, w_s) in b["per_seed"].items():
            row[f"K95_phi_s{s}"] = k_s
            row[f"winner_phi_s{s}"] = w_s
        k95_rows.append(row)
        js[str(tk)] = {
            "K95_phi_seedmean": b["K95_seedmean"], "winner_phi": b["winner_seedmean"],
            "K95_phi_per_seed": {str(s): {"K95": v[0], "winner": v[1]}
                                 for s, v in b["per_seed"].items()},
            "K95_phi_perseed_mean": b["K95_perseed_mean"],
            "K95_phi_perseed_sd": b["K95_perseed_sd"],
            "K95_gain_seedmean": g["K95_seedmean"], "winner_gain": g["winner_seedmean"],
            "K95_gain_per_seed": {str(s): {"K95": v[0], "winner": v[1]}
                                  for s, v in g["per_seed"].items()},
            "phi_K1": b["q_K1"], "phi_K1_sd": b["q_K1_sd"],
            "phi_Kmax": b["q_Kmax"], "phi_Kmax_sd": b["q_Kmax_sd"], "Kmax": b["Kmax"],
            "phi_curve_seedmean": {str(int(K)): float(v) for K, v in
                                   df[df.top_k == tk].groupby("K").cooccur_pearson_phi.mean().items()},
        }
    k95 = pd.DataFrame(k95_rows)
    k95_out = out.with_name(out.stem + "_k95.csv")
    k95.to_csv(k95_out, index=False)
    print(f"[topk] wrote {k95_out}")

    summary = {"dataset": a.dataset, "ckpt": str(a.ckpt), "train_seed": ck["train"]["seed"],
               "gen_seeds": a.gen_seeds, "K_grid": [int(k) for k in ks], "top_ks": a.top_ks,
               "n_patients": int(n_pat), "family": "categorical", "decode_order": "random",
               "theta": THETA, "estimator": "refit_threshold.budget_from_fit "
               "(coverage / power / exponential, winner by RMSE, dense grid)",
               "per_top_k": js, "wall_sec": time.time() - t_start}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"[topk] wrote {out.with_suffix('.json')}")

    print(f"\n[topk] K95 against top_k  ({a.dataset}, train seed {ck['train']['seed']}, "
          f"{len(a.gen_seeds)} gen seeds, theta={THETA})")
    print(f"       {'top_k':>6} {'K95(phi,seed-mean)':>19} {'form':>12} "
          f"{'K95 per-seed mean+-sd':>24} {'K95(gain)':>10} {'phi@K=1':>9} {'phi@K=39':>9}")
    for r in k95_rows:
        print(f"       {r['top_k']:>6} {r['K95_phi']:>19.3f} {r['winner_phi']:>12} "
              f"{r['K95_phi_perseed_mean']:>12.3f} +- {r['K95_phi_perseed_sd']:.3f}   "
              f"{r['K95_gain']:>10.3f} {r['phi_K1']:>9.4f} {r['phi_Kmax']:>9.4f}")
    print(f"[topk] total wall {time.time()-t_start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
