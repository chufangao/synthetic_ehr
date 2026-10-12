"""E2.8 -- the confidence-adaptive baseline (plan5 Part 4).

The rule of Section 4.2 picks K **before training** from one corpus statistic.
The obvious rival picks it **at inference** from the model's own confidence, and
until it is run neither we nor a reviewer knows who wins. E1.6/E1.7 list it as
baseline 4 and flag it as owed; this is the tool that discharges it.

What is swept
-------------
Two schedule families over the *same* checkpoint, the *same* decode family
(count-matched categorical) and the *same* cohort size, so their levels are
comparable to each other:

    fixed-K        the axis of the paper: K blocks, as even as possible
    adaptive-tau   block size emerges at decode time -- commit every code whose
                   current predictive probability clears tau (>=1, <= remaining)

Only the block *size* rule differs; the draw is Gumbel-top-b in both, so this
isolates the schedule. Nothing here is teacher-forced: unlike E1.11's confidence
*ordering*, which upper-bounds a realisable sampler because it sees the true
code set, this is a sampler that could ship.

What is compared
----------------
Both arms are plotted against **realised** steps, not nominal K, because
adaptive has no nominal K. For fixed-K the realised count is the mean over
generated visits of ``len(block_sizes(m, K))``, i.e. ``min(K, m)`` blocks; for
adaptive it is measured per visit during the decode. The two questions:

    1. at matched realised steps, does adaptive buy more phi than fixed-K?
    2. does the rule's predicted K land where adaptive lands?

    conda run -n longehr python paper1/tools/e28_adaptive.py \
        --ckpt results/anyorder/mimic/random_s0/checkpoint.pt \
        --out results/eval/paper1_iclr/e28_adaptive_mimic.csv \
        --device cuda:0 --gen-seeds 0 1 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "code"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
import run_anyorder as ao                                               # noqa: E402
from _schedule import block_sizes, k_grid                               # noqa: E402
from rk_estimator import _EvalArgs, real_reference                      # noqa: E402

# tau below ~0.005 is one-shot and above ~0.15 is fully sequential on MIMIC-III
# (measured); the grid is dense through the interesting middle.
DEFAULT_TAUS = [0.005, 0.008, 0.012, 0.016, 0.020, 0.025,
                0.030, 0.040, 0.060, 0.080, 0.120]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--ks", type=int, nargs="*", default=None)
    ap.add_argument("--no-fixed", action="store_true",
                    help="tau sweep only -- the fixed-K axis is already measured "
                         "elsewhere for every corpus but MIMIC-III, where the "
                         "matched-cohort comparison lives.")
    ap.add_argument("--taus", type=float, nargs="*", default=DEFAULT_TAUS)
    ap.add_argument("--gen-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-patients", type=int, default=None,
                    help="Override the cohort size. The realised step count is a "
                         "per-visit quantity and converges long before phi does, "
                         "so a subsample is enough for the tau->steps mapping the "
                         "leave-one-corpus-out row needs. phi from a run with this "
                         "set is NOT comparable to any other cohort size and must "
                         "not be quoted.")
    a = ap.parse_args(argv)

    model, codec, ck = ao.load_model(a.ckpt, a.device)
    dataset = ck["train"]["dataset"]
    hw = ck["train"].get("history_window")

    real_train, real_test, code_index, ref, seq_key, code_col = \
        real_reference(dataset, Path(a.data_dir), a.top_k)
    ref_h = cm._cooccur(real_test.binary_matrix(code_index)) if len(real_test) else None
    n_pat = a.n_patients or real_train.n_patients()
    sub = a.n_patients is not None
    ks = a.ks or k_grid(codec.m_max)
    ea = _EvalArgs()
    print(f"[e28] {dataset}: n_patients={n_pat}"
          f"{' (SUBSAMPLED -- steps only, phi not comparable)' if sub else ''} "
          f"fixed-K grid={ks} taus={a.taus}", flush=True)

    arms = ([] if a.no_fixed else [("fixed", float(K), K, None) for K in ks]) + \
           [("adaptive", float(t), None, t) for t in a.taus]

    rows = []
    for kind, setting, K, tau in arms:
        for s in a.gen_seeds:
            st = {}
            syn = ao.generate(model, codec, n_pat, K if K is not None else 1,
                              device=a.device, seed=s, batch_size=a.batch_size,
                              history_window=hw, progress=False,
                              adaptive_tau=tau, step_stats=st)
            corp = cm.Corpus.from_df(syn, seq_key, code_col)
            if kind == "adaptive":
                steps = np.asarray(st["steps"], dtype=float)
            else:
                # the honest realised count for a fixed schedule: a visit of
                # length m spends min(K, m) blocks, never K
                steps = np.array([len(block_sizes(int(x), K)) for x in corp.sizes],
                                 dtype=float)
            res = cm.evaluate(real_train, ref, code_index, corp, ea,
                              np.random.default_rng(s))
            if ref_h is not None:
                hres = cm.evaluate(real_test, ref_h, code_index, corp, ea,
                                   np.random.default_rng(0))
                res["cooccur_pearson_phi_holdout"] = hres["cooccur_pearson_phi"]
            res.update(schedule=kind, setting=setting, K=K, tau=tau, gen_seed=s,
                       subsampled=sub,
                       steps_mean=float(steps.mean()),
                       steps_median=float(np.median(steps)),
                       steps_p90=float(np.percentile(steps, 90)),
                       steps_max=float(steps.max()),
                       n_syn_visits=len(corp), dataset=dataset)
            rows.append(res)
            print(f"[e28] {kind:8s} setting={setting:<7g} seed={s} "
                  f"steps={steps.mean():6.2f} phi={res['cooccur_pearson_phi']:.4f} "
                  f"prev={res['prevalence_pearson']:.4f} visits={len(corp)}",
                  flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n[e28] wrote {out} ({len(df)} rows)")

    agg = (df.groupby(["schedule", "setting"])
             .agg(steps=("steps_mean", "mean"),
                  phi=("cooccur_pearson_phi", "mean"),
                  phi_sd=("cooccur_pearson_phi", "std"),
                  prev=("prevalence_pearson", "mean"))
             .reset_index().sort_values(["schedule", "steps"]))
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
