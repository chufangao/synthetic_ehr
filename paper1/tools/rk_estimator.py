"""E0.2 -- the R(K) estimator: decode at each K, score phi, score NLL.

Produces the single tidy CSV every Tier-1 figure is read off (plan_iclr.md §4).
For one checkpoint and one K grid it writes, per (K, seed, order):

  phi                     marginal-controlled co-occurrence fidelity, the
                          primary Q (tools/cooccur_metrics.py's definition)
  phi_gain_over_selfscramble  phi minus this run's own zero-dependence floor;
                          the comparable quantity when set sizes differ
  prevalence_pearson      the field's standard marginal metric, plotted BECAUSE
                          it is flat (Figure 1)
  nll_per_code            teacher-forced NLL under the identical block schedule
  mean_codes_syn, frac_empty_syn, setsize_ks   the density-match evidence (E0.7)
  n_visits, gen_wall_sec  cohort size and measured generation cost (E0.9)

R(K) itself is derived, never stored raw:

    R(K) = (Q(K) - Q(1)) / (Q(m) - Q(1))

with Q(1) the *competently decoded* factorized anchor -- the same weights, the
same one decode rule, b = m (plan §1.1, E3.1) -- and Q(m) this model decoded one
code per step, which is a reference and not a ceiling (§1.1).

    conda run -n longehr python paper1/tools/rk_estimator.py \
        --ckpt results/anyorder/mimic/random_s0/checkpoint.pt \
        --out results/eval/paper1_iclr/rk_curve_mimic_s0.csv \
        --gen-seeds 0 1 2 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "code"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
import run_anyorder as ao                                              # noqa: E402
from _schedule import k_grid                                           # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402


# Visit-length bands, defined here rather than in ``e13_strata.py`` because both
# ladders must band identically: the phi budget is read off e13's bands and the
# likelihood budget off these, and a fit that compares the two instruments band
# by band is only a comparison if the bands are the same object. Widened toward
# the tail because MIMIC-III has few visits past ~25 codes.
DEFAULT_LEN_BANDS = [(1, 2), (3, 4), (5, 6), (7, 9), (10, 13), (14, 18),
                     (19, 25), (26, 39)]


def real_reference(dataset, data_dir, top_k=200):
    """The real training split, its top-K code index, and the co-occurrence ref."""
    df, _num, _cat, multicat, seq_key, _idx = load_dataset(dataset, data_dir)
    code_col = multicat[0]
    train_ids, test_ids = ehr_patient_split(dataset, df, seq_key, data_dir=data_dir)
    train_ids, test_ids = set(map(str, train_ids)), set(map(str, test_ids))
    full = cm.Corpus.from_df(df, seq_key, code_col)
    real_train = full.subset_by_subject(train_ids)
    real_test = full.subset_by_subject(test_ids)
    vc = real_train.visit_counts()
    top = [c for c, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]
    code_index = {c: j for j, c in enumerate(top)}
    ref = cm._cooccur(real_train.binary_matrix(code_index))
    return real_train, real_test, code_index, ref, seq_key, code_col


def holdout_reference(real_test, code_index):
    """The held-out real split as a second phi reference.

    Why this exists. E0.4 measured phi on the scrambled null and found it does
    NOT vanish: it climbs 0.004 -> 0.10 across K, while the null's own |phi| is
    0.004 (pure sampling noise) and the null's *held-out* NLL range is only
    0.025 nats/code against the real corpus's 0.503. The diagnosis follows from
    which quantity moved: phi was being scored against the **training** split --
    the same visits the model fit -- so extra decoding steps were partly
    reproducing that split's finite-sample phi noise, and a memorisation channel
    was being counted as recovered joint structure.

    Scoring against the held-out patients closes that channel. It is a much
    smaller sample (~1.3k visits on MIMIC-III), so its real-vs-real ceiling is
    far below 1 and it must be read against ``holdout_vs_train`` from
    ``cooccur_metrics.py``'s ceiling rows, not against 1.0. Both references are
    reported for every arm: the train-referenced number for continuity with the
    published literature, the held-out one as the memorisation-free measurement
    the claim rests on.
    """
    return cm._cooccur(real_test.binary_matrix(code_index))


def score_cohort(syn_df, real_train, code_index, ref_ref, seq_key, code_col, args, rng,
                 real_test=None, ref_holdout=None):
    """phi / prevalence / density for one synthetic cohort.

    When ``real_test``/``ref_holdout`` are given, the same cohort is additionally
    scored against the held-out split and the result returned under
    ``*_holdout`` keys -- the memorisation-free reference (see
    ``holdout_reference``).
    """
    tgt = cm.Corpus.from_df(syn_df, seq_key, code_col)
    row = cm.evaluate(real_train, ref_ref, code_index, tgt, args, rng)
    if ref_holdout is not None:
        h = cm.evaluate(real_test, ref_holdout, code_index, tgt, args,
                        np.random.default_rng(0))
        for k in ("cooccur_pearson_phi", "phi_gain_over_selfscramble",
                  "prevalence_pearson", "cooccur_pearson_raw"):
            row[f"{k}_holdout"] = h[k]
    # Set-size agreement between real and synthetic, as a KS statistic: E0.7's
    # density-match check, computed on the same object phi is computed from.
    from scipy import stats as st
    row["setsize_ks"] = float(st.ks_2samp(real_train.sizes, tgt.sizes).statistic)
    row["setsize_ks_p"] = float(st.ks_2samp(real_train.sizes, tgt.sizes).pvalue)
    row["n_syn_visits"] = int(len(tgt))
    return row


def nll_bands(pv_by_k, m_visit, dataset, order, bands=DEFAULT_LEN_BANDS,
              min_band_visits=30):
    """Band the per-visit NLL by visit length, one row per (band, K).

    ``pv_by_k`` maps K to the per-visit NLL array returned by ``block_nll`` and
    ``m_visit`` is those visits' own code counts; the batcher does not shuffle,
    so a visit occupies the same index at every K. That pairing is the point:
    the error bar that matters for a budget is on ``NLL(1) - NLL(K)`` over the
    *same* visits, which is an order of magnitude tighter than the error bar on
    either level, and it is what makes a band of a few dozen held-out visits
    enough to read a curve off.
    """
    ks = sorted(pv_by_k)
    if not ks:
        return []
    base = pv_by_k[ks[0]]
    rows = []
    for lo, hi in bands:
        idx = np.flatnonzero((m_visit >= lo) & (m_visit <= hi))
        if len(idx) < min_band_visits:
            continue
        for K in ks:
            pv = pv_by_k[K][idx]
            d = base[idx] - pv                     # paired improvement over K=1
            rows.append({
                "dataset": dataset, "reveal_order": order,
                "band": f"{lo}-{hi}", "band_lo": lo, "band_hi": hi,
                "K": K, "n_band_visits": int(len(idx)),
                "m_band_mean": float(m_visit[idx].mean()),
                "nll_per_code": float(pv.mean()),
                "nll_sem": float(pv.std(ddof=1) / np.sqrt(len(idx)))
                           if len(idx) > 1 else float("nan"),
                "nll_gain_vs_k1": float(d.mean()),
                "nll_gain_sem": float(d.std(ddof=1) / np.sqrt(len(idx)))
                                if len(idx) > 1 else float("nan"),
            })
    return rows


class _EvalArgs:
    """cooccur_metrics.evaluate reads its knobs off an argparse namespace."""
    def __init__(self, **kw):
        self.jaccard_n_syn = 2000
        self.jaccard_n_real = 10000
        self.kl_alpha = 1e-6
        self.self_scramble = True
        self.self_scramble_reps = 3
        self.__dict__.update(kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--ks", type=int, nargs="*", default=None,
                    help="K grid; default = the plan's per-corpus grid, K <= m_max.")
    ap.add_argument("--gen-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--n-patients", type=int, default=None,
                    help="Default: match the real training split's patient count (§1.4).")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--decode-orders", nargs="*", default=["random"],
                    choices=["random", "confidence"],
                    help="'frequency' is a teacher-forced reveal order only -- as a "
                         "sampler it ignores the model (see _schedule.order_scores).")
    ap.add_argument("--nll", dest="nll", action="store_true", default=True)
    ap.add_argument("--no-nll", dest="nll", action="store_false")
    ap.add_argument("--nll-orders", nargs="*", default=["random"])
    ap.add_argument("--nll-batch", type=int, default=64)
    ap.add_argument("--nll-band-out", default=None,
                    help="Where to write the per-(visit-length band, K) NLL "
                         "table; default '<out stem>_nllbands.csv'.")
    ap.add_argument("--k1-family", nargs="*", default=["categorical", "bernoulli"],
                    help="At K=1 score both the count-matched factorized decode and "
                         "the genuine Bernoulli multi-hot family (plan §3).")
    ap.add_argument("--holdout-ref", dest="holdout_ref", action="store_true", default=True,
                    help="Also score phi against the HELD-OUT real split (E0.4 showed the "
                         "train-referenced phi carries a memorisation channel).")
    ap.add_argument("--no-holdout-ref", dest="holdout_ref", action="store_false")
    ap.add_argument("--save-cohorts", default=None,
                    help="Directory to keep each cohort's synth.csv (E2.5 reuses them).")
    a = ap.parse_args(argv)

    dev = a.device
    model, codec, ck = ao.load_model(a.ckpt, dev)
    dataset = ck["train"]["dataset"]
    hw = ck["train"].get("history_window")
    data_dir = Path(a.data_dir)

    real_train, real_test, code_index, ref_ref, seq_key, code_col = \
        real_reference(dataset, data_dir, a.top_k)
    ref_holdout = holdout_reference(real_test, code_index) if a.holdout_ref else None
    n_pat = a.n_patients or real_train.n_patients()
    m_mean = float(real_train.sizes.mean())
    ks = a.ks or k_grid(codec.m_max)
    eval_args = _EvalArgs()

    print(f"[rk] {dataset} ckpt={a.ckpt} V={codec.n_codes} m_max={codec.m_max} "
          f"m_mean={m_mean:.2f} K grid={ks} n_patients={n_pat}", flush=True)

    # -- teacher-forced NLL: forward passes only, per-visit error bars ---------
    nll_rows, band_rows = [], []
    if a.nll:
        _, _, test_p, _ = ao.load_corpus(dataset, data_dir, ck["arch"]["max_visits"],
                                         ck["train"]["n_num_bins"])
        for order in a.nll_orders:
            pv_by_k, m_visit = {}, None
            for K in ks:
                t0 = time.time()
                mean, pv, mv = ao.block_nll(model, codec, test_p, K, device=dev,
                                            reveal_order=order, batch_size=a.nll_batch,
                                            history_window=hw, return_lengths=True)
                pv_by_k[K], m_visit = pv, mv
                nll_rows.append({"K": K, "reveal_order": order, "nll_per_code": mean,
                                 "nll_sem": float(pv.std(ddof=1) / np.sqrt(max(len(pv), 1))),
                                 "n_visits_scored": int(len(pv)),
                                 "nll_wall_sec": time.time() - t0})
                print(f"[rk] NLL K={K} order={order} = {mean:.4f} "
                      f"(+-{nll_rows[-1]['nll_sem']:.4f}, n={len(pv)})", flush=True)
            # The per-visit array is the whole point of keeping `pv`: banded by
            # visit length it gives the likelihood budget on the same 28 bands
            # the co-occurrence law is fitted on, from these forward passes and
            # nothing else.
            if m_visit is not None:
                band_rows += nll_bands(pv_by_k, m_visit, dataset, order)

    # -- decode at each K and score phi ---------------------------------------
    rows = []
    for order in a.decode_orders:
        for K in ks:
            families = a.k1_family if K == 1 else ["categorical"]
            for fam in families:
                for seed in a.gen_seeds:
                    t0 = time.time()
                    syn = ao.generate(model, codec, n_pat, K, device=dev, seed=seed,
                                      decode_order=order, family=fam,
                                      batch_size=a.batch_size, history_window=hw,
                                      progress=False)
                    wall = time.time() - t0
                    rng = np.random.default_rng(seed)
                    r = score_cohort(syn, real_train, code_index, ref_ref, seq_key,
                                     code_col, eval_args, rng,
                                     real_test=real_test, ref_holdout=ref_holdout)
                    r.update(K=K, decode_order=order, family=fam, gen_seed=seed,
                             gen_wall_sec=wall, dataset=dataset, ckpt=str(a.ckpt),
                             n_patients=n_pat, m_mean_real=m_mean,
                             train_order_mode=ck["train"]["order_mode"],
                             train_k1=ck["train"]["train_k1"])
                    rows.append(r)
                    print(f"[rk] K={K:<3} {order:<10} {fam:<11} s{seed} "
                          f"phi={r.get('cooccur_pearson_phi', float('nan')):.4f} "
                          f"phiH={r.get('cooccur_pearson_phi_holdout', float('nan')):.4f} "
                          f"prev={r.get('prevalence_pearson', float('nan')):.4f} "
                          f"codes/visit={r.get('mean_codes_syn', float('nan')):.2f} "
                          f"ksize={r['setsize_ks']:.3f} {wall:.1f}s", flush=True)
                    if a.save_cohorts:
                        d = Path(a.save_cohorts) / f"K{K}_{order}_{fam}_s{seed}"
                        ao._write_run_dir(d, syn, dataset,
                                          f"K{K}_{order}_{fam}_s{seed}", codec,
                                          {"K": K, "decode_order": order, "family": fam,
                                           "seed": seed, "gen_wall_sec": wall})

    df = pd.DataFrame(rows)
    if nll_rows and len(df):
        df = df.merge(pd.DataFrame(nll_rows), left_on=["K", "decode_order"],
                      right_on=["K", "reveal_order"], how="left")
    elif nll_rows:
        # NLL-only run (`--gen-seeds` with no values): E1.11's schedule-shape
        # comparison is forward passes over the held-out split and needs no
        # cohorts at all. Without this the merge has no "K" column to join on
        # and the whole run is lost after the numbers were already computed.
        df = pd.DataFrame(nll_rows)
        df["dataset"], df["ckpt"] = dataset, str(a.ckpt)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[rk] wrote {out} ({len(df)} rows)", flush=True)

    if band_rows:
        bo = Path(a.nll_band_out) if a.nll_band_out else \
            out.with_name(out.stem + "_nllbands.csv")
        bo.parent.mkdir(parents=True, exist_ok=True)
        bdf = pd.DataFrame(band_rows)
        bdf.to_csv(bo, index=False)
        n_bands = bdf.band.nunique()
        print(f"[rk] wrote {bo} ({len(bdf)} rows, {n_bands} visit-length bands)",
              flush=True)

    # -- R(K), derived and printed; never stored as a raw threshold crossing --
    base = (df[(df.decode_order == "random") & (df.family == "categorical")]
            if "decode_order" in df.columns else df.iloc[0:0])
    if len(base):
        agg = base.groupby("K").agg(phi=("cooccur_pearson_phi", "mean"),
                                    phi_sd=("cooccur_pearson_phi", "std"),
                                    nll=("nll_per_code", "mean")).reset_index()
        q1, qm = agg.phi.iloc[0], agg.phi.iloc[-1]
        print("\n[rk] R(K) on phi  (K=1 anchor -> K=m reference)")
        for _, r in agg.iterrows():
            R = (r.phi - q1) / (qm - q1) if abs(qm - q1) > 1e-12 else float("nan")
            print(f"     K={int(r.K):<3} phi={r.phi:.4f} (sd {r.phi_sd:.4f})  R={R:.3f}")
        print(f"[rk] endpoint range Q(m)-Q(1) = {qm - q1:+.4f}; "
              f"seed SD at K=1 {agg.phi_sd.iloc[0]:.4f}, at K=m {agg.phi_sd.iloc[-1]:.4f} "
              f"-- E0.5 wants seed SD <= 1/5 of the range.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
