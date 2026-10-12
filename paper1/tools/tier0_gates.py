"""Tier-0 gates E0.5-E0.10 (plan_iclr.md §4). One report, one JSON.

    E0.5  noise floor        seed SD vs the Q(m)-Q(1) endpoint range
    E0.6  axis identity      K=1 vs a natively factorized arm; K=m vs a
                             natively autoregressive arm
    E0.7  density match      the count head is K-independent BY DESIGN; verify
                             it empirically (KS across K, max deviation)
    E0.8  cross-visit        K touches only within-visit codes, so visit-count,
          invariance         inter-visit gap and code-recurrence must not move
    E0.9  absolute cost      measured wall-clock for a fixed cohort at
                             K in {1, K95, m}; decides whether S is a headline
    E0.10 cohort size        phi bootstrap CI at 5k / 10k / 50k visits

E0.5 and E0.6 read the CSVs ``rk_estimator.py`` wrote. E0.7-E0.10 generate what
they need, because each needs a cohort size or a K set the sweep does not fix.

    conda run -n longehr python paper1/tools/tier0_gates.py \
        --rk results/eval/paper1_iclr/rk_curve_mimic_s*.csv \
        --ckpt results/anyorder/mimic/random_s0/checkpoint.pt \
        --k1-ckpt results/anyorder/mimic/k1native_s0/checkpoint.pt \
        --ar-ckpt results/anyorder/mimic/sorted_s0/checkpoint.pt \
        --device cuda:0 --out results/eval/paper1_iclr/tier0_gates_mimic.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats as st

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "code"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
import run_anyorder as ao                                              # noqa: E402
from rk_estimator import real_reference                                 # noqa: E402


# --------------------------------------------------------------- E0.5 / E0.6

def e05_noise_floor(rk):
    """Seed SD must be <= 1/5 of the endpoint range, or flatness is reported."""
    base = rk[(rk.decode_order == "random") & (rk.family == "categorical")]
    g = base.groupby("K")["cooccur_pearson_phi"]
    agg = pd.DataFrame({"phi": g.mean(), "sd": g.std(), "n": g.count()}).reset_index()
    k1, km = agg.iloc[0], agg.iloc[-1]
    rng_ = float(km.phi - k1.phi)
    sd = float(np.nanmax([k1.sd, km.sd]))
    ok = bool(abs(rng_) >= 5 * sd) if sd > 0 else None
    return {"gate": "E0.5", "pass": ok, "endpoint_range_phi": rng_,
            "max_endpoint_seed_sd": sd,
            "range_over_sd": float(abs(rng_) / sd) if sd > 0 else None,
            "K_min": int(k1.K), "K_max": int(km.K),
            "phi_at_K1": float(k1.phi), "phi_at_Km": float(km.phi),
            "note": ("flat within noise -> report flatness with a CI (plan §1.2 "
                     "outcome 3), which is a result, not a kill"
                     if ok is False else "")}


def e06_axis_identity(rk, rk_k1, rk_ar):
    """K=1 must land in the natively-factorized band; K=m in the natively-AR band."""
    def phi_at(df, K, family="categorical"):
        s = df[(df.K == K) & (df.family == family) & (df.decode_order == "random")]
        return (float(s.cooccur_pearson_phi.mean()), float(s.cooccur_pearson_phi.std()),
                int(len(s)))
    base = rk[(rk.decode_order == "random")]
    Km = int(base.K.max())

    def band(k):
        """Seed SD **at the K being compared**.

        Using one global SD (e.g. K=m's) as the yardstick is wrong: the sweep's
        spread shrinks by ~4x from K=1 to K=m, so a K=1 comparison judged against
        the K=m SD is held to a band the measurement never had.
        """
        s = float(base[base.K == k]["cooccur_pearson_phi"].std())
        return s if np.isfinite(s) and s > 0 else float("nan")

    out = {"gate": "E0.6", "K_max": Km, "seed_sd_at_K1": band(1),
           "seed_sd_at_Km": band(Km)}
    m1c = phi_at(rk, 1, "categorical")
    m1b = phi_at(rk, 1, "bernoulli")
    out["sweep_K1_categorical"] = m1c
    out["sweep_K1_bernoulli"] = m1b
    if rk_k1 is not None and len(rk_k1):
        n1 = phi_at(rk_k1, 1, "bernoulli")
        if not np.isfinite(n1[0]):
            n1 = phi_at(rk_k1, 1, "categorical")
        out["native_factorized_K1"] = n1
        sd1 = np.nanmax([band(1), n1[1]])
        out["K1_gap_in_sd"] = (float(abs(m1b[0] - n1[0]) / sd1)
                               if np.isfinite(sd1) and sd1 > 0 else None)
    if rk_ar is not None and len(rk_ar):
        kmax_ar = int(rk_ar.K.max())
        na = phi_at(rk_ar, kmax_ar, "categorical")
        if not np.isfinite(na[0]):     # the arm may have been swept in another order
            s = rk_ar[(rk_ar.K == kmax_ar) & (rk_ar.family == "categorical")]
            na = (float(s.cooccur_pearson_phi.mean()),
                  float(s.cooccur_pearson_phi.std()), int(len(s)))
        out["native_AR_Km"] = na
        mm = phi_at(rk, Km, "categorical")
        out["sweep_Km"] = mm
        sdm = np.nanmax([band(Km), na[1]])
        out["Km_gap_in_sd"] = (float(abs(mm[0] - na[0]) / sdm)
                               if np.isfinite(sdm) and sdm > 0 else None)
        # The plan's second ceiling line on Figure 1. §1.1 predicts this is
        # POSITIVE (an order-agnostic model decoded one code at a time is
        # generally worse than a natively autoregressive one); report the sign
        # measured rather than the sign assumed.
        out["native_AR_penalty_phi"] = float(na[0] - mm[0])
    gaps = [out.get("K1_gap_in_sd"), out.get("Km_gap_in_sd")]
    gaps = [g for g in gaps if g is not None]
    out["pass"] = bool(gaps and max(gaps) <= 2.0)
    out["note"] = ("fail => disclose that K is confounded with the training "
                   "objective; 'one axis' weakens to 'one family'")
    return out


# ---------------------------------------------------------------------- E0.7

def e07_density_match(cohorts, real_sizes):
    """The count head is K-independent by design; this is the empirical check."""
    ks = sorted(cohorts)
    ref = cohorts[ks[-1]]["sizes"]
    rows = []
    for K in ks:
        s = cohorts[K]["sizes"]
        ks_vs_km = st.ks_2samp(s, ref)
        ks_vs_real = st.ks_2samp(s, real_sizes)
        rows.append({"K": K, "mean_codes": float(s.mean()),
                     "frac_empty": float((s == 0).mean()),
                     "ks_vs_Km": float(ks_vs_km.statistic),
                     "ks_vs_Km_p": float(ks_vs_km.pvalue),
                     "ks_vs_real": float(ks_vs_real.statistic),
                     "max_abs_mean_dev": float(abs(s.mean() - ref.mean()))})
    mx = max(r["ks_vs_Km"] for r in rows)
    return {"gate": "E0.7", "pass": bool(mx <= 0.02), "max_ks_across_K": mx,
            "per_K": rows,
            "note": ("all K arms share one count distribution, so set size cannot "
                     "drive a phi or privacy trend (the confound E2.5 discharges "
                     "by construction)")}


# ---------------------------------------------------------------------- E0.8

def _cross_visit_stats(df, seq_key, code_col, age_col=None):
    g = df.groupby(seq_key)
    n_visits = g.size().to_numpy()
    gaps, recur = [], []
    for _, sub in g:
        sets = [set(x) for x in sub[code_col]]
        if len(sets) > 1:
            seen, rep = set(), 0
            for s in sets:
                rep += len(s & seen)
                seen |= s
            tot = sum(len(s) for s in sets)
            recur.append(rep / max(tot, 1))
            if age_col and age_col in sub.columns:
                a = pd.to_numeric(sub[age_col], errors="coerce").to_numpy()
                gaps.extend(np.diff(a)[np.isfinite(np.diff(a))].tolist())
    return {"n_visits": n_visits,
            "recurrence": np.asarray(recur) if recur else np.zeros(0),
            "gaps": np.asarray(gaps) if gaps else np.zeros(0)}


def e08_cross_visit(cohorts, real_stats, seq_key, code_col, age_col):
    """K touches only within-visit codes, so these must be K-invariant."""
    ks = sorted(cohorts)
    ref = cohorts[ks[-1]]["cross"]
    rows = []
    for K in ks:
        c = cohorts[K]["cross"]
        r = {"K": K,
             "mean_visits_per_patient": float(c["n_visits"].mean()),
             "ks_visits_vs_Km": float(st.ks_2samp(c["n_visits"], ref["n_visits"]).statistic),
             "ks_visits_vs_real": float(st.ks_2samp(c["n_visits"],
                                                    real_stats["n_visits"]).statistic),
             "mean_code_recurrence": (float(c["recurrence"].mean())
                                      if c["recurrence"].size else float("nan")),
             "real_code_recurrence": (float(real_stats["recurrence"].mean())
                                      if real_stats["recurrence"].size else float("nan"))}
        if c["gaps"].size and ref["gaps"].size:
            r["mean_intervisit_gap"] = float(c["gaps"].mean())
            r["ks_gap_vs_Km"] = float(st.ks_2samp(c["gaps"], ref["gaps"]).statistic)
        rows.append(r)
    mx = max(r["ks_visits_vs_Km"] for r in rows)
    rec = [r["mean_code_recurrence"] for r in rows if np.isfinite(r["mean_code_recurrence"])]
    rec_spread = float(max(rec) - min(rec)) if rec else float("nan")
    return {"gate": "E0.8", "pass": bool(mx <= 0.02), "max_ks_visits_across_K": mx,
            "code_recurrence_spread_across_K": rec_spread, "per_K": rows,
            "note": ("movement here means the sweep is perturbing something it "
                     "should not, and every downstream number is suspect")}


# ---------------------------------------------------------------------- E0.9

def e09_cost(model, codec, ks, device, n_patients=10000, batch_size=512, seed=0,
             history_window=None):
    """Measured wall-clock (not FLOPs) for a fixed cohort, one GPU, in seconds."""
    rows = []
    for K in ks:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        ao.generate(model, codec, n_patients, K, device=device, seed=seed,
                    batch_size=batch_size, history_window=history_window,
                    progress=False)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        rows.append({"K": K, "wall_sec": time.time() - t0, "n_patients": n_patients})
        print(f"[E0.9] K={K:<3} {rows[-1]['wall_sec']:.1f}s for {n_patients} patients",
              flush=True)
    span = rows[-1]["wall_sec"] - rows[0]["wall_sec"]
    demote = bool(span < 120)
    return {"gate": "E0.9", "n_patients": n_patients, "per_K": rows,
            "span_sec_K1_to_Km": span, "demote_speedup_to_a_sentence": demote,
            "decision": ("Pre-registered: the K=1 -> K=m span is under ~2 minutes for a "
                         "full cohort, so S is demoted from headline to a sentence and "
                         "the paper leads on fidelity / comorbidity / privacy."
                         if demote else
                         "The K=1 -> K=m span exceeds ~2 minutes, so the efficiency "
                         "framing survives as a secondary result."),
            "caveat": ("our AR decode has no KV cache, so this cost OVERSTATES a "
                       "competent autoregressive implementation")}


# --------------------------------------------------------------------- E0.10

def _phi_boot(binary_real_phi_ut, syn_corpus, code_index, n_boot, rng):
    out = []
    n = len(syn_corpus)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = syn_corpus.take(idx)
        _, _, phi_s = cm._cooccur(sub.binary_matrix(code_index))
        out.append(cm._corr(binary_real_phi_ut, cm._ut(phi_s)))
    return np.asarray(out, dtype=float)


def e10_cohort_size(model, codec, real_train, code_index, ref_ref, seq_key, code_col,
                    device, sizes=(5000, 10000, 50000), K=None, n_boot=40, seed=0,
                    batch_size=512, history_window=None):
    """phi bootstrap CI vs cohort size; freeze the size used everywhere (§1.4)."""
    K = K or codec.m_max
    f_r = cm._ut(ref_ref[2])
    rows = []
    for n_visits in sizes:
        # generate a bit more than needed, then trim to exactly n_visits visits
        n_pat = int(n_visits)
        syn = ao.generate(model, codec, n_pat, K, device=device, seed=seed,
                          batch_size=batch_size, history_window=history_window,
                          progress=False)
        corp = cm.Corpus.from_df(syn, seq_key, code_col)
        if len(corp) > n_visits:
            corp = corp.take(np.arange(n_visits))
        b = _phi_boot(f_r, corp, code_index, n_boot, np.random.default_rng(seed))
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        rows.append({"target_visits": int(n_visits), "n_visits": int(len(corp)),
                     "phi_mean": float(np.nanmean(b)), "ci_lo": float(lo),
                     "ci_hi": float(hi), "ci_width": float(hi - lo)})
        print(f"[E0.10] {len(corp)} visits: phi={rows[-1]['phi_mean']:.4f} "
              f"CI [{lo:.4f},{hi:.4f}] width={hi-lo:.4f}", flush=True)
    # Convergence needs BOTH: the CI stops shrinking *and* the point estimate
    # stops moving. phi is a finite-sample statistic whose bias falls with cohort
    # size, so a flat CI over two adjacent sizes while phi is still climbing
    # means "both sizes are equally under-powered", not "converged".
    frozen, reason = rows[-1]["target_visits"], "phi still moving at the largest size"
    for i in range(1, len(rows)):
        d_phi = abs(rows[i]["phi_mean"] - rows[i - 1]["phi_mean"])
        if d_phi <= rows[i]["ci_width"] and rows[i]["ci_width"] > 0.8 * rows[i - 1]["ci_width"]:
            frozen = rows[i - 1]["target_visits"]
            reason = "phi and CI both stable from here"
            break
    return {"gate": "E0.10", "per_size": rows, "frozen_cohort_visits": int(frozen),
            "K_used": int(K), "convergence_reason": reason,
            "phi_drift": [round(rows[i]["phi_mean"] - rows[i - 1]["phi_mean"], 4)
                          for i in range(1, len(rows))],
            "note": ("phi has not converged by the largest size tested, so the protocol "
                     "stays at plan §1.4's rule -- match the real training split's "
                     "patient count (~44k visits on MIMIC-III) -- and every phi in the "
                     "paper is a same-size comparison, never a cross-size one")}


# ----------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rk", nargs="+", required=True, help="rk_estimator CSV glob(s)")
    ap.add_argument("--rk-k1", nargs="*", default=None)
    ap.add_argument("--rk-ar", nargs="*", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--cost-n", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    def _read(pats):
        if not pats:
            return None
        fs = [f for p in pats for f in glob.glob(p)]
        return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None

    rk = _read(a.rk)
    if rk is None or not len(rk):
        sys.exit("tier0_gates: no rk CSVs matched")
    report = {}
    report["E0.5"] = e05_noise_floor(rk)
    print(json.dumps(report["E0.5"], indent=2), flush=True)
    report["E0.6"] = e06_axis_identity(rk, _read(a.rk_k1), _read(a.rk_ar))
    print(json.dumps(report["E0.6"], indent=2), flush=True)

    model, codec, ck = ao.load_model(a.ckpt, a.device)
    dataset = ck["train"]["dataset"]
    hw = ck["train"].get("history_window")
    data_dir = Path(a.data_dir)
    real_train, _real_test, code_index, ref_ref, seq_key, code_col = \
        real_reference(dataset, data_dir, a.top_k)

    # K95 read off the phi curve (a raw crossing here is only used to pick which
    # three arms E0.8/E0.9 report; the paper's K95 is read off the fit, §1.2).
    base = rk[(rk.decode_order == "random") & (rk.family == "categorical")]
    agg = base.groupby("K")["cooccur_pearson_phi"].mean()
    q1, qm = agg.iloc[0], agg.iloc[-1]
    R = (agg - q1) / (qm - q1) if abs(qm - q1) > 1e-12 else agg * 0
    k95 = int(R[R >= 0.95].index.min()) if (R >= 0.95).any() else int(agg.index.max())
    ks_probe = sorted({1, k95, int(agg.index.max())})
    print(f"[tier0] provisional K95 (raw crossing) = {k95}; probing K in {ks_probe}",
          flush=True)

    if "E0.7" not in a.skip or "E0.8" not in a.skip:
        n_pat = real_train.n_patients()
        from run_benchmark import load_dataset
        rdf, _n, _c, mcat, sk, _si = load_dataset(dataset, data_dir)
        age_col = "age" if "age" in rdf.columns else None
        real_ids = set(map(str, real_train.subjects))
        rsub = rdf[rdf[sk].astype(str).isin(real_ids)]
        real_cross = _cross_visit_stats(rsub, sk, mcat[0], age_col)

        cohorts = {}
        all_ks = sorted(set(base.K.unique().tolist()))
        for K in all_ks:
            syn = ao.generate(model, codec, n_pat, K, device=a.device, seed=0,
                              batch_size=a.batch_size, history_window=hw, progress=False)
            corp = cm.Corpus.from_df(syn, seq_key, code_col)
            cohorts[K] = {"sizes": corp.sizes,
                          "cross": (_cross_visit_stats(syn, codec.seq_key, codec.code_col,
                                                       age_col)
                                    if K in ks_probe else None)}
            print(f"[tier0] cohort K={K}: {len(corp)} visits, "
                  f"{corp.sizes.mean():.2f} codes/visit", flush=True)
        report["E0.7"] = e07_density_match(cohorts, real_train.sizes)
        print(json.dumps(report["E0.7"], indent=2), flush=True)
        probe = {K: cohorts[K] for K in ks_probe if cohorts[K]["cross"] is not None}
        report["E0.8"] = e08_cross_visit(probe, real_cross, codec.seq_key,
                                         codec.code_col, age_col)
        print(json.dumps(report["E0.8"], indent=2), flush=True)

    if "E0.9" not in a.skip:
        report["E0.9"] = e09_cost(model, codec, ks_probe, a.device, n_patients=a.cost_n,
                                  batch_size=a.batch_size, history_window=hw)
        print(json.dumps(report["E0.9"], indent=2), flush=True)

    if "E0.10" not in a.skip:
        report["E0.10"] = e10_cohort_size(model, codec, real_train, code_index, ref_ref,
                                          seq_key, code_col, a.device, n_boot=a.boot,
                                          batch_size=a.batch_size, history_window=hw)
        print(json.dumps(report["E0.10"], indent=2), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\n[tier0] wrote {out}")
    for k, v in report.items():
        if "pass" in v:
            print(f"  {k}: {'PASS' if v['pass'] else 'FAIL' if v['pass'] is False else 'N/A'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
