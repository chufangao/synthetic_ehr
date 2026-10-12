"""E1.3 / E1.10 -- the m-ladder and the frequency-band ladder. Eval-only.

Both take one trained checkpoint, generate one cohort per K, and then *score the
same cohorts many ways*. No extra training and no extra generation, which is why
plan §2.1 calls the visit-length ladder "free, clean, and the backbone of
Figure 2".

``--mode visit-length`` (E1.3, the PRIMARY axis of Figure 2)
    Restrict the scored **visits** to a band of code-set sizes, holding corpus,
    code type, vocabulary and conditioning regime fixed. This is the only source
    of m with no confound, so it carries the fit.

    The schedule is applied per visit with that visit's own m (§3), so a visit of
    length m in the "K = 8" cohort was decoded at ``min(8, m)`` steps. The
    effective K is therefore recorded per band, and a band never reports a point
    at K > its own m -- the grid §13 forbids shipping.

``--mode freq-band`` (E1.10, Figure 5)
    Restrict the scored **codes** to a vocabulary frequency band, keeping all
    visits. Each band yields another ``(m_band, K95_band)`` point, so the law is
    tested *within* a corpus and not only across four of them.

    Estimator hygiene the plan makes mandatory: a minimum-occurrence floor per
    band, each band's occurrence count reported next to its K95, and
    ``phi_gain_over_selfscramble`` alongside raw phi, because raw phi is not
    comparable across bands with different effective set sizes.

    conda run -n longehr python paper1/tools/e13_strata.py \
        --ckpt results/anyorder/mimic/random_s0/checkpoint.pt \
        --mode visit-length --gen-seeds 0 1 \
        --out results/eval/paper1_iclr/e13_mladder_mimic.csv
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
import run_anyorder as ao                                              # noqa: E402
from _schedule import block_sizes, k_grid                              # noqa: E402
from rk_estimator import DEFAULT_LEN_BANDS, _EvalArgs, real_reference   # noqa: E402


def _restrict_visits(corpus, lo, hi):
    idx = np.flatnonzero((corpus.sizes >= lo) & (corpus.sizes <= hi))
    return corpus.take(idx)


def _freq_bands(real_train, n_bands, min_occ):
    """Vocabulary partitioned into equal-count frequency bands."""
    vc = real_train.visit_counts()
    ranked = sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))
    ranked = [(c, n) for c, n in ranked if n >= min_occ]
    chunks = np.array_split(np.arange(len(ranked)), n_bands)
    out = []
    for b, ch in enumerate(chunks):
        if not len(ch):
            continue
        codes = [ranked[i][0] for i in ch]
        occ = int(sum(ranked[i][1] for i in ch))
        out.append({"band": b, "codes": codes, "n_codes": len(codes),
                    "occurrences": occ,
                    "min_occ": int(min(ranked[i][1] for i in ch)),
                    "max_occ": int(max(ranked[i][1] for i in ch))})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["visit-length", "freq-band"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--ks", type=int, nargs="*", default=None)
    ap.add_argument("--gen-seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-bands", type=int, default=5)
    ap.add_argument("--min-occ", type=int, default=50,
                    help="Minimum training occurrences for a code to enter a band.")
    ap.add_argument("--min-band-visits", type=int, default=300)
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct",
                    help="budget reading for the _k95 summary (plan6 pass 2: direct)")
    a = ap.parse_args(argv)

    model, codec, ck = ao.load_model(a.ckpt, a.device)
    dataset = ck["train"]["dataset"]
    hw = ck["train"].get("history_window")
    data_dir = Path(a.data_dir)

    real_train, real_test, code_index, _ref, seq_key, code_col = \
        real_reference(dataset, data_dir, a.top_k)
    n_pat = real_train.n_patients()
    ks = a.ks or k_grid(codec.m_max)
    ea = _EvalArgs()
    print(f"[e13] {dataset} mode={a.mode} K grid={ks} n_patients={n_pat}", flush=True)

    # --- generate once per (K, seed); score many ways -----------------------
    cohorts = {}
    for K in ks:
        for s in a.gen_seeds:
            syn = ao.generate(model, codec, n_pat, K, device=a.device, seed=s,
                              batch_size=a.batch_size, history_window=hw,
                              progress=False)
            cohorts[(K, s)] = cm.Corpus.from_df(syn, seq_key, code_col)
            print(f"[e13] cohort K={K} s{s}: {len(cohorts[(K,s)])} visits", flush=True)

    rows = []
    if a.mode == "visit-length":
        for lo, hi in DEFAULT_LEN_BANDS:
            r_band = _restrict_visits(real_train, lo, hi)
            h_band = _restrict_visits(real_test, lo, hi)
            if len(r_band) < a.min_band_visits:
                print(f"[e13] skip band m in [{lo},{hi}]: only {len(r_band)} real visits",
                      flush=True)
                continue
            m_mean = float(r_band.sizes.mean())
            ref_b = cm._cooccur(r_band.binary_matrix(code_index))
            ref_h = cm._cooccur(h_band.binary_matrix(code_index)) if len(h_band) else None
            for (K, s), corp in cohorts.items():
                t = _restrict_visits(corp, lo, hi)
                if len(t) < a.min_band_visits:
                    continue
                res = cm.evaluate(r_band, ref_b, code_index, t, ea,
                                  np.random.default_rng(s))
                if ref_h is not None and len(h_band) >= 50:
                    hres = cm.evaluate(h_band, ref_h, code_index, t, ea,
                                       np.random.default_rng(0))
                    res["cooccur_pearson_phi_holdout"] = hres["cooccur_pearson_phi"]
                # A visit of length m in the K cohort was decoded at min(K, m)
                # steps: the effective budget this band actually saw.
                res.update(band=f"{lo}-{hi}", band_lo=lo, band_hi=hi,
                           m_band_mean=m_mean, K=K, gen_seed=s,
                           K_eff=float(np.mean([len(block_sizes(int(x), K))
                                                for x in t.sizes])),
                           n_real_band_visits=len(r_band), n_syn_band_visits=len(t),
                           dataset=dataset, mode=a.mode)
                rows.append(res)
            print(f"[e13] band m in [{lo},{hi}]: m_mean={m_mean:.2f} "
                  f"real visits={len(r_band)}", flush=True)
    else:
        bands = _freq_bands(real_train, a.n_bands, a.min_occ)
        for b in bands:
            ci = {c: j for j, c in enumerate(b["codes"])}
            ref_b = cm._cooccur(real_train.binary_matrix(ci))
            ref_h = cm._cooccur(real_test.binary_matrix(ci))
            # effective set size in this band: how many of a visit's codes are
            # band codes. This is the band's own "m", and it is what Figure 5's
            # x-axis means.
            m_band = float(np.asarray(real_train.binary_matrix(ci).sum(1)).ravel().mean())
            for (K, s), corp in cohorts.items():
                res = cm.evaluate(real_train, ref_b, ci, corp, ea,
                                  np.random.default_rng(s))
                hres = cm.evaluate(real_test, ref_h, ci, corp, ea,
                                   np.random.default_rng(0))
                res["cooccur_pearson_phi_holdout"] = hres["cooccur_pearson_phi"]
                res.update(band=f"freq{b['band']}", n_band_codes=b["n_codes"],
                           band_occurrences=b["occurrences"],
                           band_min_occ=b["min_occ"], band_max_occ=b["max_occ"],
                           m_band_mean=m_band, K=K, gen_seed=s, K_eff=float(K),
                           dataset=dataset, mode=a.mode)
                rows.append(res)
            print(f"[e13] freq band {b['band']}: {b['n_codes']} codes, "
                  f"{b['occurrences']} occurrences, occ range "
                  f"[{b['min_occ']},{b['max_occ']}], m_band={m_band:.2f}", flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n[e13] wrote {out} ({len(df)} rows)")

    # --- K95 per band, read off the fit -----------------------------------
    sys.path.insert(0, str(REPO / "paper1" / "scripts"))
    from make_iclr_figs import read_budget
    summary = []
    for band, g in df.groupby("band"):
        agg = g.groupby("K").agg(phi=("cooccur_pearson_phi", "mean"),
                                 gain=("phi_gain_over_selfscramble", "mean"),
                                 m=("m_band_mean", "first")).reset_index()
        agg = agg.sort_values("K")
        if len(agg) < 3 or not np.isfinite(agg.phi).all():
            continue
        f = read_budget(agg.K.to_numpy(), agg.phi.to_numpy(), protocol=a.protocol)
        fg = read_budget(agg.K.to_numpy(), agg.gain.to_numpy(), protocol=a.protocol)
        summary.append({"band": band, "m_band_mean": float(agg.m.iloc[0]),
                        "K95_phi": f["K95"], "K95_gain": fg["K95"],
                        "winner": f["winner"], "protocol": a.protocol,
                        "phi_K1": float(agg.phi.iloc[0]),
                        "phi_Kmax": float(agg.phi.iloc[-1]),
                        "n_syn_visits": int(g.n_syn_band_visits.mean())
                        if "n_syn_band_visits" in g else int(g.n_syn_visits.mean()),
                        "occurrences": int(g.band_occurrences.iloc[0])
                        if "band_occurrences" in g else None})
    s = pd.DataFrame(summary).sort_values("m_band_mean")
    s.to_csv(out.with_name(out.stem + "_k95.csv"), index=False)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[e13] wrote {out.with_name(out.stem + '_k95.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
