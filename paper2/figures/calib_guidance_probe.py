"""plan4 §9.6 -- calibrated guidance vs static guidance vs vanilla.

The §9.5 bias-variance bridge showed SMC *consistency* is the wrong tool here:
it's consistency to an arbitrary reward-tilt of the model, bought with a
resampling step that collapses diversity, and the thing we actually want --
matching the REAL per-code population prevalence -- is a directly-measurable
OUTPUT property. So target it directly.

Static guidance adds a FIXED bias γ·log(π*/π̂_cal) and hopes patient-level
prevalence lands on π* (it overshoots: the per-token→patient-prevalence map is
nonlinear). Calibrated guidance instead runs Robbins–Monro in bias-space,
    b_{k+1}[c] = clamp(b_k[c] + η(log π*[c] − log π̂_k[c]), −C, C),
with π̂_k measured from a fresh batch under b_k -- driving the realized output
prevalence to target, no resampling (uniqPt≈1.0), resolution 1/n_cal (≪ FK's
1/M). This probe compares all three at matched eval-n and reports the
calibration convergence trace + final strata metrics.

Usage:
  conda run -n longehr python paper2/figures/calib_guidance_probe.py --gpu 0 \
      --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
      --n-seq 6000 --n-cal 4000 --rounds 6 --eta 0.7 --gammas 0.2 0.4 --seeds 0 1
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
import run_mdlm_ehr as MOD  # noqa
import eval as E  # noqa
from _pearson_potential import compute_pi_star, decode_streams_to_bags  # noqa
from _logit_guidance import build_log_ratio, _bias_vec, guided_sample, calibrate_bias  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa


def _set_seed(s):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def sample_guided_batched(mdlm, bias, tl, n_seq, nfe, batch, dev, gen_temp=1.0, gen_topk=0):
    out, rem = [], n_seq
    while rem > 0:
        b = min(batch, rem)
        out.append(guided_sample(mdlm, b, tl, bias=bias, n_steps=nfe, device=dev,
                                 gen_temp=gen_temp, gen_topk=gen_topk).cpu().numpy()); rem -= b
    return np.concatenate(out, 0)[:n_seq]


def strata(arr, art, df, sk, si, code_col, refs, keep, pcts, multi_offset, n_multi, dev, save_path=None):
    """Strata metrics for one synthetic batch, scored against each (suffix, ref_long,
    pi_star) in `refs`. E1: refs = [("", train-prev), ("_test", held-out-test-prev)] so
    every PJ/L1/tail-bias number is reported against BOTH the train marginal the
    controller targets (near-circular) and the held-out test marginal (the headline).
    If `save_path` is set, the full decoded df (synth.csv schema, incl. EXPIRE_FLAG
    label) is written there for the downstream E2 utility/privacy eval (reused via
    src/eval.py)."""
    sdf = MOD._decode_to_long_df(arr, art, sequence_key=sk, sequence_index=si,
                                 df_columns=list(df.columns), ref_df=df)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        sdf.to_csv(save_path, index=False)
    sl = E._explode_multicat_for_ehr(sdf, code_col, sk, si, None)
    n = sl[sk].nunique(); row = {}
    row["uniq_pt"] = float(sl.groupby(sk)[code_col].apply(frozenset).nunique()) / max(n, 1)
    row["cpt"] = len(sl) / max(n, 1)
    bags = decode_streams_to_bags(torch.as_tensor(arr, device=dev),
                                  multi_offset=multi_offset, n_multi=n_multi).mean(0).cpu().numpy()
    for suf, ref_long, pi_star in refs:
        row[f"PJ_full{suf}"] = E.compute_prevalence_metrics(ref_long, sl, sk, code_col)["Prevalence_Jaccard"]
        for p in pcts:
            kc = keep[p]
            row[f"PJ_bot{int(p)}{suf}"] = E.compute_prevalence_metrics(
                ref_long[ref_long[code_col].isin(kc)], sl[sl[code_col].isin(kc)], sk, code_col)["Prevalence_Jaccard"]
            if not suf:  # stratum membership is reference-independent; count once
                row[f"distinct_bot{int(p)}"] = int(sl[sl[code_col].isin(kc)][code_col].nunique())
        ps = np.asarray(pi_star); pos = ps[ps > 0]
        if pos.size:
            thr = np.quantile(pos, 0.25); tail = (ps > 0) & (ps <= thr)
            row[f"tail_pi_bias{suf}"] = float(abs(bags[tail].mean() - ps[tail].mean()))
            row[f"full_pi_L1{suf}"] = float(np.abs(bags - ps).sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--n-seq", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-cal", type=int, default=4000, help="patients per calibration round (resolution 1/n_cal)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--eta", type=float, default=0.7)
    ap.add_argument("--clamp", type=float, default=4.0)
    ap.add_argument("--gen-temp", type=float, default=1.0, help="frozen-decoder sampling temperature; "
                    "<1 MANUFACTURES a real under-emitter (truncated/low-temp mode collapse) so the "
                    "IDENTICAL controller can be tested in the BOOST direction (plan5 A3)")
    ap.add_argument("--gen-topk", type=int, default=0, help="frozen-decoder top-k truncation (0=off); "
                    "another way to manufacture an under-emitter (bias added pre-cut, can rescue a code)")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.2, 0.4], help="static-guidance strengths to compare")
    ap.add_argument("--tail-only", type=int, default=0, help="1=calibrate only the bottom-25% codes")
    ap.add_argument("--rare-frac", type=float, default=0.25)
    ap.add_argument("--pcts", type=int, nargs="+", default=[1, 5, 25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--save-synth-dir", default="", help="if set, save each method's full decoded "
                    "synth.csv under {dir}/{prefix}_{method}_s{seed}/synth.csv for E2/E3 utility/privacy")
    ap.add_argument("--save-prefix", default="calibrun", help="cell-name prefix for saved synth "
                    "(use a per-checkpoint prefix for the E3 over-emission ladder)")
    ap.add_argument("--out", default=str(REPO / "paper2/figures/calib_guidance_probe.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr)); te = set(map(str, te))
    real_long = E._explode_multicat_for_ehr(df, code_col, sk, si, None)
    keep = {p: E._bottom_pct_codes(real_long, code_col, p) for p in args.pcts}
    tr_long = real_long[real_long[sk].astype(str).isin(tr)].reset_index(drop=True)
    te_long = real_long[real_long[sk].astype(str).isin(te)].reset_index(drop=True)  # E1 held-out eval
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    tedf = df[df[sk].astype(str).isin(te)].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = MOD.load_checkpoint(ck, device=dev); mdlm, art = L["mdlm"], L["artifacts"]; lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col, multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    # E1: controller calibrates only to TRAIN pi; we additionally score against the
    # held-out TEST marginal. The de-circularized headline number is the _test one.
    pi_test = compute_pi_star(tedf, subject_col=sk, code_col=code_col, multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    refs = [("", tr_long, pi), ("_test", te_long, pi_test)]
    # Ceiling: PJ that a PERFECT train-marginal copier (synth==train prevalence) would
    # score against the test marginal == weighted Jaccard(train-prev, test-prev). The
    # _test number can't exceed this; it bounds how much train↔test sampling noise
    # alone caps the de-circularized headline.
    ceiling_test_pj = float(np.minimum(pi, pi_test).sum() / max(float(np.maximum(pi, pi_test).sum()), 1e-12))

    # tail mask (bottom rare-frac of positive-prevalence codes) for --tail-only
    pos = pi[pi > 0]; thr = np.quantile(pos, args.rare_frac) if pos.size else 0.0
    tail_mask = ((pi > 0) & (pi <= thr)) if args.tail_only else None

    # static-guidance calibration target π̂ from an unguided batch (γ-guidance ref),
    # measured under the SAME (possibly under-emitting) sampler the controller faces
    _set_seed(0)
    cal0 = sample_guided_batched(mdlm, torch.zeros(V, device=dev), tl, args.n_cal, args.nfe, args.batch, dev,
                                 gen_temp=args.gen_temp, gen_topk=args.gen_topk)
    pi_hat0 = decode_streams_to_bags(torch.as_tensor(cal0, device=dev), multi_offset=lay.multi_offset, n_multi=lay.n_multi).mean(0).cpu().numpy()
    log_ratio = build_log_ratio(pi, pi_hat0, clamp=args.clamp)

    def _spath(cell, seed):
        # Save every seed to a discoverable per-seed cell {dir}/{cell}_s{seed}/synth.csv
        # (direct child of results/{model}/{dataset} so src/eval.py can find it) for the
        # multi-seed E2/E3 grid. Used only when --save-synth-dir is set.
        if args.save_synth_dir:
            return str(Path(args.save_synth_dir) / f"{cell}_s{seed}" / "synth.csv")
        return None

    def st(arr, save_path=None):
        return strata(arr, art, df, sk, si, code_col, refs, keep, args.pcts,
                      lay.multi_offset, lay.n_multi, dev, save_path=save_path)

    print(f"[calib] {args.dataset} ckpt={ck} V={V} n_multi={lay.n_multi} n={args.n_seq} nfe={args.nfe} "
          f"n_cal={args.n_cal} rounds={args.rounds} eta={args.eta} tail_only={args.tail_only} "
          f"gammas={args.gammas} seeds={args.seeds} real_cpt={pi.sum():.1f} cal_cpt={pi_hat0.sum():.1f} "
          f"test_cpt={pi_test.sum():.1f} ceiling_test_PJ={ceiling_test_pj:.4f}", flush=True)
    rows = []

    def log_row(tag, m, extra=""):
        m["cell"] = tag; rows.append(m)
        print(f"[calib] {tag:<20} PJfull={m['PJ_full']:.4f} PJfull_te={m['PJ_full_test']:.4f} "
              f"bot25={m['PJ_bot25']:.4f} bot25_te={m['PJ_bot25_test']:.4f} d25={m['distinct_bot25']} "
              f"uniqPt={m['uniq_pt']:.2f} cpt={m['cpt']:.1f} "
              f"tailBias={m.get('tail_pi_bias', float('nan')):.2e} fullL1={m.get('full_pi_L1', float('nan')):.2f} "
              f"fullL1_te={m.get('full_pi_L1_test', float('nan')):.2f}{extra}", flush=True)

    for seed in args.seeds:
        _set_seed(seed); t0 = time.time()
        v = st(sample_guided_batched(mdlm, torch.zeros(V, device=dev), tl, args.n_seq, args.nfe, args.batch, dev,
                                     gen_temp=args.gen_temp, gen_topk=args.gen_topk),
               save_path=_spath(f"{args.save_prefix}_vanilla", seed))
        v.update({"kind": "vanilla", "seed": seed, "sec": round(time.time()-t0, 1)})
        log_row("vanilla", v, f" ({v['sec']:.0f}s)")

        for gamma in args.gammas:
            bias = _bias_vec(log_ratio, gamma, lay.multi_offset, lay.n_multi, V, dev)
            _set_seed(seed); t0 = time.time()
            g = st(sample_guided_batched(mdlm, bias, tl, args.n_seq, args.nfe, args.batch, dev,
                                         gen_temp=args.gen_temp, gen_topk=args.gen_topk),
                   save_path=_spath(f"{args.save_prefix}_static_g{gamma}", seed))
            g.update({"kind": "static", "gamma": gamma, "seed": seed, "sec": round(time.time()-t0, 1)})
            log_row(f"static-g{gamma}", g, f" ({g['sec']:.0f}s)")

        # calibrated guidance: run the SA loop (seeded), then eval the converged bias
        t0 = time.time()
        bias_cal, trace = calibrate_bias(
            mdlm, pi, multi_offset=lay.multi_offset, n_multi=lay.n_multi, V=V, length=tl,
            n_steps=args.nfe, n_cal=args.n_cal, n_rounds=args.rounds, eta=args.eta,
            clamp=args.clamp, tail_mask=tail_mask, batch=args.batch, device=dev, seed=1000 + seed,
            gen_temp=args.gen_temp, gen_topk=args.gen_topk)
        for d in trace:
            print(f"[calib]   round {d['round']}: tail_bias_mean={d['tail_bias_mean']:.2e} tail_L1={d['tail_L1']:.3f} "
                  f"full_L1={d['full_L1']:.2f} bias|.|={d['bias_abs_mean']:.2f}", flush=True)
        _set_seed(seed)
        c = st(sample_guided_batched(mdlm, bias_cal, tl, args.n_seq, args.nfe, args.batch, dev,
                                     gen_temp=args.gen_temp, gen_topk=args.gen_topk),
               save_path=_spath(f"{args.save_prefix}_calibrated", seed))
        c.update({"kind": "calibrated", "seed": seed, "trace": trace, "sec": round(time.time()-t0, 1)})
        log_row("calibrated", c, f" ({c['sec']:.0f}s, {args.rounds} rounds)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(vv) for k, vv in vars(args).items()}
                   | {"ckpt": ck, "V": V, "ceiling_test_pj": ceiling_test_pj}, "rows": rows},
                  f, indent=2, default=str)

    print(f"\n[calib] ===== mean over seeds (ceiling_test_PJ={ceiling_test_pj:.4f}) =====", flush=True)
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    vbar = np.mean([r["PJ_bot25"] for r in rows if r["cell"] == "vanilla"])
    for cc_ in cells:
        sub = [r for r in rows if r["cell"] == cc_]
        b25 = np.array([r["PJ_bot25"] for r in sub]); pf = np.array([r["PJ_full"] for r in sub])
        pft = np.array([r["PJ_full_test"] for r in sub]); b25t = np.array([r["PJ_bot25_test"] for r in sub])
        up = np.mean([r["uniq_pt"] for r in sub]); tb = np.array([r.get("tail_pi_bias", np.nan) for r in sub])
        print(f"  {cc_:<20} PJfull={pf.mean():.4f} PJfull_te={pft.mean():.4f}  "
              f"bot25={b25.mean():.4f} bot25_te={b25t.mean():.4f} (d_van={b25.mean()-vbar:+.4f})  "
              f"uniqPt={up:.2f}  tailBias={np.nanmean(tb):.2e}", flush=True)
    print(f"\n[calib] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
