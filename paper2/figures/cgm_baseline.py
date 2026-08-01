"""B1 / plan5 §5.3 Part 1(1a) -- CGM-objective-on-our-actuator head-to-head.

The reviewer asks for an empirical comparison vs. the closest prior art, CGM
(Smith et al. 2025, arXiv:2510.10020, "Calibrating Generative Models to
Distributional Constraints"). CGM is *defined* by fine-tuning the generator
weights theta to minimize the CGM-relax loss

    L(theta) = || E_{p_theta}[h] - pi* ||^2 + lambda * KL(p_theta || p_base),

a constrained KL-minimization solved by stochastic gradient descent on theta. A
naive bake-off would strawman it (CGM needs white-box gradient fine-tuning; ours
is training-free). So we isolate the MECHANISM: hold the actuator fixed at our
per-code logit bias `b` -- p_b is exactly an exponential tilt of the FROZEN
sampler, no weight change -- and set `b` by CGM-relax's gradient instead of our
Robbins-Monro log-residual step. Everything else (sampler, measurement closure,
metric suite, eval-n, seeds) is held identical, so the ONLY difference is the
update rule. We additionally tune CGM's (eta, lambda) >= as hard as ours and give
it more rounds (gradient descent is slower), so the result is not a tuning
strawman.

Predicted + reported finding: CGM-relax matches RM on the aggregate / common-code
marginal but leaves the RARE tail miscalibrated, because the squared LINEAR
residual ||pi_hat - pi*||^2 has a gradient dominated by common codes (for a rare
code both pi_hat_c - pi*_c and the sensitivity pi_hat_c(1-pi_hat_c) are tiny). RM
drives the LOG residual, equal-weight per code in log-space -- a natural diagonal
preconditioner for a heavy-tailed marginal. The operational delta to FULL CGM
(weight fine-tuning: N x compute, a new non-reusable model per target, joint /
privacy drift risk) is stated in the paper's Related-work / Baselines text and the
tab:priorart compute column; this script quantifies the objective-geometry delta.

Usage (longehr env python, NOT conda run -- it mangles --n* flags):
  CUDA_VISIBLE_DEVICES=3 /home/chufan2/miniconda3/envs/longehr/bin/python \
    paper2/figures/cgm_baseline.py --gpu 0 \
    --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
    --n-seq 6000 --n-cal 2000 --rm-rounds 5 --cgm-rounds 20 \
    --cgm-etas 2 5 10 20 --cgm-lams 0 0.05 --seeds 0 \
    --out paper2/figures/cgm_baseline_n6k_s0.json
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
sys.path.insert(0, str(REPO / "paper2" / "figures"))
import run_mdlm_ehr as MOD  # noqa
import eval as E  # noqa
from _pearson_potential import compute_pi_star, decode_streams_to_bags  # noqa
from _logit_guidance import guided_sample, calibrate_bias  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa
# reuse the probe's exact loaders / metric machinery so the comparison is apples-to-apples
from calib_guidance_probe import _set_seed, sample_guided_batched, strata  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--n-seq", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-cal", type=int, default=2000)
    ap.add_argument("--rm-rounds", type=int, default=5, help="RM rounds (our controller)")
    ap.add_argument("--rm-eta", type=float, default=0.7)
    ap.add_argument("--cgm-rounds", type=int, default=20, help="CGM rounds (gradient descent is slower; give it more)")
    ap.add_argument("--cgm-etas", type=float, nargs="+", default=[2.0, 5.0, 10.0, 20.0],
                    help="CGM-relax step grid (tuned >= as hard as ours, fairness)")
    ap.add_argument("--cgm-lams", type=float, nargs="+", default=[0.0, 0.05],
                    help="CGM KL-anchor weights lambda")
    ap.add_argument("--clamp", type=float, default=4.0)
    ap.add_argument("--pcts", type=int, nargs="+", default=[1, 5, 25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=str(REPO / "paper2/figures/cgm_baseline.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr)); te = set(map(str, te))
    real_long = E._explode_multicat_for_ehr(df, code_col, sk, si, None)
    keep = {p: E._bottom_pct_codes(real_long, code_col, p) for p in args.pcts}
    tr_long = real_long[real_long[sk].astype(str).isin(tr)].reset_index(drop=True)
    te_long = real_long[real_long[sk].astype(str).isin(te)].reset_index(drop=True)
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    tedf = df[df[sk].astype(str).isin(te)].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = MOD.load_checkpoint(ck, device=dev); mdlm, art = L["mdlm"], L["artifacts"]; lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col, multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    pi_test = compute_pi_star(tedf, subject_col=sk, code_col=code_col, multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    refs = [("", tr_long, pi), ("_test", te_long, pi_test)]
    ceiling_test_pj = float(np.minimum(pi, pi_test).sum() / max(float(np.maximum(pi, pi_test).sum()), 1e-12))

    def st(arr):
        return strata(arr, art, df, sk, si, code_col, refs, keep, args.pcts,
                      lay.multi_offset, lay.n_multi, dev, save_path=None)

    # forward-draw accounting (the compute column): both RM and CGM spend
    # rounds*n_cal calibration draws + n_seq final draws. Equal-actuator => the
    # proxy isolates the OBJECTIVE; full CGM additionally pays the fine-tuning cost.
    def draws(rounds):
        return int(rounds) * int(args.n_cal) + int(args.n_seq)

    print(f"[cgm] {args.dataset} ckpt={ck} V={V} n_multi={lay.n_multi} n={args.n_seq} nfe={args.nfe} "
          f"n_cal={args.n_cal} rm_rounds={args.rm_rounds} cgm_rounds={args.cgm_rounds} "
          f"cgm_etas={args.cgm_etas} cgm_lams={args.cgm_lams} seeds={args.seeds} "
          f"real_cpt={pi.sum():.1f} test_cpt={pi_test.sum():.1f} ceiling_test_PJ={ceiling_test_pj:.4f}", flush=True)
    rows = []

    def log_row(tag, m):
        m["cell"] = tag; rows.append(m)
        print(f"[cgm] {tag:<22} PJfull_te={m['PJ_full_test']:.4f} bot25_te={m['PJ_bot25_test']:.4f} "
              f"bot5_te={m['PJ_bot5_test']:.4f} uniqPt={m['uniq_pt']:.2f} cpt={m['cpt']:.1f} "
              f"tailBias_te={m.get('tail_pi_bias_test', float('nan')):.2e} "
              f"fullL1_te={m.get('full_pi_L1_test', float('nan')):.2f} draws={m.get('draws','-')}", flush=True)

    for seed in args.seeds:
        # vanilla reference
        _set_seed(seed); t0 = time.time()
        v = st(sample_guided_batched(mdlm, torch.zeros(V, device=dev), tl, args.n_seq, args.nfe, args.batch, dev))
        v.update({"kind": "vanilla", "seed": seed, "draws": args.n_seq, "sec": round(time.time()-t0, 1)})
        log_row("vanilla", v)

        # ours: Robbins-Monro (controller="rm")
        t0 = time.time()
        bias_rm, trace_rm = calibrate_bias(
            mdlm, pi, multi_offset=lay.multi_offset, n_multi=lay.n_multi, V=V, length=tl,
            n_steps=args.nfe, n_cal=args.n_cal, n_rounds=args.rm_rounds, eta=args.rm_eta,
            clamp=args.clamp, batch=args.batch, device=dev, seed=1000 + seed, controller="rm")
        _set_seed(seed)
        r = st(sample_guided_batched(mdlm, bias_rm, tl, args.n_seq, args.nfe, args.batch, dev))
        r.update({"kind": "rm", "seed": seed, "trace": trace_rm, "draws": draws(args.rm_rounds),
                  "sec": round(time.time()-t0, 1)})
        log_row("rm (ours)", r)

        # CGM-relax on our actuator, swept (eta, lambda)
        for lam in args.cgm_lams:
            for eta in args.cgm_etas:
                t0 = time.time()
                bias_cg, trace_cg = calibrate_bias(
                    mdlm, pi, multi_offset=lay.multi_offset, n_multi=lay.n_multi, V=V, length=tl,
                    n_steps=args.nfe, n_cal=args.n_cal, n_rounds=args.cgm_rounds, eta=eta,
                    clamp=args.clamp, batch=args.batch, device=dev, seed=1000 + seed,
                    controller="cgm", cgm_lam=lam)
                _set_seed(seed)
                c = st(sample_guided_batched(mdlm, bias_cg, tl, args.n_seq, args.nfe, args.batch, dev))
                c.update({"kind": "cgm", "seed": seed, "cgm_eta": eta, "cgm_lam": lam,
                          "trace": trace_cg, "draws": draws(args.cgm_rounds), "sec": round(time.time()-t0, 1)})
                log_row(f"cgm-relax e{eta}_l{lam}", c)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(vv) for k, vv in vars(args).items()}
                   | {"ckpt": ck, "V": V, "ceiling_test_pj": ceiling_test_pj}, "rows": rows},
                  f, indent=2, default=str)
    print(f"\n[cgm] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
