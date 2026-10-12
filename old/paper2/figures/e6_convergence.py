"""plan4 §3 E6 — convergence characterization (replaces the "provably drives to π*"
overclaim with a measured one).

Runs the Robbins–Monro calibrator for many rounds under a FIXED step (η=0.7, converges
to a neighborhood) and DECREASING steps (ηₖ=η/(k+1) harmonic, η/√(k+1); Σηₖ=∞, Σηₖ²<∞)
and reports the per-round full-L1 / tail-L1 trajectory, the asymptotic residual, and the
clamp characterization (how many codes pin at ±C, and the residual the π*=0 pins leave).
No big eval — just the calibration loops, so it is cheap.

Usage:
  conda run -n longehr python paper2/figures/e6_convergence.py --gpu 0 --rounds 12 \
      --schedules fixed harmonic sqrt --n-cal 2000 --eta 0.7
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
import run_mdlm_ehr as MOD  # noqa
from _pearson_potential import compute_pi_star  # noqa
from _logit_guidance import calibrate_bias  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-cal", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--eta", type=float, default=0.7)
    ap.add_argument("--clamp", type=float, default=4.0)
    ap.add_argument("--schedules", nargs="+", default=["fixed", "harmonic", "sqrt"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "paper2/figures/e6_convergence.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, _ = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir); tr = set(map(str, tr))
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = MOD.load_checkpoint(ck, device=dev); mdlm, art = L["mdlm"], L["artifacts"]
    lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col,
                         multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    print(f"[e6] ckpt={ck} V={V} n_multi={lay.n_multi} rounds={args.rounds} n_cal={args.n_cal} "
          f"eta={args.eta} schedules={args.schedules}", flush=True)

    results = {}
    for sched in args.schedules:
        t0 = time.time()
        bias_V, trace = calibrate_bias(
            mdlm, pi, multi_offset=lay.multi_offset, n_multi=lay.n_multi, V=V, length=tl,
            n_steps=args.nfe, n_cal=args.n_cal, n_rounds=args.rounds, eta=args.eta,
            step_schedule=sched, clamp=args.clamp, batch=args.batch, device=dev, seed=1000 + args.seed)
        bc = bias_V[lay.multi_offset:lay.multi_offset + lay.n_multi].cpu().numpy()
        n_pos = int((pi > 0).sum()); n_zero = int((pi <= 0).sum())
        at_hi = int((bc >= args.clamp - 1e-6).sum())
        at_lo_all = int((bc <= -args.clamp + 1e-6).sum())
        at_lo_pos = int(((bc <= -args.clamp + 1e-6) & (pi > 0)).sum())  # positive-π codes pinned low
        last = trace[-1]
        results[sched] = {"trace": trace, "final_full_L1": last["full_L1"],
                          "final_tail_L1": last["tail_L1"], "sec": round(time.time() - t0, 1),
                          "clamp_hi": at_hi, "clamp_lo_total": at_lo_all,
                          "clamp_lo_pos": at_lo_pos, "n_pos": n_pos, "n_zero": n_zero}
        print(f"\n[e6] schedule={sched}  ({results[sched]['sec']:.0f}s)", flush=True)
        for d in trace:
            print(f"  r{d['round']:>2} eta_k={d.get('eta_k', float('nan')):.3f} "
                  f"full_L1={d['full_L1']:.2f} tail_L1={d['tail_L1']:.3f} "
                  f"bias|.|={d['bias_abs_mean']:.2f}", flush=True)
        # convergence diagnostic: last-3 mean and round-to-round change
        l1s = [d["full_L1"] for d in trace]
        tail3 = np.mean(l1s[-3:]) if len(l1s) >= 3 else l1s[-1]
        print(f"  -> final full_L1={last['full_L1']:.2f} (last3 mean {tail3:.2f}), "
              f"tail_L1={last['tail_L1']:.3f}; codes pinned +C={at_hi}, "
              f"pos-codes pinned -C={at_lo_pos}, π*=0 pins={n_zero} "
              f"(exp(-C)={np.exp(-args.clamp):.4f} residual prevalence each)", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(v) for k, v in vars(args).items()} | {"ckpt": ck, "V": V}, "results": results},
                  f, indent=2, default=str)
    print(f"\n[e6] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
