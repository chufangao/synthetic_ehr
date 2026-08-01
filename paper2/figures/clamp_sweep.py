"""plan5 B7 — make the clamp recipe "C ≳ log(π̂₀/π*) of the worst over-emitter" TESTABLE.

Reviewer B7: the clamp C is a tuning burden. The paper's recipe is to read C off the
measured over-emission tail (C ≳ log(π̂₀/π*) for the worst-miscalibrated code). This sweep
runs the IDENTICAL controller at a ladder of clamp values on one checkpoint and reports,
per C: held-out-test Prevalence-Jaccard, full-vocab L1, codes-per-patient, and the fraction
of positive-prevalence codes pinned at ±C. The prediction the recipe makes — PJ_test climbs
with C then PLATEAUS once C exceeds the required log-ratio, while the pinned fraction falls —
is exactly what makes the recipe a recipe rather than a free hyperparameter. We mark the
data-driven C* = high-percentile |log(π̂₀/π*)| so the plateau can be read against it.

Single-seed sensitivity sweep (the headline numbers are 5-seed in Table 1); GPU.

Usage:
  conda run -n longehr python paper2/figures/clamp_sweep.py --gpu 3 \
      --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --clamps 2 3 4 6 8
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
import run_mdlm_ehr as MOD  # noqa
from _pearson_potential import compute_pi_star, decode_streams_to_bags  # noqa
from _logit_guidance import guided_sample, calibrate_bias  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa

EPS = 1e-12


def _wj(a, b):
    """Weighted (Prevalence) Jaccard of two non-negative vectors."""
    return float(np.minimum(a, b).sum() / max(np.maximum(a, b).sum(), EPS))


@torch.no_grad()
def _bags_mean(mdlm, bias, V, tl, n, nfe, batch, dev, multi_offset, n_multi, seed):
    torch.manual_seed(int(seed))
    chunks, rem = [], int(n)
    while rem > 0:
        bb = min(int(batch), rem)
        chunks.append(guided_sample(mdlm, bb, tl, bias=bias, n_steps=nfe, device=dev))
        rem -= bb
    streams = torch.cat(chunks, 0)[:int(n)]
    return decode_streams_to_bags(streams, multi_offset=multi_offset, n_multi=n_multi).mean(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--n-seq", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--n-cal", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--eta", type=float, default=0.7)
    ap.add_argument("--clamps", type=float, nargs="+", default=[2, 3, 4, 6, 8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "paper2/figures/clamp_sweep.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr)); te = set(map(str, te))
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    tedf = df[df[sk].astype(str).isin(te)].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = MOD.load_checkpoint(ck, device=dev); mdlm, art = L["mdlm"], L["artifacts"]
    lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col,
                         multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    pi_test = compute_pi_star(tedf, subject_col=sk, code_col=code_col,
                              multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    ceiling = _wj(pi, pi_test)
    pos = pi > 0

    def assemble(bc):
        b = torch.zeros(V, device=dev)
        b[lay.multi_offset:lay.multi_offset + lay.n_multi] = torch.as_tensor(bc, dtype=torch.float32, device=dev)
        return b

    # vanilla (C-independent) + the data-driven recommended clamp from the over-emission tail
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    syn0 = _bags_mean(mdlm, torch.zeros(V, device=dev), V, tl, args.n_seq, args.nfe, args.batch, dev,
                      lay.multi_offset, lay.n_multi, args.seed)
    logratio = np.abs(np.log(np.clip(pi[pos], EPS, None)) - np.log(np.clip(syn0[pos], EPS, None)))
    c_star = float(np.percentile(logratio, 99))         # recipe: C ≳ this
    pj0 = _wj(syn0, pi_test)
    print(f"[clamp] {args.dataset} ckpt={ck} ceiling_test_PJ={ceiling:.4f} vanilla cpt={syn0.sum():.1f} "
          f"PJ_test={pj0:.4f}  data-driven C*≈P99|log(π̂₀/π*)|={c_star:.2f}", flush=True)
    print(f"[clamp] {'C':>5}{'PJ_test':>9}{'fullL1_te':>11}{'cpt':>7}{'%pinned':>9}{'bias|.|':>9}", flush=True)

    rows = [{"clamp": 0.0, "PJ_test": pj0, "cpt": float(syn0.sum()), "vanilla": True}]
    for C in args.clamps:
        t0 = time.time()
        bias_cal, trace = calibrate_bias(
            mdlm, pi, multi_offset=lay.multi_offset, n_multi=lay.n_multi, V=V, length=tl,
            n_steps=args.nfe, n_cal=args.n_cal, n_rounds=args.rounds, eta=args.eta,
            clamp=float(C), batch=args.batch, device=dev, seed=1000 + args.seed)
        bc = bias_cal[lay.multi_offset:lay.multi_offset + lay.n_multi].cpu().numpy()
        syn = _bags_mean(mdlm, bias_cal, V, tl, args.n_seq, args.nfe, args.batch, dev,
                         lay.multi_offset, lay.n_multi, args.seed)
        pj = _wj(syn, pi_test); l1 = float(np.abs(syn - pi_test).sum()); cpt = float(syn.sum())
        pinned = float(np.mean(np.abs(bc[pos]) >= C - 1e-6))
        babs = float(np.abs(bc[pos]).mean())
        rows.append({"clamp": float(C), "PJ_test": pj, "fullL1_test": l1, "cpt": cpt,
                     "frac_pinned": pinned, "bias_abs_mean": babs, "sec": round(time.time() - t0, 1)})
        print(f"[clamp] {C:>5.0f}{pj:>9.4f}{l1:>11.2f}{cpt:>7.1f}{100*pinned:>8.0f}%{babs:>9.2f}  ({time.time()-t0:.0f}s)", flush=True)

    out = {"dataset": args.dataset, "ckpt": ck, "ceiling_test_pj": ceiling, "vanilla_pj_test": pj0,
           "c_star_p99": c_star, "n_seq": args.n_seq, "n_cal": args.n_cal, "rounds": args.rounds,
           "seed": args.seed, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"[clamp] recipe check: PJ_test should rise with C then plateau near C*≈{c_star:.1f}; "
          f"pinned fraction should fall. wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
