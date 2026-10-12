"""plan5 A3 — find a frozen-decoder setting that MANUFACTURES a real EHR under-emitter.

wk5_baseline OVER-emits at temp=1 (cpt~82 vs real~14). To test the controller in the
BOOST direction on a REAL generator we first need a sampler that UNDER-emits the rare
tail — the truncated / low-temperature mode-collapse regime (Holtzman et al. 2020).
This sweeps gen_temp (<1) and gen_topk and reports, per setting, the realized
codes-per-patient, unique-patient rate, and the rare-tail (bottom-25% by train prev)
realized-vs-real prevalence ratio, so we can pick a clean under-emitter (cpt below real,
rare ratio <1, diversity intact) for the full A3 run.

Usage:
  conda run -n longehr python paper2/figures/_a3_underemit_diag.py --gpu 0 \
      --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-seq 800
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
import run_mdlm_ehr as MOD  # noqa
from _pearson_potential import compute_pi_star, decode_streams_to_bags  # noqa
from _logit_guidance import guided_sample  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa


@torch.no_grad()
def _bags(mdlm, V, tl, n, nfe, batch, dev, multi_offset, n_multi, gen_temp, gen_topk):
    chunks, rem = [], n
    while rem > 0:
        b = min(batch, rem)
        chunks.append(guided_sample(mdlm, b, tl, bias=torch.zeros(V, device=dev), n_steps=nfe,
                                    device=dev, gen_temp=gen_temp, gen_topk=gen_topk))
        rem -= b
    streams = torch.cat(chunks, 0)[:n]
    bags = decode_streams_to_bags(streams, multi_offset=multi_offset, n_multi=n_multi)  # (n, n_multi)
    return bags.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--n-seq", type=int, default=800)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--temps", type=float, nargs="+", default=[1.0, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
    ap.add_argument("--topks", type=int, nargs="+", default=[3, 1])
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr))
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = MOD.load_checkpoint(ck, device=dev); mdlm, art = L["mdlm"], L["artifacts"]
    lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col,
                         multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    real_cpt = float(pi.sum())
    pos = pi[pi > 0]; thr = np.quantile(pos, 0.25)
    tail = (pi > 0) & (pi <= thr)
    real_tail = float(pi[tail].mean())
    print(f"[a3-diag] {args.dataset} real_cpt={real_cpt:.1f} n_codes={lay.n_multi} "
          f"rare(bot25)_codes={int(tail.sum())} real_rare_mean_prev={real_tail:.2e}", flush=True)
    print(f"[a3-diag] {'setting':<14}{'cpt':>7}{'cpt/real':>9}{'uniqPt':>8}{'rare_prev':>11}{'rare/real':>10}", flush=True)

    settings = [("temp", t) for t in args.temps] + [("topk", k) for k in args.topks]
    for kind, val in settings:
        gen_temp = float(val) if kind == "temp" else 1.0
        gen_topk = int(val) if kind == "topk" else 0
        bags = _bags(mdlm, V, tl, args.n_seq, args.nfe, args.batch, dev, lay.multi_offset, lay.n_multi,
                     gen_temp, gen_topk)
        prev = bags.mean(0)                       # realized per-code prevalence
        cpt = float(prev.sum())
        uniq = len({tuple(np.nonzero(r)[0]) for r in (bags > 0)}) / max(len(bags), 1)
        rare_prev = float(prev[tail].mean())
        tag = f"temp={val}" if kind == "temp" else f"topk={val}"
        print(f"[a3-diag] {tag:<14}{cpt:>7.1f}{cpt/real_cpt:>9.2f}{uniq:>8.2f}"
              f"{rare_prev:>11.2e}{rare_prev/max(real_tail,1e-12):>10.2f}", flush=True)


if __name__ == "__main__":
    main()
