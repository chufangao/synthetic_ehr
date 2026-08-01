"""R2 (review W6): quantify the gap between the controller's INCLUSIVE pi-hat
(decode_streams_to_bags: any code token anywhere in the raw stream, including
after EOS) and the STRUCTURED pi-hat the eval scores (run_mdlm_ehr's
EOS-truncated visit-structured decode), on one wk5 batch at the headline
temperature. If the gap is small the current pipeline stands with a
justification paragraph; if large, the controller should measure the
structured statistic (code+rerun).

Usage:
  CUDA_VISIBLE_DEVICES=<g> .../envs/longehr/bin/python paper2/figures/r2_pihat_gap.py \
      --n-seq 2000 --gen-temp 1.0 --out paper2/figures/r2_pihat_gap.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
import run_mdlm_ehr as MOD  # noqa
from _pearson_potential import compute_pi_star, decode_streams_to_bags  # noqa
from _logit_guidance import guided_sample  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n-seq", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--gen-temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "paper2/figures/r2_pihat_gap.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, _ = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    trdf = df[df[sk].astype(str).isin(set(map(str, tr)))].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = MOD.load_checkpoint(ck, device=dev)
    mdlm, art = L["mdlm"], L["artifacts"]; lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col,
                         multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    outs, rem = [], args.n_seq
    zero_bias = torch.zeros(V, device=dev)
    while rem > 0:
        b = min(args.batch, rem)
        outs.append(guided_sample(mdlm, b, tl, bias=zero_bias, n_steps=args.nfe,
                                  device=dev, gen_temp=args.gen_temp).cpu().numpy())
        rem -= b
    arr = np.concatenate(outs, 0)[:args.n_seq]

    # inclusive: what the controller measures (any code token in the raw stream)
    pi_incl = decode_streams_to_bags(torch.as_tensor(arr, device=dev),
                                     multi_offset=lay.multi_offset,
                                     n_multi=lay.n_multi).mean(0).cpu().numpy()
    # structured: the EOS-truncated visit decode the eval scores
    sdf = MOD._decode_to_long_df(arr, art, sequence_key=sk, sequence_index=si,
                                 df_columns=list(df.columns), ref_df=df)
    pi_struct = compute_pi_star(sdf, subject_col=sk, code_col=code_col,
                                multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)

    d = pi_incl - pi_struct
    pos = pi[pi > 0]; thr = np.quantile(pos, 0.25) if pos.size else 0.0
    tail = (pi > 0) & (pi <= thr)
    res = {
        "config": {k: str(v) for k, v in vars(args).items()},
        "cpt_incl": float(pi_incl.sum()), "cpt_struct": float(pi_struct.sum()),
        "cpt_real_train": float(pi.sum()),
        "L1_incl_vs_struct": float(np.abs(d).sum()),
        "L1_incl_vs_pistar": float(np.abs(pi_incl - pi).sum()),
        "L1_struct_vs_pistar": float(np.abs(pi_struct - pi).sum()),
        "max_abs_gap": float(np.abs(d).max()),
        "mean_ratio_incl_over_struct_nonzero": float(
            np.mean(pi_incl[pi_struct > 0] / pi_struct[pi_struct > 0])) if (pi_struct > 0).any() else None,
        "n_codes_incl_gt_struct": int((d > 1.0 / args.n_seq).sum()),
        "n_codes_struct_gt_incl": int((d < -1.0 / args.n_seq).sum()),
        "tail_L1_incl_vs_struct": float(np.abs(d[tail]).sum()),
        "tail_bias_incl": float(pi_incl[tail].mean() - pi[tail].mean()),
        "tail_bias_struct": float(pi_struct[tail].mean() - pi[tail].mean()),
        "pearson_incl_struct": float(np.corrcoef(pi_incl, pi_struct)[0, 1]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    for k, v in res.items():
        if k != "config":
            print(f"  {k:>36} = {v}")
    print(f"[r2] wrote {args.out}")


if __name__ == "__main__":
    main()
