"""plan4 P0 #3 (audit blocker) — a REAL inference-time baseline: discriminator guidance.

The audit: beating thinning + static guidance is beating strawmen; a method paper must
beat a *real* inference-time controller. This implements the canonical one — Kim et al.
ICML 2023 discriminator guidance — adapted to the masked-diffusion EHR sampler:

  1. Train a real-vs-vanilla-synth discriminator. We use a LOG-LINEAR discriminator on
     per-patient code-presence (the representation the sampler can be steered in), so the
     optimal score correction log(d/(1−d)) = β·x + β₀ decomposes to a PER-CODE logit bias
     β_c — i.e. discriminator guidance becomes an additive per-code logit bias, applied via
     the same guided_sample machinery as our method.
  2. Crucially, β comes from a MULTIVARIATE logistic fit, so unlike our static guidance
     (univariate one-shot log(π*/π̂₀)) it is COUPLING-AWARE — a genuinely stronger
     open-loop baseline. It is still OPEN-LOOP (no output feedback), which is the axis our
     calibrated guidance adds.

Sweeps the guidance strength λ (β is not in logit units) and reports the best by PJ_test,
saving its synth cell so cooccur_eval.py can score its joint too. Reuses
calib_guidance_probe's data setup + strata eval for apples-to-apples numbers.

Usage:
  conda run -n longehr python paper2/figures/disc_baseline.py --gpu 7 --dataset eicu \
      --ckpt results/mdlm_ehr/eicu/wk5_baseline/checkpoint.pt --seeds 0 1 2
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
sys.path.insert(0, str(REPO / "paper2" / "figures"))
import calib_guidance_probe as CG  # noqa  (reuse data setup + strata + sample_guided_batched)
from sklearn.linear_model import LogisticRegression  # noqa


def real_patient_bags(df, sk, code_col, multi_token_to_idx, n_multi):
    """Per-patient binary presence in the n_multi code space (same index space as
    compute_pi_star / decode_streams_to_bags)."""
    rows = []
    for _, sub in df.groupby(sk, sort=False):
        seen = set()
        for cell in sub[code_col]:
            if cell is None:
                continue
            for v in cell:
                idx = multi_token_to_idx.get(v)
                if idx is not None:
                    seen.add(idx)
        b = np.zeros(n_multi, dtype=np.float32)
        if seen:
            b[list(seen)] = 1.0
        rows.append(b)
    return np.stack(rows) if rows else np.zeros((0, n_multi), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eicu")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/eicu/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--n-seq", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-cal", type=int, default=4000, help="vanilla synth patients for the discriminator")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--clamp", type=float, default=6.0)
    ap.add_argument("--C-reg", type=float, default=1.0, help="logistic L2 inverse-strength")
    ap.add_argument("--pcts", type=int, nargs="+", default=[1, 5, 25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--save-synth-dir", default="")
    ap.add_argument("--save-prefix", default="discrun")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # ---- replicate calib_guidance_probe's data/eval setup (so numbers are comparable) ----
    df, nc, cc, mc, sk, si = CG.load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = CG.ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr = set(map(str, tr)); te = set(map(str, te))
    real_long = CG.E._explode_multicat_for_ehr(df, code_col, sk, si, None)
    keep = {p: CG.E._bottom_pct_codes(real_long, code_col, p) for p in args.pcts}
    tr_long = real_long[real_long[sk].astype(str).isin(tr)].reset_index(drop=True)
    te_long = real_long[real_long[sk].astype(str).isin(te)].reset_index(drop=True)
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    tedf = df[df[sk].astype(str).isin(te)].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = CG.MOD.load_checkpoint(ck, device=dev); mdlm, art = L["mdlm"], L["artifacts"]
    lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = CG.compute_pi_star(trdf, subject_col=sk, code_col=code_col,
                            multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    pi_test = CG.compute_pi_star(tedf, subject_col=sk, code_col=code_col,
                                 multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)
    refs = [("", tr_long, pi), ("_test", te_long, pi_test)]

    def _spath(cell, seed):
        return str(Path(args.save_synth_dir) / f"{cell}_s{seed}" / "synth.csv") if args.save_synth_dir else None

    def st(arr, save_path=None):
        return CG.strata(arr, art, df, sk, si, code_col, refs, keep, args.pcts,
                         lay.multi_offset, lay.n_multi, dev, save_path=save_path)

    # ---- train the discriminator (real vs vanilla synth) ----
    CG._set_seed(0)
    cal0 = CG.sample_guided_batched(mdlm, torch.zeros(V, device=dev), tl, args.n_cal, args.nfe, args.batch, dev)
    B_syn = CG.decode_streams_to_bags(torch.as_tensor(cal0, device=dev),
                                      multi_offset=lay.multi_offset, n_multi=lay.n_multi).cpu().numpy()
    B_real_full = real_patient_bags(trdf, sk, code_col, art["multi_token_to_idx"], lay.n_multi)
    # balance classes: subsample real to n_cal
    rng = np.random.default_rng(0)
    if B_real_full.shape[0] > B_syn.shape[0]:
        B_real = B_real_full[rng.choice(B_real_full.shape[0], B_syn.shape[0], replace=False)]
    else:
        B_real = B_real_full
    X = np.concatenate([B_real, B_syn], 0)
    y = np.concatenate([np.ones(B_real.shape[0]), np.zeros(B_syn.shape[0])])
    clf = LogisticRegression(C=args.C_reg, max_iter=300, solver="lbfgs")
    clf.fit(X, y)
    beta = clf.coef_.ravel().astype(np.float64)   # per-code real-vs-synth log-odds (n_multi,)
    acc = clf.score(X, y)
    print(f"[disc] {args.dataset} V={V} n_multi={lay.n_multi} disc_acc={acc:.3f} "
          f"beta: mean={beta.mean():.3f} |.|mean={np.abs(beta).mean():.3f} "
          f"neg(suppress)={int((beta<0).sum())} pos(boost)={int((beta>0).sum())}", flush=True)

    rows = []

    def log_row(tag, m, extra=""):
        m["cell"] = tag; rows.append(m)
        print(f"[disc] {tag:<18} PJfull_te={m['PJ_full_test']:.4f} bot25_te={m['PJ_bot25_test']:.4f} "
              f"uniqPt={m['uniq_pt']:.2f} cpt={m['cpt']:.1f} fullL1_te={m.get('full_pi_L1_test', float('nan')):.2f}{extra}",
              flush=True)

    # vanilla reference (seed 0)
    CG._set_seed(args.seeds[0])
    v = st(CG.sample_guided_batched(mdlm, torch.zeros(V, device=dev), tl, args.n_seq, args.nfe, args.batch, dev))
    v["kind"] = "vanilla"; log_row("vanilla", v)

    # discriminator-guidance λ sweep (seed 0 to pick λ), then save best across seeds
    best = None
    for lam in args.lambdas:
        bcode = np.clip(lam * beta, -args.clamp, args.clamp)
        bias = CG._bias_vec(torch.as_tensor(bcode, dtype=torch.float32), 1.0,
                            lay.multi_offset, lay.n_multi, V, dev)
        CG._set_seed(args.seeds[0]); t0 = time.time()
        m = st(CG.sample_guided_batched(mdlm, bias, tl, args.n_seq, args.nfe, args.batch, dev))
        m["kind"] = "disc_guidance"; m["lambda"] = lam
        log_row(f"disc λ={lam}", m, f" ({time.time()-t0:.0f}s)")
        if best is None or m["PJ_full_test"] > best["PJ_full_test"]:
            best = m
    lam = best["lambda"]
    print(f"[disc] best λ={lam} (PJ_test={best['PJ_full_test']:.4f}); saving all seeds", flush=True)

    # save the best-λ cell for every seed (for cooccur + multi-seed CI)
    bcode = np.clip(lam * beta, -args.clamp, args.clamp)
    bias = CG._bias_vec(torch.as_tensor(bcode, dtype=torch.float32), 1.0, lay.multi_offset, lay.n_multi, V, dev)
    per_seed = []
    for seed in args.seeds:
        CG._set_seed(seed)
        m = st(CG.sample_guided_batched(mdlm, bias, tl, args.n_seq, args.nfe, args.batch, dev),
               save_path=_spath(f"{args.save_prefix}_disc", seed))
        m["kind"] = "disc_guidance_best"; m["lambda"] = lam; m["seed"] = seed
        per_seed.append(m)
        print(f"[disc]   seed {seed}: PJ_test={m['PJ_full_test']:.4f} cpt={m['cpt']:.1f} uniqPt={m['uniq_pt']:.2f}", flush=True)
    pj = np.array([m["PJ_full_test"] for m in per_seed])
    print(f"[disc] === disc-guidance best λ={lam}: PJ_test={pj.mean():.4f}±{pj.std():.4f} (n={len(per_seed)}) ===", flush=True)

    out = args.out or str(REPO / f"paper2/figures/disc_baseline_{args.dataset}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"config": {k: str(v) for k, v in vars(args).items()} | {"ck": ck, "disc_acc": acc},
                   "rows": rows, "best_lambda": lam, "best_per_seed": per_seed}, f, indent=2, default=str)
    print(f"[disc] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
