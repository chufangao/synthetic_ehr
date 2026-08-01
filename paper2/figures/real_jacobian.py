"""plan5 B3 — finite-difference Jacobian diagonal-dominance check on a REAL EHR generator.

Reviewer B3: Theorem 1's contraction assumes the bias→log-prevalence Jacobian
J = ∂ log π̂ / ∂ b is (strictly) diagonally dominant with positive diagonal — verified
only on the transparent toy LM (e8_toy_lm.jacobian), NOT on a real generator. This script
measures J on an actual MDLM-EHR checkpoint over a subset of measurable (common-stratum)
codes by symmetric finite differences with COMMON RANDOM NUMBERS (same RNG stream for the
± perturbation of each coordinate, so the shared sampling noise cancels), then reports the
diagonal-dominance diagnostics that gate the theorem:

  * diag gain  mean J[c,c]  (>0 and <1 ⇒ positive self-gain, one-shot under-shoots — Lemma 2)
  * row diagonal dominance  |J[c,c]| > Σ_{c'≠c} |J[c,c']|  (the Theorem 1 assumption)
  * off-diagonal fraction ||offdiag||/||J||  (cross-code coupling, why the loop is needed)
  * Gershgorin: every eigenvalue's real part > 0 (so −J is Hurwitz ⇒ the ODE is stable)
  * spectral radius ρ(I−ηJ) (the predicted contraction rate)

This scopes Theorem 1 honestly to what holds on real EHR (Limitations vii).

Usage:
  conda run -n longehr python paper2/figures/real_jacobian.py --gpu 4 \
      --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --n-codes 24 --n-jac 2000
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
from _logit_guidance import guided_sample  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa

EPS = 1e-6


def g_model(pi):
    """Poisson-union prediction for the log-prevalence diagonal gain.

    Patient-level presence Π = 1−exp(−λ) with λ the expected emission count; a unit
    logit bias scales λ multiplicatively to first order, so
      ∂ log Π / ∂ b = λ e^{−λ} / (1−e^{−λ}) = −(1−Π) log(1−Π) / Π.
    Depends on the REALIZED baseline prevalence π̂₀ only — no free parameters.
    """
    pi = np.clip(np.asarray(pi, dtype=float), EPS, 1 - EPS)
    return -(1 - pi) * np.log(1 - pi) / pi


@torch.no_grad()
def _presence(mdlm, b_codes, V, tl, n, nfe, batch, dev, multi_offset, n_multi, seed, gen_temp):
    """Per-code patient-level prevalence under per-code bias `b_codes`, seeded (CRN)."""
    bias = torch.zeros(V, device=dev)
    bias[multi_offset:multi_offset + n_multi] = torch.as_tensor(b_codes, dtype=torch.float32, device=dev)
    torch.manual_seed(int(seed))                       # CRN: identical stream for + and −
    chunks, rem = [], int(n)
    while rem > 0:
        bb = min(int(batch), rem)
        chunks.append(guided_sample(mdlm, bb, tl, bias=bias, n_steps=nfe, device=dev, gen_temp=gen_temp))
        rem -= bb
    streams = torch.cat(chunks, 0)[:int(n)]
    return decode_streams_to_bags(streams, multi_offset=multi_offset, n_multi=n_multi).mean(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="4")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--n-jac", type=int, default=2000, help="patients per ± perturbation")
    ap.add_argument("--n-codes", type=int, default=24, help="measurable codes (top by train prevalence)")
    ap.add_argument("--jac-eps", type=float, default=0.5)
    ap.add_argument("--eta", type=float, default=0.7)
    ap.add_argument("--gen-temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pi0", type=int, default=8000, help="patients for the b=0 baseline π̂₀ estimate")
    ap.add_argument("--pi0-only", action="store_true",
                    help="skip the Jacobian loop; estimate π̂₀ at b=0 and merge g(π̂₀)-fit stats into --out")
    ap.add_argument("--out", default=str(REPO / "paper2/figures/real_jacobian.json"))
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
    # measurable subset M: the n_codes most prevalent codes (log-presence stable here)
    M = np.argsort(pi)[::-1][:args.n_codes].copy()
    print(f"[jac] {args.dataset} ckpt={ck} |M|={len(M)} n_jac={args.n_jac} eps={args.jac_eps} "
          f"gen_temp={args.gen_temp}  M π*∈[{pi[M].min():.3f},{pi[M].max():.3f}]", flush=True)

    b0 = np.zeros(lay.n_multi)

    # realized baseline prevalence π̂₀ at b=0 — the input to the Poisson-union model g(π̂₀)
    t0 = time.time()
    pi0_full = _presence(mdlm, b0, V, tl, args.n_pi0, args.nfe, args.batch, dev,
                         lay.multi_offset, lay.n_multi, args.seed + 999, args.gen_temp)
    pi0 = pi0_full[M]
    print(f"[jac] π̂₀ at b=0 over M: [{pi0.min():.3f},{pi0.max():.3f}] "
          f"(n={args.n_pi0}, {time.time()-t0:.0f}s)", flush=True)

    def _gfit_fields(diag_arr):
        from scipy.stats import pearsonr, spearmanr
        gp = g_model(pi0)
        pr, sr = pearsonr(diag_arr, gp), spearmanr(diag_arr, gp)
        return {
            "n_pi0": int(args.n_pi0),
            "pi0_hat": pi0.tolist(),
            "g_pred": gp.tolist(),
            "g_pred_mean": float(gp.mean()),
            "gfit_pearson_r": float(pr[0]), "gfit_pearson_p": float(pr[1]),
            "gfit_spearman_r": float(sr.correlation), "gfit_spearman_p": float(sr.pvalue),
        }

    if args.pi0_only:
        prev = json.load(open(args.out))
        assert prev["M_code_idx"] == [int(x) for x in M], "M mismatch vs saved Jacobian — rerun full"
        diag = np.array(prev["diag"])
        prev.update(_gfit_fields(diag))
        json.dump(prev, open(args.out, "w"), indent=2)
        print(f"[jac] measured diag mean={diag.mean():.3f}  g(π̂₀) mean={prev['g_pred_mean']:.3f}", flush=True)
        print(f"[jac] per-code fit: Pearson r={prev['gfit_pearson_r']:.3f} (p={prev['gfit_pearson_p']:.2g})  "
              f"Spearman ρ={prev['gfit_spearman_r']:.3f} (p={prev['gfit_spearman_p']:.2g})", flush=True)
        print(f"[jac] merged π̂₀ + g-fit into {args.out}", flush=True)
        return
    Kc = len(M)
    Jm = np.zeros((Kc, Kc))                            # J restricted to M×M
    t0 = time.time()
    for j, cp in enumerate(M):
        bp = b0.copy(); bm = b0.copy()
        bp[cp] += args.jac_eps; bm[cp] -= args.jac_eps
        sd = args.seed + 1000 + j                      # CRN: same seed for + and −
        php = _presence(mdlm, bp, V, tl, args.n_jac, args.nfe, args.batch, dev, lay.multi_offset, lay.n_multi, sd, args.gen_temp)
        phm = _presence(mdlm, bm, V, tl, args.n_jac, args.nfe, args.batch, dev, lay.multi_offset, lay.n_multi, sd, args.gen_temp)
        col = (np.log(np.clip(php[M], EPS, None)) - np.log(np.clip(phm[M], EPS, None))) / (2 * args.jac_eps)
        Jm[:, j] = col
        if j % 6 == 0 or j == Kc - 1:
            print(f"[jac]   col {j+1}/{Kc} (code idx {cp}) diag={col[j]:+.3f}  ({time.time()-t0:.0f}s)", flush=True)

    diag = np.diag(Jm)
    offdiag = Jm - np.diag(diag)
    row_offsum = np.abs(offdiag).sum(axis=1)
    dom = np.abs(diag) > row_offsum                    # strict row diagonal dominance
    off_frac = float(np.linalg.norm(offdiag) / (np.linalg.norm(Jm) + EPS))
    eig = np.linalg.eigvals(Jm)
    rho_contract = float(np.max(np.abs(np.linalg.eigvals(np.eye(Kc) - args.eta * Jm))))
    # Gershgorin lower bound on Re(λ): min_c (J[c,c] − Σ_{c'≠c}|J[c,c']|)
    gersh_lb = float(np.min(diag - row_offsum))

    summary = {
        "n_codes": int(Kc), "n_jac": int(args.n_jac), "jac_eps": args.jac_eps, "eta": args.eta,
        "gen_temp": args.gen_temp,
        "diag_gain_mean": float(diag.mean()), "diag_gain_min": float(diag.min()),
        "diag_gain_max": float(diag.max()),
        "frac_diagonally_dominant": float(dom.mean()),
        "n_diagonally_dominant": int(dom.sum()),
        "offdiag_frac": off_frac,
        "min_eig_real": float(eig.real.min()), "frac_eig_real_pos": float((eig.real > 0).mean()),
        "gershgorin_lb_real": gersh_lb,
        "contraction_rho_pred": rho_contract,
        "diag": diag.tolist(), "row_offsum": row_offsum.tolist(),
        "M_code_idx": [int(x) for x in M], "M_pi_star": [float(pi[c]) for c in M],
        "J": Jm.tolist(),
        **_gfit_fields(diag),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=2)
    print(f"[jac] === diagonal-dominance on real EHR (M={Kc} common codes) ===", flush=True)
    print(f"[jac] diag gain mean={diag.mean():.3f} (min {diag.min():.3f}, max {diag.max():.3f}); "
          f"<1 ⇒ one-shot under-shoots (Lemma 2)", flush=True)
    print(f"[jac] diagonally dominant rows: {dom.sum()}/{Kc} ({100*dom.mean():.0f}%);  "
          f"||offdiag||/||J||={off_frac:.3f}", flush=True)
    print(f"[jac] eig(J) min Re={eig.real.min():+.3f}, frac Re>0={100*(eig.real>0).mean():.0f}%;  "
          f"Gershgorin Re-lb={gersh_lb:+.3f};  ρ(I−ηJ)={rho_contract:.3f}", flush=True)
    print(f"[jac] verdict: {'diagonal dominance + positive-real spectrum HOLD' if dom.mean()>0.8 and eig.real.min()>0 else 'PARTIAL — scope Theorem 1 to the dominant-row subset'} on real EHR", flush=True)
    print(f"[jac] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
