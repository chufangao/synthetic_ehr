"""plan4 §9 -- decisive probe of Guided-Proposal (Twisted) Feynman-Kac (FK-G).

The v3 re-analysis left two endpoints: reweighting-only FK (untwisted proposal)
is unbiased but collapses diversity trying to reach sub-1/M targets; token-level
logit-adjustment guidance reaches them at uniqPt~1.0 but is a *biased* heuristic
(no guarantee it matches the reward-tilted target). FK-G marries them: it uses
the guidance-twisted reverse kernel as the SMC proposal and keeps the FK
importance weights / resampling as the asymptotically-exact correction.

This probe runs, at MATCHED n and shared seeds, the four cells of §9.3 plus the
two sanity limits:

  * vanilla        -- plain ancestral sampling (γ=0, λ=0).
  * guidance       -- biased token-level guidance (`guided_sample`), no SMC.
  * reweight-FK    -- untwisted-proposal FK (`fk_sample`), the v3 wall.
  * FK-G           -- guided proposal + IS weights (`fk_guided_sample`), novel.

and reports, per cell: PJ_full + bot-{1,5,25}% Prevalence-Jaccard, distinct rare
codes, uniqPt (diversity), codes/patient, and -- for the SMC cells -- the
CONSISTENCY diagnostic: log-Z (its across-seed variance is FK-G's edge over
biased guidance), resample fire-count (proposal quality: low => weights stayed
near-uniform => diversity preserved), and the tail π̂-vs-π* bias |mean π_syn -
mean π*| on the bottom-pct stratum (does FK-G's de-biasing beat guidance's
residual bias?).

Decision gate (plan4 §9): FK-G PASSES if it matches guidance on the prevalence
strata at uniqPt~1.0 AND shows a measurable consistency/variance advantage
(lower π̂-bias and/or lower log-Z variance) so the SMC machinery earns its keep.
Falls back to "guidance is enough" if FK-G ≈ guidance with no consistency win.

Usage:
  conda run -n longehr python paper2/figures/fk_g_probe.py --gpu 0 \
      --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
      --n-seq 6000 --gammas 0.4 --lams 2 8 --Ms 16 --seeds 0 1 2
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
from _fk_smc import fk_sample, fk_guided_sample  # noqa
from _pearson_potential import PrevalencePearsonPotential, compute_pi_star, decode_streams_to_bags  # noqa
from _logit_guidance import build_log_ratio, _bias_vec, guided_sample  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa


def _set_seed(s):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def sample_plain(mdlm, tl, n_seq, nfe, batch, dev):
    out, rem = [], n_seq
    while rem > 0:
        b = min(batch, rem)
        out.append(mdlm.sample(b, tl, n_steps=nfe, device=dev).cpu().numpy()); rem -= b
    return np.concatenate(out, 0)[:n_seq]


@torch.no_grad()
def sample_guided_batched(mdlm, bias, tl, n_seq, nfe, batch, dev):
    out, rem = [], n_seq
    while rem > 0:
        b = min(batch, rem)
        out.append(guided_sample(mdlm, b, tl, bias=bias, n_steps=nfe, device=dev).cpu().numpy()); rem -= b
    return np.concatenate(out, 0)[:n_seq]


@torch.no_grad()
def sample_reweight_fk(mdlm, rw, tl, n_seq, nfe, M, rho, lam, pot, ron, dev, scheme):
    """Untwisted-proposal FK (the v3 reweighting-only sampler)."""
    import io, contextlib
    out, rem, fires, ncall = [], n_seq, 0, 0
    while rem > 0:
        m = min(M, rem)
        if m == 1:
            out.append(mdlm.sample(1, tl, n_steps=nfe, device=dev).cpu().numpy())
        else:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                o = fk_sample(mdlm, length=tl, n_particles=m, n_steps=nfe, reward_fn=rw, lmbda=float(lam),
                              potential_type=pot, resample_every=rho, adaptive_resampling=True,
                              resample_scheme=scheme, reward_on=ron, device=dev, collect_diag=False)
            fires += buf.getvalue().count("Resampling at timestep"); ncall += 1
            out.append(o["samples"].cpu().numpy())
        rem -= m
    return np.concatenate(out, 0)[:n_seq], (fires / max(ncall, 1))


@torch.no_grad()
def sample_fkg(mdlm, rw, bias, tl, n_seq, nfe, M, lam, ron, dev, scheme, temper=1.0):
    """FK-G: guided proposal + (power-tempered) importance correction. `rw` is a
    single persistent reward instance so an 'ema' residual potential accumulates.
    `temper` is the bias-variance bridge knob (1=exact FK-G, 0=pure guidance)."""
    out, rem, fires, ncall, logZs = [], n_seq, 0, 0, []
    while rem > 0:
        m = min(M, rem)
        if m == 1:
            # one slot left: no SMC possible -> fall back to pure guidance
            out.append(guided_sample(mdlm, 1, tl, bias=bias, n_steps=nfe, device=dev).cpu().numpy())
        else:
            o = fk_guided_sample(mdlm, length=tl, n_particles=m, n_steps=nfe, reward_fn=rw,
                                 twist_bias=bias, lmbda=float(lam), temper=float(temper),
                                 resample_every=1, adaptive_resampling=True,
                                 resample_scheme=scheme, reward_on=ron, device=dev, collect_diag=True)
            out.append(o["samples"].cpu().numpy())
            logZs.append(float(o["log_Z"]))
            fires += int(sum(bool(d["fired"]) for d in o["diag"])); ncall += 1
            rw.update_ema(o["samples"].to(dev))  # no-op unless residual source='ema'
        rem -= m
    arr = np.concatenate(out, 0)[:n_seq]
    return arr, (fires / max(ncall, 1)), (float(np.mean(logZs)) if logZs else float("nan"))


def strata(arr, art, df, sk, si, code_col, tr_long, keep, pcts, pi_star, multi_offset, n_multi, dev):
    sdf = MOD._decode_to_long_df(arr, art, sequence_key=sk, sequence_index=si,
                                 df_columns=list(df.columns), ref_df=df)
    sl = E._explode_multicat_for_ehr(sdf, code_col, sk, si, None)
    n = sl[sk].nunique(); row = {}
    row["PJ_full"] = E.compute_prevalence_metrics(tr_long, sl, sk, code_col)["Prevalence_Jaccard"]
    for p in pcts:
        kc = keep[p]
        row[f"PJ_bot{int(p)}"] = E.compute_prevalence_metrics(
            tr_long[tr_long[code_col].isin(kc)], sl[sl[code_col].isin(kc)], sk, code_col)["Prevalence_Jaccard"]
        row[f"distinct_bot{int(p)}"] = int(sl[sl[code_col].isin(kc)][code_col].nunique())
    sig = sl.groupby(sk)[code_col].apply(frozenset).nunique()
    row["uniq_pt"] = float(sig) / max(n, 1)
    row["cpt"] = len(sl) / max(n, 1)
    # tail π̂-vs-π* bias on the bottom-25% stratum (consistency diagnostic):
    # how far the synthetic per-code prevalence sits from real on the rarest
    # codes -- guidance leaves a residual bias here, FK-G is meant to remove it.
    bags = decode_streams_to_bags(torch.as_tensor(arr, device=dev),
                                  multi_offset=multi_offset, n_multi=n_multi).mean(0).cpu().numpy()
    ps = np.asarray(pi_star)
    pos = ps[ps > 0]
    if pos.size:
        thr = np.quantile(pos, 0.25)
        tail = (ps > 0) & (ps <= thr)
        row["tail_pi_bias"] = float(abs(bags[tail].mean() - ps[tail].mean()))
        row["tail_pi_syn"] = float(bags[tail].mean())
        row["tail_pi_real"] = float(ps[tail].mean())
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
    ap.add_argument("--n-cal", type=int, default=2000, help="unguided batch size for pi_hat calibration of the twist")
    ap.add_argument("--clamp", type=float, default=4.0)
    ap.add_argument("--Ms", type=int, nargs="+", default=[16])
    ap.add_argument("--rho", type=int, default=1, help="reweight-FK resample_every (FK-G is fixed at 1)")
    ap.add_argument("--rare-frac", type=float, default=0.25)
    ap.add_argument("--pot", default="rt", help="reweight-FK potential type")
    ap.add_argument("--mode", default="prevalence_gap", help="residual reward mode for the FK / FK-G potential")
    ap.add_argument("--pi-hat-source", default="ema", help="residual reward pi_hat source: pool|ema")
    ap.add_argument("--reward-on", default="argmax")
    ap.add_argument("--scheme", default="systematic", help="multinomial | systematic (low-variance)")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.4], help="twist strengths (proposal tilt)")
    ap.add_argument("--lams", type=float, nargs="+", default=[2.0, 8.0], help="FK temperatures (residual weight)")
    ap.add_argument("--tempers", type=float, nargs="+", default=[1.0],
                    help="FK-G bias-variance bridge: 1=exact FK-G, 0=pure guidance, intermediate=partial")
    ap.add_argument("--pcts", type=int, nargs="+", default=[1, 5, 25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=str(REPO / "paper2/figures/fk_g_probe.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, _ = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir); tr = set(map(str, tr))
    real_long = E._explode_multicat_for_ehr(df, code_col, sk, si, None)
    keep = {p: E._bottom_pct_codes(real_long, code_col, p) for p in args.pcts}
    tr_long = real_long[real_long[sk].astype(str).isin(tr)].reset_index(drop=True)
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    L = MOD.load_checkpoint(ck, device=dev); mdlm, art = L["mdlm"], L["artifacts"]; lay = art["layout"]; tl = art["total_len"]
    V = mdlm.model(torch.zeros(1, tl, dtype=torch.long, device=dev),
                   mdlm.noise.total_noise(torch.ones(1, device=dev))).shape[-1]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col, multi_token_to_idx=art["multi_token_to_idx"], n_multi=lay.n_multi)

    # calibrate pi_hat for the twist: the model's own per-code prevalence from an
    # UNGUIDED batch (same construction as logit_guidance_probe). The twist bias
    # b = γ·clamp(log(π*/π̂)) is fixed for the whole run (twist source='calib').
    _set_seed(0)
    cal = sample_plain(mdlm, tl, args.n_cal, args.nfe, args.batch, dev)
    pi_hat = decode_streams_to_bags(torch.as_tensor(cal, device=dev),
                                    multi_offset=lay.multi_offset, n_multi=lay.n_multi).mean(0).cpu().numpy()
    log_ratio = build_log_ratio(pi, pi_hat, clamp=args.clamp)

    def rw_new(mode=None):
        return PrevalencePearsonPotential(pi, multi_offset=lay.multi_offset, n_multi=lay.n_multi,
                                          mode=mode or args.mode, rare_frac=args.rare_frac,
                                          pi_hat_source=args.pi_hat_source, tail_only=True, device=dev)

    def st(arr):
        return strata(arr, art, df, sk, si, code_col, tr_long, keep, args.pcts, pi, lay.multi_offset, lay.n_multi, dev)

    print(f"[FK-G] {args.dataset} ckpt={ck} V={V} n_multi={lay.n_multi} n={args.n_seq} nfe={args.nfe} "
          f"gammas={args.gammas} lams={args.lams} tempers={args.tempers} Ms={args.Ms} "
          f"mode={args.mode}/{args.pi_hat_source} scheme={args.scheme} cal_cpt={pi_hat.sum():.1f} "
          f"real_cpt={pi.sum():.1f} seeds={args.seeds}", flush=True)
    rows = []

    def log_row(tag, m, extra=""):
        m["cell"] = tag
        rows.append(m)
        print(f"[FK-G] {tag:<22} PJfull={m['PJ_full']:.4f} bot1={m['PJ_bot1']:.4f} bot5={m['PJ_bot5']:.4f} "
              f"bot25={m['PJ_bot25']:.4f} d25={m['distinct_bot25']} uniqPt={m['uniq_pt']:.2f} cpt={m['cpt']:.1f} "
              f"tailBias={m.get('tail_pi_bias', float('nan')):.2e}{extra}", flush=True)

    for seed in args.seeds:
        # vanilla
        _set_seed(seed); t0 = time.time()
        v = st(sample_plain(mdlm, tl, args.n_seq, args.nfe, args.batch, dev))
        v.update({"gamma": 0, "lam": 0, "M": 0, "seed": seed, "sec": round(time.time()-t0, 1)})
        log_row("vanilla", v, f" ({v['sec']:.0f}s)")

        for gamma in args.gammas:
            bias = _bias_vec(log_ratio, gamma, lay.multi_offset, lay.n_multi, V, dev)
            # guidance (biased, no SMC)
            _set_seed(seed); t0 = time.time()
            g = st(sample_guided_batched(mdlm, bias, tl, args.n_seq, args.nfe, args.batch, dev))
            g.update({"gamma": gamma, "lam": 0, "M": 0, "seed": seed, "sec": round(time.time()-t0, 1)})
            log_row(f"guidance-g{gamma}", g, f" ({g['sec']:.0f}s)")

            for M in args.Ms:
                # reweight-FK (untwisted proposal): the v3 wall. Uses the residual
                # reward as its only steering signal (no twist).
                for lam in args.lams:
                    _set_seed(seed); t0 = time.time()
                    arr, fr = sample_reweight_fk(mdlm, rw_new(), tl, args.n_seq, args.nfe, M, args.rho,
                                                 lam, args.pot, args.reward_on, dev, args.scheme)
                    r = st(arr); r.update({"gamma": 0, "lam": lam, "M": M, "seed": seed,
                                           "fires": round(fr, 1), "sec": round(time.time()-t0, 1)})
                    log_row(f"reweightFK-M{M}-l{int(lam)}", r,
                            f" fires={r['fires']} d_van={r['PJ_bot25']-v['PJ_bot25']:+.4f} ({r['sec']:.0f}s)")

                    # FK-G: guided proposal + (tempered) IS weights. The `temper`
                    # sweep traces the bias-variance bridge between pure guidance
                    # (temper=0) and exact FK-G (temper=1). Single persistent
                    # reward per run so an 'ema' residual accumulates.
                    for temper in args.tempers:
                        rw = rw_new()
                        _set_seed(seed); t0 = time.time()
                        arr, fr, logZ = sample_fkg(mdlm, rw, bias, tl, args.n_seq, args.nfe, M, lam,
                                                   args.reward_on, dev, args.scheme, temper=temper)
                        fg = st(arr); fg.update({"gamma": gamma, "lam": lam, "M": M, "temper": temper,
                                                 "seed": seed, "fires": round(fr, 1), "log_Z": logZ,
                                                 "sec": round(time.time()-t0, 1)})
                        log_row(f"FK-G-g{gamma}-M{M}-l{int(lam)}-a{temper}", fg,
                                f" fires={fg['fires']} logZ={logZ:.3f} d_van={fg['PJ_bot25']-v['PJ_bot25']:+.4f} "
                                f"d_guid={fg['PJ_bot25']-g['PJ_bot25']:+.4f} ({fg['sec']:.0f}s)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(vv) for k, vv in vars(args).items()} | {"ckpt": ck, "V": V}, "rows": rows},
                  f, indent=2, default=str)

    # ===== summary: mean (± std) over seeds, per cell =====
    print("\n[FK-G] ===== mean over seeds =====", flush=True)
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    vbar = np.mean([r["PJ_bot25"] for r in rows if r["cell"] == "vanilla"])
    for c in cells:
        sub = [r for r in rows if r["cell"] == c]
        b25 = np.array([r["PJ_bot25"] for r in sub]); up = np.mean([r["uniq_pt"] for r in sub])
        tb = np.array([r.get("tail_pi_bias", np.nan) for r in sub])
        lz = np.array([r["log_Z"] for r in sub if "log_Z" in r])
        extra = ""
        if lz.size:
            extra = f"  logZ={lz.mean():.3f}±{lz.std():.3f}"
        print(f"  {c:<24} bot25={b25.mean():.4f}±{b25.std():.4f} (d_van={b25.mean()-vbar:+.4f})  "
              f"uniqPt={up:.2f}  tailBias={np.nanmean(tb):.2e}{extra}", flush=True)
    print(f"\n[FK-G] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
