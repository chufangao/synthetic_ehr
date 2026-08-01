"""plan5 — Diffusion-DPO on MDLM, to test the ONE place DPO could help calibrated
guidance: the hard-truncation (temp-0.7) regime where the training-free controller
hits its documented SUPPORT-HOLE wall (PJ_test 0.245->0.394; the bounded bias can't
manufacture support the truncated sampler emits at ~0).

Hypothesis: a WEIGHT update (DPO) can raise logp(code) enough that the dropped tail
survives temp-0.7 truncation, so DPO-then-calibrate beats calibrate-alone's 0.394.

Mechanism (Diffusion-DPO, wallace2024diffusiondpo, adapted to discrete SUBS MDLM):
per-sequence log-lik surrogate = sum of SUBS masked-token log-probs (unmasked are
deltas). chosen = real patient stream containing a target code; rejected = same with
that code token removed (-> PAD) [or inserted, for absent codes]. We share the
corruption mask between chosen/rejected and FORCE-mask the differing position, so the
DPO logit isolates logp(code|ctx) - logp(PAD|ctx) at that position. DPO-Positive λ
keeps logp(chosen) from collapsing (penalty INSIDE the sigmoid, per Pal et al. 2024).

Target codes = those the temp-0.7 decoder UNDER-emits (the support-hole / mode-collapse
set). After training we save a DPO'd MDLM whose code logits are raised; calib_guidance_probe
--gen-temp 0.7 then runs the IDENTICAL training-free controller on top.

Usage:
  conda run -n longehr python paper2/figures/mdlm_dpo.py --gpu 1 \
      --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt --smoke
  # full (save DPO'd ckpt for calib_guidance_probe --gen-temp 0.7):
  conda run -n longehr python paper2/figures/mdlm_dpo.py --gpu 1 \
      --ckpt results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt \
      --gen-temp 0.7 --steps 2000 --save-ckpt results/mdlm_ehr/mimic/dpo_tuned/checkpoint.pt
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))

import run_mdlm_ehr as MOD  # noqa
import eval as E  # noqa
from _pearson_potential import compute_pi_star, decode_streams_to_bags  # noqa
from _logit_guidance import guided_sample  # noqa
from run_benchmark import ehr_patient_split, load_dataset  # noqa

PAD = MOD.PAD  # 0
MASK = MOD.MASK  # 1


def _set_seed(s):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def seq_logp(model, mdlm, x0, sigma, mask, keep):
    """Per-sequence SUBS masked-token log-lik surrogate.
    x0 (B,L) long; mask (B,L) bool shared corruption; keep (B,L) float positions
    to score (1 on real tokens + the forced differing position). Returns (B,)."""
    xt = torch.where(mask, torch.full_like(x0, MASK), x0)
    logits = model(xt, sigma)                              # (B,L,V)
    logits = mdlm._subs_parameterization(logits, xt)        # logp-shaped; unmasked->delta
    logp = torch.gather(logits, -1, x0[:, :, None]).squeeze(-1)  # (B,L)
    return (logp * mask.float() * keep).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default="results/mdlm_ehr/mimic/wk5_baseline/checkpoint.pt")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--gen-temp", type=float, default=0.7, help="truncation temp defining the support-hole regime")
    ap.add_argument("--nfe", type=int, default=128)
    ap.add_argument("--n-cal", type=int, default=2000, help="patients to estimate temp-0.7 pi_hat0 / target set")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--pair-batch", type=int, default=16)
    ap.add_argument("--max-train-seqs", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--out", default=str(REPO / "paper2/figures/mdlm_dpo_meta.json"))
    args = ap.parse_args()
    if args.smoke:
        args.steps = min(args.steps, 400); args.max_train_seqs = min(args.max_train_seqs, 8000)

    ck = str(REPO / args.ckpt) if not Path(args.ckpt).is_absolute() else args.ckpt
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    _set_seed(args.seed)

    L = MOD.load_checkpoint(ck, device=dev)
    mdlm, art = L["mdlm"], L["artifacts"]
    lay = art["layout"]; tl = art["total_len"]; mo, nm = lay.multi_offset, lay.n_multi
    policy = mdlm.model
    ref = copy.deepcopy(policy).to(dev).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir); code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr, te = set(map(str, tr)), set(map(str, te))
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    tedf = df[df[sk].astype(str).isin(te)].reset_index(drop=True)
    m2i = art["multi_token_to_idx"]
    pi = np.asarray(compute_pi_star(trdf, subject_col=sk, code_col=code_col, multi_token_to_idx=m2i, n_multi=nm), float)
    pi_test = np.asarray(compute_pi_star(tedf, subject_col=sk, code_col=code_col, multi_token_to_idx=m2i, n_multi=nm), float)

    V = lay.vocab_size
    zb = torch.zeros(V, device=dev)

    # ---- temp-0.7 vanilla prevalence -> under-emitted (support-hole) target set ----
    def sample_temp(model_for, n):
        m = MOD.MDLM(model_for, mdlm.noise, mask_idx=MASK, pad_idx=PAD)
        parts, rem = [], n
        while rem > 0:
            b = min(args.batch, rem)
            parts.append(guided_sample(m, b, tl, bias=zb, n_steps=args.nfe, device=dev,
                                       gen_temp=args.gen_temp).cpu().numpy()); rem -= b
        return np.concatenate(parts, 0)[:n]
    _set_seed(0)
    van07 = sample_temp(policy, args.n_cal)
    pi_hat07 = decode_streams_to_bags(torch.as_tensor(van07, device=dev), multi_offset=mo, n_multi=nm).mean(0).cpu().numpy()
    floor = 0.5 / args.n_cal
    target_mask = (pi > pi_hat07) & (pi > floor)           # under-emitted at temp 0.7
    targets = np.nonzero(target_mask)[0].astype(np.int64)
    holes = int(((pi_hat07 <= floor) & (pi > 2e-3)).sum())  # genuine support holes
    print(f"[mdlm-dpo] {args.dataset} ckpt={ck} V={V} nm={nm} tl={tl} temp={args.gen_temp} "
          f"real_cpt={pi.sum():.1f} temp07_cpt={pi_hat07.sum():.1f} under-emit_targets={len(targets)} "
          f"support_holes(>0.2%)={holes} beta={args.beta} lam={args.lam} lr={args.lr} steps={args.steps}", flush=True)
    if len(targets) == 0:
        raise SystemExit("no under-emitted targets at this temp")
    tset = set(targets.tolist())
    tok_targets = set(int(mo + c) for c in targets)

    # ---- encode real train patients -> token streams; index target/pad positions ----
    streams = MOD._encode_streams(trdf, art, sk, si)       # (N, tl) int64
    if args.max_train_seqs and len(streams) > args.max_train_seqs:
        sel = np.random.default_rng(0).choice(len(streams), args.max_train_seqs, replace=False)
        streams = streams[sel]
    N = len(streams)
    have = []   # (stream_idx, position) where a target code token sits
    lack = []   # (stream_idx, first_pad_position) to insert a target into
    for i in range(N):
        row = streams[i]
        tpos = [p for p in range(tl) if int(row[p]) in tok_targets]
        if tpos:
            have.append((i, tpos[0]))
        pads = np.nonzero(row == PAD)[0]
        if pads.size:
            lack.append((i, int(pads[0])))
    print(f"[mdlm-dpo] train streams={N}  have-target={len(have)}  insertable={len(lack)}", flush=True)

    streams_t = torch.as_tensor(streams, device=dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    policy.train()
    t0 = time.time(); running = []
    for step in range(args.steps):
        # build a pair batch: ~50/50 delete (boost) / insert (precision)
        cho, rej, dpos, keepc, keepr = [], [], [], [], []
        for _ in range(args.pair_batch):
            use_del = have and (not lack or rng.random() < 0.5)
            if use_del:
                i, p = have[rng.integers(len(have))]
                c = streams[i].copy(); r = streams[i].copy(); r[p] = PAD     # remove code -> PAD
            else:
                if not lack: continue
                i, p = lack[rng.integers(len(lack))]
                tc = int(targets[rng.integers(len(targets))])
                c = streams[i].copy(); r = streams[i].copy(); r[p] = mo + tc  # insert code at PAD
            cho.append(c); rej.append(r); dpos.append(p)
        if not cho: continue
        cho = torch.as_tensor(np.stack(cho), device=dev); rej = torch.as_tensor(np.stack(rej), device=dev)
        dpos = torch.as_tensor(dpos, device=dev); B = cho.shape[0]
        # shared corruption: random per move_chance + FORCE-mask the differing position
        t = mdlm._sample_t(B, dev); sigma = mdlm.noise.total_noise(t)
        if sigma.dim() > 1: sigma = sigma.squeeze(-1)
        move = (1.0 - torch.exp(-sigma))[:, None].expand(B, tl)
        m = torch.rand(B, tl, device=dev) < move
        m[torch.arange(B, device=dev), dpos] = True
        # keep: real tokens (!=PAD) + ALWAYS the differing position (PAD-as-absence carries signal)
        kc = (cho != PAD).float(); kr = (rej != PAD).float()
        kc[torch.arange(B, device=dev), dpos] = 1.0; kr[torch.arange(B, device=dev), dpos] = 1.0
        lp_c = seq_logp(policy, mdlm, cho, sigma, m, kc)
        lp_r = seq_logp(policy, mdlm, rej, sigma, m, kr)
        with torch.no_grad():
            lr_c = seq_logp(ref, mdlm, cho, sigma, m, kc)
            lr_r = seq_logp(ref, mdlm, rej, sigma, m, kr)
        penalty = args.lam * torch.clamp(lr_c - lp_c, min=0.0)
        logit = args.beta * ((lp_c - lr_c) - (lp_r - lr_r)) - penalty
        loss = -F.logsigmoid(logit).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        running.append(float(loss.item()))
        if step % 100 == 0 or step == args.steps - 1:
            acc = float((logit > 0).float().mean())
            print(f"[mdlm-dpo]   step {step:4d} loss={np.mean(running[-100:]):.4f} pref_acc={acc:.2f} "
                  f"pen={float(penalty.mean()):.3f}", flush=True)

    # ---- smoke validation: did temp-0.7 target prevalence rise? ----
    policy.eval()
    _set_seed(0)
    new07 = sample_temp(policy, args.n_cal)
    pi_new = decode_streams_to_bags(torch.as_tensor(new07, device=dev), multi_offset=mo, n_multi=nm).mean(0).cpu().numpy()
    tv = float(pi_hat07[targets].mean()); nv = float(pi_new[targets].mean()); rv = float(pi[targets].mean())
    pj_old = float(np.minimum(pi_hat07, pi_test).sum() / max(np.maximum(pi_hat07, pi_test).sum(), 1e-12))
    pj_new = float(np.minimum(pi_new, pi_test).sum() / max(np.maximum(pi_new, pi_test).sum(), 1e-12))
    print(f"[mdlm-dpo] === DONE ({time.time()-t0:.0f}s) temp{args.gen_temp} target prev: "
          f"vanilla={tv:.4f} -> dpo={nv:.4f} (real {rv:.4f}) | cpt {pi_hat07.sum():.1f}->{pi_new.sum():.1f} | "
          f"PJ_test(unbiased) {pj_old:.4f}->{pj_new:.4f}", flush=True)

    if args.save_ckpt:
        raw = torch.load(ck, map_location="cpu", weights_only=False)
        raw["model_state"] = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(raw, args.save_ckpt)
        print(f"[mdlm-dpo] saved DPO-tuned MDLM -> {args.save_ckpt}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"target_prev_vanilla": tv, "target_prev_dpo": nv, "target_prev_real": rv,
               "cpt_vanilla": float(pi_hat07.sum()), "cpt_dpo": float(pi_new.sum()),
               "pj_unbiased_vanilla": pj_old, "pj_unbiased_dpo": pj_new,
               "n_targets": int(len(targets)), "support_holes": holes,
               "config": {k: str(v) for k, v in vars(args).items()}}, open(args.out, "w"), indent=2)
    print(f"[mdlm-dpo] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
