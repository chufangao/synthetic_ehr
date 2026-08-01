"""plan4 §3 E8 (UPGRADED) — non-EHR generality on a FROM-SCRATCH toy LM with KNOWN
ground truth + §6 theory verification.

Why this replaces the GPT-2 token-presence demo (e8_gpt2_freq.py):
  1. KNOWN π* — the controlled statistic is the toy source's OWN per-token presence
     vector, measured on a large source sample, so there is zero ground-truth noise and
     the task is "recover the true distribution the model is miscalibrated against"
     (the actual EHR story), not "hit an arbitrary target."
  2. NO fluency confound — the target presence is natural to the source, so the
     controller is correcting a genuine train/sampling miscalibration, not fighting a
     pretrained prior (GPT-2's distinct-2 collapse).
  3. THEORY VERIFICATION (§6) — the system is small enough to numerically measure the
     Jacobian J = ∂log π̂/∂b and show, quantitatively, that:
       (a) one-shot logit adjustment is biased, with residual ≈ (J − I)·b₁  (the
           off-diagonal of J = cross-token softmax coupling — §6's "one-shot bias is the
           off-diagonal Jacobian");
       (b) the Robbins–Monro loop contracts at rate ρ(I − ηJ)  (§6's convergence
           proposition), recovering the KNOWN π*.

The controller is byte-for-byte the same update as _logit_guidance.calibrate_bias and
e8_gpt2_freq.calibrate:  b ← clip(b + η_k·(log π* − log π̂_k), −C, C).

The toy source (genuine union-nonlinearity + co-occurrence coupling, the two ingredients
that make the one-shot estimator biased — same as EHR's "union over positions ∘
intra-patient co-occurrence"):
  - K content tokens, T latent topics. Each sequence draws a topic z~U(T); content token
    c is included with prob p[z,c] (topic-structured ⇒ tokens co-occur ⇒ off-diagonal J).
  - The included set S is rendered into a length-L body: each position emits a random
    member of S w.p. ρ, else a filler token. Presence(c) = c appears ≥once = a UNION over
    positions. π* := presence measured on a large source sample (the known ground truth).
  - A small AR transformer trained on this over-smooths the rare tail (over-emits it —
    the EHR pathology); calibrated guidance suppresses it back to π*.

Usage:
  conda run -n longehr python paper2/figures/e8_toy_lm.py --gpu 7 --train-steps 3000
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]


def _set_seed(s):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------- source
class ToySource:
    """Topic-structured set-valued source rendered as token sequences.

    Vocab layout: content [0,K) · filler [K,K+Kf) · BOS=K+Kf. Body length L (no EOS;
    fixed length keeps training/gen padding-free and presence well-defined)."""

    def __init__(self, K=32, Kf=16, T=4, L=24, rho=0.6, seed=0):
        rng = np.random.default_rng(seed)
        self.K, self.Kf, self.T, self.L, self.rho = K, Kf, T, L, rho
        self.BOS = K + Kf
        self.V = K + Kf + 1
        # Topic→content inclusion probs. Each topic "owns" a contiguous-ish overlapping
        # block of content tokens (correlated inclusion ⇒ co-occurrence), with a skewed
        # within-topic strength so presence spans common→rare (the tail the model fumbles).
        P = np.full((T, K), 0.01)
        for z in range(T):
            owned = rng.choice(K, size=K // 2, replace=False)
            strength = rng.beta(0.6, 2.0, size=owned.size)   # skewed: many small, few large
            P[z, owned] = np.clip(strength, 0.02, 0.95)
        self.P = P

    def sample(self, n, rng):
        z = rng.integers(0, self.T, size=n)
        incl = rng.random((n, self.K)) < self.P[z]               # (n,K) bool inclusion
        has = incl.any(1)                                        # rows with a nonempty set
        w = incl.astype(np.float64)
        wsum = w.sum(1, keepdims=True); wsum[wsum == 0] = 1.0
        cdf = np.cumsum(w / wsum, axis=1)                        # (n,K) per-row uniform-over-S
        u = rng.random((n, self.L))
        content = np.clip((u[:, :, None] > cdf[:, None, :]).sum(2), 0, self.K - 1)  # (n,L) ∈ [0,K)
        is_content = (rng.random((n, self.L)) < self.rho) & has[:, None]
        filler = self.K + rng.integers(0, self.Kf, size=(n, self.L))
        body = np.where(is_content, content, filler).astype(np.int64)
        bos = np.full((n, 1), self.BOS, dtype=np.int64)
        return np.concatenate([bos, body], axis=1)               # (n, L+1)

    def true_presence(self, n_big=200_000, seed=12345):
        """π* — KNOWN ground-truth per-content-token presence over a large source sample."""
        rng = np.random.default_rng(seed)
        cnt = np.zeros(self.K)
        done = 0
        while done < n_big:
            b = min(20000, n_big - done)
            seqs = self.sample(b, rng)[:, 1:]                    # drop BOS
            for c in range(self.K):
                cnt[c] += (seqs == c).any(axis=1).sum()
            done += b
        return cnt / n_big


# --------------------------------------------------------------------------- tiny GPT
class TinyGPT(nn.Module):
    def __init__(self, V, block, d=128, n_layer=2, n_head=4):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(block, d)
        enc = nn.TransformerEncoderLayer(d, n_head, 4 * d, dropout=0.0,
                                         batch_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(enc, n_layer)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(block, block) * float("-inf"), 1))

    def forward(self, idx):
        Tn = idx.shape[1]
        h = self.tok(idx) + self.pos(torch.arange(Tn, device=idx.device))[None]
        h = self.blocks(h, mask=self.mask[:Tn, :Tn])
        return self.head(self.ln(h))


def train_lm(model, source, steps, batch, lr, device, seed):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        x = torch.as_tensor(source.sample(batch, rng), device=device)
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s % max(steps // 6, 1) == 0 or s == steps - 1:
            print(f"[toy]   train step {s:>4}/{steps}  loss={loss.item():.3f}", flush=True)
    model.eval()
    return model


# ----------------------------------------------------------------- biased generation
@torch.no_grad()
def gen_presence(model, source, bias, n_seq, batch, device, temp, seed, topk=0):
    """Generate n_seq sequences with `bias` added to the K content-token logits at every
    step; return (presence_vec[K], sequences). presence = per-sequence union over L body
    positions — the nonlinearity that makes the one-shot log-ratio biased.

    `temp`<1 and/or `topk`>0 model a TRUNCATED sampler that UNDER-emits the rare tail (the
    mode-collapse regime of AR decoding, opposite of the toy's default over-smoothing). The
    bias is added BEFORE truncation, so the controller can rescue a tail code by lifting it
    into the top-k — except when the model's logit is so low that +C cannot reach the cut,
    which is the support floor (the up-direction analog of the π*=0 wall)."""
    _set_seed(seed)
    K = source.K
    bvec = torch.zeros(source.V, device=device)
    bvec[:K] = torch.as_tensor(bias, dtype=torch.float32, device=device)
    cnt = torch.zeros(K, device=device)
    seqs = []
    done = 0
    while done < n_seq:
        b = min(batch, n_seq - done)
        idx = torch.full((b, 1), source.BOS, dtype=torch.long, device=device)
        for _ in range(source.L):
            logits = model(idx)[:, -1, :] / temp + bvec
            if topk and topk < logits.shape[-1]:  # truncated sampler (bias added pre-cut)
                kth = torch.topk(logits, int(topk), dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            p = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(p, 1)
            idx = torch.cat([idx, nxt], dim=1)
        body = idx[:, 1:]
        for c in range(K):
            cnt[c] += (body == c).any(dim=1).sum()
        seqs.append(body.cpu().numpy())
        done += b
    return (cnt / max(done, 1)).cpu().numpy(), np.concatenate(seqs, 0)


def diversity(seqs):
    """Return (uniq_seq_frac, distinct2). uniq_seq_frac = unique full sequences / n — the
    direct analog of EHR uniqPt (the metric the FK line collapsed); distinct2 = unique
    bigrams / total (low in absolute terms on a tiny vocab, but its CHANGE across methods
    is the no-collapse signal)."""
    n = len(seqs)
    uniq_seq = len({tuple(int(t) for t in s) for s in seqs}) / max(n, 1)
    total, uniq = 0, set()
    for s in seqs:
        for i in range(len(s) - 1):
            uniq.add((int(s[i]), int(s[i + 1]))); total += 1
    return uniq_seq, len(uniq) / max(total, 1)


# the controller — IDENTICAL update to _logit_guidance.calibrate_bias / e8_gpt2.calibrate
def calibrate(model, source, pi_star, *, n_cal, batch, device, temp, rounds, eta, clamp,
              step_schedule, seed, topk=0):
    log_star = np.log(np.clip(pi_star, 1e-6, None))
    b = np.zeros(source.K)
    trace = []
    for k in range(rounds):
        ph, _ = gen_presence(model, source, b, n_cal, batch, device, temp, seed + k, topk=topk)
        l1 = float(np.abs(ph - pi_star).sum())
        trace.append({"round": k, "L1": l1,
                      "logerr_L1": float(np.abs(np.log(np.clip(ph, 1e-6, None)) - log_star).sum()),
                      "pi_hat": ph.tolist()})
        eta_k = eta / (k + 1) if step_schedule == "harmonic" else (
            eta / (k + 1) ** 0.5 if step_schedule == "sqrt" else eta)
        b = np.clip(b + eta_k * (log_star - np.log(np.clip(ph, 1e-6, None))), -clamp, clamp)
    return b, trace


# ------------------------------------------------------------------- §6 theory panel
def jacobian(model, source, b0, eps, n_jac, batch, device, temp, seed, topk=0):
    """J[c,c'] = ∂ log π̂[c] / ∂ b[c'] at b0, by symmetric finite differences with COMMON
    RANDOM NUMBERS (same seed for the ± perturbation of each coordinate) so the shared
    sampling noise cancels and the derivative reflects the bias effect, not RNG. KxK."""
    K = source.K
    J = np.zeros((K, K))
    for cp in range(K):
        bp, bm = b0.copy(), b0.copy()
        bp[cp] += eps; bm[cp] -= eps
        sd = seed + cp                                   # CRN: identical stream for + and −
        php, _ = gen_presence(model, source, bp, n_jac, batch, device, temp, sd, topk=topk)
        phm, _ = gen_presence(model, source, bm, n_jac, batch, device, temp, sd, topk=topk)
        J[:, cp] = (np.log(np.clip(php, 1e-6, None)) - np.log(np.clip(phm, 1e-6, None))) / (2 * eps)
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--Kf", type=int, default=16)
    ap.add_argument("--topics", type=int, default=4)
    ap.add_argument("--L", type=int, default=24)
    ap.add_argument("--rho", type=float, default=0.6)
    ap.add_argument("--train-steps", type=int, default=3000)
    ap.add_argument("--train-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--n-seq", type=int, default=4000)
    ap.add_argument("--n-cal", type=int, default=4000)
    ap.add_argument("--gen-batch", type=int, default=1000)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--gen-topk", type=int, default=0,
                    help="top-k truncation of the sampler (0=off). temp<1 and/or topk>0 turn "
                         "the toy into an UNDER-emitter (mode collapse) to test up-calibration.")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--eta", type=float, default=0.7)
    ap.add_argument("--clamp", type=float, default=8.0)
    ap.add_argument("--step-schedule", default="sqrt")
    ap.add_argument("--jac-eps", type=float, default=0.4)
    ap.add_argument("--n-jac", type=int, default=12000)
    ap.add_argument("--theory-thresh", type=float, default=0.05,
                    help="restrict the §6 theory metrics to content tokens with π* ≥ this "
                         "(log-presence is unstable below the measurement floor)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "paper2/figures/e8_toy_lm.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    _set_seed(args.seed)

    src = ToySource(args.K, args.Kf, args.topics, args.L, args.rho, seed=args.seed)
    pi_star = src.true_presence()                          # KNOWN ground truth
    print(f"[toy] V={src.V} K={src.K} topics={src.T} L={src.L} dev={dev}", flush=True)
    print(f"[toy] π* (true presence): min={pi_star.min():.3f} med={np.median(pi_star):.3f} "
          f"max={pi_star.max():.3f}  mean={pi_star.mean():.3f}", flush=True)

    model = TinyGPT(src.V, block=args.L + 1).to(dev)
    train_lm(model, src, args.train_steps, args.train_batch, args.lr, dev, seed=args.seed + 1)

    rows = []
    log_star = np.log(np.clip(pi_star, 1e-6, None))

    def measure(tag, bias):
        ph, seqs = gen_presence(model, src, bias, args.n_seq, args.gen_batch, dev, args.temp,
                                seed=args.seed, topk=args.gen_topk)
        l1 = float(np.abs(ph - pi_star).sum())
        corr = float(np.corrcoef(ph, pi_star)[0, 1])
        uniq_seq, d2 = diversity(seqs)
        print(f"[toy] {tag:<22} L1={l1:.4f} corr={corr:.3f} uniqSeq={uniq_seq:.3f} distinct2={d2:.3f}", flush=True)
        return {"tag": tag, "L1": l1, "corr": corr, "uniq_seq": uniq_seq, "distinct2": d2,
                "presence": ph.tolist(), "bias": np.asarray(bias).tolist()}

    # vanilla
    v = measure("vanilla", np.zeros(src.K)); rows.append(v)
    pi_hat0 = np.array(v["presence"])
    over = int((pi_hat0 > pi_star * 1.5).sum()); under = int((pi_hat0 < pi_star / 1.5).sum())
    print(f"[toy] model miscalibration: {over}/{src.K} over-emitted (>1.5x), "
          f"{under}/{src.K} under-emitted (<0.67x)", flush=True)

    # static one-shot log-ratio (the biased marginal-matcher)
    b1 = np.clip(log_star - np.log(np.clip(pi_hat0, 1e-6, None)), -args.clamp, args.clamp)
    s = measure("static one-shot", b1); rows.append(s)

    # calibrated (RM loop) — recovers the KNOWN π*
    t0 = time.time()
    b_cal, trace = calibrate(model, src, pi_star, n_cal=args.n_cal, batch=args.gen_batch,
                             device=dev, temp=args.temp, rounds=args.rounds, eta=args.eta,
                             clamp=args.clamp, step_schedule=args.step_schedule, seed=1000 + args.seed,
                             topk=args.gen_topk)
    for d in trace:
        print(f"[toy]   round {d['round']}: L1={d['L1']:.4f} logerr_L1={d['logerr_L1']:.3f}", flush=True)
    c = measure("calibrated", b_cal); c["trace"] = trace; rows.append(c)
    print(f"[toy] calibrate {time.time()-t0:.0f}s", flush=True)

    # ---- §6 theory panel (restricted to MEASURABLE tokens M = {π* ≥ thresh}, where
    #      log-presence is stable; on rare tokens the finite-diff log-derivative is noise) ----
    print("[toy] === §6 theory verification ===", flush=True)
    J = jacobian(model, src, np.zeros(src.K), args.jac_eps, args.n_jac, args.gen_batch, dev, args.temp, seed=args.seed + 7, topk=args.gen_topk)
    M = np.nonzero(pi_star >= args.theory_thresh)[0]       # measurable content tokens
    Jm = J[np.ix_(M, M)]
    diagm = np.diag(Jm)
    off_frac = float(np.linalg.norm(Jm - np.diag(diagm)) / (np.linalg.norm(Jm) + 1e-12))
    # (a) one-shot bias decomposition: residual after b1 ≈ (J − I)·b1 on M
    logphat1 = np.log(np.clip(np.array(s["presence"]), 1e-6, None))
    r_actual = (logphat1 - log_star)[M]                    # measured one-shot residual
    r_pred = ((J - np.eye(src.K)) @ b1)[M]                 # §6 linearized prediction
    res_corr = float(np.corrcoef(r_actual, r_pred)[0, 1]) if r_actual.std() > 0 else float("nan")
    res_relerr = float(np.linalg.norm(r_actual - r_pred) / (np.linalg.norm(r_actual) + 1e-12))
    # (b) contraction: ρ(I − ηJ_M) predicts geometric decay. Compare to a FIXED-η sub-run
    #     (the headline calibrate uses a √-decreasing schedule; fixed η gives a clean rate).
    rho = float(np.max(np.abs(np.linalg.eigvals(np.eye(len(M)) - args.eta * Jm))))
    _, th_trace = calibrate(model, src, pi_star, n_cal=args.n_cal, batch=args.gen_batch, device=dev,
                            temp=args.temp, rounds=6, eta=args.eta, clamp=args.clamp,
                            step_schedule="fixed", seed=2000 + args.seed, topk=args.gen_topk)
    m_logerr = [float(np.abs(np.log(np.clip(np.array(d["pi_hat"])[M], 1e-6, None)) - log_star[M]).sum())
                for d in th_trace]
    kk = min(4, len(m_logerr) - 1)
    emp_rate = float((m_logerr[kk] / m_logerr[0]) ** (1.0 / kk)) if m_logerr[0] > 0 and kk > 0 else float("nan")
    print(f"[toy] |M|={len(M)} measurable tokens. Jacobian on M: diag mean={diagm.mean():.3f} (gain<1 ⇒ "
          f"one-shot UNDER-shoots), ||offdiag||/||J||={off_frac:.3f} (cross-token coupling ⇒ one-shot biased)", flush=True)
    print(f"[toy] one-shot residual ≈ (J−I)·b1 ?  corr(actual,pred)={res_corr:.3f}  relerr={res_relerr:.3f}", flush=True)
    print(f"[toy] contraction: ρ(I−ηJ_M)={rho:.3f} (pred)  vs empirical fixed-η rate={emp_rate:.3f}  "
          f"(both <1 ⇒ converges)", flush=True)

    theory = {"n_measurable": int(len(M)), "jac_diag_mean_M": float(diagm.mean()), "offdiag_frac_M": off_frac,
              "oneshot_residual_corr_M": res_corr, "oneshot_residual_relerr_M": res_relerr,
              "contraction_rho_pred_M": rho, "contraction_rate_emp_M": emp_rate,
              "fixed_eta_m_logerr": m_logerr, "jacobian": J.tolist(), "measurable_idx": M.tolist()}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(v) for k, v in vars(args).items()},
                   "pi_star": pi_star.tolist(), "pi_hat0": pi_hat0.tolist(),
                   "rows": rows, "theory": theory}, f, indent=2)
    print(f"\n[toy] ===== summary (π* known; lower L1 better) =====", flush=True)
    for r in rows:
        print(f"  {r['tag']:<22} L1={r['L1']:.4f}  corr={r['corr']:.3f}  uniqSeq={r['uniq_seq']:.3f}  "
              f"distinct2={r['distinct2']:.3f}", flush=True)
    print(f"[toy] theory(M={len(M)}): offdiag_frac={off_frac:.3f}  diag_gain={diagm.mean():.3f}  "
          f"oneshot≈(J−I)b1 corr={res_corr:.3f}  ρ(I−ηJ_M)={rho:.3f} vs emp {emp_rate:.3f}", flush=True)
    print(f"[toy] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
