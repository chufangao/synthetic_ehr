"""plan4 §3 E8 — non-EHR generality (the novelty crux).

The IDENTICAL controller — Robbins–Monro on an additive per-token logit bias, driving a
MEASURED population output statistic to an arbitrary target — applied to a completely
different model family (GPT-2, autoregressive) and domain (natural language). This is the
demonstration that the mechanism is a *general* inference-time output-statistic
controller, not an EHR / masked-diffusion trick (cf. §1.5: separates us from CGM's
fine-tuning and FairGen's image-attribute steering).

Statistic (direct analog of per-patient code prevalence): the per-SEQUENCE presence rate
of each target token t — π[t] = P(a generated sequence contains t at least once). The
map bias→presence is nonlinear (presence = 1 − ∏_pos(1−p_pos)), so the one-shot log-ratio
adjustment OVER/UNDER-shoots exactly as in EHR; closing the loop fixes it.

Compares vanilla (b=0) · static one-shot (b=clamp(log(π*/π̂₀))) · calibrated (RM loop),
reporting realized presence vs target + distinct-2 diversity (no collapse).

Usage:
  conda run -n longehr python paper2/figures/e8_gpt2_freq.py --gpu 0 \
      --n-seq 512 --max-new 30 --rounds 6 --eta 0.7
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]


def _set_seed(s):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def gen_stat(model, tok, target_ids, bias, n_seq, max_new, batch, device, top_k, temp, eos_id, stat):
    """Generate n_seq sequences with `bias` added to the target-token logits at every
    step; return (stat_vec[K], all_token_lists). stat="frequency": per-token marginal
    rate (occurrences of t / total generated tokens) — the natural conjugate of a
    per-position logit bias. stat="presence": fraction of sequences containing t."""
    from transformers import LogitsProcessorList, LogitsProcessor

    tset = torch.as_tensor(target_ids, device=device)
    bvec = bias.to(device)

    class _FreqBias(LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores[:, tset] = scores[:, tset] + bvec
            return scores

    lp = LogitsProcessorList([_FreqBias()])
    count = torch.zeros(len(target_ids), device=device)
    tot_tokens = 0
    seqs = []
    done = 0
    bos = torch.full((1, 1), tok.bos_token_id, dtype=torch.long, device=device)
    while done < n_seq:
        b = min(batch, n_seq - done)
        out = model.generate(bos.expand(b, 1), do_sample=True, top_k=top_k, temperature=temp,
                             max_new_tokens=max_new, logits_processor=lp, pad_token_id=eos_id,
                             num_return_sequences=1)
        gen = out[:, 1:]  # drop BOS
        for k, tid in enumerate(target_ids):
            count[k] += (gen == tid).any(dim=1).sum() if stat == "presence" else (gen == tid).sum()
        tot_tokens += gen.numel()
        seqs.extend(gen.tolist())
        done += b
    denom = max(done, 1) if stat == "presence" else max(tot_tokens, 1)
    return (count / denom).cpu().numpy(), seqs


def distinct2(seqs, eos_id):
    """distinct-2 = unique bigrams / total bigrams over all generated sequences."""
    total, uniq = 0, set()
    for s in seqs:
        s = [t for t in s if t != eos_id]
        for i in range(len(s) - 1):
            uniq.add((s[i], s[i + 1])); total += 1
    return len(uniq) / max(total, 1)


def calibrate(model, tok, target_ids, pi_star, *, n_seq, max_new, batch, device, top_k, temp,
              eos_id, rounds, eta, clamp, step_schedule, seed, stat):
    log_star = np.log(np.clip(pi_star, 1e-9, None))
    b = np.zeros(len(target_ids), dtype=np.float64)
    trace = []
    for k in range(rounds):
        _set_seed(seed + k)
        ph, _ = gen_stat(model, tok, target_ids, torch.as_tensor(b, dtype=torch.float32),
                         n_seq, max_new, batch, device, top_k, temp, eos_id, stat)
        l1 = float(np.abs(ph - pi_star).sum())
        trace.append({"round": k, "L1": l1, "pi_hat": ph.tolist(), "bias": b.tolist()})
        eta_k = eta / (k + 1) if step_schedule == "harmonic" else (
            eta / (k + 1) ** 0.5 if step_schedule == "sqrt" else eta)
        b = np.clip(b + eta_k * (log_star - np.log(np.clip(ph, 1e-9, None))), -clamp, clamp)
    return b, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n-seq", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--eta", type=float, default=0.7)
    ap.add_argument("--clamp", type=float, default=6.0)
    ap.add_argument("--step-schedule", default="sqrt")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--static-gamma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--statistic", choices=["frequency", "presence"], default="presence",
                    help="presence=per-sequence containment (union nonlinearity that makes the "
                         "one-shot log-ratio biased — the EHR analog); frequency=per-token rate")
    # target tokens (leading space → GPT-2 word-start tokens). Two target modes:
    #  --targets       absolute output-statistic targets (the "arbitrary chosen statistic");
    #  --target-ratios π*[t] = ratio·(natural rate)  [used only when --targets is omitted].
    ap.add_argument("--words", nargs="+",
                    default=[" science", " music", " water", " money"])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40],
                    help="absolute per-token target statistic (set [] to use --target-ratios)")
    ap.add_argument("--target-ratios", type=float, nargs="+", default=[3.0, 0.3, 2.0, 5.0],
                    help="π*[t] = ratio · natural rate (used when --targets is empty)")
    ap.add_argument("--out", default=str(REPO / "paper2/figures/e8_gpt2_freq.json"))
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(args.model)
    if tok.bos_token_id is None:
        tok.bos_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained(args.model).to(dev).eval()
    eos_id = tok.eos_token_id

    # one token id per target word (first sub-token of the leading-space word)
    target_ids = [tok.encode(w)[0] for w in args.words]
    stat = args.statistic
    print(f"[e8] model={args.model} dev={dev} stat={stat} n_seq={args.n_seq} max_new={args.max_new} "
          f"rounds={args.rounds} eta={args.eta} clamp={args.clamp} sched={args.step_schedule}", flush=True)
    print(f"[e8] words={args.words}\n[e8] token_ids={target_ids}\n[e8] ratios={args.target_ratios}", flush=True)

    # absolute targets are known up front; relative targets need the vanilla rate first.
    pi_star = np.array(args.targets, dtype=np.float64) if args.targets else None

    def measure(tag, bias):
        _set_seed(args.seed)
        ph, seqs = gen_stat(model, tok, target_ids, torch.as_tensor(bias, dtype=torch.float32),
                            args.n_seq, args.max_new, args.batch, dev, args.top_k, args.temp, eos_id, stat)
        d2 = distinct2(seqs, eos_id)
        l1 = float(np.abs(ph - pi_star).sum()) if pi_star is not None else float("nan")
        print(f"[e8] {tag:<22} L1={l1:.4f} distinct2={d2:.3f}  rate={[round(x,4) for x in ph]}", flush=True)
        return {"tag": tag, "L1": l1, "distinct2": d2, "rate": ph.tolist(), "bias": np.asarray(bias).tolist()}

    rows = []
    # vanilla (b=0) — natural rate π̂₀ (also sets relative targets if --targets omitted)
    v = measure("vanilla", np.zeros(len(target_ids)))
    pi_hat0 = np.array(v["rate"])
    if pi_star is None:
        pi_star = np.array(args.target_ratios, dtype=np.float64) * pi_hat0
    v["L1"] = float(np.abs(pi_hat0 - pi_star).sum())
    rows.append(v)
    print(f"[e8] natural rate π̂₀={[round(x,4) for x in pi_hat0]}\n[e8] π*={[round(x,4) for x in pi_star]}", flush=True)
    # static one-shot logit adjustment (the biased marginal-matcher = log(ratio), since π*/π̂₀=ratio)
    static_b = np.clip(args.static_gamma * (np.log(np.clip(pi_star, 1e-9, None))
                                            - np.log(np.clip(pi_hat0, 1e-9, None))), -args.clamp, args.clamp)
    rows.append(measure(f"static (γ={args.static_gamma})", static_b))
    # calibrated (RM loop)
    t0 = time.time()
    cal_b, trace = calibrate(model, tok, target_ids, pi_star, n_seq=args.n_seq, max_new=args.max_new,
                             batch=args.batch, device=dev, top_k=args.top_k, temp=args.temp, eos_id=eos_id,
                             rounds=args.rounds, eta=args.eta, clamp=args.clamp,
                             step_schedule=args.step_schedule, seed=1000 + args.seed, stat=stat)
    for d in trace:
        print(f"[e8]   round {d['round']}: L1={d['L1']:.3f}", flush=True)
    c = measure("calibrated", cal_b); c["trace"] = trace; rows.append(c)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(v) for k, v in vars(args).items()},
                   "target_ids": target_ids, "pi_star": pi_star.tolist(), "rows": rows}, f, indent=2)
    print(f"\n[e8] ===== summary (target presence = {pi_star.tolist()}) =====", flush=True)
    for r in rows:
        print(f"  {r['tag']:<22} L1={r['L1']:.3f}  distinct2={r['distinct2']:.3f}", flush=True)
    print(f"[e8] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
