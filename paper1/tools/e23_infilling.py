"""E2.3 -- infilling: the capability a fixed-order AR model structurally lacks.

A left-to-right autoregressive model over codes can only continue a prefix. An
any-order head conditions on an *arbitrary* revealed subset, so it can complete a
visit from a partial code set, or generate a cohort conditioned on a target code.
That turns "why not always autoregress?" from a defensive paragraph into a
positive result, and it is the top-3 practical use case (rare-disease cohort
augmentation).

Two measurements, both on held-out real visits so nothing is scored against data
the model fit:

**(a) Completion fidelity.** Reveal a random fraction ``rho`` of a real visit's
codes and ask the model for the rest, at each K. Scored as recall@m-|R| against
the true held-out remainder, with a frequency-prior baseline (fill from the
corpus marginal) as the floor -- without that floor a recall number is
uninterpretable, because always emitting the commonest codes scores well.

**(b) Targeted cohort generation.** Condition on one target code and complete
visits around it; report how often the target survives to the output and whether
its real comorbidity partners come with it. This is the rare-disease augmentation
use case stated as a measurement.

    conda run -n longehr python paper1/tools/e23_infilling.py \
        --ckpt results/anyorder/mimic/random_s0/checkpoint.pt \
        --out results/eval/paper1_iclr/e23_infilling_mimic.csv --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "code"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import run_anyorder as ao                                              # noqa: E402
from _model import masked_logits                                        # noqa: E402
from _schedule import block_sizes                                       # noqa: E402


@torch.no_grad()
def infill(model, codec, patients, rho, K, device, seed=0, batch_size=64,
           freq_prior=None, history_window=None):
    """Reveal a rho-fraction of each visit's codes; predict the remainder."""
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    hits = tot = 0
    base_hits = 0
    batcher = ao.Batcher(patients, batch_size, codec.m_max, codec.n_codes, shuffle=False)
    for batch in batcher:
        b = ao.to_device(batch, dev)
        h = model.encode_history(b, history_window=history_window)
        bi, ti = ao.flat_visits(b)
        m_t = b["m"][bi, ti]
        ctx = model.visit_ctx(h[bi, ti], b["num"][bi, ti], b["cat"][bi, ti], m_t)
        codes = b["codes"][bi, ti].cpu().numpy()
        m_np = m_t.cpu().numpy().astype(int)
        N = ctx.shape[0]

        keep, want = [], []
        for i, m in enumerate(m_np):
            if m < 2:
                keep.append(np.zeros(0, dtype=int)); want.append(set()); continue
            n_keep = max(1, int(round(rho * m)))
            perm = rng.permutation(m)
            keep.append(perm[:n_keep])
            want.append({int(codes[i, j]) for j in perm[n_keep:]})

        R = max(1, max((len(k) for k in keep), default=1))
        rev = np.full((N, R), model.n_codes, dtype=np.int64)
        msk = np.zeros((N, R), dtype=bool)
        for i, k in enumerate(keep):
            if len(k):
                rev[i, :len(k)] = codes[i, k]; msk[i, :len(k)] = True
        rev_t = torch.from_numpy(rev).to(dev); msk_t = torch.from_numpy(msk).to(dev)

        need = np.array([len(w) for w in want])
        if need.max() == 0:
            continue
        # Complete the remainder with the SAME block schedule the paper measures.
        cur_rev, cur_msk = rev_t, msk_t
        got = [set() for _ in range(N)]
        sched = [block_sizes(int(n), K) for n in need]
        for j in range(max((len(s) for s in sched), default=0)):
            bj = np.array([s[j] if j < len(s) else 0 for s in sched])
            if bj.max() == 0:
                continue
            lg, _ = model.code_logits(ctx, cur_rev, cur_msk)
            lg = masked_logits(lg.float(), cur_rev, cur_msk)
            # Deterministic top-b, NOT Gumbel sampling. Recall asks for the
            # model's best guess, and the frequency-prior floor is itself a
            # deterministic top-m; scoring a sampled completion against an
            # argmax baseline penalises the model for its own entropy and is
            # not like-for-like. (Sampling is the right rule for generating a
            # cohort -- what every other experiment does -- not for recall.)
            pick = lg.topk(int(bj.max()), -1).indices
            pn = pick.cpu().numpy()
            add = []
            for i in range(N):
                for c in range(int(bj[i])):
                    got[i].add(int(pn[i, c])); add.append((i, int(pn[i, c])))
            if add:
                extra = np.full((N, int(bj.max())), model.n_codes, dtype=np.int64)
                em = np.zeros((N, int(bj.max())), dtype=bool)
                for i in range(N):
                    for c in range(int(bj[i])):
                        extra[i, c] = pn[i, c]; em[i, c] = True
                cur_rev = torch.cat([cur_rev, torch.from_numpy(extra).to(dev)], 1)
                cur_msk = torch.cat([cur_msk, torch.from_numpy(em).to(dev)], 1)
        for i in range(N):
            if not want[i]:
                continue
            hits += len(got[i] & want[i]); tot += len(want[i])
            if freq_prior is not None:
                # floor: fill from the corpus marginal, excluding what was revealed
                cand = [c for c in freq_prior if c not in set(codes[i, keep[i]].tolist())]
                base_hits += len(set(cand[:len(want[i])]) & want[i])
    return (hits / max(tot, 1), base_hits / max(tot, 1), tot)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rhos", type=float, nargs="*", default=[0.25, 0.5, 0.75])
    ap.add_argument("--ks", type=int, nargs="*", default=[1, 4, 39])
    ap.add_argument("--max-patients", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    model, codec, ck = ao.load_model(a.ckpt, a.device)
    ds = ck["train"]["dataset"]; hw = ck["train"].get("history_window")
    _, _, test_p, _ = ao.load_corpus(ds, None, ck["arch"]["max_visits"],
                                     ck["train"]["n_num_bins"])
    test_p = test_p[:a.max_patients]
    freq_prior = list(range(codec.n_codes))   # vocab is frequency-sorted
    print(f"[e23] {ds}: infilling on {len(test_p)} HELD-OUT patients", flush=True)

    rows = []
    for rho in a.rhos:
        for K in a.ks:
            r, base, n = infill(model, codec, test_p, rho, K, a.device,
                                freq_prior=freq_prior, history_window=hw)
            rows.append({"dataset": ds, "reveal_frac": rho, "K": K,
                         "recall": r, "freq_prior_recall": base,
                         "lift_over_prior": r / base if base > 0 else float("nan"),
                         "n_targets": n})
            print(f"[e23] rho={rho:.2f} K={K:<3} recall={r:.4f} "
                  f"(frequency-prior floor {base:.4f}, lift {rows[-1]['lift_over_prior']:.2f}x)",
                  flush=True)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows); res.to_csv(out, index=False)
    print("\n[e23] recall by (reveal fraction x K)")
    print(res.pivot(index="reveal_frac", columns="K", values="recall")
             .to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"[e23] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
