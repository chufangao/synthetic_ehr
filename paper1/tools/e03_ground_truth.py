"""E0.3 -- ground-truth self-test for the R(K) estimator. **Blocks Tier 1.**

The failure mode this exists to catch: a smooth, plausible, *wrong* R(K) curve
is indistinguishable from success by eye. So build a source whose answer is
computable, push it through the **real block-scoring path** (``block_nll`` on a
model trained the ordinary way, at m > 1, at several K), and check the recovered
curve against the exact one.

The source
----------
An Ising model on a Chow-Liu tree over ``V`` binary code indicators:

    p(x) ~ exp( sum_i a_i x_i  +  sum_{(i,j) in T} w_ij x_i x_j )

``V`` is small enough (default 12) to enumerate all 2^V states, so every
quantity below is exact rather than estimated.

The exact curve
---------------
Our head predicts, given the revealed set R and the visit's code count m, which
code is revealed next. Under a uniformly random reveal order the Bayes-optimal
head is

    q*(s | R, m) = P(s in S | S contains R, |S| = m) / (m - |R|)

so the exact per-code NLL under the K-block schedule is obtained by running the
*same* schedule against ``q*``. ``R*(K) = (NLL*_1 - NLL*_K)/(NLL*_1 - NLL*_m)``
is then the curve a correct estimator must reproduce.

Pass: ``max_K |R_model(K) - R*(K)| <= 0.05`` (plan §4, "recovers the known
curve within 5%"), reported alongside the absolute NLL gap between the trained
model and the Bayes-optimal head so an under-trained model cannot be mistaken
for a broken estimator.

    conda run -n longehr python paper1/tools/e03_ground_truth.py \
        --out results/eval/paper1_iclr/e03_ground_truth.json --device cuda:0
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "code"))

from _layout import EhrCodec                                            # noqa: E402
from _model import AnyOrderEHR                                          # noqa: E402
from _schedule import block_sizes                                       # noqa: E402
import run_anyorder as ao                                              # noqa: E402


# ------------------------------------------------------------------ the source

class TreeIsing:
    """Ising model on a random spanning tree; exact by enumeration."""

    def __init__(self, V=12, seed=0, field=-1.2, coupling=2.2):
        rng = np.random.default_rng(seed)
        self.V = V
        self.a = rng.normal(field, 0.4, size=V)
        # a random tree: node j attaches to a uniformly chosen earlier node
        self.edges = [(int(rng.integers(0, j)), j) for j in range(1, V)]
        self.w = rng.choice([-1.0, 1.0], size=V - 1) * rng.uniform(0.6, 1.0, size=V - 1) * coupling

        X = np.array(list(itertools.product([0, 1], repeat=V)), dtype=np.int8)
        e = X @ self.a
        for k, (i, j) in enumerate(self.edges):
            e = e + self.w[k] * X[:, i] * X[:, j]
        p = np.exp(e - e.max())
        self.X = X
        self.p = p / p.sum()
        self.sizes = X.sum(1)

    def sample(self, n, rng):
        idx = rng.choice(len(self.p), size=n, p=self.p)
        return self.X[idx]

    # -- the Bayes-optimal any-order head, exactly -------------------------
    def cond_membership(self, R, m):
        """P(s in S | S contains R, |S| = m) for every s, exact."""
        mask = self.sizes == m
        if R:
            mask = mask & self.X[:, list(R)].all(1)
        w = self.p[mask]
        if w.sum() <= 0:
            return None
        return (w[:, None] * self.X[mask]).sum(0) / w.sum()

    def exact_block_nll(self, sets, K, rng, n_orders=4):
        """Per-code NLL of the Bayes-optimal head under the K-block schedule."""
        cache = {}
        tot, n = 0.0, 0
        for S in sets:
            m = len(S)
            if m == 0:
                continue
            acc = 0.0
            for _ in range(n_orders):
                order = rng.permutation(m)
                R, ll, pos = [], 0.0, 0
                for b in block_sizes(m, K):
                    key = (tuple(sorted(R)), m)
                    if key not in cache:
                        cache[key] = self.cond_membership(tuple(sorted(R)), m)
                    q = cache[key]
                    denom = m - len(R)
                    for s in [S[order[pos + c]] for c in range(b)]:
                        pr = (q[s] / denom) if q is not None else 1e-12
                        ll += float(np.log(max(pr, 1e-12)))
                    R += [S[order[pos + c]] for c in range(b)]
                    pos += b
                acc += -ll / m
            tot += acc / n_orders
            n += 1
        return tot / max(n, 1)


# ------------------------------------------------------------------- the test

def build_corpus(X):
    """Binary rows -> the one-visit-per-patient corpus the backbone consumes."""
    pats, sets = [], []
    for i, row in enumerate(X):
        s = np.flatnonzero(row).tolist()
        if not s:
            continue
        sets.append(s)
        pats.append({"pid": f"p{i}", "num": np.zeros((1, 0), dtype=np.int64),
                     "cat": np.zeros((1, 0), dtype=np.int64), "codes": [s]})
    return pats, sets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--V", type=int, default=12)
    ap.add_argument("--n-train", type=int, default=40000)
    ap.add_argument("--n-test", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--out", default=str(REPO / "results/eval/paper1_iclr/e03_ground_truth.json"))
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    src = TreeIsing(V=a.V, seed=a.seed)
    tr_pats, _ = build_corpus(src.sample(a.n_train, rng))
    te_pats, te_sets = build_corpus(src.sample(a.n_test, rng))
    m_max = max(len(p["codes"][0]) for p in tr_pats)
    m_mean = float(np.mean([len(p["codes"][0]) for p in tr_pats]))
    print(f"[E0.3] tree-Ising V={a.V} train={len(tr_pats)} test={len(te_pats)} "
          f"m_mean={m_mean:.2f} m_max={m_max}", flush=True)

    dev = torch.device(a.device)
    model = AnyOrderEHR([], [], a.V, m_max, max_visits=1, d=a.d, n_layer=2,
                        n_head=4, head_layer=2, dropout=0.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps,
                                                pct_start=0.05)
    batcher = ao.Batcher(tr_pats, a.batch_size, m_max, a.V, seed=a.seed)
    loss_rng = np.random.default_rng(a.seed)

    model.train()
    step = 0
    while step < a.steps:
        for b in batcher:
            loss, st = ao.compute_losses(model, ao.to_device(b, dev), loss_rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step + 1 < a.steps:
                sched.step()
            step += 1
            if step % 2000 == 0:
                print(f"[E0.3] step {step}/{a.steps} ao_per_code={st['ao_per_code']:.4f}",
                      flush=True)
            if step >= a.steps:
                break

    codec = EhrCodec([], [], "code", "pid", "t")
    codec.code_list = [str(i) for i in range(a.V)]
    codec.code_to_idx = {c: i for i, c in enumerate(codec.code_list)}
    codec.m_max = m_max

    ks = sorted({1, 2, 3, 4, 6, 8, m_max} & set(range(1, m_max + 1)))
    model_nll, exact_nll = [], []
    for K in ks:
        mn, _ = ao.block_nll(model, codec, te_pats, K, device=a.device,
                             reveal_order="random", batch_size=512, n_orders=4,
                             seed=a.seed)
        ex = src.exact_block_nll(te_sets, K, np.random.default_rng(a.seed), n_orders=4)
        model_nll.append(mn); exact_nll.append(ex)
        print(f"[E0.3] K={K:<3} model NLL/code={mn:.4f}  exact={ex:.4f}  "
              f"gap={mn-ex:+.4f}", flush=True)

    def R(v):
        v = np.asarray(v, dtype=float)
        return (v[0] - v) / (v[0] - v[-1]) if abs(v[0] - v[-1]) > 1e-12 else v * np.nan

    Rm, Re = R(model_nll), R(exact_nll)
    err = float(np.nanmax(np.abs(Rm - Re)))
    ok = bool(err <= a.tol)
    print("\n[E0.3] K      R_model   R_exact   |diff|")
    for i, K in enumerate(ks):
        print(f"       {K:<6} {Rm[i]:.4f}   {Re[i]:.4f}   {abs(Rm[i]-Re[i]):.4f}")
    print(f"\n[E0.3] max |R_model - R_exact| = {err:.4f}  (tolerance {a.tol})  "
          f"-> {'PASS' if ok else 'FAIL'}")
    print(f"[E0.3] mean absolute NLL gap to the Bayes-optimal head = "
          f"{float(np.mean(np.array(model_nll) - np.array(exact_nll))):+.4f} nats/code "
          f"(a large positive gap means under-training, not a broken estimator)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "gate": "E0.3", "pass": ok, "tol": a.tol, "max_abs_R_error": err,
        "V": a.V, "m_mean": m_mean, "m_max": m_max, "steps": a.steps,
        "ks": ks, "model_nll_per_code": model_nll, "exact_nll_per_code": exact_nll,
        "R_model": Rm.tolist(), "R_exact": Re.tolist(),
        "mean_nll_gap": float(np.mean(np.array(model_nll) - np.array(exact_nll))),
    }, indent=2))
    print(f"[E0.3] wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
