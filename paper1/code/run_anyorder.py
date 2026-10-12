"""Train / sample the paper-1 any-order EHR backbone (plan_iclr.md §3, E0.1).

One checkpoint contains the whole K axis: the code head is trained with random
masking, so decoding it at K blocks per visit is a *decode-time setting*, not a
separate model. That is what removes the parity caveat, the seed confound and
the "different training budget" objection from the K comparison (§1.1).

CLI
---
    conda run -n longehr python paper1/code/run_anyorder.py train \
        --dataset mimic --out results/anyorder/mimic/base_s0 --seed 0 --device cuda:0

    conda run -n longehr python paper1/code/run_anyorder.py sample \
        --ckpt results/anyorder/mimic/base_s0/checkpoint.pt --K 4 --n-patients 35653

Training arms (E0.6 "axis identity"):
    --order-mode random   any-order masking; the arm the K sweep runs on
    --order-mode sorted   a natively autoregressive arm in a fixed code order
    --order-mode confidence  self-paced: reveal the model's own most-confident
                             codes first
    --train-k1            train only the Bernoulli multi-hot head: the natively
                          factorized arm
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(REPO / "src"))

from _layout import EhrCodec, collate                                  # noqa: E402
from _model import AnyOrderEHR, masked_logits                          # noqa: E402
from _schedule import block_sizes, gumbel_top_b, order_scores          # noqa: E402


# ------------------------------------------------------------------ data prep

def load_corpus(dataset, data_dir=None, max_visits=32, n_num_bins=32):
    """Train/test patient split, encoded with a codec fitted on train only."""
    from run_benchmark import ehr_patient_split, load_dataset
    data_dir = Path(data_dir or REPO / "data")
    df, num_cols, cat_cols, multicat, seq_key, seq_idx = load_dataset(dataset, data_dir)
    code_col = multicat[0]
    train_ids, test_ids = ehr_patient_split(dataset, df, seq_key, data_dir=data_dir)
    train_ids, test_ids = set(map(str, train_ids)), set(map(str, test_ids))
    key = df[seq_key].astype(str)
    tr, te = df[key.isin(train_ids)].copy(), df[key.isin(test_ids)].copy()

    codec = EhrCodec(num_cols, cat_cols, code_col, seq_key, seq_idx,
                     n_num_bins=n_num_bins, max_visits=max_visits).fit(tr)
    return codec, codec.encode(tr), codec.encode(te), (df, tr, te)


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        t = torch.from_numpy(v) if isinstance(v, np.ndarray) else v
        out[k] = t.to(device)
    return out


class Batcher:
    """Length-bucketed minibatches so padding stays cheap on long-visit patients."""

    def __init__(self, patients, batch_size, m_max, pad_code, seed=0, shuffle=True):
        self.p = patients
        self.bs = batch_size
        self.m_max = m_max
        self.pad = pad_code
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.argsort([len(x["codes"]) for x in patients], kind="stable")

    def __len__(self):
        return math.ceil(len(self.p) / self.bs)

    def __iter__(self):
        chunks = [self.order[i:i + self.bs] for i in range(0, len(self.order), self.bs)]
        if self.shuffle:
            self.rng.shuffle(chunks)
        for c in chunks:
            yield collate([self.p[i] for i in c], self.m_max, self.pad)


# ---------------------------------------------------------------- flattening

def flat_visits(batch):
    """(B,T,...) -> (N,...) over real visits only, plus the h index of each."""
    vm = batch["vmask"]
    B, T = vm.shape
    bi, ti = torch.nonzero(vm, as_tuple=True)
    return bi, ti


# --------------------------------------------------------------------- losses

def _sample_revealed(m_np, order_mode, rng, conf_rank=None, width=None):
    """Per-visit (t, R) draw for the ARDM estimator.

    Returns index arrays into each visit's code row: ``t`` in 1..m, and the
    ``t-1`` revealed positions. ``random`` gives the order-agnostic objective;
    ``sorted`` gives a fixed-order autoregressive arm; ``confidence`` reveals the
    model's own most-confident codes first.

    Also returns ``target_pos``, the positions the loss scores. The two cases
    differ and conflating them silently trains the wrong model:

    * order-agnostic (``random`` / ``confidence``) -- score **every** unrevealed
      code, which is the low-variance ARDM estimator: under a uniformly random
      order any remaining code is equally likely to be next.
    * ``sorted`` -- score **only** ``perm[t-1]``. In a fixed order there is
      exactly one legal next code; averaging over all remaining ones trains a
      model that predicts an arbitrary remaining code from a prefix, which is a
      different (and incoherent) objective and is not a natively autoregressive
      arm at all.
    """
    N = len(m_np)
    M = int(width if width is not None else max(1, m_np.max(initial=1)))
    ts = np.zeros(N, dtype=np.int64)
    rev = []
    revealed_pos = np.zeros((N, M), dtype=bool)
    target_pos = np.zeros((N, M), dtype=bool)
    for i, m in enumerate(m_np):
        m = int(m)
        if m <= 0:
            rev.append(np.zeros(0, dtype=np.int64))
            continue
        t = int(rng.integers(1, m + 1))
        ts[i] = t
        if order_mode == "sorted":
            perm = np.arange(m)                    # code rows are already sorted by index
        elif order_mode == "confidence":
            perm = conf_rank[i][:m]
        else:
            perm = rng.permutation(m)
        r = perm[:t - 1]
        rev.append(r)
        revealed_pos[i, r] = True
        if order_mode == "sorted":
            target_pos[i, perm[t - 1]] = True
        else:
            target_pos[i, perm[t - 1:]] = True
    return ts, rev, revealed_pos, target_pos


def _pack_revealed(rev, codes_flat, pad_code, device):
    """List of position arrays -> padded (N,Rmax) code ids + mask."""
    N = len(rev)
    R = max(1, max((len(r) for r in rev), default=1))
    out = np.full((N, R), pad_code, dtype=np.int64)
    msk = np.zeros((N, R), dtype=bool)
    for i, r in enumerate(rev):
        if len(r):
            out[i, :len(r)] = codes_flat[i, r]
            msk[i, :len(r)] = True
    return (torch.from_numpy(out).to(device), torch.from_numpy(msk).to(device))


def compute_losses(model, batch, rng, order_mode="random", train_k1=False,
                   history_window=None, w_count=1.0, w_cont=1.0, w_numcat=1.0,
                   w_bern=1.0):
    """All five training terms. Returns (total, dict of per-code/per-visit means)."""
    device = batch["m"].device
    h = model.encode_history(batch, history_window=history_window)     # (B,T+1,d)
    B, T = batch["m"].shape
    bi, ti = flat_visits(batch)
    N = bi.numel()
    stats = {}

    # -- cross-visit: does another visit follow? (K-invariant by construction) --
    # position t is "visit t exists"; t < n_visits -> 1, t == n_visits -> 0.
    ar = torch.arange(T + 1, device=device)[None, :]
    nv = batch["n_visits"][:, None]
    cont_tgt = (ar < nv).float()
    cont_valid = ar <= nv.clamp(max=T)
    cont_logit = model.cont_head(h).squeeze(-1)
    l_cont = (F.binary_cross_entropy_with_logits(cont_logit, cont_tgt, reduction="none")
              * cont_valid).sum() / cont_valid.sum().clamp(min=1)

    h_v = h[bi, ti]                                                     # (N,d) context for visit
    m_t = batch["m"][bi, ti]
    num_t = batch["num"][bi, ti]
    cat_t = batch["cat"][bi, ti]
    codes_t = batch["codes"][bi, ti]                                    # (N,M) padded

    # -- count head: K-independent by construction (E0.7 verifies empirically) --
    l_count = F.cross_entropy(model.count_head(h_v), m_t.clamp(0, model.m_max))

    # -- numerics and categoricals: p(num,cat | h_t) ---------------------------
    nl, cl = model.numcat_logits(h_v)
    l_numcat = h_v.new_zeros(())
    nterms = 0
    for j, part in enumerate(model.split_num(nl)):
        l_numcat = l_numcat + F.cross_entropy(part, num_t[:, j]); nterms += 1
    for j, part in enumerate(model.split_cat(cl)):
        l_numcat = l_numcat + F.cross_entropy(part, cat_t[:, j]); nterms += 1
    if nterms:
        l_numcat = l_numcat / nterms

    ctx = model.visit_ctx(h_v, num_t, cat_t, m_t)
    m_np = m_t.detach().cpu().numpy()
    codes_np = codes_t.detach().cpu().numpy()
    n_codes_total = float(max(1, int(m_np.sum())))

    # -- the genuine factorized family: V independent Bernoullis at R = empty --
    _, bern = model.code_logits(ctx, None, None)
    valid = codes_t < model.n_codes
    # Route padded slots to a scratch column: scatter_ is last-write-wins, so
    # folding padding onto column 0 would erase a genuine 1 at code 0.
    tgt = torch.zeros(N, model.n_codes + 1, dtype=bern.dtype, device=device)
    idx = torch.where(valid, codes_t.clamp(max=model.n_codes - 1),
                      torch.full_like(codes_t, model.n_codes))
    tgt.scatter_(1, idx, torch.ones_like(idx, dtype=bern.dtype))
    tgt = tgt[:, :model.n_codes]
    l_bern = F.binary_cross_entropy_with_logits(bern, tgt, reduction="sum") / N

    if train_k1:
        # The natively-factorized arm (E0.6): no any-order term at all.
        total = w_bern * l_bern + w_count * l_count + w_cont * l_cont + w_numcat * l_numcat
        stats.update(loss=float(total), bern=float(l_bern), count=float(l_count),
                     cont=float(l_cont), numcat=float(l_numcat), anyorder=float("nan"))
        return total, stats

    conf_rank = None
    if order_mode == "confidence":
        with torch.no_grad():
            q0, _ = model.code_logits(ctx, None, None)
            p0 = torch.gather(q0, 1, codes_t.masked_fill(~valid, 0))
            p0 = p0.masked_fill(~valid, -float("inf"))
            conf_rank = torch.argsort(p0, dim=1, descending=True).cpu().numpy()

    ts, rev, revealed_pos, target_pos = _sample_revealed(
        m_np, order_mode, rng, conf_rank, width=codes_t.shape[1])
    rev_ids, rev_msk = _pack_revealed(rev, codes_np, model.n_codes, device)

    logits, _ = model.code_logits(ctx, rev_ids, rev_msk)
    logits = masked_logits(logits.float(), rev_ids, rev_msk)
    logp = F.log_softmax(logits, dim=-1)

    # ARDM estimator: with R of size t-1 revealed, average log q over ALL
    # remaining codes of the visit (free -- one forward gives every logit) and
    # scale by m, so the expectation over t is the any-order chain-rule sum.
    tgt_mask = valid & torch.from_numpy(target_pos).to(device)
    picked = torch.gather(logp, 1, codes_t.masked_fill(~valid, 0))
    # Revealed codes carry -inf and padded slots gather column 0, so this must
    # SELECT rather than multiply by the mask: 0 * -inf is NaN.
    picked = torch.where(tgt_mask, picked, torch.zeros_like(picked))
    n_remaining = tgt_mask.sum(1).clamp(min=1).float()
    per_visit = -(torch.from_numpy(m_np).to(device).float() / n_remaining) * picked.sum(1)

    # Both likelihood terms are per-visit nats so neither dominates the shared
    # code-head trunk: the any-order chain-rule sum over a visit's m codes is
    # the same kind of quantity as the Bernoulli family's sum over V codes.
    l_any = per_visit.mean()
    l_any_code = float(per_visit.sum() / n_codes_total)

    total = (l_any + w_bern * l_bern + w_count * l_count
             + w_cont * l_cont + w_numcat * l_numcat)
    stats.update(loss=float(total), anyorder=float(l_any), ao_per_code=l_any_code,
                 bern=float(l_bern), count=float(l_count), cont=float(l_cont),
                 numcat=float(l_numcat))
    return total, stats


# ------------------------------------------------------------------- training

def train(dataset, out_dir, seed=0, device="cuda", epochs=30, batch_size=64,
          lr=3e-4, d=256, n_layer=4, n_head=8, head_layer=2, head_d=None,
          dropout=0.1, max_visits=32, n_num_bins=32, order_mode="random",
          train_k1=False, history_window=None, data_dir=None, log_every=50,
          val_every=1, grad_clip=1.0, amp=True, max_steps=None,
          val_every_steps=None, patience=8):
    """Train one arm.

    Model selection is **best held-out loss, not last step**. On MIMIC-III the
    validation optimum sits near step ~10k and the loss then climbs steadily, so
    a fixed step budget silently ships an over-fit checkpoint -- and an over-fit
    checkpoint makes every phi band uninterpretably low at every K (plan §12
    risk 7). Each arm therefore stops at its own optimum, which is also what
    keeps the K=1 / K=m / natively-trained arms comparable: they are each at
    their own best fit rather than at a shared arbitrary step count.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    t0 = time.time()
    codec, train_p, test_p, _ = load_corpus(dataset, data_dir, max_visits, n_num_bins)
    prep_sec = time.time() - t0

    model = AnyOrderEHR(codec.num_bin_counts, codec.cat_sizes, codec.n_codes,
                        codec.m_max, max_visits=max_visits, d=d, n_layer=n_layer,
                        n_head=n_head, head_layer=head_layer, head_d=head_d,
                        dropout=dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp and dev.type == "cuda"))
    rng = np.random.default_rng(seed)

    tr_batches = Batcher(train_p, batch_size, codec.m_max, codec.n_codes, seed=seed)
    va_batches = Batcher(test_p, batch_size, codec.m_max, codec.n_codes, seed=seed,
                         shuffle=False)
    total_steps = epochs * len(tr_batches) if max_steps is None else max_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps,
                                                pct_start=0.05)

    print(f"[anyorder] {dataset}: V={codec.n_codes} m_max={codec.m_max} "
          f"train_patients={len(train_p)} test_patients={len(test_p)} "
          f"params={model.n_params()/1e6:.2f}M (code head {model.n_code_head_params()/1e6:.2f}M) "
          f"steps/epoch={len(tr_batches)} prep={prep_sec:.1f}s", flush=True)

    val_every_steps = val_every_steps or max(1, total_steps // 40)

    def validate():
        model.eval()
        agg, n = {}, 0
        with torch.no_grad():
            for vb in va_batches:
                _, s = compute_losses(model, to_device(vb, dev), rng,
                                      order_mode=order_mode, train_k1=train_k1,
                                      history_window=history_window)
                for k, v in s.items():
                    agg[k] = agg.get(k, 0.0) + v
                n += 1
        model.train()
        return {k: v / max(n, 1) for k, v in agg.items()}

    hist, step, t_train = [], 0, time.time()
    best = {"loss": float("inf"), "step": 0, "state": None, "val": None}
    since_best, stop = 0, False
    for ep in range(epochs):
        model.train()
        for batch in tr_batches:
            b = to_device(batch, dev)
            with torch.amp.autocast("cuda", enabled=(amp and dev.type == "cuda")):
                loss, st = compute_losses(model, b, rng, order_mode=order_mode,
                                          train_k1=train_k1,
                                          history_window=history_window)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            if step + 1 < total_steps:
                sched.step()
            step += 1
            if step % log_every == 0:
                el = time.time() - t_train
                print(f"[anyorder] ep{ep} step{step}/{total_steps} "
                      + " ".join(f"{k}={v:.4f}" for k, v in st.items())
                      + f" | {el:.0f}s {step/max(el,1e-9):.2f} it/s", flush=True)
            if step % val_every_steps == 0 or (max_steps is not None and step >= max_steps):
                val = validate()
                hist.append({"epoch": ep, "step": step,
                             "wall_sec": time.time() - t_train,
                             **{f"val_{k}": v for k, v in val.items()}})
                improved = val["loss"] < best["loss"] - 1e-6
                if improved:
                    best = {"loss": val["loss"], "step": step, "val": dict(val),
                            "state": {k: v.detach().cpu().clone()
                                      for k, v in model.state_dict().items()}}
                    since_best = 0
                else:
                    since_best += 1
                print(f"[anyorder] ep{ep} step{step} VAL "
                      + " ".join(f"{k}={v:.4f}" for k, v in val.items())
                      + f" | best={best['loss']:.4f}@{best['step']}"
                      + ("  *" if improved else f"  (+{since_best})"), flush=True)
                if since_best >= patience:
                    print(f"[anyorder] early stop: {patience} validations without "
                          f"improvement (best step {best['step']})", flush=True)
                    stop = True

            if max_steps is not None and step >= max_steps:
                stop = True
            if stop:
                break
        if stop:
            break

    wall = time.time() - t_train
    if best["state"] is not None:
        final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best["state"])
    else:
        final_state = None
    ckpt = {
        "model_state": model.state_dict(),
        "codec": codec.state_dict(),
        "arch": dict(d=d, n_layer=n_layer, n_head=n_head, head_layer=head_layer,
                     head_d=head_d, dropout=dropout, max_visits=max_visits),
        "train": dict(dataset=dataset, seed=seed, epochs=epochs, batch_size=batch_size,
                      lr=lr, order_mode=order_mode, train_k1=train_k1,
                      history_window=history_window, steps=step,
                      n_num_bins=n_num_bins),
        "timing": dict(prep_sec=prep_sec, train_sec=wall, steps=step,
                       sec_per_step=wall / max(step, 1)),
        "selection": dict(best_step=best["step"], best_val_loss=best["loss"],
                          best_val=best["val"], patience=patience,
                          val_every_steps=val_every_steps, steps_run=step),
        "n_params": model.n_params(), "n_code_head_params": model.n_code_head_params(),
    }
    torch.save(ckpt, out_dir / "checkpoint.pt")
    if final_state is not None and best["step"] != step:
        torch.save({**ckpt, "model_state": final_state},
                   out_dir / "checkpoint_last.pt")
    pd.DataFrame(hist).to_csv(out_dir / "train_log.csv", index=False)
    (out_dir / "timing.json").write_text(json.dumps(ckpt["timing"], indent=2))
    print(f"[anyorder] done: {wall/60:.1f} min for {step} steps "
          f"({wall/max(step,1)*1000:.1f} ms/step); shipping best checkpoint from "
          f"step {best['step']} (val {best['loss']:.4f}) -> {out_dir}", flush=True)
    return ckpt


def load_model(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    codec = EhrCodec.from_state_dict(ck["codec"])
    a = ck["arch"]
    model = AnyOrderEHR(codec.num_bin_counts, codec.cat_sizes, codec.n_codes,
                        codec.m_max, max_visits=a["max_visits"], d=a["d"],
                        n_layer=a["n_layer"], n_head=a["n_head"],
                        head_layer=a["head_layer"], head_d=a["head_d"],
                        dropout=a["dropout"])
    model.load_state_dict(ck["model_state"])
    return model.to(device).eval(), codec, ck


# ------------------------------------------------------------ the decode rule

@torch.no_grad()
def decode_codes(model, ctx, m_vec, K, decode_order="random", family="categorical",
                 freq_rank=None, generator=None, adaptive_tau=None,
                 return_steps=False):
    """The ONE decode rule (plan §3), applied identically at every K.

    Each step: current predictive distribution, exclude emitted codes, draw the
    block by Gumbel-top-b. At K=1 with b=m this is the count-matched factorized
    decode; at K=m it is ordinary sequential sampling.

    ``family='bernoulli'`` reads the sigmoid multi-hot head instead of the
    categorical one -- only defined at K=1, where it is the genuine independent
    per-code family (plan §3).

    ``adaptive_tau`` switches the *schedule* from fixed-K to confidence-adaptive
    (plan5 Part 4), the direct rival to reading a step count off a corpus
    statistic before training. ``K`` is then ignored: at each step the block
    size is the number of still-unemitted codes whose current predictive
    probability clears ``tau`` (at least one, at most the row's remaining
    slots), so the step count *emerges* at decode time and the realised mean K
    is what gets compared against the rule's prediction.

    Only the block *size* adapts. The draw is the same Gumbel-top-b without
    replacement the fixed-K path uses, so the two schedules are matched on
    decode family and the comparison isolates the schedule -- which is the whole
    question. Committing the arg-max codes themselves instead would change the
    selection rule as well as the schedule, and would be near-deterministic: the
    same collapse ``order_scores`` documents for ``frequency``.

    This uses decode-time information only. Nothing here sees the true code set,
    which is what separates it from the teacher-forced confidence *ordering* of
    E1.11.
    """
    device = ctx.device
    N = ctx.shape[0]
    m_np = m_vec.detach().cpu().numpy().astype(int)
    M = int(max(1, m_np.max()))

    revealed = torch.full((N, M), model.n_codes, dtype=torch.long, device=device)
    rmask = torch.zeros((N, M), dtype=torch.bool, device=device)
    filled = torch.zeros(N, dtype=torch.long, device=device)
    steps_used = torch.zeros(N, dtype=torch.long, device=device)
    m_t = m_vec.to(device=device, dtype=torch.long).clamp(0, M)

    if adaptive_tau is not None:
        if family == "bernoulli":
            raise ValueError("adaptive_tau is a schedule, not a decode family; "
                             "family='bernoulli' is K=1 only")
        b_all, n_steps = None, M            # >=1 code committed per active row
    else:
        sched = [block_sizes(m, K) for m in m_np]
        n_steps = max((len(s) for s in sched), default=0)
        # (N, n_steps) block sizes; row i has zeros past its own K_i = min(K, m_i)
        b_all = torch.zeros((N, max(n_steps, 1)), dtype=torch.long, device=device)
        for i, s in enumerate(sched):
            if s:
                b_all[i, :len(s)] = torch.as_tensor(s, device=device)

    for j in range(n_steps):
        if b_all is not None:
            b_j = b_all[:, j]
            active = b_j > 0
        else:
            rem = (m_t - filled).clamp(min=0)
            active = rem > 0
            if not bool(active.any()):
                break
        bmax_probe = 1 if b_all is None else int(b_j.max())
        if bmax_probe == 0:
            continue
        logits, bern = model.code_logits(ctx, revealed, rmask)
        if family == "bernoulli":
            if K != 1:
                raise ValueError("family='bernoulli' is only defined at K=1")
            # log-odds of the independent per-code family, used as the score the
            # same Gumbel-top-b rule consumes -> count-matched factorized decode.
            logits = bern
        logits = masked_logits(logits.float(), revealed, rmask)
        if b_all is None:
            # Confidence-adaptive block size, read off the model's own current
            # predictive distribution. Emitted codes carry -inf, so they hold
            # zero mass and can never be counted as confident.
            p = torch.softmax(logits, dim=-1)
            b_j = (p >= adaptive_tau).sum(-1).clamp(min=1)
            b_j = torch.minimum(b_j, rem)
            b_j = torch.where(active, b_j, torch.zeros_like(b_j))
        bmax = int(b_j.max())
        if bmax == 0:
            continue
        prio = order_scores(logits, decode_order, freq_rank=freq_rank,
                            generator=generator, sampling=True)
        pick = prio.topk(bmax, dim=-1).indices                          # (N,bmax)

        ar = torch.arange(bmax, device=device)[None, :]
        take = ar < b_j[:, None]                                        # (N,bmax)
        cols = (filled[:, None] + ar).clamp(max=M - 1)
        revealed.scatter_(1, cols, torch.where(take, pick, revealed.gather(1, cols)))
        rmask.scatter_(1, cols, take | rmask.gather(1, cols))
        filled = filled + b_j
        steps_used = steps_used + active.long()
    if return_steps:
        return revealed, rmask, steps_used
    return revealed, rmask


@torch.no_grad()
def generate(model, codec, n_patients, K, device="cuda", decode_order="random",
             family="categorical", batch_size=256, seed=0, history_window=None,
             max_visits=None, progress=True, adaptive_tau=None, step_stats=None):
    """Sample a synthetic cohort. Visit count, numerics and categoricals come
    from K-independent heads; only the code factor sees K (E0.8's premise).

    With ``adaptive_tau`` the step count is not set in advance but emerges from
    the model's own decode-time confidence (plan5 Part 4). Pass a dict as
    ``step_stats`` to receive the realised per-visit step counts, which is the
    quantity the fixed-K axis is compared against."""
    dev = torch.device(device)
    model.eval()
    # Two independent RNG streams. `g_struct` drives the K-independent heads
    # (continuation, count, numerics, categoricals) and `g_code` the code
    # decode, so changing K cannot shift the structural draws through RNG
    # alignment. Any residual movement in the count distribution across K is
    # then real feedback through the history encoder, which is exactly what
    # E0.7's KS test is meant to detect.
    g = torch.Generator(device=dev); g.manual_seed(seed)
    g_code = torch.Generator(device=dev); g_code.manual_seed(seed + 10_000_019)
    rng = np.random.default_rng(seed)
    Tmax = int(max_visits or codec.max_visits)
    J, C = len(codec.num_cols), len(codec.cat_cols)
    freq_rank = torch.arange(codec.n_codes, device=dev)                 # vocab is freq-sorted

    out, done = [], 0
    while done < n_patients:
        B = int(min(batch_size, n_patients - done))
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        seq_num = np.zeros((B, 0, J), dtype=np.int64)
        seq_cat = np.zeros((B, 0, C), dtype=np.int64)
        seq_codes = np.full((B, 0, max(1, codec.m_max)), codec.n_codes, dtype=np.int64)
        seq_m = np.zeros((B, 0), dtype=np.int64)
        n_v = np.zeros(B, dtype=np.int64)

        for t in range(Tmax):
            if not bool(alive.any()):
                break
            batch = to_device({"num": seq_num, "cat": seq_cat, "codes": seq_codes,
                               "m": seq_m,
                               "vmask": (np.arange(t)[None, :] < n_v[:, None])}, dev)
            h = model.hist(model.embed(batch["num"], batch["cat"], batch["codes"], batch["m"]),
                           batch["vmask"], history_window=history_window)
            h_t = h[:, t]
            cont = torch.sigmoid(model.cont_head(h_t).squeeze(-1))
            keep = torch.rand(B, device=dev, generator=g) < cont
            alive = alive & keep
            if not bool(alive.any()):
                break

            m_t = torch.multinomial(F.softmax(model.count_head(h_t).float(), -1), 1,
                                    generator=g).squeeze(-1)
            m_t = m_t.clamp(0, codec.m_max)
            nl, cl = model.numcat_logits(h_t)
            num_t = torch.stack([torch.multinomial(F.softmax(p.float(), -1), 1,
                                                   generator=g).squeeze(-1)
                                 for p in model.split_num(nl)], -1) if J else \
                torch.zeros(B, 0, dtype=torch.long, device=dev)
            cat_t = torch.stack([torch.multinomial(F.softmax(p.float(), -1), 1,
                                                   generator=g).squeeze(-1)
                                 for p in model.split_cat(cl)], -1) if C else \
                torch.zeros(B, 0, dtype=torch.long, device=dev)

            ctx = model.visit_ctx(h_t, num_t, cat_t, m_t)
            rev, _, n_st = decode_codes(model, ctx, m_t, K, decode_order=decode_order,
                                        family=family, freq_rank=freq_rank,
                                        generator=g_code, adaptive_tau=adaptive_tau,
                                        return_steps=True)
            if step_stats is not None:
                # Only visits that actually emitted a code carry a step count;
                # an m=0 visit spends nothing and would bias the realised mean.
                live = (m_t > 0) & alive
                if bool(live.any()):
                    step_stats.setdefault("steps", []).extend(
                        n_st[live].cpu().numpy().tolist())
                    step_stats.setdefault("m", []).extend(
                        m_t[live].cpu().numpy().tolist())

            M = max(1, codec.m_max)
            row_codes = np.full((B, M), codec.n_codes, dtype=np.int64)
            rv = rev.cpu().numpy()
            row_codes[:, :min(M, rv.shape[1])] = rv[:, :M]
            a = alive.cpu().numpy()
            seq_num = np.concatenate([seq_num, num_t.cpu().numpy()[:, None, :]], 1)
            seq_cat = np.concatenate([seq_cat, cat_t.cpu().numpy()[:, None, :]], 1)
            seq_codes = np.concatenate([seq_codes, row_codes[:, None, :]], 1)
            seq_m = np.concatenate([seq_m, m_t.cpu().numpy()[:, None]], 1)
            n_v = n_v + a.astype(np.int64)

        for i in range(B):
            k = int(n_v[i])
            if k == 0:
                k = 1                                   # every patient has >=1 visit
            codes = []
            for t in range(k):
                mm = int(seq_m[i, t]) if t < seq_m.shape[1] else 0
                row = seq_codes[i, t, :mm] if t < seq_codes.shape[1] else np.zeros(0, int)
                codes.append(sorted(int(c) for c in row if c < codec.n_codes))
            out.append({"pid": f"syn{done + i}",
                        "num": seq_num[i, :k] if seq_num.shape[1] else np.zeros((k, J), int),
                        "cat": seq_cat[i, :k] if seq_cat.shape[1] else np.zeros((k, C), int),
                        "codes": codes})
        done += B
        if progress:
            print(f"[anyorder] generated {done}/{n_patients}", flush=True)
    return codec.decode(out, rng=rng)


# ------------------------------------------------------------------- NLL at K

@torch.no_grad()
def block_nll(model, codec, patients, K, device="cuda", reveal_order="random",
              batch_size=64, n_orders=1, seed=0, history_window=None,
              return_lengths=False):
    """Teacher-forced per-code NLL under the K-block schedule (plan §1.3).

    Returns ``(mean_nll_per_code, per_visit_array)``. At K=m this is the
    any-order autoregressive bound; at K=1 the factorized score from the empty
    revealed set. The K-independent ``log m!`` term is omitted -- it cancels in
    ``R_NLL(K)``.

    With ``return_lengths=True`` a third array follows: each scored visit's own
    code count, in the same order as the per-visit NLL. The batcher does not
    shuffle, so that pairing is stable across K -- which is what lets a caller
    band the per-visit scores by visit length and read a *band-level* likelihood
    budget off forward passes alone, with no generation and no training.
    """
    dev = torch.device(device)
    model.eval()
    rng = np.random.default_rng(seed)
    per_visit, per_visit_m = [], []
    batcher = Batcher(patients, batch_size, codec.m_max, codec.n_codes, shuffle=False)

    for batch in batcher:
        b = to_device(batch, dev)
        h = model.encode_history(b, history_window=history_window)
        bi, ti = flat_visits(b)
        h_v = h[bi, ti]
        m_t = b["m"][bi, ti]
        num_t, cat_t = b["num"][bi, ti], b["cat"][bi, ti]
        codes_t = b["codes"][bi, ti]
        ctx = model.visit_ctx(h_v, num_t, cat_t, m_t)
        N = ctx.shape[0]
        m_np = m_t.cpu().numpy().astype(int)
        codes_np = codes_t.cpu().numpy()

        base = None
        if reveal_order == "confidence":
            q0, _ = model.code_logits(ctx, None, None)
            base = torch.gather(q0.float(), 1, codes_t.clamp(max=model.n_codes - 1)).cpu().numpy()
        elif reveal_order == "frequency":
            base = -codes_np.astype(float)          # vocab index == frequency rank

        M = max(1, int(m_np.max(initial=1)))
        sched = [block_sizes(m, K) for m in m_np]
        n_steps = max((len(s) for s in sched), default=0)
        b_all = torch.zeros((N, max(n_steps, 1)), dtype=torch.long, device=dev)
        for i, s in enumerate(sched):
            if s:
                b_all[i, :len(s)] = torch.as_tensor(s, device=dev)

        acc = np.zeros(N)
        for _ in range(n_orders):
            # The reveal order, as a padded (N, M) array of positions into each
            # visit's code row. `ordered` is the visit's code ids in that order.
            ordr = np.zeros((N, M), dtype=np.int64)
            for i, m in enumerate(m_np):
                if m <= 0:
                    continue
                ordr[i, :m] = (rng.permutation(m) if base is None
                               else np.argsort(-base[i, :m], kind="stable"))
            ordered = torch.from_numpy(
                np.take_along_axis(codes_np[:, :M], ordr, axis=1)).to(dev)

            revealed = torch.full((N, M), model.n_codes, dtype=torch.long, device=dev)
            rmask = torch.zeros((N, M), dtype=torch.bool, device=dev)
            pos = torch.zeros(N, dtype=torch.long, device=dev)
            tot = torch.zeros(N, device=dev)
            for j in range(n_steps):
                b_j = b_all[:, j]
                bmax = int(b_j.max())
                if bmax == 0:
                    continue
                logits, _ = model.code_logits(ctx, revealed, rmask)
                logits = masked_logits(logits.float(), revealed, rmask)
                logp = F.log_softmax(logits, -1)

                ar = torch.arange(bmax, device=dev)[None, :]
                take = ar < b_j[:, None]                                # (N,bmax)
                cols = (pos[:, None] + ar).clamp(max=M - 1)
                ids = ordered.gather(1, cols)                           # (N,bmax)
                lp = logp.gather(1, ids.clamp(max=model.n_codes - 1))
                tot = tot + torch.where(take, lp, torch.zeros_like(lp)).sum(1)

                revealed.scatter_(1, cols, torch.where(take, ids, revealed.gather(1, cols)))
                rmask.scatter_(1, cols, take | rmask.gather(1, cols))
                pos = pos + b_j
            acc += -tot.cpu().numpy() / np.maximum(m_np, 1)
        per_visit.append(acc / n_orders)
        per_visit_m.append(m_np.astype(float))

    pv = np.concatenate(per_visit) if per_visit else np.zeros(0)
    mean = float(pv.mean()) if pv.size else float("nan")
    if not return_lengths:
        return mean, pv
    mv = np.concatenate(per_visit_m) if per_visit_m else np.zeros(0)
    return mean, pv, mv


# ------------------------------------------------------------------------ CLI

def _write_run_dir(out_dir, df, dataset, variant, codec, extra):
    """Write the results/<model>/<dataset>/<variant>/ contract src/eval.py uses."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "synth.csv", index=False)
    json.dump({"model": "anyorder", "dataset": dataset, "variant": variant,
               "kwargs": extra, "num_cols": codec.num_cols, "cat_cols": codec.cat_cols,
               "multicat_cols": [codec.code_col]},
              open(out_dir / "config.json", "w"), indent=2)
    json.dump({"status": "success", "output_rows": int(len(df)),
               "output_sequences": int(df[codec.seq_key].nunique())},
              open(out_dir / "status.json", "w"), indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--dataset", default="mimic")
    t.add_argument("--out", required=True)
    t.add_argument("--data-dir", default=None)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--d", type=int, default=256)
    t.add_argument("--n-layer", type=int, default=4)
    t.add_argument("--n-head", type=int, default=8)
    t.add_argument("--head-layer", type=int, default=2)
    t.add_argument("--head-d", type=int, default=None)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--max-visits", type=int, default=32)
    t.add_argument("--n-num-bins", type=int, default=32)
    t.add_argument("--order-mode", default="random",
                   choices=["random", "sorted", "confidence"])
    t.add_argument("--train-k1", action="store_true")
    t.add_argument("--history-window", type=int, default=None)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--val-every-steps", type=int, default=None,
                   help="Validate every N steps (default: total/40).")
    t.add_argument("--patience", type=int, default=8,
                   help="Validations without improvement before early stop.")
    t.add_argument("--no-amp", dest="amp", action="store_false", default=True)

    s = sub.add_parser("sample")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--K", type=int, required=True)
    s.add_argument("--n-patients", type=int, default=None)
    s.add_argument("--device", default="cuda")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--batch-size", type=int, default=256)
    s.add_argument("--decode-order", default="random",
                   choices=["random", "confidence", "frequency"])
    s.add_argument("--family", default="categorical", choices=["categorical", "bernoulli"])
    s.add_argument("--variant", default=None)

    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.dataset, a.out, seed=a.seed, device=a.device, epochs=a.epochs,
              batch_size=a.batch_size, lr=a.lr, d=a.d, n_layer=a.n_layer,
              n_head=a.n_head, head_layer=a.head_layer, head_d=a.head_d,
              dropout=a.dropout, max_visits=a.max_visits, n_num_bins=a.n_num_bins,
              order_mode=a.order_mode, train_k1=a.train_k1,
              history_window=a.history_window, data_dir=a.data_dir, amp=a.amp,
              max_steps=a.max_steps, log_every=a.log_every,
              val_every_steps=a.val_every_steps, patience=a.patience)
    else:
        model, codec, ck = load_model(a.ckpt, a.device)
        ds = ck["train"]["dataset"]
        n = a.n_patients
        if n is None:
            _, tr, _, _ = load_corpus(ds, None, ck["arch"]["max_visits"],
                                      ck["train"]["n_num_bins"])
            n = len(tr)
        t0 = time.time()
        df = generate(model, codec, n, a.K, device=a.device, seed=a.seed,
                      decode_order=a.decode_order, family=a.family,
                      batch_size=a.batch_size,
                      history_window=ck["train"].get("history_window"))
        wall = time.time() - t0
        var = a.variant or f"K{a.K}_{a.decode_order}_{a.family}_s{a.seed}"
        _write_run_dir(a.out, df, ds, var, codec,
                       {"K": a.K, "decode_order": a.decode_order, "family": a.family,
                        "seed": a.seed, "gen_wall_sec": wall, "n_patients": n})
        print(f"[anyorder] K={a.K} generated {n} patients in {wall:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
