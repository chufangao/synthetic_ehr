"""E2.2 -- run the K sweep on weights WE DID NOT TRAIN. Converts "one backbone"
into "a protocol applied to several models".

Target: the published HALO checkpoint on disk. Reading its sampler
(`src/run_halo.py:_HALOModel.sample`) shows what it actually does, which is not
what this plan assumed:

    while cur_pos < V:
        logits = head(h, visits)          # ONE head call
        visit  = Bernoulli(sigmoid(logits))   # a full draw over ALL V positions
        commit the first position >= cur_pos where any batch element has a 1
        cur_pos = that position + 1

So HALO is autoregressive **over vocabulary positions**, not over the m emitted
codes: its factorization is prod_v p(x_v | x_<v) and its step count scales with V,
not with m. It still belongs at the fully-sequential end of our axis, but "HALO
decodes one code per step" is the wrong justification and E1.0's placement note
should say *position*, not *code*.

That structure is also exactly what makes the sweep possible. Committing `block`
positions per head call instead of one walks HALO down the same axis on its own
trained weights, with the model untouched:

    block = 1     the published sampler (most head calls, finest conditioning)
    block = B     B positions committed per call
    block >= V    a single Bernoulli draw: one-shot, fully factorized

``K`` is reported as the **measured number of head calls**, so it is the same
quantity the rest of the paper plots rather than a nominal setting.

⚠️ This is an external model at its own training budget: it maps HALO onto the
axis, it is not a controlled comparison against our sweep.

    conda run -n longehr python paper1/tools/e22_external_sweep.py \
        --ckpt results/halo/mimic/baseline/checkpoint.pt --dataset mimic \
        --out results/eval/paper1_iclr/e22_halo_sweep.csv --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
from rk_estimator import _EvalArgs, holdout_reference, real_reference, score_cohort  # noqa: E402


@torch.no_grad()
def sample_blocked(model, input_visits, block, random=True):
    """HALO's own sampler with `block` positions committed per head call.

    Returns (visits, n_head_calls). Everything about the model is unchanged --
    only how many of its own Bernoulli draws are committed before it is asked
    again.
    """
    h = model.transformer(input_visits)
    V = model.ehr_head.tot_vocab
    cur_pos, calls = 0, 0
    while cur_pos < V:
        next_logits = model.ehr_head.sample(h, input_visits)
        calls += 1
        probs = torch.sigmoid(next_logits[:, 0, :])
        visit = torch.bernoulli(probs) if random else torch.round(probs)
        remaining = visit[:, cur_pos:].any(dim=0)
        idx = torch.nonzero(remaining, as_tuple=False).flatten()
        if idx.numel() == 0:
            break
        take = idx[:block] + cur_pos
        input_visits[:, -1, take] = visit[:, take]
        cur_pos = int(take[-1].item()) + 1
    return input_visits, calls


@torch.no_grad()
def generate(ck, n_seq, block, device, batch_size=64, seed=0):
    import run_halo as rh
    torch.manual_seed(seed)
    model, layout = ck["model"], ck["layout"]
    dev = torch.device(device)
    n_ctx = ck["arch"]["n_ctx"]
    V = layout.total_vocab
    out, calls_total, n_batches = [], 0, 0
    done = 0
    while done < n_seq:
        b = int(min(batch_size, n_seq - done))
        prev = torch.zeros((b, 1, V), device=dev)
        prev[:, 0, layout.start_idx] = 1.0
        empty = torch.zeros((b, 1, V), device=dev)
        per_visit_calls = []
        for _ in range(n_ctx - 1):
            cur_in = torch.cat([prev, empty], dim=1)
            prev, c = sample_blocked(model, cur_in, block)
            per_visit_calls.append(c)
            if torch.all(prev[:, :, layout.end_idx].sum(dim=1) > 0):
                break
        cur_T = prev.shape[1]
        if cur_T < n_ctx:
            pad = torch.zeros((b, n_ctx - cur_T, V), device=dev)
            pad[:, :, layout.pad_idx] = 1.0
            prev = torch.cat([prev, pad], dim=1)
        out.append(prev.cpu().numpy())
        calls_total += float(np.mean(per_visit_calls)) if per_visit_calls else 0.0
        n_batches += 1
        done += b
    bits = np.concatenate(out, 0)
    rows = rh._decode_sequences(bits, layout, ck["num_cols"], ck["cat_cols"],
                                ck["multicat_cols"], ck["cat_transformer"],
                                ck["multi_vocab"], ck["num_bin_centers"])
    recs = []
    for i, r in enumerate(rows):
        cols = list(r)
        n = len(r[cols[0]]) if cols else 0
        for t in range(n):
            rec = {ck["sequence_key"]: f"syn{i}", ck["sequence_index"]: float(t)}
            for c in cols:
                rec[c] = r[c][t]
            recs.append(rec)
    return pd.DataFrame(recs), calls_total / max(n_batches, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--blocks", type=int, nargs="*",
                    default=[1, 2, 4, 8, 32, 128, 1024, 100000])
    ap.add_argument("--n-seq", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import run_halo as rh
    ck = rh.load_checkpoint(a.ckpt, a.device)
    print(f"[e22] loaded HALO: V={ck['layout'].total_vocab} n_ctx={ck['arch']['n_ctx']}",
          flush=True)

    real_train, real_test, ci, ref, sk, code_col = \
        real_reference(a.dataset, Path(a.data_dir), a.top_k)
    ref_ho = holdout_reference(real_test, ci)
    ea = _EvalArgs()

    rows = []
    for block in a.blocks:
        for s in a.seeds:
            t0 = time.time()
            syn, mean_calls = generate(ck, a.n_seq, block, a.device,
                                       batch_size=a.batch_size, seed=s)
            wall = time.time() - t0
            if code_col not in syn.columns or not len(syn):
                print(f"[e22] block={block}: no codes decoded, skipping", flush=True)
                continue
            r = score_cohort(syn, real_train, ci, ref, sk, code_col, ea,
                             np.random.default_rng(s),
                             real_test=real_test, ref_holdout=ref_ho)
            r.update(block=block, K_measured=mean_calls, gen_seed=s,
                     gen_wall_sec=wall, model="halo", dataset=a.dataset,
                     n_seq=a.n_seq)
            rows.append(r)
            print(f"[e22] block={block:<7} K(head calls)={mean_calls:7.1f}  "
                  f"phi={r['cooccur_pearson_phi']:.4f} "
                  f"phiH={r.get('cooccur_pearson_phi_holdout', float('nan')):.4f} "
                  f"prev={r['prevalence_pearson']:.4f} "
                  f"codes/visit={r['mean_codes_syn']:.2f}  {wall:.0f}s", flush=True)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows); res.to_csv(out, index=False)
    if len(res):
        print("\n[e22] HALO on the K axis, its own weights, sampler unchanged except "
              "how many positions it commits per call:")
        print(res[["block", "K_measured", "cooccur_pearson_phi",
                   "cooccur_pearson_phi_holdout", "prevalence_pearson",
                   "mean_codes_syn"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"[e22] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
