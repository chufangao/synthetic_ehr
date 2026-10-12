"""E0.4 -- negative control: R(K) on the scrambled-marginals null.

No joint structure in the source => nothing for extra decoding steps to
recover => the denominator ``Q(m) - Q(1)`` must vanish into noise. If it does
not, ``R(K)`` is measuring set-size or slot artifacts rather than dependence,
and every Tier-1 curve is suspect.

Construction (``tools/scrambled_null.py::column_permute``): take the real
visit x code binary matrix and permute each code's column independently across
visits. Per-code prevalence is preserved *exactly*; every within-visit
dependence is destroyed; patients and visit grouping are untouched. The
backbone is then trained on that corpus exactly as on a real one and swept over
K by the ordinary path.

Two numbers come out, and both are reported:

  * **phi range** -- the primary Q. Pass: |phi(m) - phi(1)| is within the seed
    noise of the same measurement, and far below the range measured on the real
    corpus.
  * **NLL range** -- reported, not gated. Our head conditions on the visit's
    code count ``m`` (plan §3), and conditioning on ``m`` induces dependence
    between codes even when the source is independent, so a *small* NLL range
    survives on the null by construction. Measuring it is what turns that from
    an assumption into a stated floor; the real corpus's range has to clear it.

    conda run -n longehr python paper1/tools/e04_negative_control.py \
        --dataset mimic --device cuda:0 --out results/eval/paper1_iclr/e04_null.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "code"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
import run_anyorder as ao                                              # noqa: E402
from _layout import EhrCodec                                            # noqa: E402
from _model import AnyOrderEHR                                          # noqa: E402
from _schedule import k_grid                                            # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402
from scrambled_null import column_permute                              # noqa: E402


def build_null_frame(dataset, data_dir, seed=0):
    """The real training split with within-visit joint structure destroyed."""
    df, num_cols, cat_cols, multicat, seq_key, seq_idx = load_dataset(dataset, data_dir)
    code_col = multicat[0]
    train_ids, _ = ehr_patient_split(dataset, df, seq_key, data_dir=data_dir)
    train = df[df[seq_key].astype(str).isin(set(map(str, train_ids)))].reset_index(drop=True)
    code_sets = [set(map(str, v)) if isinstance(v, (list, tuple)) else set()
                 for v in train[code_col].to_numpy()]
    vocab = sorted({c for s in code_sets for c in s})
    sets = column_permute(code_sets, vocab, np.random.default_rng(seed))
    out = train.copy()
    out[code_col] = [sorted(s) for s in sets]
    return out, num_cols, cat_cols, code_col, seq_key, seq_idx


def fit(pats, codec, steps, device, seed=0, batch_size=64, lr=3e-4, d=256,
        n_layer=4, head_layer=2, log_every=2000):
    dev = torch.device(device)
    torch.manual_seed(seed)
    model = AnyOrderEHR(codec.num_bin_counts, codec.cat_sizes, codec.n_codes,
                        codec.m_max, max_visits=codec.max_visits, d=d,
                        n_layer=n_layer, n_head=8, head_layer=head_layer,
                        dropout=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.05)
    batcher = ao.Batcher(pats, batch_size, codec.m_max, codec.n_codes, seed=seed)
    rng = np.random.default_rng(seed)
    model.train()
    step, t0 = 0, time.time()
    while step < steps:
        for b in batcher:
            loss, st = ao.compute_losses(model, ao.to_device(b, dev), rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step + 1 < steps:
                sched.step()
            step += 1
            if step % log_every == 0:
                print(f"[E0.4] step {step}/{steps} ao_per_code={st['ao_per_code']:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            if step >= steps:
                break
    return model.eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=56000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--max-visits", type=int, default=32)
    ap.add_argument("--ks", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=str(REPO / "results/eval/paper1_iclr/e04_null.json"))
    a = ap.parse_args(argv)

    data_dir = Path(a.data_dir)
    null_df, num_cols, cat_cols, code_col, seq_key, seq_idx = \
        build_null_frame(a.dataset, data_dir, a.seed)

    # Hold out patients from the NULL corpus itself, so train/test come from one
    # distribution and nothing about the split can create apparent dependence.
    pids = np.sort(null_df[seq_key].astype(str).unique())
    rs = np.random.default_rng(12345)
    test_ids = set(rs.choice(pids, size=min(1000, len(pids) // 10), replace=False))
    tr_df = null_df[~null_df[seq_key].astype(str).isin(test_ids)]
    te_df = null_df[null_df[seq_key].astype(str).isin(test_ids)]

    codec = EhrCodec(num_cols, cat_cols, code_col, seq_key, seq_idx,
                     max_visits=a.max_visits).fit(tr_df)
    tr_p, te_p = codec.encode(tr_df), codec.encode(te_df)
    print(f"[E0.4] null {a.dataset}: V={codec.n_codes} m_max={codec.m_max} "
          f"train={len(tr_p)} test={len(te_p)}", flush=True)

    model = fit(tr_p, codec, a.steps, a.device, seed=a.seed, batch_size=a.batch_size)

    # phi is scored against the NULL corpus: it is the "real" data of this test.
    ref = cm.Corpus.from_df(tr_df, seq_key, code_col)
    vc = ref.visit_counts()
    top = [c for c, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:a.top_k]]
    code_index = {c: j for j, c in enumerate(top)}
    ref_ref = cm._cooccur(ref.binary_matrix(code_index))
    print(f"[E0.4] null |phi|_mean = "
          f"{np.nanmean(np.abs(cm._ut(ref_ref[2]))):.5f} (the source has none)", flush=True)

    # The decisive contrast: the SAME cohort scored against the split the model
    # fit and against a disjoint held-out split of the same null. If the rise
    # lives only in the first, the channel is reproduction of the training
    # split's finite-sample phi noise -- memorisation -- not dependence, because
    # the null has no dependence to recover.
    ref_ho = cm.Corpus.from_df(te_df, seq_key, code_col)
    ref_ref_ho = cm._cooccur(ref_ho.binary_matrix(code_index))
    print(f"[E0.4] held-out null reference: {len(ref_ho)} visits", flush=True)

    ks = a.ks or k_grid(codec.m_max)
    from rk_estimator import _EvalArgs, score_cohort
    ea = _EvalArgs()
    rows = []
    for K in ks:
        nll, pv = ao.block_nll(model, codec, te_p, K, device=a.device, batch_size=64)
        for gs in a.gen_seeds:
            syn = ao.generate(model, codec, ref.n_patients(), K, device=a.device,
                              seed=gs, batch_size=512, progress=False)
            r = score_cohort(syn, ref, code_index, ref_ref, seq_key, code_col, ea,
                             np.random.default_rng(gs),
                             real_test=ref_ho, ref_holdout=ref_ref_ho)
            r.update(K=K, gen_seed=gs, nll_per_code=nll)
            rows.append(r)
            print(f"[E0.4] K={K:<3} s{gs} phi={r['cooccur_pearson_phi']:+.4f} "
                  f"phiH={r['cooccur_pearson_phi_holdout']:+.4f} "
                  f"prev={r['prevalence_pearson']:.4f} nll={nll:.4f} "
                  f"codes/visit={r['mean_codes_syn']:.2f}", flush=True)

    df = pd.DataFrame(rows)
    agg = df.groupby("K").agg(phi=("cooccur_pearson_phi", "mean"),
                              phi_sd=("cooccur_pearson_phi", "std"),
                              phi_ho=("cooccur_pearson_phi_holdout", "mean"),
                              phi_ho_sd=("cooccur_pearson_phi_holdout", "std"),
                              nll=("nll_per_code", "mean")).reset_index()
    phi_range = float(agg.phi.iloc[-1] - agg.phi.iloc[0])
    phi_ho_range = float(agg.phi_ho.iloc[-1] - agg.phi_ho.iloc[0])
    ho_noise = float(agg.phi_ho_sd.mean())
    ok_ho = bool(abs(phi_ho_range) <= 3 * ho_noise)
    nll_range = float(agg.nll.iloc[0] - agg.nll.iloc[-1])
    noise = float(agg.phi_sd.mean())
    ok = bool(abs(phi_range) <= 3 * noise)

    print(f"\n[E0.4] phi(K=m) - phi(K=1), TRAIN reference   = {phi_range:+.4f}  "
          f"(mean seed SD {noise:.4f}) -> {'PASS' if ok else 'FAIL'}")
    print(f"[E0.4] phi(K=m) - phi(K=1), HELD-OUT reference = {phi_ho_range:+.4f}  "
          f"(mean seed SD {ho_noise:.4f}) -> {'PASS' if ok_ho else 'FAIL'}")
    print(f"[E0.4] The null has no joint structure at all, so ANY rise is an artifact. "
          f"A rise confined to the train reference is reproduction of that split's "
          f"finite-sample phi noise; the held-out reference is the one downstream "
          f"claims must rest on.")
    print(f"[E0.4] NLL(K=1) - NLL(K=m) = {nll_range:+.4f} nats/code. This is the "
          f"count-conditioning floor, not dependence: the head conditions on m, "
          f"and conditioning on m couples the codes even in an independent source. "
          f"The real corpus's NLL range must clear it.")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "gate": "E0.4", "pass": ok, "pass_holdout_ref": ok_ho,
        "dataset": a.dataset, "steps": a.steps,
        "ks": [int(k) for k in ks], "phi_range": phi_range,
        "phi_range_holdout_ref": phi_ho_range, "phi_seed_sd_mean": noise,
        "phi_holdout_seed_sd_mean": ho_noise, "nll_range_count_conditioning_floor": nll_range,
        "per_K": agg.to_dict("records"),
    }, indent=2))
    df.to_csv(out.with_suffix(".csv"), index=False)
    print(f"[E0.4] wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
