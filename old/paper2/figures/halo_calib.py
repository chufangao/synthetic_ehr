"""plan4 W7 — calibrated guidance on a SECOND real EHR generator (HALO).

HALO (run_halo.py) is an autoregressive bit-vector transformer: a causal
transformer encodes the visit sequence, and a fine-grained AR head emits each
visit as a per-code SIGMOID over the shared vocabulary (`code_logits -> sigmoid`,
run_halo `_HALOModel.sample`). That sigmoid head is a cleaner hook than MDLM's
softmax: the controller injects an additive per-code logit bias `b_c` DIRECTLY
into `code_logits`, *before* the sigmoid, on the multi-hot ICD block only
(num/cat/START/END/PAD slots are left untouched, so visit length and the other
fields are unchanged).

The patient-level prevalence map is still nonlinear (a code's patient-prevalence
is the UNION over the patient's visits, and cross-code coupling enters through the
AR history), so a one-shot log(pi*/pi_hat) bias still over-/under-shoots — closing
the loop is still the right tool. We reuse the IDENTICAL controller MDLM uses
(`_logit_guidance.run_rm_calibration`); only the sampler/decoder differ. This
turns "general in-domain" from asserted to shown (Tier-2 #4).

Mirrors calib_guidance_probe.py: same three methods (vanilla / static-gamma /
calibrated), de-circularized PJ_test (controller targets TRAIN pi*, scored vs
held-out TEST pi*), and per-seed cells saved under
results/halo/<dataset>/<prefix>_<method>_s<seed>/synth.csv so the SAME downstream
harness (src/eval.py, cooccur_eval.py, downstream_prevalence.py, thin_baseline.py)
evaluates HALO exactly as MDLM.

Usage:
  conda run -n longehr python paper2/figures/halo_calib.py --gpu 3 \
      --ckpt results/halo/mimic/baseline/checkpoint.pt \
      --n-seq 6000 --n-cal 2000 --rounds 5 --eta 0.7 --clamp 4 \
      --gammas 0.2 --seeds 0 1 2 3 4 --save-synth-dir results/halo/mimic \
      --save-prefix halo_calibrun --out paper2/figures/halo_calib_mimic.json
  # quick over-emission probe (pick training epochs):
  conda run -n longehr python paper2/figures/halo_calib.py --gpu 3 \
      --ckpt results/halo/mimic/_smoke/checkpoint.pt --probe-cpt --n-cal 512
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
sys.path.insert(0, str(REPO / "paper2" / "code"))

import run_halo as RH  # noqa: E402
import eval as E  # noqa: E402
from _pearson_potential import compute_pi_star  # noqa: E402
from _logit_guidance import build_log_ratio, run_rm_calibration  # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset  # noqa: E402


def _set_seed(s):
    torch.manual_seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------------------
# Biased HALO sampling — mirror run_halo `_HALOModel.sample` / `_sample_batch`
# but add a per-code logit bias to `code_logits` BEFORE the sigmoid. `bias_full`
# is length total_vocab, nonzero only on the multi-hot block.
# ---------------------------------------------------------------------------

@torch.no_grad()
def _biased_model_sample(model, layout, input_visits, bias_full, random=True):
    h = model.transformer(input_visits)
    V = model.ehr_head.tot_vocab
    cur_pos = 0
    while cur_pos < V:
        next_logits = model.ehr_head.sample(h, input_visits)  # (B,1,V)
        next_probs = torch.sigmoid(next_logits[:, 0, :] + bias_full)  # (B,V) — bias pre-sigmoid
        visit = torch.bernoulli(next_probs) if random else torch.round(next_probs)
        remaining_any = visit[:, cur_pos:].any(dim=0).to(torch.uint8)
        first_t = remaining_any.argmax()
        if int(remaining_any[first_t].item()) == 0:
            break
        target = cur_pos + int(first_t.item())
        input_visits[:, -1, target] = visit[:, target]
        cur_pos = target + 1
    return input_visits


@torch.no_grad()
def _biased_sample_batch(model, layout, b, n_ctx, dev, bias_full, random=True):
    V = layout.total_vocab
    prev = torch.zeros((b, 1, V), device=dev)
    prev[:, 0, layout.start_idx] = 1.0
    empty = torch.zeros((b, 1, V), device=dev)
    for _ in range(n_ctx - 1):
        cur_in = torch.cat([prev, empty], dim=1)
        prev = _biased_model_sample(model, layout, cur_in, bias_full, random=random)
        if torch.all(prev[:, :, layout.end_idx].sum(dim=1) > 0):
            break
    cur_T = prev.shape[1]
    if cur_T < n_ctx:
        pad = torch.zeros((b, n_ctx - cur_T, V), device=dev)
        pad[:, :, layout.pad_idx] = 1.0
        prev = torch.cat([prev, pad], dim=1)
    return prev


@torch.no_grad()
def _sample_bits(model, layout, n, n_ctx, dev, bias_full, batch, random=True):
    """Generate `n` patient bit-vector sequences under `bias_full`. Returns a
    numpy array (n, n_ctx, total_vocab)."""
    parts, rem = [], int(n)
    while rem > 0:
        b = min(int(batch), rem)
        # bits are exactly 0/1 -> store uint8 (4x less host RAM than f32 on the
        # 6000 x n_ctx x V synth arrays); decode/bag helpers use `> 0.5`.
        parts.append(_biased_sample_batch(model, layout, b, n_ctx, dev, bias_full, random=random).to(torch.uint8).cpu().numpy())
        rem -= b
    return np.concatenate(parts, axis=0)[:int(n)]


def _bits_to_bags(bits, layout):
    """(N, n_ctx, V) bits -> (N, n_multi) patient code bag (union over visits).

    CRITICAL: union only over visit slots 1..end_pos (the first END_VISIT), to
    MATCH run_halo `_decode_sequences` (the canonical decode that produces the
    saved synth.csv eval scores). HALO's batched "shared-first" sampler keeps
    emitting visits for a patient until EVERY batch member has emitted END_VISIT,
    so a patient accumulates spurious codes in slots AFTER its own END_VISIT;
    the canonical decode discards them, so the calibration target (this bag) must
    discard them too — else pi_hat would track a phantom statistic eval never sees."""
    mo, nm = layout.multi_offset, layout.n_multi
    N, T, _V = bits.shape
    end_hit = bits[:, :, layout.end_idx] > 0.5            # (N, T)
    has_end = end_hit.any(axis=1)
    end_pos = np.where(has_end, end_hit.argmax(axis=1), T - 1)  # (N,)
    t_idx = np.arange(T)[None, :]                          # (1, T)
    valid = (t_idx >= 1) & (t_idx <= end_pos[:, None])     # visits 1..end_pos
    blk = (bits[:, :, mo:mo + nm] > 0.5) & valid[:, :, None]
    return blk.any(axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Decode bits -> long synth DataFrame (faithful to run_halo.run's tail).
# ---------------------------------------------------------------------------

def _bits_to_long_df(bits, ck, real_df):
    layout = ck["layout"]
    num_cols, cat_cols, multicat_cols = ck["num_cols"], ck["cat_cols"], ck["multicat_cols"]
    sk, si = ck["sequence_key"], ck["sequence_index"]
    decoded = RH._decode_sequences(
        bits, layout, num_cols, cat_cols, multicat_cols,
        ck["cat_transformer"], ck["multi_vocab"], ck["num_bin_centers"],
    )
    out_frames = []
    for sid, rows in enumerate(decoded):
        L_gen = len(next(iter(rows.values()))) if rows else 0
        if L_gen == 0:
            L_gen = 1
            for j, c in enumerate(num_cols):
                rows[c] = [float(ck["num_bin_centers"][j][0])]
            for j, c in enumerate(cat_cols):
                rows[c] = [ck["cat_transformer"].categories_[j][0]]
            if multicat_cols:
                rows[multicat_cols[0]] = [[]]
        sub = pd.DataFrame(rows)
        sub[sk] = sid
        sub[si] = np.arange(L_gen)
        out_frames.append(sub)
    out = pd.concat(out_frames, axis=0, ignore_index=True)
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in cat_cols:
        try:
            out[c] = out[c].astype(real_df[c].dtype)
        except (TypeError, ValueError):
            pass
    try:
        out[si] = out[si].astype(real_df[si].dtype)
    except (TypeError, ValueError):
        pass
    return out[ck["df_columns"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default=str(REPO / "results/halo/mimic/baseline/checkpoint.pt"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n-seq", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-cal", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--eta", type=float, default=0.7)
    ap.add_argument("--clamp", type=float, default=4.0)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.2])
    ap.add_argument("--pcts", type=int, nargs="+", default=[1, 5, 25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--probe-cpt", action="store_true",
                    help="just sample a vanilla batch and report over-emission (cpt); pick training epochs")
    ap.add_argument("--save-synth-dir", default="",
                    help="if set, save each method's synth.csv to {dir}/{prefix}_{method}_s{seed}/synth.csv")
    ap.add_argument("--save-prefix", default="halo_calibrun")
    ap.add_argument("--out", default=str(REPO / "paper2/figures/halo_calib_mimic.json"))
    args = ap.parse_args()

    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ck = RH.load_checkpoint(args.ckpt, device=dev)
    model, layout = ck["model"], ck["layout"]
    n_ctx = ck["arch"]["n_ctx"]
    V = layout.total_vocab
    mo, nm = layout.multi_offset, layout.n_multi
    zero_bias = torch.zeros(V, device=dev)

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir)
    code_col = mc[0]

    # ---- quick over-emission probe (+ sampling throughput for sizing) ----
    if args.probe_cpt:
        tr, _te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
        trdf = df[df[sk].astype(str).isin(set(map(str, tr)))].reset_index(drop=True)
        pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col,
                             multi_token_to_idx=ck["multi_token_to_idx"], n_multi=nm)
        _set_seed(0)
        t0 = time.time()
        bits = _sample_bits(model, layout, args.n_cal, n_ctx, dev, zero_bias, args.batch)
        dt = time.time() - t0
        bags = _bits_to_bags(bits, layout)
        ph = bags.mean(axis=0)
        cpt = float(bags.sum(axis=1).mean())
        nz = int((bags.sum(axis=0) > 0).sum())
        # weighted Jaccard (== eval Prevalence_Jaccard) of realized vs real marginal
        pj = float(np.minimum(ph, pi).sum() / max(np.maximum(ph, pi).sum(), 1e-12))
        l1 = float(np.abs(ph - pi).sum())
        print(f"[probe] ckpt={args.ckpt} n={args.n_cal} batch={args.batch}  "
              f"vanilla cpt={cpt:.1f} (real {pi.sum():.1f})  over-emit={cpt/max(pi.sum(),1e-9):.2f}x  "
              f"PJ_marg={pj:.3f} fullL1={l1:.2f}  distinct={nz}/{nm}  "
              f"{args.n_cal/max(dt,1e-9):.1f} pt/s", flush=True)
        return

    # ---- real/train/test marginals (de-circularized eval) ----
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr, te = set(map(str, tr)), set(map(str, te))
    real_long = E._explode_multicat_for_ehr(df, code_col, sk, si, None)
    keep = {p: E._bottom_pct_codes(real_long, code_col, p) for p in args.pcts}
    tr_long = real_long[real_long[sk].astype(str).isin(tr)].reset_index(drop=True)
    te_long = real_long[real_long[sk].astype(str).isin(te)].reset_index(drop=True)
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    tedf = df[df[sk].astype(str).isin(te)].reset_index(drop=True)

    # pi* uses HALO's OWN multi-hot vocab ordering (saved in the ckpt) so it is
    # index-aligned with the model's code_logits / decoded bags.
    m2i = ck["multi_token_to_idx"]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col, multi_token_to_idx=m2i, n_multi=nm)
    pi_test = compute_pi_star(tedf, subject_col=sk, code_col=code_col, multi_token_to_idx=m2i, n_multi=nm)
    refs = [("", tr_long, pi), ("_test", te_long, pi_test)]
    ceiling_test_pj = float(np.minimum(pi, pi_test).sum() / max(float(np.maximum(pi, pi_test).sum()), 1e-12))

    def _bias_full(bc_codes):
        b = torch.zeros(V, device=dev)
        b[mo:mo + nm] = torch.as_tensor(bc_codes, dtype=torch.float32, device=dev)
        return b

    def strata(bits, save_path=None):
        sdf = _bits_to_long_df(bits, ck, df)
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            sdf.to_csv(save_path, index=False)
        sl = E._explode_multicat_for_ehr(sdf, code_col, sk, si, None)
        n = sl[sk].nunique()
        row = {}
        row["uniq_pt"] = float(sl.groupby(sk)[code_col].apply(frozenset).nunique()) / max(n, 1)
        row["cpt"] = len(sl) / max(n, 1)
        bags = _bits_to_bags(bits, layout).mean(0)
        for suf, ref_long, pi_star in refs:
            row[f"PJ_full{suf}"] = E.compute_prevalence_metrics(ref_long, sl, sk, code_col)["Prevalence_Jaccard"]
            for p in args.pcts:
                kc = keep[p]
                row[f"PJ_bot{int(p)}{suf}"] = E.compute_prevalence_metrics(
                    ref_long[ref_long[code_col].isin(kc)], sl[sl[code_col].isin(kc)], sk, code_col)["Prevalence_Jaccard"]
                if not suf:
                    row[f"distinct_bot{int(p)}"] = int(sl[sl[code_col].isin(kc)][code_col].nunique())
            ps = np.asarray(pi_star)
            pos = ps[ps > 0]
            if pos.size:
                thr = np.quantile(pos, 0.25)
                tail = (ps > 0) & (ps <= thr)
                row[f"tail_pi_bias{suf}"] = float(abs(bags[tail].mean() - ps[tail].mean()))
                row[f"full_pi_L1{suf}"] = float(np.abs(bags - ps).sum())
        return row

    def _spath(cell, seed):
        if args.save_synth_dir:
            return str(Path(args.save_synth_dir) / f"{cell}_s{seed}" / "synth.csv")
        return None

    # static-guidance reference pi_hat0 (unguided batch)
    _set_seed(0)
    cal0 = _sample_bits(model, layout, args.n_cal, n_ctx, dev, zero_bias, args.batch)
    pi_hat0 = _bits_to_bags(cal0, layout).mean(0)
    log_ratio = build_log_ratio(pi, pi_hat0, clamp=args.clamp)  # (nm,) tensor

    print(f"[halo-calib] {args.dataset} ckpt={args.ckpt} V={V} n_multi={nm} n={args.n_seq} "
          f"n_cal={args.n_cal} rounds={args.rounds} eta={args.eta} clamp={args.clamp} "
          f"gammas={args.gammas} seeds={args.seeds} real_cpt={pi.sum():.1f} cal_cpt={pi_hat0.sum():.1f} "
          f"test_cpt={pi_test.sum():.1f} ceiling_test_PJ={ceiling_test_pj:.4f}", flush=True)
    rows = []

    def log_row(tag, m, extra=""):
        rows.append(m)
        print(f"[halo-calib] {tag:<18} PJfull={m['PJ_full']:.4f} PJfull_te={m['PJ_full_test']:.4f} "
              f"bot25={m['PJ_bot25']:.4f} bot25_te={m['PJ_bot25_test']:.4f} d25={m['distinct_bot25']} "
              f"uniqPt={m['uniq_pt']:.2f} cpt={m['cpt']:.1f} "
              f"tailBias={m.get('tail_pi_bias', float('nan')):.2e} fullL1={m.get('full_pi_L1', float('nan')):.2f} "
              f"fullL1_te={m.get('full_pi_L1_test', float('nan')):.2f}{extra}", flush=True)

    for seed in args.seeds:
        # vanilla
        _set_seed(seed)
        t0 = time.time()
        v = strata(_sample_bits(model, layout, args.n_seq, n_ctx, dev, zero_bias, args.batch),
                   save_path=_spath(f"{args.save_prefix}_vanilla", seed))
        v.update({"cell": f"{args.save_prefix}_vanilla", "kind": "vanilla", "seed": seed, "sec": round(time.time() - t0, 1)})
        log_row("vanilla", v, f" ({v['sec']:.0f}s)")

        # static guidance
        for gamma in args.gammas:
            bias = _bias_full(float(gamma) * log_ratio)
            _set_seed(seed)
            t0 = time.time()
            g = strata(_sample_bits(model, layout, args.n_seq, n_ctx, dev, bias, args.batch),
                       save_path=_spath(f"{args.save_prefix}_static_g{gamma}", seed))
            g.update({"cell": f"{args.save_prefix}_static_g{gamma}", "kind": "static", "gamma": gamma,
                      "seed": seed, "sec": round(time.time() - t0, 1)})
            log_row(f"static-g{gamma}", g, f" ({g['sec']:.0f}s)")

        # calibrated guidance — IDENTICAL controller as MDLM (run_rm_calibration)
        t0 = time.time()
        cal_seed = 1000 + seed

        def measure_pi_hat(bc, k):
            bias = _bias_full(bc)
            torch.manual_seed(int(cal_seed) + k)
            bits = _sample_bits(model, layout, args.n_cal, n_ctx, dev, bias, args.batch)
            return torch.as_tensor(_bits_to_bags(bits, layout).mean(0), device=dev)

        bc_cal, trace = run_rm_calibration(
            measure_pi_hat, pi, n_codes=nm, n_rounds=args.rounds, eta=args.eta,
            clamp=args.clamp, pi_floor=0.5 / max(args.n_cal, 1), device=dev,
        )
        for d in trace:
            print(f"[halo-calib]   round {d['round']}: tail_bias_mean={d['tail_bias_mean']:.2e} "
                  f"full_L1={d['full_L1']:.2f} bias|.|={d['bias_abs_mean']:.2f}", flush=True)
        _set_seed(seed)
        c = strata(_sample_bits(model, layout, args.n_seq, n_ctx, dev, _bias_full(bc_cal), args.batch),
                   save_path=_spath(f"{args.save_prefix}_calibrated", seed))
        c.update({"cell": f"{args.save_prefix}_calibrated", "kind": "calibrated", "seed": seed,
                  "trace": trace, "sec": round(time.time() - t0, 1)})
        log_row("calibrated", c, f" ({c['sec']:.0f}s, {args.rounds} rounds)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(vv) for k, vv in vars(args).items()}
                   | {"V": V, "n_multi": nm, "ceiling_test_pj": ceiling_test_pj}, "rows": rows},
                  f, indent=2, default=str)

    print(f"\n[halo-calib] ===== mean over seeds (ceiling_test_PJ={ceiling_test_pj:.4f}) =====", flush=True)
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    for cc_ in cells:
        sub = [r for r in rows if r["cell"] == cc_]
        pf = np.array([r["PJ_full"] for r in sub])
        pft = np.array([r["PJ_full_test"] for r in sub])
        up = np.mean([r["uniq_pt"] for r in sub])
        cptm = np.mean([r["cpt"] for r in sub])
        print(f"  {cc_:<26} PJfull={pf.mean():.4f} PJfull_te={pft.mean():.4f}  uniqPt={up:.2f} cpt={cptm:.1f}", flush=True)
    print(f"\n[halo-calib] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
