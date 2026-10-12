"""plan5 — RLTF (Lin et al. 2025) baseline: a TRAINING-TIME competitor to
calibrated guidance on the HALO backbone.

RLTF fine-tunes an autoregressive EHR generator with DPO on preference pairs
that add/delete a rare target code, to raise P(code | context) for the
under-emitted tail. Lin et al. train one checkpoint PER target code on the
per-code *conditional*. We adapt it to OUR objective so the comparison is
apples-to-apples on the population marginal: a SINGLE DPO-Positive fine-tune over
the whole under-emitted rare set, then scored on the identical PJ_test / phi /
disc harness as vanilla/static/calibrated/thinned (synth.csv saved to the
canonical cell dir, scored by src/eval.py + cooccur_eval.py).

This is the boost-direction-only, retrain-based baseline; calibrated guidance is
training-free and two-sided. Expectation (validated by --smoke): RLTF lifts the
under-emitted codes it targets but, being boost-only + a fine-tune, moves the full
marginal less than the controller and trades against the joint via DPO's
documented mode-shrinkage (rafailov2023dpo). We give it a fair shot (real DPO-P
objective, prompt-masked conditional log-lik, target = the actual under-emitted
set) so it is the strongest training-time baseline the recipe admits, not a
strawman.

DPO-Positive objective (Pal et al. 2024; lambda term keeps logpi(chosen) up):
  L = -E log sigma( beta[(logpi_t(C|P)-logpi_ref(C|P)) - (logpi_t(R|P)-logpi_ref(R|P))] )
      + lambda * max(0, logpi_ref(C|P) - logpi_t(C|P))
HALO sequence log-lik = masked sum of per-code Bernoulli log-probs over the
*continuation* visit slots only (prompt slots are conditioning context); the
prompt split is placed BEFORE the first visit holding the perturbed code so no
target info leaks into P (Lin et al. construction).

Usage:
  conda run -n longehr python paper2/figures/dpo_baseline.py --gpu 1 \
      --ckpt results/halo/mimic/baseline/checkpoint_ep4.pt --smoke
  # full cell (saves synth.csv for the eval harness):
  conda run -n longehr python paper2/figures/dpo_baseline.py --gpu 1 \
      --ckpt results/halo/mimic/baseline/checkpoint_ep4.pt \
      --seeds 0 --n-seq 6000 --save-synth-dir results/halo/mimic \
      --save-prefix halo_calibrun
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper2" / "code"))
sys.path.insert(0, str(REPO / "paper2" / "figures"))

import run_halo as RH  # noqa: E402
import eval as E  # noqa: E402
from _pearson_potential import compute_pi_star  # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset  # noqa: E402
# reuse the SAME bag/decode/sample helpers the calibrated-guidance grid uses, so
# the RLTF cell is scored byte-identically to every other HALO cell.
from halo_calib import _sample_bits, _bits_to_bags, _bits_to_long_df  # noqa: E402


def _set_seed(s):
    torch.manual_seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------------------
# Build train-split bit-vector sequences aligned to the checkpoint's vocab.
# Reuse run_halo's splitter/sparse builder; refit num/cat preprocessors on the
# train split (deterministic quantile bins) but take the ICD multi-hot mapping
# from the ckpt so the multi-hot block is index-aligned with the model logits.
# ---------------------------------------------------------------------------

def _build_train_sequences(trdf, nc, cc, mc, sk, si, ck, n_ctx):
    temporal, _hz, _keys = RH._split_sequences(trdf, nc, cc, sk, si, mc)
    num_disc, cat_tr, _nb, _cs, _bc = RH._fit_preprocessors(trdf, nc, cc, K_bins=20)
    sparse_bits, _mask, lens = RH._build_sparse_bits(
        temporal, nc, cc, mc, num_disc, cat_tr,
        ck["multi_token_to_idx"], ck["layout"], n_ctx,
    )
    return sparse_bits, lens


def _densify(sparse_bits, idxs, n_ctx, V, dev):
    """(slots,vocab) -> dense (B, n_ctx, V) float bit tensor on dev."""
    B = len(idxs)
    X = torch.zeros((B, n_ctx, V), dtype=torch.float32)
    for b, i in enumerate(idxs):
        slots, vocab = sparse_bits[i]
        if slots.size:
            X[b, torch.from_numpy(slots).long(), torch.from_numpy(vocab).long()] = 1.0
    return X.to(dev)


def _icd_visits_present(sparse_bits, i, mo, nm):
    """Return {code_idx: sorted list of visit slots holding it} for seq i."""
    slots, vocab = sparse_bits[i]
    present = {}
    sel = (vocab >= mo) & (vocab < mo + nm)
    for s, v in zip(slots[sel].tolist(), vocab[sel].tolist()):
        present.setdefault(v - mo, []).append(s)
    return present


def seq_logp(model, X, cont_mask):
    """HALO conditional log-lik logpi(continuation | prompt), per sequence.

    X: (B,n_ctx,V) input visits == labels; cont_mask: (B,n_ctx-1) over OUTPUT
    positions o (predicting input slot o+1). Uses logsigmoid for stability."""
    h = model.transformer(X)
    code_logits = model.ehr_head(h, X)             # (B, n_ctx-1, V)
    lab = X[:, 1:, :]                               # shift labels
    logp = F.logsigmoid(code_logits) * lab + F.logsigmoid(-code_logits) * (1.0 - lab)
    logp = logp.sum(dim=2)                          # (B, n_ctx-1) over vocab
    return (logp * cont_mask).sum(dim=1)            # (B,)


# ---------------------------------------------------------------------------
# Preference-pair construction (Lin et al.): chosen = real continuation;
# rejected = continuation with the target code deleted (if present) or inserted
# (if absent). Split point j placed before the (first) target visit.
# ---------------------------------------------------------------------------

def _make_pairs(rng, sparse_bits, lens, present_targets, target_arr, n_pairs):
    """Yield pair specs (seq_idx, mode, code, j, ins_slot). mode in {del,ins}.
    Balanced ~50/50 across sequences that do / don't already hold a target."""
    have = [i for i in range(len(lens)) if present_targets[i]]
    lack = [i for i in range(len(lens)) if not present_targets[i] and lens[i] >= 1]
    specs = []
    for _ in range(n_pairs):
        use_del = (len(have) > 0) and (len(lack) == 0 or rng.random() < 0.5)
        if use_del:
            i = have[rng.integers(len(have))]
            codes = list(present_targets[i].keys())
            c = codes[rng.integers(len(codes))]
            first_visit = min(present_targets[i][c])
            j = int(rng.integers(0, first_visit))      # in [0, first_visit-1]
            specs.append((i, "del", c, j, -1))
        else:
            if not lack:
                continue
            i = lack[rng.integers(len(lack))]
            c = int(target_arr[rng.integers(len(target_arr))])
            if c in present_targets[i]:
                continue
            L = lens[i]
            s = int(rng.integers(1, L + 1))            # visit slot in [1, L]
            j = int(rng.integers(0, s))                # in [0, s-1]
            specs.append((i, "ins", c, j, s))
    return specs


def _build_pair_batch(specs, sparse_bits, lens, n_ctx, V, mo, dev):
    """Densify chosen/rejected + continuation mask for a list of pair specs."""
    idxs = [s[0] for s in specs]
    chosen = _densify(sparse_bits, idxs, n_ctx, V, dev)
    rejected = chosen.clone()
    cont = torch.zeros((len(specs), n_ctx - 1), device=dev)
    for b, (i, mode, c, j, s) in enumerate(specs):
        L = int(lens[i])  # number of visits (slots 1..L); END_VISIT OR'd onto slot L
        # continuation output positions o in [j, L-1]  (input slots j+1..L)
        cont[b, j:L] = 1.0
        col = mo + c
        if mode == "del":
            rejected[b, :, col] = 0.0                  # remove target from all visits
        else:
            rejected[b, s, col] = 1.0                  # insert target at visit s
    return chosen, rejected, cont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--ckpt", default=str(REPO / "results/halo/mimic/baseline/checkpoint_ep4.pt"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n-seq", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)          # sampling batch (HALO shared-first; fixed at 8 like the grid)
    ap.add_argument("--n-cal", type=int, default=2000)       # vanilla batch to estimate pi_hat0 / target set
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--pcts", type=int, nargs="+", default=[1, 5, 25])
    # DPO knobs
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.1)        # DPO-Positive regularizer
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--pair-batch", type=int, default=16)
    ap.add_argument("--margin", type=float, default=0.0)     # target codes: pi* > pi_hat0 + margin
    ap.add_argument("--max-train-seqs", type=int, default=0) # 0 = all train seqs
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-synth-dir", default="")
    ap.add_argument("--save-prefix", default="halo_calibrun")
    ap.add_argument("--save-ckpt", default="",
                    help="if set (single seed), persist the DPO-tuned HALO via save_halo_checkpoint "
                         "so the training-free controller (halo_calib.py) can run ON TOP of it "
                         "(DPO-then-calibrate composition).")
    ap.add_argument("--out", default=str(REPO / "paper2/figures/dpo_baseline_mimic.json"))
    args = ap.parse_args()

    if args.smoke:
        args.steps = min(args.steps, 400)
        args.n_seq = min(args.n_seq, 2000)
        args.seeds = args.seeds[:1]

    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ck = RH.load_checkpoint(args.ckpt, device=dev)
    layout = ck["layout"]
    n_ctx = ck["arch"]["n_ctx"]
    V = layout.total_vocab
    mo, nm = layout.multi_offset, layout.n_multi

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir)
    code_col = mc[0]
    tr, te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    tr, te = set(map(str, tr)), set(map(str, te))
    trdf = df[df[sk].astype(str).isin(tr)].reset_index(drop=True)
    tedf = df[df[sk].astype(str).isin(te)].reset_index(drop=True)
    m2i = ck["multi_token_to_idx"]
    pi = compute_pi_star(trdf, subject_col=sk, code_col=code_col, multi_token_to_idx=m2i, n_multi=nm)
    pi_test = compute_pi_star(tedf, subject_col=sk, code_col=code_col, multi_token_to_idx=m2i, n_multi=nm)
    pi = np.asarray(pi, dtype=np.float64)
    pi_test = np.asarray(pi_test, dtype=np.float64)

    # eval refs (for smoke PJ readout; the real grid eval uses src/eval.py)
    real_long = E._explode_multicat_for_ehr(df, code_col, sk, si, None)
    keep = {p: E._bottom_pct_codes(real_long, code_col, p) for p in args.pcts}
    te_long = real_long[real_long[sk].astype(str).isin(te)].reset_index(drop=True)
    ceiling_test_pj = float(np.minimum(pi, pi_test).sum() / max(np.maximum(pi, pi_test).sum(), 1e-12))

    # ---- vanilla pi_hat0 -> under-emitted target set (boost direction) -------
    model0 = ck["model"]
    _set_seed(0)
    cal0 = _sample_bits(model0, layout, args.n_cal, n_ctx, dev, torch.zeros(V, device=dev), args.batch)
    pi_hat0 = _bits_to_bags(cal0, layout).mean(0)
    floor = 0.5 / max(args.n_cal, 1)
    target_mask = (pi > pi_hat0 + args.margin) & (pi > floor)   # under-emitted, resolvable
    target_arr = np.nonzero(target_mask)[0].astype(np.int64)
    print(f"[rltf] {args.dataset} ckpt={args.ckpt} V={V} nm={nm} real_cpt={pi.sum():.1f} "
          f"van_cpt={pi_hat0.sum():.1f} under-emitted targets={len(target_arr)}/{int((pi>floor).sum())} "
          f"resolvable  beta={args.beta} lam={args.lam} lr={args.lr} steps={args.steps} "
          f"ceiling_test_PJ={ceiling_test_pj:.4f}", flush=True)
    if len(target_arr) == 0:
        raise SystemExit("no under-emitted resolvable target codes; nothing for RLTF to boost")

    # ---- train-split sequences + per-seq present-target map ------------------
    sparse_bits, lens = _build_train_sequences(trdf, nc, cc, mc, sk, si, ck, n_ctx)
    if args.max_train_seqs and len(sparse_bits) > args.max_train_seqs:
        sel = np.random.default_rng(0).choice(len(sparse_bits), args.max_train_seqs, replace=False)
        sparse_bits = [sparse_bits[i] for i in sel]
        lens = [lens[i] for i in sel]
    tset = set(target_arr.tolist())
    present_targets = []
    for i in range(len(sparse_bits)):
        allp = _icd_visits_present(sparse_bits, i, mo, nm)
        present_targets.append({c: v for c, v in allp.items() if c in tset})
    n_have = sum(1 for p in present_targets if p)
    print(f"[rltf] train seqs={len(sparse_bits)}  with>=1 target={n_have}", flush=True)

    rows = []
    for seed in args.seeds:
        _set_seed(seed)
        rng = np.random.default_rng(seed)

        # fresh policy from the vanilla ckpt; frozen reference
        policy = copy.deepcopy(model0).to(dev).train()
        ref = copy.deepcopy(model0).to(dev).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

        t0 = time.time()
        running = []
        for step in range(args.steps):
            specs = _make_pairs(rng, sparse_bits, lens, present_targets, target_arr, args.pair_batch)
            if not specs:
                continue
            chosen, rejected, cont = _build_pair_batch(specs, sparse_bits, lens, n_ctx, V, mo, dev)
            lp_c = seq_logp(policy, chosen, cont)
            lp_r = seq_logp(policy, rejected, cont)
            with torch.no_grad():
                lr_c = seq_logp(ref, chosen, cont)
                lr_r = seq_logp(ref, rejected, cont)
            # DPO-Positive (Pal et al. 2024; Lin et al. RLTF eq.): the λ·max(0, log πref(C)/πθ(C))
            # penalty sits INSIDE the sigmoid, subtracted from the preference logit, so it keeps
            # logπθ(C) from dropping below logπref(C) while the pair term separates C from R.
            penalty = args.lam * torch.clamp(lr_c - lp_c, min=0.0)        # λ·max(0, log πref(C)/πθ(C))
            logits = args.beta * ((lp_c - lr_c) - (lp_r - lr_r)) - penalty
            loss = -F.logsigmoid(logits).mean()
            dpo = loss
            dpop = penalty.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            running.append(float(loss.item()))
            if step % 100 == 0 or step == args.steps - 1:
                acc = float((logits > 0).float().mean().item())
                print(f"[rltf]   seed{seed} step {step:4d} loss={np.mean(running[-100:]):.4f} "
                      f"dpo={float(dpo):.4f} dpop={float(dpop):.4f} pref_acc={acc:.2f}", flush=True)

        # ---- (optional) persist the DPO-tuned HALO for DPO-then-calibrate ----
        if args.save_ckpt:
            RH.save_halo_checkpoint(
                args.save_ckpt, model=policy, layout=layout,
                n_ctx=n_ctx, n_embd=ck["arch"]["n_embd"], n_layer=ck["arch"]["n_layer"],
                n_head=ck["arch"]["n_head"], num_cols=ck["num_cols"], cat_cols=ck["cat_cols"],
                multicat_cols=ck["multicat_cols"], sequence_key=ck["sequence_key"],
                sequence_index=ck["sequence_index"], cat_transformer=ck["cat_transformer"],
                num_bin_centers=ck["num_bin_centers"], multi_vocab=ck["multi_vocab"],
                multi_token_to_idx=ck["multi_token_to_idx"], df_columns=ck["df_columns"],
                sample_random=ck.get("sample_random", True),
            )
            print(f"[rltf]   saved DPO-tuned HALO -> {args.save_ckpt}", flush=True)

        # ---- sample the deliverable cohort from the fine-tuned policy --------
        policy.eval()
        _set_seed(seed)
        bits = _sample_bits(policy, layout, args.n_seq, n_ctx, dev, torch.zeros(V, device=dev), args.batch)
        bags = _bits_to_bags(bits, layout)
        ph = bags.mean(0)
        cpt = float(bags.sum(1).mean())

        # smoke validation: did the targeted under-emitted codes move UP?
        tgt = target_arr
        van_t = float(pi_hat0[tgt].mean())
        new_t = float(ph[tgt].mean())
        real_t = float(pi[tgt].mean())
        pj_full = float(np.minimum(ph, pi).sum() / max(np.maximum(ph, pi).sum(), 1e-12))
        pj_full_test = float(np.minimum(ph, pi_test).sum() / max(np.maximum(ph, pi_test).sum(), 1e-12))
        van_pj_test = float(np.minimum(pi_hat0, pi_test).sum() / max(np.maximum(pi_hat0, pi_test).sum(), 1e-12))

        save_path = None
        if args.save_synth_dir:
            cell = f"{args.save_prefix}_rltf_s{seed}"
            save_path = str(Path(args.save_synth_dir) / cell / "synth.csv")
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            sdf = _bits_to_long_df(bits, ck, df)
            sdf.to_csv(save_path, index=False)
            # stamp config + status so src/eval.py / cooccur_eval.py pick it up
            src_cfg = REPO / f"results/mdlm_ehr/{args.dataset}/wk5_baseline/config.json"
            if src_cfg.exists():
                import shutil
                shutil.copyfile(src_cfg, Path(save_path).parent / "config.json")
            (Path(save_path).parent / "status.json").write_text('{"status": "success"}')

        row = {
            "seed": seed, "cell": f"{args.save_prefix}_rltf", "kind": "rltf",
            "cpt": cpt, "PJ_full": pj_full, "PJ_full_test": pj_full_test,
            "van_PJ_full_test": van_pj_test, "n_targets": int(len(tgt)),
            "target_prev_vanilla": van_t, "target_prev_rltf": new_t, "target_prev_real": real_t,
            "sec": round(time.time() - t0, 1), "save_path": save_path,
        }
        rows.append(row)
        print(f"[rltf] === seed{seed} DONE ({row['sec']:.0f}s) cpt={cpt:.1f} (real {pi.sum():.1f}) | "
              f"targeted under-emitted prev: vanilla={van_t:.4f} -> rltf={new_t:.4f} (real {real_t:.4f}) | "
              f"PJ_test {van_pj_test:.4f} -> {pj_full_test:.4f}  (ceiling {ceiling_test_pj:.4f})", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: str(v) for k, v in vars(args).items()}
                   | {"V": V, "n_multi": nm, "ceiling_test_pj": ceiling_test_pj,
                      "n_targets": int(len(target_arr))}, "rows": rows}, f, indent=2, default=str)
    print(f"\n[rltf] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
