"""plan4 W7 — train a (modestly-trained, over-emitting) HALO on an EHR dataset
and save a checkpoint for the inference-time calibrated-guidance adapter
(paper2/figures/halo_calib.py).

HALO is the 2nd real EHR generator (autoregressive bit-vector transformer) that
turns "general in-domain" from asserted to shown: its per-visit per-code SIGMOID
head (run_halo.py `_HALOModel`, code_logits -> sigmoid) is the ideal hook — the
controller injects a per-code logit bias directly into code_logits, pre-sigmoid.
A *modestly*-trained HALO is IDEAL: under-training leaves the sigmoid head near
0.5 on the rare tail, so it grossly over-emits — exactly the pathology calibrated
guidance fixes (cf. MDLM over-emits 4-16x).

We train on the TRAIN split only (same patient-level `ehr_patient_split` the rest
of the project + src/eval.py use), so the held-out TEST patients are reserved for
the de-circularized PJ_test / privacy eval. `n_sequences` is forced small here —
this script only needs the trained weights, not a synth.csv (halo_calib.py does
the real sampling under the calibrated bias).

Usage:
  conda run -n longehr python paper2/figures/train_halo.py --gpu 3 \
      --dataset mimic --iter 18 --batch-size 32 \
      --out results/halo/mimic/baseline/checkpoint.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import run_halo as H  # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--iter", type=int, default=18, help="training epochs (modest = over-emitting = ideal)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint-epochs", type=int, nargs="*", default=None,
                    help="also snapshot <stem>_ep{N}.pt at these epochs (pick the over-emitting milestone)")
    ap.add_argument("--out", default=str(REPO / "results/halo/mimic/baseline/checkpoint.pt"))
    args = ap.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda"

    df, nc, cc, mc, sk, si = load_dataset(args.dataset, args.data_dir)
    # Train on the train split only — hold out the eval patients (matches
    # run_benchmark.main's EHR handling + src/eval.py's ehr_patient_split).
    tr, _te = ehr_patient_split(args.dataset, df, sk, data_dir=args.data_dir)
    trdf = df[df[sk].astype(str).isin(set(map(str, tr)))].reset_index(drop=True)
    print(f"[train_halo] {args.dataset}: {trdf[sk].nunique()} train patients "
          f"({len(df[sk].unique()) - trdf[sk].nunique()} held out), {len(trdf)} visits  "
          f"num={nc} cat={cc} multi={mc} iter={args.iter} bs={args.batch_size}", flush=True)

    t0 = time.time()
    # n_sequences forced to one batch: we only want the weights. halo_calib.py
    # re-samples under the calibrated bias from the saved checkpoint.
    H.run(
        trdf, nc, cc, sk, si, multicat_cols=mc or None,
        n_iter=args.iter, batch_size=args.batch_size,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, lr=args.lr,
        n_sequences=args.batch_size, device=device, random_state=args.seed,
        save_checkpoint=True, checkpoint_path=args.out,
        checkpoint_epochs=args.checkpoint_epochs,
    )
    print(f"[train_halo] done in {(time.time()-t0)/60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
