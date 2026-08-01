"""Calibration diagnostic for the seqsyntab factorized multi-hot (ICD) head.

Why this exists
---------------
The factorized head is an independent-Bernoulli model over V codes. Whether it
is a usable generator depends entirely on whether its per-code probabilities are
CALIBRATED, and that is a property of the *training objective*, not of the
decoding rule:

  * ``multihot_decode="threshold"`` (sigmoid > 0.5) is the MAP decode. At
    MIMIC-3's per-code positive rate of 0.0018 the MAP of a calibrated
    independent-Bernoulli head is the EMPTY SET, which is why the published
    focal variants emit 0.0-0.33 codes/visit and 72-100% empty visits. That is
    a property of the decode rule and says nothing about the head.
  * ``multihot_decode="bernoulli"`` is the only decode that is faithful to the
    head's own generative semantics AND injects no external statistic. It emits
    the right number of codes **iff** ``sum_v p_v`` matches the true codes per
    visit. So ``sum_v p_v`` is the single number that decides whether the
    baseline is competent on its own terms.
  * ``multihot_decode="topk_matched"`` rescues an uncalibrated head by handing
    it the training per-visit code-count distribution at sampling time. It works,
    but it is a real data statistic injected into the baseline, so it cannot be
    the only fix on offer.

This script measures the head's calibration directly so the choice above can be
argued from numbers instead of assertion. It reports, for a trained checkpoint:

  1. **Expected-count calibration** — ``sum_v p_v`` per visit vs the true code
     count. ``expected_count_ratio`` is the headline: 1.0 means plain Bernoulli
     decoding emits the right number of codes; the published focal head is
     expected to be ~17x.
  2. **Reliability / ECE** — bin the per-cell predicted probability, compare the
     bin mean to the empirical positive frequency in that bin. Reported with
     standard equal-width bins and with log-spaced bins (equal-width bins are
     nearly useless at a 0.0018 base rate, where every cell lands in bin 0).
  3. **What each decode rule actually yields** — codes/visit and empty-visit
     fraction for ``threshold`` / ``bernoulli`` / ``topk_matched``, computed on
     the same logits so the three are directly comparable.
  4. **Best-fit global bias** — the single scalar ``b`` that makes
     ``sum_v sigmoid(z_v + b)`` match the true mean code count, plus the
     post-correction ECE. This is the "globally-calibrated Bernoulli" control:
     if a focal head could be fixed by one number, this is that number, and the
     residual ECE / prevalence correlation says how much is left broken.

Two passes are run. The RECONSTRUCTION pass (real visit -> encoder -> decoder)
is the only one with paired ground truth, so reliability, ECE and the bias fit
come from it. The GENERATIVE pass (diffusion prior -> decoder) is the operating
regime the published numbers come from, so the decode-rule yields and the
per-code prevalence correlation come from it.

For a ``bce_posweight`` checkpoint the stored ``multihot_logit_offset`` is
subtracted before anything is measured (that is the head's definition), and the
raw/uncorrected numbers are reported alongside under ``*_raw``.

Usage
-----
    python paper1/tools/head_calibration.py \
        --checkpoint results/seqsyntab/mimic/no_fft/checkpoint.pt \
        --dataset mimic --out results/eval/head_calibration_no_fft.json

Read-only w.r.t. the checkpoint. GPU-optional (``--device cpu`` works, slower).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import run_seqsyntab as ss  # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset  # noqa: E402


# ---------------------------------------------------------------------------
# Checkpoint loading — mirrors run_seqsyntab.run()'s load_checkpoint branch.
# ---------------------------------------------------------------------------

def load_head(checkpoint_path, device):
    """Rebuild (vae, diffusion) from a checkpoint written by `_save_checkpoint`.

    Same reconstruction the ``fix_no_fft_redecode`` variant performs via
    ``load_checkpoint=True`` / ``checkpoint_path=...``, lifted out so a
    diagnostic can use it without going through run()'s sampling path.
    """
    ckpt = ss._load_checkpoint(checkpoint_path, device)
    ba = ckpt["build_args"]
    n_multi_cats = ckpt["n_multi_cats"]
    num_multihot_layers = ba["num_layers"] if ckpt["len_multihot_features"] > 0 else 0

    model = ss._ModelVAE(
        d_numerical=ckpt["d_numerical"],
        categories=ckpt["categories"],
        num_layers=ba["num_layers"],
        d_token=ba["d_token"],
        max_len=ckpt["max_seq_len"],
        d_model=ba["d_model"],
        d_embed=ba["d_embed"],
        n_head=ba["n_head"],
        seq_latent=ba["seq_latent"],
        use_fft=ba["use_fft"],
        no_col_encoder=ba["no_col_encoder"],
        num_multihot_layers=num_multihot_layers,
        n_multi_cats=n_multi_cats,
        multihot_hidden=ba["multihot_hidden"],
        ar_multihot_head=bool(ba.get("ar_multihot_head", False)),
        ar_max_codes_per_visit=int(ba.get("ar_max_codes_per_visit", 32)),
    ).to(device)
    res = model.load_state_dict(ckpt["vae_state"], strict=False)
    if res.missing_keys:
        print(f"  [ckpt] missing keys: {len(res.missing_keys)}")
    model.eval()

    T_lat, D_lat = ckpt["T_lat"], ckpt["D_lat"]
    if T_lat == 1:
        denoise = ss._MLPDiffusion(d_in=D_lat, dim_t=ba["dim_t"], sequential_latents=True)
    else:
        denoise = ss._DiTContainer(
            d_in=D_lat, d_model=ba["diff_d_model"], nhead=ba["diff_n_head"],
            num_layers=ba["diff_num_layers"], max_len=T_lat,
        )
    precond = (
        ss._Precond(denoise) if ckpt["diff_method"] == "edm" else ss._FMWrapper(denoise)
    ).to(device)
    precond.load_state_dict(ckpt["diff_state"])
    precond.eval()
    return ckpt, model, precond


# ---------------------------------------------------------------------------
# Streaming calibration accumulator
# ---------------------------------------------------------------------------

# Log-spaced probability bins. Equal-width bins are the textbook choice but are
# blind here: at a 0.0018 base rate essentially every cell falls in [0, 1/15).
_LOG_EDGES = np.concatenate([[0.0], np.logspace(-6, 0, 25)])
_EQW_EDGES = np.linspace(0.0, 1.0, 16)


class _Reliability:
    """Streaming (count, sum_p, sum_y) per probability bin."""

    def __init__(self, edges):
        self.edges = np.asarray(edges, dtype=np.float64)
        n = len(self.edges) - 1
        self.count = np.zeros(n, dtype=np.float64)
        self.sum_p = np.zeros(n, dtype=np.float64)
        self.sum_y = np.zeros(n, dtype=np.float64)

    def update(self, p: torch.Tensor, y: torch.Tensor) -> None:
        """p, y: flat float tensors on any device."""
        edges = torch.as_tensor(self.edges[1:-1], device=p.device, dtype=p.dtype)
        b = torch.bucketize(p, edges)
        n = len(self.count)
        self.count += torch.bincount(b, minlength=n).double().cpu().numpy()
        self.sum_p += torch.bincount(b, weights=p.double(), minlength=n).cpu().numpy()
        self.sum_y += torch.bincount(b, weights=y.double(), minlength=n).cpu().numpy()

    def summary(self):
        tot = self.count.sum()
        rows, ece = [], 0.0
        for i in range(len(self.count)):
            c = self.count[i]
            if c <= 0:
                continue
            mp, fy = self.sum_p[i] / c, self.sum_y[i] / c
            ece += (c / tot) * abs(mp - fy)
            rows.append({
                "lo": float(self.edges[i]), "hi": float(self.edges[i + 1]),
                "n_cells": int(c), "mean_pred": float(mp), "emp_freq": float(fy),
                "n_pos": int(round(self.sum_y[i])),
            })
        return {"ece": float(ece), "n_cells": int(tot), "bins": rows}


def _pearson(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _summ(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"mean": float("nan"), "median": float("nan"),
                "p10": float("nan"), "p90": float("nan"), "n": 0}
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
            "n": int(x.size)}


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------

def reconstruction_pass(model, X_num, X_cat, X_multi, lens, n_codes, dev,
                        batch_size, logit_offset, count_pool, bias_fit_cells,
                        seed=0):
    """Teacher-forced pass: real visits -> encoder -> decoder -> multi-hot logits.

    The only pass with paired ground truth, so reliability / ECE / the global
    bias fit all come from here.
    """
    torch.manual_seed(seed)
    rel_log, rel_eqw = _Reliability(_LOG_EDGES), _Reliability(_EQW_EDGES)
    rel_log_raw = _Reliability(_LOG_EDGES)

    exp_count, true_count = [], []
    bern_count, thr_count, topk_count = [], [], []
    sum_p_code = np.zeros(n_codes, dtype=np.float64)
    n_pos_code = np.zeros(n_codes, dtype=np.float64)
    n_cells = 0
    cached_logits = []          # for the global-bias fit
    cached_targets = []
    cached_cells = 0

    N, L = X_multi.shape[0], X_multi.shape[1]
    lens_t = torch.as_tensor(lens, dtype=torch.long)
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            bn = X_num[s:e].to(dev)
            bc = X_cat[s:e].to(dev)
            bm = X_multi[s:e].to(dev)
            real = (torch.arange(L, device=dev).unsqueeze(0)
                    < lens_t[s:e].to(dev).unsqueeze(1))          # (b, L)

            mu = model.encode(bn if bn.shape[-1] > 0 else None, bc,
                              bm if bm.shape[-1] > 0 else None, mu_only=True)
            _, recon_cat = model.decode(mu)
            logits = recon_cat[-1]                                # (b, L, V)
            if logit_offset is not None:
                logits_raw = logits
                logits = logits - logit_offset.to(logits.device, logits.dtype)
            else:
                logits_raw = logits

            # dense de-duplicated target, identical to _compute_vae_loss
            valid = (bm != -1).float()
            target = torch.zeros_like(logits)
            target.scatter_add_(-1, bm.clamp(min=0), valid)
            target.clamp_(max=1.0)

            lg, tg = logits[real], target[real]                   # (n_cells, V)
            lg_raw = logits_raw[real]
            p = torch.sigmoid(lg)
            n_cells += int(lg.shape[0])

            rel_log.update(p.reshape(-1), tg.reshape(-1))
            rel_eqw.update(p.reshape(-1), tg.reshape(-1))
            if logit_offset is not None:
                rel_log_raw.update(torch.sigmoid(lg_raw).reshape(-1), tg.reshape(-1))

            exp_count.append(p.sum(-1).cpu().numpy())
            true_count.append(tg.sum(-1).cpu().numpy())
            sum_p_code += p.sum(0).double().cpu().numpy()
            n_pos_code += tg.sum(0).double().cpu().numpy()

            lg3 = lg.unsqueeze(0)                                 # (1, n_cells, V)
            bern_count.append(
                ss._decode_multihot(lg3, "bernoulli").sum(-1).flatten().cpu().numpy())
            thr_count.append(
                ss._decode_multihot(lg3, "threshold").sum(-1).flatten().cpu().numpy())
            if count_pool is not None:
                topk_count.append(ss._decode_multihot(
                    lg3, "topk_matched", count_pool=count_pool,
                    temperature=0.35).sum(-1).flatten().cpu().numpy())

            if cached_cells < bias_fit_cells:
                take = min(bias_fit_cells - cached_cells, int(lg.shape[0]))
                cached_logits.append(lg[:take].detach().float().cpu())
                cached_targets.append(tg[:take].detach().float().cpu())
                cached_cells += take
            del logits, target, p, lg, tg

    exp_count = np.concatenate(exp_count) if exp_count else np.array([])
    true_count = np.concatenate(true_count) if true_count else np.array([])
    out = {
        "n_visits": int(exp_count.size),
        "n_cells": n_cells,
        "n_codes": int(n_codes),
        "true_codes_per_visit": _summ(true_count),
        "expected_codes_per_visit": _summ(exp_count),
        "expected_count_ratio": (
            float(exp_count.mean() / true_count.mean()) if true_count.size
            and true_count.mean() > 0 else float("nan")),
        "reliability_log_bins": rel_log.summary(),
        "reliability_equal_width": rel_eqw.summary(),
        "decode_bernoulli_codes_per_visit": _summ(np.concatenate(bern_count)),
        "decode_bernoulli_frac_empty": float(
            (np.concatenate(bern_count) == 0).mean()) if bern_count else float("nan"),
        "decode_threshold_codes_per_visit": _summ(np.concatenate(thr_count)),
        "decode_threshold_frac_empty": float(
            (np.concatenate(thr_count) == 0).mean()) if thr_count else float("nan"),
    }
    if topk_count:
        tk = np.concatenate(topk_count)
        out["decode_topk_matched_codes_per_visit"] = _summ(tk)
        out["decode_topk_matched_frac_empty"] = float((tk == 0).mean())
    if logit_offset is not None:
        out["reliability_log_bins_raw"] = rel_log_raw.summary()

    # per-code prevalence: mean predicted probability vs empirical rate
    prev_true = n_pos_code / max(n_cells, 1)
    prev_pred = sum_p_code / max(n_cells, 1)
    out["per_code_prevalence_pearson"] = _pearson(prev_true, prev_pred)
    out["per_code_prevalence_spearman"] = _pearson(
        np.argsort(np.argsort(prev_true)), np.argsort(np.argsort(prev_pred)))
    out["per_code_pred_prob_range"] = {
        "min": float(prev_pred.min()) if n_codes else float("nan"),
        "max": float(prev_pred.max()) if n_codes else float("nan"),
    }

    # --- best-fit single global logit bias --------------------------------
    if cached_logits:
        Z = torch.cat(cached_logits)                              # (n, V)
        Y = torch.cat(cached_targets)
        target_mean = float(Y.sum(-1).mean())
        lo, hi = -20.0, 20.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            cur = float(torch.sigmoid(Z + mid).sum(-1).mean())
            if cur > target_mean:
                hi = mid
            else:
                lo = mid
        b = 0.5 * (lo + hi)
        p_b = torch.sigmoid(Z + b)
        rel_b = _Reliability(_LOG_EDGES)
        rel_b.update(p_b.reshape(-1), Y.reshape(-1))
        bern_b = (torch.rand_like(p_b) < p_b).sum(-1).numpy()
        prev_pred_b = p_b.mean(0).double().numpy()
        prev_true_b = Y.mean(0).double().numpy()
        out["global_bias_fit"] = {
            "n_cells_used": int(Z.shape[0]),
            "bias": float(b),
            "target_codes_per_visit": target_mean,
            "achieved_expected_codes_per_visit": float(
                torch.sigmoid(Z + b).sum(-1).mean()),
            "ece_log_bins_after_bias": rel_b.summary()["ece"],
            "bernoulli_codes_per_visit_after_bias": _summ(bern_b),
            "bernoulli_frac_empty_after_bias": float((bern_b == 0).mean()),
            "per_code_prevalence_pearson_after_bias": _pearson(
                prev_true_b, prev_pred_b),
        }
    return out


def generative_pass(model, precond, ckpt, n_seq, dev, batch_size, logit_offset,
                    count_pool, real_prev, seed=0):
    """Diffusion prior -> decoder. No ground truth; this is the sampling regime
    the published rows were produced in."""
    torch.manual_seed(seed)
    T_lat, D_lat = ckpt["T_lat"], ckpt["D_lat"]
    mean_dev = ckpt["mean"].to(dev)
    n_codes = ckpt["n_multi_cats"]

    exp_count, bern_count, thr_count, topk_count = [], [], [], []
    bern_pos_code = np.zeros(n_codes, dtype=np.float64)
    n_cells = 0
    remaining = n_seq
    with torch.no_grad():
        while remaining > 0:
            b = min(batch_size, remaining)
            if ckpt["diff_method"] == "edm":
                z = ss._edm_sample(precond, b, D_lat, T_lat, num_steps=50, device=dev)
            else:
                z = ss._fm_sample(precond, b, D_lat, T_lat, num_steps=50, device=dev)
            z = z * 2.0 + mean_dev.unsqueeze(0)
            _, recon_cat = model.decode(z)
            logits = recon_cat[-1]
            if logit_offset is not None:
                logits = logits - logit_offset.to(logits.device, logits.dtype)

            # same END-head length rule run() uses: first predicted END ends it
            end_pred = recon_cat[0].argmax(dim=-1).bool()          # (b, L)
            L = end_pred.shape[1]
            first_end = torch.where(
                end_pred.any(dim=1),
                end_pred.float().argmax(dim=1),
                torch.full((b,), L, device=dev, dtype=torch.long),
            ).clamp(min=1)
            real = torch.arange(L, device=dev).unsqueeze(0) < first_end.unsqueeze(1)

            lg = logits[real]
            if lg.shape[0] == 0:
                remaining -= b
                continue
            p = torch.sigmoid(lg)
            n_cells += int(lg.shape[0])
            exp_count.append(p.sum(-1).cpu().numpy())

            lg3 = lg.unsqueeze(0)
            bern = ss._decode_multihot(lg3, "bernoulli")[0]
            bern_count.append(bern.sum(-1).cpu().numpy())
            bern_pos_code += bern.sum(0).double().cpu().numpy()
            thr_count.append(
                ss._decode_multihot(lg3, "threshold").sum(-1).flatten().cpu().numpy())
            if count_pool is not None:
                topk_count.append(ss._decode_multihot(
                    lg3, "topk_matched", count_pool=count_pool,
                    temperature=0.35).sum(-1).flatten().cpu().numpy())
            remaining -= b

    out = {"n_visits": n_cells, "n_sequences": int(n_seq)}
    if exp_count:
        out["expected_codes_per_visit"] = _summ(np.concatenate(exp_count))
    for name, acc in (("bernoulli", bern_count), ("threshold", thr_count),
                      ("topk_matched", topk_count)):
        if not acc:
            continue
        v = np.concatenate(acc)
        out[f"decode_{name}_codes_per_visit"] = _summ(v)
        out[f"decode_{name}_frac_empty"] = float((v == 0).mean())
    if real_prev is not None and n_cells > 0:
        syn_prev = bern_pos_code / n_cells
        out["bernoulli_prevalence_pearson_vs_real"] = _pearson(real_prev, syn_prev)
        out["bernoulli_prevalence_spearman_vs_real"] = _pearson(
            np.argsort(np.argsort(real_prev)), np.argsort(np.argsort(syn_prev)))
    return out


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True,
                    help="Path to a checkpoint.pt written by run_seqsyntab.")
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--split", default="train", choices=["train", "test", "all"],
                    help="Which patient split to evaluate the head on. The "
                         "checkpoint was fit on 'train'.")
    ap.add_argument("--n-real", type=int, default=4000,
                    help="Sequences for the reconstruction pass (0 = skip).")
    ap.add_argument("--n-gen", type=int, default=2000,
                    help="Sequences for the generative pass (0 = skip).")
    ap.add_argument("--bias-fit-cells", type=int, default=512,
                    help="Visits cached for the global-bias fit.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-debias", action="store_true",
                    help="Ignore a bce_posweight checkpoint's stored logit "
                         "offset (reports the raw, tilted head).")
    ap.add_argument("--out", default=None, help="JSON output path.")
    args = ap.parse_args(argv)

    dev = ss._resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[load] {args.checkpoint}  device={dev}")
    ckpt, model, precond = load_head(args.checkpoint, dev)
    n_codes = ckpt["n_multi_cats"]
    if n_codes <= 0:
        raise SystemExit("checkpoint has no multi-hot head — nothing to calibrate")
    if bool(ckpt["build_args"].get("ar_multihot_head", False)):
        raise SystemExit("checkpoint uses the AR multi-hot head, which has no "
                         "per-code sigmoid to calibrate")

    mh_loss = ckpt.get("multihot_loss", "focal")
    offset = ckpt.get("multihot_logit_offset")
    if offset is not None and not args.no_debias:
        offset = offset.to(dev)
    else:
        offset = None
    print(f"[head] multihot_loss={mh_loss!r}  V={n_codes}  "
          f"logit_offset={'none' if offset is None else f'mean {float(offset.float().mean()):.3f}'}")

    # --- data -------------------------------------------------------------
    df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx = load_dataset(
        args.dataset, args.data_dir)
    if args.split != "all":
        train_ids, test_ids = ehr_patient_split(args.dataset, df, seq_key, None)
        keep = set(train_ids if args.split == "train" else test_ids)
        df = df[df[seq_key].astype(str).isin(keep)].reset_index(drop=True)
    print(f"[data] split={args.split}  rows={len(df)}  patients={df[seq_key].nunique()}")

    token_to_idx = ckpt["multi_token_to_idx"]
    count_pool = ss._visit_code_count_pool(df, multicat_cols, token_to_idx)

    # Real per-code visit-level prevalence, for the generative pass.
    real_prev = np.zeros(n_codes, dtype=np.float64)
    n_real_visits = 0
    for cell in df[multicat_cols[0]]:
        if cell is None:
            continue
        n_real_visits += 1
        for v in {c for c in cell if c in token_to_idx}:
            real_prev[token_to_idx[v]] += 1
    real_prev /= max(n_real_visits, 1)

    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset": args.dataset,
        "split": args.split,
        "multihot_loss": mh_loss,
        "multihot_pos_weight_scheme": ckpt.get("multihot_pos_weight_scheme"),
        "multihot_pos_weight_stats": ckpt.get("multihot_pos_weight_stats"),
        "logit_offset_applied": offset is not None,
        "logit_offset_mean": (None if offset is None
                              else float(offset.float().mean())),
        "n_codes": int(n_codes),
        "real_mean_codes_per_visit": float(real_prev.sum()),
        "real_per_code_positive_rate": float(real_prev.sum() / n_codes),
        "real_n_visits": int(n_real_visits),
    }

    if args.n_real > 0:
        temporal, _, _ = ss._split_sequences(
            df, num_cols, cat_cols, seq_key, seq_idx, multicat_cols)
        rng = np.random.default_rng(args.seed)
        pick = rng.permutation(len(temporal))[: args.n_real]
        temporal = [temporal[i] for i in pick]
        X_num, X_cat, X_multi, lens = ss._build_padded_tensors(
            temporal, num_cols, cat_cols, ckpt["num_transformer"],
            ckpt["cat_transformer"], ckpt["max_seq_len"],
            multicat_cols=multicat_cols, multi_token_to_idx=token_to_idx,
            f_multi=ckpt["f_multi"],
        )
        print(f"[recon] {len(temporal)} sequences -> {int(sum(lens))} visits")
        result["reconstruction"] = reconstruction_pass(
            model, X_num, X_cat, X_multi, lens, n_codes, dev, args.batch_size,
            offset, count_pool, args.bias_fit_cells, seed=args.seed)

    if args.n_gen > 0:
        print(f"[gen] sampling {args.n_gen} sequences")
        result["generative"] = generative_pass(
            model, precond, ckpt, args.n_gen, dev, args.batch_size, offset,
            count_pool, real_prev, seed=args.seed)

    print_summary(result)

    out_path = args.out
    if out_path is None:
        out_path = str(REPO / "results" / "eval" /
                       f"head_calibration_{Path(args.checkpoint).parent.name}.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n[write] {out_path}")
    return result


def print_summary(r):
    W = 78
    print("\n" + "=" * W)
    print(f"HEAD CALIBRATION  —  multihot_loss={r['multihot_loss']}  "
          f"V={r['n_codes']}  debias={'yes' if r['logit_offset_applied'] else 'no'}")
    print("=" * W)
    print(f"real codes/visit           {r['real_mean_codes_per_visit']:.3f}")
    print(f"real per-code positive rate {r['real_per_code_positive_rate']:.6f}")

    rec = r.get("reconstruction")
    if rec:
        print(f"\n-- RECONSTRUCTION (teacher-forced, {rec['n_visits']} visits, "
              f"{rec['n_cells'] * rec['n_codes'] / 1e6:.1f}M cells) --")
        print(f"  true codes/visit          {rec['true_codes_per_visit']['mean']:.3f}")
        print(f"  E[count] = sum_v p_v      {rec['expected_codes_per_visit']['mean']:.3f}"
              f"   (median {rec['expected_codes_per_visit']['median']:.3f})")
        print(f"  >> expected-count ratio   {rec['expected_count_ratio']:.3f}x"
              "   (1.0 = plain Bernoulli emits the right count)")
        print(f"  ECE  (log bins)           {rec['reliability_log_bins']['ece']:.6f}")
        print(f"  ECE  (15 equal-width)     {rec['reliability_equal_width']['ece']:.6f}")
        pr = rec["per_code_pred_prob_range"]
        print(f"  mean pred prob range      [{pr['min']:.5f}, {pr['max']:.5f}]")
        print(f"  per-code prevalence r     {rec['per_code_prevalence_pearson']:.4f}"
              f"   (spearman {rec['per_code_prevalence_spearman']:.4f})")
        print("  decode rule            codes/visit    frac empty")
        for name in ("threshold", "bernoulli", "topk_matched"):
            k = f"decode_{name}_codes_per_visit"
            if k in rec:
                print(f"    {name:<18} {rec[k]['mean']:>10.3f}    "
                      f"{rec[f'decode_{name}_frac_empty']:>8.4f}")
        gb = rec.get("global_bias_fit")
        if gb:
            print(f"  -- single global bias control (b = {gb['bias']:+.4f}) --")
            print(f"     E[count] after bias    {gb['achieved_expected_codes_per_visit']:.3f}"
                  f"  (target {gb['target_codes_per_visit']:.3f})")
            print(f"     ECE after bias         {gb['ece_log_bins_after_bias']:.6f}")
            print(f"     bernoulli codes/visit  "
                  f"{gb['bernoulli_codes_per_visit_after_bias']['mean']:.3f}"
                  f"  frac empty {gb['bernoulli_frac_empty_after_bias']:.4f}")
            print(f"     per-code prevalence r  "
                  f"{gb['per_code_prevalence_pearson_after_bias']:.4f}")
        rl = rec["reliability_log_bins"]
        print("  reliability (log bins, non-empty):")
        print(f"    {'bin':<22}{'n_cells':>12}{'mean_pred':>12}{'emp_freq':>12}{'ratio':>9}")
        for b in rl["bins"]:
            ratio = (b["mean_pred"] / b["emp_freq"]) if b["emp_freq"] > 0 else float("inf")
            print(f"    [{b['lo']:.2e},{b['hi']:.2e}]{b['n_cells']:>12d}"
                  f"{b['mean_pred']:>12.5f}{b['emp_freq']:>12.5f}{ratio:>9.2f}")

    gen = r.get("generative")
    if gen:
        print(f"\n-- GENERATIVE (diffusion prior, {gen['n_visits']} visits) --")
        if "expected_codes_per_visit" in gen:
            print(f"  E[count] = sum_v p_v      "
                  f"{gen['expected_codes_per_visit']['mean']:.3f}")
        print("  decode rule            codes/visit    frac empty")
        for name in ("threshold", "bernoulli", "topk_matched"):
            k = f"decode_{name}_codes_per_visit"
            if k in gen:
                print(f"    {name:<18} {gen[k]['mean']:>10.3f}    "
                      f"{gen[f'decode_{name}_frac_empty']:>8.4f}")
        if "bernoulli_prevalence_pearson_vs_real" in gen:
            print(f"  bernoulli prevalence r vs real  "
                  f"{gen['bernoulli_prevalence_pearson_vs_real']:.4f}"
                  f"  (spearman {gen['bernoulli_prevalence_spearman_vs_real']:.4f})")
    print("=" * W)


if __name__ == "__main__":
    main()
