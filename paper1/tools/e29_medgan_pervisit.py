"""E2.9 -- a published one-shot generator (medGAN) on the paper's own metric.

What
----
Trains PyHealth's port of medGAN (Choi et al., MLHC 2017: linear autoencoder
pretraining, then a BCE-GAN whose generator emits autoencoder latents and whose
decoder projects them to one sigmoid per code) on MIMIC-III at the **per-visit
unit** -- one multi-hot bag per (patient, visit) of the frozen training split,
not the reference's patient-level union bag -- for three training seeds, and
scores each seed's cohort with ``cooccur_metrics.py`` exactly as the rows in
``results/eval/paper1_iclr/e10_field_mimic.csv`` were scored (46,899 synthetic
visits, top-200 codes, the training split as reference).

Why
---
Reviewer W1 (``plan5_reviews2.md`` Part II, A1): no *published* one-shot
generator is ever scored on co-occurrence in the paper; Finding 2's K=1 end is
inferred from our own head. medGAN's head is a one-shot multi-hot head, so a
competently decoded medGAN is a published point at K=1. Three decodes per seed
are written so the decode nuisance is visible rather than assumed:

  ``per_visit_rank_s{seed}``       the paper's K=1 rule: draw ``m`` from the real
                                   train codes-per-visit distribution, then
                                   Gumbel-top-``m`` without replacement over
                                   ``log p`` (``_schedule.gumbel_top_b``).
                                   This is the row that goes on the axis.
  ``per_visit_bernoulli_s{seed}``  ``torch.bernoulli(p)``: the sigmoid multi-hot
                                   family the paper calls the Bernoulli arm.
  ``per_visit_thresh_s{seed}``     ``p >= 0.5``, the published decode. With a mean
                                   per-code rate of ~0.002 this MAP-decodes to the
                                   (near-)empty set (App. decode); kept as the
                                   documented trap, placed as ``excluded``.

medGAN is trained with PyHealth's defaults (``ae_epochs=100, gan_epochs=200,
batch_size=512, hidden 128``), the same setting ``paper2_old`` used at the
patient unit. The final weights after ``gan_epochs`` are used, as there; the
``best.pt`` the port writes is chosen on discriminator loss and is not a
generator-quality criterion. ``val_dataset`` is unused by ``MedGAN.train_model``
so all training-split visits are used for fitting and the vocabulary is the
training split's (6,519 codes).

How
---
    CUDA_VISIBLE_DEVICES=2 ~/miniconda3/envs/longehr/bin/python \\
        paper1/tools/e29_medgan_pervisit.py --seeds 0 1 2 --device cuda

Writes, under ``results/medgan_pervisit/mimic/s{seed}/``: ``ckpt.pt``,
``train_meta.json`` and ``{variant}/synth.csv`` (+ ``meta.json``) per decode;
appends nine ``model == medgan`` rows to ``e10_field_mimic.csv`` (backing the
file up once to ``.bak_pre_e29``; existing medgan rows are dropped first so a
re-run does not duplicate), re-runs ``e10_place_field.py`` on it, and writes
``results/eval/paper1_iclr/e29_medgan_pervisit.json`` with the per-variant
mean +- sd over seeds. Stages can be re-run individually with ``--stage``;
``train`` is skipped for a seed whose ``ckpt.pt`` exists unless ``--force``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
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
from _schedule import gumbel_top_b                                     # noqa: E402
from rk_estimator import _EvalArgs, holdout_reference, real_reference, score_cohort  # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402

MODEL = "medgan"
VARIANTS = ("per_visit_rank", "per_visit_bernoulli", "per_visit_thresh")
# PyHealth defaults, spelled out so train_meta.json records what was run.
MEDGAN_KWARGS = dict(latent_dim=128, hidden_dim=128, discriminator_hidden_dim=256,
                     minibatch_averaging=True, batch_size=512, ae_epochs=100,
                     gan_epochs=200, ae_lr=1e-3, gan_lr=1e-3)
NOTE = ("per-visit unit; trained on train-split visits; rank decode = "
        "count-matched Gumbel-top-m")
CSV_COLS = ["model", "dataset", "variant", "top_k",
            "cooccur_pearson_raw", "cooccur_pearson_phi",
            "cooccur_pearson_phi_selfscramble", "cooccur_pearson_phi_selfscramble_sd",
            "phi_gain_over_selfscramble", "setsize_kl",
            "jaccard_nn_mean", "prevalence_pearson",
            "n_real_visits", "n_syn_visits",
            "mean_codes_real", "mean_codes_syn", "frac_empty_syn",
            "jaccard_nn_real_base", "mean_codes_syn_nonempty", "cooccur_l1", "phi_l1",
            "phi_real_mean_abs", "phi_syn_mean_abs", "prevalence_pearson_topk_visit",
            "n_real_patients", "n_syn_patients", "jaccard_n_query", "jaccard_n_pool", "note"]
SUMMARY_KEYS = ("cooccur_pearson_phi", "phi_gain_over_selfscramble", "prevalence_pearson",
                "mean_codes_syn", "frac_empty_syn", "n_syn_visits")


# ----------------------------------------------------------------------------- data
def build_per_visit_samples(df, seq_key, seq_idx, code_col, keep_ids):
    """One multi-hot sample per (patient, visit) of ``keep_ids``: the per-visit
    unit the paper scores at. No label pseudo-code, no union across visits."""
    keep = set(map(str, keep_ids))
    sub = df[df[seq_key].astype(str).isin(keep)].sort_values([seq_key, seq_idx])
    samples = []
    for pid, vn, codes in zip(sub[seq_key].astype(str), sub[seq_idx], sub[code_col]):
        codes = sorted({str(c) for c in (codes or [])})
        if not codes:
            continue
        samples.append({"patient_id": f"{pid}|{vn}", "visits": codes})
    return samples


def train_split_samples(dataset, data_dir):
    df, _num, _cat, multicat, seq_key, seq_idx = load_dataset(dataset, data_dir)
    code_col = multicat[0]
    train_ids, _test_ids = ehr_patient_split(dataset, df, seq_key, data_dir=data_dir)
    return build_per_visit_samples(df, seq_key, seq_idx, code_col, train_ids)


def fit_sample_dataset(samples):
    from pyhealth.datasets import create_sample_dataset  # lazy: heavy import
    return create_sample_dataset(samples=samples, input_schema={"visits": "multi_hot"},
                                 output_schema={})


# ----------------------------------------------------------------------------- train
def build_medgan(sds, save_dir):
    from pyhealth.models.generators.medgan import MedGAN
    return MedGAN(sds, save_dir=str(save_dir), **MEDGAN_KWARGS)


def stage_train(sds, seed, sdir, device, force=False):
    ckpt = sdir / "ckpt.pt"
    if ckpt.exists() and not force:
        print(f"[e29] s{seed}: {ckpt} exists, skipping training (--force to retrain)",
              flush=True)
        return json.loads((sdir / "train_meta.json").read_text())
    sdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_medgan(sds, sdir / "pyhealth_save")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[e29] s{seed}: medGAN {n_par / 1e6:.2f}M params, V={model.input_dim}, "
          f"{len(sds)} train visits", flush=True)
    t0 = time.time()
    model.train_model(sds, None, device=device)
    elapsed = time.time() - t0
    torch.save(model.state_dict(), ckpt)
    meta = {"model": MODEL, "dataset": "mimic", "unit": "visit", "train_seed": seed,
            "elapsed_sec": elapsed, "n_train_visits": len(sds),
            "vocab_size": int(model.input_dim), "n_params": n_par,
            "kwargs": MEDGAN_KWARGS, "weights": "final (after gan_epochs)"}
    (sdir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[e29] s{seed}: trained in {elapsed:.0f}s -> {ckpt}", flush=True)
    return meta


def load_medgan(sds, sdir, device):
    model = build_medgan(sds, sdir / "pyhealth_save")
    state = torch.load(sdir / "ckpt.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# ----------------------------------------------------------------------------- decode
def decode_all(model, n, m_sizes, seed, device, batch_size=8192):
    """Three decodes of the SAME generator draws ``z``: rank (count-matched
    Gumbel-top-m), Bernoulli, and the published 0.5 threshold."""
    idx_to_code = list(model._idx_to_code)
    valid = torch.tensor([c not in (None, "<pad>", "<unk>") for c in idx_to_code],
                         device=device)
    rng = np.random.default_rng(seed)
    m_all = rng.choice(np.asarray(m_sizes, dtype=np.int64), size=n, replace=True)
    g_z = torch.Generator(device=device).manual_seed(seed)
    g_d = torch.Generator(device=device).manual_seed(10_000 + seed)   # Gumbel noise
    g_b = torch.Generator(device=device).manual_seed(20_000 + seed)   # Bernoulli

    out = {v: [] for v in VARIANTS}
    diag = {"nan_rows": 0, "max_prob_mean": 0.0, "p_sum_mean": 0.0}
    model.generator.eval()
    model.autoencoder.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            cur = min(batch_size, n - start)
            z = torch.randn(cur, model.latent_dim, device=device, generator=g_z)
            probs = model.autoencoder.decode(model.generator(z))
            diag["nan_rows"] += int(torch.isnan(probs).any(dim=1).sum())
            diag["max_prob_mean"] += float(probs.max(dim=1).values.sum())
            diag["p_sum_mean"] += float(probs.sum(dim=1).sum())
            probs = torch.nan_to_num(probs, nan=0.0)

            # (a) count-matched rank decode: the paper's K=1 rule.
            logits = torch.log(probs.clamp(1e-9, 1.0))
            logits = logits.masked_fill(~valid, float("-inf"))
            m_batch = m_all[start:start + cur]
            rank_rows = [None] * cur
            for m in np.unique(m_batch):
                rows = np.flatnonzero(m_batch == m)
                pick = gumbel_top_b(logits[rows], int(m), generator=g_d).cpu().numpy()
                for r, p in zip(rows, pick):
                    rank_rows[r] = p
            out["per_visit_rank"].extend(
                [idx_to_code[j] for j in p] for p in rank_rows)

            # (b) Bernoulli multi-hot family.
            bern = torch.bernoulli(probs, generator=g_b) * valid
            out["per_visit_bernoulli"].extend(
                [idx_to_code[j] for j in np.flatnonzero(r)] for r in bern.cpu().numpy())

            # (c) the published decode.
            thr = (probs >= 0.5) & valid
            out["per_visit_thresh"].extend(
                [idx_to_code[j] for j in np.flatnonzero(r)] for r in thr.cpu().numpy())
    diag["max_prob_mean"] /= n
    diag["p_sum_mean"] /= n
    diag["m_drawn_mean"] = float(m_all.mean())
    return out, diag


def write_synth(codes_list, path):
    df = pd.DataFrame({"SUBJECT_ID": [f"syn{i}" for i in range(len(codes_list))],
                       "visit_number": 1.0,
                       "ICD9_CODE": [repr(list(c)) for c in codes_list]})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def stage_decode(sds, seed, sdir, device, n, m_sizes):
    model = load_medgan(sds, sdir, device)
    t0 = time.time()
    cohorts, diag = decode_all(model, n, m_sizes, seed, device)
    wall = time.time() - t0
    if diag["nan_rows"]:
        print(f"[e29] s{seed}: WARNING {diag['nan_rows']} decoder rows were NaN "
              "(training diverged?)", flush=True)
    if diag["max_prob_mean"] < 1e-3:
        print(f"[e29] s{seed}: WARNING decoder output is ~all-zero "
              f"(mean max prob {diag['max_prob_mean']:.2e}); the GAN collapsed", flush=True)
    print(f"[e29] s{seed}: decoded {n} visits x 3 rules in {wall:.1f}s; "
          f"mean max p={diag['max_prob_mean']:.3f} mean sum p={diag['p_sum_mean']:.2f} "
          f"m drawn={diag['m_drawn_mean']:.2f}", flush=True)
    for v in VARIANTS:
        vdir = sdir / f"{v}_s{seed}"
        write_synth(cohorts[v], vdir / "synth.csv")
        sizes = np.array([len(c) for c in cohorts[v]])
        meta = {"model": MODEL, "dataset": "mimic", "variant": f"{v}_s{seed}",
                "train_seed": seed, "decode_seed": seed, "n_visits": n,
                "decode": {"per_visit_rank": "m ~ empirical real-train codes/visit; "
                                             "Gumbel-top-m over log p, no replacement",
                           "per_visit_bernoulli": "torch.bernoulli(p)",
                           "per_visit_thresh": "p >= 0.5 (published)"}[v],
                "mean_codes": float(sizes.mean()), "frac_empty": float((sizes == 0).mean()),
                "decode_wall_sec_all_three": wall, "decoder_diag": diag}
        (vdir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[e29] s{seed}: {v:<20} codes/visit={sizes.mean():.2f} "
              f"empty={(sizes == 0).mean():.1%} -> {vdir / 'synth.csv'}", flush=True)


# ----------------------------------------------------------------------------- score
def stage_score(seeds, root, dataset, data_dir, top_k, cooccur_csv, placed_csv, json_out,
                train_meta):
    real_train, real_test, code_index, ref_ref, seq_key, code_col = \
        real_reference(dataset, data_dir, top_k)
    ref_holdout = holdout_reference(real_test, code_index)
    args = _EvalArgs()
    base_jac, _, _ = cm.jaccard_nn_mean(real_test, real_train, args.jaccard_n_syn,
                                        args.jaccard_n_real, np.random.default_rng(0))
    rows, extra = [], {}
    for seed in seeds:
        for v in VARIANTS:
            variant = f"{v}_s{seed}"
            syn_df = pd.read_csv(root / f"s{seed}" / variant / "synth.csv")
            r = score_cohort(syn_df, real_train, code_index, ref_ref, seq_key, code_col,
                             args, np.random.default_rng(0),
                             real_test=real_test, ref_holdout=ref_holdout)
            r.update(model=MODEL, dataset=dataset, variant=variant,
                     jaccard_nn_real_base=base_jac, note=NOTE)
            rows.append(r)
            extra[variant] = {"cooccur_pearson_phi_holdout": r["cooccur_pearson_phi_holdout"],
                              "setsize_ks": r["setsize_ks"]}
            print(f"[e29] {variant:<24} phi={r['cooccur_pearson_phi']:.4f} "
                  f"gain={r['phi_gain_over_selfscramble']:.4f} "
                  f"phiH={r['cooccur_pearson_phi_holdout']:.4f} "
                  f"prev={r['prevalence_pearson']:.4f} codes/visit={r['mean_codes_syn']:.2f} "
                  f"empty={r['frac_empty_syn']:.1%} n={r['n_syn_visits']}", flush=True)
    new = pd.DataFrame(rows)[CSV_COLS]

    # -- append to the field CSV (backup once; never duplicate medgan rows) ----
    cooccur_csv = Path(cooccur_csv)
    bak = cooccur_csv.with_name(cooccur_csv.name + ".bak_pre_e29")
    if not bak.exists():
        shutil.copy2(cooccur_csv, bak)
        print(f"[e29] backed up {cooccur_csv} -> {bak}", flush=True)
    field = pd.read_csv(cooccur_csv)
    assert list(field.columns) == CSV_COLS, "e10_field CSV columns changed; refusing to append"
    field = field[field.model != MODEL]
    field = pd.concat([field, new], ignore_index=True)
    field.to_csv(cooccur_csv, index=False)
    print(f"[e29] appended {len(new)} rows -> {cooccur_csv} ({len(field)} rows)", flush=True)

    cmd = [sys.executable, str(REPO / "paper1" / "tools" / "e10_place_field.py"),
           "--cooccur", str(cooccur_csv), "--dataset", dataset, "--out", str(placed_csv)]
    print("[e29] $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    # -- summary JSON -----------------------------------------------------------
    summary = {"model": MODEL, "dataset": dataset, "unit": "visit", "top_k": top_k,
               "seeds": list(seeds), "note": NOTE, "medgan_kwargs": MEDGAN_KWARGS,
               "n_real_train_visits": int(len(real_train)),
               "mean_codes_real": float(real_train.sizes.mean()),
               "train_wall_sec": {f"s{s}": train_meta[s]["elapsed_sec"] for s in seeds},
               "vocab_size": {f"s{s}": train_meta[s]["vocab_size"] for s in seeds},
               "variants": {}, "sanity": {}}
    for v in VARIANTS:
        sub = new[new.variant.str.startswith(v + "_s")]
        per_seed = {f"s{s}": {k: float(sub[sub.variant == f"{v}_s{s}"][k].iloc[0])
                              for k in SUMMARY_KEYS} | extra[f"{v}_s{s}"] for s in seeds}
        agg = {k: {"mean": float(sub[k].mean()),
                   "sd": float(sub[k].std(ddof=1)) if len(sub) > 1 else float("nan")}
               for k in SUMMARY_KEYS}
        summary["variants"][v] = {"aggregate": agg, "per_seed": per_seed}
    rank = new[new.variant.str.startswith("per_visit_rank_s")]
    m_real = float(real_train.sizes.mean())
    summary["sanity"] = {
        "rank_frac_empty_all_zero": bool((rank.frac_empty_syn == 0).all()),
        "rank_mean_codes_within_0.2_of_real": bool(
            (np.abs(rank.mean_codes_syn - m_real) <= 0.2).all()),
        "rank_n_syn_visits_match_real": bool((rank.n_syn_visits == len(real_train)).all()),
    }
    Path(json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(json_out).write_text(json.dumps(summary, indent=2))
    print(f"[e29] wrote {json_out}", flush=True)
    for v in VARIANTS:
        a = summary["variants"][v]["aggregate"]
        print(f"[e29] {v:<20} phi={a['cooccur_pearson_phi']['mean']:.3f}"
              f"+-{a['cooccur_pearson_phi']['sd']:.3f} "
              f"prev={a['prevalence_pearson']['mean']:.3f}+-{a['prevalence_pearson']['sd']:.3f} "
              f"codes/visit={a['mean_codes_syn']['mean']:.2f}+-{a['mean_codes_syn']['sd']:.2f} "
              f"empty={a['frac_empty_syn']['mean']:.3f}", flush=True)
    if not all(summary["sanity"].values()):
        print(f"[e29] SANITY FAILED: {summary['sanity']}", flush=True)
    return summary


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--n-visits", type=int, default=None,
                    help="Synthetic visits per cohort; default = real train visit count.")
    ap.add_argument("--stage", choices=["all", "train", "decode", "score"], default="all")
    ap.add_argument("--force", action="store_true", help="Retrain even if ckpt.pt exists.")
    ap.add_argument("--ae-epochs", type=int, default=None,
                    help="Override PyHealth's default (100); smoke tests only.")
    ap.add_argument("--gan-epochs", type=int, default=None,
                    help="Override PyHealth's default (200); smoke tests only.")
    ap.add_argument("--root", default=str(REPO / "results" / "medgan_pervisit"))
    ap.add_argument("--cooccur-csv",
                    default=str(REPO / "results/eval/paper1_iclr/e10_field_mimic.csv"))
    ap.add_argument("--placed-csv",
                    default=str(REPO / "results/eval/paper1_iclr/e10_field_placed_mimic.csv"))
    ap.add_argument("--json-out",
                    default=str(REPO / "results/eval/paper1_iclr/e29_medgan_pervisit.json"))
    a = ap.parse_args(argv)
    if a.ae_epochs is not None:
        MEDGAN_KWARGS["ae_epochs"] = a.ae_epochs
    if a.gan_epochs is not None:
        MEDGAN_KWARGS["gan_epochs"] = a.gan_epochs

    root = Path(a.root) / a.dataset
    root.mkdir(parents=True, exist_ok=True)
    data_dir = Path(a.data_dir)
    device = torch.device(a.device)

    samples = train_split_samples(a.dataset, data_dir)
    m_sizes = np.array([len(s["visits"]) for s in samples])
    n = a.n_visits or len(samples)
    print(f"[e29] {a.dataset}: {len(samples)} train visits, mean {m_sizes.mean():.2f} "
          f"codes/visit, max {m_sizes.max()}; generating {n} per cohort", flush=True)
    sds = fit_sample_dataset(samples)
    print(f"[e29] SampleDataset fitted: V={sds.input_processors['visits'].size()}", flush=True)

    train_meta = {}
    for seed in a.seeds:
        sdir = root / f"s{seed}"
        if a.stage in ("all", "train"):
            train_meta[seed] = stage_train(sds, seed, sdir, device, force=a.force)
        elif (sdir / "train_meta.json").exists():
            train_meta[seed] = json.loads((sdir / "train_meta.json").read_text())
        if a.stage in ("all", "decode"):
            stage_decode(sds, seed, sdir, device, n, m_sizes)
    if a.stage in ("all", "score"):
        stage_score(a.seeds, root, a.dataset, data_dir, a.top_k, a.cooccur_csv,
                    a.placed_csv, a.json_out, train_meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
