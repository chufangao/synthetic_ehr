"""Driver: run baseline `run_*.py` models across datasets/variants and save results.

Edit the constants in the CONFIG block below, then run `python run_benchmark.py`.
Adding a new baseline = append one dict to MODELS.
"""

import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
import ast

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SOURCES = {
    "Libras":                    ("seqddpm", "/home/chufan2/github/SeqDDPM/sdv_demo_datasets/Libras"),
    "FingerMovements":           ("seqddpm", "/home/chufan2/github/SeqDDPM/sdv_demo_datasets/FingerMovements"),
    "Epilepsy":                  ("seqddpm", "/home/chufan2/github/SeqDDPM/sdv_demo_datasets/Epilepsy"),
    "ArticularyWordRecognition": ("seqddpm", "/home/chufan2/github/SeqDDPM/sdv_demo_datasets/ArticularyWordRecognition"),
    "config0":                   ("tabsyn",  "/home/chufan2/github/tabsyn_seq_contra/data/config0"),
    "config1":                   ("tabsyn",  "/home/chufan2/github/tabsyn_seq_contra/data/config1"),
    "config2":                   ("tabsyn",  "/home/chufan2/github/tabsyn_seq_contra/data/config2"),
    "config3":                   ("tabsyn",  "/home/chufan2/github/tabsyn_seq_contra/data/config3"),
    "mimic":                     ("tabsyn",  "/home/chufan2/github/tabsyn_seq_contra/data/mimic"),
    "synthea_covid_10k":         ("tabsyn",  "/home/chufan2/github/minimal_tabular_baseline/data/synthea_covid_10k"),
}


def _parse_multicat(x):
    if isinstance(x, list):
        return x
    if isinstance(x, float) and pd.isna(x):
        return []
    if x == "" or x is None:
        return []
    return ast.literal_eval(x)


def load_dataset(name, data_root):
    """Load a unified dataset copy and return long-form pieces ready for run_*.

    Returns: (df, num_cols, cat_cols, multicat_cols, sequence_key, sequence_index)
    """
    data_root = Path(data_root)
    folder = data_root / name
    family = (folder / "_family.txt").read_text().strip()

    with open(folder / "metadata_v2.json") as f:
        j = json.load(f)
    meta = j["tables"][name] if "tables" in j else j
    cols_meta = meta["columns"]
    seq_key = meta.get("sequence_key")
    seq_idx = meta.get("sequence_index")
    if family == "seqddpm" and seq_key is None:
        seq_key, seq_idx = "e_id", "s_index"

    num_cols, cat_cols, multicat_cols = [], [], []
    for col, spec in cols_meta.items():
        st = spec["sdtype"]
        if st == "numerical":
            num_cols.append(col)
        elif st == "categorical":
            cat_cols.append(col)
        elif st == "multi-categorical":
            multicat_cols.append(col)
    for r in (seq_key, seq_idx):
        num_cols = [c for c in num_cols if c != r]
        cat_cols = [c for c in cat_cols if c != r]

    df = pd.read_csv(folder / f"{name}.csv")
    declared = set(cols_meta) | {seq_key, seq_idx}
    df = df[[c for c in df.columns if c in declared]].copy()

    for c in multicat_cols:
        df[c] = df[c].map(_parse_multicat)

    df = df.sort_values([seq_key, seq_idx]).reset_index(drop=True)
    return df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx


# EHR datasets: number of patients held out as the test split (paper §3.2 of
# paper/example_paper.tex — "1000 testing patients held out for privacy
# evaluations"). The paper is silent on Synthea, so it mirrors the MIMIC protocol.
EHR_TEST_PATIENTS = {"mimic": 1000, "synthea_covid_10k": 1000, "eicu": 1000, "mimic_iv": 1000}
# paper1 R7 cardinality ladder (paper1/tools/make_cardinality_ladder.py). Each
# `mimic_v{V}` rung is MIMIC-III with the ICD vocabulary truncated to the top-V
# most prevalent codes and *every* patient/visit row preserved, so the sorted
# unique SUBJECT_ID array — and therefore the split ehr_patient_split() derives
# from it — is byte-identical to `mimic`'s at every rung. That identity is what
# makes the rungs comparable; make_cardinality_ladder.py asserts it.
EHR_TEST_PATIENTS.update({f"mimic_v{v}": 1000 for v in (32, 128, 512, 2048)})
# paper1 ICLR Tier-1 corpora (paper1/tools/make_e1_datasets.py):
#   mimic_union  E1.3(c) patient-level union -- a SEPARATE conditioning regime,
#                fitted apart from the visit-length ladder (plan §2.1)
#   mimic_roll3  E1.3(b) code-type ladder, ICD-9 rolled up to the category level
#   movielens    E1.8 non-EHR set corpus (sessions of rated movies)
# Same 1000-patient holdout as every other EHR corpus so the split protocol,
# and therefore the phi ceilings, stay comparable.
EHR_TEST_PATIENTS.update({"mimic_union": 1000, "mimic_roll3": 1000,
                          "movielens": 1000})
EHR_SPLIT_SEED    = 42


def ehr_patient_split(name, df, seq_key, data_dir=None):
    """Deterministic patient-level train/test split for an EHR dataset.

    Holds out ``EHR_TEST_PATIENTS[name]`` patients as the test set. The split is
    computed over the *sorted* unique ``seq_key`` values with a fixed seed, so
    run_benchmark (training) and eval.py (evaluation) derive an identical split
    from the same CSV — the test patients are genuinely held out from training.

    Returns ``(train_ids, test_ids)`` as numpy arrays of ``str``. When
    ``data_dir`` is given, also writes the two id lists to
    ``data/{name}/{train,test}_patient_ids.txt`` as an inspectable artifact
    (best-effort; failures are ignored).
    """
    if name not in EHR_TEST_PATIENTS:
        raise KeyError(f"{name!r} is not a configured EHR dataset")
    n_test = EHR_TEST_PATIENTS[name]
    subjects = np.sort(df[seq_key].astype(str).unique())
    if len(subjects) <= n_test:
        raise ValueError(
            f"{name}: only {len(subjects)} patients, cannot hold out {n_test}")
    train_ids, test_ids = train_test_split(
        subjects, test_size=n_test, random_state=EHR_SPLIT_SEED)
    if data_dir is not None:
        try:
            split_dir = Path(data_dir) / name
            (split_dir / "train_patient_ids.txt").write_text(
                "\n".join(sorted(train_ids)) + "\n")
            (split_dir / "test_patient_ids.txt").write_text(
                "\n".join(sorted(test_ids)) + "\n")
        except OSError:
            pass
    return train_ids, test_ids


DEFAULT_DATA_DIR    = Path(__file__).parent / "data"
DEFAULT_RESULTS_DIR = Path(__file__).parent / "results"

# --------------------------------------------------------------------------
# Multi-seed results layout (paper1 R14).
#
# Results have always been written to results/<model>/<dataset>/<variant>/ with
# NO seed level, so re-running with --seed 1 silently overwrote seed 0 and the
# "±" in the submitted tables had no multi-seed protocol behind it. The fix
# adds an opt-in seed tag to the *variant directory name*:
#
#     results/<model>/<dataset>/<variant>__s<N>/
#
# Why a suffix instead of an extra results/.../<variant>/seed<N>/ level:
#   eval.discover_runs() walks a fixed 3-level tree (model/dataset/variant) and
#   eval._write_aggregate() literally does `if len(parts) != 3: continue` on the
#   path under results/eval/. An extra path level breaks both, plus every
#   downstream consumer that reads results/eval/<model>/<dataset>/<variant>/
#   metrics.json. A suffixed variant directory keeps the depth at 3, so
#   discovery, evaluation, per-run metrics.json and the aggregate CSV keep
#   working; eval.py only has to learn to split the tag back off into a `seed`
#   column. That is strictly less invasive, so it is the choice made here.
#
# The separator is a DOUBLE underscore. Single-underscore "_s<N>" already
# occurs inside real variant names on disk (results/halo/mimic/
# halo_calibrun_vanilla_s0 ... _s4, halo_dpocalib_*_s2, ...), so "__s" is the
# only unambiguous tag.
#
# Seed 0 keeps the bare directory name even with --seed-in-path, because every
# result already on disk was produced at random_state=0 (all EHR config.json
# files record "random_state": 0). Seed 0 therefore *is* the existing
# directory; seeds 1..k land beside it and nothing on disk moves or changes.
SEED_DIR_SEP = "__s"


def seed_variant_dirname(variant, seed, seed_in_path):
    """Results directory name for a (variant, seed) run.

    Returns the bare ``variant`` for the legacy layout (flag off, or seed 0),
    and ``f"{variant}__s{seed}"`` otherwise. Inverse of
    ``eval.split_seed_tag``.
    """
    if not seed_in_path or int(seed) == 0:
        return variant
    return f"{variant}{SEED_DIR_SEP}{int(seed)}"


def _retag_sibling_checkpoint(resolved, out_dir, seed_tag):
    """Point a cross-variant checkpoint reference at the same seed.

    Variants may declare ``checkpoint_path`` relative to their own output dir,
    either self-referential ("checkpoint.pt") or pointing at a *sibling*
    variant ("../no_fft/checkpoint.pt", "../../../mdlm_ehr/mimic/x/ckpt.pt").
    Under the seeded layout a sibling reference must follow the seed, otherwise
    every seed of e.g. ``fix_no_fft_redecode`` would re-decode seed 0's weights
    and the "seeds" would be perfectly correlated.

    Assumes the checkpoint file sits directly inside the referenced variant
    directory, which holds for every variant in MODELS. Self-references
    (parent == out_dir) are left alone: out_dir already carries the tag.
    """
    resolved, out_dir = Path(resolved), Path(out_dir).resolve()
    if not seed_tag or resolved.parent == out_dir:
        return resolved
    return resolved.parent.parent / (resolved.parent.name + seed_tag) / resolved.name

# Smoke-test config: tiny grid that exercises every (model, dataset, variant)
# wiring without doing any real training.
SMOKE_MAX_ROWS       = 100
SMOKE_ITERS          = {"iter": 5, "vae_iter": 5, "diff_iter": 5}
SMOKE_RESULTS_SUFFIX = "_smoke"

# Per-(model, dataset) iter overrides. Applied only when the corresponding CLI
# flag (--vae-iter / --diff-iter / --iter) is not passed; CLI always wins.
# seqsyntab/mimic: original tabsyn_seq_contra MIMIC config (train_vae_diff3.sh)
# uses train_steps=20000 — ~15 epochs at the port's default batch_size=32 over
# ~43k sequences. The port's vae_n_iter=1000 epochs over-trains by ~65×.
PER_DATASET_ITERS = {
    ("seqsyntab", "mimic"): {"vae_iter": 30, "diff_iter": 5000, "batch_size": 64},
    ("seqsyntab", "synthea_covid_10k"): {"vae_iter": 30, "diff_iter": 5000, "batch_size": 64},
    # mdlm_ehr/mdlm_fk on MIMIC: full-iter scale per paper2/plan3.md Wk-4
    # ("Full-iter MDLM-EHR train" then save_checkpoint=True, reuse across
    # all FK variants). The default n_iter=25 is calibrated for smoke. With
    # 35,653 train patients and batch_size=64 this is ~558 steps/epoch ×
    # 100 epochs ≈ 56k steps — a few hours on a single A6000.
    # Wk-6b: bumped from iter=100 (Wk-5) so per-epoch loss curves can show
    # convergence past the previous training horizon. 300 epochs × 557 steps/
    # epoch ≈ 167k steps ≈ 3h wall on a single A6000.
    ("mdlm_ehr", "mimic"): {"iter": 300, "batch_size": 64},
    # eICU has ~118k patients (3.3× MIMIC's 36k) so each epoch is ~3.3× longer
    # in steps. iter=100 keeps ckpts comparable to MIMIC's total step count
    # (~184k steps) while letting the per-epoch loss curve show convergence.
    # ~2h wall on a single A6000 (shorter total_len=50 vs MIMIC's 126).
    ("mdlm_ehr", "eicu"): {"iter": 100, "batch_size": 64},
    # MIMIC-IV: 131k patients (3.7× MIMIC-III's 36k). Choose iter=150 so total
    # step count (~615k @ batch=32) is ~1.8× MIMIC-III's iter=300 (~334k),
    # accounting for the larger 9.1k vocab needing slightly more training.
    # ~90 min wall per cell on a single A6000.
    ("mdlm_ehr", "mimic_iv"): {"iter": 150, "batch_size": 64},

    # ---- paper1 R2: MIMIC-IV as the second corpus ------------------------
    # Without these entries a mimic_iv run silently falls back to the run()
    # defaults (vae_n_iter=1000 — the 65x over-training the mimic entry above
    # exists to fix — and d_token=8, the input bottleneck), which would make
    # any MIMIC-III vs MIMIC-IV comparison meaningless.
    #
    # PROTOCOL AND ITS ONE DEVIATION FROM ("seqsyntab", "mimic"):
    #   `vae_n_iter` / `diff_n_iter` are EPOCH counts (run_seqsyntab.py:2192,
    #   :2305 loop a DataLoader per iter), so the gradient-step budget is
    #   epochs x ceil(n_train_seqs / batch_size). MIMIC-IV has 130,136 training
    #   patients vs MIMIC-III's 35,653 — 3.65x — so identical epoch counts
    #   would mean 3.65x the optimiser steps AND ~3.65x the wall clock
    #   (MIMIC-III seqsyntab measures 7.5 h/run, so ~27 h/run here).
    #   We therefore hold the GRADIENT-STEP budget constant, not the epoch
    #   count: 30 / 3.65 -> 8 and 5000 / 3.65 -> 1370. Everything else
    #   (architecture, d_token, lr, batch size) is byte-identical to the
    #   MIMIC-III entry.
    #   Matched steps is also the protocol the MIMIC-III entry itself was
    #   derived under — its comment justifies vae_iter=30 by reference to the
    #   upstream train_steps=20000 budget, not by an epoch count.
    #
    # NOTE: "batch_size" here is currently a NO-OP (see build_kwargs — it only
    # reads keys present in spec["iters"], which for seqsyntab is
    # {vae_iter, diff_iter}). It is written out to mirror the mimic entry
    # exactly; the effective batch size for both corpora is run_seqsyntab's
    # default 32, which is what the step arithmetic above uses. Do not "fix"
    # this before the current wave finishes — see paper1/revision_notes.
    ("seqsyntab", "mimic_iv"): {"vae_iter": 8, "diff_iter": 1370, "batch_size": 64},

    # HALO / PromptEHR on MIMIC-IV. Neither model has a ("<model>", "mimic")
    # entry: the published MIMIC-III rows were produced by CLI flags, and the
    # settings that were actually used are recorded in the run's config.json:
    #   results/halo/mimic/baseline/config.json      -> n_iter=2,  batch_size=32
    #   results/promptehr/mimic/baseline/config.json -> (no n_iter) => run()
    #                                                   default n_iter=25
    # Same matched-gradient-step rule as seqsyntab above (/3.65):
    #   HALO      2 epochs -> 0.55, floored to the minimum 1 epoch. This is the
    #             one place matched-steps cannot be hit exactly; 1 epoch is
    #             1.83x MIMIC-III's step budget (the nearest attainable point,
    #             and erring toward *more* training rather than less).
    #   PromptEHR 25 epochs -> 6.85 -> 7.
    # batch_size is passed on the CLI by the launcher (paper1/scripts/
    # launch_wave2.sh) because of the no-op bug noted above.
    ("halo",      "mimic_iv"): {"iter": 1, "batch_size": 32},
    ("promptehr", "mimic_iv"): {"iter": 7, "batch_size": 32},
}

# paper1 R7 cardinality ladder: every rung mirrors the ("seqsyntab", "mimic")
# entry exactly. The ladder's whole purpose is to isolate the vocabulary size V,
# so the optimisation budget must NOT be retuned per rung — a rung that trained
# longer would confound "smaller V" with "more effective epochs". Row count,
# patient count and sequence lengths are identical to `mimic` at every rung, so
# vae_iter=30 / diff_iter=5000 / batch_size=64 is the same number of gradient
# steps over the same number of sequences at every rung.
PER_DATASET_ITERS.update({
    ("seqsyntab", f"mimic_v{v}"): {"vae_iter": 30, "diff_iter": 5000, "batch_size": 64}
    for v in (32, 128, 512, 2048)
})

# Per-(model, dataset) extra run() kwargs. Merged into kwargs *before* the
# variant overrides, so a variant can still override anything set here.
PER_DATASET_KWARGS = {
    # MIMIC-3 has a 6,956-way ICD multi-hot column. Default d_token=8 makes
    # every code an 8-dim vector before the multi-hot transformer pools them,
    # which is a hard bottleneck on the input side; widen d_token for MIMIC.
    ("seqsyntab", "mimic"): {"d_token": 32},
    ("seqsyntab", "synthea_covid_10k"): {"d_token": 32},
    # paper1 R2 — MIMIC-IV. d_token stays at 32 even though MIMIC-IV's ICD
    # vocabulary is 1.4x larger (9,155 vs 6,558 codes): the point of the second
    # corpus is to vary the corpus, so per-corpus capacity retuning would
    # reintroduce exactly the confound this entry exists to remove.
    ("seqsyntab", "mimic_iv"): {"d_token": 32},
    # Wk-4 backbone arch — bumped from the smoke defaults (n_embd=128, 6L/4H,
    # ~2M params) to a useful capacity for 6.5k-way ICD vocab. n_embd=256,
    # 6L/8H ≈ 10M params; small enough to fit on one A6000 with batch_size=64.
    # Wk-5 encoding (tightly packed visits) auto-fits total_len from the q99.5
    # of the encoded-length distribution on the training set — ≈ 136 on MIMIC
    # (vs the Wk-4 fixed-slot total_len ≈ 298 at max_visits=8, max_codes=32).
    ("mdlm_ehr", "mimic"): {"n_embd": 256, "n_layer": 6, "n_head": 8,
                            "max_visits": 8, "max_codes_per_visit": 32,
                            "seq_len_quantile": 0.995},
    # eICU mirrors the MIMIC arch so cross-dataset comparisons aren't confounded
    # by capacity. max_visits=8 covers eICU's q99 (4 visits/patient); max_codes
    # _per_visit=24 covers q99 (21 codes/visit) with margin.
    ("mdlm_ehr", "eicu"): {"n_embd": 256, "n_layer": 6, "n_head": 8,
                           "max_visits": 8, "max_codes_per_visit": 24,
                           "seq_len_quantile": 0.995},
    # MIMIC-IV mirrors the MIMIC-III arch for cross-dataset comparability.
    # max_visits=8 truncates the q90 (=4 visits/patient) tail; max_codes_per_visit
    # =32 covers q99 (=31 codes/visit) with margin.
    ("mdlm_ehr", "mimic_iv"): {"n_embd": 256, "n_layer": 6, "n_head": 8,
                               "max_visits": 8, "max_codes_per_visit": 32,
                               "seq_len_quantile": 0.995},
}

# paper1 R7 cardinality ladder. Two decisions are encoded here:
#
# 1. `d_token=32` is held FIXED at every rung, including V=32, even though the
#    widening was originally motivated by MIMIC's ~6.5k vocabulary. d_token is
#    the width of *one* code token before the multi-hot transformer pools them —
#    it is a per-token capacity, not a per-vocabulary budget. The parameters
#    that genuinely scale with V (the code-embedding table, V x d_token, and the
#    AR head's output projection over V+2 classes) shrink automatically as V
#    falls, so the model is *already* not held at constant parameter count; the
#    only thing a per-rung d_token would add is a second axis moving with V.
#    Holding it fixed also biases the low-V rungs toward "both heads fit the
#    data", which is the conservative direction for the regime-map claim: a gap
#    observed at low V cannot then be blamed on capacity starvation.
#    The alternative (scale d_token with log V) is deliberately NOT taken; the
#    `*_dtok8` variants below exist so the choice can be falsified cheaply.
# 2. `save_checkpoint` is set here rather than per-variant so that the frozen
#    published `ar_mh` variant definition is not edited. PER_DATASET_KWARGS is
#    merged BEFORE the variant overrides (see build_kwargs), so `fix_no_fft`,
#    which sets its own save_checkpoint/checkpoint_path, still wins.
PER_DATASET_KWARGS.update({
    ("seqsyntab", f"mimic_v{v}"): {"d_token": 32,
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"}
    for v in (32, 128, 512, 2048)
})


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run baseline run_*.py models across datasets/variants.")
    p.add_argument("--data-dir",    type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)

    # None = use the full default set; otherwise a list of names.
    p.add_argument("--models",   nargs="+", default=None,
                   help="Subset of model names to run; default = all in MODELS.")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="Subset of dataset names; default = all in SOURCES.")
    p.add_argument("--variants", nargs="+", default=None,
                   help="Subset of variant names; variants undefined for a given model are skipped.")

    # Iter overrides; None = use each run()'s default.
    p.add_argument("--iter",      type=int, default=None,
                   help='Maps via spec["iters"]["iter"] (ddpm/tvae/fflows/timegan).')
    p.add_argument("--vae-iter",  type=int, default=None,
                   help='Maps via spec["iters"]["vae_iter"] (seqsyntab/tabsyn).')
    p.add_argument("--diff-iter", type=int, default=None,
                   help='Maps via spec["iters"]["diff_iter"] (seqsyntab/tabsyn).')

    p.add_argument("--batch-size", type=int, default=None,
                   help="None = use each run()'s default.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed",   type=int, default=0)
    p.add_argument("--seed-in-path", action=argparse.BooleanOptionalAction, default=False,
                   help="Write seed>0 runs to results/<model>/<dataset>/"
                        f"<variant>{SEED_DIR_SEP}<seed>/ instead of overwriting the "
                        "seed-0 directory. Seed 0 always keeps the bare "
                        "<variant>/ path, so existing results are untouched. "
                        "Required for the multi-seed protocol (paper1 R14); "
                        "without it a second seed silently clobbers the first.")

    p.add_argument("--shard",      type=int, default=0,
                   help="0-indexed shard id for round-robin grid splitting; pair with --num-shards.")
    p.add_argument("--num-shards", type=int, default=1,
                   help="Total number of shards; tuple i runs only when i %% num_shards == shard.")

    p.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=False,
                   help="Skip (model, dataset, variant) tuples where status.json shows success.")

    p.add_argument("--smoke", action="store_true",
                   help=f"Smoke test: keep first ~{SMOKE_MAX_ROWS} rows per dataset, "
                        f"force tiny iter counts, write to <results-dir>{SMOKE_RESULTS_SUFFIX}/, "
                        "and re-run any prior results.")

    return p.parse_args(argv)


def smoke_slice(loaded, max_rows):
    """Return loaded with each df reduced to the first whole sequences whose
    cumulative row count is >= max_rows (or all sequences if dataset is smaller)."""
    out = {}
    for ds, (df, nc, cc, mc, sk, si) in loaded.items():
        counts = df.groupby(sk, sort=False).size()
        n_keep = max(1, int((counts.cumsum() < max_rows).sum()) + 1)
        keep = counts.index[:n_keep]
        df_small = df[df[sk].isin(keep)].reset_index(drop=True)
        out[ds] = (df_small, nc, cc, mc, sk, si)
    return out


MODELS = [
    {"name": "seqsyntab", "module": "run_seqsyntab", "kind": "sequential",
     "excludes": [], "multicat": True,
     "iters": {"vae_iter": "vae_n_iter", "diff_iter": "diff_n_iter"},
     "variants": {
         "baseline":          {},
         "no_fft":            {"use_fft": False,
                               "save_checkpoint": True,
                               "checkpoint_path": "checkpoint.pt"},
        #  "no_fft_seed25":     {"use_fft": False,
        #                        "load_checkpoint": True,
        #                        "latent_seed_strength": 0.25,
        #                        "checkpoint_path": "../no_fft/checkpoint.pt"},
        #  "no_fft_seed50":     {"use_fft": False,
        #                        "load_checkpoint": True,
        #                        "latent_seed_strength": 0.50,
        #                        "checkpoint_path": "../no_fft/checkpoint.pt"},
        #  "no_fft_seed75":     {"use_fft": False,
        #                        "load_checkpoint": True,
        #                        "latent_seed_strength": 0.75,
        #                        "checkpoint_path": "../no_fft/checkpoint.pt"},
        #  "no_fft_seed100":    {"use_fft": False,
        #                        "load_checkpoint": True,
        #                        "latent_seed_strength": 1.0,
        #                        "checkpoint_path": "../no_fft/checkpoint.pt"},
         "ar_mh":             {"use_fft": False,
                            #    "load_checkpoint": True,
                            #    "checkpoint_path": "../no_fft/checkpoint.pt",
                               "ar_multihot_head": True,
                               "multihot_loss_weight": 1.0,
                            #    "vae_n_iter": 5,
                               },
         "ar_mh_no_contrastive": {"use_fft": False,
                               "ar_multihot_head": True,
                               "multihot_loss_weight": 1.0,
                               "use_contrastive": False},
         "ar_mh_boost_contrastive": {"use_fft": False,
                               "ar_multihot_head": True,
                               "multihot_loss_weight": 1.0,
                               "contrastive_weight": 5.0},
         "ar_mh_pooled_latent": {"use_fft": False,
                               "ar_multihot_head": True,
                               "multihot_loss_weight": 1.0,
                               "seq_latent": False},
         "ar_mh_fm": {"use_fft": False,
                               "ar_multihot_head": True,
                               "multihot_loss_weight": 1.0,
                               "diff_method": "fm"},
         # The 8th cell of the head x geometry x sampler factorial (paper1 R3).
         # Never run for the submission; the factorial was reported with this
         # cell absent.
         "ar_mh_fm_pooled":    {"use_fft": False,
                               "ar_multihot_head": True,
                               "multihot_loss_weight": 1.0,
                               "diff_method": "fm",
                               "seq_latent": False,
                               "save_checkpoint": True,
                               "checkpoint_path": "checkpoint.pt"},
         "no_contrastive":    {"use_contrastive": False},
         "pooled_latent":     {"seq_latent": False},
         "no_col_encoder":    {"no_col_encoder": True},
         "boost_contrastive": {"contrastive_weight": 5.0},
         "flow_matching":     {"diff_method": "fm"},
         "fm_pooled":         {"diff_method": "fm", "seq_latent": False},

         # --- focal-head baseline-competence fix (paper1 R4) ----------------
         # The focal (factorized) head decoded its logits with a hard
         # sigmoid > 0.5 threshold. With V ≈ 6.5k ICD codes and ≈ 11.8
         # positives per visit the per-code positive rate is ≈ 0.0018, so the
         # head's probabilities essentially never cross 0.5: the shipped focal
         # variants emit 0.0–0.3 codes/visit and 72–100% empty visits, i.e. a
         # broken low anchor. `multihot_decode="topk_matched"` draws the visit
         # code count from the training distribution and takes the top-k codes
         # by (Gumbel-perturbed) logit, using only the head's ranking. Measured
         # on the existing `no_fft` checkpoint with no retraining: 0.13 →
         # 11.7 codes/visit, 89.0% → 0.0% empty, per-code prevalence Pearson
         # 0.59 → 0.99, top-200 code-pair co-occurrence Pearson 0.23 → 0.93.
         # These are new variants; the rows above are frozen so previously
         # published numbers stay reproducible.
         "fix_baseline":          {"multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         "fix_no_fft":            {"use_fft": False,
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         "fix_no_contrastive":    {"use_contrastive": False,
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         "fix_pooled_latent":     {"seq_latent": False,
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         "fix_no_col_encoder":    {"no_col_encoder": True,
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         "fix_boost_contrastive": {"contrastive_weight": 5.0,
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         "fix_flow_matching":     {"diff_method": "fm",
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         "fix_fm_pooled":         {"diff_method": "fm", "seq_latent": False,
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         # Re-decode of the *already trained* no_fft checkpoint — no training,
         # ~10 min. Reproduces `fix_no_fft` from the exact weights behind the
         # published `no_fft` row, which is the cleanest possible ablation of
         # "decoding rule" against "everything else".
         "fix_no_fft_redecode":   {"use_fft": False,
                                   "load_checkpoint": True,
                                   "checkpoint_path": "../no_fft/checkpoint.pt",
                                   "multihot_decode": "topk_matched"},
         # Decode-rule invariance test (paper1 R5b keystone). Same weights, same
         # emission density (topk_matched always matches the real count
         # distribution), only the code-selection temperature varies. Raw
         # co-occurrence Pearson is known to swing across this knob; if the
         # marginal-controlled phi does NOT, phi is measuring the head family
         # rather than the decode rule -- which is the empirical form of the
         # TC(c|z) argument in paper1/tools/THEORY.md.
         "redecode_t0.0":         {"use_fft": False, "load_checkpoint": True,
                                   "checkpoint_path": "../no_fft/checkpoint.pt",
                                   "multihot_decode": "topk_matched",
                                   "multihot_topk_temperature": 0.0},
         "redecode_t0.1":         {"use_fft": False, "load_checkpoint": True,
                                   "checkpoint_path": "../no_fft/checkpoint.pt",
                                   "multihot_decode": "topk_matched",
                                   "multihot_topk_temperature": 0.1},
         "redecode_t0.2":         {"use_fft": False, "load_checkpoint": True,
                                   "checkpoint_path": "../no_fft/checkpoint.pt",
                                   "multihot_decode": "topk_matched",
                                   "multihot_topk_temperature": 0.2},
         "redecode_t0.5":         {"use_fft": False, "load_checkpoint": True,
                                   "checkpoint_path": "../no_fft/checkpoint.pt",
                                   "multihot_decode": "topk_matched",
                                   "multihot_topk_temperature": 0.5},

         # --- cardinality-ladder capacity control (paper1 R7) ---------------
         # Identical to `ar_mh` / `fix_no_fft` except d_token 32 -> 8 (the
         # library default). Intended for the LOW rungs of the ladder
         # (mimic_v32 / mimic_v128), where a reviewer can reasonably ask
         # whether a 32-dim per-code token is overparameterised for a 32-code
         # vocabulary and whether that, rather than V, drives the AR-focal gap.
         # If the gap at V=32 is unchanged between d_token=32 and d_token=8,
         # input-side capacity is not the explanation. Not part of the primary
         # ladder; 2 extra GPU jobs.
         "ar_mh_dtok8":           {"use_fft": False,
                                   "ar_multihot_head": True,
                                   "multihot_loss_weight": 1.0,
                                   "d_token": 8},
         "fix_no_fft_dtok8":      {"use_fft": False,
                                   "multihot_decode": "topk_matched",
                                   "d_token": 8},

         # --- calibrated-objective focal head (paper1 R4, second fix) -------
         # `multihot_decode="topk_matched"` above rescues the factorized head
         # by handing it the TRAINING per-visit code-count distribution at
         # sampling time. That is a real data statistic injected into the
         # baseline, and it makes the set-size KL metric vacuous for those rows.
         # These variants remove the need for it by fixing the *objective*
         # instead, so plain `bernoulli` decoding works with nothing injected.
         #
         # Measured on the shipped focal checkpoint (results/seqsyntab/mimic/
         # no_fft, via paper1/tools/head_calibration.py; V=6,519, 11.82 real
         # codes/visit): sum_v p_v = 197.4 per visit, i.e. 16.8x the true count,
         # so plain Bernoulli emits 200.2 codes/visit. Focal loss is not a
         # proper scoring rule — its population optimum compresses the fitted
         # probabilities into [0.006, 0.35] almost regardless of the true rate,
         # and no single bias fixes it (the best-fit global bias b = -2.90 nails
         # the count at 11.6 codes/visit but only lifts per-code prevalence
         # Pearson 0.681 -> 0.739). `multihot_loss="bce_posweight"` is proper up
         # to an exactly-known constant logit shift log(pos_weight), stored in
         # the checkpoint and subtracted back off at decode time.
         #
         # multihot_loss_weight=1.0 (not the focal default 5.0) is a MAGNITUDE
         # MATCH, not a tuning change: the focal term starts at ~0.13 and is
         # scaled by 5.0 (=> ~0.65), while the weighted-mean pos-weighted BCE
         # term starts at log 2 = 0.69 by construction. Leaving it at 5.0 would
         # hand the multi-hot head ~5x the effective weight the published focal
         # runs gave it, starving the END/categorical heads. `calib_no_fft_w5`
         # keeps 5.0 so that choice is itself checkable.
         "calib_no_fft":          {"use_fft": False,
                                   "multihot_loss": "bce_posweight",
                                   "multihot_pos_weight": "global",
                                   "multihot_loss_weight": 1.0,
                                   "multihot_decode": "bernoulli",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         # Identical training; only the decode rule differs. Separates the loss
         # fix from the decode fix: if calib_no_fft ≈ calib_no_fft_topk then the
         # calibrated head no longer needs the injected count distribution.
         "calib_no_fft_topk":     {"use_fft": False,
                                   "multihot_loss": "bce_posweight",
                                   "multihot_pos_weight": "global",
                                   "multihot_loss_weight": 1.0,
                                   "multihot_decode": "topk_matched",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
         # Robustness on the loss-weight choice above (the one non-forced knob).
         "calib_no_fft_w5":       {"use_fft": False,
                                   "multihot_loss": "bce_posweight",
                                   "multihot_pos_weight": "global",
                                   "multihot_loss_weight": 5.0,
                                   "multihot_decode": "bernoulli",
                                   "save_checkpoint": True,
                                   "checkpoint_path": "checkpoint.pt"},
     }},
    {"name": "tabsyn", "module": "run_tabsyn", "kind": "tabular",
     "excludes": ["mimic", "synthea_covid_10k"], "multicat": False,
     "iters": {"vae_iter": "vae_n_iter", "diff_iter": "diff_n_iter"},
     "variants": {"baseline": {}}},
    {"name": "ddpm", "module": "run_ddpm", "kind": "tabular",
     "excludes": ["mimic", "synthea_covid_10k"], "multicat": False,
     "iters": {"iter": "n_iter"},
     "variants": {
         "baseline":     {},
         "kl_loss":      {"gaussian_loss_type": "kl"},
         "linear_sched": {"scheduler": "linear"},
     }},
    {"name": "tvae", "module": "run_tvae", "kind": "tabular",
     "excludes": ["mimic", "synthea_covid_10k"], "multicat": False,
     "iters": {"iter": "n_iter"},
     "variants": {"baseline": {}}},
    {"name": "fflows", "module": "run_fflows", "kind": "sequential",
     "excludes": ["mimic", "synthea_covid_10k"], "multicat": False,
     "iters": {"iter": "n_iter"},
     "variants": {
         "baseline": {},
         "no_fft":   {"FFT": False},
         "no_flip":  {"flip": False},
     }},
    {"name": "timegan", "module": "run_timegan", "kind": "sequential",
     "excludes": ["mimic", "synthea_covid_10k"], "multicat": False,
     "iters": {"iter": "n_iter"},
     "variants": {"baseline": {}}},
    {"name": "halo", "module": "run_halo", "kind": "sequential",
     "excludes": [], "multicat": True,
     "iters": {"iter": "n_iter"},
     "variants": {"baseline": {}}},
    {"name": "promptehr", "module": "run_promptehr", "kind": "sequential",
     "excludes": [], "multicat": True,
     "iters": {"iter": "n_iter"},
     "variants": {"baseline": {}}},
    # paper2/plan3 §1.1-1.2 — MDLM-EHR backbone + freq-mask variants.
    # Module lives at paper2/code/run_mdlm_ehr.py; call_model adds that dir
    # to sys.path above. Each variant trains to a sibling checkpoint.pt that
    # the mdlm_fk variants below load via "../../mdlm_ehr/mimic/<v>/checkpoint.pt".
    {"name": "mdlm_ehr", "module": "run_mdlm_ehr", "kind": "sequential",
     "excludes": [], "multicat": True,
     "iters": {"iter": "n_iter"},
     "variants": {
         # Wk-4 cells (kept as ablation; trained under the broken fixed-slot
         # encoding — pre-pivot — and not re-trained for Wk-5):
         "baseline":      {"freq_alpha": 0.0,
                           "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "freqmask_a025": {"freq_alpha": 0.25,
                           "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "freqmask_a05":  {"freq_alpha": 0.5,
                           "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "freqmask_a10":  {"freq_alpha": 1.0,
                           "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         # Wk-5 round 1 cells — variable-length encoding + small-α / tight-cap
         # sweep. α ∈ {0.05, 0.1, 0.25} × w_max ∈ {2, 5}, plus α=0 sanity.
         # The Wk-5-r1 freqmask cells were trained with the broken w_max=π_min
         # anchor (cap never bound → w_max=2 and w_max=5 byte-identical synth);
         # kept as ablation. wk5_baseline is unaffected by the bug.
         "wk5_baseline":   {"freq_alpha": 0.0,
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt",
                            "loss_trace_path": "loss_trace.json"},
         # wk5_* variants use the pi_min anchor (down-weight intervention class
         # in plan §1.4 T2). Common codes anchored at w=1, rare codes pulled
         # toward 1/w_max. Restored as opt-in kwarg post Wk-5b restructuring.
         "wk5_a005_w2":    {"freq_alpha": 0.05, "freq_w_max": 2.0, "freq_anchor": "pi_min",
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5_a005_w5":    {"freq_alpha": 0.05, "freq_w_max": 5.0, "freq_anchor": "pi_min",
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5_a01_w2":     {"freq_alpha": 0.10, "freq_w_max": 2.0, "freq_anchor": "pi_min",
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt",
                            "loss_trace_path": "loss_trace.json"},
         "wk5_a01_w5":     {"freq_alpha": 0.10, "freq_w_max": 5.0, "freq_anchor": "pi_min",
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5_a025_w2":    {"freq_alpha": 0.25, "freq_w_max": 2.0, "freq_anchor": "pi_min",
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5_a025_w5":    {"freq_alpha": 0.25, "freq_w_max": 5.0, "freq_anchor": "pi_min",
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         # Wk-5 round 2 cells — re-trained with the FIXED freq_w_max formula
         # (anchor at π_max, so cap actually binds at rare codes). On MIMIC:
         # w_max=2 binds for 40-100% of codes at α∈{0.05, 0.1, 0.25};
         # w_max=5 binds at α=0.25 only. Six cells matching the round-1 grid.
         "wk5b_a005_w2":   {"freq_alpha": 0.05, "freq_w_max": 2.0,
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5b_a005_w5":   {"freq_alpha": 0.05, "freq_w_max": 5.0,
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5b_a01_w2":    {"freq_alpha": 0.10, "freq_w_max": 2.0,
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt",
                            "loss_trace_path": "loss_trace.json"},
         "wk5b_a01_w5":    {"freq_alpha": 0.10, "freq_w_max": 5.0,
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5b_a025_w2":   {"freq_alpha": 0.25, "freq_w_max": 2.0,
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         "wk5b_a025_w5":   {"freq_alpha": 0.25, "freq_w_max": 5.0,
                            "save_checkpoint": True, "checkpoint_path": "checkpoint.pt"},
         # --- paper1 R8b: unmasking-step sweep (joint-capability spectrum) ---
         # SAMPLING-ONLY. Every cell loads the SAME wk5_baseline weights
         # (freq_alpha=0) and varies only the number of denoising steps K the
         # sampler takes. Within one denoising step an absorbing-state MDLM
         # emits all still-masked positions conditionally independently given
         # the current partial sequence — the same factorization a sigmoid
         # multi-hot head uses — so K=1 is the factorized-head end of the
         # spectrum and K -> (tokens per stream) approaches full AR. Plotting
         # the R1 co-occurrence phi against K therefore traces the decoder-head
         # axis *within a single set of weights*, which is the only comparison
         # here that is confound-free (the checkpoint itself was trained under
         # paper2's objective/budget, so its ABSOLUTE level is not comparable
         # to the paper1 seqsyntab/HALO rows).
         **{f"ksweep_k{_k}": {"freq_alpha": 0.0,
                              "n_sample_steps": _k,
                              "load_checkpoint_flag": True,
                              "checkpoint_path": "../wk5_baseline/checkpoint.pt"}
            for _k in (1, 2, 4, 8, 16, 32, 64, 128)},
     }},
    # paper2/plan3 §1.3 + Wk-4 sweep grid — MDLM-EHR + Feynman-Kac SMC steering
    # with the prevalence-Pearson reward. Each variant LOADS the matching
    # mdlm_ehr ckpt by α; run_mdlm_fk.run auto-loads when checkpoint_path
    # exists, else trains inline (smoke path). The α/β/M/ρ axes are organised
    # as single-dim sweeps anchored at the headline freq+FK cell
    # (α=0.5, M=16, β=1, ρ=4):
    #   * 2×2 cells:    vanilla_M16_b1_r4 | a05_M16_b1_r4 (headline)
    #   * α-sweep:      a025_M16_b1_r4 | a10_M16_b1_r4
    #   * β-sweep:      a05_M16_b{05,2,4}_r4
    #   * M-sweep:      a05_M{32,64}_b1_r4
    #   * ρ-sweep:      a05_M16_b1_r{10,20}
    #   * Lemma-1.2:    a05_M16_b1_rb (running-batch reward shrinkage)
    {"name": "mdlm_fk", "module": "run_mdlm_fk", "kind": "sequential",
     "excludes": [], "multicat": True,
     "iters": {"iter": "n_iter"},
     "variants": {
         # --- 2x2 cells ----------------------------------------------------
         "vanilla_M16_b1_r4": {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.0,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/baseline/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         "a05_M16_b1_r4":     {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.5,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         # --- α-sweep ------------------------------------------------------
         "a025_M16_b1_r4":    {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.25,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a025/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         "a10_M16_b1_r4":     {"k_particles": 16, "beta": 1.0, "freq_alpha": 1.0,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a10/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         # --- β-sweep ------------------------------------------------------
         "a05_M16_b05_r4":    {"k_particles": 16, "beta": 0.5, "freq_alpha": 0.5,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         "a05_M16_b2_r4":     {"k_particles": 16, "beta": 2.0, "freq_alpha": 0.5,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         "a05_M16_b4_r4":     {"k_particles": 16, "beta": 4.0, "freq_alpha": 0.5,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         # --- M-sweep ------------------------------------------------------
         "a05_M32_b1_r4":     {"k_particles": 32, "beta": 1.0, "freq_alpha": 0.5,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         "a05_M64_b1_r4":     {"k_particles": 64, "beta": 1.0, "freq_alpha": 0.5,
                               "resample_every": 4, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         # --- ρ-sweep ------------------------------------------------------
         "a05_M16_b1_r10":    {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.5,
                               "resample_every": 10, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         "a05_M16_b1_r20":    {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.5,
                               "resample_every": 20, "reward_mode": "per_particle",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         # --- Lemma 1.2 running-batch -------------------------------------
         "a05_M16_b1_rb":     {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.5,
                               "resample_every": 4, "reward_mode": "running_batch",
                               "checkpoint_path": "../../../mdlm_ehr/mimic/freqmask_a05/checkpoint.pt",
                               "diag_path": "fk_diag.json"},
         # --- Wk-5 round 2: FK on top of the (variable-length encoding +
         #     fixed w_max formula) ckpts. β=1, M=16, ρ=4 anchor; α-sweep
         #     mirrors the mdlm_ehr wk5_* / wk5b_* α-grid. The vanilla cell
         #     uses wk5_baseline (no freq-mask, unaffected by the bug); the
         #     three α>0 cells use wk5b_*_w2 (post-fix, w_max=2 binds).
         "wk5_vanilla_M16_b1_r4": {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.0,
                                   "resample_every": 4, "reward_mode": "per_particle",
                                   "checkpoint_path": "../../../mdlm_ehr/mimic/wk5_baseline/checkpoint.pt",
                                   "diag_path": "fk_diag.json"},
         "wk5_a005_M16_b1_r4":    {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.05, "freq_w_max": 2.0,
                                   "resample_every": 4, "reward_mode": "per_particle",
                                   "checkpoint_path": "../../../mdlm_ehr/mimic/wk5b_a005_w2/checkpoint.pt",
                                   "diag_path": "fk_diag.json"},
         "wk5_a01_M16_b1_r4":     {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.10, "freq_w_max": 2.0,
                                   "resample_every": 4, "reward_mode": "per_particle",
                                   "checkpoint_path": "../../../mdlm_ehr/mimic/wk5b_a01_w2/checkpoint.pt",
                                   "diag_path": "fk_diag.json"},
         "wk5_a025_M16_b1_r4":    {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.25, "freq_w_max": 2.0,
                                   "resample_every": 4, "reward_mode": "per_particle",
                                   "checkpoint_path": "../../../mdlm_ehr/mimic/wk5b_a025_w2/checkpoint.pt",
                                   "diag_path": "fk_diag.json"},
         # --- Wk-6 §5: eICU 4-cell prereg grid. The mdlm_ehr cells
         #     (wk5_baseline / wk5_a01_w2 / wk5b_a01_w2) are dataset-agnostic
         #     and reused as-is via --datasets eicu. The mdlm_fk vanilla cell
         #     needs an eICU-specific checkpoint_path; otherwise identical to
         #     wk5_vanilla_M16_b1_r4.
         "eicu_vanilla_M16_b1_r4": {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.0,
                                    "resample_every": 4, "reward_mode": "per_particle",
                                    "checkpoint_path": "../../../mdlm_ehr/eicu/wk5_baseline/checkpoint.pt",
                                    "diag_path": "fk_diag.json"},
         # MIMIC-IV FK variant: points at the matching mdlm_ehr/mimic_iv/wk5_baseline ckpt.
         "mimic_iv_vanilla_M16_b1_r4": {"k_particles": 16, "beta": 1.0, "freq_alpha": 0.0,
                                        "resample_every": 4, "reward_mode": "per_particle",
                                        "checkpoint_path": "../../../mdlm_ehr/mimic_iv/wk5_baseline/checkpoint.pt",
                                        "diag_path": "fk_diag.json"},
     }},
]


def call_model(spec, df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx, kwargs):
    sys.path.insert(0, str(Path(__file__).parent))
    # paper2/ models live outside src/ so their run_*.py resolve here too.
    sys.path.insert(0, str(Path(__file__).parent.parent / "paper2" / "code"))
    mod = importlib.import_module(spec["module"])
    if spec["kind"] == "sequential":
        if spec["multicat"]:
            return mod.run(df, num_cols, cat_cols, seq_key, seq_idx,
                           multicat_cols=multicat_cols or None, **kwargs)
        return mod.run(df, num_cols, cat_cols, seq_key, seq_idx, **kwargs)
    # Tabular models treat seq_key/seq_idx as ordinary columns. Pass them
    # through num_cols (numeric) or cat_cols based on metadata sdtype.
    drop = set()
    if not spec["multicat"]:
        drop |= set(multicat_cols)
    df_t = df.drop(columns=[c for c in drop if c in df.columns])
    extra_num, extra_cat = [], []
    if seq_key and seq_key in df_t.columns and seq_key not in num_cols + cat_cols:
        if pd.api.types.is_numeric_dtype(df_t[seq_key]):
            extra_num.append(seq_key)
        else:
            extra_cat.append(seq_key)
    if seq_idx and seq_idx in df_t.columns and seq_idx not in num_cols + cat_cols:
        if pd.api.types.is_numeric_dtype(df_t[seq_idx]):
            extra_num.append(seq_idx)
        else:
            extra_cat.append(seq_idx)
    return mod.run(df_t, num_cols + extra_num, cat_cols + extra_cat, **kwargs)


def build_kwargs(spec, dataset, variant, args, out_dir=None, seed_tag=""):
    kwargs = {"device": args.device, "random_state": args.seed}
    if args.batch_size is not None:
        kwargs["batch_size"] = args.batch_size
    cli_iters = {"iter": args.iter, "vae_iter": args.vae_iter, "diff_iter": args.diff_iter}
    ds_iters  = PER_DATASET_ITERS.get((spec["name"], dataset), {})
    for generic_key, model_kwarg in spec["iters"].items():
        v = cli_iters[generic_key]
        if v is None:
            v = ds_iters.get(generic_key)
        if v is not None:
            kwargs[model_kwarg] = v
    kwargs.update(PER_DATASET_KWARGS.get((spec["name"], dataset), {}))
    kwargs.update(spec["variants"][variant])
    # Resolve any variant-declared relative checkpoint_path / diag_path
    # against out_dir, so variants can point at sibling-variant checkpoints
    # (e.g. "../no_fft/checkpoint.pt") or at this-variant diagnostics files
    # (e.g. "fk_diag.json" lands alongside synth.csv).
    if out_dir is not None:
        for _k in ("checkpoint_path", "diag_path", "loss_trace_path"):
            if _k in kwargs and kwargs[_k] is not None:
                resolved = (Path(out_dir) / kwargs[_k]).resolve()
                if _k == "checkpoint_path":
                    # Under the seeded layout a *sibling-variant* checkpoint
                    # must follow the seed, or every seed of a load_checkpoint
                    # variant would reuse seed 0's weights. No-op when
                    # seed_tag is "" (legacy layout / seed 0).
                    resolved = _retag_sibling_checkpoint(resolved, out_dir, seed_tag)
                kwargs[_k] = str(resolved)
    return kwargs


def main(argv=None):
    args = parse_args(argv)

    if args.smoke:
        for k in ("iter", "vae_iter", "diff_iter"):
            if getattr(args, k) is None:
                setattr(args, k, SMOKE_ITERS[k])
        # Always force the suffix so smoke runs cannot overwrite real results,
        # even when --results-dir is passed explicitly (e.g. from run.sh).
        args.results_dir = args.results_dir.with_name(args.results_dir.name + SMOKE_RESULTS_SUFFIX)
        args.skip_existing = False
        print(f"[smoke] max_rows={SMOKE_MAX_ROWS}  iters={SMOKE_ITERS}  results_dir={args.results_dir}")

    # paper1 R14: without --seed-in-path a non-zero seed writes to the SAME
    # directory as seed 0 and silently destroys it. Refuse instead.
    if args.seed != 0 and not args.seed_in_path:
        raise SystemExit(
            f"--seed {args.seed} without --seed-in-path would overwrite the seed-0 "
            f"results at results/<model>/<dataset>/<variant>/. Pass --seed-in-path "
            f"to write to <variant>{SEED_DIR_SEP}{args.seed}/ instead.")
    seed_tag = SEED_DIR_SEP + str(args.seed) if (args.seed_in_path and args.seed != 0) else ""

    by_name = {m["name"]: m for m in MODELS}
    selected_models = [by_name[n] for n in (args.models or [m["name"] for m in MODELS])]
    selected_datasets = args.datasets or list(SOURCES)

    loaded = {ds: load_dataset(ds, args.data_dir) for ds in selected_datasets}
    if args.smoke:
        loaded = smoke_slice(loaded, SMOKE_MAX_ROWS)
    else:
        # EHR datasets: train generators on the train split only — the held-out
        # test patients (see ehr_patient_split) are reserved for eval.py's
        # privacy metrics. Skipped under --smoke (sliced datasets are too small).
        for ds in list(loaded):
            if ds in EHR_TEST_PATIENTS:
                df, nc, cc, mc, sk, si = loaded[ds]
                train_ids, _ = ehr_patient_split(ds, df, sk, args.data_dir)
                df = df[df[sk].astype(str).isin(set(train_ids))].reset_index(drop=True)
                loaded[ds] = (df, nc, cc, mc, sk, si)
                print(f"[split] {ds}: training on {df[sk].nunique()} patients "
                      f"({EHR_TEST_PATIENTS[ds]} held out for eval)", flush=True)

    tuples = []
    for spec in selected_models:
        for ds in selected_datasets:
            if ds in spec["excludes"]:
                print(f"skip {spec['name']}/{ds} (excluded)")
                continue
            var_set = args.variants if args.variants else list(spec["variants"])
            for var in var_set:
                if var not in spec["variants"]:
                    print(f"skip {spec['name']}/{ds}/{var} (variant not defined)")
                    continue
                tuples.append((spec, ds, var))

    if args.num_shards > 1:
        tuples = [t for i, t in enumerate(tuples) if i % args.num_shards == args.shard]
        print(f"[shard {args.shard}/{args.num_shards}] running {len(tuples)} tuples")

    n_total = len(tuples)
    print(f"[grid] {n_total} tuples to run "
          f"({len(selected_models)} models x {len(selected_datasets)} datasets, after exclusions)",
          flush=True)
    grid_t0 = time.time()
    n_success = n_failure = n_skipped = 0

    for i, (spec, ds, var) in enumerate(tuples, start=1):
        var_dir = seed_variant_dirname(var, args.seed, args.seed_in_path)
        tag = f"[{i}/{n_total}] {spec['name']}/{ds}/{var_dir}"
        df, nc, cc, mc, sk, si = loaded[ds]
        out_dir = args.results_dir / spec["name"] / ds / var_dir
        status_path = out_dir / "status.json"
        if args.skip_existing and status_path.exists():
            try:
                prev = json.load(open(status_path))
            except Exception:
                prev = {}
            if prev.get("status") == "success":
                n_skipped += 1
                print(f"skip {tag} (already succeeded)", flush=True)
                continue

        out_dir.mkdir(parents=True, exist_ok=True)
        kwargs = build_kwargs(spec, ds, var, args, out_dir=out_dir, seed_tag=seed_tag)

        config = {
            "model": spec["name"],
            "dataset": ds,
            "variant": var,
            # Seed provenance. `variant` stays the registry name so config.json
            # is comparable across seeds; `variant_dir` / `seed` record which
            # replicate this is. kwargs["random_state"] carries the same seed
            # and is what eval.py reads (it exists on every legacy run too).
            "variant_dir": var_dir,
            "seed": int(args.seed),
            "kwargs": kwargs,
            "num_cols": nc,
            "cat_cols": cc,
            "multicat_cols": mc,
            "sequence_key": sk,
            "sequence_index": si,
            "input_rows": len(df),
            "input_sequences": int(df[sk].nunique()),
        }
        with open(out_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)

        print(f"run  {tag}  (rows={len(df)}, seqs={config['input_sequences']}, "
              f"kwargs={kwargs})", flush=True)
        t0 = time.time()
        try:
            synth = call_model(spec, df, nc, cc, mc, sk, si, kwargs)
            synth.to_csv(out_dir / "synth.csv", index=False)
            status = {
                "status": "success",
                "elapsed_sec": time.time() - t0,
                "output_rows": len(synth),
                "output_sequences": int(synth[sk].nunique()) if sk in synth.columns else None,
            }
            n_success += 1
        except KeyboardInterrupt:
            raise
        except Exception as e:
            status = {
                "status": "failure",
                "elapsed_sec": time.time() - t0,
                "exception_type": type(e).__name__,
                "exception_msg": str(e),
                "traceback": traceback.format_exc(),
            }
            n_failure += 1
        with open(status_path, "w") as f:
            json.dump(status, f, indent=2)
        grid_elapsed = time.time() - grid_t0
        print(f"done {tag}  status={status['status']}  "
              f"elapsed={status['elapsed_sec']:.1f}s  "
              f"grid={grid_elapsed/60:.1f}min  "
              f"({n_success} ok, {n_failure} fail, {n_skipped} skip)",
              flush=True)

    grid_elapsed = time.time() - grid_t0
    print(f"[grid] done in {grid_elapsed/60:.1f} min  "
          f"({n_success} ok, {n_failure} fail, {n_skipped} skip, "
          f"{n_total - n_success - n_failure - n_skipped} not run)",
          flush=True)


if __name__ == "__main__":
    main()
