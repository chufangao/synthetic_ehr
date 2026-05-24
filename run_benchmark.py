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
EHR_TEST_PATIENTS = {"mimic": 1000, "synthea_covid_10k": 1000}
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
}

# Per-(model, dataset) extra run() kwargs. Merged into kwargs *before* the
# variant overrides, so a variant can still override anything set here.
PER_DATASET_KWARGS = {
    # MIMIC-3 has a 6,956-way ICD multi-hot column. Default d_token=8 makes
    # every code an 8-dim vector before the multi-hot transformer pools them,
    # which is a hard bottleneck on the input side; widen d_token for MIMIC.
    ("seqsyntab", "mimic"): {"d_token": 32},
    ("seqsyntab", "synthea_covid_10k"): {"d_token": 32},
}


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
         "no_contrastive":    {"use_contrastive": False},
         "pooled_latent":     {"seq_latent": False},
         "no_col_encoder":    {"no_col_encoder": True},
         "boost_contrastive": {"contrastive_weight": 5.0},
         "flow_matching":     {"diff_method": "fm"},
         "fm_pooled":         {"diff_method": "fm", "seq_latent": False},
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
]


def call_model(spec, df, num_cols, cat_cols, multicat_cols, seq_key, seq_idx, kwargs):
    sys.path.insert(0, str(Path(__file__).parent))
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


def build_kwargs(spec, dataset, variant, args, out_dir=None):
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
    # Resolve any variant-declared relative checkpoint_path against out_dir, so
    # variants can point at sibling-variant checkpoints (e.g. "../no_fft/checkpoint.pt").
    if out_dir is not None and "checkpoint_path" in kwargs:
        kwargs["checkpoint_path"] = str((Path(out_dir) / kwargs["checkpoint_path"]).resolve())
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
        tag = f"[{i}/{n_total}] {spec['name']}/{ds}/{var}"
        df, nc, cc, mc, sk, si = loaded[ds]
        out_dir = args.results_dir / spec["name"] / ds / var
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
        kwargs = build_kwargs(spec, ds, var, args, out_dir=out_dir)

        config = {
            "model": spec["name"],
            "dataset": ds,
            "variant": var,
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
