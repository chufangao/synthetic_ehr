"""One CLI for the ML4H benchmark: train / calibrate / generate / eval per cell.

    python run_ml4h_bench.py --model halo --dataset mimic --stage all \
        --variants vanilla calib --seeds 0 1 2 --device cuda:0

Stages
------
train      one training run per (model, dataset); checkpoint at
           paper2_old/results/<model>/<dataset>/ckpt/ckpt.pt
calibrate  per sampling seed: RM logit-bias loop off the fixed checkpoint;
           bias + trace at .../calib__s<seed>/{bias.json,calib_trace.json}
generate   per (variant, seed): synth.csv in the real-CSV schema at
           .../<variant>__s<seed>/   variants: vanilla (reference decoding;
           GANs threshold-0.5), vanilla_bern (GANs Bernoulli decode
           diagnostic), calib (RM bias; GANs Bernoulli)
eval       vendored eval_lib (LSTM discriminator, NNAAR, MIA, TSTR, prevalence
           + bot-{1,5,10,25}% rare strata) over this cell's variants
all        train -> calibrate -> generate -> eval

--smoke runs a tiny end-to-end wiring check (subsampled patients, tiny nets,
results under paper2_old/results_smoke/).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data_to_pyhealth import (LBL_DEATH, load_for_training,  # noqa: E402
                              patient_prevalence_from_samples)
from calib_hooks import calibrate, make_actuator  # noqa: E402
import synth_to_csv  # noqa: E402

PAPER_ROOT = Path(__file__).parents[1]
REPO_ROOT = Path(__file__).parents[2]
DEFAULT_RESULTS = PAPER_ROOT / "results"
SMOKE_RESULTS = PAPER_ROOT / "results_smoke"
DEFAULT_DATA = REPO_ROOT / "data"

TRAIN_SEED = 0          # one training run per cell; +- comes from sampling seeds
N_GEN_DEFAULT = 6000
N_CAL_DEFAULT = {"mimic": 2000, "mimic_iv": 2000, "eicu": 4000}  # eICU sparsity

MODEL_FAMILY = {"halo": "nested", "gpt2": "nested", "promptehr": "nested",
                "medgan": "bag", "corgan": "bag"}

# Constructor kwargs: reference defaults (full) vs tiny wiring check (smoke).
MODEL_KWARGS = {
    "halo":      {},
    "gpt2":      {},
    "promptehr": {},
    "medgan":    {},
    # Linear AE on every dataset: the reference CNN autoencoder fails to
    # reconstruct under the unified preprocessing (prob at true codes ~0.004
    # after 100 pretrain epochs on MIMIC-III -> annihilated decoder; archived
    # as results/corgan_cnn/), and eICU (941 codes) auto-falls back to linear
    # anyway. Linear is the reference's own documented alternative and keeps
    # the AE type identical across datasets.
    "corgan":    {"autoencoder_type": "linear"},
}
SMOKE_KWARGS = {
    "halo":      {"embed_dim": 96, "n_heads": 4, "n_layers": 2, "epochs": 1,
                  "batch_size": 16},
    "gpt2":      {"embed_dim": 64, "n_heads": 4, "n_layers": 2, "epochs": 1,
                  "max_len": 128},
    "promptehr": {"embed_dim": 64, "n_heads": 4, "n_layers": 2, "epochs": 1,
                  "max_len": 128},
    "medgan":    {"ae_epochs": 3, "gan_epochs": 3, "batch_size": 128},
    "corgan":    {"ae_epochs": 2, "gan_epochs": 2, "batch_size": 128},
}
SMOKE_MAX_PATIENTS = 1500
SMOKE_N_GEN = 400
SMOKE_N_CAL = 300
SMOKE_ROUNDS = 2

# Internal best-checkpoint files written by each model's train_model when a
# val set is passed; loaded back before freezing ckpt.pt.
INTERNAL_CKPT = {"halo": ("halo_model", "halo_model"),
                 "gpt2": ("gpt2_model", "gpt2"),
                 "promptehr": ("promptehr_model", None)}  # None = whole model


def build_model(name, train_sds, save_dir, smoke=False):
    kwargs = dict(SMOKE_KWARGS[name] if smoke else MODEL_KWARGS[name])
    kwargs["save_dir"] = str(save_dir)
    if name == "halo":
        from pyhealth.models.generators.halo import HALO
        return HALO(train_sds, **kwargs)
    if name == "gpt2":
        from pyhealth.models.generators.gpt2 import GPT2
        return GPT2(train_sds, **kwargs)
    if name == "promptehr":
        from pyhealth.models.generators.promptehr import PromptEHR
        return PromptEHR(train_sds, **kwargs)
    if name == "medgan":
        from pyhealth.models.generators.medgan import MedGAN
        return MedGAN(train_sds, **kwargs)
    if name == "corgan":
        from pyhealth.models.generators.corgan import CorGAN
        return CorGAN(train_sds, **kwargs)
    raise KeyError(name)


def load_cell(model_name, dataset, data_dir, smoke=False):
    data = load_for_training(dataset, MODEL_FAMILY[model_name], data_dir=data_dir)
    if smoke:
        keep = set(sorted(s["patient_id"] for s in data["train_samples"])[:SMOKE_MAX_PATIENTS])
        for key in ("train_samples",):
            data[key] = [s for s in data[key] if s["patient_id"] in keep]
        # Rebuild tiny datasets over the subsample (vocab refit is fine for smoke).
        from data_to_pyhealth import make_sample_dataset, val_split_ids
        schema = "nested_sequence" if MODEL_FAMILY[model_name] == "nested" else "multi_hot"
        from pyhealth.datasets import create_sample_dataset
        train_sds = create_sample_dataset(
            samples=data["train_samples"], input_schema={"visits": schema},
            output_schema={})
        n_val = max(1, len(data["train_samples"]) // 20)
        fit_samples = data["train_samples"][:-n_val]
        val_samples = data["train_samples"][-n_val:]
        data["train_sds"] = train_sds
        data["fit_sds"] = create_sample_dataset(
            samples=fit_samples, input_schema={"visits": schema}, output_schema={},
            input_processors=train_sds.input_processors,
            output_processors=train_sds.output_processors)
        data["val_sds"] = create_sample_dataset(
            samples=val_samples, input_schema={"visits": schema}, output_schema={},
            input_processors=train_sds.input_processors,
            output_processors=train_sds.output_processors)
    return data


def ckpt_dir_for(results_root, model_name, dataset):
    return results_root / model_name / dataset / "ckpt"


def load_trained(model_name, dataset, data, results_root, device, smoke=False):
    cdir = ckpt_dir_for(results_root, model_name, dataset)
    model = build_model(model_name, data["train_sds"], cdir, smoke=smoke)
    state = torch.load(cdir / "ckpt.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def stage_train(args, model_name, dataset, data, results_root, device):
    cdir = ckpt_dir_for(results_root, model_name, dataset)
    cdir.mkdir(parents=True, exist_ok=True)
    if (cdir / "ckpt.pt").exists() and not args.force:
        print(f"[train] {model_name}/{dataset}: ckpt.pt exists, skipping "
              "(--force to retrain)")
        return
    torch.manual_seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    model = build_model(model_name, data["train_sds"], cdir, smoke=args.smoke)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[train] {model_name}/{dataset}: {n_par/1e6:.1f}M params, "
          f"{len(data['fit_sds'])} fit / {len(data['val_sds'])} val patients")
    t0 = time.time()
    model.train_model(data["fit_sds"], data["val_sds"], device=device)
    # Prefer the best-val internal checkpoint where the model wrote one.
    if model_name in INTERNAL_CKPT:
        fname, attr = INTERNAL_CKPT[model_name]
        p = cdir / fname
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            target = model if attr is None else getattr(model, attr)
            target.load_state_dict(ck["model"])
            print(f"[train] restored best-val checkpoint {fname} "
                  f"(epoch {ck.get('epoch')})")
    torch.save(model.state_dict(), cdir / "ckpt.pt")
    meta = {
        "model": model_name, "dataset": dataset, "train_seed": TRAIN_SEED,
        "smoke": bool(args.smoke), "elapsed_sec": time.time() - t0,
        "n_train_patients": len(data["train_sds"]),
        "n_fit": len(data["fit_sds"]), "n_val": len(data["val_sds"]),
        "n_params": n_par,
        "kwargs": SMOKE_KWARGS[model_name] if args.smoke else MODEL_KWARGS[model_name],
    }
    with open(cdir / "train_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"[train] {model_name}/{dataset} done in {meta['elapsed_sec']:.0f}s")


def calib_params(args, dataset):
    n_cal = args.n_cal or (SMOKE_N_CAL if args.smoke
                           else N_CAL_DEFAULT.get(dataset, 2000))
    n_rounds = args.rounds or (SMOKE_ROUNDS if args.smoke else 5)
    return dict(n_cal=int(n_cal), n_rounds=int(n_rounds),
                eta=args.eta, clamp=args.clamp,
                step_schedule=args.step_schedule,
                subfloor=args.subfloor, mask_label=args.mask_label)


_SWEEP_RE = re.compile(r"_k(\d+)_p([0-9.]+)_t([0-9.]+)$")


def sweep_overrides(variant):
    """Decoding-sweep variants (review response E4), softmax models only:
    'vanilla_sweep_k0_p1.0_t0.8' / 'calib_sweep_k50_p0.95_t1.2' ->
    {"top_k": 0, "top_p": 1.0, "temperature": 0.8}; None for other variants.
    The reference decoding is k50_p0.95_t1.0 (HF defaults in the PyHealth
    wrappers); the paper's --no-trunc probe is k0_p1.0_t1.0."""
    m = _SWEEP_RE.search(variant.replace("_pool", ""))
    if not m:
        return None
    return {"top_k": int(m.group(1)), "top_p": float(m.group(2)),
            "temperature": float(m.group(3))}


def apply_sweep(model_name, model, act, ov):
    """Route top-k/top-p through the actuator's shared gen_kwargs (so the
    controller measures under the same decoding it delivers) and inject the
    temperature into the inner HuggingFace generate(), which the PyHealth
    wrappers do not expose. HF applies temperature as a logits warper after
    the user logits processors, i.e. after the additive bias."""
    act.gen_kwargs = {**act.gen_kwargs, "top_k": ov["top_k"], "top_p": ov["top_p"]}
    if abs(ov["temperature"] - 1.0) < 1e-9:
        return
    inner = model.gpt2 if model_name == "gpt2" else model.bart
    orig = inner.generate
    temp = float(ov["temperature"])

    def generate_with_temperature(*a, **k):
        return orig(*a, **{**k, "temperature": temp})
    inner.generate = generate_with_temperature


def stage_calibrate(args, model_name, dataset, data, results_root, device, seed,
                    variant="calib"):
    out = results_root / model_name / dataset / f"{variant}__s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "bias.json").exists() and not args.force:
        print(f"[calibrate] {out.name}: bias.json exists, skipping")
        return
    if args.no_trunc and model_name not in ("gpt2", "promptehr"):
        print(f"[calibrate] {out.name}: --no-trunc is softmax-only, skipping")
        return
    model = load_trained(model_name, dataset, data, results_root, device,
                         smoke=args.smoke)
    act = make_actuator(model_name, model)
    if args.no_trunc:
        # P-A1: calibrate on top of UNtruncated sampling; gen_kwargs are shared
        # with act.sample so measurement and final generation stay matched.
        act.gen_kwargs = {**act.gen_kwargs, "top_k": 0, "top_p": 1.0}
    sweep = sweep_overrides(variant)
    if sweep:
        if model_name not in ("gpt2", "promptehr"):
            print(f"[calibrate] {out.name}: decoding sweep is softmax-only, skipping")
            return
        apply_sweep(model_name, model, act, sweep)
    if args.oracle_target:
        # P-A6 oracle probe: target held-out TEST prevalence (upper bound on
        # target-mismatch; deliberately breaks the never-sees-the-score rule).
        from data_to_pyhealth import build_nested_samples, build_bag_samples
        build = (build_nested_samples if MODEL_FAMILY[model_name] == "nested"
                 else build_bag_samples)
        test_samples = build(data["df"], data["seq_key"], data["seq_idx"],
                             data["code_col"], data["label_col"],
                             keep_ids=data["test_ids"])
        pi_star = patient_prevalence_from_samples(test_samples, act.code_list)
    else:
        pi_star = patient_prevalence_from_samples(data["train_samples"], act.code_list)
    params = calib_params(args, dataset)
    print(f"[calibrate] {model_name}/{dataset} seed={seed} "
          f"n_codes={act.n_codes} {params}")
    t0 = time.time()
    b_codes, trace = calibrate(act, pi_star, seed=seed, device=device, **params)
    with open(out / "bias.json", "w") as f:
        json.dump({"code_list": act.code_list,
                   "bias": [float(b) for b in b_codes],
                   "pi_star": [float(p) for p in pi_star],
                   "params": {**params, "seed": seed,
                              "pi_floor": 0.5 / params["n_cal"],
                              "no_trunc": bool(args.no_trunc),
                              "oracle_target": bool(args.oracle_target),
                              "sweep": sweep},
                   "elapsed_sec": time.time() - t0}, f)
    with open(out / "calib_trace.json", "w") as f:
        json.dump(trace, f, indent=2)
    tl = [t["tail_L1"] for t in trace]
    print(f"[calibrate] done in {time.time()-t0:.0f}s; tail_L1 per round: "
          + " -> ".join(f"{v:.2f}" for v in tl))


def stage_generate(args, model_name, dataset, data, results_root, device,
                   variant, seed):
    out = results_root / model_name / dataset / f"{variant}__s{seed}"
    if (out / "synth.csv").exists() and not args.force:
        print(f"[generate] {out.name}: synth.csv exists, skipping")
        return
    is_gan = MODEL_FAMILY[model_name] == "bag"
    if variant == "vanilla_bern" and not is_gan:
        return  # GAN-only decode diagnostic
    model = load_trained(model_name, dataset, data, results_root, device,
                         smoke=args.smoke)
    act = make_actuator(model_name, model)
    if args.no_trunc and model_name in ("gpt2", "promptehr"):
        act.gen_kwargs = {**act.gen_kwargs, "top_k": 0, "top_p": 1.0}
    sweep = sweep_overrides(variant)
    if sweep:
        if model_name not in ("gpt2", "promptehr"):
            return
        apply_sweep(model_name, model, act, sweep)
    n_gen = args.n_gen or (SMOKE_N_GEN if args.smoke else N_GEN_DEFAULT)
    # Pool variants (review response E1): "<ref>_pool" decodes exactly like
    # "<ref>" into its own dir, so large reference pools for the resampling
    # baselines can be drawn with fresh seeds without touching vanilla__s*.
    base_variant = variant.replace("_pool", "")

    b_codes = None
    calib_meta = {}
    if variant.startswith("calib"):
        bias_file = results_root / model_name / dataset / f"{variant}__s{seed}" / "bias.json"
        blob = json.load(open(bias_file))
        if blob["code_list"] != act.code_list:
            raise RuntimeError(f"{bias_file}: code_list mismatch with the "
                               "re-fitted model vocabulary")
        b_codes = np.asarray(blob["bias"], dtype=np.float32)
        calib_meta = {"calib_params": blob["params"]}

    torch.manual_seed(1_000_000 + seed)
    np.random.seed(1_000_000 + seed)
    t0 = time.time()
    if base_variant == "vanilla":
        if is_gan:  # reference decode: threshold 0.5
            synth = model.generate(n_gen, random_sampling=False, device=device)
        else:
            # Small batch is FASTER for HALO: see HALOActuator in calib_hooks.
            kw = {"batch_size": 16} if model_name == "halo" else {}
            synth = model.generate(n_gen, device=device, **kw)
    elif base_variant == "vanilla_bern":
        synth = model.generate(n_gen, random_sampling=True, device=device)
    elif base_variant == "vanilla_notrunc":
        # Decoding probe: reference sampling with top-k/top-p truncation
        # DISABLED (softmax-decoder models only).
        if model_name not in ("gpt2", "promptehr"):
            return
        synth = model.generate(n_gen, device=device, top_k=0, top_p=1.0)
    elif base_variant.startswith("vanilla_sweep"):
        synth = model.generate(n_gen, device=device, top_k=sweep["top_k"],
                               top_p=sweep["top_p"])
    elif variant.startswith("calib"):
        synth = act.sample(n_gen, b_codes, device=device)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    config = {
        "model": model_name, "dataset": dataset, "variant": variant,
        "seed": seed, "n_gen": n_gen, "multicat_cols": [data["code_col"]],
        "label_token": LBL_DEATH, "smoke": bool(args.smoke), "sweep": sweep,
        **calib_meta,
    }
    synth_to_csv.write_run(out, synth, config, code_col=data["code_col"],
                           label_col=data["label_col"] or "EXPIRE_FLAG",
                           elapsed_sec=time.time() - t0)
    n_nonempty = sum(1 for r in synth if any(r["visits"]))
    print(f"[generate] {out.name}: {n_gen} patients "
          f"({n_nonempty} non-empty) in {time.time()-t0:.0f}s")


def stage_eval(args, model_name, dataset, results_root, device, variants, seeds):
    var_dirs = [f"{v}__s{s}" for v in variants for s in seeds
                if not (v == "vanilla_bern" and MODEL_FAMILY[model_name] == "nested")]
    cmd = [sys.executable, str(Path(__file__).parent / "eval_lib.py"),
           "--data-dir", str(args.data_dir),
           "--results-dir", str(results_root),
           "--eval-out", str(results_root / "eval"),
           "--images-dir", str(PAPER_ROOT / "images"),
           "--models", model_name, "--datasets", dataset,
           "--variants", *var_dirs,
           "--device", device]
    if args.smoke:
        cmd.append("--smoke")
    else:
        cmd += ["--icd-bottom-pct", "1", "5", "10", "25"]
    print("[eval]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=sorted(MODEL_FAMILY))
    p.add_argument("--dataset", required=True,
                   choices=["mimic", "mimic_iv", "eicu"])
    p.add_argument("--stage", required=True,
                   choices=["train", "calibrate", "generate", "eval", "all"])
    p.add_argument("--variants", nargs="+",
                   default=["vanilla", "calib"],
                   help="any of: vanilla, vanilla_bern, calib, calib_<tag> "
                        "(each calib* variant calibrates with the current "
                        "--eta/--rounds/--step-schedule into its own dir)")
    p.add_argument("--step-schedule", default="fixed",
                   choices=["fixed", "sqrt", "harmonic"])
    p.add_argument("--subfloor", default="pooled",
                   choices=["pooled", "freeze", "off"],
                   help="sub-resolution tail handling in the controller "
                        "(see calib_hooks.calibrate); pooled = per-code above "
                        "the measurement floor, one pooled band ratio below it")
    p.add_argument("--mask-label", action="store_true",
                   help="ablation: exclude the injected LBL_DEATH token from "
                        "the calibration target (paper's label-token ablation)")
    p.add_argument("--no-trunc", action="store_true",
                   help="ablation (softmax models only): calibrate AND "
                        "generate with top-k/top-p truncation disabled "
                        "(use with a calib_<tag> variant, e.g. calib_notrunc)")
    p.add_argument("--oracle-target", action="store_true",
                   help="probe: calibrate toward held-out TEST prevalence "
                        "instead of train (upper-bounds target mismatch; "
                        "use with e.g. calib_oracle)")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--results-dir", type=Path, default=None,
                   help="default: paper2_old/results (or results_smoke with --smoke)")
    p.add_argument("--n-gen", type=int, default=None)
    p.add_argument("--n-cal", type=int, default=None)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--eta", type=float, default=0.7)
    p.add_argument("--clamp", type=float, default=4.0)
    p.add_argument("--force", action="store_true",
                   help="redo stages whose outputs already exist")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    results_root = args.results_dir or (SMOKE_RESULTS if args.smoke else DEFAULT_RESULTS)
    results_root.mkdir(parents=True, exist_ok=True)
    stages = ([args.stage] if args.stage != "all"
              else ["train", "calibrate", "generate", "eval"])

    data = None
    if any(s in stages for s in ("train", "calibrate", "generate")):
        print(f"[data] loading {args.dataset} for {args.model} "
              f"({MODEL_FAMILY[args.model]} family)...")
        data = load_cell(args.model, args.dataset, args.data_dir, smoke=args.smoke)
        proc = data["train_sds"].input_processors["visits"]
        vocab = proc.vocab_size() if hasattr(proc, "vocab_size") else proc.size()
        print(f"[data] {len(data['train_sds'])} train patients, vocab={vocab}")

    for stage in stages:
        if stage == "train":
            stage_train(args, args.model, args.dataset, data, results_root,
                        args.device)
        elif stage == "calibrate":
            for variant in args.variants:
                if not variant.startswith("calib"):
                    continue
                for seed in args.seeds:
                    stage_calibrate(args, args.model, args.dataset, data,
                                    results_root, args.device, seed,
                                    variant=variant)
        elif stage == "generate":
            for variant in args.variants:
                for seed in args.seeds:
                    stage_generate(args, args.model, args.dataset, data,
                                   results_root, args.device, variant, seed)
        elif stage == "eval":
            stage_eval(args, args.model, args.dataset, results_root,
                       args.device, args.variants, args.seeds)


if __name__ == "__main__":
    main()
