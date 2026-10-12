"""A5 --- train-on-synthetic mortality classifier against the step count.

Question (plan5_reviews2.md Part II, A5 / reviewer B-4): does a downstream
mortality classifier trained on the K=1 cohort perform worse than one trained
on the K=4 or K=39 cohort, when every classifier is tested on the same real
held-out patients?

Protocol. For each cohort in ``results/cohorts/mimic/`` (K in {1, 4, 39},
categorical decode family, three generation seeds; plus the K=1 Bernoulli
family) the same small LSTM mortality classifier ``src/eval.py`` uses
(``train_lstm_model`` at ``LSTM_PARAMS_DEFAULT``: embed 16, hidden 16, batch
128, 3 epochs) is trained on the synthetic cohort and scored on the 1000
held-out real patients of ``run_benchmark.ehr_patient_split``. The frames are
prepared exactly as ``eval.eval_ehr`` prepares them
(``_explode_multicat_for_ehr`` -> one row per code, label coerced to int).
The train-on-real reference is the same classifier trained on the real
training split. Each (cohort, classifier seed) pair goes through
``eval.compute_tstr`` so the ``TSTR_*`` keys are the ones the rest of the
repository emits; the classifier is run at three seeds per cohort so its own
seed noise is separated from the generation seed.

Because a 3-epoch tiny LSTM on an imbalanced label can sit at the
majority-class rate, the training function is a thin copy of
``train_lstm_model`` (identical training loop) that additionally returns the
AUROC of the sigmoid outputs; the copy is checked against the original on one
cohort at start-up. The majority-class accuracy of the test set is recorded so
the dynamic range is visible.

    CUDA_VISIBLE_DEVICES=6 ~/miniconda3/envs/longehr/bin/python \
        paper1/scripts/tstr_vs_k.py \
        --out results/eval/paper1_iclr/c13_tstr_vs_k_mimic.csv
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn import metrics as skmetrics

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

ev = importlib.import_module("eval")                                   # src/eval.py
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402

SUBJECT, VISIT, CODE, LABEL = "SUBJECT_ID", "visit_number", "ICD9_CODE", "EXPIRE_FLAG"
COHORT_RE = re.compile(r"^K(\d+)_(\w+?)_(categorical|bernoulli)_s(\d+)$")


# ------------------------------------------------------------------ classifier

def train_lstm_scored(train_ehr, test_ehr, subject_col, visit_col, code_col, label_col,
                      embed_dim=16, hidden_dim=16, batch_size=128, epochs=3,
                      device="cuda", num_workers=0, seed=ev.SEED, verbose=False):
    """``eval.train_lstm_model`` verbatim, returning AUROC beside the accuracy.

    Returns ``(model, accuracy, auroc, labels, scores)``. Every line up to the
    prediction loop is the original's; only the tail differs, so that the
    accuracy is the number ``train_lstm_model`` would have returned and the
    AUROC is read off the very same sigmoid outputs.
    """
    torch.manual_seed(seed)
    all_codes = set(train_ehr[code_col].unique()) | set(test_ehr[code_col].unique())
    code_to_idx = {code: i for i, code in enumerate(all_codes, start=1)}

    train_data = ev.process_patient_data_for_lstm(train_ehr, subject_col, visit_col,
                                                  code_col, label_col, code_to_idx)
    test_data = ev.process_patient_data_for_lstm(test_ehr, subject_col, visit_col,
                                                 code_col, label_col, code_to_idx)
    if not train_data or not test_data:
        return None, 0.0, float("nan"), np.array([]), np.array([])

    pin = (device == "cuda")
    train_dl = torch.utils.data.DataLoader(
        ev.EHRDataset(train_data), batch_size=batch_size, shuffle=True,
        collate_fn=ev.collate_fn, pin_memory=pin, num_workers=num_workers,
        persistent_workers=(num_workers > 0))
    test_dl = torch.utils.data.DataLoader(
        ev.EHRDataset(test_data), batch_size=batch_size, shuffle=False,
        collate_fn=ev.collate_fn, pin_memory=pin, num_workers=num_workers,
        persistent_workers=(num_workers > 0))

    model = ev.EHR_LSTM_Classifier(len(code_to_idx) + 1, embed_dim, hidden_dim).to(device)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_x, batch_lens, batch_y in train_dl:
            batch_x = batch_x.to(device, non_blocking=pin)
            batch_y = batch_y.to(device, non_blocking=pin)
            optimizer.zero_grad()
            preds = model(batch_x, batch_lens)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if verbose:
            print(f"  epoch {epoch+1}/{epochs} loss={total_loss/max(1,len(train_dl)):.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_x, batch_lens, batch_y in test_dl:
            batch_x = batch_x.to(device, non_blocking=pin)
            preds = model(batch_x, batch_lens).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())
    if not all_labels:
        return model, 0.0, float("nan"), np.array([]), np.array([])
    bin_preds = [1 if p >= 0.5 else 0 for p in all_preds]
    acc = float(skmetrics.accuracy_score(all_labels, bin_preds))
    labels, scores = np.asarray(all_labels), np.asarray(all_preds, dtype=float)
    auroc = (float(skmetrics.roc_auc_score(labels, scores))
             if len(np.unique(labels)) == 2 else float("nan"))
    return model, acc, auroc, labels, scores


class CachedTrainer:
    """The ``train_fn`` handed to ``eval.compute_tstr``.

    ``compute_tstr`` trains the real reference and the synthetic arm with the
    same function. The reference does not depend on the cohort, so it is
    trained once per classifier seed and served from a cache afterwards; the
    synthetic arm is trained every time. AUROC and the fitted-vs-predicted
    positive rate are stashed on ``self.last`` for the caller, since
    ``compute_tstr`` only sees the ``(model, accuracy)`` pair.
    """

    def __init__(self):
        self.real = {}          # classifier seed -> dict(acc, auroc, pred_pos_rate, wall)
        self.last = None        # the most recent synthetic arm's extras

    @staticmethod
    def _is_real(df):
        return not str(df[SUBJECT].iloc[0]).startswith("syn")

    def __call__(self, train_ehr, test_ehr, **kw):
        seed = kw["seed"]
        if self._is_real(train_ehr) and seed in self.real:
            return None, self.real[seed]["acc"]
        t0 = time.time()
        _, acc, auroc, labels, scores = train_lstm_scored(train_ehr, test_ehr, **kw)
        extras = {"acc": acc, "auroc": auroc,
                  "pred_pos_rate": float((scores >= 0.5).mean()) if scores.size else float("nan"),
                  "wall_sec": time.time() - t0}
        if self._is_real(train_ehr):
            self.real[seed] = extras
        else:
            self.last = extras
        return None, acc


# ------------------------------------------------------------------- frames

def real_frames(dataset, data_dir):
    """Real train / held-out long frames, prepared as ``eval.eval_ehr`` does."""
    df, _num, _cat, multicat, seq_key, seq_idx = load_dataset(dataset, data_dir)
    assert (seq_key, seq_idx, multicat[0]) == (SUBJECT, VISIT, CODE), (seq_key, seq_idx, multicat)
    train_ids, test_ids = ehr_patient_split(dataset, df, seq_key, data_dir=data_dir)
    train_ids, test_ids = set(map(str, train_ids)), set(map(str, test_ids))
    real_long = ev._explode_multicat_for_ehr(df, CODE, seq_key, seq_idx, LABEL)
    real_long[LABEL] = pd.to_numeric(real_long[LABEL], errors="coerce").fillna(0).astype(int)
    train_ehr = real_long[real_long[seq_key].isin(train_ids)].reset_index(drop=True)
    test_ehr = real_long[real_long[seq_key].isin(test_ids)].reset_index(drop=True)
    return train_ehr, test_ehr


def synth_frame(path):
    syn = pd.read_csv(path)
    long = ev._explode_multicat_for_ehr(syn, CODE, SUBJECT, VISIT, LABEL)
    long[LABEL] = pd.to_numeric(long[LABEL], errors="coerce").fillna(0).astype(int)
    return long


def patient_pos_rate(long):
    return float(long.groupby(SUBJECT)[LABEL].max().mean())


def discover_cohorts(cohort_root):
    out = []
    for d in sorted(Path(cohort_root).iterdir()):
        m = COHORT_RE.match(d.name)
        if m and (d / "synth.csv").exists():
            out.append({"cohort": d.name, "K": int(m.group(1)), "decode_order": m.group(2),
                        "family": m.group(3), "gen_seed": int(m.group(4)),
                        "path": d / "synth.csv"})
    return out


# --------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--cohorts", default=str(REPO / "results/cohorts/mimic"))
    ap.add_argument("--out", default=str(REPO / "results/eval/paper1_iclr/c13_tstr_vs_k_mimic.csv"))
    ap.add_argument("--clf-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-check", action="store_true",
                    help="Skip the one-cohort check that the scored copy reproduces "
                         "eval.train_lstm_model's accuracy.")
    a = ap.parse_args(argv)

    t_start = time.time()
    params = dict(ev.LSTM_PARAMS_DEFAULT)
    kw = dict(subject_col=SUBJECT, visit_col=VISIT, code_col=CODE, label_col=LABEL,
              device=a.device, **params)

    train_ehr, test_ehr = real_frames(a.dataset, Path(a.data_dir))
    test_pos = patient_pos_rate(test_ehr)
    majority = max(test_pos, 1.0 - test_pos)
    n_test = int(test_ehr[SUBJECT].nunique())
    n_train = int(train_ehr[SUBJECT].nunique())
    print(f"[tstr] {a.dataset}: real train {n_train} patients / {len(train_ehr)} code rows; "
          f"held-out {n_test} patients, positive rate {test_pos:.4f}, "
          f"majority-class accuracy {majority:.4f}; LSTM params {params}", flush=True)

    cohorts = discover_cohorts(a.cohorts)
    if not cohorts:
        raise SystemExit(f"no cohorts under {a.cohorts}")
    print(f"[tstr] {len(cohorts)} cohorts: {[c['cohort'] for c in cohorts]}", flush=True)

    trainer = CachedTrainer()
    rows = []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    check = None
    for i, c in enumerate(cohorts):
        syn = synth_frame(c["path"])
        syn_pos = patient_pos_rate(syn)
        n_syn = int(syn[SUBJECT].nunique())
        if not a.no_check and check is None:
            # The scored copy must be the original: same seed, same frames,
            # same accuracy. Run the original once and compare.
            t0 = time.time()
            _, acc_orig = ev.train_lstm_model(copy.deepcopy(syn), copy.deepcopy(test_ehr),
                                              seed=a.clf_seeds[0], **kw)
            _, acc_copy, auroc_copy, _, _ = train_lstm_scored(
                copy.deepcopy(syn), copy.deepcopy(test_ehr), seed=a.clf_seeds[0], **kw)
            check = {"cohort": c["cohort"], "clf_seed": a.clf_seeds[0],
                     "acc_train_lstm_model": acc_orig, "acc_scored_copy": acc_copy,
                     "auroc_scored_copy": auroc_copy, "abs_diff": abs(acc_orig - acc_copy)}
            print(f"[tstr] check on {c['cohort']}: train_lstm_model acc={acc_orig:.4f}, "
                  f"scored copy acc={acc_copy:.4f} (auroc {auroc_copy:.4f}), "
                  f"|diff|={check['abs_diff']:.4f}  {time.time()-t0:.0f}s", flush=True)
        for s in a.clf_seeds:
            t0 = time.time()
            res = ev.compute_tstr(trainer, train_ehr, test_ehr, syn, seed=s, **kw)
            real, last = trainer.real[s], trainer.last
            row = {"cohort": c["cohort"], "K": c["K"], "family": c["family"],
                   "decode_order": c["decode_order"], "gen_seed": c["gen_seed"],
                   "clf_seed": s, "dataset": a.dataset,
                   "TSTR_TrainOnReal_Accuracy": res["TSTR_TrainOnReal_Accuracy"],
                   "TSTR_TrainOnSynthetic_Accuracy": res["TSTR_TrainOnSynthetic_Accuracy"],
                   "TSTR_Difference": res["TSTR_Difference"],
                   "TrainOnReal_AUROC": real["auroc"],
                   "TrainOnSynthetic_AUROC": last["auroc"],
                   "TrainOnReal_pred_pos_rate": real["pred_pos_rate"],
                   "TrainOnSynthetic_pred_pos_rate": last["pred_pos_rate"],
                   "majority_class_accuracy": majority, "test_positive_rate": test_pos,
                   "syn_positive_rate": syn_pos, "train_positive_rate": patient_pos_rate(train_ehr),
                   "n_test_patients": n_test, "n_train_patients": n_train,
                   "n_syn_patients": n_syn,
                   "embed_dim": params["embed_dim"], "hidden_dim": params["hidden_dim"],
                   "batch_size": params["batch_size"], "epochs": params["epochs"],
                   "syn_train_wall_sec": last["wall_sec"], "real_train_wall_sec": real["wall_sec"]}
            rows.append(row)
            print(f"[tstr] {c['cohort']:<28} clf s{s}  syn acc={row['TSTR_TrainOnSynthetic_Accuracy']:.4f} "
                  f"auroc={row['TrainOnSynthetic_AUROC']:.4f} | real acc={row['TSTR_TrainOnReal_Accuracy']:.4f} "
                  f"auroc={row['TrainOnReal_AUROC']:.4f} | majority={majority:.4f}  "
                  f"({time.time()-t0:.0f}s, {i+1}/{len(cohorts)})", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"[tstr] wrote {out} ({len(df)} rows)", flush=True)

    # -- summary: classifier-seed average per cohort, then mean/sd over generation seeds
    per_cohort = (df.groupby(["family", "K", "gen_seed"])
                    .agg(acc=("TSTR_TrainOnSynthetic_Accuracy", "mean"),
                         auroc=("TrainOnSynthetic_AUROC", "mean"))
                    .reset_index())
    per_k = {}
    for (fam, K), g in per_cohort.groupby(["family", "K"]):
        per_k.setdefault(fam, {})[str(int(K))] = {
            "acc_mean": float(g.acc.mean()), "acc_sd": float(g.acc.std(ddof=1)),
            "auroc_mean": float(g.auroc.mean()), "auroc_sd": float(g.auroc.std(ddof=1)),
            "n_gen_seeds": int(len(g)),
            "per_gen_seed_acc": {int(r.gen_seed): float(r.acc) for r in g.itertuples()},
            "per_gen_seed_auroc": {int(r.gen_seed): float(r.auroc) for r in g.itertuples()},
        }
    real_rows = pd.DataFrame([{"clf_seed": s, **v} for s, v in trainer.real.items()])
    real_ref = {"acc_mean": float(real_rows.acc.mean()), "acc_sd": float(real_rows.acc.std(ddof=1)),
                "auroc_mean": float(real_rows.auroc.mean()),
                "auroc_sd": float(real_rows.auroc.std(ddof=1)),
                "per_clf_seed": {int(r.clf_seed): {"acc": float(r.acc), "auroc": float(r.auroc)}
                                 for r in real_rows.itertuples()}}
    cat = per_k.get("categorical", {})
    deltas = {}
    if "1" in cat:
        for K in ("4", "39"):
            if K in cat:
                deltas[f"acc_K{K}_minus_K1"] = cat[K]["acc_mean"] - cat["1"]["acc_mean"]
                deltas[f"auroc_K{K}_minus_K1"] = cat[K]["auroc_mean"] - cat["1"]["auroc_mean"]
    summary = {
        "dataset": a.dataset, "cohorts": str(a.cohorts), "lstm_params": params,
        "classifier": "eval.train_lstm_model (LSTM_PARAMS_DEFAULT), via eval.compute_tstr",
        "clf_seeds": a.clf_seeds, "gen_seeds": sorted(df.gen_seed.unique().tolist()),
        "n_test_patients": n_test, "n_train_patients": n_train,
        "test_positive_rate": test_pos, "majority_class_accuracy": majority,
        "train_positive_rate": patient_pos_rate(train_ehr),
        "real_reference": real_ref, "per_K": per_k, "deltas_categorical": deltas,
        "copy_check": check, "wall_sec": time.time() - t_start,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"[tstr] wrote {out.with_suffix('.json')}")

    print("\n[tstr] TSTR against K  (LSTM mortality classifier, test = 1000 held-out real patients)")
    print(f"       majority-class accuracy {majority:.4f}   train-on-real "
          f"acc {real_ref['acc_mean']:.4f} +- {real_ref['acc_sd']:.4f}, "
          f"AUROC {real_ref['auroc_mean']:.4f} +- {real_ref['auroc_sd']:.4f}")
    print(f"       {'family':<12}{'K':>4}   {'acc mean':>9} {'sd':>7}   {'AUROC mean':>10} {'sd':>7}")
    for fam in sorted(per_k):
        for K in sorted(per_k[fam], key=int):
            v = per_k[fam][K]
            print(f"       {fam:<12}{K:>4}   {v['acc_mean']:9.4f} {v['acc_sd']:7.4f}   "
                  f"{v['auroc_mean']:10.4f} {v['auroc_sd']:7.4f}")
    for k, v in deltas.items():
        print(f"       {k}: {v:+.4f}")
    print(f"[tstr] total wall {time.time()-t_start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
