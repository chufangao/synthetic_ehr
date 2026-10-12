"""Review response E2: a BALANCED real-vs-synthetic discriminator with the
metrics the reviewer asked for, plus TSTR scored by AUROC.

Why: eval_lib.compute_discriminator_privacy trains the LSTM on the ENTIRE
real training split (36,653 / 131,136 / 118,728 patients) against 6,000
synthetic patients and reports plain accuracy, so the majority-class rate is
0.86 / 0.96 / 0.95 and the published column mostly measures class balance.

Per cell this script:
  * subsamples real TRAIN patients to n_syn (seeded), splits patients 80/20,
    trains the same LSTM (embed 16, hidden 16, 3 epochs, Adam 1e-3, BCE) and
    reports accuracy, balanced accuracy, AUROC, F1 at 0.5;
  * trains two flat discriminators on the per-patient multi-hot bag over the
    same split (logistic regression, random forest) with the same metrics;
  * TSTR: LSTM mortality classifier trained on real train (cached per
    dataset) and on the synthetic set, both scored on real TEST by AUROC,
    balanced accuracy and accuracy (the paper's text says AUROC gap; the
    legacy pipeline computed accuracy).

Writes disc_metrics.json next to each cell's metrics.json (never touches
metrics.json) and an aggregate CSV results/eval/disc_metrics_<dataset>.csv.

Usage:
  CUDA_VISIBLE_DEVICES=6 python disc_rerun.py --dataset mimic [--models ..] [--variants ..]
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn import metrics as skm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import eval_lib as EL
from response_common import (DEFAULT_DATA, DEFAULT_EVAL_OUT, DEFAULT_RESULTS,
                             discover_cells, seed_of)

SEED = EL.SEED
LSTM = EL.LSTM_PARAMS_DEFAULT


def binary_metrics(y, p, prefix):
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    yhat = (p >= 0.5).astype(int)
    out = {f"{prefix}_acc": float(skm.accuracy_score(y, yhat)),
           f"{prefix}_bacc": float(skm.balanced_accuracy_score(y, yhat)),
           f"{prefix}_f1": float(skm.f1_score(y, yhat, zero_division=0)),
           f"{prefix}_majority": float(max(y.mean(), 1 - y.mean())),
           f"{prefix}_n": int(len(y))}
    out[f"{prefix}_auroc"] = float(skm.roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return out


def lstm_probs(train_ehr, test_ehr, subject_col, visit_col, code_col, label_col, device,
               embed_dim=16, hidden_dim=16, batch_size=128, epochs=3, seed=SEED):
    """eval_lib.train_lstm_model, but returns (labels, probabilities) on test."""
    torch.manual_seed(seed); np.random.seed(seed)
    all_codes = set(train_ehr[code_col].unique()) | set(test_ehr[code_col].unique())
    code_to_idx = {c: i for i, c in enumerate(all_codes, start=1)}
    tr = EL.process_patient_data_for_lstm(train_ehr, subject_col, visit_col, code_col, label_col, code_to_idx)
    te = EL.process_patient_data_for_lstm(test_ehr, subject_col, visit_col, code_col, label_col, code_to_idx)
    if not tr or not te:
        return np.array([]), np.array([])
    pin = device.startswith("cuda")
    tr_dl = torch.utils.data.DataLoader(EL.EHRDataset(tr), batch_size=batch_size, shuffle=True,
                                        collate_fn=EL.collate_fn, pin_memory=pin)
    te_dl = torch.utils.data.DataLoader(EL.EHRDataset(te), batch_size=batch_size, shuffle=False,
                                        collate_fn=EL.collate_fn, pin_memory=pin)
    model = EL.EHR_LSTM_Classifier(len(code_to_idx) + 1, embed_dim, hidden_dim).to(device)
    crit = nn.BCELoss(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(epochs):
        for x, lens, y in tr_dl:
            x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
            opt.zero_grad(); loss = crit(model(x, lens), y); loss.backward(); opt.step()
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for x, lens, y in te_dl:
            P.extend(model(x.to(device, non_blocking=pin), lens).cpu().numpy()); Y.extend(y.numpy())
    return np.asarray(Y), np.asarray(P)


def bag_matrix(long_df, subject_col, code_col, code_to_idx, order):
    pid_to_row = {p: i for i, p in enumerate(order)}
    sub = long_df[long_df[subject_col].isin(pid_to_row)]
    rows = sub[subject_col].map(pid_to_row).values
    cols = sub[code_col].map(code_to_idx)
    ok = cols.notna().values
    X = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok].astype(int).values)),
                      shape=(len(order), len(code_to_idx)))
    X.data[:] = 1.0
    return X


def balanced_discriminator(real_tr, syn, subject_col, visit_col, code_col, device, rng,
                           flat=True):
    real_pids = real_tr[subject_col].unique(); syn_pids = syn[subject_col].unique()
    n = min(len(real_pids), len(syn_pids))
    if n < 50:   # degenerate generator (e.g. CorGAN CNN-AE emits empty records)
        nan = float("nan")
        out = {"disc_n_real": int(n), "disc_n_syn": int(len(syn_pids))}
        for pre in ("disc_lstm",) + (("disc_lr", "disc_rf") if flat else ()):
            out.update({f"{pre}_{k}": nan for k in ("acc", "bacc", "f1", "majority", "auroc")}); out[f"{pre}_n"] = 0
        return out
    real_keep = set(rng.choice(real_pids, size=n, replace=False))
    syn_keep = set(rng.choice(syn_pids, size=n, replace=False)) if len(syn_pids) > n else set(syn_pids)
    r = real_tr[real_tr[subject_col].isin(real_keep)].copy(); r["__is_real"] = 1
    s = syn[syn[subject_col].isin(syn_keep)].copy(); s["__is_real"] = 0
    r[subject_col] = r[subject_col].astype(str) + "_real"; s[subject_col] = s[subject_col].astype(str) + "_syn"
    comb = pd.concat([r, s], ignore_index=True)
    pids = comb[subject_col].unique()
    tr_ids, te_ids = train_test_split(pids, test_size=0.2, random_state=SEED)
    dtr = comb[comb[subject_col].isin(set(tr_ids))]; dte = comb[comb[subject_col].isin(set(te_ids))]
    out = {"disc_n_real": int(n), "disc_n_syn": int(len(syn_keep))}
    y, p = lstm_probs(dtr, dte, subject_col, visit_col, code_col, "__is_real", device, **LSTM)
    out.update(binary_metrics(y, p, "disc_lstm"))
    if flat:
        codes = sorted(set(comb[code_col].unique())); c2i = {c: i for i, c in enumerate(codes)}
        ytr = dtr.groupby(subject_col)["__is_real"].max(); yte = dte.groupby(subject_col)["__is_real"].max()
        Xtr = bag_matrix(dtr, subject_col, code_col, c2i, ytr.index); Xte = bag_matrix(dte, subject_col, code_col, c2i, yte.index)
        lr = LogisticRegression(max_iter=2000, C=1.0, solver="liblinear", random_state=SEED).fit(Xtr, ytr.values)
        out.update(binary_metrics(yte.values, lr.predict_proba(Xte)[:, 1], "disc_lr"))
        rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=8).fit(Xtr, ytr.values)
        out.update(binary_metrics(yte.values, rf.predict_proba(Xte)[:, 1], "disc_rf"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    ap.add_argument("--skip-tstr", action="store_true")
    ap.add_argument("--no-flat", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=["_pool"],
                    help="skip variant dirs containing any of these substrings (default: the 30k pools)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    t0 = time.time()
    real_df, _, _, multi_cols, seq_key, seq_idx = EL.load_dataset(args.dataset, args.data_dir)
    code_col = multi_cols[0]; label_col = EL.PER_DATASET_LABEL.get(args.dataset, "EXPIRE_FLAG")
    real_long = EL._explode_multicat_for_ehr(real_df, code_col, seq_key, seq_idx, label_col)
    real_long[label_col] = pd.to_numeric(real_long[label_col], errors="coerce").fillna(0).astype(int)
    tr_ids, te_ids = EL.ehr_patient_split(args.dataset, real_df, seq_key, args.data_dir)
    tr_ids, te_ids = set(map(str, tr_ids)), set(map(str, te_ids))
    train_ehr = real_long[real_long[seq_key].isin(tr_ids)].reset_index(drop=True)
    test_ehr = real_long[real_long[seq_key].isin(te_ids)].reset_index(drop=True)
    print(f"[real] {train_ehr[seq_key].nunique()} train / {test_ehr[seq_key].nunique()} test "
          f"patients ({time.time()-t0:.0f}s)")

    tstr_real = None
    if not args.skip_tstr:
        t1 = time.time()
        y, p = lstm_probs(train_ehr, test_ehr, seq_key, seq_idx, code_col, label_col, device, **LSTM)
        tstr_real = binary_metrics(y, p, "tstr_real")
        print(f"[tstr] train-on-real: auroc={tstr_real['tstr_real_auroc']:.3f} "
              f"acc={tstr_real['tstr_real_acc']:.3f} ({time.time()-t1:.0f}s)")

    rows = []
    for model, vdir, path in discover_cells(args.results_dir, args.dataset, args.models, args.variants):
        if any(x in vdir for x in (args.exclude or [])):
            continue
        out_dir = args.eval_out / model / args.dataset / vdir; out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "disc_metrics.json"
        if out_path.exists() and not args.force:
            rows.append({"model": model, "dataset": args.dataset, "variant": vdir, **json.load(open(out_path))})
            print(f"skip {model}/{vdir} (cached)"); continue
        t1 = time.time()
        syn_df = pd.read_csv(path / "synth.csv")
        syn = EL._explode_multicat_for_ehr(syn_df, code_col, seq_key, seq_idx, label_col)
        syn[label_col] = pd.to_numeric(syn[label_col], errors="coerce").fillna(0).astype(int)
        rng = np.random.default_rng(SEED)
        res = {"variant_base": vdir.rsplit("__s", 1)[0], "seed": seed_of(vdir),
               "n_syn_subjects": int(syn[seq_key].nunique())}
        res.update(balanced_discriminator(train_ehr, syn, seq_key, seq_idx, code_col, device, rng,
                                          flat=not args.no_flat))
        if tstr_real is not None:
            y, p = lstm_probs(syn, test_ehr, seq_key, seq_idx, code_col, label_col, device, **LSTM)
            res.update(tstr_real)
            if len(y):
                res.update(binary_metrics(y, p, "tstr_syn"))
                for m in ("auroc", "bacc", "acc"):
                    res[f"tstr_gap_{m}"] = res[f"tstr_real_{m}"] - res[f"tstr_syn_{m}"]
            else:
                res.update({f"tstr_syn_{k}": float("nan") for k in ("acc", "bacc", "f1", "auroc")})
                res.update({f"tstr_gap_{k}": float("nan") for k in ("auroc", "bacc", "acc")})
        res["elapsed_sec"] = time.time() - t1
        json.dump(res, open(out_path, "w"), indent=1)
        rows.append({"model": model, "dataset": args.dataset, "variant": vdir, **res})
        msg = (f"[{model}/{vdir}] lstm bacc={res['disc_lstm_bacc']:.3f} auroc={res['disc_lstm_auroc']:.3f}"
               + (f" | lr bacc={res['disc_lr_bacc']:.3f} rf bacc={res['disc_rf_bacc']:.3f}" if not args.no_flat else "")
               + (f" | tstr auroc gap={res.get('tstr_gap_auroc', float('nan')):+.3f}" if tstr_real else "")
               + f" ({res['elapsed_sec']:.0f}s)")
        print(msg)
    if rows:
        agg = args.eval_out / f"disc_metrics_{args.dataset}.csv"
        df = pd.DataFrame(rows)
        if agg.exists():
            old = pd.read_csv(agg); old = old[~old.variant.isin(df.variant) | ~old.model.isin(df.model)]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(agg, index=False); print(f"wrote {agg} ({len(df)} rows)")


if __name__ == "__main__":
    main()
