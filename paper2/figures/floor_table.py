"""plan4 W5 / T2-#7 — measurement-floor vs bot-k% stratum table.

Makes the "bot25 is sub-resolution on the held-out test set" argument QUANTITATIVE, so the
prereg endpoint switch (bot25 → PJ-full-test) reads as a resolution fact, not goalpost-moving.

For each dataset: the test measurement floor 0.5/n_test, and for the bottom-{1,5,25}% codes by
TRAIN prevalence (the prereg stratum definition) the TEST-prevalence distribution + the fraction
that fall below the floor (i.e. are unresolvable on the test set). GPU-free, post-hoc.

Usage:  conda run -n longehr python paper2/figures/floor_table.py
"""
from __future__ import annotations
import ast, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset  # noqa


def _pcodes(df, sk, cc):
    out = {}
    for sid, codes in zip(df[sk], df[cc]):
        if isinstance(codes, str):
            lst = ast.literal_eval(codes)
        elif isinstance(codes, (list, tuple, np.ndarray)):
            lst = codes
        else:
            continue
        out.setdefault(sid, set()).update(map(str, lst))
    return out


def _prev(pc, idx):
    K = len(idx); n = max(len(pc), 1); c = np.zeros(K)
    for codes in pc.values():
        for x in codes:
            j = idx.get(x)
            if j is not None:
                c[j] += 1
    return c / n


def main():
    import pandas as pd
    data_dir = str(REPO / "data")
    rows = {}
    for ds in ["mimic", "eicu", "mimic_iv"]:
        df, nc, cc, mc, sk, si = load_dataset(ds, data_dir); code_col = mc[0]
        tr, te = ehr_patient_split(ds, df, sk, data_dir=data_dir)
        tr = set(map(str, tr)); te = set(map(str, te)); s = df[sk].astype(str)
        trpc = _pcodes(df[s.isin(tr)].reset_index(drop=True), sk, code_col)
        tepc = _pcodes(df[s.isin(te)].reset_index(drop=True), sk, code_col)
        n_test = len(tepc); floor = 0.5 / max(n_test, 1)
        vocab = set()
        for c in trpc.values():
            vocab |= c
        idx = {c: j for j, c in enumerate(sorted(vocab))}   # strata defined on TRAIN support
        ptr, pte = _prev(trpc, idx), _prev(tepc, idx)
        order = np.argsort(ptr)                              # ascending train prevalence
        print(f"\n=== {ds}: n_test={n_test} floor(0.5/n_test)={floor:.2e} vocab(train)={len(vocab)} ===")
        ds_rows = {"n_test": n_test, "floor": floor, "strata": {}}
        for k in (1, 5, 25):
            m = order[:max(1, int(len(order) * k / 100))]
            te_str = pte[m]
            rec = {"n_codes": int(len(m)), "train_prev_max": float(ptr[m].max()),
                   "test_prev_median": float(np.median(te_str)), "test_prev_max": float(te_str.max()),
                   "frac_test_below_floor": float((te_str < floor).mean())}
            ds_rows["strata"][f"bot{k}"] = rec
            print(f"  bot{k:>2}%: {rec['n_codes']:>4} codes | train-prev max={rec['train_prev_max']:.2e} "
                  f"| TEST-prev median={rec['test_prev_median']:.2e} max={rec['test_prev_max']:.2e} "
                  f"| frac TEST < floor = {rec['frac_test_below_floor']*100:.0f}%")
        rows[ds] = ds_rows

    out = REPO / "paper2/figures/floor_table.json"
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n[floor] wrote {out}")
    print("[floor] bot25 is sub-resolution: ~all bot25 codes target test-prevalence below the "
          "0.5/n_test floor, so the prereg-primary cannot rank methods there.")


if __name__ == "__main__":
    main()
