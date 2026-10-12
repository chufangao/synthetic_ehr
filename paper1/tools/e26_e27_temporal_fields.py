"""E2.6 temporal plausibility + E2.7 numerics and categoricals. Eval-only.

**E2.6.** This is a longitudinal EHR paper and until now nothing checked the
sequence. Visit-count distribution, inter-visit gap, code-onset ordering,
chronic-code persistence and readmission rate, synthetic vs real, at each K.
Doubles as the reporting surface for E0.8's invariance control -- these are
cross-visit statistics, so K should not move them, and any movement that does
appear is a bug rather than a finding.

**E2.7.** Half the model is ``p(num,cat | h_t)`` and it has never been scored.
If the generated labs and vitals are garbage the synthetic EHR is useless at any
K. One table: KS per continuous field, categorical marginal error, and
confirmation that all of it is K-invariant (K touches only the code factor).

    conda run -n longehr python paper1/tools/e26_e27_temporal_fields.py \
        --cohorts results/cohorts/mimic --dataset mimic \
        --out results/eval/paper1_iclr/e26_e27_mimic.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402


def temporal_stats(df, sk, si, code_col, num_cols):
    """Cross-visit statistics. None of these should move with K."""
    g = df.sort_values([sk, si]).groupby(sk, sort=False)
    n_visits = g.size().to_numpy()
    gaps, recur, persist, readmit = [], [], [], 0.0
    age = "age" if "age" in df.columns else (num_cols[0] if num_cols else None)
    n_multi = 0
    for _, sub in g:
        sets = [set(map(str, x)) for x in sub[code_col]]
        if len(sets) < 2:
            continue
        n_multi += 1
        seen, rep, tot = set(), 0, 0
        for s in sets:
            rep += len(s & seen)
            seen |= s
            tot += len(s)
        recur.append(rep / max(tot, 1))
        # chronic persistence: share of first-visit codes still present later
        later = set().union(*sets[1:]) if len(sets) > 1 else set()
        persist.append(len(sets[0] & later) / max(len(sets[0]), 1))
        if age and age in sub.columns:
            v = pd.to_numeric(sub[age], errors="coerce").to_numpy()
            d = np.diff(v)
            gaps.extend(d[np.isfinite(d)].tolist())
    return {"n_visits": n_visits,
            "mean_visits_per_patient": float(n_visits.mean()),
            "frac_multivisit": float((n_visits > 1).mean()),
            "gaps": np.asarray(gaps) if gaps else np.zeros(0),
            "mean_code_recurrence": float(np.mean(recur)) if recur else float("nan"),
            "mean_chronic_persistence": float(np.mean(persist)) if persist else float("nan"),
            "n_multivisit_patients": n_multi}


def field_stats(real, syn, num_cols, cat_cols):
    out = {}
    for c in num_cols:
        r = pd.to_numeric(real[c], errors="coerce").dropna().to_numpy()
        s = pd.to_numeric(syn[c], errors="coerce").dropna().to_numpy()
        if len(r) and len(s):
            out[f"num_{c}_ks"] = float(st.ks_2samp(r, s).statistic)
            out[f"num_{c}_mean_real"] = float(r.mean())
            out[f"num_{c}_mean_syn"] = float(s.mean())
    for c in cat_cols:
        rp = real[c].astype(str).value_counts(normalize=True)
        sp = syn[c].astype(str).value_counts(normalize=True)
        lv = sorted(set(rp.index) | set(sp.index))
        out[f"cat_{c}_l1"] = float(sum(abs(rp.get(k, 0.0) - sp.get(k, 0.0)) for k in lv))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohorts", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    df, num_cols, cat_cols, mc, sk, si = load_dataset(a.dataset, Path(a.data_dir))
    code_col = mc[0]
    tr_ids, _ = ehr_patient_split(a.dataset, df, sk, data_dir=Path(a.data_dir))
    real = df[df[sk].astype(str).isin(set(map(str, tr_ids)))].copy()
    rt = temporal_stats(real, sk, si, code_col, num_cols)
    print(f"[e26] real: visits/patient {rt['mean_visits_per_patient']:.2f}, "
          f"multi-visit {rt['frac_multivisit']*100:.1f}%, "
          f"recurrence {rt['mean_code_recurrence']:.4f}, "
          f"persistence {rt['mean_chronic_persistence']:.4f}", flush=True)

    rows = []
    for d in sorted(Path(a.cohorts).iterdir()):
        f = d / "synth.csv"
        if not f.exists():
            continue
        m = re.match(r"K(\d+)_(\w+?)_(\w+)_s(\d+)", d.name)
        if not m:
            continue
        # The decode family is in the directory name and was being dropped, so
        # the only way to tell the K=1 arms apart downstream was to sort on a
        # result column. Every other per-K file carries it; so does this one now.
        K, family, seed = int(m.group(1)), m.group(3), int(m.group(4))
        syn = pd.read_csv(f)
        syn[code_col] = syn[code_col].map(cm._parse_codes)
        stx = temporal_stats(syn, sk, si, code_col, num_cols)
        row = {"K": K, "family": family, "gen_seed": seed, "dataset": a.dataset,
               "mean_visits_per_patient": stx["mean_visits_per_patient"],
               "frac_multivisit": stx["frac_multivisit"],
               "visits_ks_vs_real": float(st.ks_2samp(stx["n_visits"],
                                                      rt["n_visits"]).statistic),
               "code_recurrence_syn": stx["mean_code_recurrence"],
               "code_recurrence_real": rt["mean_code_recurrence"],
               "chronic_persistence_syn": stx["mean_chronic_persistence"],
               "chronic_persistence_real": rt["mean_chronic_persistence"]}
        if stx["gaps"].size and rt["gaps"].size:
            row["intervisit_gap_ks"] = float(st.ks_2samp(stx["gaps"], rt["gaps"]).statistic)
            row["intervisit_gap_mean_syn"] = float(stx["gaps"].mean())
            row["intervisit_gap_mean_real"] = float(rt["gaps"].mean())
        row.update(field_stats(real, syn, num_cols, cat_cols))
        rows.append(row)
        print(f"[e26/27] K={K:<3} s{seed} visitsKS={row['visits_ks_vs_real']:.4f} "
              f"recur={row['code_recurrence_syn']:.4f} "
              f"persist={row['chronic_persistence_syn']:.4f}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows).sort_values(["K", "family", "gen_seed"])
    res.to_csv(out, index=False)

    num_ks = [c for c in res.columns if c.startswith("num_") and c.endswith("_ks")]
    cat_l1 = [c for c in res.columns if c.startswith("cat_") and c.endswith("_l1")]
    agg = {"visits_ks_vs_real": "mean", "code_recurrence_syn": "mean",
           "chronic_persistence_syn": "mean"}
    agg.update({c: "mean" for c in num_ks + cat_l1})
    if "intervisit_gap_ks" in res:
        agg["intervisit_gap_ks"] = "mean"
    g = res.groupby("K").agg(agg)
    print("\n[e26/E2.7] per-K  (all of these are cross-visit or non-code, so K must NOT move them)")
    print(g.to_string(float_format=lambda x: f"{x:.4f}"))
    spread = {c: float(g[c].max() - g[c].min()) for c in g.columns}
    worst = max(spread, key=lambda k: abs(spread[k]))
    print(f"\n[e26/27] largest movement across K: {worst} = {spread[worst]:+.4f} "
          f"(E0.8 wants ~0)")
    print(f"[e26/27] real recurrence {rt['mean_code_recurrence']:.4f} vs synthetic "
          f"{res.code_recurrence_syn.mean():.4f}; real persistence "
          f"{rt['mean_chronic_persistence']:.4f} vs synthetic "
          f"{res.chronic_persistence_syn.mean():.4f}"
          f"  <-- a LEVEL gap here is a fidelity finding, not a K finding")
    print(f"[e26/27] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
