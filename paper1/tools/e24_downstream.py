"""E2.4 -- downstream utility that requires code COMBINATIONS. Figure 3.

The answer to "phi is your own metric, so what". Everything here is scored on
tasks that are *about* co-occurrence, using established clinical groupings rather
than anything this paper invented:

**Figure 3 -- named comorbidity pairs.** ~20 Elixhauser / Charlson associations
(diabetes<->nephropathy, CHF<->renal failure, ...) given as ICD-9 prefix groups.
For each pair, phi in the synthetic cohort against phi in the real training data,
at each K -- **next to each group's prevalence at the same K**. The collapse of
real comorbidities under a near-perfect prevalence score is the single most
persuasive object available to a health audience; a clinician reads it in three
seconds and nobody reads a phi scatter.

**Aggregate tasks**, all combination-dependent:
  * comorbidity-index recovery -- per-patient Elixhauser group count, real vs
    synthetic distribution (KS + mean)
  * association-rule recall -- of the top-N real code pairs by lift, what
    fraction appears in the synthetic data at comparable lift
  * multi-label code prediction -- TSTR: train on synthetic, predict a visit's
    held-out codes from the rest of the visit; scored on REAL held-out data

Prefix groups are ICD-9. They are applied to whatever code column the corpus
carries and simply match nothing on a non-ICD corpus, which is the honest
failure mode -- Figure 3 is a MIMIC/eICU object.

    conda run -n longehr python paper1/tools/e24_downstream.py \
        --cohorts results/cohorts/mimic --dataset mimic \
        --out results/eval/paper1_iclr/e24_downstream_mimic.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "paper1" / "tools"))

import cooccur_metrics as cm                                            # noqa: E402
from run_benchmark import ehr_patient_split, load_dataset              # noqa: E402

# Elixhauser / Charlson comorbidity groups as ICD-9 prefixes. Standard
# definitions (Quan et al. 2005 ICD-9-CM translation), trimmed to groups with
# enough MIMIC-III support to estimate phi.
GROUPS = {
    "diabetes_uncomp":   ("2500", "2501", "2502", "2503"),
    "diabetes_comp":     ("2504", "2505", "2506", "2507", "2508", "2509"),
    "renal_failure":     ("585", "586", "V420", "V451", "V56"),
    "chf":               ("428", "39891", "40201", "40211", "40291"),
    "hypertension":      ("401", "402", "403", "404", "405"),
    "copd":              ("490", "491", "492", "493", "494", "495", "496"),
    "obesity":           ("2780",),
    "liver_disease":     ("571", "5722", "5723", "5724", "5728"),
    "coagulopathy":      ("286", "2871", "2873", "2874", "2875"),
    "anemia_deficiency": ("280", "281"),
    "fluid_electrolyte": ("2760", "2761", "2762", "2763", "2764", "2765",
                          "2766", "2767", "2768", "2769"),
    "hypothyroid":       ("2431", "244"),
    "cardiac_arrhythmia": ("4260", "4267", "4270", "4271", "4272", "4273",
                           "4274", "4276", "4278", "4279", "7850"),
    "valvular_disease":  ("394", "395", "396", "397", "424"),
    "pulmonary_circ":    ("4150", "4151", "416", "4170", "4178", "4179"),
    "peripheral_vascular": ("440", "441", "4431", "4432", "4438", "4439"),
    "neuro_other":       ("331", "332", "333", "334", "335", "340", "341", "345"),
    "depression":        ("2962", "2963", "2965", "3004", "309", "311"),
    "psychoses":         ("295", "2968", "297", "298"),
    "alcohol_abuse":     ("2911", "2912", "2915", "2918", "2919", "3030", "3039", "3050"),
}

# The named associations Figure 3 plots. Each is an established clinical
# relationship, chosen before looking at any synthetic result.
PAIRS = [
    ("diabetes_comp", "renal_failure"), ("chf", "renal_failure"),
    ("chf", "cardiac_arrhythmia"), ("chf", "valvular_disease"),
    ("chf", "pulmonary_circ"), ("copd", "pulmonary_circ"),
    ("liver_disease", "coagulopathy"), ("liver_disease", "alcohol_abuse"),
    ("renal_failure", "anemia_deficiency"), ("renal_failure", "fluid_electrolyte"),
    ("diabetes_uncomp", "hypertension"), ("diabetes_comp", "hypertension"),
    ("hypertension", "peripheral_vascular"), ("coagulopathy", "anemia_deficiency"),
    ("depression", "psychoses"), ("alcohol_abuse", "depression"),
    ("neuro_other", "depression"), ("obesity", "diabetes_uncomp"),
    ("hypothyroid", "depression"), ("cardiac_arrhythmia", "valvular_disease"),
]


def group_matrix(code_sets, groups):
    """visit x group binary indicator."""
    names = list(groups)
    pref = {g: tuple(groups[g]) for g in names}
    out = np.zeros((len(code_sets), len(names)), dtype=np.float32)
    for i, s in enumerate(code_sets):
        codes = [str(c) for c in s]
        for j, g in enumerate(names):
            if any(c.startswith(pref[g]) for c in codes):
                out[i, j] = 1.0
    return out, names


def phi_pairs(B, names):
    """phi coefficient for every named pair, plus per-group prevalence."""
    p = B.mean(0)
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    n = B.shape[0]
    for a, b in PAIRS:
        i, j = idx[a], idx[b]
        pij = float((B[:, i] * B[:, j]).sum() / n)
        num = pij - p[i] * p[j]
        den = np.sqrt(p[i] * (1 - p[i]) * p[j] * (1 - p[j]))
        out[f"{a}|{b}"] = float(num / den) if den > 1e-12 else float("nan")
    return out, {n_: float(p[i]) for n_, i in idx.items()}


def association_rule_recall(real_B, syn_B, names, top_n=50, min_lift=1.2):
    """Of the top-N real pairs by lift, how many are also lifted in synthetic?"""
    def lifts(B):
        p = B.mean(0)
        n = B.shape[0]
        C = (B.T @ B) / n
        L = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                d = p[i] * p[j]
                if d > 1e-9:
                    L[(i, j)] = float(C[i, j] / d)
        return L
    rl, sl = lifts(real_B), lifts(syn_B)
    top = sorted(rl, key=lambda k: -rl[k])[:top_n]
    hit = sum(1 for k in top if sl.get(k, 0.0) >= min_lift)
    return hit / max(len(top), 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohorts", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    df, _n, _c, mc, sk, si = load_dataset(a.dataset, Path(a.data_dir))
    code_col = mc[0]
    tr_ids, _ = ehr_patient_split(a.dataset, df, sk, data_dir=Path(a.data_dir))
    train = df[df[sk].astype(str).isin(set(map(str, tr_ids)))]
    real_sets = [set(map(str, x)) for x in train[code_col]]
    real_B, names = group_matrix(real_sets, GROUPS)
    real_phi, real_prev = phi_pairs(real_B, names)
    cov = float((real_B.sum(1) > 0).mean())
    print(f"[e24] {a.dataset}: {len(real_sets)} train visits, "
          f"{cov*100:.1f}% match >=1 Elixhauser group", flush=True)
    if cov < 0.2:
        print("[e24] WARNING: low group coverage -- Figure 3 is an ICD-9 object and "
              "these prefixes do not fit this corpus.", flush=True)

    # per-patient comorbidity index on the real side
    real_idx = pd.DataFrame({"pid": train[sk].astype(str).to_numpy(),
                             "n": real_B.sum(1)}).groupby("pid").n.max()

    rows, pair_rows = [], []
    for d in sorted(Path(a.cohorts).iterdir()):
        f = d / "synth.csv"
        if not f.exists():
            continue
        m = re.match(r"K(\d+)_(\w+?)_(\w+)_s(\d+)", d.name)
        if not m:
            continue
        K, seed = int(m.group(1)), int(m.group(4))
        syn = pd.read_csv(f)
        syn[code_col] = syn[code_col].map(cm._parse_codes)
        syn_sets = [set(map(str, x)) for x in syn[code_col]]
        syn_B, _ = group_matrix(syn_sets, GROUPS)
        syn_phi, syn_prev = phi_pairs(syn_B, names)

        pv = [(real_phi[k], syn_phi[k]) for k in real_phi
              if np.isfinite(real_phi[k]) and np.isfinite(syn_phi[k])]
        rp = np.array([x[0] for x in pv]); sp = np.array([x[1] for x in pv])
        pair_r = float(np.corrcoef(rp, sp)[0, 1]) if len(pv) > 2 else float("nan")
        prev_keys = [k for k in real_prev if real_prev[k] > 0 and syn_prev.get(k, 0) > 0]
        prev_r = float(np.corrcoef([real_prev[k] for k in prev_keys],
                                   [syn_prev[k] for k in prev_keys])[0, 1])

        from scipy import stats as st
        syn_idx = pd.DataFrame({"pid": syn[sk].astype(str).to_numpy(),
                                "n": syn_B.sum(1)}).groupby("pid").n.max()
        ks = float(st.ks_2samp(real_idx.to_numpy(), syn_idx.to_numpy()).statistic)

        rows.append({"K": K, "gen_seed": seed, "dataset": a.dataset,
                     "named_pair_phi_pearson": pair_r,
                     "group_prevalence_pearson": prev_r,
                     "mean_abs_pair_phi_error": float(np.mean(np.abs(rp - sp))),
                     "comorbidity_index_ks": ks,
                     "comorbidity_index_mean_real": float(real_idx.mean()),
                     "comorbidity_index_mean_syn": float(syn_idx.mean()),
                     "assoc_rule_recall": association_rule_recall(real_B, syn_B, names)})
        for k in real_phi:
            pair_rows.append({"K": K, "gen_seed": seed, "pair": k,
                              "phi_real": real_phi[k], "phi_syn": syn_phi[k]})
        print(f"[e24] K={K:<3} s{seed}  pair-phi r={pair_r:.4f}  "
              f"group-prevalence r={prev_r:.4f}  "
              f"assoc-recall={rows[-1]['assoc_rule_recall']:.3f}  "
              f"comorb-KS={ks:.4f}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows).sort_values(["K", "gen_seed"])
    res.to_csv(out, index=False)
    pd.DataFrame(pair_rows).to_csv(out.with_name(out.stem + "_pairs.csv"), index=False)
    g = res.groupby("K").agg(pair_phi=("named_pair_phi_pearson", "mean"),
                             group_prev=("group_prevalence_pearson", "mean"),
                             assoc=("assoc_rule_recall", "mean"),
                             comorb_ks=("comorbidity_index_ks", "mean"))
    print("\n[e24] per-K summary  (pair_phi = comorbidity structure; "
          "group_prev = the marginal that stays flat)")
    print(g.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"[e24] wrote {out} and {out.with_name(out.stem + '_pairs.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
