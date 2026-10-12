"""E1.9 -- history-window sweep, plus the E1.3b/c / E1.4 / E1.8 roll-ups.

**E1.9.** Answers "your result only holds because your context is weak" with a
measurement: R(K) and Q(1) at w in {0, 1, 2, all} previous visits. If Q(1) rises
as the window widens while the K axis flattens, the objection lands. If neither
moves, it doesn't.

⚠️ **Read the corpus before reading the result.** MIMIC-III has 1.32 visits per
patient and only **18.8 %** of patients have more than one visit, so 81 % of the
corpus has no history to window at any w -- the experiment is under-powered
there by construction, not by choice. MIMIC-IV (2.23 visits/patient, **41.4 %**
multi-visit) is the corpus that can actually answer the question, which is why
both are run and reported side by side.

The roll-ups cover the settings that are single points rather than ladders:
``mimic_roll3`` (E1.3b code-type), ``mimic_union`` (E1.3c -- a **separate
conditioning regime**, never pooled), ``mimic_v*`` (E1.4 V-ladder), and
``movielens`` (E1.8 non-EHR).

    conda run -n longehr python paper1/tools/e19_history_window.py \
        --out results/eval/paper1_iclr/e19_e14_rollup.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "scripts"))
sys.path.insert(0, str(REPO / "src"))
from make_iclr_figs import curve, read_budget                           # noqa: E402

PROTOCOL = "direct"


def summarise(path):
    d = pd.read_csv(path)
    d = d[(d.family == "categorical") & (d.decode_order == "random")]
    if not len(d):
        return None
    ks, phi, *_ = curve(d, "cooccur_pearson_phi")
    _, phiH, *_ = curve(d, "cooccur_pearson_phi_holdout")
    fit = read_budget(ks, phi, protocol=PROTOCOL)
    nll = d.groupby("K")["nll_per_code"].mean() if "nll_per_code" in d else None
    return {"K_max": int(ks[-1]), "K95": fit["K95"], "form": fit["winner"],
            "Q1_phi": float(phi[0]), "Qm_phi": float(phi[-1]),
            "range_phi": float(phi[-1] - phi[0]),
            "Q1_phi_holdout": float(phiH[0]), "Qm_phi_holdout": float(phiH[-1]),
            "nll_K1": float(nll.iloc[0]) if nll is not None and nll.notna().any() else None,
            "nll_Km": float(nll.iloc[-1]) if nll is not None and nll.notna().any() else None,
            "mean_codes_syn": float(d.mean_codes_syn.mean())}


def corpus_m(ds):
    from run_benchmark import ehr_patient_split, load_dataset
    df, _n, _c, mc, sk, _i = load_dataset(ds, REPO / "data")
    tr, _ = ehr_patient_split(ds, df, sk, data_dir=REPO / "data")
    sub = df[df[sk].astype(str).isin(set(map(str, tr)))]
    return float(sub[mc[0]].map(len).mean()), int(sub[mc[0]].map(len).max())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval-dir", default=str(REPO / "results/eval/paper1_iclr"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", choices=["direct", "fitted"], default="direct")
    a = ap.parse_args(argv)
    global PROTOCOL
    PROTOCOL = a.protocol
    ev = Path(a.eval_dir)
    report = {"protocol": a.protocol}

    # ---------------- E1.9 history window ----------------------------------
    hist = {}
    for corpus, full in (("mimic", "rk_mimic_random_s0.csv"),
                         ("mimic_iv", "rk_mimic_iv_random_s0.csv")):
        rows = []
        for w in (0, 1, 2):
            f = ev / f"rk_{corpus}_hw{w}_s0.csv"
            if f.exists():
                s = summarise(f)
                if s:
                    rows.append({"window": w, **s})
        f = ev / full
        if f.exists():
            s = summarise(f)
            if s:
                rows.append({"window": "all", **s})
        if rows:
            hist[corpus] = rows
    report["E1.9_history_window"] = hist

    print("=== E1.9  history-window sweep ===")
    for corpus, rows in hist.items():
        print(f"\n  {corpus}:")
        print(f"    {'w':>4} {'Q(1) phi':>10} {'Q(m) phi':>10} {'range':>8} "
              f"{'K95':>7} {'NLL(1)':>8} {'NLL(m)':>8}")
        for r in rows:
            print(f"    {str(r['window']):>4} {r['Q1_phi']:>10.4f} {r['Qm_phi']:>10.4f} "
                  f"{r['range_phi']:>8.4f} {r['K95']:>7.2f} "
                  f"{(r['nll_K1'] or float('nan')):>8.4f} "
                  f"{(r['nll_Km'] or float('nan')):>8.4f}")
        q1 = [r["Q1_phi"] for r in rows]
        k95 = [r["K95"] for r in rows]
        print(f"    -> Q(1) spread across windows = {max(q1)-min(q1):+.4f}; "
              f"K95 spread = {max(k95)-min(k95):+.2f}")

    # ------------- E1.3b / E1.3c / E1.4 / E1.8 roll-ups --------------------
    settings = {"mimic_roll3": "E1.3b code-type (ICD rolled to category)",
                "mimic_union": "E1.3c patient-level union (SEPARATE regime)",
                "movielens": "E1.8 non-EHR set corpus",
                "mimic_v32": "E1.4 V-ladder", "mimic_v128": "E1.4 V-ladder",
                "mimic_v512": "E1.4 V-ladder", "mimic_v2048": "E1.4 V-ladder",
                "mimic": "reference (full MIMIC-III)"}
    roll = []
    for ds, role in settings.items():
        f = ev / f"rk_{ds}_random_s0.csv"
        if not f.exists():
            continue
        s = summarise(f)
        if not s:
            continue
        m, mmax = corpus_m(ds)
        roll.append({"dataset": ds, "role": role, "m": m, "m_max": mmax, **s})
    report["rollup"] = roll

    print("\n=== E1.3b / E1.3c / E1.4 / E1.8 ===")
    print(f"  {'dataset':<14}{'m':>7}{'K95':>7}{'phi(1)':>9}{'phi(m)':>9}"
          f"{'phiH(m)':>9}  role")
    for r in sorted(roll, key=lambda x: x["m"]):
        print(f"  {r['dataset']:<14}{r['m']:>7.2f}{r['K95']:>7.2f}"
              f"{r['Q1_phi']:>9.4f}{r['Qm_phi']:>9.4f}{r['Qm_phi_holdout']:>9.4f}"
              f"  {r['role']}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    pd.DataFrame(roll).to_csv(out.with_suffix(".csv"), index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
