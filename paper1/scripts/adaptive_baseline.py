"""plan5 Part 4 -- score the confidence-adaptive baseline against the rule.

E2.8 produces, per corpus, a (realised steps, phi) curve for a schedule that
picks its block size at inference from the model's own confidence. Two questions
the paper needs answered, and one table row.

**Q1 -- at matched realised steps, does adapting beat a fixed schedule?**
Compared on MIMIC-III, where E2.8 runs both arms into the same cohort size. The
fixed-K curve is interpolated in log-steps to each adaptive arm's realised mean,
so the two are read at the same spend.

**Q2 -- does the rule's predicted K land where adaptive lands?** The rule says
3.97 steps at m = 11.82. We report the tau whose realised spend matches that,
and what each schedule buys there.

**The table row.** ``confidence-adaptive, tau tuned on held-out`` is scored the
way every other rule in Section 4.2 is scored: leave one corpus out, choose tau
on the other three by minimising log-error against their measured budgets, apply
it to the held-out corpus, and report held-out rmse(log) and the median ratio of
what it spends to what that corpus needs.

    conda run -n longehr python paper1/scripts/adaptive_baseline.py \
        --sweeps 'results/eval/paper1_iclr/e28_adaptive_*.csv' \
        --out results/eval/paper1_iclr/e28_summary.json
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

EVAL = REPO / "results" / "eval" / "paper1_iclr"
PRETTY = {"mimic": "MIMIC-III", "mimic_iv": "MIMIC-IV", "eicu": "eICU",
          "synthea_covid_10k": "Synthea-COVID"}
CORPUS_M = {"mimic": 11.82, "mimic_iv": 9.99, "eicu": 4.04,
            "synthea_covid_10k": 2.14}
# The measured co-occurrence budgets and the printed rule are read from disk
# (plan6 pass 2), so this script follows whatever protocol wrote them; they used
# to be hard-coded fitted values (3.74 / 3.09 / 2.33 / 2.19 and 1.38 m^0.43).
MEASURED_K95 = {}
RULE_A = RULE_B = float("nan")


def load_measured(path):
    d = pd.read_csv(path)
    return {r.dataset: float(r.K95_phi) for r in d.itertuples() if r.dataset in PRETTY}


def load_rule(path):
    f = json.loads(Path(path).read_text())
    return float(f["a"]), float(f["b"])


def agg(df):
    """Mean over generation seeds, one row per arm."""
    return (df.groupby(["schedule", "setting"])
              .agg(steps=("steps_mean", "mean"),
                   phi=("cooccur_pearson_phi", "mean"),
                   phi_sd=("cooccur_pearson_phi", "std"),
                   prev=("prevalence_pearson", "mean"),
                   n=("cooccur_pearson_phi", "size"))
              .reset_index().sort_values("steps"))


def matched_comparison(a):
    """Q1: adaptive vs fixed-K read at the same realised spend."""
    fx = a[a.schedule == "fixed"].sort_values("steps")
    ad = a[a.schedule == "adaptive"].sort_values("steps")
    if fx.empty or ad.empty:
        return None
    lo, hi = fx.steps.min(), fx.steps.max()
    inside = ad[(ad.steps >= lo) & (ad.steps <= hi)]
    fixed_at = np.interp(np.log(inside.steps), np.log(fx.steps), fx.phi)
    delta = inside.phi.to_numpy() - fixed_at
    print("\n=== Q1: at matched realised steps ===")
    print(f"{'tau':>7s} {'steps':>7s} {'phi(adaptive)':>14s} {'phi(fixed)':>11s} {'delta':>8s}")
    for (_, r), f, d in zip(inside.iterrows(), fixed_at, delta):
        print(f"{r.setting:7.3f} {r.steps:7.2f} {r.phi:14.4f} {f:11.4f} {d:+8.4f}")
    seed_sd = float(a.phi_sd.median())
    print(f"\n  mean delta {delta.mean():+.4f}, best {delta.max():+.4f}, "
          f"worst {delta.min():+.4f}")
    print(f"  median seed SD across arms: {seed_sd:.4f} "
          f"-> best gain is {abs(delta.max()) / seed_sd:.1f} seed SD")
    return {"tau": inside.setting.tolist(), "steps": inside.steps.tolist(),
            "phi_adaptive": inside.phi.tolist(),
            "phi_fixed_interp": fixed_at.tolist(),
            "delta": delta.tolist(), "delta_mean": float(delta.mean()),
            "delta_best": float(delta.max()), "delta_worst": float(delta.min()),
            "seed_sd": seed_sd}


def knee_split(matched, k95):
    """Mean matched-steps gap from the measured budget upward, and the gap at
    the arm nearest 1.2 realised steps (the sub-knee point the appendix quotes)."""
    st = np.asarray(matched["steps"]); de = np.asarray(matched["delta"])
    above = de[st >= k95]
    j = int(np.argmin(np.abs(np.log(st) - np.log(1.2))))
    return {"delta_mean_from_knee_up": float(above.mean()) if above.size else float("nan"),
            "n_from_knee_up": int(above.size), "knee": float(k95),
            "sub_knee_steps": float(st[j]), "sub_knee_delta": float(de[j])}


def at_the_rule(a, m):
    """Q2: what happens at the spend the rule predicts?"""
    pred = RULE_A * m ** RULE_B
    fx = a[a.schedule == "fixed"].sort_values("steps")
    ad = a[a.schedule == "adaptive"].sort_values("steps")
    phi_fx = float(np.interp(np.log(pred), np.log(fx.steps), fx.phi)) if len(fx) else np.nan
    phi_ad = float(np.interp(np.log(pred), np.log(ad.steps), ad.phi)) if len(ad) else np.nan
    tau_at = float(np.interp(np.log(pred), np.log(ad.steps), ad.setting)) if len(ad) else np.nan
    print(f"\n=== Q2: at the rule's predicted spend ({pred:.2f} steps, m={m}) ===")
    print(f"  fixed-K schedule    phi = {phi_fx:.4f}")
    print(f"  confidence-adaptive phi = {phi_ad:.4f}   (tau ~ {tau_at:.4f})")
    print(f"  difference {phi_ad - phi_fx:+.4f}")
    return {"predicted_steps": float(pred), "phi_fixed": phi_fx,
            "phi_adaptive": phi_ad, "tau_at_rule": tau_at,
            "delta": float(phi_ad - phi_fx)}


def loco_row(per_corpus):
    """The table row: tau tuned leave-one-corpus-out, scored like every other rule."""
    corpora = sorted(per_corpus)
    # Candidate thresholds are the ones every corpus swept, so a tau chosen on
    # three corpora can always be applied to the fourth.
    taus = sorted(set.intersection(*[set(v.setting) for v in per_corpus.values()]))
    preds, ratios, chosen = {}, [], {}
    for held in corpora:
        best, best_err = None, np.inf
        for t in taus:
            errs = []
            for c in corpora:
                if c == held:
                    continue
                v = per_corpus[c]
                row = v[np.isclose(v.setting, t)]
                if row.empty:
                    errs = None
                    break
                errs.append(np.log(float(row.steps.iloc[0])) - np.log(MEASURED_K95[c]))
            if errs:
                e = float(np.sqrt(np.mean(np.square(errs))))
                if e < best_err:
                    best, best_err = t, e
        v = per_corpus[held]
        row = v[np.isclose(v.setting, best)]
        spend = float(row.steps.iloc[0])
        preds[held] = spend
        ratios.append(spend / MEASURED_K95[held])
        chosen[held] = best
    errs = [np.log(preds[c]) - np.log(MEASURED_K95[c]) for c in corpora]
    rmse = float(np.sqrt(np.mean(np.square(errs))))
    worst = float(max(abs(e) for e in errs))
    med = float(np.median(ratios))
    print("\n=== the table row: confidence-adaptive, tau tuned leave-one-corpus-out ===")
    print(f"{'held-out corpus':16s} {'tau*':>7s} {'spends':>8s} {'needs':>7s} {'ratio':>7s}")
    for c in corpora:
        print(f"{PRETTY[c]:16s} {chosen[c]:7.3f} {preds[c]:8.2f} "
              f"{MEASURED_K95[c]:7.2f} {preds[c] / MEASURED_K95[c]:7.2f}")
    print(f"\n  held-out rmse(log) = {rmse:.3f}   worst corpus = {worst:.3f}   "
          f"median step ratio = {med:.2f}")
    print("  (compare the rule / best constant / always-autoregress rows of "
          "e16_e17_law.json, E1.7_loco)")
    return {"tau_star": chosen, "spends": preds, "rmse_log": rmse,
            "worst": worst, "median_ratio": med}


def oracle_row(per_corpus):
    """The last row of the rules table: tau tuned on the target corpus itself.

    Per corpus, the adaptive arm whose realised steps are closest in log to that
    corpus's measured budget. Not a rule (it reads the answer off the corpus it
    is scored on); printed as the ceiling adaptation reaches.
    """
    corpora = sorted(per_corpus)
    chosen, spends, errs, ratios = {}, {}, [], []
    for c in corpora:
        v = per_corpus[c]
        e = np.abs(np.log(v.steps.to_numpy(float)) - np.log(MEASURED_K95[c]))
        i = int(np.argmin(e))
        chosen[c] = float(v.setting.iloc[i]); spends[c] = float(v.steps.iloc[i])
        errs.append(np.log(spends[c]) - np.log(MEASURED_K95[c]))
        ratios.append(spends[c] / MEASURED_K95[c])
    rmse = float(np.sqrt(np.mean(np.square(errs))))
    worst = float(max(abs(e) for e in errs))
    med = float(np.median(ratios))
    taus = np.array(list(chosen.values()))
    print("\n=== the oracle row: tau tuned on the target corpus ===")
    for c in corpora:
        print(f"{PRETTY[c]:16s} tau*={chosen[c]:6.3f} spends {spends[c]:6.2f} "
              f"needs {MEASURED_K95[c]:6.2f} ratio {spends[c] / MEASURED_K95[c]:5.2f}")
    print(f"  rmse(log) = {rmse:.3f}   worst = {worst:.3f}   median ratio = {med:.2f}   "
          f"tau* range {taus.max() / taus.min():.0f}-fold")
    return {"tau_star": chosen, "spends": spends, "rmse_log": rmse, "worst": worst,
            "median_ratio": med, "tau_range_fold": float(taus.max() / taus.min())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweeps", nargs="+",
                    default=[str(REPO / "results/eval/paper1_iclr/e28_adaptive_*.csv")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--budgets", default=str(EVAL / "c9_instrument_corpus.csv"),
                    help="measured per-corpus co-occurrence budgets (K95_phi)")
    ap.add_argument("--rule", default=str(REPO / "paper1/images/fig2_law_fit.json"),
                    help="the printed rule's a and b")
    a = ap.parse_args(argv)
    global MEASURED_K95, RULE_A, RULE_B
    MEASURED_K95 = load_measured(a.budgets)
    RULE_A, RULE_B = load_rule(a.rule)
    print(f"[e28] measured budgets {MEASURED_K95}; rule {RULE_A:.4f} m^{RULE_B:.4f}")

    files = sorted({f for p in a.sweeps for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no sweep CSVs matched {a.sweeps}")

    # Group by the CSV's own `dataset` column rather than the filename, so a
    # corpus whose fixed-K and adaptive arms were swept in separate runs is
    # reassembled into one frame. Subsampled runs carry realised steps only:
    # their cohort size differs, and this paper never compares phi across
    # cohort sizes.
    raw = {}
    for f in files:
        d = pd.read_csv(f)
        sub = bool(d.get("subsampled", pd.Series([False])).any())
        for ds, g in d.groupby("dataset"):
            raw.setdefault(ds, []).append((g, sub, Path(f).name))

    per_corpus, both_arms = {}, {}
    for ds, parts in raw.items():
        fulls = [g for g, s, _ in parts if not s]
        subs = [g for g, s, _ in parts if s]
        src = ", ".join(n for _, _, n in parts)
        d = agg(pd.concat(fulls, ignore_index=True)) if fulls else pd.DataFrame()
        if len(d):
            print(f"\n[e28] {PRETTY.get(ds, ds)}: {len(d)} arms "
                  f"({int((d.schedule == 'adaptive').sum())} adaptive)  [{src}]")
            print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        # tau -> steps for the LOCO row: prefer the full-cohort run, fall back to
        # a subsampled one, which measures realised steps just as well
        ad = d[d.schedule == "adaptive"] if len(d) else pd.DataFrame()
        if not len(ad) and subs:
            s = agg(pd.concat(subs, ignore_index=True))
            ad = s[s.schedule == "adaptive"]
            print(f"\n[e28] {PRETTY.get(ds, ds)}: SUBSAMPLED steps only, "
                  f"{len(ad)} adaptive arms [{src}]")
        if len(ad):
            per_corpus[ds] = ad
        if len(d) and set(d.schedule) >= {"fixed", "adaptive"}:
            both_arms[ds] = d

    out = {"measured_budgets": MEASURED_K95, "rule": {"a": RULE_A, "b": RULE_B},
           "per_corpus_arms": {k: v.to_dict("records") for k, v in per_corpus.items()}}
    # MIMIC-III keeps the top-level keys the traceability table names; every
    # corpus with both arms (MIMIC-III and eICU) gets the same three readings.
    out["matched_by_corpus"], out["at_rule_by_corpus"], out["knee_by_corpus"] = {}, {}, {}
    for ds, d in both_arms.items():
        print(f"\n[e28] ---- {PRETTY.get(ds, ds)}: both schedules ----")
        mt = matched_comparison(d)
        out["matched_by_corpus"][ds] = mt
        out["at_rule_by_corpus"][ds] = at_the_rule(d, CORPUS_M[ds])
        if mt and ds in MEASURED_K95:
            ks = knee_split(mt, MEASURED_K95[ds])
            out["knee_by_corpus"][ds] = ks
            print(f"  from the knee ({ks['knee']:.2f}) upward: mean delta "
                  f"{ks['delta_mean_from_knee_up']:+.4f} over {ks['n_from_knee_up']} arms; "
                  f"sub-knee arm at {ks['sub_knee_steps']:.2f} steps: {ks['sub_knee_delta']:+.4f}")
    if "mimic" in both_arms:
        out["matched"] = out["matched_by_corpus"]["mimic"]
        out["at_rule"] = out["at_rule_by_corpus"]["mimic"]
    if set(per_corpus) >= set(MEASURED_K95):
        out["loco_row"] = loco_row(per_corpus)
        out["oracle_row"] = oracle_row(per_corpus)
    else:
        print(f"\n[e28] only {sorted(per_corpus)} present; "
              f"skipping the leave-one-corpus-out row")

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=float))
    print(f"\n[e28] wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
