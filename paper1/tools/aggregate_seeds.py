"""Turn per-seed eval rows into honest dispersion + paired significance tests.

This is the replacement for `placeholder_std_ehr` / `placeholder_std_small`,
the two functions in `paper1/scripts/update_paper_tables.py` that manufactured
the submitted "±" as uniform random draws scaled by the point estimate
(seeded 43 for MIMIC, 44 for Synthea). Nothing here can invent a number: every
output is a function of values actually present in the input CSV, and a cell
with a single seed gets `sd = NaN` and `n_seeds = 1` rather than a made-up
spread.

INPUT
-----
`results/eval/aggregate_metrics.csv` as written by `src/eval.py`, which since
the R14 fix carries a `seed` column (read from each run's `config.json`
`kwargs.random_state`) and a `variant_base` column (the variant name with the
`__s<N>` replicate tag stripped). Rows produced before the fix, and any tree
re-aggregated from legacy directories, correctly report `seed = 0`.

OUTPUT
------
  <out-dir>/seed_summary.csv
      one row per (model, dataset, variant_base, metric) with
      n_seeds, mean, sd (ddof=1), sem, ci_lo, ci_hi (percentile bootstrap over
      seeds), seeds (the literal seed list that produced it).
  <out-dir>/seed_tests.csv
      one row per (model, dataset, metric, variant_a, variant_b) paired
      comparison over the seeds both variants share.

WHICH PAIRED TEST, AND WHY
--------------------------
Both candidate tests are *randomisation* tests over the n paired
per-seed differences, so both have the same hard floor on attainable p: they
enumerate 2^n sign assignments, and the smallest two-sided p is 2 / 2^n.

    n seeds:        3       4       5       6       7
    min two-sided p 0.250   0.125   0.0625  0.0312  0.0156

At the n = 3 seeds this protocol can afford, **no paired test can reach
p < 0.05 — not Wilcoxon signed-rank, not a permutation test, not anything.**
Reporting a Wilcoxon p of 0.25 for a real effect would be worse than useless:
it invites the reader to conclude "not significant" from an experiment with no
power. So:

  * The exact **sign-flip (paired permutation) test on the raw differences** is
    the default statistic. It is preferred over Wilcoxon signed-rank because it
    uses the difference magnitudes rather than only their ranks, which matters
    when n is tiny (with n = 3 the signed-rank statistic takes 4 distinct
    values total). Wilcoxon is still computed, exactly, for cross-checking.
  * Every test row carries `min_attainable_p` and `powered` (= min_attainable_p
    <= alpha). When `powered` is False the p-value is emitted but flagged, and
    `--require-power` drops those rows entirely.
  * The primary evidence at small n is therefore the **paired mean difference
    with its bootstrap CI** (`diff_mean`, `diff_ci_lo`, `diff_ci_hi`), not a
    p-value. That is what the tables should quote.

Holm-Bonferroni correction is applied within each (model, dataset, metric)
family of variant comparisons.

REUSED PRIOR ART
----------------
`bootstrap_ci`, `holm_bonferroni` and `_rankdata` are imported from
`paper2/old/figures/stat_rigor.py` rather than reimplemented — that module
already carries the scipy-free percentile bootstrap, the step-down correction
with monotonicity enforcement, and the tie-aware average-rank helper, all with
self-tests. The exact-enumeration idea and the "min attainable p" reporting
convention come from its `exact_permutation_pvalue`; the statistic here is
different (paired sign-flips over seeds, not k! permutations of a ranking), so
it is implemented locally against the same conventions.

USAGE
-----
    conda run -n longehr python paper1/tools/aggregate_seeds.py
    conda run -n longehr python paper1/tools/aggregate_seeds.py \
        --datasets mimic --models seqsyntab \
        --metrics Prevalence_Pearson MLE_Synth_Accuracy MIA_Accuracy nnaar
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

# Prior art: scipy-free bootstrap CI / Holm-Bonferroni / average ranks.
_STAT_RIGOR_DIR = REPO_ROOT / "paper2" / "old" / "figures"
if str(_STAT_RIGOR_DIR) not in sys.path:
    sys.path.insert(0, str(_STAT_RIGOR_DIR))
try:
    from stat_rigor import _rankdata, bootstrap_ci, holm_bonferroni  # noqa: E402
except ImportError as e:  # pragma: no cover - explicit, actionable failure
    raise SystemExit(
        f"aggregate_seeds.py reuses {_STAT_RIGOR_DIR / 'stat_rigor.py'} "
        f"(bootstrap_ci / holm_bonferroni / _rankdata) but could not import it: {e}"
    ) from e


DEFAULT_CSV = REPO_ROOT / "results" / "eval" / "aggregate_metrics.csv"
DEFAULT_OUT = REPO_ROOT / "results" / "eval"

# Metrics the paper1 EHR tables quote. Anything numeric in the CSV can be
# requested with --metrics; this is only the default set.
DEFAULT_METRICS = [
    "Prevalence_Pearson",
    "Prevalence_Jaccard",
    "Prevalence_R2",
    "MLE_Synth_Accuracy",
    "MLE_Difference",
    "MIA_Accuracy",
    "MIA_F1",
    "nnaar",
    "Privacy_Score",
    "Shapes",
    "Trends",
    "LSTM_Classifier_Efficacy",
]

# Columns that identify a row rather than measure it.
_ID_COLS = {"model", "dataset", "variant", "variant_base", "seed", "flow",
            "icd_bottom_pct", "elapsed_sec"}


# --------------------------------------------------------------------------- #
# Exact paired randomisation tests over seeds
# --------------------------------------------------------------------------- #
def _enumerate_signs(n):
    """All 2^n +/-1 vectors of length n. Only called for n <= _MAX_EXACT_N."""
    for bits in itertools.product((1.0, -1.0), repeat=n):
        yield bits


_MAX_EXACT_N = 22  # 2^22 = 4.2M sign vectors; beyond this, Monte-Carlo.


def exact_sign_flip_pvalue(diffs, alternative="two-sided", n_mc=20000, seed=0):
    """Exact paired permutation (sign-flip) test on per-seed differences.

    Null: each paired difference is equally likely to have had its sign
    reversed (i.e. the two variants are exchangeable within a seed). The test
    statistic is the mean difference. For n <= 22 all 2^n sign assignments are
    enumerated, so the p-value is exact; above that it is Monte-Carlo.

    Returns a dict with the observed mean, the p-value, and — the point of
    this whole module — `min_attainable_p`, the smallest p the design could
    possibly produce, so a non-significant result at tiny n is never mistaken
    for evidence of no effect.
    """
    d = [float(x) for x in diffs if x is not None and not math.isnan(float(x))]
    n = len(d)
    if n == 0:
        return {"stat": float("nan"), "p_value": float("nan"), "n": 0,
                "exact": False, "min_attainable_p": float("nan")}
    obs = sum(d) / n
    # A two-sided test needs both the +obs and -obs tails; a one-sided test
    # only one. Hence 2/2^n vs 1/2^n.
    min_p = (2.0 if alternative == "two-sided" else 1.0) / (2.0 ** n)
    if all(x == 0.0 for x in d):
        return {"stat": 0.0, "p_value": 1.0, "n": n, "exact": True,
                "min_attainable_p": min(1.0, min_p)}

    def _extreme(m):
        if alternative == "two-sided":
            return abs(m) >= abs(obs) - 1e-12
        if alternative == "greater":
            return m >= obs - 1e-12
        return m <= obs + 1e-12

    if n <= _MAX_EXACT_N:
        count = sum(1 for s in _enumerate_signs(n)
                    if _extreme(sum(si * di for si, di in zip(s, d)) / n))
        return {"stat": obs, "p_value": count / (2.0 ** n), "n": n,
                "exact": True, "min_attainable_p": min(1.0, min_p)}
    rng = np.random.default_rng(seed)
    arr = np.asarray(d)
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    means = (signs * arr).mean(axis=1)
    hits = (np.abs(means) >= abs(obs) - 1e-12 if alternative == "two-sided"
            else means >= obs - 1e-12 if alternative == "greater"
            else means <= obs + 1e-12)
    # +1 smoothing so a Monte-Carlo p is never exactly 0.
    return {"stat": obs, "p_value": (hits.sum() + 1) / (n_mc + 1), "n": n,
            "exact": False, "min_attainable_p": min(1.0, min_p)}


def wilcoxon_signed_rank(diffs, alternative="two-sided"):
    """Exact Wilcoxon signed-rank p-value, scipy-free, via sign enumeration.

    Zero differences are dropped (Wilcoxon's standard handling), which lowers
    the effective n and therefore *raises* min_attainable_p — reported so the
    caller can see it. Reuses `stat_rigor._rankdata` for tie-aware average
    ranks. Provided as a cross-check on `exact_sign_flip_pvalue`; the
    sign-flip test is the one the tables should quote, because at n = 3 the
    signed-rank statistic can only take a handful of values.
    """
    d = [float(x) for x in diffs
         if x is not None and not math.isnan(float(x)) and float(x) != 0.0]
    n = len(d)
    if n == 0:
        return {"stat": float("nan"), "p_value": float("nan"), "n": 0,
                "exact": False, "min_attainable_p": float("nan")}
    ranks = _rankdata([abs(x) for x in d])
    signed = [r if x > 0 else -r for r, x in zip(ranks, d)]
    obs = sum(s for s in signed if s > 0)          # W+
    total = sum(ranks)
    min_p = (2.0 if alternative == "two-sided" else 1.0) / (2.0 ** n)
    if n > _MAX_EXACT_N:
        return {"stat": obs, "p_value": float("nan"), "n": n, "exact": False,
                "min_attainable_p": min(1.0, min_p)}
    count = 0
    for s in _enumerate_signs(n):
        wp = sum(r for si, r in zip(s, ranks) if si > 0)
        if alternative == "two-sided":
            # Two-sided: as or more extreme than obs in either tail of W+,
            # whose null distribution is symmetric about total/2.
            if abs(wp - total / 2.0) >= abs(obs - total / 2.0) - 1e-12:
                count += 1
        elif alternative == "greater":
            if wp >= obs - 1e-12:
                count += 1
        else:
            if wp <= obs + 1e-12:
                count += 1
    return {"stat": obs, "p_value": count / (2.0 ** n), "n": n, "exact": True,
            "min_attainable_p": min(1.0, min_p)}


# --------------------------------------------------------------------------- #
# Summary: mean +/- sd + bootstrap CI per (model, dataset, variant_base, metric)
# --------------------------------------------------------------------------- #
def summarize(df, metrics, n_boot=10000, alpha=0.05):
    rows = []
    for (model, dataset, vbase), g in df.groupby(
            ["model", "dataset", "variant_base"], sort=True):
        g = g.sort_values("seed")
        for metric in metrics:
            if metric not in g.columns:
                continue
            vals = pd.to_numeric(g[metric], errors="coerce")
            keep = vals.notna()
            vals = vals[keep].tolist()
            seeds = g.loc[keep, "seed"].astype(int).tolist()
            if not vals:
                continue
            n = len(vals)
            if n != len(set(seeds)):
                raise ValueError(
                    f"{model}/{dataset}/{vbase}/{metric}: duplicate seeds "
                    f"{seeds} — two rows claim the same replicate, so a 'std "
                    f"across seeds' would be meaningless. Fix the input CSV.")
            # sd is only defined for n >= 2. NaN here is the whole point: it
            # propagates to the table as "no error bar", never as a guess.
            sd = float(np.std(vals, ddof=1)) if n >= 2 else float("nan")
            sem = sd / math.sqrt(n) if n >= 2 else float("nan")
            ci = (bootstrap_ci(vals, n_boot=n_boot, alpha=alpha, seed=0)
                  if n >= 2 else {"lo": float("nan"), "hi": float("nan")})
            rows.append({
                "model": model, "dataset": dataset, "variant_base": vbase,
                "metric": metric, "n_seeds": n,
                "mean": float(np.mean(vals)), "sd": sd, "sem": sem,
                "ci_lo": float(ci["lo"]), "ci_hi": float(ci["hi"]),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
                "seeds": ";".join(str(s) for s in seeds),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Paired variant-vs-variant tests over shared seeds
# --------------------------------------------------------------------------- #
def paired_tests(df, metrics, reference=None, alpha=0.05, n_boot=10000):
    """Paired comparisons across variants, within (model, dataset, metric).

    Pairing is on `seed`: only seeds where BOTH variants have a finite value
    contribute, which is what makes the difference a within-replicate
    contrast rather than a comparison of two independent means.

    `reference` (a variant_base) restricts comparisons to <ref> vs everything
    else; otherwise all unordered variant pairs are tested.
    """
    out = []
    for (model, dataset), g in df.groupby(["model", "dataset"], sort=True):
        for metric in metrics:
            if metric not in g.columns:
                continue
            # seed -> value, per variant
            per_variant = {}
            for vbase, gv in g.groupby("variant_base", sort=True):
                s = pd.Series(
                    pd.to_numeric(gv[metric], errors="coerce").values,
                    index=gv["seed"].astype(int).values).dropna()
                if len(s):
                    per_variant[vbase] = s
            names = sorted(per_variant)
            if reference is not None:
                if reference not in per_variant:
                    continue
                pairs = [(reference, b) for b in names if b != reference]
            else:
                pairs = list(itertools.combinations(names, 2))

            family = {}
            fam_rows = []
            for a, b in pairs:
                sa, sb = per_variant[a], per_variant[b]
                shared = sorted(set(sa.index) & set(sb.index))
                if not shared:
                    continue
                d = [float(sa[s] - sb[s]) for s in shared]
                n = len(d)
                perm = exact_sign_flip_pvalue(d, "two-sided")
                wil = wilcoxon_signed_rank(d, "two-sided")
                ci = (bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=0)
                      if n >= 2 else {"lo": float("nan"), "hi": float("nan")})
                key = f"{a}|{b}"
                family[key] = perm["p_value"]
                fam_rows.append({
                    "model": model, "dataset": dataset, "metric": metric,
                    "variant_a": a, "variant_b": b,
                    "n_paired_seeds": n,
                    "seeds": ";".join(str(s) for s in shared),
                    "diff_mean": float(np.mean(d)),
                    "diff_sd": float(np.std(d, ddof=1)) if n >= 2 else float("nan"),
                    "diff_ci_lo": float(ci["lo"]), "diff_ci_hi": float(ci["hi"]),
                    "perm_p": perm["p_value"],
                    "perm_exact": perm["exact"],
                    "wilcoxon_W": wil["stat"],
                    "wilcoxon_p": wil["p_value"],
                    "wilcoxon_n_nonzero": wil["n"],
                    "min_attainable_p": perm["min_attainable_p"],
                    # False => the design CANNOT produce a significant result
                    # at this alpha no matter how large the true effect is.
                    "powered": bool(perm["min_attainable_p"] <= alpha),
                    "_key": key,
                })
            if not fam_rows:
                continue
            corrected = holm_bonferroni(family)
            for r in fam_rows:
                r["perm_p_holm"] = corrected[r.pop("_key")]
                out.append(r)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def load(csv_path, models=None, datasets=None, variants=None,
         include_strata=False):
    df = pd.read_csv(csv_path)
    for col in ("model", "dataset", "variant"):
        if col not in df.columns:
            raise SystemExit(f"{csv_path}: missing required column {col!r}")
    if "seed" not in df.columns:
        raise SystemExit(
            f"{csv_path} has no `seed` column, so this script cannot tell "
            "replicates apart — and it will not assume one.\n"
            "src/eval.py writes `seed` and `variant_base` since the paper1 R14 "
            "fix. Refresh the CSV in place without re-evaluating anything:\n"
            "    conda run -n longehr python src/eval.py --data-dir data "
            "--results-dir results --variants __refresh__\n"
            "(no run matches that variant, so eval.py takes its "
            "'no runs to evaluate; refreshing aggregate from existing "
            "metrics.json files' path and just rewrites the CSV).")
    if "variant_base" not in df.columns:
        df["variant_base"] = df["variant"]
    if "icd_bottom_pct" in df.columns and not include_strata:
        # Rare-code strata rows duplicate (model, dataset, variant) with a
        # different vocabulary restriction; mixing them into a seed group
        # would silently average across strata.
        df = df[df["icd_bottom_pct"].isna()]
    if models:
        df = df[df["model"].isin(models)]
    if datasets:
        df = df[df["dataset"].isin(datasets)]
    if variants:
        df = df[df["variant_base"].isin(variants)]
    df["seed"] = df["seed"].astype(int)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="Restrict to these variant_base names.")
    ap.add_argument("--metrics", nargs="+", default=None,
                    help=f"Default: {' '.join(DEFAULT_METRICS)}")
    ap.add_argument("--reference", default=None,
                    help="Compare every variant against this one instead of "
                         "testing all unordered pairs.")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--include-strata", action="store_true",
                    help="Keep icd_bottom_pct rows (default: full-vocab only).")
    ap.add_argument("--require-power", action="store_true",
                    help="Drop test rows whose design cannot reach alpha "
                         "(min_attainable_p > alpha), instead of flagging them.")
    ap.add_argument("--summary-name", default="seed_summary.csv")
    ap.add_argument("--tests-name", default="seed_tests.csv")
    args = ap.parse_args(argv)

    df = load(args.csv, args.models, args.datasets, args.variants,
              args.include_strata)
    if df.empty:
        raise SystemExit("no rows after filtering")

    metrics = args.metrics or [m for m in DEFAULT_METRICS if m in df.columns]
    if not metrics:
        raise SystemExit(
            "none of the requested metrics are columns of "
            f"{args.csv}; available: "
            f"{sorted(set(df.columns) - _ID_COLS)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(df, metrics, n_boot=args.n_boot, alpha=args.alpha)
    summary_path = args.out_dir / args.summary_name
    summary.to_csv(summary_path, index=False)

    tests = paired_tests(df, metrics, reference=args.reference,
                         alpha=args.alpha, n_boot=args.n_boot)
    if args.require_power and not tests.empty:
        tests = tests[tests["powered"]]
    tests_path = args.out_dir / args.tests_name
    tests.to_csv(tests_path, index=False)

    n_multi = int((summary["n_seeds"] >= 2).sum()) if not summary.empty else 0
    max_seeds = int(summary["n_seeds"].max()) if not summary.empty else 0
    print(f"wrote {summary_path}  ({len(summary)} cells, "
          f"{n_multi} with n_seeds >= 2, max n_seeds = {max_seeds})")
    print(f"wrote {tests_path}    ({len(tests)} paired comparisons)")
    if max_seeds < 2:
        print("\nEVERY cell has a single seed. sd is NaN by construction and "
              "no table may print an error bar. Run "
              "paper1/scripts/launch_seeds.sh first.")
    elif max_seeds < 6:
        print(f"\nNOTE: with n_seeds = {max_seeds} the smallest attainable "
              f"two-sided p is {2 / 2 ** max_seeds:.4f}. No paired test can "
              f"reach alpha = {args.alpha}; quote diff_mean with "
              "[diff_ci_lo, diff_ci_hi] and say the design is unpowered for "
              "a hypothesis test. n_seeds >= 6 is the minimum for p <= 0.05.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
