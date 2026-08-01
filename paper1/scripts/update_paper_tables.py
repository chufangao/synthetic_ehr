"""Regenerate the result tables in the paper .tex from the eval CSVs.

Edits the .tex in place between sentinel comments
(% AUTO_TABLE_BEGIN: <name> / % AUTO_TABLE_END: <name>); no separate
tables/*.tex artifacts are produced.

    conda run -n longehr python paper1/scripts/update_paper_tables.py \
        --tex paper1/example_paper.tex

ERROR BARS (paper1 R14)
-----------------------
This module used to contain two functions, `placeholder_std_ehr` and
`placeholder_std_small`, that produced the "±" in every submitted EHR table as
a uniform random draw scaled by the point estimate (`np.random.default_rng(43)`
for MIMIC, 44 for Synthea, 42/45 for the small-scale tables), while the
checklist claimed "standard deviations over n >= 3 seeds". They are deleted.

Their replacement is `results/eval/seed_summary.csv`, written by
`paper1/tools/aggregate_seeds.py` from the real per-seed rows that
`src/eval.py` now emits (see `--seed-in-path` in `src/run_benchmark.py`). The
rules are enforced structurally, not by convention:

  * `fmt_*(val, std=None, ...)` renders a bare value. A missing std is a
    normal, printable outcome — the table simply carries no error bar.
  * `seed_std(...)` is the ONLY source of a std. It returns a number that came
    from >= 2 real seeds, or None. There is no branch that computes one.
  * `seed_std(..., required=True)` raises `MissingErrorBarError` instead of
    returning None, so a caller that has promised the reader an error bar
    fails loudly rather than silently inventing one. `--require-error-bars`
    turns this on for every cell.
  * The `Shapes_std` column in `aggregate_metrics.csv` is deliberately NOT
    used here. It is a real number, but it is a within-run bootstrap over
    per-feature KS scores — not a std across replicates — so printing it under
    a caption that says "over n seeds" is the same mislabel in a different
    costume. If it is ever wanted, add it as its own column with its own
    caption.

Whatever this script emits, the checklist answer for "Experiment statistical
significance" must describe: report no error bars when `n_seeds < 2`, and when
error bars are present state the actual n and that they are sample standard
deviations across independent training seeds.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CSV = REPO_ROOT / "results" / "eval" / "aggregate_metrics.csv"
DEFAULT_SEED_SUMMARY = REPO_ROOT / "results" / "eval" / "seed_summary.csv"
DEFAULT_PAPER = REPO_ROOT / "paper1" / "example_paper.tex"


class MissingErrorBarError(RuntimeError):
    """A table cell demanded an error bar that no multi-seed data supports.

    Raised only when a caller explicitly asks for a *required* std. There is
    deliberately no fallback path: the alternatives are a real across-seed
    standard deviation or no error bar at all.
    """


# -- Small-scale registries (carried over from make_small_scale_table.py) ----
DATASET_MAP = {
    "Libras": "Libras",
    "FingerMovements": "FM",
    "Epilepsy": "EPI",
    "ArticularyWordRecognition": "AWR",
    "config0": "Syn1",
    "config1": "Syn2",
    "config2": "Syn3",
    "config3": "Syn4",
}
DATASET_ORDER = ["Libras", "FM", "EPI", "AWR", "Syn1", "Syn2", "Syn3", "Syn4"]

MODEL_DISPLAY = {
    "tvae": "TVAE",
    "ddpm": "TabDDPM",
    "timegan": "TimeGAN",
    "tabsyn": "TabSyn",
    "halo": "HALO",
    "promptehr": "PromptEHR",
    "seqsyntab": "SeqSynTab",
}
MODEL_ORDER = ["TVAE", "TabDDPM", "TimeGAN", "TabSyn", "HALO", "PromptEHR", "SeqSynTab"]
SMALL_VARIANT = "baseline"


# -- EHR row registries ------------------------------------------------------
# Each entry is one of:
#   ("data", display_label, model, variant)
#   ("midrule",)
#   ("raw", "<full LaTeX line>")
MIMIC_ROWS = [
    ("data", "HALO",      "halo",      "baseline"),
    ("data", "PromptEHR", "promptehr", "baseline"),
    ("midrule",),
    ("raw", r"\textit{SeqSynTab --- focal multi-hot head} & & & & \\"),
    ("data", "baseline (EDM, sequential)",                  "seqsyntab", "baseline"),
    ("data", r"\texttt{no\_fft}",                            "seqsyntab", "no_fft"),
    ("data", r"\texttt{boost\_contrastive} ($\lambda{=}5$)", "seqsyntab", "boost_contrastive"),
    ("data", r"\texttt{flow\_matching}",                     "seqsyntab", "flow_matching"),
    ("data", r"\texttt{pooled\_latent}",                     "seqsyntab", "pooled_latent"),
    ("data", r"\texttt{no\_contrastive}",                    "seqsyntab", "no_contrastive"),
    ("midrule",),
    ("raw", r"\textit{SeqSynTab --- autoregressive multi-hot head (\S\ref{sec:ar_mh})} & & & & \\"),
    ("data", r"\texttt{ar\_mh} (EDM, sequential)",  "seqsyntab", "ar_mh"),
    ("data", r"\texttt{ar\_mh\_no\_contrastive}",   "seqsyntab", "ar_mh_no_contrastive"),
    ("data", r"\texttt{ar\_mh\_fm} (flow matching)", "seqsyntab", "ar_mh_fm"),
    ("data", r"\texttt{ar\_mh\_pooled\_latent}",    "seqsyntab", "ar_mh_pooled_latent"),
    ("data", r"\texttt{ar\_mh\_boost\_contrastive}", "seqsyntab", "ar_mh_boost_contrastive"),
]

SYNTHEA_ROWS = [
    ("data", "HALO",      "halo",      "baseline"),
    ("data", "PromptEHR", "promptehr", "baseline"),
    ("midrule",),
    ("data", "SeqSynTab (focal, sequential)",       "seqsyntab", "baseline"),
    ("data", r"SeqSynTab (focal, flow\_matching)",  "seqsyntab", "flow_matching"),
    ("data", "SeqSynTab (focal, pooled)",           "seqsyntab", "pooled_latent"),
    ("midrule",),
    ("data", r"SeqSynTab + AR (\texttt{ar\_mh})",                     "seqsyntab", "ar_mh"),
    ("data", r"SeqSynTab + AR (\texttt{ar\_mh\_no\_contrastive})",    "seqsyntab", "ar_mh_no_contrastive"),
    ("data", r"SeqSynTab + AR (\texttt{ar\_mh\_fm})",                 "seqsyntab", "ar_mh_fm"),
    ("data", r"SeqSynTab + AR (\texttt{ar\_mh\_pooled})",             "seqsyntab", "ar_mh_pooled_latent"),
    ("data", r"SeqSynTab + AR (\texttt{ar\_mh\_boost\_contrastive})", "seqsyntab", "ar_mh_boost_contrastive"),
]

# CSV columns and "best" rule per EHR metric.
# rule: "max" | "min" | "near0.5" | "abs_min"
EHR_METRICS = [
    ("MLE_Synth_Accuracy",  "max"),
    ("Prevalence_Pearson",  "max"),
    ("MIA_Accuracy",        "near0.5"),
    ("nnaar",               "abs_min"),
]

# Synthea has no mortality label so MLE_Synth is unavailable; drop the column
# entirely rather than emitting a column of dashes.
SYNTHEA_METRICS = [m for m in EHR_METRICS if m[0] != "MLE_Synth_Accuracy"]


# -- The only source of an error bar -----------------------------------------
def load_seed_stats(path: Path | None) -> pd.DataFrame:
    """Load `seed_summary.csv` from paper1/tools/aggregate_seeds.py.

    Returns an empty frame (with the right columns) when the file is absent,
    which makes every `seed_std` lookup return None and every table render
    without error bars. That is the correct behaviour before the multi-seed
    runs land — never a reason to synthesise one.
    """
    cols = ["model", "dataset", "variant_base", "metric", "n_seeds", "mean", "sd"]
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{path}: seed summary missing columns {missing}")
    return df


def seed_std(stats: pd.DataFrame, model: str, dataset: str, variant: str,
             metric: str, *, required: bool = False) -> float | None:
    """Sample standard deviation of `metric` across independent seeds, or None.

    Returns a float only when >= 2 seeds actually produced a value for this
    (model, dataset, variant, metric). Otherwise returns None — or raises
    `MissingErrorBarError` when `required`, so a caller that has already
    promised the reader an error bar cannot silently drop or fake it.

    There is intentionally no `default=` parameter.
    """
    if len(stats):
        sel = stats[(stats.model == model) & (stats.dataset == dataset)
                    & (stats.variant_base == variant) & (stats.metric == metric)]
        if len(sel):
            row = sel.iloc[0]
            if int(row["n_seeds"]) >= 2 and not pd.isna(row["sd"]):
                return float(row["sd"])
    if required:
        raise MissingErrorBarError(
            f"no across-seed standard deviation for {model}/{dataset}/{variant}"
            f"/{metric}: need >= 2 seeds in the seed summary. Run "
            f"paper1/scripts/launch_seeds.sh, then "
            f"paper1/tools/aggregate_seeds.py. Refusing to emit an error bar.")
    return None


# -- Formatting helpers ------------------------------------------------------
def fmt_small(val: float | None, std: float | None, is_best: bool) -> str:
    """`std=None` renders the value with NO error bar. That is not a failure."""
    if val is None or pd.isna(val):
        return "--"
    body = f"\\mathbf{{{val:.2f}}}" if is_best else f"{val:.2f}"
    if std is None or pd.isna(std):
        return f"${body}$"
    return f"${body}_{{\\pm {std:.2f}}}$"


def fmt_ehr(val: float | None, std: float | None, is_best: bool) -> str:
    """`std=None` renders the value with NO error bar. That is not a failure."""
    if val is None or pd.isna(val):
        return "--"
    body = f"\\mathbf{{{val:.3f}}}" if is_best else f"{val:.3f}"
    if std is None or pd.isna(std):
        return f"${body}$"
    return f"${body}_{{\\pm {std:.3f}}}$"


# -- Builders ----------------------------------------------------------------
def build_small_scale(df: pd.DataFrame, stats: pd.DataFrame,
                      require: bool = False) -> str:
    df = df[df["variant"] == SMALL_VARIANT].copy()
    df["dataset_short"] = df["dataset"].map(DATASET_MAP)
    df = df[df["dataset_short"].notna()]
    df["model_display"] = df["model"].map(MODEL_DISPLAY)
    df = df[df["model_display"].notna()]

    table = {}
    for _, row in df.iterrows():
        ds, m = row["dataset_short"], row["model_display"]
        shape = row["Shapes"]
        # Across-seed sd only. `row["Shapes_std"]` is a within-run bootstrap,
        # not a replicate std — see the module docstring.
        shape_std = seed_std(stats, row["model"], row["dataset"], SMALL_VARIANT,
                             "Shapes", required=require)
        mle = row["LSTM_Classifier_Efficacy"]
        if pd.isna(mle) or mle == -1.0:
            mle, mle_std = None, None
        else:
            mle_std = seed_std(stats, row["model"], row["dataset"], SMALL_VARIANT,
                               "LSTM_Classifier_Efficacy", required=require)
        table[(ds, m)] = (shape, shape_std, mle, mle_std)

    def best(values):
        clean = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return max(clean) if clean else None

    n_cols = len(MODEL_ORDER) + 1
    lines = []

    # Shape Score block
    lines.append(
        f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{Shape Score}} ($\\uparrow$, KS-test on derived features)}} \\\\ \\midrule"
    )
    for ds in DATASET_ORDER:
        row_vals = [table.get((ds, m), (np.nan, None, None, None))[0] for m in MODEL_ORDER]
        b = best(row_vals)
        cells = []
        for m, v in zip(MODEL_ORDER, row_vals):
            entry = table.get((ds, m))
            if entry is None or pd.isna(entry[0]):
                cells.append("--")
            else:
                cells.append(fmt_small(entry[0], entry[1], v == b))
        lines.append(f"{ds} & " + " & ".join(cells) + " \\\\")

    lines.append("\\midrule")

    # MLE Ratio block
    lines.append(
        f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{MLE Ratio}} ($\\uparrow$, TSTR / TRTR LSTM accuracy)}} \\\\ \\midrule"
    )
    for ds in DATASET_ORDER:
        row_vals = [table.get((ds, m), (np.nan, None, None, None))[2] for m in MODEL_ORDER]
        b = best(row_vals)
        cells = []
        for m, v in zip(MODEL_ORDER, row_vals):
            entry = table.get((ds, m))
            if entry is None or entry[2] is None:
                cells.append("--")
            else:
                cells.append(fmt_small(entry[2], entry[3], v == b))
        lines.append(f"{ds} & " + " & ".join(cells) + " \\\\")

    return "\n".join(lines) + "\n"


def _select_csv_row(df: pd.DataFrame, dataset: str, model: str, variant: str) -> pd.Series:
    """Point estimate for one cell.

    With multi-seed rows present, `variant` selects the seed-0 directory only
    (seeded replicates live under `<variant>__s<N>` and carry the tag in the
    `variant` column), so the point estimate stays exactly the number the
    single-seed tables reported. Use `mean` from the seed summary instead if
    the tables are ever restated as across-seed means.
    """
    sel = df[(df.model == model) & (df.dataset == dataset) & (df.variant == variant)]
    if sel.empty:
        raise RuntimeError(f"Missing CSV row for {model}/{dataset}/{variant}")
    return sel.iloc[0]


def _is_best(val: float, all_vals: list, rule: str) -> bool:
    clean = [v for v in all_vals if v is not None and not pd.isna(v)]
    if not clean or val is None or pd.isna(val):
        return False
    if rule == "max":
        return val == max(clean)
    if rule == "min":
        return val == min(clean)
    if rule == "abs_min":
        return abs(val) == min(abs(v) for v in clean)
    if rule == "near0.5":
        return abs(val - 0.5) == min(abs(v - 0.5) for v in clean)
    raise ValueError(f"Unknown rule {rule}")


def _build_ehr_block(
    df: pd.DataFrame,
    stats: pd.DataFrame,
    dataset: str,
    rows: list,
    metrics: list,
    fixed_dashes: dict | None = None,
    require: bool = False,
) -> str:
    """Build EHR-style table body. ``fixed_dashes`` maps metric_idx -> True
    to print '--' for every row (used for Synthea MLE_Synth)."""
    fixed_dashes = fixed_dashes or {}

    # Resolve raw value + real across-seed std for every (data) row.
    resolved = []  # parallel to rows: (val_per_metric, std_per_metric) or None
    for entry in rows:
        if entry[0] != "data":
            resolved.append(None)
            continue
        _, _label, model, variant = entry
        r = _select_csv_row(df, dataset, model, variant)
        vals, stds = [], []
        for idx, (col, _rule) in enumerate(metrics):
            if fixed_dashes.get(idx):
                vals.append(None)
                stds.append(None)
                continue
            v = r[col]
            if pd.isna(v):
                vals.append(None)
                stds.append(None)
            else:
                vals.append(float(v))
                stds.append(seed_std(stats, model, dataset, variant, col,
                                     required=require))
        resolved.append((vals, stds))

    # Per-column collection of all values, used to determine best.
    cols_vals = [[] for _ in metrics]
    for entry, res in zip(rows, resolved):
        if entry[0] != "data" or res is None:
            continue
        for idx, v in enumerate(res[0]):
            cols_vals[idx].append(v)

    # Render.
    out = []
    for entry, res in zip(rows, resolved):
        if entry[0] == "midrule":
            out.append(r"\midrule")
            continue
        if entry[0] == "raw":
            out.append(entry[1])
            continue
        label = entry[1]
        vals, stds = res
        cells = []
        for idx, (val, std) in enumerate(zip(vals, stds)):
            rule = metrics[idx][1]
            best = _is_best(val, cols_vals[idx], rule) if val is not None else False
            cells.append(fmt_ehr(val, std, best))
        out.append(f"{label} & " + " & ".join(cells) + r" \\")

    return "\n".join(out) + "\n"


def build_mimic(df: pd.DataFrame, stats: pd.DataFrame, require: bool = False) -> str:
    return _build_ehr_block(df, stats, "mimic", MIMIC_ROWS, EHR_METRICS,
                            require=require)


def build_synthea(df: pd.DataFrame, stats: pd.DataFrame, require: bool = False) -> str:
    return _build_ehr_block(df, stats, "synthea_covid_10k", SYNTHEA_ROWS,
                            SYNTHEA_METRICS, require=require)


# -- Small-scale ablation full table -----------------------------------------
ABL_DATASETS = [
    ("Libras",                    "Libras"),
    ("FingerMovements",           "FingerMovements"),
    ("Epilepsy",                  "Epilepsy"),
    ("ArticularyWordRecognition", "ArticularyWordRecognition"),
    ("config0",                   "Syn1"),
    ("config1",                   "Syn2"),
    ("config2",                   "Syn3"),
    ("config3",                   "Syn4"),
]
# Columns: (display_label, variant_in_csv).
# Default in the current code has `seq_latent=True`, so the latent-geometry
# ablation toggle is the `pooled_latent` variant; we label it "-seqlatent" for
# consistency with the other minus-sign ablation labels (-infonce, -fft).
ABL_METHODS = [
    ("SeqSynTab",    "baseline"),
    ("-infonce",     "no_contrastive"),
    ("-fft",         "no_fft"),
    ("-seqlatent",   "pooled_latent"),
]


ABL_GROUPS = [
    ("Real", ["Libras", "FingerMovements", "Epilepsy", "ArticularyWordRecognition"]),
    ("Syn",  ["config0", "config1", "config2", "config3"]),
]


def _avg_diff(df: pd.DataFrame, datasets: list[str], variant: str, col: str) -> float:
    diffs = []
    for ds in datasets:
        b_row = df[(df.dataset == ds) & (df.variant == "baseline")]
        v_row = df[(df.dataset == ds) & (df.variant == variant)]
        if b_row.empty or v_row.empty:
            continue
        b, v = b_row.iloc[0][col], v_row.iloc[0][col]
        if pd.isna(b) or pd.isna(v) or b == -1.0 or v == -1.0:
            continue
        diffs.append(float(v) - float(b))
    return float(np.mean(diffs)) if diffs else float("nan")


def build_small_data_ablation(df: pd.DataFrame, stats: pd.DataFrame,
                              require: bool = False) -> str:
    """Average Shape / LSTM efficacy difference vs baseline, per ablation, per group."""
    sub = df[df["model"] == "seqsyntab"]
    methods = [(label, variant) for (label, variant) in ABL_METHODS if variant != "baseline"]
    out = []
    for grp_name, datasets in ABL_GROUPS:
        for i, (label, variant) in enumerate(methods):
            shape_diff = _avg_diff(sub, datasets, variant, "Shapes")
            lstm_diff  = _avg_diff(sub, datasets, variant, "LSTM_Classifier_Efficacy")
            shape_cell = "--" if np.isnan(shape_diff) else f"{shape_diff:+.3f}"
            lstm_cell  = "--" if np.isnan(lstm_diff)  else f"{lstm_diff:+.3f}"
            prefix = (f"\\multirow{{{len(methods)}}}{{*}}{{{grp_name}}} & "
                      if i == 0 else " & ")
            out.append(f"{prefix}{label} & {shape_cell} & {lstm_cell} \\\\")
    return "\n".join(out) + "\n"


def build_small_abl_full(df: pd.DataFrame, stats: pd.DataFrame,
                         require: bool = False) -> str:
    sub = df[df["model"] == "seqsyntab"].copy()
    out = []
    for ds_csv, ds_label in ABL_DATASETS:
        for i, (method_label, variant) in enumerate(ABL_METHODS):
            row = sub[(sub["dataset"] == ds_csv) & (sub["variant"] == variant)]
            if row.empty:
                shape_cell, lstm_cell = "--", "--"
            else:
                r = row.iloc[0]
                shape = r["Shapes"]
                lstm = r["LSTM_Classifier_Efficacy"]
                if pd.isna(shape):
                    shape_cell = "--"
                else:
                    shape_cell = fmt_ehr(
                        float(shape),
                        seed_std(stats, "seqsyntab", ds_csv, variant, "Shapes",
                                 required=require),
                        False)
                if pd.isna(lstm) or lstm == -1.0:
                    lstm_cell = "--"
                else:
                    lstm_cell = fmt_ehr(
                        float(lstm),
                        seed_std(stats, "seqsyntab", ds_csv, variant,
                                 "LSTM_Classifier_Efficacy", required=require),
                        False)
            prefix = (f"\\multirow{{{len(ABL_METHODS)}}}{{*}}{{{ds_label}}} & "
                      if i == 0 else " & ")
            out.append(f"{prefix}{method_label} & {shape_cell} & {lstm_cell} \\\\")
    return "\n".join(out) + "\n"


# -- In-place .tex rewriting -------------------------------------------------
SECTION_BUILDERS = {
    "small_scale":         build_small_scale,
    "small_data_ablation": build_small_data_ablation,
    "small_abl_full":      build_small_abl_full,
    "mimic":               build_mimic,
    "synthea":             build_synthea,
}


def replace_section(text: str, name: str, body: str) -> str:
    pattern = re.compile(
        rf"(% AUTO_TABLE_BEGIN: {name}\n).*?(% AUTO_TABLE_END: {name})",
        re.DOTALL,
    )
    if not pattern.search(text):
        raise RuntimeError(f"Sentinel pair missing for section {name!r}")
    return pattern.sub(lambda m: m.group(1) + body + m.group(2), text)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                   help="aggregate_metrics.csv (point estimates).")
    p.add_argument("--seed-summary", type=Path, default=DEFAULT_SEED_SUMMARY,
                   help="seed_summary.csv from paper1/tools/aggregate_seeds.py. "
                        "Absent => every table renders without error bars.")
    p.add_argument("--tex", type=Path, default=DEFAULT_PAPER)
    p.add_argument("--require-error-bars", action="store_true",
                   help="Fail with MissingErrorBarError on any cell that has "
                        "no across-seed std, instead of printing a bare value. "
                        "Use once the multi-seed sweep is complete.")
    p.add_argument("--sections", nargs="+", default=None,
                   choices=sorted(SECTION_BUILDERS),
                   help="Default: all sections.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    df = pd.read_csv(args.csv)
    stats = load_seed_stats(args.seed_summary)
    if stats.empty:
        print(f"[error bars] no usable seed summary at {args.seed_summary}: "
              "tables will be written WITHOUT error bars. This is the honest "
              "output until paper1/scripts/launch_seeds.sh has run.")
    else:
        n_multi = int((stats["n_seeds"] >= 2).sum())
        print(f"[error bars] {args.seed_summary}: {len(stats)} cells, "
              f"{n_multi} with n_seeds >= 2 (only those get a '±').")

    text = args.tex.read_text()
    new_text = text
    names = args.sections or list(SECTION_BUILDERS)
    for name in names:
        body = SECTION_BUILDERS[name](df, stats, args.require_error_bars)
        new_text = replace_section(new_text, name, body)

    if new_text == text:
        print(f"No changes to {args.tex}.")
    else:
        args.tex.write_text(new_text)
        print(f"Updated {args.tex} sections: {', '.join(names)}.")


if __name__ == "__main__":
    main()
