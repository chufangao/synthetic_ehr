"""Regression tests for the paper1 R14 multi-seed protocol.

Three invariants:
  1. The seeded results layout is opt-in and seed 0 is byte-identical to the
     legacy layout, so nothing already on disk moves.
  2. eval.py recovers a `seed` column for both legacy and seeded directories,
     and never mistakes a variant whose *name* ends in `_s<N>` for a replicate.
  3. No table generator can emit an error bar it does not have data for.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO / "src", _REPO / "paper1" / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# --------------------------------------------------------------------------- #
# 1. results layout
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("variant,seed,flag,expected", [
    ("no_fft", 0, False, "no_fft"),
    ("no_fft", 0, True,  "no_fft"),      # seed 0 stays legacy even with the flag
    ("no_fft", 1, True,  "no_fft__s1"),
    ("no_fft", 2, True,  "no_fft__s2"),
    ("no_fft", 3, False, "no_fft"),      # flag off -> legacy (main() refuses first)
])
def test_seed_variant_dirname(variant, seed, flag, expected):
    from run_benchmark import seed_variant_dirname
    assert seed_variant_dirname(variant, seed, flag) == expected


def test_nonzero_seed_without_flag_is_refused():
    """The exact silent-overwrite bug R14 is about: --seed 1 must not clobber
    the seed-0 directory."""
    from run_benchmark import main
    with pytest.raises(SystemExit) as ei:
        main(["--seed", "1", "--models", "seqsyntab", "--datasets", "mimic",
              "--variants", "no_fft"])
    assert "seed-in-path" in str(ei.value)


def test_sibling_checkpoint_follows_the_seed(tmp_path):
    """A load_checkpoint variant must read its own seed's weights, otherwise
    every 'seed' would be a re-decode of seed 0 and perfectly correlated."""
    from run_benchmark import _retag_sibling_checkpoint

    out_dir = tmp_path / "seqsyntab" / "mimic" / "fix_no_fft_redecode__s2"
    out_dir.mkdir(parents=True)
    sibling = (out_dir / ".." / "no_fft" / "checkpoint.pt").resolve()
    assert _retag_sibling_checkpoint(sibling, out_dir, "__s2").name == "checkpoint.pt"
    assert _retag_sibling_checkpoint(sibling, out_dir, "__s2").parent.name == "no_fft__s2"
    # Self-references are already inside the tagged dir and must not be retagged.
    own = (out_dir / "checkpoint.pt").resolve()
    assert _retag_sibling_checkpoint(own, out_dir, "__s2") == own
    # Legacy layout is a no-op.
    assert _retag_sibling_checkpoint(sibling, out_dir, "") == sibling


# --------------------------------------------------------------------------- #
# 2. seed recovery in the aggregate
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dirname,expected", [
    ("no_fft",                    ("no_fft", None)),
    ("no_fft__s1",                ("no_fft", 1)),
    ("ar_mh_fm_pooled__s12",      ("ar_mh_fm_pooled", 12)),
    # Real on-disk variant names that end in _s<N> but are NOT replicates.
    ("halo_calibrun_vanilla_s0",  ("halo_calibrun_vanilla_s0", None)),
    ("halo_calibrun_static_g0.2_s4", ("halo_calibrun_static_g0.2_s4", None)),
])
def test_split_seed_tag(dirname, expected):
    from eval import split_seed_tag
    assert split_seed_tag(dirname) == expected


def _mk_run(root, model, ds, variant, seed, metrics):
    run = root / "results" / model / ds / variant
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(
        {"model": model, "dataset": ds, "variant": variant,
         "kwargs": {"random_state": seed}}))
    ev = root / "eval" / model / ds / variant
    ev.mkdir(parents=True)
    (ev / "metrics.json").write_text(json.dumps(metrics))


def test_aggregate_carries_seed_column(tmp_path):
    from eval import _write_aggregate

    _mk_run(tmp_path, "seqsyntab", "mimic", "no_fft",     0, {"Prevalence_Pearson": 0.59})
    _mk_run(tmp_path, "seqsyntab", "mimic", "no_fft__s1", 1, {"Prevalence_Pearson": 0.61})
    _mk_run(tmp_path, "seqsyntab", "mimic", "no_fft__s2", 2, {"Prevalence_Pearson": 0.60})

    _write_aggregate(tmp_path / "eval", name="agg.csv",
                     results_dir=tmp_path / "results")
    df = pd.read_csv(tmp_path / "eval" / "agg.csv")

    # `variant` keeps the on-disk name so existing exact-match consumers still
    # select exactly the seed-0 row they always selected.
    assert set(df["variant"]) == {"no_fft", "no_fft__s1", "no_fft__s2"}
    assert set(df["variant_base"]) == {"no_fft"}
    assert sorted(df["seed"]) == [0, 1, 2]


def test_legacy_run_without_seed_tag_is_seed_zero(tmp_path):
    """Every pre-R14 result on disk recorded random_state=0; it must aggregate
    as seed 0, not as 'unknown'."""
    from eval import _write_aggregate

    _mk_run(tmp_path, "halo", "mimic", "baseline", 0, {"nnaar": 0.003})
    _write_aggregate(tmp_path / "eval", name="agg.csv",
                     results_dir=tmp_path / "results")
    df = pd.read_csv(tmp_path / "eval" / "agg.csv")
    assert df["seed"].tolist() == [0]
    assert df["variant_base"].tolist() == ["baseline"]


# --------------------------------------------------------------------------- #
# 3. no fabricated error bars
# --------------------------------------------------------------------------- #
def _load_table_module():
    import importlib.util
    p = _REPO / "paper1" / "scripts" / "update_paper_tables.py"
    spec = importlib.util.spec_from_file_location("_upt", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_placeholder_std_functions_are_gone():
    mod = _load_table_module()
    for name in ("placeholder_std_ehr", "placeholder_std_small"):
        assert not hasattr(mod, name), f"{name} is back; it fabricates error bars"
    # A table generator has no business drawing random numbers at all. Check
    # the code, not the module docstring (which describes what was removed).
    import ast
    src = (_REPO / "paper1" / "scripts" / "update_paper_tables.py").read_text()
    tree = ast.parse(src)
    if ast.get_docstring(tree):
        tree.body = tree.body[1:]
    code = ast.unparse(tree)
    for banned in ("default_rng", "rng.uniform", "np.random"):
        assert banned not in code, f"{banned} reachable from table code"


def test_seed_std_returns_none_or_raises_but_never_invents():
    mod = _load_table_module()
    stats = pd.DataFrame([
        {"model": "seqsyntab", "dataset": "mimic", "variant_base": "ar_mh",
         "metric": "Prevalence_Pearson", "n_seeds": 3, "mean": 0.99, "sd": 0.004},
        {"model": "seqsyntab", "dataset": "mimic", "variant_base": "no_fft",
         "metric": "Prevalence_Pearson", "n_seeds": 1, "mean": 0.59, "sd": float("nan")},
    ])
    assert mod.seed_std(stats, "seqsyntab", "mimic", "ar_mh",
                        "Prevalence_Pearson") == pytest.approx(0.004)
    # One seed => no sample std exists.
    assert mod.seed_std(stats, "seqsyntab", "mimic", "no_fft",
                        "Prevalence_Pearson") is None
    # Absent cell.
    assert mod.seed_std(stats, "seqsyntab", "mimic", "nope", "x") is None
    with pytest.raises(mod.MissingErrorBarError):
        mod.seed_std(stats, "seqsyntab", "mimic", "no_fft",
                     "Prevalence_Pearson", required=True)


def test_formatters_omit_the_error_bar_when_there_is_no_std():
    mod = _load_table_module()
    assert mod.fmt_ehr(0.5, None, False) == "$0.500$"
    assert mod.fmt_ehr(0.5, float("nan"), False) == "$0.500$"
    assert mod.fmt_ehr(0.5, 0.01, False) == r"$0.500_{\pm 0.010}$"
    assert mod.fmt_small(0.5, None, True) == r"$\mathbf{0.50}$"


# --------------------------------------------------------------------------- #
# 4. seed aggregation / paired tests
# --------------------------------------------------------------------------- #
def test_small_n_has_no_power_and_says_so():
    import aggregate_seeds as A
    # n=3: a perfect, huge effect still cannot reach p < 0.05.
    r = A.exact_sign_flip_pvalue([10.0, 11.0, 12.0])
    assert r["p_value"] == pytest.approx(0.25)
    assert r["min_attainable_p"] == pytest.approx(0.25)
    # n=6 is the first n where a two-sided randomisation test can reach 0.05.
    assert A.exact_sign_flip_pvalue([1.0] * 5)["min_attainable_p"] > 0.05
    assert A.exact_sign_flip_pvalue([1.0] * 6)["min_attainable_p"] <= 0.05


def test_wilcoxon_matches_scipy_exact():
    import aggregate_seeds as A
    scipy_stats = pytest.importorskip("scipy.stats")
    import numpy as np
    rng = np.random.default_rng(0)
    for n in (6, 8, 10):
        d = rng.normal(0.3, 1.0, n).tolist()
        mine = A.wilcoxon_signed_rank(d)
        ref = scipy_stats.wilcoxon(d, alternative="two-sided", mode="exact")
        assert mine["p_value"] == pytest.approx(float(ref.pvalue))


def test_summarize_leaves_single_seed_sd_undefined():
    import aggregate_seeds as A
    df = pd.DataFrame([
        {"model": "m", "dataset": "d", "variant_base": "v", "seed": 0, "x": 1.0},
    ])
    out = A.summarize(df, ["x"], n_boot=100)
    assert out["n_seeds"].tolist() == [1]
    assert pd.isna(out["sd"]).all()


def test_summarize_rejects_duplicate_seeds():
    """Two rows claiming the same replicate would make 'std across seeds' a
    lie of a different kind."""
    import aggregate_seeds as A
    df = pd.DataFrame([
        {"model": "m", "dataset": "d", "variant_base": "v", "seed": 1, "x": 1.0},
        {"model": "m", "dataset": "d", "variant_base": "v", "seed": 1, "x": 2.0},
    ])
    with pytest.raises(ValueError, match="duplicate seeds"):
        A.summarize(df, ["x"], n_boot=100)
