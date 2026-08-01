"""Scrambled-marginals null model for synthetic-EHR evaluation (paper1 R1 / N3).

What it is
----------
A "generator" that reproduces the real per-code marginals essentially exactly while
**destroying the within-visit joint structure** — i.e. the codes are right, which
codes co-occur inside a visit is not. It is the control that shows what the
standard marginal metric suite (per-code prevalence Pearson + one TSTR task) is
blind to: the null should score near-ceiling on prevalence Pearson while flooring
the marginal-controlled co-occurrence metric from ``cooccur_metrics.py``.

Three variants (all built from the REAL TRAINING split, so no model is trained):

``column_permute``
    Take the real visit x code binary matrix and permute each code's column
    independently across visits. Per-code prevalence is preserved **exactly**
    (each code keeps its exact visit count); every within-visit dependence is
    destroyed; the visit count and per-patient visit structure are preserved. The
    per-visit code-set size distribution becomes Poisson-binomial rather than the
    real (over-dispersed) one — that is an unavoidable consequence of independent
    columns and is itself visible in the ``setsize_kl`` metric. Note this also
    destroys the code <-> label association, so the downstream TSTR score collapses
    to chance; use ``column_permute_by_label`` for the version that keeps it.

``column_permute_by_label``
    ``column_permute`` applied independently **within each stratum of the downstream
    label** (``--strata-col``, default ``EXPIRE_FLAG``). Per-code prevalence stays
    exact, per-label code prevalence stays exact — so a bag-of-codes TSTR classifier
    still has all the marginal signal it uses — while within-visit code combinations
    are destroyed (up to the weak dependence the stratification itself induces).
    This is the null that instantiates the reviewer's exact hypothetical: near-ceiling
    on *both* standard metrics, floored on the co-occurrence metric.

``independent_bernoulli``
    For each real visit of size k, draw k *distinct* codes without replacement from
    the real visit-level marginal distribution (Gumbel top-k, exactly equivalent to
    sequential weighted sampling without replacement). This preserves the real
    code-set-size distribution exactly and the marginals up to the mild distortion
    that without-replacement sampling induces on very frequent codes. Within-visit
    dependence is again destroyed by construction.

Non-code columns (visit_number, GENDER, age, EXPIRE_FLAG) are carried over from the
source real visit, so demographic marginals are exact too. Patient ids are renumbered
0..N-1 exactly as the real generators' writers do, so nothing downstream can key on
real identifiers.

Caveat to state when reporting privacy metrics on these rows: the null is *derived
from* the real training rows (their per-visit sizes and demographics), so its
NNAAR/MIA numbers are not comparable to those of a trained generator. It is a
control for the *fidelity* metrics.

Output
------
Writes ``<results-dir>/<model>/<dataset>/<variant>/{synth.csv,config.json,status.json}``
in exactly the format ``src/eval.py:discover_runs`` expects, so both the standard
eval harness and ``cooccur_metrics.py`` pick it up with no extra wiring:
  SUBJECT_ID,visit_number,ICD9_CODE (stringified python list),GENDER,age,EXPIRE_FLAG

Usage (one command; builds both nulls for MIMIC-III)
----------------------------------------------------
  conda run -n longehr python paper1/tools/scrambled_null.py \
      --dataset mimic --data-dir data --results-dir results \
      --model seqsyntab --seed 0

Then score them:
  conda run -n longehr python paper1/tools/cooccur_metrics.py --dataset mimic \
      --variants null_scrambled_colperm null_scrambled_bernoulli
  conda run -n longehr python -u src/eval.py --data-dir data --results-dir results \
      --eval-out results/eval --datasets mimic --models seqsyntab \
      --variants null_scrambled_colperm null_scrambled_bernoulli \
      --aggregate-name aggregate_metrics.csv --seed 0 --no-skip-existing
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import ehr_patient_split, load_dataset  # noqa: E402


# ----------------------------------------------------------------------------- nulls


def column_permute(code_sets, vocab, rng, strata=None):
    """Permute each code's column of the visit x code matrix independently.

    Equivalent to: for each code c present in n_c visits, place it in a uniformly
    random subset of n_c visits. Exact per-code prevalence, zero joint structure.
    With `strata` (one label per visit) the permutation happens independently inside
    each stratum, which additionally preserves every code's per-stratum prevalence.
    """
    n_visits = len(code_sets)
    out = [set() for _ in range(n_visits)]
    if strata is None:
        blocks = [np.arange(n_visits)]
    else:
        strata = np.asarray(strata).astype(str)
        blocks = [np.flatnonzero(strata == v) for v in np.unique(strata)]
    for rows_in_stratum in blocks:
        counts = {}
        for r in rows_in_stratum:
            for c in code_sets[r]:
                counts[c] = counts.get(c, 0) + 1
        for c in vocab:
            n_c = counts.get(c, 0)
            if n_c == 0:
                continue
            picks = rng.choice(len(rows_in_stratum), size=n_c, replace=False)
            for r in rows_in_stratum[picks]:
                out[r].add(c)
    return out


def column_permute_by_label(code_sets, vocab, rng, strata=None):
    """`column_permute` restricted to permute *within* label strata.

    Same properties as ``column_permute`` (exact per-code prevalence, no within-visit
    dependence beyond what the stratification itself implies) **plus** it preserves each
    code's per-label prevalence, i.e. the marginal code -> label signal that a
    bag-of-codes TSTR classifier consumes. This is the version that instantiates the
    reviewer's exact hypothetical: a generator that scores well on *both* standard
    metrics (prevalence Pearson AND the downstream TSTR task) while having destroyed the
    within-visit joint structure. Plain ``column_permute`` also destroys the code<->label
    association, so its TSTR score collapses to chance — informative, but a weaker
    demonstration of metric blindness.
    """
    if strata is None:
        raise ValueError("column_permute_by_label needs --strata-col values")
    return column_permute(code_sets, vocab, rng, strata=strata)


def independent_bernoulli(code_sets, vocab, rng, strata=None, block=2048):
    """Per visit, draw k distinct codes ~ real marginal (Gumbel top-k), k = real size.

    Preserves the real per-visit set-size distribution exactly; marginals are
    preserved up to without-replacement distortion. No within-visit dependence.
    """
    counts = np.zeros(len(vocab), dtype=np.float64)
    idx = {c: j for j, c in enumerate(vocab)}
    for s in code_sets:
        for c in s:
            counts[idx[c]] += 1.0
    logp = np.log(np.maximum(counts, 1e-12) / counts.sum())
    sizes = np.array([len(s) for s in code_sets], dtype=np.int64)
    vocab_arr = np.asarray(vocab, dtype=object)
    out = [set() for _ in range(len(code_sets))]
    for s in range(0, len(code_sets), block):
        e = min(s + block, len(code_sets))
        k_max = int(sizes[s:e].max()) if sizes[s:e].size else 0
        if k_max == 0:
            continue
        g = rng.gumbel(size=(e - s, len(vocab)))
        keys = logp[None, :] + g
        # top-k_max once per block, then slice per row by its own k
        part = np.argpartition(-keys, kth=min(k_max, len(vocab) - 1), axis=1)[:, :k_max]
        order = np.take_along_axis(keys, part, axis=1)
        rank = np.argsort(-order, axis=1)
        part = np.take_along_axis(part, rank, axis=1)
        for r in range(e - s):
            k = int(sizes[s + r])
            if k:
                out[s + r] = set(vocab_arr[part[r, :k]].tolist())
    return out


NULLS = {"column_permute": column_permute,
         "independent_bernoulli": independent_bernoulli,
         "column_permute_by_label": column_permute_by_label}
VARIANT_NAMES = {"column_permute": "null_scrambled_colperm",
                 "independent_bernoulli": "null_scrambled_bernoulli",
                 "column_permute_by_label": "null_scrambled_colperm_bylabel"}
# nulls that need the per-visit stratum labels
NEEDS_STRATA = {"column_permute_by_label"}


# ----------------------------------------------------------------------------- io


def write_run(out_dir, df_out, config, elapsed):
    out_dir.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_dir / "synth.csv", index=False)
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    with open(out_dir / "status.json", "w") as f:
        json.dump({"status": "success", "elapsed_sec": elapsed,
                   "output_rows": int(len(df_out)),
                   "output_sequences": int(df_out["SUBJECT_ID"].nunique())}, f, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--results-dir", default=str(REPO / "results"))
    ap.add_argument("--model", default="seqsyntab",
                    help="Model dir the null is written under (so eval's --models picks it up).")
    ap.add_argument("--nulls", nargs="+", default=list(NULLS), choices=list(NULLS))
    ap.add_argument("--template-variant", default="baseline",
                    help="Existing variant dir whose config.json is adapted for the null.")
    ap.add_argument("--strata-col", default="EXPIRE_FLAG",
                    help="Column defining the strata for column_permute_by_label "
                         "(the downstream TSTR label, so its code->label signal survives).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    df, num_cols, cat_cols, multicat, seq_key, seq_idx = load_dataset(args.dataset, data_dir)
    code_col = multicat[0]
    train_ids, _test_ids = ehr_patient_split(args.dataset, df, seq_key, data_dir=data_dir)
    train = df[df[seq_key].astype(str).isin(set(map(str, train_ids)))].reset_index(drop=True)

    code_sets = [set(map(str, v)) if isinstance(v, (list, tuple)) else set()
                 for v in train[code_col].to_numpy()]
    vocab = sorted({c for s in code_sets for c in s})
    print(f"[null] {args.dataset}: real train visits={len(train)} "
          f"patients={train[seq_key].nunique()} vocab={len(vocab)} "
          f"mean codes/visit={np.mean([len(s) for s in code_sets]):.2f}", flush=True)

    # renumber patients 0..N-1, preserving each patient's visit grouping/order
    codes_new_ids = {sid: i for i, sid in enumerate(pd.unique(train[seq_key]))}
    new_sid = train[seq_key].map(codes_new_ids).to_numpy()

    tmpl_path = results_dir / args.model / args.dataset / args.template_variant / "config.json"
    tmpl = json.load(open(tmpl_path)) if tmpl_path.exists() else {}

    strata = (train[args.strata_col].to_numpy()
              if args.strata_col and args.strata_col in train.columns else None)

    for null in args.nulls:
        if null in NEEDS_STRATA and strata is None:
            print(f"[null] skip {null}: --strata-col {args.strata_col!r} not in the data")
            continue
        t0 = time.time()
        rng = np.random.default_rng(args.seed)
        kw = {"strata": strata} if null in NEEDS_STRATA else {}
        sets = NULLS[null](code_sets, vocab, rng, **kw)
        elapsed = time.time() - t0
        out = pd.DataFrame({
            seq_key: new_sid,
            seq_idx: train[seq_idx].to_numpy(),
            code_col: [str(sorted(s)) for s in sets],
        })
        for c in cat_cols + num_cols:
            if c in train.columns and c not in out.columns:
                out[c] = train[c].to_numpy()
        # column order matching results/seqsyntab/mimic/*/synth.csv
        want = [seq_key, seq_idx, code_col, "GENDER", "age", "EXPIRE_FLAG"]
        out = out[[c for c in want if c in out.columns] +
                  [c for c in out.columns if c not in want]]

        cfg = dict(tmpl)
        cfg.update({
            "model": args.model, "dataset": args.dataset,
            "variant": VARIANT_NAMES[null],
            "kwargs": {"null_model": null, "random_state": args.seed,
                       "strata_col": args.strata_col if null in NEEDS_STRATA else None,
                       "source": "real training split (no model trained)"},
            "num_cols": num_cols, "cat_cols": cat_cols, "multicat_cols": multicat,
            "sequence_key": seq_key, "sequence_index": seq_idx,
            "input_rows": int(len(train)), "input_sequences": int(train[seq_key].nunique()),
            "note": ("scrambled-marginals null: per-code marginals preserved, "
                     "within-visit joint structure destroyed"),
        })
        out_dir = results_dir / args.model / args.dataset / VARIANT_NAMES[null]
        write_run(out_dir, out, cfg, elapsed)
        sizes = np.array([len(s) for s in sets])
        print(f"[null] {null:<22} -> {out_dir}  rows={len(out)} "
              f"mean codes/visit={sizes.mean():.2f} empty={np.mean(sizes == 0):.1%} "
              f"({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
