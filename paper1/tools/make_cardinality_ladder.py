#!/usr/bin/env python
"""paper1 R7 — build the MIMIC-III cardinality ladder (the regime-map instrument).

    conda run -n longehr --no-capture-output python paper1/tools/make_cardinality_ladder.py
    conda run -n longehr --no-capture-output python paper1/tools/make_cardinality_ladder.py --diagnostics

WHY THIS EXISTS
===============
The paper wants to claim a *regime map*: architecture choice predicted by two
measurable data statistics — multi-hot vocabulary cardinality ``V`` and a
within-visit dependence proxy ``TC_norm``.  Measured across the four real
corpora (``results/eval/data_diagnostics.csv``) the two axes are **anti**
correlated:

    mimic    V=6558  TC_norm=0.082
    mimic_iv V=9155  TC_norm=0.099
    eicu     V= 941  TC_norm=0.165
    synthea  V= 178  TC_norm=0.346

so no fit over those four points can attribute an effect to V rather than to
dependence: the regime map is **unidentifiable** from real corpora alone.  A
fixed-corpus cardinality sweep is the only way to decouple them — same patients,
same visits, same labels, same demographics, same optimisation budget; only the
code vocabulary changes.  That is what this script builds.

WHAT IT BUILDS
==============
Rungs ``V in {32, 128, 512, 2048}`` as self-contained dataset directories
``data/mimic_v{V}/`` carrying ``{name}.csv``, ``_family.txt``,
``metadata_v2.json``, ``summary.json`` and ``{train,test}_patient_ids.txt`` —
the exact schema ``run_benchmark.load_dataset`` expects, so

    load_dataset("mimic_v512", "data")

works unmodified.  The **top rung is ``data/mimic`` itself** (V=6558), used
as-is; wave 1 already trained it, so it is not rebuilt here.

DESIGN DECISIONS (each one is a thing a reviewer can attack; all are explicit)
=============================================================================

1. VOCABULARY RANKING — "top-V most prevalent" means top-V by the number of
   *training* visits containing the code.
   Ranking is computed on the **train split only** (the 35,653 patients
   ``ehr_patient_split`` gives run_benchmark), not on the full corpus, so that
   vocabulary selection cannot be accused of leaking the held-out patients.
   The script reports the overlap against a full-corpus ranking: 1.0000 at
   V=32, 1.0000 at V=128, 0.9961 at V=512, 0.9893 at V=2048 — i.e. the choice
   matters only for a handful of rank-boundary codes in the tail, exactly as
   expected when the held-out 1,000 patients are 2.7% of the corpus.  Ties are
   broken by code string so the ladder is deterministic.  The rungs are nested:
   top-32 ⊂ top-128 ⊂ top-512 ⊂ top-2048.

2. EMPTY VISITS — **kept**.  This is the decision most likely to be challenged,
   so here is the whole argument.

   Truncating the vocabulary makes some visits lose all their codes.  Two
   options: drop those visits (and any patient left with none), or keep them as
   empty code sets.

   The choice is *forced* by the requirement that the top rung is the
   unmodified ``data/mimic``.  Dropping empties would give the four lower rungs
   a different visit count, a different patient count and a different
   code-set-size distribution from each other AND from the top rung — so V
   would be confounded with sequence structure, and, worse, the patient-level
   split would differ per rung: ``ehr_patient_split`` runs
   ``train_test_split`` over the *sorted unique SUBJECT_ID array*, so removing
   even one patient re-permutes the entire held-out set and the rungs stop
   being comparable at all.  Keeping every row makes the subject array
   byte-identical at every rung, hence the split identical **by construction**
   (asserted below against ``data/mimic/test_patient_ids.txt``), and makes
   patients, visits/patient, GENDER, age and EXPIRE_FLAG literally the same
   bytes at all five rungs.  Only the code sets move.  That is the simple,
   explainable ladder.

   The price, reported at every rung in ``summary.json`` and below: real empty
   visits appear, 8.94% at V=32, 3.56% at V=128, 0.79% at V=512, 0.12% at
   V=2048, 0% at full V.  The dropping alternative's cost is recorded too
   (``cardinality_ladder.drop_alternative`` in each summary.json): it would
   remove 4,308 visits and 3,251 patients at V=32, 1,717/1,389 at V=128,
   379/299 at V=512, 60/43 at V=2048 — i.e. up to 8.9% of the patient set,
   which is what re-permutes the split.

   ONE CONSEQUENCE THE PAPER MUST STATE (it is a head-dependent artifact, not a
   data artifact): ``run_seqsyntab._visit_code_count_pool`` builds the
   count-matched decoder's k-pool from **non-empty** training visits only and
   clamps k >= 1, so the fixed-focal head (``fix_no_fft``) can never emit an
   empty visit, while the AR head (``ar_mh``) can (EOC at step 0) and will
   learn the real rate.  At V=32 that is a ~9% density asymmetry between the
   two arms (focal decodes at the non-empty mean 4.04 codes/visit, AR at the
   all-visit mean 3.68); it shrinks to ~0.1% by V=2048.  R1 established that
   phi is not comparable across densities, so this asymmetry co-varies with V
   and could masquerade as part of a knee.  It is bounded and measurable —
   ``cooccur_metrics.py`` reports ``mean_codes_syn`` and ``frac_empty_syn`` per
   run — and the analysis script plots it alongside the gap.

3. THE CONFOUND YOU CANNOT REMOVE — truncation does not vary V alone.  Keeping
   only the top-V codes necessarily (a) raises mean per-code prevalence and
   (b) shortens mean codes/visit.  Both are reported at every rung so the paper
   can state exactly what varied:

       V      codes/visit   mean per-code prevalence   occurrence coverage
       32        3.68              0.11500                    31.1%
       128       6.44              0.05031                    54.5%
       512       9.47              0.01850                    80.1%
       2048     11.41              0.00557                    96.5%
       6558     11.82              0.00180                   100.0%

   Measured dependence follows (data_diagnostic.py, top-500 restriction):

       V      V_eff   TC_chowliu   TC_norm   bits/visit
       32      26.8      0.841      0.0547      0.841
       128     89.7      2.484      0.0748      2.412
       512    259.7      4.737      0.0818      4.674
       2048   532.7      4.740      0.0819      6.910
       6558   658.8      4.746      0.0820      7.745

   NOTE, and this is the whole point of the item: across the four *real*
   corpora V and TC_norm move in OPPOSITE directions (V up -> TC_norm down);
   along the ladder they move in the SAME direction (V up -> TC_norm up,
   0.055 -> 0.082).  Two families of points with opposite slopes in the
   (V, TC_norm) plane is precisely what makes a two-statistic map identifiable,
   which four collinear real corpora could never be.

   A CHEAP WAY TO HOLD codes/visit NEARER CONSTANT — described, deliberately
   NOT applied to the primary ladder:

     (i) OTHER-token truncation.  Map every out-of-vocabulary code to a single
         catch-all token instead of deleting it.  Every visit then keeps >= 1
         code (no empties at all), and codes/visit falls only through
         within-visit collisions of truncated codes — at V=32 it would be
         ~4.6 instead of 3.68.  Cost: the catch-all is a synthetic code with
         ~90% prevalence at V=32, a marginal unlike anything in real data, and
         it carries the *aggregate* of the truncated tail, so it injects
         dependence structure the ladder is supposed to be varying.  It changes
         what "V" means.
    (ii) ICD-hierarchy coarsening.  Replace each code by its 3-digit ICD root /
         chapter, giving a *coarsening* ladder (V falls, occurrence coverage
         stays 100%, codes/visit falls only via collisions).  This is a genuinely
         different and arguably better ladder — but it is not "the same corpus at
         lower V", it is a different labelling of the same events, and its rung
         positions are dictated by the ICD tree (~1000 / ~130 / ~19), not chosen.
   (iii) Per-rung visit subsampling to match a target codes/visit distribution.
         Holds density constant but throws away visits, reintroducing decision 2.

   The honest framing for the paper is: **the ladder varies V and, mechanically,
   density with it** — that is what "reducing the vocabulary" means — and the
   density is reported at every rung.  (i)/(ii) are pre-registered sensitivity
   ladders, not the primary.

4. WHAT IS *NOT* RETUNED — nothing.  ``PER_DATASET_ITERS`` /
   ``PER_DATASET_KWARGS`` entries for every rung mirror the ``mimic`` entry
   exactly (vae_iter=30, diff_iter=5000, batch_size=64, d_token=32).  See the
   comment block next to those entries in ``src/run_benchmark.py`` for the
   d_token=32-at-V=32 argument and the ``*_dtok8`` falsification control.

5. SELF-CHECK — before writing anything, the script rebuilds the *full-V* rung
   through exactly the same code path and asserts the result is byte-identical
   to ``data/mimic/mimic.csv``.  If the writer perturbs float formatting, quoting
   or column order, that assertion fires and no rung is written.  Every rung
   CSV is written from the source CSV read as raw strings, so SUBJECT_ID,
   visit_number, GENDER, age and EXPIRE_FLAG round-trip unchanged.

NOT REGISTERED IN ``SOURCES``
============================
Deliberately.  ``run_benchmark.SOURCES`` only supplies the *default* dataset
list; adding the rungs there would silently enlarge every full-grid run.  The
rungs are reachable via an explicit ``--datasets mimic_v512``, which is what
``paper1/scripts/launch_wave3_ladder.sh`` passes.
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import run_benchmark as rb  # noqa: E402

SOURCE_DATASET = "mimic"
MULTICAT_COL = "ICD9_CODE"
DEFAULT_RUNGS = (32, 128, 512, 2048)
DIAGNOSTICS_CSV = REPO / "results/eval/data_diagnostics.csv"
DIAGNOSTIC_TOOL = REPO / "paper1/tools/data_diagnostic.py"


# ---------------------------------------------------------------------------
# I/O helpers — the source CSV is read as raw strings so every column except
# the multi-hot one round-trips byte-for-byte into each rung.
# ---------------------------------------------------------------------------
def read_source_raw(data_root: Path):
    path = data_root / SOURCE_DATASET / f"{SOURCE_DATASET}.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    codes = [ast.literal_eval(c) if c else [] for c in raw[MULTICAT_COL]]
    # de-duplicate within a visit, preserving first-appearance order; the dense
    # multi-hot target in run_seqsyntab does scatter_add_ then clamp(max=1), so
    # a duplicated code inside a cell is already a single positive there.
    deduped = []
    for cell in codes:
        seen, out = set(), []
        for c in cell:
            if c not in seen:
                seen.add(c)
                out.append(c)
        deduped.append(out)
    return raw, deduped


def write_rung_csv(raw: pd.DataFrame, code_lists, out_csv: Path):
    df = raw.copy()
    df[MULTICAT_COL] = [repr(c) for c in code_lists]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)


def write_metadata(name: str, data_root: Path):
    src = json.loads((data_root / SOURCE_DATASET / "metadata_v2.json").read_text())
    table = src["tables"][SOURCE_DATASET]
    out = dict(src)
    out["tables"] = {name: table}
    (data_root / name / "metadata_v2.json").write_text(json.dumps(out, indent=2) + "\n")
    shutil.copyfile(data_root / SOURCE_DATASET / "_family.txt",
                    data_root / name / "_family.txt")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def rank_codes(code_lists, mask=None):
    """Codes ordered by visit prevalence (desc), ties broken by code string."""
    cnt = Counter()
    for i, cell in enumerate(code_lists):
        if mask is not None and not mask[i]:
            continue
        cnt.update(cell)
    return [c for c, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))], cnt


def rung_stats(raw: pd.DataFrame, code_lists, V_target: int, total_occ_full: int):
    n = np.array([len(c) for c in code_lists])
    nonempty = n > 0
    occ = int(n.sum())
    present = set()
    for c in code_lists:
        present.update(c)
    subj = raw["SUBJECT_ID"]
    vpp = raw.groupby("SUBJECT_ID").size()
    pats_all = subj.nunique()
    pats_nonempty = subj[nonempty].nunique()
    return {
        # --- schema shared with data/{eicu,mimic_iv}/summary.json ------------
        "n_rows": int(len(raw)),
        "n_patients": int(pats_all),
        "n_unique_codes": int(len(present)),
        "max_visits_per_patient": int(vpp.max()),
        "min_visits_per_patient": int(vpp.min()),
        "mean_visits_per_patient": float(vpp.mean()),
        "median_visits_per_patient": float(vpp.median()),
        "q90_visits_per_patient": float(vpp.quantile(0.90)),
        "q99_visits_per_patient": float(vpp.quantile(0.99)),
        "max_codes_per_visit": int(n.max()),
        "mean_codes_per_visit": float(n.mean()),
        "median_codes_per_visit": float(np.median(n)),
        "q90_codes_per_visit": float(np.quantile(n, 0.90)),
        "q99_codes_per_visit": float(np.quantile(n, 0.99)),
        "expire_rate": float(raw["EXPIRE_FLAG"].astype(int).mean()),
        "gender_f_rate": float((raw["GENDER"] == "F").mean()),
        # --- ladder-specific block ------------------------------------------
        "cardinality_ladder": {
            "source_dataset": SOURCE_DATASET,
            "V_target": int(V_target),
            "V_present": int(len(present)),
            "occurrence_coverage": float(occ / total_occ_full),
            "total_code_occurrences": occ,
            "empty_visit_policy": "keep",
            "empty_visits": int((~nonempty).sum()),
            "frac_empty_visits": float((~nonempty).mean()),
            "mean_codes_per_visit_all": float(n.mean()),
            "mean_codes_per_visit_nonempty": float(n[nonempty].mean()),
            "mean_code_prevalence": float(occ / len(raw) / max(len(present), 1)),
            "drop_alternative": {
                "note": "counts the ladder would have had under empty_visit_policy="
                        "'drop'; NOT applied (see module docstring, decision 2)",
                "visits_dropped": int((~nonempty).sum()),
                "patients_dropped": int(pats_all - pats_nonempty),
                "visits_kept": int(nonempty.sum()),
                "patients_kept": int(pats_nonempty),
            },
        },
    }


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def selfcheck_full_v(raw, code_lists, data_root: Path) -> None:
    """Round-trip the untruncated corpus through the writer; must be identical."""
    src = (data_root / SOURCE_DATASET / f"{SOURCE_DATASET}.csv").read_bytes()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "mimic.csv"
        write_rung_csv(raw, code_lists, tmp)
        got = tmp.read_bytes()
    if got != src:
        raise SystemExit(
            "[selfcheck] FAILED: rebuilding the full-V corpus through the rung "
            "writer does not reproduce data/mimic/mimic.csv byte-for-byte. "
            "Refusing to write any rung — a formatting drift here would make "
            "the top rung incomparable to the ladder.")
    print("[selfcheck] full-V round-trip is byte-identical to "
          "data/mimic/mimic.csv  OK")


def build(data_root: Path, rungs, force: bool):
    raw, code_lists = read_source_raw(data_root)
    selfcheck_full_v(raw, code_lists, data_root)

    ref_test = (data_root / SOURCE_DATASET / "test_patient_ids.txt")
    if not ref_test.exists():
        _df, _n, _c, _m, sk, _si = rb.load_dataset(SOURCE_DATASET, data_root)
        rb.ehr_patient_split(SOURCE_DATASET, _df, sk, data_root)
    ref_test_txt = ref_test.read_text()
    ref_train_txt = (data_root / SOURCE_DATASET / "train_patient_ids.txt").read_text()
    train_ids = set(ref_train_txt.split())

    # Rank on the TRAIN split only (decision 1), and report the overlap with a
    # full-corpus ranking so the "vocabulary selection leaked the test set"
    # objection is answered with a number rather than an assurance.
    train_mask = raw["SUBJECT_ID"].isin(train_ids).to_numpy()
    ranked_train, cnt_train = rank_codes(code_lists, mask=train_mask)
    ranked_all, cnt_all = rank_codes(code_lists)
    total_occ_full = int(sum(cnt_all.values()))
    print(f"[vocab] V_full={len(ranked_all)} codes, {total_occ_full} occurrences; "
          f"ranking on {int(train_mask.sum())} train visits "
          f"({len(cnt_train)} codes present in train)")

    rows = []
    for V in rungs:
        keep_list = ranked_train[:V]
        keep = set(keep_list)
        overlap = len(keep & set(ranked_all[:V])) / V
        print(f"[vocab] V={V:>5}: train-ranked vs full-corpus-ranked top-V "
              f"overlap = {overlap:.4f}")
        truncated = [[c for c in cell if c in keep] for cell in code_lists]

        name = f"mimic_v{V}"
        out_dir = data_root / name
        if out_dir.exists() and not force:
            print(f"[skip] {out_dir} exists (use --force to rebuild)")
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            write_rung_csv(raw, truncated, out_dir / f"{name}.csv")
            write_metadata(name, data_root)
            (out_dir / "vocabulary.txt").write_text("\n".join(keep_list) + "\n")

        stats = rung_stats(raw, truncated, V, total_occ_full)
        stats["cardinality_ladder"]["vocab_rank_split"] = "train"
        stats["cardinality_ladder"]["vocab_overlap_with_full_corpus_ranking"] = overlap

        # Materialise the split through the real code path and assert identity.
        df, _num, _cat, _mc, seq_key, _si = rb.load_dataset(name, data_root)
        rb.ehr_patient_split(name, df, seq_key, data_root)
        got_test = (out_dir / "test_patient_ids.txt").read_text()
        got_train = (out_dir / "train_patient_ids.txt").read_text()
        if got_test != ref_test_txt or got_train != ref_train_txt:
            raise SystemExit(
                f"[split] FAILED: {name}'s patient split differs from mimic's. "
                "The rungs are only comparable if the held-out patients are "
                "identical; something changed the SUBJECT_ID set.")
        stats["cardinality_ladder"]["split_identical_to_mimic"] = True
        (out_dir / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")

        cl = stats["cardinality_ladder"]
        rows.append({
            "dataset": name, "V_target": V, "V_present": cl["V_present"],
            "visits": stats["n_rows"], "patients": stats["n_patients"],
            "codes_per_visit": round(cl["mean_codes_per_visit_all"], 3),
            "codes_per_visit_nonempty": round(cl["mean_codes_per_visit_nonempty"], 3),
            "mean_code_prevalence": round(cl["mean_code_prevalence"], 5),
            "occ_coverage": round(cl["occurrence_coverage"], 4),
            "empty_visits": cl["empty_visits"],
            "frac_empty": round(cl["frac_empty_visits"], 4),
            "would_drop_visits": cl["drop_alternative"]["visits_dropped"],
            "would_drop_patients": cl["drop_alternative"]["patients_dropped"],
        })
        print(f"[write] {out_dir}  V={cl['V_present']}  "
              f"codes/visit={cl['mean_codes_per_visit_all']:.3f}  "
              f"empty={cl['frac_empty_visits']:.2%}")

    # Full-V top rung, reported for the table (not rebuilt — it *is* data/mimic).
    full = rung_stats(raw, code_lists, len(ranked_all), total_occ_full)
    cl = full["cardinality_ladder"]
    rows.append({
        "dataset": SOURCE_DATASET, "V_target": len(ranked_all),
        "V_present": cl["V_present"], "visits": full["n_rows"],
        "patients": full["n_patients"],
        "codes_per_visit": round(cl["mean_codes_per_visit_all"], 3),
        "codes_per_visit_nonempty": round(cl["mean_codes_per_visit_nonempty"], 3),
        "mean_code_prevalence": round(cl["mean_code_prevalence"], 5),
        "occ_coverage": 1.0, "empty_visits": 0, "frac_empty": 0.0,
        "would_drop_visits": 0, "would_drop_patients": 0,
    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Diagnostics: run data_diagnostic.py on each rung and APPEND to the shared CSV
# ---------------------------------------------------------------------------
def run_diagnostics(data_root: Path, rungs):
    if not DIAGNOSTICS_CSV.exists():
        raise SystemExit(f"[diag] {DIAGNOSTICS_CSV} missing; run data_diagnostic.py --all first")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "rungs.csv"
        cmd = [sys.executable, str(DIAGNOSTIC_TOOL), "--data-root", str(data_root),
               "--out", str(tmp), "--quiet"]
        for V in rungs:
            cmd += ["-d", f"mimic_v{V}"]
        print("[diag] " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(REPO))
        new = pd.read_csv(tmp)

    old = pd.read_csv(DIAGNOSTICS_CSV)
    backup = DIAGNOSTICS_CSV.with_suffix(
        f".backup_pre_r7_ladder_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv")
    old.to_csv(backup, index=False)
    merged = pd.concat([old[~old.dataset.isin(new.dataset)], new], ignore_index=True)
    merged = merged[old.columns.tolist()
                    + [c for c in merged.columns if c not in old.columns]]
    merged.to_csv(DIAGNOSTICS_CSV, index=False)
    print(f"[diag] backup -> {backup}")
    print(f"[diag] appended {len(new)} rung rows -> {DIAGNOSTICS_CSV}")
    cols = ["dataset", "V", "V_eff", "codes_per_visit_mean", "tc_chowliu_bits",
            "tc_norm", "tc_bits_per_visit"]
    print(new[[c for c in cols if c in new.columns]].to_string(index=False))
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", default=str(REPO / "data"), type=Path)
    ap.add_argument("--rungs", type=int, nargs="+", default=list(DEFAULT_RUNGS))
    ap.add_argument("--force", action="store_true",
                    help="rebuild rung directories that already exist")
    ap.add_argument("--diagnostics", action="store_true",
                    help="run paper1/tools/data_diagnostic.py on each rung and "
                         "append the rows to results/eval/data_diagnostics.csv")
    args = ap.parse_args(argv)

    unknown = [f"mimic_v{v}" for v in args.rungs if f"mimic_v{v}" not in rb.EHR_TEST_PATIENTS]
    if unknown:
        raise SystemExit(
            f"[registry] {unknown} are not in run_benchmark.EHR_TEST_PATIENTS; "
            "ehr_patient_split would raise KeyError. Add them before building.")

    table = build(args.data_root, args.rungs, args.force)
    print("\n=== R7 cardinality ladder ===")
    print(table.to_string(index=False))

    if args.diagnostics:
        run_diagnostics(args.data_root, args.rungs)
    else:
        print("\n[hint] re-run with --diagnostics to record V_eff / TC_chowliu / "
              "TC_norm / bits-per-visit for each rung in "
              "results/eval/data_diagnostics.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
