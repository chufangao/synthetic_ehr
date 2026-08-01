"""Visit-level *joint-structure* evaluation suite for synthetic EHR (paper1 R1/N3/N5).

Motivation
----------
The standard EHR-generation metric suite (per-code prevalence Pearson + one TSTR
task, as used by the HALO / PromptEHR literature and by ``src/eval.py``) is
**marginal**: it only asks whether each code occurs at the right rate. A generator
that reproduces every marginal exactly while destroying which codes co-occur
*within a visit* scores near-ceiling on it (run ``scrambled_null.py`` to build
exactly such a generator and see for yourself). This module adds the
joint-structure metrics that suite is blind to, and reports the marginal metric
alongside them so the contrast is visible in a single table.

Metrics (all computed at the **visit** level, i.e. one row per (patient, visit))
--------------------------------------------------------------------------------
1. ``cooccur_pearson_raw``  — build a visit x code binary matrix restricted to the
   top-K most prevalent REAL codes; C[i,j] = P(codes i and j both present in a
   visit). Pearson correlation between the real and synthetic C over the strict
   upper triangle. NOTE: raw co-occurrence is confounded by the marginals
   (C[i,j] >= p_i p_j - ...), so a marginal-only generator already scores high here.
2. ``cooccur_pearson_phi`` — the marginal-controlled version and the load-bearing
   metric: phi[i,j] = (C[i,j] - p_i p_j) / sqrt(p_i (1-p_i) p_j (1-p_j)), the
   correlation coefficient between the two code indicators. Getting the marginals
   right buys nothing here: a within-visit-independent generator has phi ~ 0 for
   all pairs regardless of how exact its marginals are. Pearson over the strict
   upper triangle of phi.
3. ``setsize_kl`` — KL(real || synth) between the per-visit code-set-size
   distributions over integer sizes 0..max (synth smoothed by ``--kl-alpha`` and
   renormalised so the KL is finite when synth misses a size that real has).
4. ``jaccard_nn_mean`` — mean over (subsampled) synthetic visits of the maximum
   Jaccard similarity to any (subsampled) real visit, over the FULL code vocabulary.
   Doubles as a copying / privacy signal: compare against ``jaccard_nn_real_base``,
   the same statistic computed for held-out REAL visits against the same real
   reference pool. jaccard_nn_mean >> jaccard_nn_real_base  =>  the generator is
   more similar to the training data than real data is to itself = copying.
   Empty synthetic visits are EXCLUDED from this mean (max-Jaccard is trivially 0
   for them); their share is reported separately as ``frac_empty_syn``.
5. ``prevalence_pearson`` — the *existing* marginal metric, recomputed here with
   ``src/eval.py``'s exact definition (patient-level prevalence per code, over the
   union of the real and synthetic vocabularies) so the marginal-vs-joint contrast
   lives in one table. ``prevalence_pearson_topk_visit`` is the visit-level, top-K
   restricted analogue that the co-occurrence matrices are built from.

6. ``cooccur_pearson_phi_selfscramble`` / ``phi_gain_over_selfscramble`` — the
   **per-run floor**. Each run is re-scored after column-permuting its OWN visit x code
   matrix: same marginals, same emission density, zero within-visit dependence. A
   healthy generator's floor is ~0, so its phi correlation is directly interpretable;
   a degenerate generator's floor can sit far above 0 (its phi score is then mostly a
   marginal artefact), and only the *gain* over the floor is attributable to modelled
   joint structure. Disable with ``--no-self-scramble``.

Degeneracy handling
-------------------
Some variants in this repo emit mostly-empty code lists. Nothing here crashes on
that: any correlation whose input has (near-)zero variance, and any statistic with
an empty support, returns NaN. Always read the results next to ``mean_codes_syn``
and ``frac_empty_syn`` — a variant that emits almost no codes cannot be compared
on joint structure in a meaningful way. The phi correlation is NOT comparable across
generators with very different emission densities: real MIMIC-III visits thinned to a
degenerate variant's set-size distribution score phi ~ 0.15, i.e. below what some
degenerate variants score. Use ``phi_gain_over_selfscramble`` and only compare runs of
similar ``mean_codes_syn``.

Reference / ceiling rows
------------------------
``--real-ceilings`` (on by default) appends four ``model=real`` rows that calibrate
the top of the scale. Read them together: every one of these metrics is a
finite-sample estimate, so the ceiling depends on how many visits the scored corpus
has.
  * ``train_half_vs_disjoint_half`` — two DISJOINT halves of the real training split
                                (~23k visits each) scored against each other. The
                                honest finite-sample ceiling.
  * ``train_half_vs_train``   — the same half scored against the *full* train
                                reference; optimistic, since the half is contained
                                in the reference.
  * ``holdout_vs_train``      — the 1000 held-out real patients (~1.3k visits) vs the
                                real training reference. A *small-sample* row: its phi
                                is far below 1 from estimation noise alone, so it is
                                not the ceiling for 46k-visit corpora.
  * ``holdout_half_vs_half``  — ~500 held-out patients: the noise floor at that size.

Usage (one command; writes the tidy CSV consumed by the paper tables)
---------------------------------------------------------------------
  conda run -n longehr python paper1/tools/cooccur_metrics.py \
      --dataset mimic --data-dir data --results-dir results \
      --models seqsyntab halo promptehr --top-k 200 \
      --out results/eval/cooccur_metrics.csv

Restrict to a few runs with ``--models`` / ``--variants``; ``--top-k`` sets K;
``--jaccard-n-syn`` / ``--jaccard-n-real`` set the Jaccard subsample sizes
(recorded in the output CSV). GPU-free; runtime is a few minutes for ~20 runs.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import warnings
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmark import ehr_patient_split, load_dataset  # noqa: E402
from scrambled_null import column_permute  # noqa: E402


def discover_runs(results_dir, models_filter=None, datasets_filter=None, variants_filter=None):
    """Yield (model, dataset, variant, synth_path) for each successful run.

    Same directory contract as ``src/eval.py:discover_runs`` (results/<model>/<dataset>/
    <variant>/{synth.csv,config.json,status.json}), reimplemented here so this tool
    stays importable without the heavy eval-time dependencies (torch, sdmetrics).
    """
    results_dir = Path(results_dir)
    if not results_dir.exists():
        return
    for model_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        if model_dir.name == "eval":
            continue
        if models_filter and model_dir.name not in models_filter:
            continue
        for ds_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            if datasets_filter and ds_dir.name not in datasets_filter:
                continue
            for var_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
                if variants_filter and var_dir.name not in variants_filter:
                    continue
                synth, cfg, stat = (var_dir / "synth.csv", var_dir / "config.json",
                                    var_dir / "status.json")
                if not (synth.exists() and cfg.exists()):
                    continue
                if stat.exists():
                    try:
                        if json.load(open(stat)).get("status") != "success":
                            continue
                    except Exception:
                        continue
                yield model_dir.name, ds_dir.name, var_dir.name, synth

# ----------------------------------------------------------------------------- corpus


def _parse_codes(x):
    """Parse one multi-categorical cell into a list of str codes (robust to NaN/'')."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [str(c) for c in x]
    if x is None:
        return []
    if isinstance(x, float) and np.isnan(x):
        return []
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return []
    try:
        v = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return [s]
    if isinstance(v, (list, tuple, set)):
        return [str(c) for c in v]
    return [str(v)]


class Corpus:
    """A visit-level view of an EHR table: one code *set* per (patient, visit) row."""

    def __init__(self, subjects, code_sets):
        self.subjects = np.asarray(subjects, dtype=object)
        self.code_sets = code_sets            # list[set[str]]
        self.sizes = np.array([len(s) for s in code_sets], dtype=np.int64)

    @classmethod
    def from_df(cls, df, seq_key, code_col):
        subs = df[seq_key].astype(str).to_numpy()
        sets = [set(_parse_codes(v)) for v in df[code_col].to_numpy()]
        return cls(subs, sets)

    def __len__(self):
        return len(self.code_sets)

    def subset_by_subject(self, keep_ids):
        keep = np.fromiter((s in keep_ids for s in self.subjects), dtype=bool,
                           count=len(self.subjects))
        idx = np.flatnonzero(keep)
        return self.take(idx)

    def take(self, idx):
        return Corpus(self.subjects[idx], [self.code_sets[i] for i in idx])

    # --- derived structures -------------------------------------------------
    def visit_counts(self):
        """dict code -> number of visits containing it."""
        cnt = {}
        for s in self.code_sets:
            for c in s:
                cnt[c] = cnt.get(c, 0) + 1
        return cnt

    def patient_counts(self):
        """dict code -> number of *patients* with >=1 visit containing it (eval.py's unit)."""
        seen = {}
        for sub, s in zip(self.subjects, self.code_sets):
            for c in s:
                seen.setdefault(c, set()).add(sub)
        return {c: len(v) for c, v in seen.items()}

    def n_patients(self):
        return len(set(self.subjects.tolist()))

    def binary_matrix(self, code_index):
        """CSR visit x |code_index| binary matrix over the given code -> column map."""
        indptr, indices = [0], []
        for s in self.code_sets:
            cols = [code_index[c] for c in s if c in code_index]
            indices.extend(cols)
            indptr.append(len(indices))
        data = np.ones(len(indices), dtype=np.float32)
        return sparse.csr_matrix(
            (data, np.asarray(indices, dtype=np.int64), np.asarray(indptr, dtype=np.int64)),
            shape=(len(self.code_sets), len(code_index)))


# ----------------------------------------------------------------------------- math


def _cooccur(B):
    """(p, C, phi) from a visit x K binary CSR matrix.  n = number of visits."""
    n = max(B.shape[0], 1)
    p = np.asarray(B.sum(axis=0)).ravel() / n
    C = np.asarray((B.T @ B).todense(), dtype=np.float64) / n
    denom = np.sqrt(p * (1.0 - p))
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (C - np.outer(p, p)) / np.outer(denom, denom)
    return p, C, phi


def _ut(M):
    iu = np.triu_indices(M.shape[0], k=1)
    return M[iu]


def _corr(a, b):
    """Pearson r that returns NaN (not a crash/warning) on degenerate input."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok], b[ok]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = np.corrcoef(a, b)[0, 1]
    return float(r)


def setsize_kl(real_sizes, syn_sizes, alpha=1e-6):
    """KL(real || synth) over integer code-set sizes; synth smoothed by `alpha`."""
    if len(real_sizes) == 0 or len(syn_sizes) == 0:
        return float("nan")
    hi = int(max(real_sizes.max(), syn_sizes.max()))
    bins = np.arange(hi + 2)
    p = np.histogram(real_sizes, bins=bins)[0].astype(np.float64)
    q = np.histogram(syn_sizes, bins=bins)[0].astype(np.float64)
    p /= p.sum()
    q = (q + alpha) / (q.sum() + alpha * len(q))
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


def jaccard_nn_mean(query, pool, n_query, n_pool, rng, block=256):
    """Mean over `query` visits of max Jaccard to any `pool` visit.

    Uses the FULL vocabulary (the union of the sampled query and pool codes), not the
    top-K co-occurrence vocabulary: a synthetic visit gets no credit for rare codes the
    real visit lacks, and vice versa. Subsamples to (n_query, n_pool) visits for
    tractability; empty query visits are dropped (their max-Jaccard is trivially 0).
    Returns (mean, n_query_used, n_pool_used).
    """
    qi = np.flatnonzero(query.sizes > 0)
    pi = np.flatnonzero(pool.sizes > 0)
    if len(qi) == 0 or len(pi) == 0:
        return float("nan"), 0, len(pi)
    if len(qi) > n_query:
        qi = rng.choice(qi, size=n_query, replace=False)
    if len(pi) > n_pool:
        pi = rng.choice(pi, size=n_pool, replace=False)
    q_corpus, p_corpus = query.take(qi), pool.take(pi)
    vocab = sorted({c for s in q_corpus.code_sets for c in s} |
                   {c for s in p_corpus.code_sets for c in s})
    full_index = {c: j for j, c in enumerate(vocab)}
    Q = q_corpus.binary_matrix(full_index)
    P = p_corpus.binary_matrix(full_index)
    qs = np.asarray(Q.sum(axis=1)).ravel()
    ps = np.asarray(P.sum(axis=1)).ravel()
    Pt = P.T.tocsc()
    best = np.zeros(Q.shape[0], dtype=np.float32)
    for s in range(0, Q.shape[0], block):
        e = min(s + block, Q.shape[0])
        inter = np.asarray((Q[s:e] @ Pt).todense(), dtype=np.float32)
        union = qs[s:e, None] + ps[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        best[s:e] = jac.max(axis=1)
    # Query visits whose codes are all outside `code_index` contribute 0, which is
    # correct: they share nothing with the pool under the shared vocabulary.
    return float(best.mean()), int(Q.shape[0]), int(P.shape[0])


def prevalence_pearson_patient(real: Corpus, syn: Corpus):
    """eval.py's Prevalence_Pearson: per-code patient-level prevalence, union vocab."""
    n_r, n_s = real.n_patients(), syn.n_patients()
    if n_r == 0 or n_s == 0:
        return float("nan")
    rc, sc = real.patient_counts(), syn.patient_counts()
    if not rc or not sc:
        return float("nan")
    codes = sorted(set(rc) | set(sc))
    r = np.array([rc.get(c, 0) for c in codes], float) / n_r
    s = np.array([sc.get(c, 0) for c in codes], float) / n_s
    return _corr(r, s)


# ----------------------------------------------------------------------------- driver


def self_scramble_phi(tgt: Corpus, code_index, f_r, rng, reps=3):
    """phi-correlation of the target's OWN column-permuted copies against the real phi.

    Column-permuting a corpus keeps its marginals and (almost exactly) its set sizes but
    destroys every within-visit dependence, so this is a *per-run floor*: the score the
    run would get with zero joint structure at its own emission density and its own
    (possibly wrong) marginals. For a healthy generator the floor is ~0, so the raw phi
    correlation is directly interpretable. For a degenerate generator the floor can sit
    far from 0 (its phi score is then largely a marginal artefact), and only
    ``phi_gain_over_selfscramble`` is attributable to modelled joint structure.

    Returns (mean, std) over `reps` independent permutations. The std is itself
    informative: on near-empty generators it is large (~0.1-0.2), which says the phi
    estimate for those runs is dominated by sampling noise.
    """
    if not np.any(tgt.sizes > 0):
        return float("nan"), float("nan")
    vocab = sorted({c for s in tgt.code_sets for c in s})
    vals = []
    for _ in range(max(1, reps)):
        perm = column_permute(tgt.code_sets, vocab, rng)
        _, _, phi = _cooccur(Corpus(tgt.subjects, perm).binary_matrix(code_index))
        vals.append(_corr(f_r, _ut(phi)))
    return float(np.mean(vals)), float(np.std(vals))


def evaluate(ref: Corpus, ref_ref, code_index, tgt: Corpus, args, rng):
    """All metrics for one target corpus against a precomputed real reference."""
    p_r, C_r, phi_r = ref_ref
    B_s = tgt.binary_matrix(code_index)
    p_s, C_s, phi_s = _cooccur(B_s)

    c_r, c_s = _ut(C_r), _ut(C_s)
    f_r, f_s = _ut(phi_r), _ut(phi_s)
    jac, n_q, n_p = jaccard_nn_mean(tgt, ref,
                                    args.jaccard_n_syn, args.jaccard_n_real, rng)
    n_syn = len(tgt)

    def _nanmean(x):
        """np.nanmean that yields NaN (silently) on an all-NaN slice — the
        degenerate case where the synthetic corpus contains no codes at all."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(np.nanmean(x))

    phi_r_corr = _corr(f_r, f_s)
    phi_floor, phi_floor_sd = (self_scramble_phi(tgt, code_index, f_r, rng,
                                                 reps=args.self_scramble_reps)
                               if args.self_scramble else (float("nan"), float("nan")))
    return {
        "top_k": len(code_index),
        "cooccur_pearson_raw": _corr(c_r, c_s),
        "cooccur_pearson_phi": phi_r_corr,
        "cooccur_pearson_phi_selfscramble": phi_floor,
        "cooccur_pearson_phi_selfscramble_sd": phi_floor_sd,
        "phi_gain_over_selfscramble": phi_r_corr - phi_floor,
        "setsize_kl": setsize_kl(ref.sizes, tgt.sizes, alpha=args.kl_alpha),
        "jaccard_nn_mean": jac,
        "prevalence_pearson": prevalence_pearson_patient(ref, tgt),
        "n_real_visits": len(ref),
        "n_syn_visits": n_syn,
        "mean_codes_real": float(ref.sizes.mean()) if len(ref) else float("nan"),
        "mean_codes_syn": float(tgt.sizes.mean()) if n_syn else float("nan"),
        "frac_empty_syn": float((tgt.sizes == 0).mean()) if n_syn else float("nan"),
        # --- diagnostics beyond the required columns -------------------------
        "cooccur_l1": float(np.abs(c_r - c_s).mean()),
        "phi_l1": _nanmean(np.abs(f_r - f_s)),
        "phi_real_mean_abs": _nanmean(np.abs(f_r)),
        "phi_syn_mean_abs": _nanmean(np.abs(f_s)),
        "prevalence_pearson_topk_visit": _corr(p_r, p_s),
        # mean set size among NON-empty synthetic visits: read jaccard_nn_mean next to
        # this — a generator emitting 1-code visits scores a spuriously high nearest-
        # neighbour Jaccard (a 1-code visit matches any real 1-code visit exactly).
        "mean_codes_syn_nonempty": (float(tgt.sizes[tgt.sizes > 0].mean())
                                    if np.any(tgt.sizes > 0) else float("nan")),
        "n_real_patients": ref.n_patients(),
        "n_syn_patients": tgt.n_patients(),
        "jaccard_n_query": n_q,
        "jaccard_n_pool": n_p,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="mimic")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--results-dir", default=str(REPO / "results"))
    ap.add_argument("--models", nargs="+", default=None,
                    help="Model dirs under --results-dir (default: all).")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="Variant dirs to keep (default: all).")
    ap.add_argument("--exclude-variants", nargs="+", default=None,
                    help="fnmatch patterns of variant dirs to drop (e.g. 'halo_*' dpo_tuned).")
    ap.add_argument("--top-k", type=int, default=200,
                    help="Number of most-prevalent REAL codes used for the co-occurrence matrices.")
    ap.add_argument("--jaccard-n-syn", type=int, default=2000,
                    help="Synthetic visits subsampled for Jaccard-to-nearest-real.")
    ap.add_argument("--jaccard-n-real", type=int, default=10000,
                    help="Real visits in the Jaccard nearest-neighbour pool.")
    ap.add_argument("--self-scramble", dest="self_scramble", action="store_true", default=True,
                    help="Also score each run's own column-permuted copy: a per-run "
                         "zero-joint-structure floor at that run's marginals and emission "
                         "density (default: on).")
    ap.add_argument("--no-self-scramble", dest="self_scramble", action="store_false")
    ap.add_argument("--self-scramble-reps", type=int, default=3,
                    help="Independent permutations averaged for the per-run floor.")
    ap.add_argument("--kl-alpha", type=float, default=1e-6,
                    help="Additive smoothing on the synthetic set-size histogram.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real-ceilings", dest="real_ceilings", action="store_true", default=True,
                    help="Append real-vs-real ceiling rows (default: on).")
    ap.add_argument("--no-real-ceilings", dest="real_ceilings", action="store_false")
    ap.add_argument("--out", default=str(REPO / "results/eval/cooccur_metrics.csv"))
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)

    # --- real reference: the training split the generators actually saw -------
    df, _num, _cat, multicat, seq_key, seq_idx = load_dataset(args.dataset, data_dir)
    code_col = multicat[0]
    train_ids, test_ids = ehr_patient_split(args.dataset, df, seq_key, data_dir=data_dir)
    train_ids, test_ids = set(map(str, train_ids)), set(map(str, test_ids))

    full = Corpus.from_df(df, seq_key, code_col)
    real_train = full.subset_by_subject(train_ids)
    real_test = full.subset_by_subject(test_ids)

    vc = real_train.visit_counts()
    top = [c for c, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:args.top_k]]
    code_index = {c: j for j, c in enumerate(top)}
    ref_ref = _cooccur(real_train.binary_matrix(code_index))
    print(f"[cooccur] {args.dataset}: real train visits={len(real_train)} "
          f"patients={real_train.n_patients()} vocab={len(vc)} top-K={len(top)} "
          f"mean codes/visit={real_train.sizes.mean():.2f} "
          f"|phi|_real={np.nanmean(np.abs(_ut(ref_ref[2]))):.4f}", flush=True)

    # --- Jaccard baseline: held-out real visits vs the same real-train pool ---
    base_jac, _, _ = jaccard_nn_mean(real_test, real_train,
                                     args.jaccard_n_syn, args.jaccard_n_real,
                                     np.random.default_rng(args.seed))
    print(f"[cooccur] real-vs-heldout-real Jaccard-NN baseline = {base_jac:.4f}", flush=True)

    rows = []

    def add(model, variant, tgt, note="", ref_corpus=None):
        """Score `tgt` against the real reference (or a custom disjoint one)."""
        ref_c = ref_corpus if ref_corpus is not None else real_train
        ref_stats = ref_ref if ref_corpus is None else _cooccur(ref_c.binary_matrix(code_index))
        m = evaluate(ref_c, ref_stats, code_index, tgt, args, np.random.default_rng(args.seed))
        m.update({"model": model, "dataset": args.dataset, "variant": variant,
                  "jaccard_nn_real_base": base_jac, "note": note})
        rows.append(m)
        print(f"[cooccur] {model}/{variant:<26} phi={m['cooccur_pearson_phi']:.3f} "
              f"(floor {m['cooccur_pearson_phi_selfscramble']:+.3f}"
              f"+-{m['cooccur_pearson_phi_selfscramble_sd']:.3f}) "
              f"raw={m['cooccur_pearson_raw']:.3f} prev={m['prevalence_pearson']:.3f} "
              f"kl={m['setsize_kl']:.3f} jacNN={m['jaccard_nn_mean']:.3f} "
              f"codes/visit={m['mean_codes_syn']:.2f} empty={m['frac_empty_syn']:.1%}", flush=True)

    # --- every discovered synthetic run --------------------------------------
    for model, ds, variant, synth_path in discover_runs(
            results_dir, models_filter=set(args.models) if args.models else None,
            datasets_filter={args.dataset},
            variants_filter=set(args.variants) if args.variants else None):
        if args.exclude_variants and any(fnmatch(variant, pat) for pat in args.exclude_variants):
            continue
        syn_df = pd.read_csv(synth_path)
        if code_col not in syn_df.columns or seq_key not in syn_df.columns:
            print(f"[cooccur] skip {model}/{variant}: missing {seq_key}/{code_col}")
            continue
        add(model, variant, Corpus.from_df(syn_df, seq_key, code_col))

    # --- real-vs-real ceilings -----------------------------------------------
    if args.real_ceilings:
        add("real", "holdout_vs_train", real_test,
            "held-out real patients vs the real training reference (comparable ceiling)")
        tr_subj = np.array(sorted(set(real_train.subjects.tolist())), dtype=object)
        perm = np.random.default_rng(args.seed).permutation(len(tr_subj))
        half_a = set(tr_subj[perm[: len(tr_subj) // 2]].tolist())
        half_b = set(tr_subj[perm[len(tr_subj) // 2:]].tolist())
        add("real", "train_half_vs_train", real_train.subset_by_subject(half_a),
            "half the real train patients vs the FULL real train reference (optimistic: "
            "the half is contained in the reference)")
        add("real", "train_half_vs_disjoint_half", real_train.subset_by_subject(half_a),
            "disjoint real train halves (~23k visits each): the honest finite-sample "
            "ceiling; reference is the other half, not the full train split",
            ref_corpus=real_train.subset_by_subject(half_b))
        te_subj = np.array(sorted(set(real_test.subjects.tolist())), dtype=object)
        permt = np.random.default_rng(args.seed).permutation(len(te_subj))
        te_a = set(te_subj[permt[: len(te_subj) // 2]].tolist())
        add("real", "holdout_half_vs_half", real_test.subset_by_subject(te_a),
            "half the held-out real patients (~500) vs the real train reference (small-sample ceiling)")

    cols = ["model", "dataset", "variant", "top_k",
            "cooccur_pearson_raw", "cooccur_pearson_phi",
            "cooccur_pearson_phi_selfscramble", "cooccur_pearson_phi_selfscramble_sd",
            "phi_gain_over_selfscramble", "setsize_kl",
            "jaccard_nn_mean", "prevalence_pearson",
            "n_real_visits", "n_syn_visits",
            "mean_codes_real", "mean_codes_syn", "frac_empty_syn",
            # diagnostics
            "jaccard_nn_real_base", "mean_codes_syn_nonempty", "cooccur_l1", "phi_l1",
            "phi_real_mean_abs", "phi_syn_mean_abs", "prevalence_pearson_topk_visit",
            "n_real_patients", "n_syn_patients", "jaccard_n_query", "jaccard_n_pool", "note"]
    out = pd.DataFrame(rows)[cols].sort_values(["model", "variant"]).reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[cooccur] wrote {args.out}  ({len(out)} rows)", flush=True)
    return out


if __name__ == "__main__":
    main()
