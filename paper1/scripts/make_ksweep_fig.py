"""paper1 R8b — the unmasking-step sweep figure (joint-capability spectrum).

Builds ``results/eval/mdlm_ksweep.csv`` (one tidy row per denoising-step count K)
from the two scoring passes, then renders
``paper1/images/fig_joint_capability_spectrum.pdf``.

    conda run -n longehr python paper1/scripts/make_ksweep_fig.py

What is being varied
--------------------
ONE trained MDLM-EHR checkpoint (``results/mdlm_ehr/mimic/wk5_baseline``,
freq_alpha=0) is sampled at K in {1, 2, 4, 8, 16, 32, 64, 128} denoising steps.
Weights, seed, data split and decoder are identical across cells; only the
sampler's step count changes. Within a single denoising step an absorbing-state
masked-diffusion LM emits every still-masked position conditionally
independently given the current partial sequence — exactly the factorization a
sigmoid multi-hot ("focal") head is stuck with — so K=1 is the factorized end of
the decoder-head axis and large K walks toward the autoregressive end.

PARITY CAVEAT (must survive into any caption that uses this figure)
------------------------------------------------------------------
The checkpoint was trained under paper2's objective and compute budget, not
paper1's protocol. The *absolute* level of the MDLM curve is therefore NOT
comparable to the seqsyntab / HALO rows; those are drawn as reference bands to
give the y-axis a scale, not as a head-to-head ranking. The SHAPE of the curve
(its monotonicity, its span, where it saturates) is a strictly within-model
comparison and is the actual claim.

Style: matplotlib only (no seaborn), matched to paper1/scripts/make_figs.py
(serif, NeurIPS sizing, colorblind palette, top/right spines off).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper1" / "tools"))
KSWEEP_COOCCUR = REPO / "results/eval/cooccur_metrics_ksweep.csv"
KSWEEP_AGG     = REPO / "results/eval/aggregate_metrics_r8b.csv"
# The focal-head reference lives in whichever of these the R4 re-decode agent
# wrote; they are concatenated (first hit wins) so the figure does not depend on
# which file that pass happened to land in.
REF_COOCCUR    = [REPO / "results/eval/cooccur_metrics.csv",
                  REPO / "results/eval/cooccur_redecode.csv",
                  REPO / "results/eval/cooccur_decode_invariance.csv"]
REF_AGG        = REPO / "results/eval/aggregate_metrics.csv"
OUT_CSV        = REPO / "results/eval/mdlm_ksweep.csv"
DENSITY_CACHE  = REPO / "results/eval/mdlm_ksweep_density_matched.csv"
OUT_FIG        = REPO / "paper1/images/fig_joint_capability_spectrum.pdf"

KS = [1, 2, 4, 8, 16, 32, 64, 128]
# Encoded stream length of the wk5_baseline checkpoint (auto-fit from the q99.5
# of the encoded-length distribution on MIMIC-III train). With K steps the
# absorbing sampler commits ~TOTAL_LEN/K positions per step, all of them drawn
# conditionally independently, so TOTAL_LEN/K is the *parallelism* of the cell:
# 126 at K=1 (one shot, fully factorized) down to <1 at K=128 (>=1 step per
# token, the sequential limit).
TOTAL_LEN = 126

# --- style (mirrors make_figs.py, minus the seaborn dependency) --------------
plt.rcParams.update({
    "font.family": "serif",
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#c8c8c8",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
# seaborn "colorblind" palette, inlined so the module needs no seaborn.
CB = ["#0173B2", "#DE8F05", "#029E73", "#D55E00", "#CC78BC",
      "#CA9161", "#FBAFE4", "#949494", "#ECE133", "#56B4E9"]
AR_COLOR    = "#1F4E79"   # same deep blue make_figs.py uses for the AR head
FOCAL_COLOR = "#C04F15"   # same deep terracotta for the focal head
MDLM_COLOR  = "#029E73"   # colorblind-green; MDLM is a third family


# ---------------------------------------------------------------------------
# Reference levels. Every one is read from an on-disk eval CSV when the row is
# present; the literals are the values those rows held on 2026-07-26 and act as
# a fallback so the figure is reproducible even if a CSV is mid-rebuild.
# ---------------------------------------------------------------------------
def _lookup(df, model, variants, col, default):
    if df is None:
        return default, "literal"
    for v in variants:
        hit = df[(df.model == model) & (df.variant == v)]
        if len(hit) and pd.notna(hit.iloc[0][col]):
            return float(hit.iloc[0][col]), v
    return default, "literal"


def _maybe(paths):
    frames = []
    for p in ([paths] if isinstance(paths, Path) else paths):
        try:
            d = pd.read_csv(p)
        except (OSError, pd.errors.EmptyDataError):
            continue
        frames.append(d[d.dataset == "mimic"] if "dataset" in d.columns else d)
    return pd.concat(frames, ignore_index=True) if frames else None


def reference_levels():
    co, ag = _maybe(REF_COOCCUR), _maybe(REF_AGG)
    r = {}
    # --- phi (top-200 marginal-controlled co-occurrence Pearson) -------------
    r["phi_ceiling"], _ = _lookup(co, "real", ["train_half_vs_disjoint_half"],
                                  "cooccur_pearson_phi", 0.941)
    r["phi_halo"], _ = _lookup(co, "halo", ["baseline"], "cooccur_pearson_phi", 0.912)
    ar_phi = []
    for v in ("ar_mh", "ar_mh_fm", "ar_mh_pooled_latent"):
        val, _ = _lookup(co, "seqsyntab", [v], "cooccur_pearson_phi", None)
        if val is not None:
            ar_phi.append(val)
    r["phi_ar_lo"], r["phi_ar_hi"] = (min(ar_phi), max(ar_phi)) if ar_phi else (0.875, 0.884)
    # The *fixed* focal head: the no_fft weights re-decoded with the
    # count-matched top-k rule (paper1 R4), i.e. a competent factorized head.
    r["phi_focal"], _ = _lookup(co, "seqsyntab",
                                ["fix_no_fft_redecode", "fix_no_fft"],
                                "cooccur_pearson_phi", 0.563)
    r["phi_null"], _ = _lookup(co, "seqsyntab", ["null_scrambled_colperm_bylabel"],
                               "cooccur_pearson_phi", 0.137)
    # --- MLE_Synth (downstream TSTR accuracy) --------------------------------
    r["mle_real"], _ = _lookup(ag, "halo", ["baseline"], "MLE_Real_Accuracy", 0.830)
    r["mle_halo"], _ = _lookup(ag, "halo", ["baseline"], "MLE_Synth_Accuracy", 0.801)
    ar_mle = []
    for v in ("ar_mh", "ar_mh_fm", "ar_mh_pooled_latent"):
        val, _ = _lookup(ag, "seqsyntab", [v], "MLE_Synth_Accuracy", None)
        if val is not None:
            ar_mle.append(val)
    r["mle_ar_lo"], r["mle_ar_hi"] = (min(ar_mle), max(ar_mle)) if ar_mle else (0.789, 0.804)
    r["mle_focal"], _ = _lookup(ag, "seqsyntab", ["fix_no_fft_redecode", "fix_no_fft"],
                                "MLE_Synth_Accuracy", None)
    # Majority-class floor: what a constant predictor gets on this TSTR task.
    r["mle_floor"] = 0.633
    return r


# ---------------------------------------------------------------------------
# Density control
#
# phi is NOT comparable across corpora with very different emission densities
# (cooccur_metrics.py says so in its own docstring), and this sweep has a
# density trend baked in: more denoising steps -> more codes per visit. So the
# raw phi-vs-K curve confounds "more joint structure" with "denser visits".
# The control below removes the confound by COUNT-MATCHING each synthetic
# corpus to the real visit-size distribution before scoring: synthetic visits
# are sorted by size, paired by rank with a bootstrap draw from the real size
# distribution, and thinned to that target by dropping codes uniformly at
# random. Random thinning of a code set cannot *create* within-visit
# dependence, so any phi that survives is attributable to the model.
# ---------------------------------------------------------------------------
def density_matched_phi(seed=0, reps=3):
    """Recompute top-200 phi for each K after count-matching to real set sizes."""
    from cooccur_metrics import (Corpus, _cooccur, _ut, _corr, discover_runs)
    sys.path.insert(0, str(REPO / "src"))
    from run_benchmark import ehr_patient_split, load_dataset

    df, _n, _c, multicat, seq_key, _si = load_dataset("mimic", REPO / "data")
    code_col = multicat[0]
    train_ids, _ = ehr_patient_split("mimic", df, seq_key, data_dir=REPO / "data")
    full = Corpus.from_df(df, seq_key, code_col)
    real = full.subset_by_subject(set(map(str, train_ids)))
    vc = real.visit_counts()
    top = [c for c, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:200]]
    code_index = {c: j for j, c in enumerate(top)}
    ref_phi = _ut(_cooccur(real.binary_matrix(code_index))[2])
    real_sizes = np.sort(real.sizes)

    runs = {v: p for _m, _d, v, p in discover_runs(
        REPO / "results", models_filter={"mdlm_ehr"}, datasets_filter={"mimic"},
        variants_filter={f"ksweep_k{k}" for k in KS})}

    rows = []
    for k in KS:
        path = runs.get(f"ksweep_k{k}")
        if path is None:
            continue
        syn = Corpus.from_df(pd.read_csv(path), seq_key, code_col)
        order = np.argsort(syn.sizes, kind="stable")
        vals, sizes = [], []
        for r in range(reps):
            rng = np.random.default_rng(seed + r)
            # rank-matched bootstrap draw from the real size distribution
            targets = np.sort(rng.choice(real_sizes, size=len(syn), replace=True))
            tgt_by_visit = np.empty(len(syn), dtype=np.int64)
            tgt_by_visit[order] = targets
            thinned = []
            for s, t in zip(syn.code_sets, tgt_by_visit):
                if len(s) <= t:
                    thinned.append(s)
                else:
                    lst = sorted(s)
                    thinned.append(set(rng.choice(lst, size=int(t), replace=False)))
            c2 = Corpus(syn.subjects, thinned)
            vals.append(_corr(ref_phi, _ut(_cooccur(c2.binary_matrix(code_index))[2])))
            sizes.append(float(c2.sizes.mean()))
        rows.append({"K": k,
                     "phi_density_matched": float(np.mean(vals)),
                     "phi_density_matched_sd": float(np.std(vals)),
                     "mean_codes_syn_matched": float(np.mean(sizes)),
                     "mean_codes_real": float(real.sizes.mean())})
        print(f"[density] K={k:<4} phi_matched={rows[-1]['phi_density_matched']:.3f}"
              f" +-{rows[-1]['phi_density_matched_sd']:.3f}"
              f"  codes/visit {syn.sizes.mean():.2f} -> "
              f"{rows[-1]['mean_codes_syn_matched']:.2f}"
              f" (real {rows[-1]['mean_codes_real']:.2f})", flush=True)
    out = pd.DataFrame(rows)
    DENSITY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(DENSITY_CACHE, index=False)
    return out


# ---------------------------------------------------------------------------
# Build the tidy per-K table
# ---------------------------------------------------------------------------
def build_table():
    co = pd.read_csv(KSWEEP_COOCCUR)
    co = co[(co.model == "mdlm_ehr") & (co.variant.str.startswith("ksweep_k"))]
    try:
        ag = pd.read_csv(KSWEEP_AGG)
        ag = ag[(ag.model == "mdlm_ehr") & (ag.variant.str.startswith("ksweep_k"))]
    except (OSError, pd.errors.EmptyDataError):
        ag = pd.DataFrame(columns=["variant"])

    rows = []
    for k in KS:
        var = f"ksweep_k{k}"
        c = co[co.variant == var]
        a = ag[ag.variant == var]
        if not len(c):
            continue
        c = c.iloc[0]
        row = {
            "K": k,
            "variant": var,
            "tokens_committed_per_step": TOTAL_LEN / k,
            "cooccur_pearson_phi": c["cooccur_pearson_phi"],
            "phi_selfscramble_floor": c["cooccur_pearson_phi_selfscramble"],
            "phi_gain_over_selfscramble": c["phi_gain_over_selfscramble"],
            "cooccur_pearson_raw": c["cooccur_pearson_raw"],
            "setsize_kl": c["setsize_kl"],
            "jaccard_nn_mean": c["jaccard_nn_mean"],
            "prevalence_pearson_cooccur": c["prevalence_pearson"],
            "mean_codes_syn": c["mean_codes_syn"],
            "frac_empty_syn": c["frac_empty_syn"],
            "n_syn_visits": c["n_syn_visits"],
        }
        if len(a):
            a = a.iloc[0]
            for src, dst in [("MLE_Synth_Accuracy", "MLE_Synth"),
                             ("MLE_Real_Accuracy", "MLE_Real"),
                             ("Prevalence_Pearson", "Prevalence_Pearson"),
                             ("MLE_Difference", "MLE_Difference")]:
                row[dst] = a[src] if src in a.index else np.nan
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values("K").reset_index(drop=True)
    if DENSITY_CACHE.exists():
        tab = tab.merge(pd.read_csv(DENSITY_CACHE), on="K", how="left")
    return tab


def monotonicity(tab, col):
    """Spearman rho of `col` vs K plus an explicit list of adjacent inversions."""
    t = tab.dropna(subset=[col])
    if len(t) < 3:
        return {}
    rho, p = spearmanr(t["K"].values, t[col].values)
    y = t[col].values
    k = t["K"].values
    inv = [(int(k[i]), int(k[i + 1]), float(y[i + 1] - y[i]))
           for i in range(len(y) - 1) if y[i + 1] < y[i]]
    return {"spearman_rho": float(rho), "spearman_p": float(p),
            "n_adjacent_inversions": len(inv), "inversions": inv,
            "range": float(y.max() - y.min())}


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def _band(ax, lo, hi, color, label, alpha=0.16):
    ax.axhspan(lo, hi, color=color, alpha=alpha, lw=0, zorder=0)
    return plt.Rectangle((0, 0), 1, 1, color=color, alpha=alpha + 0.12, label=label)


def _kaxis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.minorticks_off()
    ax.set_xlabel("Unmasking steps $K$   (log scale)")


def make_fig(tab, ref):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))

    # ---------------- panel A: co-occurrence phi ---------------------------
    ax = axes[0]
    handles = []
    handles.append(_band(ax, ref["phi_ar_lo"], ref["phi_ar_hi"], AR_COLOR,
                         f"AR head, {ref['phi_ar_lo']:.3f}–{ref['phi_ar_hi']:.3f}"))
    for y, c, ls, lab in [
        (ref["phi_ceiling"], "#444444", (0, (5, 2)), f"Real vs real ceiling ({ref['phi_ceiling']:.3f})"),
        (ref["phi_halo"],    CB[4],     (0, (1, 1.4)), f"HALO ({ref['phi_halo']:.3f})"),
        (ref["phi_focal"],   FOCAL_COLOR, (0, (4, 1.6)), f"Focal head, fixed ({ref['phi_focal']:.3f})"),
        (ref["phi_null"],    "#949494", (0, (3, 1.2, 1, 1.2)), f"Scrambled-marginals null ({ref['phi_null']:.3f})"),
    ]:
        ax.axhline(y, color=c, ls=ls, lw=1.0, zorder=1)
        handles.append(plt.Line2D([], [], color=c, ls=ls, lw=1.0, label=lab))

    ax.plot(tab["K"], tab["cooccur_pearson_phi"], "-o", color=MDLM_COLOR, lw=1.5,
            ms=3.6, mec="white", mew=0.6, zorder=5)
    handles.insert(0, plt.Line2D([], [], color=MDLM_COLOR, marker="o", lw=1.5, ms=3.6,
                                 mec="white", mew=0.6, label="MDLM-EHR (one checkpoint)"))
    if "phi_density_matched" in tab.columns and tab["phi_density_matched"].notna().any():
        ax.plot(tab["K"], tab["phi_density_matched"], "--s", color=MDLM_COLOR, lw=1.2,
                ms=3.0, mfc="white", mew=1.0, alpha=0.95, zorder=5)
        handles.insert(1, plt.Line2D([], [], color=MDLM_COLOR, marker="s", ls="--",
                                     lw=1.2, ms=3.0, mfc="white", mew=1.0,
                                     label="  $\\hookrightarrow$ count-matched to real"))
    _kaxis(ax)
    ax.set_ylabel("Within-visit co-occurrence $\\varphi$ Pearson (top-200)")
    ax.set_title("(a) Joint structure: rises monotonically with $K$", loc="left")
    ax.set_ylim(0.0, 1.0)
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92,
              borderpad=0.3, labelspacing=0.25, handlelength=1.8)

    # ---------------- panel B: downstream utility --------------------------
    ax = axes[1]
    handles = []
    handles.append(_band(ax, ref["mle_ar_lo"], ref["mle_ar_hi"], AR_COLOR,
                         f"AR head, {ref['mle_ar_lo']:.3f}–{ref['mle_ar_hi']:.3f}"))
    lines = [
        (ref["mle_real"],  "#444444", (0, (5, 2)),  f"Train-on-real ({ref['mle_real']:.3f})"),
        (ref["mle_halo"],  CB[4],     (0, (1, 1.4)), f"HALO ({ref['mle_halo']:.3f})"),
        (ref["mle_floor"], "#949494", (0, (3, 1.2, 1, 1.2)), f"Majority-class floor ({ref['mle_floor']:.3f})"),
    ]
    if ref.get("mle_focal") is not None:
        lines.insert(2, (ref["mle_focal"], FOCAL_COLOR, (0, (4, 1.6)),
                         f"Focal head, fixed ({ref['mle_focal']:.3f})"))
    for y, c, ls, lab in lines:
        ax.axhline(y, color=c, ls=ls, lw=1.0, zorder=1)
        handles.append(plt.Line2D([], [], color=c, ls=ls, lw=1.0, label=lab))

    if "MLE_Synth" in tab.columns:
        ax.plot(tab["K"], tab["MLE_Synth"], "-o", color=MDLM_COLOR, lw=1.5, ms=3.6,
                mec="white", mew=0.6, zorder=5)
        handles.insert(0, plt.Line2D([], [], color=MDLM_COLOR, marker="o", lw=1.5,
                                     ms=3.6, mec="white", mew=0.6,
                                     label="MDLM-EHR (one checkpoint)"))
    _kaxis(ax)
    ax.set_ylabel("MLE$_{\\mathrm{Synth}}$ (TSTR accuracy)")
    ax.set_title("(b) Downstream utility: flat, and below the floor", loc="left")
    ax.set_ylim(0.40, 1.02)
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.92,
              borderpad=0.3, labelspacing=0.25, handlelength=1.8)

    # ---------------- panel C: the marginal metric moves the OTHER way ------
    # Per-code prevalence Pearson is the standard EHR-generation metric and is
    # marginal by construction. It DECREASES as K rises, i.e. on this sweep the
    # marginal metric and the joint metric point in opposite directions — the
    # cleanest possible demonstration that a marginal-only suite cannot rank
    # generators by joint fidelity.
    ax = axes[2]
    handles = []
    ax.plot(tab["K"], tab["prevalence_pearson_cooccur"], "-o", color=CB[1], lw=1.5,
            ms=3.6, mec="white", mew=0.6, zorder=5)
    handles.append(plt.Line2D([], [], color=CB[1], marker="o", lw=1.5, ms=3.6,
                              mec="white", mew=0.6,
                              label="Prevalence Pearson (marginal)"))
    ax.plot(tab["K"], tab["cooccur_pearson_phi"], "-o", color=MDLM_COLOR, lw=1.5,
            ms=3.6, mec="white", mew=0.6, zorder=5)
    handles.append(plt.Line2D([], [], color=MDLM_COLOR, marker="o", lw=1.5, ms=3.6,
                              mec="white", mew=0.6,
                              label="Co-occurrence $\\varphi$ (joint)"))
    ax.axhline(ref["phi_null"], color="#949494", ls=(0, (3, 1.2, 1, 1.2)), lw=1.0)
    handles.append(plt.Line2D([], [], color="#949494", ls=(0, (3, 1.2, 1, 1.2)), lw=1.0,
                              label=f"Scrambled-marginals null ({ref['phi_null']:.3f})"))
    ax.annotate("marginals get WORSE\nas the joint gets BETTER",
                xy=(6, 0.33), ha="center", va="center", fontsize=8, color="#444444")
    _kaxis(ax)
    ax.set_ylabel("Pearson $r$ vs real")
    ax.set_title("(c) Marginal vs joint fidelity diverge", loc="left")
    ax.set_ylim(0.0, 1.0)
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92,
              borderpad=0.3, labelspacing=0.25, handlelength=1.8)

    fig.tight_layout(w_pad=1.6)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    fig.savefig(OUT_FIG.with_suffix(".png"))
    plt.close(fig)


def main():
    if not DENSITY_CACHE.exists():
        density_matched_phi()
    tab = build_table()
    ref = reference_levels()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_CSV, index=False)
    print(tab.to_string(index=False))
    print()
    for col in ("cooccur_pearson_phi", "phi_density_matched", "MLE_Synth",
                "prevalence_pearson_cooccur", "mean_codes_syn"):
        if col in tab.columns:
            print(col, monotonicity(tab, col))
    print()
    print("reference levels:", {k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in ref.items() if v is not None})
    make_fig(tab, ref)
    print(f"wrote {OUT_CSV}\nwrote {OUT_FIG}")


if __name__ == "__main__":
    main()
