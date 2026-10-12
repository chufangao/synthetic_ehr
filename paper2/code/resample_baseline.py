"""Review response E1: post-hoc SELECTION baselines for prevalence calibration.

The reviewer's alternative to the logit bias: keep the generator's samples as
they are and only change WHICH ones you keep. Three methods on a pool of P
reference-decoded patients:

  rake    importance resampling. Patient weights w are raked (IPF on patient
          weights, i.e. entropy balancing) until the weighted per-code
          prevalence matches the training prevalence pi*; the deliverable
          is n_gen draws with replacement proportional to w.
  reject  rejection sampling with the same weights: accept patient i with
          probability w_i / max w, cycling through the pool until n_gen are
          accepted. Reports draws consumed.
  --weights plain   one-shot density-ratio importance weights (no IPF, no cap):
          the baseline exactly as the reviewer described it; out-variants imp_p<P> / rej_p<P>.
  thin    per-code deletion (the standard post-hoc fix for over-emitters):
          keep code c in a patient with probability min(1, pi*_c / pihat_c).

Shared measurement rules with the controller (calib_hooks.calibrate): codes
whose target sits below the pool's resolution 1/(2P) are handled as ONE pooled
band by aggregate mass ratio; codes the pool never emits cannot be moved by
any selection method and their target mass is reported as unreachable.

Writes synth.csv/config.json/status.json into results/<model>/<dataset>/
<out-variant>__s<seed>/ so eval_lib.py scores it like any other cell, plus
resample_meta.json (ESS, duplication, draws consumed, convergence).

Usage:
  python resample_baseline.py --model gpt2 --dataset mimic --method rake \
      --pool vanilla__s0 --out-variant rake_p6000 --seed 0
  python resample_baseline.py --model halo --dataset mimic --method rake \
      --pool vanilla__s0 vanilla__s1 vanilla__s2 vanilla_pool__s10 ... \
      --out-variant rake_p36000 --seed 0
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import synth_to_csv
from data_to_pyhealth import LBL_DEATH
from response_common import DEFAULT_RESULTS, load_synth_records, record_sets


def build_incidence(sets, code_index):
    rows, cols = [], []
    for i, s in enumerate(sets):
        for c in s:
            j = code_index.get(c)
            if j is not None:
                rows.append(i); cols.append(j)
    X = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                      shape=(len(sets), len(code_index)))
    X.data[:] = 1.0
    return X


def plain_weights(X, pi_star, *, verbose=True, **_):
    """One-shot importance weights, the baseline as the reviewer described it:
    each pool patient is weighted by the ratio of the training distribution to
    the generated distribution under a product-of-marginals model,
        w_i  propto  prod_c (pi*_c / pihat_c)^x_ic  ((1-pi*_c) / (1-pihat_c))^(1-x_ic),
    over the codes the pool emits (pihat_c > 0). No iteration, no cap, no
    pooled band: the weights are whatever the density ratio says. Codes the
    pool never emits cannot be weighted on and their target mass is reported
    as unreachable; a patient carrying a code with pi*_c = 0 gets weight 0."""
    P, K = X.shape
    Xc = X.tocsc()
    pool_prev = np.asarray(Xc.sum(0)).ravel() / P
    use = pool_prev > 0
    zero_support = (pi_star > 0) & ~use
    ps, ph = pi_star[use], pool_prev[use]
    kill = ps == 0.0
    with np.errstate(divide="ignore"):
        lc = np.log(np.where(kill, 1.0, ps)) - np.log(ph)       # carrier term
        ln = np.log1p(-ps) - np.log1p(-np.minimum(ph, 1.0 - 1e-12))  # non-carrier term
    ln = np.where(ph >= 1.0, 0.0, ln)
    Xu = Xc[:, np.flatnonzero(use)].tocsr()
    logw = float(ln.sum()) + np.asarray(Xu @ (lc - ln)).ravel()
    if kill.any():
        logw[np.asarray((Xu[:, np.flatnonzero(kill)].sum(1) > 0)).ravel()] = -np.inf
    logw -= logw.max()
    w = np.exp(logw); w /= w.sum()
    ess = 1.0 / float((w ** 2).sum())
    prev_w = Xc.T @ w
    pj_w = float(np.minimum(prev_w, pi_star).sum() / np.maximum(prev_w, pi_star).sum())
    pj_pool = float(np.minimum(pool_prev, pi_star).sum() / np.maximum(pool_prev, pi_star).sum())
    finite = np.isfinite(logw)
    if verbose:
        print(f"  plain weights: ESS={ess:.1f} ({ess/P:.2%}) max share={w.max():.3f} "
              f"PJ_w={pj_w:.3f} (pool {pj_pool:.3f}) log-w spread={float(np.ptp(logw[finite])):.1f}")
    info = {"P": int(P), "weights": "plain", "n_measurable": int(use.sum()), "n_band": 0,
            "n_zero_support": int(zero_support.sum()),
            "unreachable_target_mass": float(pi_star[zero_support].sum()),
            "target_mass_total": float(pi_star.sum()), "sweeps": 0,
            "final_pj_w": pj_w, "pj_pool": pj_pool, "ess": ess, "ess_frac": ess / P,
            "w_max_share": float(w.max()), "w_cv2": float(P * (w ** 2).sum() - 1.0),
            "logw_spread": float(np.ptp(logw[finite])),
            "logw_q": [float(np.quantile(logw[finite], q)) for q in (0.5, 0.9, 0.99, 1.0)],
            "n_zero_weight": int((~finite).sum())}
    return w, info


def rake_weights(X, pi_star, *, max_sweeps=50, tol=0.02, w_cap=1000.0, verbose=True, **_):
    """Sequential raking (IPF on patient weights, one binary code margin at a
    time; coordinate ascent on the entropy-balancing dual). Each code step
    multiplies carriers by pi*/pihat and non-carriers by (1-pi*)/(1-pihat),
    which hits that code's margin exactly; sweeps repeat because the margins
    overlap through co-occurrence. Weights are capped at w_cap x uniform after
    every sweep. Returns (w normalised to sum 1, info dict)."""
    P, K = X.shape
    Xc = X.tocsc()
    indptr, indices = Xc.indptr, Xc.indices
    floor = 0.5 / P
    pool_prev = np.asarray(Xc.sum(0)).ravel() / P
    measurable = (pi_star >= floor) & (pool_prev > 0)
    band = (pi_star > 0) & (pi_star < floor) & (pool_prev > 0)
    zero_support = (pi_star > 0) & (pool_prev == 0)
    kill = (pi_star == 0) & (pool_prev > 0)          # codes absent from real data
    order = np.argsort(-pi_star)
    meas_idx = order[measurable[order]]
    band_rows = np.unique(Xc[:, np.flatnonzero(band)].nonzero()[0]) if band.any() else None
    band_target = float(pi_star[band].sum())

    def stats(v):
        w = v / v.sum()
        prev_w = np.maximum(Xc.T @ w, 1e-12)
        r = np.zeros(K)
        r[measurable] = np.log(pi_star[measurable]) - np.log(prev_w[measurable])
        err = float(np.max(np.abs(r[measurable]))) if measurable.any() else 0.0
        berr = float(np.log(prev_w[band].sum()) - np.log(band_target)) if band.any() else 0.0
        pj = float(np.minimum(prev_w, pi_star).sum() / np.maximum(prev_w, pi_star).sum())
        return err, berr, pj

    v = np.ones(P)
    trace = []
    for sweep in range(max_sweeps + 1):
        err, berr, pj = stats(v)
        trace.append({"sweep": sweep, "max_abs_logratio": err, "band_logratio": berr, "pj_w": pj})
        if verbose and (sweep % 5 == 0 or (err < tol and abs(berr) < tol)):
            print(f"  sweep {sweep:3d}: max|log r|={err:.3f} band={berr:+.3f} PJ_w={pj:.3f}")
        if (err < tol and abs(berr) < tol) or sweep == max_sweeps:
            break
        tot = float(v.sum())
        for c in meas_idx:
            rows = indices[indptr[c]:indptr[c + 1]]
            vs = v[rows]; m = float(vs.sum())
            if m <= 0.0:
                continue
            ph = m / tot
            f = (pi_star[c] / ph) * ((1.0 - ph) / max(1.0 - pi_star[c], 1e-12))
            v[rows] = vs * f
            tot = tot - m + m * f
        for c in np.flatnonzero(kill):
            rows = indices[indptr[c]:indptr[c + 1]]
            m = float(v[rows].sum()); v[rows] *= 1e-6; tot = tot - m + m * 1e-6
        if band.any():
            w = v / tot
            R = float((Xc[:, np.flatnonzero(band)].T @ w).sum()) / band_target
            if R > 0:
                vs = v[band_rows]; v[band_rows] = vs / R; tot = tot - vs.sum() + vs.sum() / R
        w = v / v.sum()
        w = np.minimum(w, w_cap / P); w /= w.sum()
        v = w * P
    w = v / v.sum()
    ess = 1.0 / float((w ** 2).sum())
    info = {"P": int(P), "floor": floor, "n_measurable": int(measurable.sum()),
            "n_band": int(band.sum()), "n_zero_support": int(zero_support.sum()),
            "unreachable_target_mass": float(pi_star[zero_support].sum()),
            "target_mass_total": float(pi_star.sum()),
            "sweeps": len(trace) - 1, "final_max_abs_logratio": trace[-1]["max_abs_logratio"],
            "final_pj_w": trace[-1]["pj_w"], "pj_pool": trace[0]["pj_w"],
            "ess": ess, "ess_frac": ess / P, "w_max_share": float(w.max()),
            "w_cv2": float(P * (w ** 2).sum() - 1.0), "w_cap": w_cap, "trace": trace}
    return w, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True, choices=["rake", "reject", "thin"])
    ap.add_argument("--pool", nargs="+", required=True,
                    help="variant dirs under results/<model>/<dataset>/ to concatenate")
    ap.add_argument("--out-variant", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-gen", type=int, default=6000)
    ap.add_argument("--target-from", default="calib__s0",
                    help="cell whose bias.json carries code_list + pi_star (train prevalence)")
    ap.add_argument("--max-sweeps", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--w-cap", type=float, default=1000.0)
    ap.add_argument("--max-pool", type=int, default=None,
                    help="truncate the concatenated pool to its first N records "
                         "(matched draw budget, e.g. 5*n_cal + n_gen)")
    ap.add_argument("--weights", choices=["rake", "plain"], default="rake",
                    help="rake: IPF to the margins with cap (strong); plain: one-shot density-ratio weights (the reviewer's baseline)")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    cell_root = args.results_dir / args.model / args.dataset
    out_dir = cell_root / f"{args.out_variant}__s{args.seed}"
    if (out_dir / "synth.csv").exists() and not args.force:
        print(f"[{args.method}] {out_dir.name}: exists, skipping"); return
    rng = np.random.default_rng(10_000 + args.seed)
    t0 = time.time()

    blob = json.load(open(cell_root / args.target_from / "bias.json"))
    code_list = list(blob["code_list"]); pi_star = np.asarray(blob["pi_star"], dtype=np.float64)
    code_index = {c: i for i, c in enumerate(code_list)}
    code_col = json.load(open(cell_root / args.pool[0] / "config.json"))["multicat_cols"][0]

    records, sources = [], []
    for pv in args.pool:
        recs = load_synth_records(cell_root / pv / "synth.csv", code_col=code_col)
        records.extend(recs); sources.extend([pv] * len(recs))
    if args.max_pool and len(records) > args.max_pool:
        records, sources = records[:args.max_pool], sources[:args.max_pool]
    sets = record_sets(records)
    X = build_incidence(sets, code_index)
    P = len(records)
    print(f"[{args.method}] {args.model}/{args.dataset}: pool P={P} from {args.pool}; "
          f"K={len(code_list)} target codes ({time.time()-t0:.0f}s to load)")

    meta = {"method": args.method, "weights": args.weights, "model": args.model, "dataset": args.dataset,
            "pool": args.pool, "P": P, "max_pool": args.max_pool, "n_gen": args.n_gen,
            "seed": args.seed, "target_from": args.target_from}
    if args.method in ("rake", "reject"):
        if args.weights == "plain":
            w, info = plain_weights(X, pi_star)
        else:
            w, info = rake_weights(X, pi_star, max_sweeps=args.max_sweeps,
                                   tol=args.tol, w_cap=args.w_cap)
        meta["weights"] = args.weights
        meta.update(info)
        if args.method == "rake":
            idx = rng.choice(P, size=args.n_gen, replace=True, p=w)
            draws = P
        else:
            # Vectorised passes over the shuffled pool; a pass costs P draws and
            # the last pass is charged only up to the final acceptance.
            acc_p = w / w.max()
            idx, draws, passes = [], 0, 0
            while len(idx) < args.n_gen:
                order = rng.permutation(P)
                hit = np.flatnonzero(rng.random(P) < acc_p[order])
                need = args.n_gen - len(idx)
                if len(hit) >= need:
                    draws += int(hit[need - 1]) + 1
                    idx.extend(order[hit[:need]].tolist())
                else:
                    draws += P
                    idx.extend(order[hit].tolist())
                passes += 1
                if passes > 200000:
                    raise RuntimeError("rejection sampler: acceptance too low")
            idx = np.asarray(idx)
            meta["rejection_passes"] = passes
        counts = np.bincount(idx, minlength=P)
        meta.update({"draws_consumed": int(draws), "acceptance_rate": args.n_gen / draws,
                     "unique_delivered": int((counts > 0).sum()),
                     "max_copies": int(counts.max()),
                     "max_share": float(counts.max() / args.n_gen),
                     "dup_fraction": 1.0 - (counts > 0).sum() / args.n_gen})
        synth = [{"patient_id": f"synthetic_{k}", "visits": [list(v) for v in records[i]["visits"]]}
                 for k, i in enumerate(idx)]
        meta["source_index"] = idx.tolist()
    else:  # thin
        pool_prev = np.asarray(X.sum(0)).ravel() / P
        floor = 0.5 / P
        keep = np.ones(len(code_list))
        meas = (pi_star >= floor) & (pool_prev > 0)
        keep[meas] = np.minimum(1.0, pi_star[meas] / pool_prev[meas])
        band = (pi_star > 0) & (pi_star < floor) & (pool_prev > 0)
        if band.any():
            keep[band] = min(1.0, pi_star[band].sum() / pool_prev[band].sum())
        keep[(pi_star == 0) & (pool_prev > 0)] = 0.0
        take = rng.permutation(P)[: args.n_gen] if P > args.n_gen else np.arange(P)
        synth, n_inst, n_del = [], 0, 0
        for k, i in enumerate(take):
            drop = set()
            for c in sets[i]:
                j = code_index.get(c)
                if j is not None and keep[j] < 1.0 and rng.random() > keep[j]:
                    drop.add(c)
            visits = []
            for v in records[i]["visits"]:
                n_inst += len(v)
                kept = [c for c in v if c not in drop]
                n_del += len(v) - len(kept)
                if kept:
                    visits.append(kept)
            synth.append({"patient_id": f"synthetic_{k}", "visits": visits})
        meta.update({"draws_consumed": int(len(take)), "unique_delivered": int(len(take)),
                     "n_code_instances": n_inst, "n_deleted": n_del,
                     "deleted_fraction": n_del / max(n_inst, 1),
                     "n_codes_thinned": int((keep < 1.0).sum()),
                     "n_zero_support": int(((pi_star > 0) & (pool_prev == 0)).sum()),
                     "unreachable_target_mass": float(pi_star[(pi_star > 0) & (pool_prev == 0)].sum())})

    # delivered prevalence vs target, on the actuator's code list
    Bd = build_incidence(record_sets(synth), code_index)
    prev_d = np.asarray(Bd.sum(0)).ravel() / len(synth)
    meta["pj_delivered"] = float(np.minimum(prev_d, pi_star).sum() / np.maximum(prev_d, pi_star).sum())
    meta["codes_per_patient"] = float(np.mean([sum(len(v) for v in r["visits"]) for r in synth]))
    meta["elapsed_sec"] = time.time() - t0

    config = {"model": args.model, "dataset": args.dataset, "variant": args.out_variant,
              "seed": args.seed, "n_gen": args.n_gen, "multicat_cols": [code_col],
              "label_token": LBL_DEATH, "smoke": False,
              "resample": {k: v for k, v in meta.items() if k not in ("trace", "source_index")}}
    synth_to_csv.write_run(out_dir, synth, config, code_col=code_col,
                           label_col="EXPIRE_FLAG", elapsed_sec=meta["elapsed_sec"])
    with open(out_dir / "resample_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta.items()
             if k in ("P", "n_measurable", "n_band", "n_zero_support", "unreachable_target_mass",
                      "sweeps", "final_max_abs_logratio", "pj_pool", "final_pj_w", "pj_delivered",
                      "ess", "ess_frac", "w_max_share", "draws_consumed", "acceptance_rate",
                      "unique_delivered", "max_copies", "dup_fraction", "deleted_fraction",
                      "codes_per_patient")}
    print(f"[{args.method}] wrote {out_dir.name}: {short}")


if __name__ == "__main__":
    main()
