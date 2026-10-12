"""Build the extra corpora Tier 1 needs (E1.3b, E1.3c, E1.8). No GPU.

Each is written as a standard `data/<name>/` bundle -- `<name>.csv`,
`metadata_v2.json`, `_family.txt` -- so the ordinary loader, splitter, trainer
and sweep all work on it unchanged.

``union``   E1.3(c) patient-level union. Every code a patient ever received, as
            ONE set. m ~ 40-80.
            ⚠️ **A separate conditioning regime, not another m rung.** There is
            no history left to condition on, so this measures *unconditional*
            dependence while every other row measures conditional. Plan §2.1
            requires it be fitted separately and never silently pooled.

``roll3``   E1.3(b) code-type ladder. ICD-9 truncated to 3 digits (the category
            level), which merges within-visit codes and shrinks the vocabulary
            ~5x.
            ⚠️ **This plan's E1.3(b) says "MIMIC-III dx (full ICD-9, no rollup) --
            drop the rollup, m ~ 15". That premise is wrong: `data/mimic` is
            ALREADY full ICD-9** (code lengths 3/4/5 = 73/2527/3958, vocab
            6558), so there is no rollup to drop and no ~15-code rung available
            that way. The ladder can only be walked in the other direction, and
            that is what this builds: rolling *up* lowers m and V together, so
            it is a genuine code-type rung with the semantics changed, exactly
            the confound §2.1 warns the (b) ladder carries.

``movielens`` E1.8 non-EHR set corpus. A user is a "patient"; their ratings are
            cut into sessions by a gap threshold, and each session is a "visit"
            whose code set is the movies rated. Same object as an EHR visit --
            a sequence of unordered sets over a large vocabulary -- with none of
            the clinical semantics, which is the point.

    conda run -n longehr python paper1/tools/make_e1_datasets.py --which union roll3
    conda run -n longehr python paper1/tools/make_e1_datasets.py --which movielens
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from run_benchmark import load_dataset                                  # noqa: E402

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"


def _write_bundle(name, df, seq_key, seq_idx, code_col, num_cols, cat_cols,
                  data_dir):
    out = Path(data_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    cols = {seq_key: {"sdtype": "id"},
            seq_idx: {"sdtype": "numerical", "computer_representation": "Float"},
            code_col: {"sdtype": "multi-categorical"}}
    for c in num_cols:
        cols[c] = {"sdtype": "numerical", "computer_representation": "Float"}
    for c in cat_cols:
        cols[c] = {"sdtype": "categorical"}
    json.dump({"tables": {name: {"sequence_index": seq_idx, "sequence_key": seq_key,
                                 "columns": cols}},
               "relationships": [], "METADATA_SPEC_VERSION": "V1"},
              open(out / "metadata_v2.json", "w"))
    (out / "_family.txt").write_text("tabsyn\n")
    sizes = df[code_col].map(len)
    print(f"[e1data] {name}: rows={len(df)} patients={df[seq_key].nunique()} "
          f"vocab={len({c for s in df[code_col] for c in s})} "
          f"m_mean={sizes.mean():.2f} m_max={sizes.max()} -> {out}", flush=True)


def build_union(data_dir, src="mimic"):
    df, num, cat, mc, sk, si = load_dataset(src, data_dir)
    code_col = mc[0]
    g = df.groupby(sk)
    rows = []
    for pid, sub in g:
        codes = sorted({c for s in sub[code_col] for c in s})
        rec = {sk: pid, si: 0.0, code_col: codes}
        for c in cat:
            rec[c] = sub[c].iloc[0]
        for c in num:
            rec[c] = float(pd.to_numeric(sub[c], errors="coerce").mean())
        rows.append(rec)
    out = pd.DataFrame(rows)
    _write_bundle(f"{src}_union", out, sk, si, code_col, num, cat, data_dir)


def build_roll3(data_dir, src="mimic"):
    df, num, cat, mc, sk, si = load_dataset(src, data_dir)
    code_col = mc[0]

    def roll(s):
        out = set()
        for c in s:
            c = str(c)
            out.add(c[:4] if c[0] in "EV" else c[:3])
        return sorted(out)

    d = df.copy()
    d[code_col] = d[code_col].map(roll)
    _write_bundle(f"{src}_roll3", d, sk, si, code_col, num, cat, data_dir)


def build_movielens(data_dir, n_users=40000, gap_days=1, min_session=2,
                    max_sessions=32, min_count=20, seed=0, max_items=40):
    """`max_items` caps a session's set size.

    Un-capped, MovieLens sessions reach 5942 movies (users rate in bulk sittings),
    which is two orders of magnitude past any EHR visit and would size the count
    head and the padded code array off that tail alone. Capping at 40 puts m in
    the 5-40 band plan §2.1 asks this corpus to cover, so it tests the law in the
    regime the EHR corpora occupy rather than in one no EHR corpus reaches.
    """
    cache = Path(data_dir) / "_ml25m_ratings.csv"
    if not cache.exists():
        print(f"[e1data] downloading {ML_URL} ...", flush=True)
        raw = urllib.request.urlopen(ML_URL, timeout=600).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            with z.open("ml-25m/ratings.csv") as f:
                r = pd.read_csv(f)
        r.to_csv(cache, index=False)
    r = pd.read_csv(cache)
    print(f"[e1data] movielens raw: {len(r)} ratings, {r.userId.nunique()} users",
          flush=True)

    keep = r.movieId.value_counts()
    r = r[r.movieId.isin(keep[keep >= min_count].index)]
    rng = np.random.default_rng(seed)
    users = rng.choice(r.userId.unique(), size=min(n_users, r.userId.nunique()),
                       replace=False)
    r = r[r.userId.isin(set(users))].sort_values(["userId", "timestamp"])

    gap = gap_days * 86400
    rows = []
    for uid, sub in r.groupby("userId", sort=False):
        ts = sub.timestamp.to_numpy()
        mv = sub.movieId.to_numpy()
        cut = np.flatnonzero(np.diff(ts) > gap) + 1
        for j, part in enumerate(np.split(np.arange(len(ts)), cut)):
            if j >= max_sessions or len(part) < min_session:
                continue
            items = sorted({str(int(x)) for x in mv[part[:max_items]]})
            rows.append({"userId": int(uid), "session": float(j),
                         "MOVIE_ID": items})
    out = pd.DataFrame(rows)
    _write_bundle("movielens", out, "userId", "session", "MOVIE_ID", [], [],
                  data_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--which", nargs="+", required=True,
                    choices=["union", "roll3", "movielens"])
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--src", default="mimic")
    ap.add_argument("--n-users", type=int, default=40000)
    a = ap.parse_args(argv)
    for w in a.which:
        if w == "union":
            build_union(a.data_dir, a.src)
        elif w == "roll3":
            build_roll3(a.data_dir, a.src)
        else:
            build_movielens(a.data_dir, n_users=a.n_users)
    return 0


if __name__ == "__main__":
    sys.exit(main())
