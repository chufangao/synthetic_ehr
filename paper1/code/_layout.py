"""Corpus encoding for the paper-1 any-order backbone (plan_iclr.md §3).

Preprocessing *conventions* are shared with ``paper2/code/run_mdlm_ehr.py`` --
quantile-binned numerics, ordinal categoricals, a code vocabulary fitted on the
training split only -- so the two papers encode the same corpora identically.
Nothing is imported across papers and no checkpoint is ever shared
(plan_iclr.md §3 "Relationship to paper 2", §12 risk 6).

A patient is a variable-length sequence of visits; a visit is

    (num_bins[J], cat_idx[C], code_set)      |code_set| = m, order irrelevant

which is deliberately *not* paper 2's flat token stream: K in this paper touches
only the code factor of ``p(num,cat | h_t) * p(codes | num,cat, h_t)``, so the
code set has to stay an addressable object rather than a run of stream tokens.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# NaN numerics get their own bin, appended after the quantile bins of that column.
NAN_BIN_OFFSET = 1
# Unseen categorical levels map to index 0 of their column.
UNK_CAT = 0


class EhrCodec:
    """Fit-on-train encoder/decoder between a long-form corpus and visit tuples.

    ``fit`` sees the training split only, so the code vocabulary, the numeric
    quantile edges and the categorical levels all carry zero test-split
    information. ``decode`` is the exact inverse up to within-bin resolution and
    is what writes a scoreable ``synth.csv``.
    """

    def __init__(self, num_cols, cat_cols, code_col, seq_key, seq_idx,
                 n_num_bins=32, max_visits=32, min_code_count=1):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.code_col = code_col
        self.seq_key = seq_key
        self.seq_idx = seq_idx
        self.n_num_bins = int(n_num_bins)
        self.max_visits = int(max_visits)
        self.min_code_count = int(min_code_count)

        self.num_edges = {}      # col -> (n_bins+1,) float, quantile edges
        self.cat_levels = {}     # col -> list of levels, index i -> level i+1
        self.code_list = []      # index -> code string, sorted by train frequency
        self.code_to_idx = {}
        self.m_max = 0

    # ---------------------------------------------------------------- fitting
    def fit(self, df):
        for c in self.num_cols:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                edges = np.linspace(0.0, 1.0, self.n_num_bins + 1)
            else:
                q = np.linspace(0.0, 1.0, self.n_num_bins + 1)
                edges = np.quantile(v, q)
                # Collapse duplicate edges (heavily tied columns) but keep a
                # strictly increasing grid so digitize/decode stay well defined.
                edges = np.unique(edges)
                if edges.size < 2:
                    edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
            self.num_edges[c] = edges

        for c in self.cat_cols:
            levels = sorted(str(x) for x in pd.unique(df[c].astype(str)))
            self.cat_levels[c] = levels

        counts = {}
        for s in df[self.code_col]:
            for code in s:
                counts[code] = counts.get(code, 0) + 1
        keep = [(c, n) for c, n in counts.items() if n >= self.min_code_count]
        keep.sort(key=lambda kv: (-kv[1], kv[0]))
        self.code_list = [c for c, _ in keep]
        self.code_to_idx = {c: i for i, c in enumerate(self.code_list)}

        sizes = df[self.code_col].map(lambda s: sum(1 for c in s if c in self.code_to_idx))
        self.m_max = int(sizes.max()) if len(sizes) else 0
        return self

    # ------------------------------------------------------------- properties
    @property
    def n_codes(self):
        return len(self.code_list)

    @property
    def num_bin_counts(self):
        """Bins per numeric column, including the trailing NaN bin."""
        return [len(self.num_edges[c]) - 1 + NAN_BIN_OFFSET for c in self.num_cols]

    @property
    def cat_sizes(self):
        """Levels per categorical column, including index 0 = unseen."""
        return [len(self.cat_levels[c]) + 1 for c in self.cat_cols]

    # -------------------------------------------------------------- encoding
    def _num_bins_row(self, row):
        out = []
        for c in self.num_cols:
            e = self.num_edges[c]
            x = row[c]
            if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x):
                out.append(len(e) - 1)                       # the NaN bin
            else:
                # digitize into [0, len(e)-2]
                b = int(np.clip(np.searchsorted(e, float(x), side="right") - 1, 0, len(e) - 2))
                out.append(b)
        return out

    def _cat_row(self, row):
        out = []
        for c in self.cat_cols:
            lv = self.cat_levels[c]
            try:
                out.append(lv.index(str(row[c])) + 1)
            except ValueError:
                out.append(UNK_CAT)
        return out

    def encode(self, df):
        """Long-form frame -> list of patient dicts (each a sequence of visits).

        Patients longer than ``max_visits`` keep their **last** ``max_visits``
        visits (the decision fixed at E0.1; 32 covers >=99.1% of visits on every
        corpus in the plan, measured in ``paper1/results/e01_truncation.json``).
        """
        patients = []
        for pid, g in df.groupby(self.seq_key, sort=True):
            g = g.sort_values(self.seq_idx)
            if len(g) > self.max_visits:
                g = g.iloc[-self.max_visits:]
            nb, ci, cs = [], [], []
            for _, row in g.iterrows():
                nb.append(self._num_bins_row(row))
                ci.append(self._cat_row(row))
                idxs = sorted({self.code_to_idx[c] for c in row[self.code_col]
                               if c in self.code_to_idx})
                cs.append(idxs)
            patients.append({"pid": pid, "num": np.asarray(nb, dtype=np.int64).reshape(len(g), -1),
                             "cat": np.asarray(ci, dtype=np.int64).reshape(len(g), -1),
                             "codes": cs})
        return patients

    # -------------------------------------------------------------- decoding
    def decode(self, patients, rng=None):
        """Patient dicts -> long-form frame with the corpus's own column names."""
        rng = rng or np.random.default_rng(0)
        rows = []
        for p in patients:
            for t, codes in enumerate(p["codes"]):
                rec = {self.seq_key: p["pid"], self.seq_idx: float(t)}
                for j, c in enumerate(self.num_cols):
                    e = self.num_edges[c]
                    b = int(p["num"][t, j])
                    if b >= len(e) - 1:                       # the NaN bin
                        rec[c] = np.nan
                    else:
                        rec[c] = float(rng.uniform(e[b], e[b + 1]))
                for j, c in enumerate(self.cat_cols):
                    k = int(p["cat"][t, j])
                    lv = self.cat_levels[c]
                    rec[c] = lv[k - 1] if 1 <= k <= len(lv) else (lv[0] if lv else "")
                rec[self.code_col] = [self.code_list[i] for i in codes]
                rows.append(rec)
        cols = [self.seq_key, self.seq_idx, self.code_col] + self.cat_cols + self.num_cols
        return pd.DataFrame(rows, columns=cols)

    # ---------------------------------------------------------- (de)serialise
    def state_dict(self):
        return {
            "num_cols": self.num_cols, "cat_cols": self.cat_cols,
            "code_col": self.code_col, "seq_key": self.seq_key, "seq_idx": self.seq_idx,
            "n_num_bins": self.n_num_bins, "max_visits": self.max_visits,
            "min_code_count": self.min_code_count,
            "num_edges": {k: v.tolist() for k, v in self.num_edges.items()},
            "cat_levels": self.cat_levels, "code_list": self.code_list,
            "m_max": self.m_max,
        }

    @classmethod
    def from_state_dict(cls, d):
        o = cls(d["num_cols"], d["cat_cols"], d["code_col"], d["seq_key"], d["seq_idx"],
                n_num_bins=d["n_num_bins"], max_visits=d["max_visits"],
                min_code_count=d["min_code_count"])
        o.num_edges = {k: np.asarray(v, dtype=float) for k, v in d["num_edges"].items()}
        o.cat_levels = d["cat_levels"]
        o.code_list = d["code_list"]
        o.code_to_idx = {c: i for i, c in enumerate(o.code_list)}
        o.m_max = d["m_max"]
        return o

    def save(self, path):
        Path(path).write_text(json.dumps(self.state_dict()))

    @classmethod
    def load(cls, path):
        return cls.from_state_dict(json.loads(Path(path).read_text()))


# ------------------------------------------------------------------ batching

def collate(patients, m_max, pad_code):
    """Pad a list of patient dicts into dense arrays.

    Returns a dict of numpy arrays:
      num  (B,T,J)  cat  (B,T,C)  codes (B,T,Mmax) padded with ``pad_code``
      m    (B,T)    vmask (B,T) bool   n_visits (B,)
    """
    B = len(patients)
    T = max(len(p["codes"]) for p in patients)
    J = patients[0]["num"].shape[1]
    C = patients[0]["cat"].shape[1]
    M = max(1, m_max)

    num = np.zeros((B, T, J), dtype=np.int64)
    cat = np.zeros((B, T, C), dtype=np.int64)
    codes = np.full((B, T, M), pad_code, dtype=np.int64)
    m = np.zeros((B, T), dtype=np.int64)
    vmask = np.zeros((B, T), dtype=bool)
    nv = np.zeros((B,), dtype=np.int64)

    for i, p in enumerate(patients):
        t_n = len(p["codes"])
        nv[i] = t_n
        vmask[i, :t_n] = True
        num[i, :t_n] = p["num"]
        cat[i, :t_n] = p["cat"]
        for t, cs in enumerate(p["codes"]):
            cs = cs[:M]
            m[i, t] = len(cs)
            if cs:
                codes[i, t, :len(cs)] = np.asarray(cs, dtype=np.int64)
    return {"num": num, "cat": cat, "codes": codes, "m": m, "vmask": vmask, "n_visits": nv}
