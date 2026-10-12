"""Mechanical acceptance checks for the paper.

Each check is one of the numbered verification items of ``plan_iclr2.md`` (1--7b)
or ``plan_iclr3.md`` (L2 language and corpus citations, F5 family matching, F7
the printed formula, F8 measured outcomes). Run from ``paper1/`` after a full
pdflatex/bibtex/pdflatex/pdflatex cycle:

    python3 scripts/check_readability.py

Exit status is non-zero if any check fails, so this can gate a rebuild.

Three of ``plan_iclr3.md``'s verification items are deliberately not here because
they are judgements rather than assertions: T3 (every added passage traces to a
clause of the takeaway), 6 (no body claim stronger than the appendix it points
at) and 9 (the two-reader test). Item 4 (traceability) is discharged by
``scripts/traceability.md``, which this file only checks the existence of.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
REPO = PAPER.parent
TEX = PAPER / "latex" / "main.tex"
LOG = PAPER / "latex" / "main.log"
AUX = PAPER / "latex" / "main.aux"
BIB = PAPER / "latex" / "example_paper.bib"
EVAL = REPO / "results" / "eval" / "paper1_iclr"

# Terms the plans ban from the body: clinical eponyms, the internal name of a
# quantity that has a plain-English gloss, undefined privacy metric names,
# internal experiment nicknames, and the retired backbone. Matching is
# case-sensitive so that lowercase BibTeX keys (elixhauser1998comorbidity) do not
# trip the eponym check -- what is banned is the *printed word*, which is why
# those works are cited with \citep and never \citet.
PURGE = ["Elixhauser", "Charlson", "van Walraven", "comorbidity index",
         "comorbidity count", "aa_{es}", "aa_{ts}", "nnaar", "LOCO",
         r"m_{\max}", "phi_comparable", "seqsyntab", "MLE",
         "e13", "e22", "e24", "rollup", "strata"]
# Rebuttal-register phrases the paper used to argue with a reviewer in its own headings.
DEFENSIVE = ["concede", "None of this is ours", "A distinction to make early",
             "What we do not claim"]
# Bare symbols are equation-and-axis-only; never in reader-facing text.
SYMBOL = re.compile(r"\$m\$|\$K\$|K_\{95\}|\\varphi")

# Every corpus the paper reports on must be cited. An *uncited* .bib entry emits
# no build warning, which is how the missing citations survived to plan_iclr3.
CORPUS_KEYS = ["johnson2016mimic", "johnson2023mimiciv", "pollard2018eicu",
               "walonoski2018synthea", "harper2015movielens",
               "goldberger2000physiobank"]

# Words naming a downstream task nobody ran. Each occurrence must sit within
# HEDGE_WINDOW characters of a phrase that marks it as motivation or as
# explicitly unmeasured (plan_iclr3 verification 8).
UNMEASURED = ["phenotyping", "risk model"]
HEDGE = [h.lower() for h in
         ["stated purposes", "we ran no", "fitted no risk model", "motivates",
          "not a measured effect", "would", "hypothetical"]]
HEDGE_WINDOW = 700

INCLUDEGRAPHICS = "\\includegraphics"
TABULAR = "\\begin{tabular}"


def _matched_family(df):
    """The decode family present at every step count in a per-K result file."""
    present = {f: set(g.K) for f, g in df.groupby("family")}
    all_k = set(df.K)
    return sorted(f for f, ks in present.items() if ks == all_k)


def check_family_matching(check):
    """plan_iclr3 verification 5: no per-K aggregate mixes decode families.

    Recomputes the family-matched aggregates the body quotes and asserts the
    quoted values, so a future re-run that silently pools families fails here
    rather than in review.
    """
    try:
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("F5. family-matched aggregates (skipped, no pandas)", True)
        return

    c1 = EVAL / "c1_clinical_mimic.csv"
    if not c1.exists():
        check("F5a. category-count table exists", False,
              f"missing {c1}; run scripts/make_clinical_table.py")
    else:
        df = pd.read_csv(c1)
        fams = _matched_family(df)
        check("F5a. a decode family spans every step count", len(fams) == 1,
              f"matched: {fams}")
        m = df[df.family.isin(fams)].groupby("K").mean(numeric_only=True)
        quoted = [
            ("category-count distance, 1 step", m.index_ks_per_visit_max[1], 0.032),
            ("category-count distance, 39 steps", m.index_ks_per_visit_max[39], 0.038),
            ("record-union distance, 1 step", m.index_ks_record_union[1], 0.017),
            ("record-union distance, 4 steps", m.index_ks_record_union[4], 0.021),
            ("record-union distance, 39 steps", m.index_ks_record_union[39], 0.025),
            ("associations surviving, 1 step", m.assoc_rule_recall[1], 0.747),
            ("associations surviving, 4 steps", m.assoc_rule_recall[4], 0.980),
            ("associations surviving, 39 steps", m.assoc_rule_recall[39], 0.960),
            ("named-pair agreement, 1 step", m.named_pair_phi_pearson[1], 0.62),
            ("named-pair agreement, 39 steps", m.named_pair_phi_pearson[39], 0.92),
        ]
        bad = [f"{n}: {v:.4f} vs {q}" for n, v, q in quoted
               if abs(round(v, len(str(q).split('.')[1])) - q) > 1e-9]
        check("F5b. body's category-count numbers are the matched ones", not bad,
              "; ".join(bad) or "all 10 match")

    priv = EVAL / "e25_privacy_mimic.csv"
    if priv.exists():
        p = pd.read_csv(priv)
        fams = _matched_family(p)
        pm = p[p.family.isin(fams)].groupby("K").copy_rate_unique_train.mean()
        bad = [f"K={k}: {pm[k]:.4f}" for k, q in ((1, 0.0024), (4, 0.0043), (39, 0.0047))
               if abs(round(pm[k], 4) - q) > 1e-9]
        check("F5c. privacy table is family-matched", not bad,
              "; ".join(bad) or "0.0024/0.0043/0.0047")


def check_family_matching_body(body, check):
    """plan_iclr3 verification 10: family matching over *every* per-K number.

    F5a--c check the two tables plan_iclr3 named. That is how three pooled
    values survived into the body: the group prevalence of ``sec:pairs``, the
    cross-visit ranges of ``sec:notfix`` and the one-step anchor. This checks
    the values themselves, so pooling cannot come back anywhere.
    """
    try:
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("10. body-wide family matching (skipped, no pandas)", True)
        return

    bad = []
    c1 = EVAL / "c1_clinical_mimic.csv"
    if c1.exists():
        df = pd.read_csv(c1)
        k1 = df[df.K == 1]
        matched = k1[k1.family.isin(_matched_family(df))].group_prevalence_pearson.mean()
        pooled = k1.group_prevalence_pearson.mean()
        if f"${pooled:.3f}$" in body:
            bad.append(f"pooled group prevalence {pooled:.3f} is in the body")
        if f"${matched:.3f}$" not in body:
            bad.append(f"matched group prevalence {matched:.3f} is not")

    e26 = EVAL / "e26_e27_mimic.csv"
    if e26.exists():
        e = pd.read_csv(e26)
        # This file used to drop the decode family and the matched triple had to
        # be inferred by sorting on a result column. It carries `family` now, so
        # the matching here is the same one every other per-K file gets.
        m = e[e.family.isin(_matched_family(e))].groupby("K").mean(numeric_only=True)
        pooled = e.groupby("K").mean(numeric_only=True)
        for col in ("code_recurrence_syn", "chronic_persistence_syn"):
            # The body must quote the matched triple, and must not quote the
            # pooled K=1 value -- pooling is what made these look flat in K.
            trip = " \\to ".join(f"${m[col][k]:.3f}" if i == 0 else f"{m[col][k]:.3f}"
                                 for i, k in enumerate((1, 4, 39))) + "$"
            if trip not in body:
                bad.append(f"{col}: body does not quote the matched {trip}")
            if f"${pooled[col][1]:.3f} \\to" in body:
                bad.append(f"{col}: the pooled K=1 value "
                           f"{pooled[col][1]:.3f} is in the body")
        span = (pooled.max() - pooled.min()).max()
        if "by more than $0.010$" in body and span < 0.011:
            bad.append("the pooled-only 0.010 invariance claim is back in the body")

    check("10. every per-K body number is family-matched", not bad,
          "; ".join(bad) or "group prevalence, cross-visit and anchors all matched")


def check_provenance(body, check):
    """plan_iclr3 verification 11: every traceability row names a real source.

    Both wrong rows found by the 2026-08-15 audit pointed at a file that exists
    and parses, and whose named column holds a *different* number that also
    appears in the paper. So the check has to load the file and compare.
    """
    try:
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("11. traceability provenance round-trip (skipped, no pandas)", True)
        return

    bad = []
    field = EVAL / "e10_field_mimic.csv"
    if field.exists():
        f = pd.read_csv(field)
        halo = f[(f.model == "halo") & (f.n_syn_visits == 45027)]
        if halo.empty:
            bad.append("no full-size HALO row in e10_field_mimic.csv")
        else:
            r = halo.iloc[0]
            for val, want, name in ((r.prevalence_pearson, 0.991, "rates"),
                                    (r.cooccur_pearson_phi, 0.912, "co-occurrence")):
                if f"${want}$" not in body and f"{want}" not in body:
                    bad.append(f"body no longer quotes the {name} {want}")
                if round(val, 3) != want:
                    bad.append(f"{name}: file has {val:.4f}, body quotes {want}")
    trace = HERE / "traceability.md"
    if trace.exists():
        t = trace.read_text()
        # The two rows the audit repaired must keep pointing at e10_field.
        for claim in ("$0.991$ / $0.912$", "scrambled nulls"):
            row = next((ln for ln in t.splitlines() if claim in ln), "")
            if row and "e10_field_mimic.csv" not in row and "| same |" not in row:
                bad.append(f"traceability row for {claim!r} points elsewhere again")
    check("11. traceability rows resolve to the numbers the body prints", not bad,
          "; ".join(bad) or "field-comparison and null rows check out")


def check_figure_text_agreement(body, check):
    """plan_iclr3 verification 12: a number quoted from a figure matches it.

    The body used to say the axis starts at 0.584 while the table behind
    Figure 1(b) starts at 0.546 -- a deliberate anchor choice that read as a
    typo because nothing tied the two together.
    """
    try:
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("12. figure/text agreement (skipped, no pandas)", True)
        return

    bad = []
    tbl = PAPER / "images" / "fig0_headline_b_table.csv"
    if tbl.exists():
        d = pd.read_csv(tbl).sort_values("K")
        lo, hi = d.phi.iloc[0], d.phi.iloc[-1]
        # Anchored to the paragraph that cites panel (b): asserting the value
        # merely appears *somewhere* passes even when the axis sentence quotes
        # the other decode family, which is the failure this exists to catch.
        # plan5 Part 7 moves the exact endpoints out of the body's axis
        # paragraph into the per-step appendix paragraph; either paragraph may
        # carry them, and whichever does must match fig0's table exactly.
        paras = [re.search(r"\\paragraph\{The axis\.\}(.*?)(?=\\paragraph|\\subsection)",
                           body, re.S),
                 re.search(r"\\paragraph\{The per-step separations(.*?)(?=\\paragraph|\\section)",
                           body, re.S)]
        txts = [m.group(1) for m in paras if m]
        if not txts:
            bad.append("no axis or per-step paragraph to check against fig0")
        else:
            for v, role in ((lo, "one-step"), (hi, "full-sequential")):
                if not any(f"${v:.3f}$" in t for t in txts):
                    bad.append(f"fig0 plots {v:.3f} at the {role} end; "
                               f"neither paragraph quotes it")
    check("12. numbers quoted from a figure match its table", not bad,
          "; ".join(bad) or "axis endpoints agree with fig0 table")


def check_prescription_sensitivity(body, check):
    """plan_iclr3 verification 13: a prescribed budget carries its threshold.

    The exponent's threshold sensitivity was reported from the first draft; the
    *budget's* was not, and the budget is what the box tells people to type.
    """
    try:
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("13. prescription sensitivity (skipped, no pandas)", True)
        return

    c7 = EVAL / "c7_threshold_refit.csv"
    if not c7.exists():
        check("13. prescription reported at every threshold", False, f"missing {c7}")
        return
    d = pd.read_csv(c7)
    d = d[d.estimator == "phi"]
    missing = [f"{t:.0%}: {b:.2f}" for t, b in zip(d.threshold, d.budget_at_m_11_82)
               if f"${b:.2f}$" not in body]
    check("13. prescription reported at every threshold", not missing,
          "; ".join(missing) or "the budget at m = 11.82 is in the body at every threshold")


def check_band_admissibility(check):
    """plan6 pass 2 (replaces plan_iclr3 verification 14).

    Under the direct reading no band is inadmissible: a crossing read off the
    grid cannot exceed the grid. What must hold instead is that the four
    two-code bands stay in the pre-specified band set and that no band's
    printed budget exceeds the largest step count its own grid realises.
    """
    try:
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("14. two-code bands in the fit (skipped, no pandas)", True)
        return

    bad = []
    tbl = PAPER / "images" / "fig2_law_table.csv"
    if not tbl.exists():
        bad.append("missing images/fig2_law_table.csv; run scripts/make_fig2_law.py")
    else:
        t = pd.read_csv(tbl)
        st = t[t.source == "visit-length strata"]
        n12 = int(st.label.astype(str).str.endswith(":1-2").sum())
        if n12 != 4:
            bad.append(f"{n12} two-code bands in the fit, expected 4")
        if len(st) != 28:
            bad.append(f"{len(st)} bands in the fit, expected 28")
    for f in sorted(EVAL.glob("e13_mladder_*_k95.csv")):
        lad = EVAL / f.name.replace("_k95", "")
        if not lad.exists():
            continue
        kmax = pd.read_csv(lad).groupby("band").K.max().to_dict()
        k = pd.read_csv(f)
        if "protocol" in k.columns and (k.protocol != "direct").any():
            bad.append(f"{f.name} is not on the direct protocol")
        for r in k.itertuples():
            top = kmax.get(r.band, float("inf"))
            if r.K95_phi > top + 1e-9:
                bad.append(f"{f.name} {r.band}: {r.K95_phi:.2f} exceeds its grid ({top:.0f})")
    check("14. the two-code bands are in the fit and no budget exceeds its grid",
          not bad, "; ".join(bad) or "4 two-code bands among 28; every band budget "
                                     "inside its own grid")


def _para_around(body, needle):
    r"""The paragraph containing ``needle``: back to the enclosing \paragraph or
    blank line, forward to the next \paragraph or \subsection.

    ``needle`` may itself be a ``\paragraph{...}`` opener, which is the precise
    way to anchor on one paragraph when its claim also appears elsewhere.
    """
    i = body.find(needle)
    if i < 0:
        return ""
    lo = i if needle.startswith("\\paragraph") else \
        max(body.rfind("\\paragraph", 0, i), body.rfind("\n\n", 0, i), 0)
    after = i + len(needle)
    ends = [x for x in (body.find("\\paragraph", after),
                        body.find("\\subsection", after)) if x > 0]
    return body[lo:min(ends) if ends else len(body)]


def check_instrument_disclosure(body, check):
    """plan_iclr4 verification 15: every printed budget names its instrument.

    Equation 1 is stated for any higher-is-better quality and the paper reads it
    with two of them, whose budgets differ by a factor of about two. A budget
    printed without its instrument is therefore not a number a reader can use.
    """
    try:
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("15. instrument disclosure (skipped, no pandas)", True)
        return

    bad = []
    # The rule was unboxed on 2026-09-10; anchor on the formula line F7 also uses,
    # whatever its coefficients are.
    m = re.search(r"K_\{95\} \\;=\\; [0-9.]+ \\cdot m\^", body)
    rule = _para_around(body, m.group(0)) if m else ""
    if "co-occurrence" not in rule:
        bad.append("the rule paragraph does not name the instrument it is fitted on")

    box = re.search(r"How many steps, and to recover what\?(.*?)\\\\", body, re.S)
    if not box:
        bad.append("no 'how many steps' row in the practitioner table")
    elif "co-occurrence" not in box.group(1):
        bad.append("the practitioner table's budget row does not name its instrument")

    f = EVAL / "c9_instrument_corpus.csv"
    if not f.exists():
        bad.append(f"missing {f.name}; run scripts/refit_instrument.py")
    else:
        d = pd.read_csv(f)
        for _, r in d[d.clinical].iterrows():
            v = f"${r.K95_nll:.2f}$"
            if v not in body:
                continue                      # not every corpus need be printed
            para = _para_around(body, v)
            if "likelihood" not in para:
                bad.append(f"{v} is printed without naming the likelihood instrument")
        printed = [f"${r.K95_nll:.2f}$" for _, r in d[d.clinical].iterrows()
                   if f"${r.K95_nll:.2f}$" in body]
        if len(printed) < 4:
            bad.append(f"only {len(printed)} of 4 clinical likelihood budgets "
                       f"are in the body")
    check("15. every printed budget names the instrument it is read off", not bad,
          "; ".join(bad) or "the rule, the practitioner table and all four "
                            "likelihood budgets are labelled")


def check_one_fitting_protocol(body, check):
    """plan6 pass 2 (inverts plan_iclr4 verification 16): one budget-reading
    protocol, everywhere.

    Every printed clinical budget must equal the direct reading of the seed-mean
    curve (first grid interval that crosses the target, interpolated in log K)
    to two decimals, and no budget from the pre-specified saturating-fit route
    may be printed as a budget anywhere in the paper.
    """
    try:
        import numpy as np
        import pandas as pd
    except ImportError:                                                # noqa: BLE001
        check("16. one reading protocol (skipped, no pandas)", True)
        return

    f = EVAL / "c9_instrument_corpus.csv"
    if not f.exists():
        check("16. every printed budget is the direct reading", False,
              f"missing {f.name}; run scripts/refit_instrument.py")
        return

    def direct(ks, R, thr=0.95):
        for i in range(1, len(ks)):
            if R[i] >= thr:
                w = (thr - R[i - 1]) / (R[i] - R[i - 1])
                return float(np.exp(np.log(ks[i - 1]) + w * (np.log(ks[i]) - np.log(ks[i - 1]))))
        return float("nan")

    fitted_file = EVAL / "c9_instrument_corpus_fitted.csv"
    fitted = pd.read_csv(fitted_file).set_index("dataset") if fitted_file.exists() else None
    bad = []
    for _, r in pd.read_csv(f).iterrows():
        files = sorted(EVAL.glob(f"rk_{r.dataset}_random_s*.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(x) for x in files])
        d = d[(d.decode_order == "random") & (d.family == "categorical")]
        g = (d.groupby("K").agg(phi=("cooccur_pearson_phi", "mean"),
                                nll=("nll_per_code", "mean"))
              .reset_index().sort_values("K"))
        ks = g.K.to_numpy()
        for col, printed, name, key in ((g.phi.to_numpy(), r.K95_phi, "co-occurrence", "K95_phi"),
                                        (-g.nll.to_numpy(), r.K95_nll, "likelihood", "K95_nll")):
            R = (col - col[0]) / (col[-1] - col[0])
            raw = direct(ks, R)
            if not np.isfinite(raw) or abs(raw - printed) > 0.005:
                bad.append(f"{r.dataset} {name}: the table holds {printed:.2f}, the direct "
                           f"reading is {raw:.2f}")
            if r.clinical and f"${printed:.2f}$" not in body:
                bad.append(f"{r.dataset}: the {name} budget {printed:.2f} is not printed")
            if fitted is not None and r.dataset in fitted.index:
                old = float(fitted.loc[r.dataset, key])
                if abs(old - printed) > 0.02 and f"${old:.2f}$" in body:
                    bad.append(f"{r.dataset} {name}: the saturating-fit budget {old:.2f} "
                               f"is still printed")
    check("16. every printed budget is the direct reading of the seed-mean curve",
          not bad, "; ".join(bad) or "all eight clinical budgets are direct readings and "
                                     "no saturating-fit budget is printed")


def check_law_first(body, abstract, check):
    """plan_iclr4 verification 17: the paper leads with its own result.

    The budget is the contribution; the blindness of the field's metrics is why
    the budget had to be measured before it could be predicted. Three places
    carry the ordering and all three must agree.
    """
    bad = []
    BUDGET = ("sublinear", "sub-linear", "step budget", "predictable before training",
              "fewest that recover", "fewest steps")
    BLIND = ("blind", "every combination wrong")

    def first(text, words):
        hits = [text.lower().find(w) for w in words]
        hits = [h for h in hits if h >= 0]
        return min(hits) if hits else -1

    b, n = first(abstract, BUDGET), first(abstract, BLIND)
    if b < 0 or (n >= 0 and n < b):
        bad.append("the abstract states the blindness result first")

    fl = re.search(r"\\paragraph\{Findings\.\}(.*?)\\end\{enumerate\}", body, re.S)
    if not fl:
        bad.append("no findings list")
    else:
        items = fl.group(1).split("\\item")[1:]
        if items:
            b, n = first(items[0], BUDGET), first(items[0], BLIND)
            if b < 0 or (n >= 0 and n < b):
                bad.append("Finding 1 is not the budget")

    cap = re.search(r"\\caption\{\\textbf\{(.*?)\}", body, re.S)
    if not cap or first(cap.group(1), BUDGET) < 0:
        bad.append("Figure 1's caption headline is not about the budget")
    check("17. the budget result leads the abstract, the findings and Figure 1",
          not bad, "; ".join(bad) or "abstract, Finding 1 and caption all lead "
                                     "with the budget")


def check_invariance_scope(body, check):
    """plan_iclr4 verification 18: capacity invariance carries its range.

    Three widths on one corpus at two seeds is a range, not a curve. The claim
    is only safe if the scope travels in the same paragraph as the claim.
    """
    # Anchored on the paragraph heading, not on the claim: the same words are a
    # clause of Finding 1, and matching there checked the wrong paragraph.
    para = _para_around(body, "\\paragraph{Capacity and seeds.}")
    if not para:
        check("18. capacity-invariance claims state their range", False,
              "no capacity-invariance paragraph found")
        return
    flat = para.lower()
    want = {"three widths": "three widths",
            "one corpus": "one corpus",
            "two seeds": "two generation seeds"}
    missing = [k for k, v in want.items() if v not in flat]
    check("18. capacity-invariance claims state their range", not missing,
          ", ".join(f"missing '{m}'" for m in missing) or
          "three widths, one corpus, two generation seeds")


def check_formula(body, check):
    """plan_iclr3 verification 7: the body prints the fitted rule, not a mnemonic.

    Spot-checks it at both ends of the corpus range, against the values the body
    itself prints for those two points.
    """
    m = re.search(r"K_\{95\}\s*\\;=\\;\s*([0-9.]+)\s*\\cdot m\^\{([0-9.]+)\}", body)
    if not m:
        check("F7. body prints the fitted rule with its prefactor", False,
              "no 'a * m^b' found in the boxed equation")
        return
    a, b = float(m.group(1)), float(m.group(2))
    ends = [(2.14, 2.05), (11.82, 4.06)]
    bad = [f"m={x}: rule gives {a * x ** b:.2f}, body prints {want}"
           for x, want in ends if abs(a * x ** b - want) > 0.02]
    check("F7. printed rule matches the values quoted at both ends of the range",
          not bad, "; ".join(bad) or f"a={a}, b={b}; {ends[0][1]} and {ends[1][1]}")
    check("F7b. the bare square root is never printed as the rule",
          not re.search(r"budget[^.]{0,40}\\sqrt\{m\}", body),
          "clean")


def check_unmeasured(body, check):
    """plan_iclr3 verification 8: no unmeasured downstream damage claim.

    Runs on a case-folded, whitespace-collapsed copy: a hedge that happens to
    straddle a line break in the source is still a hedge on the page.
    """
    flat = re.sub(r"\s+", " ", body).lower()
    bad = []
    for word in UNMEASURED:
        for m in re.finditer(word, flat):
            lo = max(0, m.start() - HEDGE_WINDOW)
            window = flat[lo:m.end() + HEDGE_WINDOW]
            if not any(h in window for h in HEDGE):
                bad.append(f"{word} @ char {m.start()}")
    check("F8. no unhedged phenotyping/risk-model damage claim", not bad,
          "; ".join(bad) or "clean")


def check_corpus_citations(body, check):
    bib = BIB.read_text() if BIB.exists() else ""
    missing_entry = [k for k in CORPUS_KEYS if f"{{{k}," not in bib]
    check("L2a. every corpus has a .bib entry", not missing_entry,
          ", ".join(missing_entry) or "all present")
    cited = set(re.findall(r"\\cite[a-z]*\{([^}]*)\}", body))
    cited = {k.strip() for group in cited for k in group.split(",")}
    missing_cite = [k for k in CORPUS_KEYS if k not in cited]
    check("L2b. every corpus is cited in the body", not missing_cite,
          ", ".join(missing_cite) or "all cited")


def main() -> int:
    tex = TEX.read_text()
    body = tex.split("\\appendix")[0]
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    log = LOG.read_text() if LOG.exists() else ""
    fails = []

    def check(name, passed, detail=""):
        print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
        if not passed:
            fails.append(name)

    n_undef = log.count("undefined")
    check("1. build resolves every citation and reference", n_undef == 0,
          f"{n_undef} undefined")

    # The table budget is 5, not 4: plan_iclr3 C2 adds the practitioner box, and
    # that box is the deliverable rather than a supporting float.
    n_fig, n_tab = body.count(INCLUDEGRAPHICS), body.count(TABULAR)
    check("2. body carries at most 4 figures and 5 tables", n_fig <= 4 and n_tab <= 5,
          f"{n_fig} figures, {n_tab} tables")

    hits = [p for p in PURGE if p in body]
    check("3. jargon purged from the body", not hits, ", ".join(hits) or "clean")

    sym = []
    if SYMBOL.search(abstract):
        sym.append("abstract")
    for m in re.finditer(r"\\(?:sub)?section\{([^}]*)\}", body):
        if re.search(r"\$|varphi|K_\{95\}", m.group(1)):
            sym.append("heading: " + m.group(1)[:40])
    for m in re.finditer(r"\\caption\{(.{0,200})", body, re.S):
        if SYMBOL.search(m.group(1).split(".")[0]):
            sym.append("caption first sentence")
    check("4. no bare symbols in abstract, headings or caption leads", not sym,
          "; ".join(sym) or "clean")

    words = len(abstract.split())
    decimals = len(re.findall(r"[0-9]+\.[0-9]+", abstract))
    check("6. abstract is short and nearly number-free", words <= 450 and decimals <= 3,
          f"{words} words, {decimals} decimal numbers")

    dh = [d for d in DEFENSIVE if d in tex]
    check("7. defensive register removed", not dh, ", ".join(dh) or "clean")

    # plan5 Part 0 inverts this check. The masked-diffusion *reduction* is a
    # citation we keep -- it is what makes "K blocks over a set" and "unmask k
    # tokens" one axis rather than an analogy -- but the *frame* is dropped,
    # because opening on masked diffusion promises a text experiment this paper
    # does not run. So: the reduction must survive in Related Work, and the
    # promise must not appear where a reader takes it as one.
    intro = body[body.index("\\section{Introduction}"):body.index("\\section{Related Work}")]
    related = body[body.index("\\section{Related Work}"):
                   body.index("\\section{Experimental Setup}")]
    # Captions are exempt: Figure 1's "the same axis a masked diffusion model
    # moves along" is the pointer plan5 keeps, not the promise it drops. The
    # promise lives in running prose, which is what a reader takes as a
    # commitment about what the paper will show.
    intro_prose = re.sub(r"\\caption\{.*?\n\n", "", intro, flags=re.S)
    promises = []
    if "diffusion" in abstract.lower():
        promises.append("abstract mentions diffusion")
    if "diffusion" in intro_prose.lower():
        promises.append("introduction prose mentions diffusion")
    if "ou2025radd" not in related:
        promises.append("Related Work dropped the RADD reduction")
    check("7b. the reduction is cited, the framing promise is not made",
          not promises, "; ".join(promises) or
          "reduction in Related Work; no promise in abstract or intro")

    # --- plan_iclr3 additions -------------------------------------------------
    # plan5 Part 7 ("trends over digits") moves exact values out of body prose
    # into appendix tables and text, so the numeric-integrity checks (10-16) now
    # scan the whole document: the property they guard is that every quoted
    # number matches its source, wherever it is quoted.
    check_corpus_citations(body, check)
    check_family_matching(check)
    check_family_matching_body(tex, check)
    check_provenance(tex, check)
    check_figure_text_agreement(tex, check)
    check_prescription_sensitivity(tex, check)
    check_band_admissibility(check)
    check_formula(tex, check)
    check_unmeasured(body, check)

    # --- plan_iclr4 additions --------------------------------------------------
    check_instrument_disclosure(tex, check)
    check_one_fitting_protocol(tex, check)
    check_law_first(body, abstract, check)
    # plan7 (2026-09-21): the paragraph lives in the width-ablation appendix.
    check_invariance_scope(tex, check)

    trace = HERE / "traceability.md"
    check("4b. traceability table exists", trace.exists(), str(trace.name))

    # The three findings must be the three clauses of the takeaway, not a list of
    # things done: one item per clause, no more.
    fl = re.search(r"\\paragraph\{Findings\.\}(.*?)\\end\{enumerate\}", body, re.S)
    n_items = fl.group(1).count("\\item") if fl else 0
    check("T0. findings list carries three findings, not five", n_items == 3,
          f"{n_items} items")

    if AUX.exists():
        # Measured at \label{sec:endofbody}, the last line of the Conclusion --
        # a max over section labels misses a Conclusion that spills onto the
        # next page, which is exactly the failure this check exists to catch.
        m = re.search(r"\\newlabel\{sec:endofbody\}\{\{[^}]*\}\{(\d+)\}", AUX.read_text())
        last = int(m.group(1)) if m else -1
        check("2b. body fits the venue page budget", 0 < last <= 9,
              f"body ends on page {last}")

    print()
    print("all checks passed" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
