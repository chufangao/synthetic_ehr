# R14 — Bookkeeping

Three items: (1) the `MLE_Real` denominator, (2) a real reproducibility table built from
`config.json` / `status.json` / the code, (3) broken paths in `paper1/scripts/`.

---

## 1. The `MLE_Real` denominator (0.7872 vs 0.7682)

### 1.1 What `plan.md` recorded

`paper1/plan.md:208`:
> "Real-accuracy denominator: 0.7872 for AR variants (CSV col 19) and 0.7682 for
> HALO/PromptEHR (CSV col 19). The slight difference comes from re-running the LSTM
> real-accuracy baseline at different times; document the choice in the table caption and
> pick one canonical denominator (recommend 0.7872 since it covers the SeqSynTab block)."

Corroborated by `results/eval/aggregate_metrics_old_seqsyntab.csv` (2026-04-28):
HALO / PromptEHR `MLE_Real_Accuracy` = **0.7682**; the five focal SeqSynTab rows = **0.7882 /
0.7876**. And by `results/old/stale_no_fft_seeds/eval_no_fft_seed25/metrics.json`:
`MLE_Real_Accuracy = 0.78775`.

So at submission time the harness computed a *different* real-data reference accuracy for
different model blocks — a genuine bookkeeping defect, because `MLE_Ratio = MLE_Synth /
MLE_Real` was then computed with block-dependent denominators.

### 1.2 What the live CSV has now — the discrepancy is RESOLVED

`results/eval/aggregate_metrics.csv` (2026-05-24), all MIMIC rows:

| model / variant | `MLE_Real_Accuracy` |
|---|---|
| `halo/baseline` | **0.830** |
| `promptehr/baseline` | **0.830** |
| `seqsyntab/ar_mh`, `ar_mh_boost_contrastive`, `ar_mh_fm`, `ar_mh_no_contrastive`, `ar_mh_pooled_latent` | **0.830** |
| `seqsyntab/baseline`, `boost_contrastive`, `flow_matching`, `fm_pooled`, `no_col_encoder`, `no_fft`, `pooled_latent` | **0.830** |
| `seqsyntab/no_contrastive` | 0.829 (this run degenerated: `MLE_Synth = 0.000`, `Pearson = 0.000`) |
| `mdlm_ehr/baseline` (paper2) | 0.829 |

**Every MIMIC row in the current CSV shares a single real-data denominator of 0.830** (the
0.829 rows differ only by the LSTM's own run-to-run jitter on the same real data). The
0.7872 / 0.7682 split no longer exists; it was an artifact of stale re-runs at different
times. Note also that the current value (0.830) is **5.5% higher** than either submission-era
value, so every `MLE_Ratio` reported at submission time is wrong by that factor.

### 1.3 Action items

1. **Do not report `MLE_Ratio` at all.** Report raw `MLE_Synth` plus a single, explicitly
   captioned `MLE_Real` reference line. This is what the submitted paper already does in
   Table 1 (raw `MLE_Synth`), and it is the right call — keep it. Add to the caption:
   > "`MLE_Real` (LSTM trained and tested on real MIMIC-III held-out patients) = 0.830 for
   > every row in this table; it is recomputed once per evaluation sweep and shared across
   > all models, so `MLE_Synth` values are directly comparable."
2. **`paper1/scripts/make_figs.py:46` hardcodes `MLE_REAL = 0.7872`.** This is now stale by
   0.043 (5.5%). Replace with a read from the CSV and an assertion that the value is
   identical across the rows being plotted:
   ```python
   _real = df[(df.dataset == "mimic") & df.MLE_Real_Accuracy.notna()].MLE_Real_Accuracy
   assert _real.max() - _real.min() < 0.005, "MLE_Real is not shared across MIMIC rows"
   MLE_REAL = float(_real.median())
   ```
   Any figure that draws a real-accuracy reference line must use this, not a literal.
3. **Add a regression guard**: fail the table/figure build if `MLE_Real_Accuracy` varies by
   more than 0.005 within a dataset. The submission-era bug would have been caught by this.

---

## 2. Reproducibility table (36gt: "backbone sizes and seed counts are left under-specified")

### 2.1 The submitted hyperparameter table is wrong

Submitted Table 3 (`tab:hyperparameters`, "EHR (MIMIC-III)" column) vs what
`results/seqsyntab/mimic/*/config.json` and `src/run_seqsyntab.py::run()` defaults actually
produce:

| Row in submitted Table 3 | Paper says | Actual | Source |
|---|---|---|---|
| Token Dimension $D_{token}$ | 512 | **32** | `PER_DATASET_KWARGS[("seqsyntab","mimic")] = {"d_token": 32}`; every `config.json` |
| Model Dimension $D_{model}$ | 512 | **256** | `run()` default `d_model=256`, never overridden |
| Latent Dimension $D_{embed}$ | 64 | **16** | `run()` default `d_embed=16`, never overridden |
| Transformer Layers | 8 | **3** (VAE), 4 (latent DiT) | `num_layers=3`, `diff_num_layers=4` |
| Attention Heads | 16 | **1** (VAE), 8 (latent DiT) | `n_head=1`, `diff_n_head=8` |
| Learning Rate | 1e-4 | 1e-4 ✓ | `vae_lr=diff_lr=1e-4` |
| Training Steps | 20,000 | **30 VAE epochs + 5,000 diffusion steps** | `PER_DATASET_ITERS[("seqsyntab","mimic")]` |
| Batch Size | 16 | **32** | see §2.2 — the intended 64 is silently dropped |

Six of eight rows are wrong. This table must be replaced wholesale.

### 2.2 Latent bug: `batch_size` in `PER_DATASET_ITERS` is silently dropped

`src/run_benchmark.py:141` declares
`("seqsyntab","mimic"): {"vae_iter": 30, "diff_iter": 5000, "batch_size": 64}`,
but `build_kwargs()` (line 540) only forwards keys present in `spec["iters"]`, which for
`seqsyntab` is `{"vae_iter": "vae_n_iter", "diff_iter": "diff_n_iter"}`. `batch_size` matches
no generic key and is never copied into `kwargs`. Confirmed: no `config.json` under
`results/seqsyntab/{mimic,synthea_covid_10k}/*/` contains a `batch_size` key, so every EHR run
used `run()`'s default `batch_size=32`. Same for `mdlm_ehr`. Either fix `build_kwargs` to
forward `batch_size` (and re-run), or delete it from `PER_DATASET_ITERS` — but the paper must
report 32, not 16 and not 64.

### 2.3 Seeds

**One seed, everywhere.** `run_benchmark.py:221` `--seed` default `0`; `build_kwargs` sets
`random_state=args.seed`; results are written to `results/<model>/<dataset>/<variant>/` with
**no seed level**, so a second seed overwrites the first. All 26 EHR `config.json` files on
disk record `"random_state": 0`. See `traceability_audit.md` §8 for the consequence
(the reported ± values are RNG output, and the checklist's "n ≥ 3 seeds" claim is false).

**Status: the infrastructure is now in place; the runs are not.**

- `src/run_benchmark.py` grew `--seed-in-path`, which writes seed *N* > 0 to
  `results/<model>/<dataset>/<variant>__s<N>/`. Seed 0 keeps the bare directory (every
  result on disk is seed 0, so seed 0 *is* that directory) and nothing already written
  moves. A non-zero `--seed` **without** the flag now raises `SystemExit` instead of
  silently overwriting seed 0.
  - The `__s<N>` *suffix* was chosen over a `seed<N>/` *path level* because
    `eval.discover_runs()` walks a fixed 3-level tree and `eval._write_aggregate()` does
    `if len(parts) != 3: continue`; an extra level breaks both plus every consumer of
    `results/eval/<model>/<dataset>/<variant>/metrics.json`. The separator is a **double**
    underscore because single-underscore `_s<N>` already occurs in genuine variant names
    (`results/halo/mimic/halo_calibrun_vanilla_s0` … `_s4`), which must not be misread as
    replicates.
  - Sibling-checkpoint references (`checkpoint_path: "../no_fft/checkpoint.pt"`) are
    retagged to the same seed, so a `load_checkpoint` variant does not re-decode seed 0's
    weights at every "seed".
- `src/eval.py` emits `seed` and `variant_base` columns in the aggregate CSV. `seed` is read
  from the run's `config.json` (`kwargs.random_state`), which is authoritative and present
  on every legacy run; the directory tag is only a fallback. `variant` still holds the
  on-disk directory name, so existing exact-match consumers keep selecting the seed-0 row.
- `paper1/tools/aggregate_seeds.py` turns those rows into mean ± sd, percentile-bootstrap
  95% CIs, and paired variant-vs-variant randomisation tests with Holm-Bonferroni.
- `paper1/scripts/launch_seeds.sh` launches seeds 1 and 2 (do not run it while wave 1 is
  still on the GPUs). Cost: ~7.5 h per MIMIC SeqSynTab run ⇒ ~60 GPU-h for the 4 headline
  cells × 2 seeds, ~195 GPU-h for the full 13-variant MIMIC table × 2 seeds.

**Power warning, to be stated in the checklist verbatim.** With n = 3 seeds the smallest
attainable two-sided p from *any* paired randomisation test (Wilcoxon signed-rank included)
is 2/2³ = **0.25**. Three seeds buy a standard deviation, not a hypothesis test.
`aggregate_seeds.py` reports this as `min_attainable_p` / `powered=False` on every row.
n ≥ 6 seeds is the minimum for p ≤ 0.05, i.e. ~390 GPU-h for the full MIMIC table.

### 2.3b `batch_size=64` in `PER_DATASET_ITERS` is a silent no-op — every EHR run used 32

**Confirmed.** `PER_DATASET_ITERS[("seqsyntab", "mimic")]` reads
`{"vae_iter": 30, "diff_iter": 5000, "batch_size": 64}`, but `build_kwargs` only ever
consults keys that appear in the model's `spec["iters"]` mapping:

```python
ds_iters = PER_DATASET_ITERS.get((spec["name"], dataset), {})
for generic_key, model_kwarg in spec["iters"].items():   # <-- iterates spec, not ds_iters
    v = cli_iters[generic_key]
    if v is None:
        v = ds_iters.get(generic_key)
    if v is not None:
        kwargs[model_kwarg] = v
```

`spec["iters"]` for `seqsyntab` is `{"vae_iter": "vae_n_iter", "diff_iter": "diff_n_iter"}`.
`"batch_size"` is not a key of it, so `ds_iters["batch_size"]` is never read. The only way
`batch_size` reaches `kwargs` is the explicit `--batch-size` CLI flag
(`build_kwargs`: `if args.batch_size is not None`).

Evidence, three independent lines:

1. **The recorded configs.** `results/seqsyntab/mimic/{baseline,no_fft,ar_mh,fix_no_fft}/
   config.json` each record exactly
   `{"device", "random_state", "vae_n_iter": 30, "diff_n_iter": 5000, "d_token": 32, …}`
   — **no `batch_size` key at all**, on any of the 26 EHR runs.
2. **The default that therefore applied.** `src/run_seqsyntab.py:1819` `batch_size: int = 32`.
   (`run_halo.py:699` and `run_promptehr.py:1008` are also 32.)
3. **Direct re-evaluation of `build_kwargs`** for `("seqsyntab", "mimic", "ar_mh")` returns
   `{'device', 'random_state', 'vae_n_iter': 30, 'diff_n_iter': 5000, 'd_token': 32,
   'use_fft': False, 'ar_multihot_head': True, 'multihot_loss_weight': 1.0}` — again no
   `batch_size`.

The same drop affects the `("mdlm_ehr", …)` and `("seqsyntab", "synthea_covid_10k")` entries
and every `mimic_v*` ladder rung. `results/halo/mimic/baseline/config.json` *does* show
`"batch_size": 32` — that came from an explicit CLI flag, not from the table.

**So the effective batch size for every EHR run to date is 32, not 64.** The
reproducibility table in §2.4 above already says `batch_size=32` and is correct as written;
any prose or table elsewhere in the paper claiming 64 is wrong and must be changed to 32.

**Do not fix the code in this wave.** Eight wave-1 jobs are training right now against the
current behaviour; changing `build_kwargs` mid-wave would make them inconsistent with both
the runs already on disk and each other. Recommended fix for the *next* wave, applied
together with a full retrain of everything it touches:

```python
# in build_kwargs, after the spec["iters"] loop:
for k, v in ds_iters.items():
    if k not in spec["iters"] and k not in kwargs:
        kwargs[k] = v          # batch_size and any future non-iter override
```

plus a guard so an unknown key in `PER_DATASET_ITERS` raises rather than being ignored.
Until then, pass `--batch-size` explicitly (as `paper1/scripts/launch_wave2.sh` does, pinning
MIMIC-IV to the same effective 32 that MIMIC-III used) so the value lands in `config.json`
and is auditable.

### 2.4 LaTeX-ready reproducibility table

```latex
\begin{table}[t]
\centering
\caption{Complete configuration for every EHR run. All values are read from the
\texttt{config.json} written by \texttt{run\_benchmark.py} beside each run's
\texttt{synth.csv}, and from the \texttt{run()} signature defaults in \texttt{src/run\_*.py};
wall-clock is the \texttt{elapsed\_sec} field of each \texttt{status.json} (single
NVIDIA RTX A6000). Every run used \texttt{random\_state=0}; there is no seed sweep.
Variant-differentiating kwargs are the only difference from the Default row.\label{tab:repro}}
\scriptsize
\begin{tabular}{llrrl}
\toprule
\textbf{Model / variant} & \textbf{Differentiating kwargs} & \multicolumn{2}{c}{\textbf{Wall clock (h)}} & \textbf{Backbone} \\
 &  & \textbf{MIMIC} & \textbf{Synthea} & \\
\midrule
\multicolumn{5}{l}{\textit{SeqSynTab (ours) --- shared: \texttt{d\_token}=32, \texttt{d\_model}=256, \texttt{d\_embed}=16, VAE 3L/1H,}} \\
\multicolumn{5}{l}{\textit{latent DiT 4L/8H \texttt{diff\_d\_model}=512 \texttt{dim\_t}=1024, lr $1{\times}10^{-4}$ (VAE and latent), wd $10^{-2}$/$0$,}} \\
\multicolumn{5}{l}{\textit{\texttt{vae\_n\_iter}=30 epochs, \texttt{diff\_n\_iter}=5000, \texttt{batch\_size}=32, EDM 50 Heun steps ($S_\text{churn}$=1,}} \\
\multicolumn{5}{l}{\textit{$\sigma_\text{data}$=0.5, $P_\text{mean}$=$-1.2$, $P_\text{std}$=1.2), focal ($\alpha$=0.25, $\gamma$=2) w=5.0, InfoNCE $\lambda$=1 $\tau$=0.1, \texttt{use\_fft}=False}} \\
\midrule
\textit{focal head} & & & & \\
\quad Default & --- & 7.43 & 1.99 & focal MLP head, \texttt{multihot\_hidden}=256 \\
\quad No Contrastive & \texttt{use\_contrastive=False} & 6.20 & 3.72 & \\
\quad Boost Contrastive & \texttt{contrastive\_weight=5.0} & 8.56 & 2.02 & \\
\quad Pooled & \texttt{seq\_latent=False} & 4.78 & 0.77 & latent MLP (not DiT) \\
\quad Flow Matching & \texttt{diff\_method="fm"} & 7.65 & 2.18 & \\
\quad FM + Pooled & \texttt{diff\_method="fm"}, \texttt{seq\_latent=False} & 3.49 & 0.83 & latent MLP \\
\quad No Col.\ Encoder & \texttt{no\_col\_encoder=True} & 8.55 & 2.14 & \\
\quad No FFT (ckpt src) & \texttt{save\_checkpoint=True} & 7.45 & 2.04 & \\
\midrule
\textit{AR head} (all add \texttt{ar\_multihot\_head=True}, \texttt{multihot\_loss\_weight=1.0}; & & & & AR head: $d_\text{ar}$=64, 4 heads, \\
\quad head is $\sim$500k params, \texttt{ar\_max\_codes\_per\_visit}=32, top-$p$=0.9) & & & & FFN 256, 1 causal layer, tied \\
\quad Default & --- & 7.86 & 2.30 & output weights \\
\quad No Contrastive & \texttt{use\_contrastive=False} & 7.24 & 1.72 & \\
\quad Boost Contrastive & \texttt{contrastive\_weight=5.0} & 8.49 & 2.20 & \\
\quad Pooled & \texttt{seq\_latent=False} & 4.14 & 0.86 & latent MLP \\
\quad Flow Matching & \texttt{diff\_method="fm"} & 10.37 & 2.78 & \\
\midrule
\multicolumn{5}{l}{\textit{Baselines (both are ports; see Appendix~\ref{sec:parity})}} \\
HALO & \texttt{n\_iter=2}, \texttt{batch\_size=32} (MIMIC); defaults (Synthea) & 3.13 & 0.06 & 6L/4H, $n_\text{embd}$=128, $K$=20 bins, lr $10^{-4}$ \\
PromptEHR & defaults: \texttt{n\_iter=25}, \texttt{batch\_size=32} & 0.20 & 0.06 & BART 3L/4H, $n_\text{embd}$=128, lr $5{\times}10^{-5}$, \\
 & & & & mask 0.15, span 3.0, trained from scratch \\
\midrule
\multicolumn{5}{l}{Data: MIMIC-III 46{,}899 rows / 35{,}653 train patients (1{,}000 held out), $V$=6{,}956 ICD-9;} \\
\multicolumn{5}{l}{\texttt{num\_cols}=[age], \texttt{cat\_cols}=[GENDER, EXPIRE\_FLAG], \texttt{multicat\_cols}=[ICD9\_CODE].} \\
\multicolumn{5}{l}{Hardware: AMD EPYC 7513, 1\,TB RAM, 4$\times$NVIDIA RTX A6000 (49\,GB); one GPU per run.} \\
\bottomrule
\end{tabular}
\end{table}
```

**The HALO/PromptEHR wall-clock column must stay in the paper.** It is the single most
important disclosure in the reproducibility appendix (see `r10_parity.md` §1.2).

### 2.5 Small-scale runs (for completeness)

Small-scale `seqsyntab` runs use `run()` defaults throughout (`d_token=8`, `d_model=256`,
`d_embed=16`, `use_fft=True`, `vae_n_iter=1000`, `diff_n_iter=5000`, `batch_size=32`) with
no `PER_DATASET_KWARGS` entry; 8 focal variants × 8 datasets, no `ar_mh*` variant.
The paper's "Small-Scale Datasets" column of Table 3 (`D_token`=64, `D_model`=256,
`D_embed`=64, 6 layers, 8 heads, 4,000 steps, batch 32) matches the code only on `D_model`
and batch size and must be re-derived the same way.

---

## 3. Broken paths in `paper1/scripts/` (directory was renamed `paper/` → `paper1/`)

All four scripts hardcode `paper/…`, which no longer exists. Every one of them will fail or
write to the wrong place. Exact lines:

| File | Line | Content | Fix |
|---|---|---|---|
| `paper1/scripts/make_figs.py` | 4 | `    conda run -n seq python paper/scripts/make_figs.py` | docstring → `paper1/scripts/make_figs.py`, env `longehr` |
| `paper1/scripts/make_figs.py` | **18** | `OUT = Path("paper/images")` | → `Path(__file__).resolve().parents[1] / "images"` |
| `paper1/scripts/make_figs.py` | **200** | `_PAPER_TEX = Path("paper/example_paper.tex")` | **delete** — no figure may read the `.tex` (see `traceability_audit.md` §6); rebuild `fig_method_scatter` from the CSV |
| `paper1/scripts/make_long_tailed_figs.py` | 4 | `    conda run -n seq python paper/scripts/make_long_tailed_figs.py` | docstring |
| `paper1/scripts/make_long_tailed_figs.py` | **13** | `OUT = Path("paper/images")` | → repo-relative |
| `paper1/scripts/run_long_tailed_eval.py` | 9 | `    conda run -n seq python paper/scripts/run_long_tailed_eval.py` | docstring |
| `paper1/scripts/update_paper_tables.py` | 1 | `"""Regenerate the three result tables in paper/example_paper.tex from` | ~~docstring~~ **DONE** |
| `paper1/scripts/update_paper_tables.py` | 7 | `    conda run -n seq python paper/scripts/update_paper_tables.py` | ~~docstring~~ **DONE** |
| `paper1/scripts/update_paper_tables.py` | **18** | `PAPER = Path("paper/example_paper.tex")` | ~~→ repo-relative~~ **DONE** — now `REPO_ROOT`-relative with `--csv` / `--tex` / `--seed-summary` CLI overrides |

`update_paper_tables.py` was additionally rewritten for R14: `placeholder_std_ehr` and
`placeholder_std_small` are **deleted**, error bars come only from
`results/eval/seed_summary.csv` (≥ 2 real seeds), `fmt_ehr`/`fmt_small` render a bare value
when no std exists, and `seed_std(..., required=True)` / `--require-error-bars` raise
`MissingErrorBarError` rather than let a cell go un-barred silently. `tests/
test_seed_protocol.py` asserts the placeholders stay gone and that no RNG call is reachable
from the table code. `paper1/scripts/make_figs.py` now filters the aggregate to `seed == 0`
so replicate rows cannot appear as extra bars in the prefix-selected figures.

Additional related defects to fix in the same pass:

- The conda env in all four docstrings is `seq`; the current env is **`longehr`**.
- `paper1/example_paper.tex` in the working tree is **corrupt** — commit `3e2a352` overwrote
  it with the contents of `example_paper.bib`. The real submitted source is
  `git show 818f9b7:paper1/example_paper.tex`. Restore it before running anything.
- `results/` is `.gitignore`d (`.gitignore:4`), which is why the submission-era
  `aggregate_metrics.csv` is unrecoverable. **Commit the aggregate CSV** (it is 34 KB) or add
  a `results/eval/*.csv` un-ignore rule, so a future audit does not depend on reading numbers
  out of figure PDFs.
- `paper1/tables/` is empty; `update_paper_tables.py` writes in place between `.tex`
  sentinels. Keep that design, but add the verification mode described in
  `traceability_audit.md` §9 so a hand edit cannot survive a rebuild.
