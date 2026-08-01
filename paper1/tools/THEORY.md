# Why (and when) a factorized multi-hot head binds

*Theory scaffolding for review-response items R8 / R8b; companion to the
released diagnostic `paper1/tools/data_diagnostic.py` (item N4).
Prose and equations here are written to be lifted into the paper verbatim.*

---

## 1. Setup

A two-stage sequential-tabular generator maps a per-visit latent $z$ to a
distribution over that visit's code set. Write the visit as a binary vector
$c = (c_1,\dots,c_V) \in \{0,1\}^V$ over a code vocabulary of cardinality $V$.
The decoder head defines $q(c \mid z)$. A **sigmoid multi-hot head** — the
standard choice, trained with per-code BCE or focal loss — is restricted to the
product family

$$
\mathcal{Q}_{\mathrm{fact}} \;=\; \Big\{\, q : q(c \mid z) = \prod_{i=1}^{V} q_i(c_i \mid z) \,\Big\}.
\tag{1}
$$

Everything else in the pipeline — the latent geometry (pooled vs. sequential),
the sampler (EDM vs. CFM), the number of sampling steps, contrastive or FFT
regularizers — changes the *distribution of $z$*, not the family (1).

## 2. The bound: the head's irreducible cost is a conditional total correlation

**Proposition 1.** Let $p(c \mid z)$ be the true per-visit conditional. Then

$$
\min_{q \in \mathcal{Q}_{\mathrm{fact}}} \;\mathbb{E}_{z}\big[\, D_{\mathrm{KL}}\!\left(p(\cdot \mid z)\,\|\,q(\cdot \mid z)\right) \big]
\;=\; \underbrace{\sum_{i=1}^{V} H(c_i \mid z) \;-\; H(c \mid z)}_{\textstyle \mathrm{TC}(c \mid z)} \;\;\ge\; 0 .
\tag{2}
$$

*Proof.* For fixed $z$ the information ($M$-) projection of $p(\cdot\mid z)$ onto
the product family is the product of its own marginals, $q_i^\star = p(c_i \mid z)$,
and the residual divergence $D_{\mathrm{KL}}\!\left(p \,\|\, \prod_i p_i\right)$ is by
definition the multi-information (total correlation) of $p(\cdot\mid z)$. Taking
expectations over $z$ gives (2). $\square$

Two consequences worth stating as the paper's theoretical content:

* **It is an equality, not a bound.** The excess negative log-likelihood per
  visit paid by *any* perfectly-trained factorized head is exactly
  $\mathrm{TC}(c \mid z)$ bits. There is no slack to be recovered by better
  optimization.
* **It is orthogonal to every other design axis.** $\mathrm{TC}(c\mid z)$ depends only on
  $p(c\mid z)$ and the head family. Improving the sampler or the latent geometry
  changes which $z$ the decoder receives; it cannot shrink (2) below zero. This
  is the formal content of the paper's empirical claim that the focal-head
  variants sit on a plateau that no sampler or geometry ablation escapes, and it
  is what the sampler-bypass diagnostic (item N2) independently confirms by
  substituting *real* latents and observing no movement.

## 3. From $\mathrm{TC}(c\mid z)$ to a statistic you can compute before training

$\mathrm{TC}(c\mid z)$ is not available before training: there is no $z$ yet. The
data-only analogue is the unconditional total correlation
$\mathrm{TC}(c) = \sum_i H(c_i) - H(c)$, and the two are related exactly by

$$
\mathrm{TC}(c) \;-\; \mathrm{TC}(c \mid z) \;=\; \underbrace{\sum_{i=1}^{V} I(c_i ; z) \;-\; I(c ; z)}_{\textstyle \Delta(z)\;=\;\text{dependence absorbed by the latent}} .
\tag{3}
$$

$\Delta(z) \ge 0$ whenever $z$ acts as a common cause that *explains* rather than
*creates* code covariation — the design intent of any latent-variable generator,
and exactly so in the limit $c_i \perp c_j \mid z$, where $\Delta(z) = \mathrm{TC}(c)$ and
$\mathrm{TC}(c\mid z)=0$. Under that (mild, but assumed) condition (3) gives
$0 \le \mathrm{TC}(c\mid z) \le \mathrm{TC}(c)$, so:

* **$\mathrm{TC}(c) \approx 0$ is a certificate that the head cannot be the bottleneck.**
  There is no joint structure for any decoder to capture; the head axis is dead
  and geometry/sampler are the only live axes. This is the direction of the
  screen that is logically sound, and it is the direction that matters for the
  paper's negative claims (small-scale benchmarks, low-cardinality corpora).
* **$\mathrm{TC}(c)$ large is necessary but not sufficient.** $\mathrm{TC}(c\mid z)$ may
  be anywhere in $[0, \mathrm{TC}(c)]$ depending on how much the latent absorbs.
  The diagnostic therefore reports a *predicted* binding axis, never a guarantee.

This asymmetry is the honest version of the T1 prescription: the statistic rules
the head axis *out* reliably and rules it *in* only presumptively.

## 4. What is actually estimated

$H(c)$ over $\{0,1\}^V$ with $V \sim 10^4$ is unestimable. `data_diagnostic.py`
computes two decomposable surrogates on the top-$K$ codes by visit frequency
($K=500$ by default; every output record states $K$ and the fraction of code
occurrences it covers).

**(a) Pairwise sum.** $\;\mathrm{TC}_{\text{pair}} = \sum_{i<j} I(c_i;c_j)$. This is the
quantity named in the plan. It is *not* a bound in either direction: it double
counts redundant pairs and is blind to synergy, and its $\binom{K}{2}$ terms make
it grow quadratically in $K$ — so it is reported, but it is the weaker statistic.

**(b) Chow–Liu forest — a certified lower bound.** For any tree or forest $T$ over
the codes, the tree-structured approximation
$p_T(c) = \prod_i p(c_i) \prod_{(i,j)\in T} \frac{p(c_i,c_j)}{p(c_i)p(c_j)}$ satisfies

$$
D_{\mathrm{KL}}\!\left(p \,\|\, p_T\right) \;=\; \mathrm{TC}(c) \;-\!\!\sum_{(i,j)\in T}\!\! I(c_i;c_j) \;\;\ge\; 0
\qquad\Longrightarrow\qquad
\mathrm{TC}(c) \;\ge \sum_{(i,j)\in T} I(c_i;c_j),
\tag{4}
$$

for *every* $T$, with the maximum-weight spanning tree giving the tightest such
$T$. This has $K-1$ terms, i.e. it scales **linearly** in $K$, which is what makes
it usable as a cross-dataset statistic. It is the headline number,
`tc_chowliu_bits`.

**Normalization.** The reported dimensionless statistic is

$$
\mathrm{TC}_{\mathrm{norm}} \;=\; \frac{\sum_{(i,j)\in T^\star} I(c_i;c_j)}{\sum_{i} H(c_i)} \;\in\; [0,1],
\tag{5}
$$

read as *"the certified-minimum fraction of the marginal code entropy that is
redundant rather than independent."* Because $H(c) \ge 0$, the true ratio
$\mathrm{TC}(c)/\sum_i H(c_i)$ lies in $[0,1]$ and (5) lower-bounds it: it is a genuine
fraction, not an arbitrary rescaling. Numerator and denominator both have
$\Theta(K)$ terms, so (5) is stable in $K$ (measured: it varies by 8–20% over
$K \in \{64,\dots,500\}$ on the four EHR corpora, and by <15% out to $K=4000$).
Critically, (5) does **not** mechanically track $V$: a corpus of $10^4$ mutually
independent codes scores $0$, and a corpus of 20 codes appearing in rigid blocks
scores near $1$. That decoupling is what lets $(V, \mathrm{TC}_{\mathrm{norm}})$
serve as two axes of a regime map rather than one axis measured twice.

Because a fixed $K$ is *not* coverage-matched across corpora (top-500 is 100% of
Synthea's occurrences but only 80% of MIMIC-III's), the tool additionally reports
every quantity at the smallest $K$ covering $\ge 99\%$ of code occurrences. Absolute
(bits-per-visit) comparisons across corpora should use that column,
`tc_bits_per_visit`; normalized comparisons may use either.

**Estimator hygiene.** Plug-in mutual information is positively biased; without
correction the $\binom{K}{2}$ sum accumulates $\approx \binom{K}{2}/(2N\ln 2)$ bits of pure
noise, which at $K=500$, $N=5\times10^4$ is over a bit — comparable to the signal.
The tool applies a Miller–Madow correction and additionally reports a
**marginal-preserving permutation null** (each code column shuffled independently
across visits), which is the estimator's own floor. On the shipped corpora the
null sits at $\mathrm{TC}_{\mathrm{norm}} \le 0.0012$ against signal $\ge 0.082$, a
$\ge 70\times$ margin. A self-test (`--selftest`) verifies on exactly-enumerable
$K=8$ cases that independent data yields $\approx 0$, that duplicated code blocks
are recovered exactly, and that (4) holds; on latent-factor-generated binary data
the Chow–Liu bound recovers 60–70% of the exact $\mathrm{TC}$, which quantifies its
looseness.

**Limitations, stated plainly.** The statistic is $\mathrm{TC}(c)$, not
$\mathrm{TC}(c\mid z)$ — it conditions on nothing (§3). The Chow–Liu form is a
*lower* bound and systematically understates corpora whose dependence is diffuse
(many weak pairs) relative to corpora with a few strong blocks. Higher-order
(3-way and up) interactions are invisible to both surrogates. The top-$K$
restriction excludes the long tail — precisely where a factorized head's failure
is most visible. Visits are treated as i.i.d., ignoring within-patient correlation.

## 5. R8b: the head axis is a joint-capability *spectrum*, not a binary

A masked-diffusion language model is not a counterexample to §2; it is a third
point on the same axis. Within one denoising step, the reverse kernel over the
currently-masked block $S$ factorizes,

$$
q(c_S \mid c_{-S}, z) \;=\; \prod_{i \in S} q(c_i \mid c_{-S}, z),
\tag{6}
$$

which is exactly the family (1), merely conditioned on the already-unmasked
tokens. Joint structure is recovered only *across* refinement steps. For a
schedule that unmasks nested blocks $S_1,\dots,S_K$ covering the $m$ codes of a
visit, Proposition 1 applies per step and the total irreducible gap is

$$
G(K) \;=\; \sum_{k=1}^{K} \mathrm{TC}\big(c_{S_k} \,\big|\, c_{S_1},\dots,c_{S_{k-1}},\, z\big),
\tag{7}
$$

with the two endpoints $G(1) = \mathrm{TC}(c \mid z)$ (single-step ⇒ exactly the focal
head) and $G(m) = 0$ (blocks of size one ⇒ fully autoregressive). $G$ is
non-increasing under refinement of the schedule. Hence the spectrum

$$
\text{single-step factorized } (\approx \text{sigmoid head}) \;\longrightarrow\; K\text{-step masked diffusion} \;\longrightarrow\; \text{fully AR } (K = m).
$$

**Quantitative prediction.** Idealize the within-visit dependence as carried
uniformly by the $\binom{m}{2}$ code pairs. A schedule of $K$ equal blocks of size
$m/K$ leaves *within* blocks a pair fraction

$$
\frac{K\binom{m/K}{2}}{\binom{m}{2}} \;=\; \frac{m/K - 1}{m - 1} \;\approx\; \frac{1}{K}
\quad (m \gg K),
\qquad\text{so}\qquad
G(K) \;\approx\; \frac{m/K - 1}{m-1}\; \mathrm{TC}(c\mid z) \;\approx\; \frac{G(1)}{K}.
\tag{8}
$$

The testable form for the R8b unmasking-step sweep: plot the joint-fidelity
deficit (AR-head metric minus MDLM-at-$K$ metric, using the R1 co-occurrence
Pearson) against $1/K$. Equation (8) predicts a **straight line through the
origin**, i.e. the deficit halves with every doubling of $K$, interpolating the
focal plateau at $K=1$ and reaching the AR band at $K = m$ (mean codes per visit:
$m \approx 11.8$ on MIMIC-III, $10.0$ on MIMIC-IV, $4.0$ on eICU, $2.1$ on Synthea).
Sub-linear decay would indicate that the dependence is concentrated in a few
strong blocks rather than spread (a real finding about the corpus); super-linear
decay would indicate the schedule is exploiting structure the uniform idealization
ignores (a real finding about discrete diffusion). Either outcome refines the
spectrum rather than refuting it.

Two ripples follow. The T1 prescription becomes "use a **joint-capable
decoder**", with AR and many-step masked diffusion as instantiations — a more
general claim, and harder to dismiss as a restatement of a known inductive bias.
And the diagnostic's output becomes a *predicted minimum joint capability* —
a refinement-step budget rather than the binary "use AR". Inverting (8) for a
residual tolerance of $\epsilon$ bits per visit gives

$$
K_{\min} \;=\; \Big\lceil \mathrm{TC}_{\text{bits/visit}} \,/\, \epsilon \Big\rceil,
\quad\text{capped at } m,
\tag{9}
$$

which is what the tool emits as `predicted_min_refinement_steps`. Note that the
input is the *absolute* bound in bits, not $\mathrm{TC}_{\mathrm{norm}}$: a
normalized intensity carries no bits and therefore cannot set a step budget.
With the provisional $\epsilon = 1$ bit/visit this gives $K_{\min} = 8$ on both
MIMIC corpora, $4$ (i.e. fully AR, since $m = 4.04$) on eICU, and $1$ on Synthea
and the small-scale benchmarks, where the head axis is screened out entirely.
$\epsilon$ is a placeholder; the R8b step sweep calibrates it as the residual at
the $K$ where the co-occurrence metric first reaches the AR band.

## 6. What the numbers already say — and what they do not

`results/eval/data_diagnostics.csv`, top-500 codes, Miller–Madow-corrected, bits:

| dataset | $V$ | $V_{\mathrm{eff}}$ | codes/visit | $\mathrm{TC}_{\text{pair}}$ | $\mathrm{TC}_{\text{CL}}$ | $\mathrm{TC}_{\mathrm{norm}}$ | bits/visit @99% cov |
|---|---|---|---|---|---|---|---|
| MIMIC-III | 6,558 | 659 | 11.82 | 18.91 | 4.75 | 0.082 | 7.75 |
| MIMIC-IV | 9,155 | 743 | 9.99 | 19.99 | 4.99 | 0.099 | 7.99 |
| eICU | 941 | 168 | 4.04 | 14.73 | 4.43 | 0.165 | 4.43 |
| Synthea COVID-10k | 178 | 53 | 2.14 | 13.48 | 4.46 | 0.346 | 4.44 |
| 8 small-scale benchmarks | 0 | — | — | — | — | — | — |

Three honest readings.

1. **The negative screen works.** The eight small-scale sequential-tabular
   benchmarks have no multi-categorical column at all: a visit carries no code
   *set*, $\mathrm{TC}(c)$ is undefined, and (1) is vacuous because a product over
   one variable is exact. The head axis cannot bind there *by construction* —
   which is precisely why TabSyn beating SeqSynTab on AWR is evidence *for* the
   regime-dependence thesis rather than against the head result (T5).

2. **$V_{\mathrm{eff}} \ll V$ everywhere.** Effective cardinality is 8–10% of raw
   cardinality on the MIMIC corpora. Any cardinality axis stated in terms of raw
   $V$ overstates how much vocabulary a model actually has to model, and the
   R7 ladder should report both.

3. **$\mathrm{TC}_{\mathrm{norm}}$ is currently anti-correlated with $V$, and does not
   by itself order the observed AR−focal gap.** Synthea (0.346) $>$ eICU (0.165)
   $>$ MIMIC-IV (0.099) $>$ MIMIC-III (0.082), while the observed AR−focal gap is
   large on MIMIC-III and small on Synthea. This is not an estimator artifact
   (it is stable from $K=64$ to $K=4000$ and sits $\ge 70\times$ above the
   permutation null): the small-vocabulary corpora genuinely have the *most
   concentrated* dependence, because their codes appear in rigid blocks. The
   quantity that does track the expected ordering is the **absolute** bound in
   bits per visit — the quantity (2) actually charges — which is $\approx 7.8$–$8.0$ on
   the MIMIC corpora versus $\approx 4.4$ on eICU and Synthea.

   Consequently, the conjunctive decision rule shipped in the tool
   ($V \ge V^\star$ **and** $\mathrm{TC}_{\mathrm{norm}} \ge \tau^\star$) is at present
   discriminating entirely on $V$: all four EHR corpora clear the dependence
   floor. The dependence axis is **untested as a discriminator**, and the paper
   must not claim otherwise. Decoupling the two axes is exactly what R7's
   cardinality ladder does — it holds the corpus (and therefore the dependence
   structure) fixed while sweeping $V$ — so R7 is a prerequisite for, not a
   nice-to-have alongside, the regime map. Until it runs, $V^\star$ and $\tau^\star$
   in `data_diagnostic.py` are marked `calibrated: False` and every output record
   carries that flag.

A further caveat on the validation target. Theory predicts that the *marginal*
gap between heads is driven by cardinality and the long tail, while the *joint*
gap is what $\mathrm{TC}$ governs — so R8's verification criterion ("the predicted
ordering of datasets by TC proxy matches the observed AR−focal gap ordering")
must be evaluated against R1's marginal-controlled co-occurrence metric, not
against Prevalence Pearson. On MIMIC-III that metric now exists
(`results/eval/cooccur_metrics.csv`): the AR-head variants reach
$\phi$-co-occurrence Pearson $0.873$–$0.884$ against a focal-head band of
$0.28$–$0.74$, a gap of $\approx 0.33$, with a real-vs-real ceiling of $0.94$ and the
scrambled-marginals nulls at $\le 0.14$ despite Prevalence Pearson $\ge 0.99$ (the N3
result). The ordering test itself, however, needs the same metric on a second and
third corpus, i.e. it is blocked on R2 and on Synthea runs — with one dataset
there is no ordering to check.

## 7. Running it

```bash
# one dataset, human-readable summary + JSON record
python paper1/tools/data_diagnostic.py --dataset mimic

# every dataset in data/, regenerating the released artifacts
python paper1/tools/data_diagnostic.py --all \
    --out      results/eval/data_diagnostics.csv \
    --json     results/eval/data_diagnostics.json \
    --markdown results/eval/data_diagnostics.md

# validate the estimators against exactly-computable cases
python paper1/tools/data_diagnostic.py --selftest
```

Options: `--top-k` (default 500), `--split {all,train}` (restricts to
`data/<name>/train_patient_ids.txt` when present), `--seed` (permutation null),
`--no-null`, `--no-k-sweep`. Runtime is seconds per corpus; the full sweep over
all twelve datasets takes well under a minute on CPU.

**To recalibrate:** edit the single `KNEE` dict at the top of
`data_diagnostic.py`. After R7, set `V` and `TC_NORM` from the cardinality
ladder's knee; after R8b, set `TOL_BITS` from the step sweep; then set
`calibrated: True` and point `source` at the output CSVs. Nothing else in the
codebase reads these thresholds, and every emitted record carries
`knee_calibrated` so stale claims are self-flagging.
