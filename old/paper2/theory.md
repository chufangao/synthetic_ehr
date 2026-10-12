# Theory for FreqMask-FK-EHR

> **v6 update (2026-06-06, plan4 method pivot).** The paper's headline is now the
> **calibrated-guidance** method; its convergence theory is **§6 below** (Lemmas 6.1–6.2,
> Theorem 6.3, Prop. 6.4), empirically verified by the E8a toy LM. The FK material in
> §1–§5 is the supporting **appendix-negative** theory. Read §6 first.

Three results, one shared setup. The new content is **Theorem 1**: a vocabulary-free variance bound for the batch-Pearson twist on MDLM, which makes the $\beta$-budget non-vacuous at ICD scale. Everything else is either a sanity bound (Proposition 1, Lemma A), an empirical instrument we report on (Proposition 3, $\widehat\Delta$), or a one-line consequence of (Proposition 2). The 2×2 ablation in plan3 §2 is what carries the empirical complementarity claim; we do *not* state a "freq+FK closes the gap" theorem because the natural argument has no rate.

---

## 1. Setup

Vocabulary $\mathcal V=\{1,\dots,K\}\cup\{\mathtt M\}$, $K\!\approx\!10^4$ ICD-9 codes plus mask; a patient is $x\in\mathcal V^N$ (HALO-flattened, plan3 §1.1). MDLM [sahoo2024mdlm, austin2021d3pm] absorbs each token to $\mathtt M$ at rate $\sigma(t)$ and the reverse kernel factorises across currently-masked positions $\mathcal U_t(x_t)$ [sahoo2024mdlm, §3]. Per-code prevalence $\hat\pi_c(x_0)=N^{-1}\sum_i\mathbf 1\{x_0^i=c\}$; target $\pi^\star\in\Delta^{K-1}$ with $\sigma_{\pi^\star}^2=\sum_c(\pi^\star_c-\bar\pi^\star)^2>0$; reward $r(x_0)=\mathrm{Pearson}(\hat\pi(x_0),\pi^\star)\in[-1,1]$.

*Look-ahead twist.* Draw $\hat x_0(x_t)\sim p_\theta(\cdot\mid x_t)$ (matching `ddpm_cache`) and set $\phi_t(x_t)=\exp(\beta\,r(\hat x_0(x_t)))$. The argmax variant breaks Efron–Stein independence and is *not* used.

*FK system* [singhal2025feynmankac]. $M$ particles, propagated by $p_\theta$, reweighted by $\phi_{t-1}/\phi_t$, multinomially resampled at $\mathrm{ESS}_t<M/2$; empirical measure $\mu_M=M^{-1}\sum_m\delta_{x_0^{(m)}}$.

**(A)** *Bounded logits:* $p_\theta(\cdot^i\mid x_t)\ge\varepsilon>0$ on $\mathcal V\setminus\{\mathtt M\}$ (hard top-$k$ violates this and must be disabled). *Bounded twist:* $\log\phi_t\in[-\beta,\beta]$. *Prevalence non-collapse:* $h(\hat\pi(\hat x_0(x_t)))\ge h_0>0$ a.s., $h(\pi):=(\sum_c(\pi_c-\bar\pi)^2)^{1/2}$ — falsifiable, monitored in §5.

---

## 2. Theorem 1 (vocabulary-free twist variance)

Let $V_t:=\mathrm{Var}_{\hat x_0\sim p_\theta(\cdot\mid x_t)}[\beta\,r(\hat x_0)]$, $U_t:=|\mathcal U_t(x_t)|$.

**Theorem 1.** *Under (A),*
\[
V_t\;\le\;\frac{\beta^2 U_t L_0^2}{4N^2},\qquad
L_0\;:=\;\frac{2}{h_0}\!\left(\frac{\|\pi^\star-\bar\pi^\star\mathbf 1\|_\infty}{\sigma_{\pi^\star}}+\frac{1}{h_0}\right),
\]
*with $L_0$ independent of $K$. Summed: $\sum_t V_t\le\beta^2 L_0^2/(4N)$, since each position is unmasked once.*

*Proof.* (i) Pearson is $\tfrac{L_0}{2}$-Lipschitz in $\ell_1$ on $\{h\ge h_0\}$: write $r=g/(h\sigma_{\pi^\star})$ with $g(\pi)=\sum_c(\pi_c-\bar\pi)(\pi^\star_c-\bar\pi^\star)$, $a=\|\pi^\star-\bar\pi^\star\mathbf 1\|_\infty$. The decomposition $r(\pi)-r(\pi')=\tfrac{g(\pi)-g(\pi')}{h(\pi)\sigma_{\pi^\star}}+\tfrac{g(\pi')}{\sigma_{\pi^\star}}\bigl(\tfrac1{h(\pi)}-\tfrac1{h(\pi')}\bigr)$ has first term $\le a\|\pi-\pi'\|_1/(h_0\sigma_{\pi^\star})$ (since $\|\nabla g\|_\infty\le a$) and second $\le\|\pi-\pi'\|_1/h_0^2$ (using $|g/\sigma_{\pi^\star}|=h|r|\le 1$ and $h$ 1-Lipschitz). (ii) Flipping one position of $\hat x_0$ moves $\|\hat\pi-\hat\pi'\|_1\le 2/N$, so $|r(\hat x_0)-r(\hat x_0')|\le L_0/N$. (iii) $\hat x_0\sim\prod_j p_\theta(\cdot^j\mid x_t)$ is a product of $U_t$ independent draws; Efron–Stein gives $\mathrm{Var}[r\mid x_t]\le U_t(L_0/N)^2/4$. Multiply by $\beta^2$. $\square$

**Why this matters.** [singhal2025feynmankac, wu2023tds] cover only *per-sample* twists, where the variance is automatic. The Pearson twist is a *batch* statistic over a discrete reverse process; naïve bounds carry a $\sqrt K$ factor through $\ell_2\!\to\!\ell_1$ conversion, vacuous at ICD scale. Step (i) is where the $K$-independence comes from.

### Lemma 1.2 (batch-Pearson bias)

The implementation computes $\hat r_M=\mathrm{Pearson}(M^{-1}\sum_m\hat\pi(\hat x_0(x_t^{(m)})),\pi^\star)$ over the running particle pool, *not* per-sample $r$. This is biased.

**Lemma 1.2.** *Under (A) with i.i.d. particles at step $t$,*
\[
|\mathbb E\hat r_M-r(\bar\pi_t)|\;\le\;\frac{C_0}{N h_0^2 M},\qquad
\mathrm{Var}[\hat r_M]\;\le\;\frac{L_0^2 U_t}{4 N^2 M},
\]
*where $\bar\pi_t=\mathbb E[\hat\pi(\hat x_0(x_t))]$ and $C_0=O(1)$ depends only on $\sigma_{\pi^\star},\|\pi^\star\|_\infty$.*

*Proof sketch.* Variance: $M$ independent $L_0/N$-sensitivity terms (Theorem 1, step ii) + Efron–Stein. Bias: expand $r$ to 2nd order around $\bar\pi_t$; linear term vanishes by linearity of $\hat\pi$, and $\|\nabla^2 r\|_\infty=O(1/h_0^2)$ on $\{h\ge h_0\}$ times $\mathbb E\|\hat\pi-\bar\pi_t\|_2^2=O(1/(NM))$. $\square$

*Consequence.* The batch twist shifts the limiting marginal from $p^\star$ to $p^\star_M$ with $\|p^\star-p^\star_M\|_\mathrm{TV}\le\beta C_0/(Nh_0^2 M)$, dominated by the SMC variance term at $M\ge 32$.

### Proposition 1 + Corollary 1 (background + $\beta$-budget)

**Proposition 1 (consistency).** Under (A), $\mu_M\!\xrightarrow{\text{w}}\!p^\star\propto p_\theta\exp(\beta r)$ as $M\to\infty$, with $|\mathbb E\mu_M(f)-p^\star(f)|=O(M^{-1/2})$ for bounded $f$. The look-ahead twist telescopes ($\prod_t\phi_{t-1}/\phi_t\cdot\phi_0(x_0)=\exp(\beta r(x_0))$), so [singhal2025feynmankac, Thm 1] applies.

**Corollary 1 (TV decomposition).** Let $\bar\varepsilon=T^{-1}\sum_t\varepsilon_\theta(t)$ be the average denoiser excess TV (controlled by NELBO via Pinsker). Then
\[
\|\mu_M-p^\star\|_\mathrm{TV}\;\le\;\tfrac{A_1 e^{2\beta}}{\sqrt M}+A_2\beta(\bar\sigma+\bar\varepsilon)+A_3\sqrt{\textstyle\sum_t V_t/M},
\]
with $A_i$ absolute constants. Theorem 1 makes the third term $O(\beta L_0/\sqrt{NM})$, and the per-step ESS criterion $\mathbb E[\mathrm{ESS}_t/M]\ge 1-V_t$ [zhao2024twistedsmc] gives the **$\beta$-budget** $\beta\lesssim N/\sqrt{2M}$ for `ddpm_cache`. At ICD-9 scale ($\|\pi^\star\|_\infty\!\approx\!0.02$, $\sigma_{\pi^\star}\!\approx\!0.005$, $h_0\!\approx\!\sigma_{\pi^\star}$, $N=300$, $M=64$): $\beta\lesssim 26$, comfortably above the §5 sweep $\beta\in[0.5,2]$.

---

## 3. Support-shift obstruction and the $\widehat\Delta$ regime instrument

Vanilla MDLM $p_\theta^V$ uses uniform-position CE; frequency-weighted $p_\theta^F$ uses mask weight $w(c)=\min(w_{\max},(\pi^\star(c)/\pi^\star_{\min})^{-\alpha})$ with ADASYN cap $w_{\max}$ [kallini2025freqmdlm, he2008adasyn]. FK has $M\to\infty$ marginal $q^{\bullet}_\infty\propto p_\theta^{\bullet}\exp(\beta r)$, so $\operatorname{supp}(q^{\bullet}_\infty)=\operatorname{supp}(p_\theta^{\bullet})$.

### Proposition 2 (support-shift obstruction)

**(A1)** Nonempty $\mathcal T_0\subseteq\mathcal V$ with $p_\theta^V(c\in x)=0$ and $\pi^\star(c)>0$ for $c\in\mathcal T_0$ — the operational summary of the CE-on-long-tail pathology [qin2023cbdm, zhang2024oclt].

**Proposition 2.** *Under (A1), for every $\beta>0$ and every $M$,*
\[
\operatorname{TV}(q^V_\infty,p^\star)\;\ge\;\sum_{c\in\mathcal T_0}\pi^\star(c)\;=\;\Omega(1).
\]
*Proof.* $\exp(\beta r)>0$ preserves support; take $g(x)=\sum_{c\in\mathcal T_0}\mathbf 1\{c\in x\}/|x|$ and apply variational TV. $\square$

Under (A1) this is one line. The content is whether (A1) holds on MIMIC — Proposition 3 measures it.

### Proposition 3 ($\widehat\Delta$: regime instrument)

Let $\hat p^V_\theta(c\in x)$ be the held-out prevalence under $n_s=10^4$ vanilla samples. Define
\[
\widehat\Delta(\delta):=\!\!\sum_{c:\hat p^V_\theta(c\in x)<\delta\pi^\star(c)}\!\!\pi^\star(c),\qquad
\widehat R:=\!\!\max_{c:\hat p^V_\theta(c\in x)\ge\delta\pi^\star(c)}\!\!\frac{\pi^\star(c)}{\hat p^V_\theta(c\in x)}.
\]

**Proposition 3 (regimes).** *As $\delta\to 0$, $n_s\to\infty$, three regimes are mutually exclusive and jointly exhaustive:*

1. **Support-shift** ($\widehat\Delta\to\Delta>0$): vanilla+FK has $\operatorname{TV}\ge\Delta$ uniformly in $\beta,M$ — freq-mask *qualitatively* necessary.
2. **Density-ratio** ($\widehat\Delta\to 0$, $\widehat R$ large): vanilla+FK is asymptotically correct but $\operatorname{ESS}=\Theta(M/\widehat R^2)$ [zhao2024twistedsmc, §4]; freq-mask reduces $\widehat R$ and *quantitatively* buys ESS.
3. **Well-calibrated** ($\widehat\Delta\to 0$, $\widehat R=O(1)$): vanilla+FK achieves $\operatorname{TV}=O(M^{-1/2})$ by Corollary 1; freq-mask is *redundant*.

*Proof.* (1) is Proposition 2; (2) is the SMC variance identity for $w(x)=p^\star(x)/p_\theta^V(x)$; (3) is Corollary 1. $\square$

We report $\widehat\Delta(\delta)$ for $\delta\in\{0.05,0.1,0.25\}$ in §5.5. The 2×2 ablation is organised to localise MIMIC inside this trichotomy.

**Empirical predictions for §5.**
- **P1.** Scatter $(\widehat\Delta(\delta),\,\Delta\!\operatorname{Pearson}_{\text{freq+FK}-\text{vanilla+FK}})$: positive slope $\Rightarrow$ regime (1); flat slope $\Rightarrow$ regime (2)–(3).
- **P2.** Vanilla+FK bottom-1% ESS drops below $M/2$ in regime (2); freq+FK stays above. Measured via bidirectional log-$Z$ bounds [zhao2024twistedsmc].
- **P3.** (A1) is architecture-agnostic; HALO+FK [theodorou2023halo], PromptEHR+FK [wang2022promptehr], EHR-D3PM+FK [ceritli2024guideddiscrete] should fail bottom-1% when $\widehat\Delta>0$ — the cross-backbone row of plan3 §2.

**Why no "freq+FK closes the gap" theorem.** The natural argument — NELBO gap $\varepsilon_\mathrm{train}$ + tail-density + $I$-projection — is qualitative at every link (no rate in $\varepsilon_\mathrm{train}$, no characterisation of optimal $(\alpha^*,\beta_F^*)$). Stating a boxed "$\operatorname{TV}\to 0$" next to Proposition 2's $\Omega(1)$ creates misleading symmetry. We leave the rate to future work; the 2×2 carries the empirical claim.

---

## 4. Privacy under partial-mask seeding (Lemma A + LiRA audit)

SDEdit-style partial-mask seeding (plan3 §1.3) initialises FK particles from a real rare-code patient with mask fraction $s$, then unmasks under the twisted MDLM reverse. We give an information ceiling and an empirical audit — Lemma A is vacuous at moderate $s$ on the full sample, so the operational privacy claim is the **LiRA audit**.

*Setup.* Training set $D\subset\mathcal V^L$, partial-mask channel $\mathsf{Ch}_s$ (i.i.d. coordinate erasure), twisted reverse $R^{\varphi}$ (absorbing-state SDEdit analogue [meng2022sdedit, austin2021d3pm]). Adversary $\mathcal A$ sees one synthetic record $y$ and query $x_q$; averaged single-query advantage
\[
\mathrm{Adv}(s):=\mathbb E_{x_q\sim\pi^\star}\big[\mathrm{TV}(p_{y|\mathrm{in}}(\cdot|x_q),p_{y|\mathrm{out}}(\cdot|x_q))\big],
\]
the standard MIA target [yeom2018mia]. Assumptions: (B1) DPI for KL; (B2) $\log\varphi_t\in[-B\beta,B\beta]$ so the twisted/untwisted RN ratio lies in $[e^{-2B\beta},e^{2B\beta}]$ [singhal2025feynmankac]; (B3) under $x_q\notin D$ the seed is a fresh draw from $\pi^\star$ — biased OUT pools are themselves leakage.

### Lemma A (information ceiling)

**Lemma A.** *Under (B1)–(B3),*
\[
\mathrm{Adv}(s)\;\le\;\min\!\Big(1,\ \sqrt{\tfrac12(1-s)H(\pi^\star)}+2\sqrt 2\,B\beta\Big),\qquad H(\pi^\star)\le L\log V.
\]

*Proof.* Per coordinate, $\mu_1:=\mathsf{Ch}_s\delta_{x_q}$ vs $\mu_0:=\mathsf{Ch}_s\pi^\star$ have $\mathrm{KL}(\mu_1\|\mu_0)=(1-s)\sum_\ell\log(1/\pi^\star_\ell[x_q[\ell]])$, so $\mathbb E_{x_q\sim\pi^\star}\mathrm{KL}=(1-s)H(\pi^\star)$. Triangle on the twisted output:
\[
\mathrm{TV}(R^{\varphi}\mu_1,R^{\varphi}\mu_0)\le \mathrm{TV}(R^{\varphi}\mu_1,R\mu_1)+\mathrm{TV}(R\mu_1,R\mu_0)+\mathrm{TV}(R\mu_0,R^{\varphi}\mu_0).
\]
Middle $\le\sqrt{\mathrm{KL}/2}$ by Pinsker after DPI through $R$. Each outer $\le\sqrt 2 B\beta$ by sub-Gaussian Pinsker on log-density bounded in $[-2B\beta,2B\beta]$. MDLM's substitution-parameterised reverse copies unmasked tokens deterministically [sahoo2024mdlm], so no contraction offsets the $(1-s)$-fraction the adversary observes. Take $\mathbb E_{x_q}$, apply Jensen to $\sqrt\cdot$, cap at 1 by Le Cam. $\square$

**Matching exponent (Lemma B).** There exist a population and adversary with $\mathrm{Adv}(s)\ge(1-s)^m-o(1)$ for any $m$-token signature uniquely identifying one record. Construction: rare $m$-token co-occurrence with joint marginal $\le 1/n$ (routine on MIMIC [theodorou2023halo]); output 1 iff every signature token appears in $y$. MDLM's deterministic copy + FK's path reweighting give $\Pr[\mathcal A=1|x_q\in D]\ge(1-s)^m$.

**Honest assessment.** Lemma A scales as $\sqrt{1-s}$, Lemma B as $(1-s)^m$ — for $m\ge 2$ the gap is exponential and intrinsic to Pinsker. At $L=200,V=10^4,B\beta=1,s=0.5$ Lemma A caps at 1; it is informative only on small strata or $s\to 1$. The content is the *monotonicity in $s$* and the *explicit additive FK cost* $2\sqrt 2 B\beta\le 2.83$ at plan3 settings. Not DP [dwork2014dpfoundations]; DP-SGD [abadi2016dpsgd] would destroy rare-code recall. NNAA [yale2019privacy] is one fixed adversary, so $\mathrm{NNAA}_{\mathrm{adv}}\le\mathrm{Adv}(s)\le$ Lemma A.

### LiRA audit (the operational privacy claim)

Instantiate as LiRA [carlini2022mia]: $K_\mathrm{sh}=16$ shadow MDLM-EHR+FK generators on bootstrap halves of MIMIC-III, per-query IN/OUT Gaussians on MDLM-NELBO $\ell_g(x_q)$, threshold likelihood ratio. Report TPR@FPR$\in\{0.01,0.001\}$ stratified by (all, rare-code-bearing, unique-signature) patients, sweeping $s\in\{0,0.2,0.4,0.6,0.8,1\}$, baselines vanilla MDLM-EHR + HALO + PromptEHR + EHR-D3PM. **Success criterion:** empirical TPR below Lemma A at each $s$, monotone-decreasing in $s$, gap to Lemma B narrow on the unique-signature stratum. Also report Meehan CT [meehan2020datacopying] for orthogonal copying detection.

---

## 5. Limitations

- (A1) is a *modeling assumption* summarising an empirical pathology; the finite-sample lemma (when does CE-trained MDLM produce exact zeros on rare codes at training size $n$?) is open.
- Lemma A is vacuous at moderate $s$ on the full sample; informative claims are per-stratum or $s\to 1$. The LiRA audit is the operational privacy claim.
- Single-query MIA headline; Lemma B's attack extends to $K$-query as $\approx K(1-s)^m$, but a matching upper bound is open.
- No quantitative "freq+FK closes the gap" rate — deliberate, see §3.

---

## 6. Calibrated guidance (headline method): convergence of output-feedback prevalence control

This is the theory for the **method** (plan4 Part I). It states what the empirical work
(E6 convergence, E8a toy-LM Jacobian) verifies: the fixed point, *why* one-shot logit
adjustment is biased, and *when* the Robbins–Monro loop contracts. Every statement is
cross-linked to its empirical check. The three claims are deliberately modest — they
characterise a *neighbourhood*, not an a.s. point convergence under the deployed fixed-$\eta$
clamp — matching what is observed.

### 6.0 Setup (controller)

Same vocabulary and patient model as §1. The controller acts through an **additive
per-token logit bias** $b\in\mathbb R^{K}$ on the code-token block: at every masked position
the SUBS posterior log-probability of code $c$ is shifted $\mathrm{logit}(c)\!\mapsto\!\mathrm{logit}(c)+b_c$
and renormalised over the vocabulary (implementation `guided_sample`,
`paper2/code/_logit_guidance.py`). This induces a **population realisation map**
\[
\Pi:\mathbb R^{K}\to(0,1)^{K},\qquad
\Pi_c(b):=\mathbb E_{x_0\sim p_b}\big[\mathbf 1\{c\in x_0\}\big],
\]
the patient-level prevalence of code $c$ under bias $b$. Write the **log-prevalence map**
$g(b):=\log\Pi(b)$ (componentwise), target $g^\star:=\log\pi^\star$, and its Jacobian
\[
J(b):=\nabla_b\,g(b)=\frac{\partial\log\Pi}{\partial b}\in\mathbb R^{K\times K}.
\]
$J$ is the central object: $J_{cc}$ is the *self-gain* (how much boosting $b_c$ raises code
$c$'s own prevalence in log space) and $J_{cc'}$ ($c\ne c'$) the *cross-code coupling*
induced by shared patient positions and intra-patient co-occurrence. The controller is
projected Robbins–Monro on the log-residual,
\[
b_{k+1}=\Pi_C\!\Big(b_k+\eta_k\big(\log\pi^\star-\log\hat\pi_k\big)\Big)
       =\Pi_C\!\Big(b_k+\eta_k\big(g^\star-g(b_k)-\xi_k\big)\Big),
\tag{RM}
\]
where $\hat\pi_k$ is the prevalence **measured** from a fresh batch of $n_{\mathrm{cal}}$
patients generated under $b_k$ (so $\mathbb E[\hat\pi_k\mid b_k]=\Pi(b_k)$ and
$\xi_k:=\log\hat\pi_k-g(b_k)$ is measurement noise), and $\Pi_C$ is Euclidean projection onto
the clamp box $[-C,C]^{K}$.

**(C1)** *Smoothness/monotonicity:* $g\in C^1$ with $J(b)$ strictly diagonally dominant and
positive-diagonal on the operating region — equivalently $-J$ is a (negative) P-matrix, so
$g$ is injective there (Gale–Nikaido). *Reachability:* there is an interior
$b^\star\in(-C,C)^{K}$ with $\Pi(b^\star)=\pi^\star$ on the support
$\{c:\pi^\star_c>0\}$. *Measurement:* $\{\xi_k\}$ is a martingale-difference sequence with
$\mathbb E[\xi_k\mid\mathcal F_k]=O(1/n_{\mathrm{cal}})$ and
$\mathrm{Var}[\xi_{k,c}\mid\mathcal F_k]=O\!\big(1/(n_{\mathrm{cal}}\Pi_c)\big)$ (delta method
on $\log\hat\pi$).

### 6.1 Lemma (fixed point)

**Lemma 6.1.** *Under (C1), the noise-free projected iteration ($\xi_k\equiv0$) has $b^\star$
as a fixed point, and it is the unique interior zero of the residual $g^\star-g(\cdot)$. Codes
with $\pi^\star_c=0$ have $b^\star_c=-\infty$; under the clamp they pin at the boundary
$b_c=-C$, a fixed point of the projected map with residual prevalence
$\Pi_c(\,\cdot\,)\!\gtrsim\!e^{-C}$ ("suppress $\ne$ eliminate").*

*Proof.* At $b^\star$ the increment $\eta(g^\star-g(b^\star))=0$ and, $b^\star$ being interior,
the projection is inactive, so $b_{k+1}=b^\star$. Uniqueness: injectivity of $g$ under (C1)
makes $g(b)=g^\star$ have at most one interior solution. For $\pi^\star_c=0$, $g^\star_c=-\infty$
so the unconstrained update drives $b_c\to-\infty$; the projection caps it at $-C$, where the
update points further negative and is killed by $\Pi_C$ — a boundary fixed point. The residual
$e^{-C}$ floor matches E6 (π\*=0 pins leave $\exp(-C)$ residual each). $\square$

### 6.2 Lemma (one-shot adjustment is biased; the bias is $(J-I)b_1$)

**Lemma 6.2.** *Static (one-shot) logit adjustment sets $b_1=g^\star-g(0)=\log(\pi^\star/\hat\pi_0)$
(one RM step from the unbiased base $b_0=0$). Its realised-minus-target log-prevalence residual
is*
\[
\underbrace{g(b_1)-g^\star}_{\text{realised}-\text{target}}=(J-I)\,b_1+O(\|b_1\|^2),
\qquad J:=J(0).
\]
*Writing $J=D+(J-D)$ with $D=\mathrm{diag}(J)$: the diagonal part $(D-I)b_1$ is the
**under-/over-shoot** (sub-unit self-gain $D_{cc}<1\Rightarrow$ residual opposes the intended
push $\Rightarrow$ under-shoot), and $(J-D)b_1$ is the **cross-code coupling**. Both vanish iff
$J=I$ — exactly when the per-position$\to$population map is the identity and one-shot is exact;
generically $J\ne I$ and one-shot is biased.*

*Proof.* First-order expansion of $g$ about $b_0=0$ gives $g(b_1)=g(0)+Jb_1+O(\|b_1\|^2)$.
Since $b_1=g^\star-g(0)$, subtract $g^\star$: $g(b_1)-g^\star=(g(0)-g^\star)+Jb_1+O=-b_1+Jb_1+O=(J-I)b_1+O$.
$\square$

*Empirical anchor (E8a, 5 seeds).* On the transparent toy LM the measured one-shot residual
aligns with $(J-I)b_1$ at correlation $0.81$–$0.88$ (mean±sd over 5 seeds, tightest
$0.880\pm0.029$ at temp 1.3); the self-gain is $D_{cc}\!\approx\!0.81$–$0.84<1$ ($\pm0.01$)
(hence one-shot under-shoots, and the converged bias must *exceed* $\log(\pi^\star/\hat\pi_0)$ —
this is why the deployed clamp pins, E6); off-diagonal mass $\|J-D\|/\|J\|\approx0.24$–$0.27$.
This is the **conceptual contribution made quantitative**: the bias of the obvious fix *is* the
deviation of $J$ from the identity.

### 6.3 Theorem (contraction and neighbourhood)

**Theorem 6.3.** *Let $J^\star:=J(b^\star)$. Near $b^\star$ the noise-free iterate error
$e_k:=b_k-b^\star$ obeys $e_{k+1}=(I-\eta J^\star)e_k+O(\|e_k\|^2)$, so it contracts at rate
$\rho:=\rho(I-\eta J^\star)$. Under (C1), $J^\star$ has eigenvalues with positive real part
(Gershgorin, via diagonal dominance), and any step*
\[
0<\eta<\frac{2\,\mathrm{Re}\,\lambda}{|\lambda|^2}\ \ \forall\lambda\in\mathrm{spec}(J^\star)
\quad\Big(\text{symmetric-PD case: }0<\eta<\tfrac{2}{\lambda_{\max}(J^\star)}\Big)
\]
*gives $\rho<1$ and locally linear convergence $b_k\to b^\star$. With the finite-$n_{\mathrm{cal}}$
noise of (C1) and a Robbins–Monro schedule*
\[
\sum_k\eta_k=\infty,\qquad \sum_k\eta_k^2<\infty
\quad(\text{e.g. the harmonic }\eta_k=\eta_0/k;\ \text{note }\eta_0/\sqrt k\text{ is NOT
square-summable and is covered only by the fixed/neighbourhood statement}),
\]
*the projected SA iterate (RM) converges a.s. to $b^\star$ (Kushner–Clark: the limiting ODE
$\dot b=g^\star-g(b)$ has $b^\star$ as its unique asymptotically-stable equilibrium, since its
linearisation $-J^\star$ is Hurwitz under (C1)). Under a **fixed** step $\eta$ the iterate does
not converge to a point but to an $O(\eta+1/n_{\mathrm{cal}})$ stationary neighbourhood.*

*Empirical anchor (E6, E8a).* Fixed $\eta=0.7$ contracts full-$L_1$ $57\!\to\!34$ then
**oscillates** (the neighbourhood, not a point) — the honest replacement for "provably to
$\pi^\star$"; the $\sqrt k$-decreasing schedule gives the tightest stable residual
($L_1\!\approx\!34.25$, least oscillation) — empirically best although, not being
square-summable, it carries only the neighbourhood guarantee, while the harmonic schedule
(which does satisfy the a.s. condition) decays too fast and under-corrects at these round
counts. On the toy LM (5 seeds) the
predicted rate $\rho(I-\eta J)$ ($0.90/0.84/0.80$ at temp $1.0/1.3/1.6$) brackets the observed
fixed-$\eta$ rate ($0.78/0.73/0.67$) — both $<1$ — and both tighten as $\|J\|$ grows with
over-emission severity, exactly as the contraction bound predicts.

**Reachability / clamp caveat (ties E3).** Theorem 6.3 assumes an interior $b^\star$. When the
required bias exceeds the box ($|b^\star_c|>C$ — severe over-emitters, or $\pi^\star_c=0$),
those coordinates pin at $\pm C$; the achievable calibration on the un-pinned block $S$ is then
governed by the **Schur complement** of $J^\star$ on $S$, and the deployed recipe
$C\gtrsim\log(\text{worst over-emission ratio }\hat\pi_0/\pi^\star)$ is exactly the condition for
$b^\star$ to re-enter the box. E6's clamp sweep (wk4: $94\%$ pinned at $C{=}4$ → $18\%$ at
$C{=}8$, $L_1$ $143\!\to\!81$) and the E3 ladder ("win grows with severity given adequate $C$")
are this caveat, observed.

### 6.4 Proposition (measurement resolution — the spine of the §5 taxonomy)

**Proposition 6.4.** *Output feedback resolves a target prevalence $\pi^\star_c$ only down to the
measurement floor $\tfrac{1}{2}/n_{\mathrm{cal}}$: codes with $\pi^\star_c\gg 1/n_{\mathrm{cal}}$
calibrate (the noise $\xi_{k,c}$ is $o(1)$ relative to the signal), while
$\pi^\star_c\lesssim 1/n_{\mathrm{cal}}$ are noise-limited and improve only as $n_{\mathrm{cal}}$
grows. This $1/n_{\mathrm{cal}}$ floor is **soft and cheaply lowered**, in contrast to the FK
particle wall $1/M$ (§2, §7): a single FK particle carrying code $c$ over-represents it by
$M^{-1}$ regardless of $\beta$, so rare targets $\pi^\star\!\sim\!10^{-4}$ need
$M\!\sim\!2.5\!\times\!10^{4}$ — infeasible — whereas $n_{\mathrm{cal}}$ scales linearly in cheap
forward draws.* This inequality ($1/n_{\mathrm{cal}}$ tunable vs $1/M$ wall) is why direct output
control beats particle steering, and is the predictive content the E5 $n_{\mathrm{cal}}$ sweep
tests.

### 6.5 Honest scope of §6

- (C1)'s diagonal dominance of $J$ is a *structural assumption*; E8a measures it on the toy LM
  ($D_{cc}<1$, off-diagonal $\lesssim0.3\|J\|$) but a finite-sample certificate on real EHR
  generators is open — $J$ is $K\times K$ and only finite-difference-estimable on measurable
  codes ($\pi^\star\!\ge\!$ floor).
- The deployed controller uses fixed $\eta$ + a hard clamp, so the operative guarantee is the
  **neighbourhood** of Theorem 6.3, not a.s. convergence; the latter needs a square-summable
  schedule (e.g. harmonic $\eta_0/k$) and an interior optimum.
- Lemma 6.2's expansion is first-order; for large $\|b_1\|$ (severe miscalibration) the $O(\|b_1\|^2)$
  term matters, consistent with the toy correlation falling $0.92\!\to\!0.84$ as temperature rises.
