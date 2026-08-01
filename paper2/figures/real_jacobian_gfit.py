#!/usr/bin/env python3
"""plan5 theory check: measured Jacobian diagonal J_cc vs the Poisson-union
prediction g(pi0) = -(1-pi0)log(1-pi0)/pi0, with pi0 the REALIZED baseline
prevalence of code c at b=0 (dumped by real_jacobian.py --pi0-only).

Parameter-free: g depends only on the measured pi0_hat. Console also reports the
crude uniform-overemission proxy g(1-(1-pi*)^rho) for comparison, to show how much
of the earlier ~0.5 rank correlation was proxy error. Renders PDF (paper) + PNG."""
import json, os
import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "real_jacobian.json")))

diag = np.array(D["diag"])
pi0 = np.array(D["pi0_hat"])
gp = np.array(D["g_pred"])
pistar = np.array(D["M_pi_star"])

RHO = 5.2  # independently-measured mean over-emission factor (uniform proxy)
lam_star = -np.log(1 - pistar)
pi0_proxy = 1 - np.exp(-RHO * lam_star)
g_proxy = -(1 - pi0_proxy) * np.log(1 - pi0_proxy) / pi0_proxy

for name, g in [("g(pi0_hat)  [realized]", gp), ("g(proxy 5.2x) [uniform]", g_proxy)]:
    pr, sr = pearsonr(diag, g), spearmanr(diag, g)
    rmse = float(np.sqrt(np.mean((diag - g) ** 2)))
    print(f"{name}: mean={g.mean():.3f} vs measured {diag.mean():.3f} | "
          f"Pearson r={pr[0]:.3f} (p={pr[1]:.2g}) Spearman rho={sr.correlation:.3f} "
          f"(p={sr.pvalue:.2g}) RMSE={rmse:.3f}")

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 12, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})

fig, ax = plt.subplots(figsize=(4.4, 3.9))
lo, hi = 0.0, max(diag.max(), gp.max()) * 1.12
ax.plot([lo, hi], [lo, hi], color="#7f8c8d", ls="--", lw=1.2, zorder=1,
        label="$y=x$ (parameter-free)")
kappa = float((diag * gp).sum() / (gp * gp).sum())
print(f"single-scale fit: kappa={kappa:.3f}  RMSE={np.sqrt(np.mean((diag-kappa*gp)**2)):.3f}")
ax.plot([lo, hi], [kappa * lo, kappa * hi], color="#1f6f3f", ls="-", lw=1.4, zorder=2,
        label=rf"$y={kappa:.2f}\,x$ (fitted scale $\kappa$)")
sc = ax.scatter(gp, diag, c=pi0, cmap="viridis", s=42, zorder=3,
                edgecolor="white", linewidth=0.6)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label(r"realized baseline prevalence $\hat\pi_0$")

pr, sr = pearsonr(diag, gp), spearmanr(diag, gp)
ax.text(0.03, 0.97, f"Pearson $r={pr[0]:.2f}$\nSpearman $\\rho={sr.correlation:.2f}$",
        transform=ax.transAxes, va="top", fontsize=10)

ax.set_xlabel(r"predicted gain  $g(\hat\pi_0)=-\frac{(1-\hat\pi_0)\log(1-\hat\pi_0)}{\hat\pi_0}$")
ax.set_ylabel(r"measured  $J_{cc}=\partial\log\hat\pi_c/\partial b_c$")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.legend(frameon=False, loc="lower right")
ax.grid(ls=":", alpha=0.4)
fig.tight_layout()

for ext in ("pdf", "png"):
    out = os.path.join(HERE, f"real_jacobian_gfit.{ext}")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)
