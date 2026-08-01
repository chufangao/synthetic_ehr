#!/usr/bin/env python3
"""Convergence figure (paper §Convergence): calibration L1 vs round for the three
Robbins-Monro step schedules on wk5_baseline (E6). Shows the fixed-eta neighborhood
(contracts then oscillates UP) vs the sqrt-decreasing schedule (monotone, tightest
stable residual) — the empirical face of Theorem 6.3. Renders PDF (paper) + PNG (preview)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "e6_convergence_wk5.json")))

SCHED = {
    "fixed":    dict(label=r"fixed $\eta{=}0.7$",        color="#c0392b", marker="o", ls="-"),
    "harmonic": dict(label=r"harmonic $\eta_0/k$",        color="#7f8c8d", marker="s", ls="--"),
    "sqrt":     dict(label=r"$\sqrt{k}$-decreasing (rec.)", color="#1f6f3f", marker="D", ls="-"),
}

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 12, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})

fig, ax = plt.subplots(figsize=(5.4, 3.3))

for name, sty in SCHED.items():
    tr = D["results"][name]["trace"]
    xs = [p["round"] for p in tr]
    ys = [p["full_L1"] for p in tr]
    lw = 2.4 if name == "sqrt" else 1.8
    z = 3 if name == "sqrt" else 2
    ax.plot(xs, ys, color=sty["color"], marker=sty["marker"], ls=sty["ls"],
            lw=lw, ms=5, label=sty["label"], zorder=z,
            markerfacecolor=sty["color"] if name == "sqrt" else "white",
            markeredgecolor=sty["color"], markeredgewidth=1.3)

# Annotate the fixed-eta minimum + the rise back up (the "neighborhood, not a point")
fx = D["results"]["fixed"]["trace"]
fmin_i = min(range(len(fx)), key=lambda i: fx[i]["full_L1"])
ax.scatter([fx[fmin_i]["round"]], [fx[fmin_i]["full_L1"]], s=80,
           facecolor="none", edgecolor="#c0392b", lw=1.7, zorder=5)
ax.annotate("fixed $\\eta$: contracts,\nthen oscillates up\n(neighborhood)",
            xy=(fx[-1]["round"], fx[-1]["full_L1"]), xytext=(6.7, 50.5),
            fontsize=9, color="#c0392b", ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1,
                            connectionstyle="arc3,rad=-0.25"))
sq = D["results"]["sqrt"]["trace"]
ax.annotate("$\\sqrt{k}$: monotone,\ntightest stable residual",
            xy=(sq[9]["round"], sq[9]["full_L1"]), xytext=(7.2, 28.5),
            fontsize=9, color="#1f6f3f", ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color="#1f6f3f", lw=1.1,
                            connectionstyle="arc3,rad=0.3"))

ax.set_xlabel("calibration round $k$")
ax.set_ylabel(r"calibration error  $\|\hat\pi_k-\pi^\star\|_1$")
ax.set_xlim(-0.3, 11.4)
ax.set_xticks(range(0, 12, 2))
ax.set_ylim(25, 61)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0))
ax.grid(axis="y", ls=":", alpha=0.4)
fig.tight_layout()

for ext in ("pdf", "png"):
    out = os.path.join(HERE, f"convergence_fig.{ext}")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)
