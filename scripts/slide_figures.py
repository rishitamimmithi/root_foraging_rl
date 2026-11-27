"""Figures sized for the evaluation slides (template palette). python scripts/slide_figures.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from scripts.paper_figures import mvt_pred, sweep  # noqa: E402

NAVY, BLUE, ORANGE, GREEN, GREY, CARD = "#1E2761", "#2F6FED", "#F2A541", "#2E9E6B", "#6B7488", "#EEF2FB"
OUT = os.path.join("results", "slides")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GREY,
                     "axes.labelcolor": NAVY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD})
W, H = 4.8, 3.75


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- method diagram
def method():
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
    boxes = [
        (0.3, 5.6, 4.2, 1.9, "Soil (60 x 60 grid)", "nutrient patches with\nshared, finite pools", GREEN),
        (5.5, 5.6, 4.2, 1.9, "What the root senses", "29 local values: nearby\nnutrients, blocked cells, time", BLUE),
        (5.5, 2.9, 4.2, 1.9, "PPO policy", "small neural network\n(64 x 64)", NAVY),
        (0.3, 2.9, 4.2, 1.9, "Action", "grow forward / left /\nright, or stop", ORANGE),
        (2.2, 0.2, 5.6, 1.9, "Reward", "nutrients taken up\nminus cost of growing", GREY),
    ]
    for x, y, w, h, t, s, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.3",
                                    fc="white", ec=c, lw=2.2))
        ax.text(x + w / 2, y + h - 0.5, t, ha="center", va="center", fontsize=11, fontweight="bold", color=c)
        ax.text(x + w / 2, y + 0.65, s, ha="center", va="center", fontsize=8.8, color="#1B1F2A")
    arr = dict(arrowstyle="-|>", color=NAVY, lw=1.6, mutation_scale=14)
    ax.annotate("", (5.45, 6.55), (4.55, 6.55), arrowprops=arr)   # soil -> senses
    ax.annotate("", (7.6, 4.85), (7.6, 5.55), arrowprops=arr)     # senses -> policy
    ax.annotate("", (4.55, 3.85), (5.45, 3.85), arrowprops=arr)   # policy -> action
    ax.annotate("", (2.4, 5.55), (2.4, 4.85), arrowprops=arr)     # action -> soil
    ax.annotate("", (3.4, 2.15), (2.4, 2.85), arrowprops=arr)     # action -> reward
    ax.annotate("", (7.6, 2.85), (6.6, 2.15), arrowprops=arr)     # reward -> policy (learning)
    ax.text(2.55, 5.2, "root grows,\npatch depletes", fontsize=8, color=GREY, va="center")
    ax.text(7.75, 2.45, "learns", fontsize=8, color=GREY, va="center")
    fig.tight_layout(pad=0.3)
    save(fig, "method.png")


# ---------------------------------------------------------------- MVT results (2 x 2)
def mvt_results():
    units = pd.read_csv(os.path.join("results", "units.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(W, H + 0.35))
    spec = [("distance", "gap between patches", "Further patches", axes[0, 0]),
            ("resource", "patch richness (x)", "Richer patches", axes[0, 1]),
            ("cost", "growth cost per step", "Cost: stay length", axes[1, 0])]
    for exp, xl, title, ax in spec:
        d = sweep(units, exp)
        p = d[d["agent"] == "ppo"].copy()
        p["mvt"] = [mvt_pred(c, t) if not np.isnan(t) else np.nan for c, t in zip(p["cfg"], p["travel"])]
        g = p.groupby("value").agg(res=("residence", "mean"), mvt=("mvt", "mean")).dropna()
        ax.plot(g.index, g["mvt"], ls="--", color=GREY, lw=1.4, label="MVT optimum")
        ax.plot(g.index, g["res"], marker="o", color=BLUE, lw=2.2, label="trained root")
        ax.set_title(title, fontsize=10, color=NAVY, loc="left", fontweight="bold")
        ax.set_xlabel(xl, fontsize=8.5)
        ax.set_ylabel("steps in patch", fontsize=8.5)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax = axes[1, 1]
    d = sweep(units, "cost")
    g = d[d["agent"] == "ppo"].groupby("value")["growth"].mean()
    ax.bar([str(v) for v in g.index], g.values, color=[BLUE if v < 0.15 else ORANGE for v in g.index])
    for i, v in enumerate(g.values):
        ax.text(i, v + 6, f"{v:.0f}", ha="center", fontsize=8, color=NAVY)
    ax.set_title("Cost: total growth", fontsize=10, color=NAVY, loc="left", fontweight="bold")
    ax.set_xlabel("growth cost per step", fontsize=8.5)
    ax.set_ylabel("growth steps / episode", fontsize=8.5)
    ax.set_ylim(0, 340)
    ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.6)
    save(fig, "results_mvt.png")


# ---------------------------------------------------------------- generalisation + branching
def extensions():
    units = pd.read_csv(os.path.join("results", "units.csv"))
    gen = units[units["cond"].isin(["gen_random", "gen_fixed_pos"]) & (units["agent"] == "ppo")]
    g = gen.groupby(["cond", "split"])["reward"].mean()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, H + 0.35))
    labels = ["random layouts,\nlocal senses only", "one fixed layout,\n+ exact position"]
    tr = [g[("gen_random", "train")], g[("gen_fixed_pos", "train")]]
    he = [g[("gen_random", "heldout")], g[("gen_fixed_pos", "heldout")]]
    y = np.arange(2)
    a1.barh(y + 0.2, tr, 0.38, color=GREY, label="training soil")
    a1.barh(y - 0.2, he, 0.38, color=BLUE, label="new, unseen soil")
    for i in range(2):
        drop = 100 * (he[i] - tr[i]) / tr[i]
        a1.text(he[i] + 0.3, i - 0.2, f"{drop:+.0f}%", va="center", fontsize=9, color=NAVY, fontweight="bold")
    a1.set_yticks(y, labels, fontsize=8.5)
    a1.invert_yaxis()
    a1.set_xlabel("reward per episode", fontsize=8.5)
    a1.set_xlim(0, 27)
    a1.legend(frameon=False, fontsize=7.5, loc="lower right")
    a1.set_title("Does it work on new soil?", fontsize=10, color=NAVY, loc="left", fontweight="bold")
    # branching (real numbers from results/stats_phase2.txt, cost 0.05)
    vals = [16.6, 45.0, 97.7]
    names = ["share of soil that\nis a nutrient patch", "share of growth\ninside patches", "share of side roots\nstarted in patches"]
    a2.barh(range(3), vals, color=[GREY, BLUE, ORANGE])
    for i, v in enumerate(vals):
        a2.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=9, color=NAVY, fontweight="bold")
    a2.set_yticks(range(3), names, fontsize=8.5)
    a2.invert_yaxis()
    a2.set_xlim(0, 112)
    a2.set_xlabel("%", fontsize=8.5)
    a2.set_title("Branching roots: where side roots go", fontsize=10, color=NAVY, loc="left", fontweight="bold")
    fig.tight_layout(pad=0.4, h_pad=0.9)
    save(fig, "results_ext.png")


if __name__ == "__main__":
    method()
    mvt_results()
    extensions()
    print("wrote", os.listdir(OUT))
