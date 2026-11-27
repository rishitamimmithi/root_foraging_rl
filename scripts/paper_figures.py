"""Paper figure + statistics from results/units.csv (run scripts/analyze.py first).

  python scripts/paper_figures.py
Writes results/fig_main.png, results/stats.txt
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.mvt import mvt_discounted_optimum, mvt_rate_optimum  # noqa: E402
from configs import experiments as X  # noqa: E402

RES = "results"
C_PPO, C_MVT, C_LM, C_GR = "#6a3d9a", "#222222", "#3b8ea5", "#e08a2c"


def rank(a):
    return pd.Series(a).rank().to_numpy()


def spearman_perm(x, y, n=20000, seed=0):
    x, y = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    r = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n)])
    p = (np.sum(np.abs(null) >= abs(r) - 1e-12) + 1) / (n + 1)
    return r, p


def mvt_pred(cfg, tau, kind="discounted"):
    kw = dict(s0=cfg["lattice_strength"], R0=cfg["lattice_resource"] * cfg["resource_mult"],
              b=cfg["background"], alpha=cfg["uptake_rate"], c=cfg["growth_cost"])
    tau = max(1, int(round(tau)))
    if kind == "rate":
        return mvt_rate_optimum(tau, **kw)["n_star"]
    return mvt_discounted_optimum(tau, gamma=0.99, horizon=cfg["horizon"], **kw)["n_star"]


def sweep(units, exp):
    e = X.EXPERIMENTS[exp]
    rows = []
    for v in e["values"]:
        ck = X.condition_key(exp, v)
        cfg = X.env_config(exp, v)
        u = units[(units["cond"] == ck) & (units["split"] == "train")]
        for _, r in u.iterrows():
            rows.append(dict(value=v, agent=r["agent"], seed=r["seed"], residence=r["residence"],
                             travel=r["travel"], reward=r["reward"], growth=r["growth_steps"],
                             stop=r["stop_rate"], cfg=cfg))
    return pd.DataFrame(rows)


def main():
    units = pd.read_csv(os.path.join(RES, "units.csv"))
    out = []
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    panels = [("distance", "gap between patches (cells)"), ("resource", "patch resource multiplier"),
              ("cost", "growth cost per step")]
    for ax, (exp, xl) in zip(axes, panels):
        d = sweep(units, exp)
        p = d[d["agent"] == "ppo"].copy()
        # MVT prediction for each seed using that seed's own observed travel time
        p["mvt"] = [mvt_pred(c, t) if not np.isnan(t) else np.nan for c, t in zip(p["cfg"], p["travel"])]
        p["mvt_rate"] = [mvt_pred(c, t, "rate") if not np.isnan(t) else np.nan for c, t in zip(p["cfg"], p["travel"])]
        g = p.groupby("value").agg(res=("residence", "mean"), sd=("residence", "std"), n=("residence", "count"),
                                   mvt=("mvt", "mean"), mvt_rate=("mvt_rate", "mean"), travel=("travel", "mean"))
        g["ci"] = 1.96 * g["sd"] / np.sqrt(g["n"])
        ok = g.dropna(subset=["res"])
        for name, col, mk in [("local_mvt", C_LM, "s"), ("gradient", C_GR, "^")]:
            b = d[d["agent"] == name].groupby("value")["residence"].mean().dropna()
            ax.plot(b.index, b.values, marker=mk, color=col, alpha=0.55, lw=1, ms=4, label=f"{name} rule")
        ax.plot(ok.index, ok["mvt"], ls="--", color=C_MVT, lw=1.5, label="MVT optimum (discounted)")
        ax.scatter(p["value"], p["residence"], color=C_PPO, alpha=0.35, s=14)
        ax.errorbar(ok.index, ok["res"], yerr=ok["ci"].fillna(0), color=C_PPO, marker="o", lw=2,
                    capsize=3, label="PPO (mean ± 95% CI)")
        ax.set(xlabel=xl, ylabel="patch residence (growth steps)")
        ax.spines[["top", "right"]].set_visible(False)
        pv = p.dropna(subset=["residence"])
        r, pval = spearman_perm(pv["value"], pv["residence"])
        mae = np.mean(np.abs(ok["res"] - ok["mvt"]))
        out.append(f"[{exp}] PPO residence by condition:\n" + ok[["res", "ci", "travel", "mvt", "mvt_rate"]].round(2).to_string())
        out.append(f"[{exp}] Spearman rho(value, residence) over seeds = {r:.2f}, permutation p = {pval:.4f}, "
                   f"n = {len(pv)}; mean |PPO - MVT| = {mae:.2f} steps")
        best_base = d[d["agent"].isin(["gradient", "local_mvt"])].groupby("value")["reward"].max()
        ppo_rew = p.groupby("value")["reward"].mean()
        out.append(f"[{exp}] reward PPO vs best baseline:\n" +
                   pd.DataFrame({"ppo": ppo_rew, "best_baseline": best_base}).round(2).to_string())
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[0].set_title("A  Travel distance", loc="left", fontsize=10)
    axes[1].set_title("B  Patch richness", loc="left", fontsize=10)
    axes[2].set_title("C  Growth cost: residence", loc="left", fontsize=10)

    # panel D: growth investment vs cost
    ax = axes[3]
    d = sweep(units, "cost")
    for name, col, mk, lab in [("ppo", C_PPO, "o", "PPO"), ("local_mvt", C_LM, "s", "local_mvt rule"),
                               ("gradient", C_GR, "^", "gradient rule")]:
        g = d[d["agent"] == name].groupby("value")["growth"].agg(["mean", "std", "count"])
        ci = (1.96 * g["std"] / np.sqrt(g["count"])).fillna(0)
        ax.errorbar(g.index, g["mean"], yerr=ci, color=col, marker=mk, capsize=3,
                    lw=2 if name == "ppo" else 1, alpha=1 if name == "ppo" else 0.6, label=lab)
    ax.set(xlabel="growth cost per step", ylabel="growth steps per episode")
    ax.set_title("D  Growth cost: total investment", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    cg = d[d["agent"] == "ppo"].groupby("value")[["growth", "stop", "reward"]].mean().round(2)
    out.append("[cost] PPO growth steps / stop rate / reward:\n" + cg.to_string())

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_main.png"), dpi=220)

    # generalisation numbers
    gen = units[units["cond"].isin(["gen_random", "gen_fixed_pos"]) & (units["agent"] == "ppo")]
    gt = gen.groupby(["cond", "split"])["reward"].agg(["mean", "std", "count"]).round(2)
    out.append("[generalisation] PPO reward (seed-level):\n" + gt.to_string())
    for cond in ["gen_random", "gen_fixed_pos"]:
        tr = gen[(gen["cond"] == cond) & (gen["split"] == "train")]["reward"].mean()
        he = gen[(gen["cond"] == cond) & (gen["split"] == "heldout")]["reward"].mean()
        out.append(f"  {cond}: train {tr:.2f} -> unseen {he:.2f}  ({100 * (he - tr) / tr:+.1f}%)")
    txt = "\n\n".join(out)
    open(os.path.join(RES, "stats.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
