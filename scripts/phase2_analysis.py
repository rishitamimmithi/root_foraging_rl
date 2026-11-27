"""Phase-2 (future-work) results: memory/off-policy learners, nutrient resupply,
branching roots, 3D soil.  Run after evaluate.py and analyze.py:

  python scripts/phase2_analysis.py      -> results/fig_phase2.png, results/stats_phase2.txt

Every panel is skipped cleanly if its runs are not trained/evaluated yet.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.visits import extract_visits  # noqa: E402
from configs import experiments as X  # noqa: E402
from rootenv.core import EnvConfig  # noqa: E402
from rootenv.extended import make_core  # noqa: E402
from scripts.paper_figures import mvt_pred, spearman_perm  # noqa: E402

RES = "results"
STEPS = os.path.join(RES, "steps")
C = {"ppo": "#6a3d9a", "ppo_lstm": "#2f9e57", "dqn": "#e08a2c", "mvt": "#222222", "2d": "#9e9e9e", "3d": "#3b8ea5"}


def load(run):
    f = os.path.join(STEPS, run + ".csv.gz")
    return pd.read_csv(f) if os.path.exists(f) else None


def runs_of(exp, value=None):
    return [r for r in X.index() if r["exp"] == exp and (value is None or r["value"] == value)]


def seed_stats(df, cfg):
    """Per-run (one seed) behaviour summary + MVT optimum at that run's own travel time."""
    df = df[df["split"] == "train"] if "split" in df else df
    ep = df.groupby("episode")["reward"].sum()
    vis = extract_visits(df)
    done = vis[~vis["censored"]] if len(vis) else vis
    # travel time exactly as in analyze.py / the paper: travel before every visit after the first
    tau = vis.loc[vis["visit"] > 0, "travel_before"].mean() if len(vis) else np.nan
    revisit = np.nan
    if len(vis):
        rv = vis.sort_values(["episode", "tip", "enter_step"]).groupby(["episode"])["patch"].apply(
            lambda p: p.duplicated().mean())
        revisit = rv.mean()
    return dict(reward=ep.mean(), residence=done["residence"].mean() if len(done) else np.nan,
                tau=tau, revisit=revisit,
                mvt=mvt_pred(cfg, tau) if not np.isnan(tau) else np.nan)


def block(title, df):
    return f"[{title}]\n" + df.round(3).to_string()


def main():
    out, figs = [], []
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    # ---------------- A. learners on the base condition: PPO vs LSTM-PPO vs DQN
    rows = []
    for algo, exp in [("ppo", "distance"), ("ppo_lstm", "base_lstm"), ("dqn", "base_dqn")]:
        for r in X.index():
            if r["exp"] != exp or (exp == "distance" and r["value"] != 8):
                continue
            df = load(r["run"])
            if df is None:
                continue
            rows.append(dict(agent=algo, seed=r["seed"], **seed_stats(df, X.env_config(r["exp"], r["value"]))))
    A = pd.DataFrame(rows)
    ax = axes[0]
    if len(A):
        g = A.groupby("agent", sort=False).agg(res=("residence", "mean"), res_sd=("residence", "std"),
                                               mvt=("mvt", "mean"), reward=("reward", "mean"),
                                               reward_sd=("reward", "std"), n=("seed", "count"))
        x = np.arange(len(g))
        ax.bar(x, g["res"], color=[C[a] for a in g.index], yerr=g["res_sd"].fillna(0), capsize=3)
        ax.scatter(x, g["mvt"], marker="_", s=600, color=C["mvt"], zorder=3, label="MVT optimum")
        for i, (a, r) in enumerate(g.iterrows()):
            ax.text(i, 0.5, f"reward\n{r['reward']:.1f}", ha="center", color="white", fontsize=8)
        ax.set_xticks(x, g.index)
        ax.set_ylabel("patch residence (growth steps)")
        ax.set_ylim(0, 1.25 * max(g["mvt"].max(), (g["res"] + g["res_sd"].fillna(0)).max()))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        out.append(block("A. learners on base condition (mean, SD over seeds)", g))
    ttl = "A  Other learners" + (": LSTM-PPO and DQN" if len(A) and "ppo_lstm" in set(A["agent"]) else ": DQN")
    ax.set_title(ttl, loc="left", fontsize=10)

    # ---------------- B. nutrient resupply
    rows = []
    for r in runs_of("regen"):
        df = load(r["run"])
        if df is not None:
            rows.append(dict(regen=r["value"], seed=r["seed"], **seed_stats(df, X.env_config("regen", r["value"]))))
    B = pd.DataFrame(rows)
    ax = axes[1]
    if len(B) and B["regen"].nunique() > 1:
        g = B.groupby("regen").agg(res=("residence", "mean"), res_sd=("residence", "std"),
                                   revisit=("revisit", "mean"), reward=("reward", "mean"))
        ax.errorbar(g.index, g["res"], yerr=g["res_sd"].fillna(0), marker="o", color=C["ppo"], capsize=3,
                    label="residence")
        ax.set_xlabel("resupply rate per step")
        ax.set_ylabel("patch residence (growth steps), solid", color=C["ppo"])
        ax2 = ax.twinx()
        ax2.plot(g.index, 100 * g["revisit"], marker="s", ls="--", color=C["3d"], label="revisits")
        ax2.set_ylabel("revisits to a used patch (%), dashed", color=C["3d"])
        ax2.set_ylim(0, 100)
        ax2.spines[["top"]].set_visible(False)
        rho, p = spearman_perm(B["regen"], B["residence"])
        out.append(block("B. nutrient resupply", g) + f"\n  Spearman rho(regen, residence) = {rho:.2f}, p = {p:.4f}")
    ax.set_title("B  Nutrient resupply", loc="left", fontsize=10)

    # ---------------- C. branching: do laterals go into patches?
    rows = []
    for r in runs_of("branching"):
        df = load(r["run"])
        if df is None:
            continue
        cfg = EnvConfig(**X.env_config("branching", r["value"]))
        g_ = df[df["grew"]]
        br = df[df["event"] == "branch"]
        # area share of patch cells in the soil (averaged over evaluation layouts)
        env = make_core(cfg)
        area = np.mean([(env.reset(seed=s)[0] is not None) and (env.patch_id >= 0).mean()
                        for s in X.EVAL_SEEDS[:20]])
        eps = df["episode"].nunique()
        rows.append(dict(
            branch_cost=r["value"], seed=r["seed"], reward=df.groupby("episode")["reward"].sum().mean(),
            branches_per_ep=len(br) / eps, tips_max=df.groupby("episode")["tip"].max().mean() + 1,
            branch_in_patch=(br["patch"] >= 0).mean() if len(br) else np.nan,
            growth_in_patch=(g_["patch"] >= 0).mean(), patch_area=area,
        ))
    Cb = pd.DataFrame(rows)
    ax = axes[2]
    if len(Cb):
        Cb["proliferation_index"] = Cb["growth_in_patch"] / Cb["patch_area"]
        Cb["branch_bias"] = Cb["branch_in_patch"] / Cb["growth_in_patch"]
        g = Cb.groupby("branch_cost").mean(numeric_only=True)
        for i, (bc, r) in enumerate(g.iterrows()):
            if r["branches_per_ep"] >= 0.1:
                ax.plot([i, i], [100 * r["growth_in_patch"], 100 * r["branch_in_patch"]], color="#bbb", lw=3, zorder=1)
            ax.scatter(i, 100 * r["patch_area"], color="#222", marker="_", s=500, zorder=2,
                       label="patch share of soil" if i == 0 else None)
            ax.scatter(i, 100 * r["growth_in_patch"], color=C["ppo"], s=60, zorder=3,
                       label="growth steps in patches" if i == 0 else None)
            if r["branches_per_ep"] >= 0.1:  # too few laterals to give a share
                ax.scatter(i, 100 * r["branch_in_patch"], color=C["dqn"], s=60, zorder=3,
                           label="laterals started in patches" if i == 0 else None)
                ax.text(i + 0.08, 100 * r["branch_in_patch"], f"{r['branches_per_ep']:.1f} laterals/ep",
                        fontsize=8, va="center")
            else:
                ax.text(i, 100 * r["growth_in_patch"] - 14, "almost no laterals\n(%.3f/ep)" % r["branches_per_ep"],
                        fontsize=8, ha="center")
        ax.set_xticks(range(len(g)), [f"lateral cost {bc}" for bc in g.index])
        ax.set_xlim(-0.5, len(g) - 0.5)
        ax.set_ylabel("% of growth")
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.8))
        out.append(block("C. branching (mean over seeds)", g))
    ax.set_title("C  Branching roots: where laterals go", loc="left", fontsize=10)

    # ---------------- D. 3D vs 2D: residence relative to the MVT optimum
    rows = []
    for exp, dim in [("distance", "2d"), ("soil3d", "3d")]:
        for r in runs_of(exp):
            df = load(r["run"])
            if df is not None:
                st = seed_stats(df, X.env_config(exp, r["value"]))
                rows.append(dict(dim=dim, gap=r["value"], seed=r["seed"], **st))
    D = pd.DataFrame(rows)
    ax = axes[3]
    if len(D) and (D["dim"] == "3d").any():
        D["dev"] = D["residence"] - D["mvt"]
        # 3D gap 9 had not converged by 1M steps (learning curve still rising): shown hollow, excluded
        D["converged"] = ~((D["dim"] == "3d") & (D["gap"] == 9))
        for dim in ["2d", "3d"]:
            d = D[(D["dim"] == dim) & D["converged"]]
            ax.scatter(d["tau"], d["dev"], color=C[dim], s=28, alpha=0.85, label=f"{dim.upper()} soil")
        nc = D[~D["converged"]]
        if len(nc):
            ax.scatter(nc["tau"], nc["dev"], facecolors="none", edgecolors=C["3d"], s=28,
                       label="3D gap 9 (not converged)")
        ax.axhline(0, color=C["mvt"], ls="--", lw=1, label="MVT optimum")
        ax.set_xlabel("observed travel between patches (steps)")
        ax.set_ylabel("residence - MVT optimum (steps)")
        lo, hi = D["dev"].min(), D["dev"].max()
        ax.set_ylim(lo - 1, hi + 0.75 * (hi - lo))  # headroom so the legend sits above the points
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        g = D.groupby(["dim", "gap"]).agg(res=("residence", "mean"), mvt=("mvt", "mean"), tau=("tau", "mean"),
                                         dev=("dev", "mean"), reward=("reward", "mean"))
        msg = block("D. 2D vs 3D soil", g)
        for dim in ["2d", "3d"]:
            d = D[(D["dim"] == dim) & D["converged"]].dropna(subset=["dev"])
            if len(d):
                msg += f"\n  {dim} (converged only): mean (residence - MVT) = {d['dev'].mean():.2f} steps, mean |dev| = {d['dev'].abs().mean():.2f}, n = {len(d)}"
        d3 = D[(D["dim"] == "3d") & D["converged"]].dropna(subset=["residence"])
        if d3["gap"].nunique() > 1:
            rho, p = spearman_perm(d3["gap"], d3["residence"])
            msg += f"\n  3D (converged) Spearman rho(gap, residence) = {rho:.2f}, p = {p:.4f}"
        out.append(msg)
    ax.set_title("D  3D soil vs 2D: distance from MVT", loc="left", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_phase2.png"), dpi=200)
    txt = "\n\n".join(out) if out else "no phase-2 results yet -- train and evaluate first"
    open(os.path.join(RES, "stats_phase2.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
