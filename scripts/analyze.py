"""Turn results/steps/*.csv.gz into the paper's tables and figures.

  python scripts/analyze.py

Writes to results/:
  summary.csv            one row per (condition, agent): reward, uptake, stops, residence ...
  mvt_comparison.csv     observed residence vs MVT predictions (using the agent's OWN travel time)
  fig_distance.png / fig_cost.png / fig_resource.png   residence vs MVT prediction
  fig_generalisation.png reward on training layouts vs unseen layouts
Trained agents (ppo, ppo_lstm) are averaged per seed first, then across seeds, so the
confidence interval reflects seed-to-seed variation (the honest one).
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

from analysis.mvt import mvt_rate_optimum, mvt_discounted_optimum  # noqa: E402
from analysis.visits import departure_table, episode_summary, extract_visits  # noqa: E402
from configs import experiments as X  # noqa: E402

RES = "results"
AGENT_ORDER = ["random", "gradient", "local_mvt", "ppo", "ppo_lstm"]
COLORS = {"random": "#9e9e9e", "gradient": "#e08a2c", "local_mvt": "#3b8ea5",
          "ppo": "#7b3fa0", "ppo_lstm": "#2f9e57", "mvt": "#222222"}


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def load_steps():
    files = sorted(glob.glob(os.path.join(RES, "steps", "*.csv.gz")))
    if not files:
        sys.exit("no results/steps/*.csv.gz yet -- run scripts/evaluate.py first")
    for f in files:
        yield pd.read_csv(f)


def per_unit(steps):
    """Per (run, split) stats. A 'unit' is one trained seed or one baseline."""
    ep = episode_summary(steps)
    vis = extract_visits(steps)
    dep = departure_table(vis) if len(vis) else vis
    meta = steps.iloc[0]
    done_vis = vis[~vis["censored"]] if len(vis) else vis
    return dict(
        run=meta["run"], split=meta["split"], cond=meta["exp_cond"], value=meta["value"],
        seed=meta["seed"], agent=meta["agent"],
        reward=ep["reward"].mean(), uptake=ep["uptake"].mean(), cost=ep["cost"].mean(),
        growth_steps=ep["growth_steps"].mean(), stop_rate=ep["stopped"].mean(),
        visits_per_ep=len(vis) / max(len(ep), 1),
        residence=done_vis["residence"].mean() if len(done_vis) else np.nan,
        residence_median=done_vis["residence"].median() if len(done_vis) else np.nan,
        travel=vis.loc[vis["visit"] > 0, "travel_before"].mean() if len(vis) else np.nan,
        departures=len(dep),
        marg_le_avg=dep["marginal_le_average"].mean() if len(dep) else np.nan,
        leave_gain=dep["gain_last"].mean() if len(dep) else np.nan,
    )


def summarise(units):
    keys = ["cond", "value", "split", "agent"]
    metrics = ["reward", "uptake", "cost", "growth_steps", "stop_rate", "visits_per_ep",
               "residence", "residence_median", "travel", "departures", "marg_le_avg", "leave_gain"]
    rows = []
    for k, g in units.groupby(keys, dropna=False, sort=False):
        r = dict(zip(keys, k), n_units=len(g))
        for m in metrics:
            r[m] = g[m].mean()
            r[m + "_ci"] = ci95(g[m])
        rows.append(r)
    s = pd.DataFrame(rows)
    s["agent"] = pd.Categorical(s["agent"], AGENT_ORDER, ordered=True)
    return s.sort_values(["cond", "split", "agent"]).reset_index(drop=True)


def cond_cfg(cond):
    for r in X.index():
        if X.condition_key(r["exp"], r["value"]) == cond:
            return X.env_config(r["exp"], r["value"])
    return None


def mvt_rows(summary):
    """MVT prediction for each lattice condition, using each agent's own mean travel time."""
    rows = []
    for _, r in summary[summary["split"] == "train"].iterrows():
        cfg = cond_cfg(r["cond"])
        if cfg is None or cfg["layout"] != "lattice" or np.isnan(r["travel"]):
            continue
        tau = max(1, int(round(r["travel"])))
        R0 = cfg["lattice_resource"] * cfg["resource_mult"]
        kw = dict(s0=cfg["lattice_strength"], R0=R0, b=cfg["background"],
                  alpha=cfg["uptake_rate"], c=cfg["growth_cost"])
        rows.append(dict(
            cond=r["cond"], agent=r["agent"], tau_observed=r["travel"],
            residence=r["residence"], residence_ci=r["residence_ci"],
            n_star_rate=mvt_rate_optimum(tau, **kw)["n_star"],
            n_star_discounted=mvt_discounted_optimum(tau, gamma=0.99, horizon=cfg["horizon"], **kw)["n_star"],
        ))
    return pd.DataFrame(rows)


def sweep_figure(summary, mvt, exp, xlabel, fname):
    e = X.EXPERIMENTS[exp]
    conds = [(v, X.condition_key(exp, v)) for v in e["values"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    ax_r, ax_w = axes
    for agent in AGENT_ORDER:
        xs, res, res_ci, rew, rew_ci, pred = [], [], [], [], [], []
        for v, ck in conds:
            row = summary[(summary["cond"] == ck) & (summary["agent"] == agent) & (summary["split"] == "train")]
            if row.empty:
                continue
            row = row.iloc[0]
            xs.append(v)
            res.append(row["residence"]); res_ci.append(row["residence_ci"])
            rew.append(row["reward"]); rew_ci.append(row["reward_ci"])
            m = mvt[(mvt["cond"] == ck) & (mvt["agent"] == agent)]
            pred.append(m["n_star_discounted"].iloc[0] if len(m) else np.nan)
        if not xs or agent == "random":
            continue
        c = COLORS[agent]
        ax_r.errorbar(xs, res, yerr=np.nan_to_num(res_ci), marker="o", color=c, label=agent, capsize=3)
        ax_r.plot(xs, pred, ls="--", color=c, alpha=0.6)
        ax_w.errorbar(xs, rew, yerr=np.nan_to_num(rew_ci), marker="o", color=c, label=agent, capsize=3)
    ax_r.set(xlabel=xlabel, ylabel="patch residence (growth steps)",
             title="Residence (solid) vs MVT optimum (dashed)")
    ax_w.set(xlabel=xlabel, ylabel="episode reward", title="Reward")
    ax_w.axhline(0, color="#bbb", lw=0.8)
    ax_r.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, fname), dpi=200)
    plt.close(fig)


def generalisation_figure(summary):
    g = summary[summary["cond"].astype(str).str.startswith("gen_")]
    if g.empty:
        return
    labels, train, held, train_ci, held_ci = [], [], [], [], []
    for (cond, agent), d in g.groupby(["cond", "agent"], observed=True, sort=False):
        tr = d[d["split"] == "train"]
        he = d[d["split"] == "heldout"]
        if tr.empty or he.empty:
            continue
        if agent in ("random", "gradient", "local_mvt") and cond != "gen_random":
            continue  # baselines are identical across gen conditions; show once
        labels.append(f"{agent}\n({cond.replace('gen_', '')})" if agent.startswith("ppo") else agent)
        train.append(tr["reward"].iloc[0]); train_ci.append(tr["reward_ci"].iloc[0])
        held.append(he["reward"].iloc[0]); held_ci.append(he["reward_ci"].iloc[0])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(labels)), 3.6))
    ax.bar(x - 0.2, train, 0.4, yerr=np.nan_to_num(train_ci), label="training layouts", color="#7b3fa0", capsize=3)
    ax.bar(x + 0.2, held, 0.4, yerr=np.nan_to_num(held_ci), label="unseen layouts", color="#c9a9dd", capsize=3)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("episode reward")
    ax.axhline(0, color="#bbb", lw=0.8)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_generalisation.png"), dpi=200)
    plt.close(fig)


def learning_curves(runs_dir="runs"):
    """Reward vs training steps for every trained run (checks training converged)."""
    files = sorted(glob.glob(os.path.join(runs_dir, "*", "monitor.csv")))
    if not files:
        return
    groups = {}
    for f in files:
        run = os.path.basename(os.path.dirname(f))
        groups.setdefault(run.rsplit("__", 1)[0], []).append(f)
    n = len(groups)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.5 * rows), squeeze=False)
    for ax, (cond, fs) in zip(axes.flat, sorted(groups.items())):
        for f in fs:
            m = pd.read_csv(f, skiprows=1)
            if m.empty:
                continue
            steps = m["l"].cumsum()
            ax.plot(steps, m["r"].rolling(200, min_periods=20).mean(), lw=1)
        ax.set_title(cond, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.supxlabel("environment steps")
    fig.supylabel("episode reward (rolling mean)")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_learning_curves.png"), dpi=150)
    plt.close(fig)


def main():
    learning_curves()
    units = []
    for steps in load_steps():
        for _, part in steps.groupby("split", sort=False):
            units.append(per_unit(part))
    units = pd.DataFrame(units)
    units.to_csv(os.path.join(RES, "units.csv"), index=False)
    summary = summarise(units)
    summary.to_csv(os.path.join(RES, "summary.csv"), index=False)
    mvt = mvt_rows(summary)
    mvt.to_csv(os.path.join(RES, "mvt_comparison.csv"), index=False)

    sweep_figure(summary, mvt, "distance", "edge-to-edge gap between patches (cells)", "fig_distance.png")
    sweep_figure(summary, mvt, "cost", "growth cost per step", "fig_cost.png")
    sweep_figure(summary, mvt, "resource", "patch resource multiplier", "fig_resource.png")
    generalisation_figure(summary)

    cols = ["cond", "split", "agent", "n_units", "reward", "reward_ci", "stop_rate",
            "growth_steps", "residence", "travel", "marg_le_avg"]
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.2f}".format):
        print(summary[cols].to_string(index=False))
        print()
        print(mvt.to_string(index=False))


if __name__ == "__main__":
    main()
