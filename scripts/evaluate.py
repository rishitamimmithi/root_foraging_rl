"""Evaluate every trained run AND the baselines; write per-step logs.

  python scripts/evaluate.py                    # all trained runs in runs/ + baselines
  python scripts/evaluate.py --baselines-only   # no Stable-Baselines3 needed

Output: results/steps/<name>.csv.gz   (one file per trained run or baseline)
  lattice experiments : 100 episodes (seeds in EVAL_SEEDS, never used in training)
  generalisation      : split "train"   -> 100 episodes on the training distribution
                        split "heldout" -> 50 unseen random layouts x 2 starts
Baselines: random, gradient, local_mvt (threshold tuned on TUNE_SEEDS only).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs import experiments as X  # noqa: E402
from rootenv.baselines import GreedyGradientPolicy, LocalMVTPolicy, RandomPolicy  # noqa: E402
from rootenv.core import EnvConfig, RootForagingCore  # noqa: E402
from rootenv.rollout import SB3Policy, rollout  # noqa: E402

OUT = os.path.join("results", "steps")
THETAS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
STOP_FRACS = [0.0, 0.1, 0.2]


def heldout_layouts(cfg):
    gen = RootForagingCore(EnvConfig(**dict(cfg, layout="random")))
    lays = [gen.random_layout(np.random.default_rng(X.TEST_LAYOUT_SEED + i))
            for i in range(X.N_TEST_LAYOUTS)]
    return [lays[i // 2] for i in range(2 * X.N_TEST_LAYOUTS)]  # 2 starts per layout


def tuning_layouts(cfg):
    gen = RootForagingCore(EnvConfig(**dict(cfg, layout="random")))
    return [gen.random_layout(np.random.default_rng(500_000 + i)) for i in range(len(X.TUNE_SEEDS))]


def eval_splits(exp_name, cfg):
    """[(split, EnvConfig, seeds, layouts)]"""
    seeds = X.EVAL_SEEDS
    if exp_name.startswith("gen_"):
        return [("train", EnvConfig(**cfg), seeds, None),
                ("heldout", EnvConfig(**cfg), seeds, heldout_layouts(cfg))]
    return [("train", EnvConfig(**cfg), seeds, None)]


def tag(df, name, split, exp, value, seed, agent):
    df["run"] = name
    df["split"] = split
    df["exp_cond"] = exp
    df["value"] = value
    df["seed"] = seed
    df["agent"] = agent
    return df


def tune_local_mvt(cfg, exp_name):
    """Grid-search the MVT rule on tuning seeds (never the evaluation seeds)."""
    ec = EnvConfig(**cfg)
    lays = tuning_layouts(cfg) if exp_name.startswith("gen_") else None
    best = None
    for th in THETAS:
        for sf in STOP_FRACS:
            pol = LocalMVTPolicy(theta=th, background=ec.background,
                                 uptake_rate=ec.uptake_rate, stop_frac=sf)
            df = rollout(pol, ec, X.TUNE_SEEDS, layouts=lays)
            score = df.groupby("episode")["reward"].sum().mean()
            if best is None or score > best[0]:
                best = (score, th, sf)
    return best[1], best[2]


def save(df, name):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name + ".csv.gz"), index=False, compression="gzip")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    p.add_argument("--numpy", action="store_true",
                   help="run PPO MLP policies with NumPy (no PyTorch needed); skips LSTM runs")
    a = p.parse_args()

    # one representative (exp, value) per unique condition
    conds = {}
    for r in X.index():
        conds.setdefault(X.condition_key(r["exp"], r["value"]), r)

    # ---------- baselines (once per condition, not per seed) ----------
    tuned = {}
    for ck, r in conds.items():
        cfg = X.env_config(r["exp"], r["value"])
        if cfg.get("env_type", "single") != "single":
            continue  # the hand-written baselines are 2D single-tip rules
        for agent in ["random", "gradient", "local_mvt"]:
            name = f"{ck}__{agent}"
            if os.path.exists(os.path.join(OUT, name + ".csv.gz")) and not a.overwrite:
                continue
            if agent == "random":
                pol = RandomPolicy(seed=0)
            elif agent == "gradient":
                pol = GreedyGradientPolicy(seed=0)
            else:
                th, sf = tuned.setdefault(ck, tune_local_mvt(cfg, r["exp"]))
                pol = LocalMVTPolicy(theta=th, background=cfg["background"],
                                     uptake_rate=cfg["uptake_rate"], stop_frac=sf)
                print(f"{ck}: tuned local_mvt theta={th} stop_frac={sf}")
            parts = [tag(rollout(pol, ec, sd, run=name, layouts=ly), name, sp, ck, r["value"], -1, agent)
                     for sp, ec, sd, ly in eval_splits(r["exp"], cfg)]
            save(pd.concat(parts), name)
            print("baseline done:", name)

    if a.baselines_only:
        return

    # ---------- trained agents ----------
    if not a.numpy:
        from stable_baselines3 import PPO
    for r in X.index():
        name = r["run"]
        path = os.path.join(a.runs, name, "model.zip")
        if not os.path.exists(path):
            continue
        if os.path.exists(os.path.join(OUT, name + ".csv.gz")) and not a.overwrite:
            continue
        if a.numpy:
            if r["algo"] == "recurrent":
                continue
            from rootenv.np_policy import NumpyDQNPolicy, NumpyPPOPolicy
            pol = NumpyDQNPolicy(path) if r["algo"] == "dqn" else NumpyPPOPolicy(path)
        elif r["algo"] == "recurrent":
            from sb3_contrib import RecurrentPPO
            model = RecurrentPPO.load(path, device="cpu")
        elif r["algo"] == "dqn":
            from stable_baselines3 import DQN
            model = DQN.load(path, device="cpu")
        else:
            model = PPO.load(path, device="cpu")
        if not a.numpy:
            pol = SB3Policy(model, deterministic=not a.stochastic)
        cfg = X.env_config(r["exp"], r["value"])
        ck = X.condition_key(r["exp"], r["value"])
        agent = {"recurrent": "ppo_lstm", "dqn": "dqn"}.get(r["algo"], "ppo")
        parts = [tag(rollout(pol, ec, sd, run=name, layouts=ly), name, sp, ck, r["value"], r["seed"], agent)
                 for sp, ec, sd, ly in eval_splits(r["exp"], cfg)]
        save(pd.concat(parts), name)
        print("evaluated:", name)


if __name__ == "__main__":
    main()
