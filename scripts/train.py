"""Train ONE agent.

  python scripts/train.py --run base__ppo__s0          # a run from configs/experiments.py
  python scripts/train.py --run base__ppo__s0 --timesteps 50000   # quick smoke test

Saves to runs/<run>/: model.zip, config.json, monitor.csv (learning curve).
PPO with a small MLP runs as fast or faster on CPU than GPU, so CPU is used.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import VecMonitor  # noqa: E402

from configs import experiments as X  # noqa: E402
from rootenv.gym_env import RootForagingEnv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--timesteps", type=int, default=X.TIMESTEPS)
    p.add_argument("--outdir", default="runs")
    args = p.parse_args()

    runs = {r["run"]: r for r in X.all_runs()}
    if args.run not in runs:
        sys.exit(f"unknown run {args.run}. Try: python scripts/sweep.py --list")
    spec = runs[args.run]
    out = os.path.join(args.outdir, args.run)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)

    cfg = dict(spec["cfg"])
    seed = spec["seed"]

    def make_env():
        return RootForagingEnv(dict(cfg))

    n_envs = 1 if spec["algo"] == "dqn" else X.N_ENVS
    venv = make_vec_env(make_env, n_envs=n_envs, seed=seed)
    venv = VecMonitor(venv, filename=os.path.join(out, "monitor.csv"))

    if spec["algo"] == "ppo":
        model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **X.PPO_KW)
    elif spec["algo"] == "recurrent":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO("MlpLstmPolicy", venv, seed=seed, device="cpu", verbose=0,
                             **X.RECURRENT_KW)
    elif spec["algo"] == "dqn":
        from stable_baselines3 import DQN
        model = DQN("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **X.DQN_KW)
    else:
        raise ValueError(spec["algo"])

    t0 = time.time()
    model.learn(total_timesteps=args.timesteps)
    model.save(os.path.join(out, "model"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(run=args.run, env=cfg, algo=spec["algo"], seed=seed,
                       timesteps=args.timesteps, minutes=(time.time() - t0) / 60), f, indent=2)
    print(f"done {args.run} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
