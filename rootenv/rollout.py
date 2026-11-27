"""Run episodes with any policy and log every step (no Gymnasium needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import EnvConfig
from .extended import make_core


def rollout(policy, cfg: EnvConfig, seeds, run="run", layouts=None, recurrent=False):
    """policy: callable obs -> action, with optional .reset().
    For SB3 models pass SB3Policy(model) (handles recurrent state).
    seeds: list of episode seeds (start position / lattice offset).
    layouts: optional list (same length as seeds) of fixed patch layouts.
    Returns a per-step DataFrame."""
    rows = []
    env = make_core(cfg)
    stop_actions = getattr(env, "STOP_ACTIONS", (3,))
    for i, sd in enumerate(seeds):
        if layouts is not None:
            env.set_layout(layouts[i])
        obs, info = env.reset(seed=int(sd))
        if hasattr(policy, "reset"):
            policy.reset()
        while True:
            a = int(policy(obs))
            obs, r, term, trunc, info = env.step(a)
            grew = info.get("grew", info["valid"] and a not in stop_actions)
            rows.append((run, i, info["t"], info["x"], info["y"], info.get("z", 0), a, info["valid"],
                         info["patch"], info["uptake"], info["cost"],
                         info["patch_gain"], r, bool(grew), a in stop_actions,
                         info.get("tip", 0), info.get("event", "")))
            if term or trunc:
                break
        if layouts is not None:
            env.clear_layout()
    return pd.DataFrame(rows, columns=["run", "episode", "t", "x", "y", "z", "action", "valid",
                                       "patch", "uptake", "cost", "patch_gain", "reward",
                                       "grew", "stop", "tip", "event"])


class SB3Policy:
    """Adapter so a trained Stable-Baselines3 model works with rollout()."""

    def __init__(self, model, deterministic=True):
        self.model = model
        self.deterministic = deterministic
        self.recurrent = "Recurrent" in type(model).__name__
        self.reset()

    def reset(self):
        self.state = None
        self.episode_start = np.ones((1,), dtype=bool)

    def __call__(self, obs):
        if self.recurrent:
            a, self.state = self.model.predict(
                obs, state=self.state, episode_start=self.episode_start,
                deterministic=self.deterministic)
            self.episode_start = np.zeros((1,), dtype=bool)
        else:
            a, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(a)
