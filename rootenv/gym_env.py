"""Gymnasium wrapper around RootForagingCore (needed for Stable-Baselines3)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .core import EnvConfig
from .extended import make_core


class RootForagingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | dict | None = None):
        super().__init__()
        if isinstance(config, dict):
            config = EnvConfig(**config)
        self.core = make_core(config)
        self.cfg = self.core.cfg
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(self.core.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(getattr(self.core, "n_actions", 4))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            obs, info = self.core.reset(seed=seed)
        else:
            obs, info = self.core.reset()
        return obs, info

    def step(self, action):
        return self.core.step(int(action))

    # pass-throughs used by evaluation scripts
    def set_layout(self, patches, start=None):
        self.core.set_layout(patches, start)

    def clear_layout(self):
        self.core.clear_layout()
