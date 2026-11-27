"""Hand-written baseline policies. All of them see ONLY the agent's observation
(no global map), so comparisons with PPO are information-matched.

Observation indices (see core.observe):
  o[0] tip conc, o[1+j] neighbour conc in egocentric dir j (j=0 ahead, 1 ahead-left,
  7 ahead-right), o[9+j] ray max, o[17+j] blocked flag, o[27] last uptake.
"""
from __future__ import annotations

import numpy as np

from .core import FORWARD, LEFT, RIGHT, STOP

# egocentric neighbour index for each growth action
ACT_DIR = {FORWARD: 0, LEFT: 1, RIGHT: 7}


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0, allow_stop=True):
        self.rng = np.random.default_rng(seed)
        self.n = 4 if allow_stop else 3

    def reset(self):
        pass

    def __call__(self, obs):
        return int(self.rng.integers(self.n))


def _free_moves(obs):
    return [a for a, j in ACT_DIR.items() if obs[17 + j] < 0.5]


class GreedyGradientPolicy:
    """Always grow toward the richest neighbouring cell; never stops voluntarily."""
    name = "gradient"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def __call__(self, obs):
        free = _free_moves(obs)
        if not free:
            return LEFT  # reorient
        near = {a: obs[1 + ACT_DIR[a]] for a in free}
        best = max(near.values())
        if best > obs[0] + 1e-9 or best > min(near.values()) + 1e-9:
            cands = [a for a in free if near[a] >= best - 1e-9]
        else:
            # flat neighbourhood: follow the longest-range cue
            ray = {a: obs[9 + ACT_DIR[a]] for a in free}
            rb = max(ray.values())
            cands = [a for a in free if ray[a] >= rb - 1e-9]
        if FORWARD in cands:
            return FORWARD
        return int(self.rng.choice(cands))


class LocalMVTPolicy:
    """Information-matched marginal-value rule.

    EXPLOIT mode: stay on the richest neighbouring patch cell.
    Leave when the patch gain obtained on the last step drops below `theta`
    (theta plays the role of the long-run average gain rate in the MVT).
    TRAVEL mode: grow straight (steering toward rays that show a patch richer than
    the one just left) until the tip enters a cell richer than the departure level.
    STOP when travelling and less than `stop_frac` of the episode remains.
    Tune theta with scripts/tune_mvt_baseline.py on TRAINING layouts only.
    """
    name = "local_mvt"

    def __init__(self, theta=0.2, background=0.05, uptake_rate=1.0,
                 stop_frac=0.0, eps=0.02, seed=0):
        self.theta = theta
        self.b = background
        self.alpha = uptake_rate
        self.stop_frac = stop_frac
        self.eps = eps
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.mode = "travel"
        self.leave_level = self.b

    def __call__(self, obs):
        free = _free_moves(obs)
        tip = obs[0]
        gain_last = obs[27] - self.alpha * self.b  # patch gain on previous step
        in_patch = tip > self.b + 1e-9

        if self.mode == "exploit":
            if (not in_patch) or gain_last < self.theta:
                self.mode = "travel"
                self.leave_level = max(tip, self.b)
        elif in_patch and tip > self.leave_level + self.eps:
            self.mode = "exploit"

        if self.mode == "travel" and obs[28] < self.stop_frac:
            return STOP
        if not free:
            return LEFT

        if self.mode == "exploit":
            near = {a: obs[1 + ACT_DIR[a]] for a in free}
            best = max(near.values())
            if best > self.b + 1e-9:
                cands = [a for a in free if near[a] >= best - 1e-9]
                return FORWARD if FORWARD in cands else int(self.rng.choice(cands))
            # at the patch edge: turn back toward the patch if possible
            return LEFT if LEFT in free else (RIGHT if RIGHT in free else FORWARD)

        # travel: head for anything richer than what we just left
        target = self.leave_level + self.eps
        near = {a: obs[1 + ACT_DIR[a]] for a in free}
        good_near = [a for a in free if near[a] > target]
        if good_near:
            return FORWARD if FORWARD in good_near else good_near[0]
        ray = {a: obs[9 + ACT_DIR[a]] for a in free}
        good_ray = [a for a in free if ray[a] > target]
        if good_ray:
            best = max(ray[a] for a in good_ray)
            cands = [a for a in good_ray if ray[a] >= best - 1e-9]
            return FORWARD if FORWARD in cands else cands[0]
        # nothing visible: keep going straight (avoid re-crossing our own path)
        return FORWARD if FORWARD in free else free[0]
