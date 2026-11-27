"""Phase-2 environments: branching roots and 3D soil.

Both reuse the v3 patch model unchanged (shared finite pools, exponential gain curve
g(n) = alpha (s0-b) (1-lambda)^n, growth cost per step, optional resupply), so the
MVT analysis of phase 1 applies to them directly.

BranchingRootCore  (env_type="branching")
  Several root tips share one carbon budget (the episode horizon counts decisions,
  not tips). Each step the policy controls ONE tip; tips take turns (round robin).
  Actions: 0 forward, 1 left, 2 right (as v3), 3 STOP this tip (it stops growing),
           4 BRANCH left, 5 BRANCH right: a lateral root emerges at the tip,
             90 degrees to the side, grows one cell and becomes a new tip.
             Costs growth_cost + branch_cost. Allowed while live tips < max_tips.
  The episode ends when no tip is alive, or at the horizon.
  Observation = v3 egocentric observation of the acting tip
              + [live tips / max_tips, 1 if a branch is allowed].
  Question it answers: does the learned policy put its laterals inside nutrient
  patches (root proliferation; Drew 1975, Hodge 2004)?

Root3DCore  (env_type="3d")
  A size^3 soil volume with spherical patches on a jittered 3D lattice. The tip has a
  heading h and an "up" vector u (both axis-aligned unit vectors, u perpendicular to h).
  Actions: 0 forward, 1 turn left, 2 turn right, 3 turn up, 4 turn down (turn 90 deg,
           then grow one cell), 5 STOP.
  Observation (egocentric, 27 values):
    [0]      concentration at the tip
    [1:7]    concentration of the 6 neighbours: ahead, left, right, up, down, behind
    [7:13]   max concentration along those 6 rays (range ray_length)
    [13:19]  1 if that neighbour is blocked (own root or soil edge)
    [19:22]  heading h (x, y, z)   [22:25] up vector u   (orientation / gravity cue)
    [25]     uptake on the previous step   [26] fraction of the episode remaining
  Question it answers: is the early leaving seen in 2D caused by self-avoidance
  (a root coiling in a 2D disc blocks itself; a 3D sphere leaves far more room)?
"""
from __future__ import annotations

import numpy as np

from .core import HEADINGS, EnvConfig, RootForagingCore

FORWARD, LEFT, RIGHT, STOP = 0, 1, 2, 3
BRANCH_L, BRANCH_R = 4, 5


def make_core(cfg: EnvConfig):
    """The right environment for cfg.env_type."""
    t = getattr(cfg, "env_type", "single")
    if t == "single":
        return RootForagingCore(cfg)
    if t == "branching":
        return BranchingRootCore(cfg)
    if t == "3d":
        return Root3DCore(cfg)
    raise ValueError(f"unknown env_type {t}")


# ======================================================================== branching
class BranchingRootCore(RootForagingCore):
    n_actions = 6
    STOP_ACTIONS = (STOP,)

    def __init__(self, config: EnvConfig | None = None):
        super().__init__(config)
        self.obs_dim = 29 + 2 + (2 if self.cfg.include_position else 0)

    def reset(self, seed=None):
        self._ready = False
        super().reset(seed)
        self._ready = True
        # tip records: position, heading, alive, last uptake, parent, path (for RSML)
        self.tips = [dict(x=self.x, y=self.y, h=self.h, alive=True, last=0.0,
                          parent=-1, path=[(self.x, self.y)], born=0)]
        self.active = 0
        self.branches = []  # (t, x, y, patch at branch point, parent tip, new tip)
        return self._obs_for(0), self._binfo(0, True, 0.0, 0.0, 0.0, -1, "start")

    def n_alive(self):
        return sum(t["alive"] for t in self.tips)

    def _load(self, i):
        tp = self.tips[i]
        self.x, self.y, self.h, self.last_uptake = tp["x"], tp["y"], tp["h"], tp["last"]

    def _obs_for(self, i):
        self._load(i)
        base = super().observe()  # v3 fills [0:29] (+ x, y at [29:31] if include_position)
        core = base[:29]
        pos = base[29:31] if self.cfg.include_position else np.zeros(0, dtype=np.float32)
        extra = np.array([self.n_alive() / self.cfg.max_tips,
                          1.0 if self.n_alive() < self.cfg.max_tips else 0.0], dtype=np.float32)
        return np.concatenate([core, extra, pos]).astype(np.float32)

    def observe(self):
        if not getattr(self, "_ready", False):
            return np.zeros(self.obs_dim, dtype=np.float32)
        return self._obs_for(self.active)

    def _grow_into(self, tp, nx, ny):
        """Grow tip tp into (nx, ny). Returns uptake, gain, patch id."""
        c = self.cfg
        tp["x"], tp["y"] = nx, ny
        tp["path"].append((nx, ny))
        self.occupied[nx, ny] = True
        k = int(self.patch_id[nx, ny])
        if k >= 0:
            s = self.strength(k)
            uptake = c.uptake_rate * s
            gain = c.uptake_rate * (s - c.background)
            self.R[k] = max(self.R[k] - gain, 0.0)
        else:
            uptake, gain = c.uptake_rate * c.background, 0.0
        self.n_growth += 1
        return uptake, gain, k

    def step(self, action):
        assert not self.done, "call reset()"
        c = self.cfg
        self.t += 1
        i = self.active
        tp = self.tips[i]
        uptake = cost = gain = 0.0
        valid, patch, event = False, int(self.patch_id[tp["x"], tp["y"]]), ""
        acted_tip = i
        if action == STOP:
            tp["alive"] = False
            valid, event = True, "stop"
        elif action in (BRANCH_L, BRANCH_R):
            if self.n_alive() < c.max_tips:
                hd = (tp["h"] + (2 if action == BRANCH_L else -2)) % 8
                dx, dy = HEADINGS[hd]
                nx, ny = tp["x"] + dx, tp["y"] + dy
                if not self._blocked(nx, ny):
                    bpatch = int(self.patch_id[tp["x"], tp["y"]])
                    new = dict(x=tp["x"], y=tp["y"], h=hd, alive=True, last=0.0, parent=i,
                               path=[(tp["x"], tp["y"])], born=self.t)
                    self.tips.append(new)
                    uptake, gain, patch = self._grow_into(new, nx, ny)
                    new["last"] = uptake
                    cost = c.growth_cost + c.branch_cost
                    valid, event = True, "branch"
                    acted_tip = len(self.tips) - 1
                    self.branches.append((self.t, tp["x"], tp["y"], bpatch, i, acted_tip))
        else:
            if action == LEFT:
                tp["h"] = (tp["h"] + 1) % 8
            elif action == RIGHT:
                tp["h"] = (tp["h"] - 1) % 8
            dx, dy = HEADINGS[tp["h"]]
            nx, ny = tp["x"] + dx, tp["y"] + dy
            if not self._blocked(nx, ny):
                uptake, gain, patch = self._grow_into(tp, nx, ny)
                cost = c.growth_cost
                valid, event = True, "grow"
                tp["last"] = uptake
        if c.regen_rate > 0:
            self.R += c.regen_rate * (self.R0 - self.R)
        reward = uptake - cost
        self.total_uptake += uptake
        self.total_cost += cost
        terminated = self.n_alive() == 0
        truncated = self.t >= c.horizon and not terminated
        self.done = terminated or truncated
        # next tip's turn
        if not terminated:
            n = len(self.tips)
            for k in range(1, n + 1):
                j = (i + k) % n
                if self.tips[j]["alive"]:
                    self.active = j
                    break
        info = self._binfo(acted_tip, valid, uptake, cost, gain, patch, event)
        info["action"] = int(action)
        obs = self._obs_for(self.active) if not terminated else np.zeros(self.obs_dim, np.float32)
        return obs, float(reward), terminated, truncated, info

    def _binfo(self, tip, valid, uptake, cost, gain, patch, event):
        tp = self.tips[tip]
        return {"t": self.t, "x": tp["x"], "y": tp["y"], "valid": bool(valid),
                "uptake": float(uptake), "cost": float(cost), "patch_gain": float(gain),
                "patch": int(patch), "tip": int(tip), "event": event,
                "grew": event in ("grow", "branch"), "n_tips": self.n_alive()}


# =============================================================================== 3D
DIRS3 = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], dtype=int)
UP3, DOWN3, STOP3 = 3, 4, 5


class Root3DCore:
    n_actions = 6
    STOP_ACTIONS = (STOP3,)

    def __init__(self, config: EnvConfig | None = None):
        self.cfg = config or EnvConfig(env_type="3d", size=26, lattice_radius=3, lattice_gap=6)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.obs_dim = 27
        self._fixed_layout = None
        self._fixed_start = None

    def set_layout(self, patches, start=None):
        self._fixed_layout = [tuple(p) for p in patches]
        self._fixed_start = start

    def clear_layout(self):
        self._fixed_layout = None
        self._fixed_start = None

    def _generate_layout(self):
        c = self.cfg
        if self._fixed_layout is not None:
            return list(self._fixed_layout)
        if c.layout != "lattice":
            raise ValueError("3D soil supports the lattice layout")
        r, gap = c.lattice_radius, c.lattice_gap
        spacing = 2 * r + 1 + gap
        off = self.rng.integers(0, spacing, size=3) if c.lattice_jitter else np.array([r, r, r])
        axes = [np.arange(off[d] - spacing, c.size + spacing, spacing) for d in range(3)]
        out = []
        for x in axes[0]:
            for y in axes[1]:
                for z in axes[2]:
                    if 0 <= x < c.size and 0 <= y < c.size and 0 <= z < c.size:
                        out.append((int(x), int(y), int(z), r, c.lattice_strength, c.lattice_resource))
        return out

    def _build_maps(self, patches):
        c = self.cfg
        n = c.size
        self.patch_id = -np.ones((n, n, n), dtype=int)
        xx, yy, zz = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
        for k, (cx, cy, cz, r, _, _) in enumerate(patches):
            inside = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2 <= r * r
            self.patch_id[inside & (self.patch_id < 0)] = k
        self.s0 = np.array([p[4] for p in patches], dtype=float)
        self.R0 = np.array([p[5] for p in patches], dtype=float) * c.resource_mult
        self.R = self.R0.copy()
        self.patches = patches

    def strength(self, k):
        b = self.cfg.background
        if self.R0[k] <= 0:
            return b
        return b + (self.s0[k] - b) * max(self.R[k], 0.0) / self.R0[k]

    def concentration(self, p):
        n = self.cfg.size
        if not all(0 <= v < n for v in p):
            return 0.0
        k = self.patch_id[p[0], p[1], p[2]]
        return self.cfg.background if k < 0 else self.strength(k)

    def _blocked(self, p):
        n = self.cfg.size
        return not all(0 <= v < n for v in p) or self.occupied[p[0], p[1], p[2]]

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self._build_maps(self._generate_layout())
        self.occupied = np.zeros((c.size,) * 3, dtype=bool)
        if self._fixed_start is not None:
            pos = np.array(self._fixed_start[:3], dtype=int)
            hi, ui = self._fixed_start[3], self._fixed_start[4]
        else:
            for _ in range(10000):
                pos = self.rng.integers(2, c.size - 2, size=3)
                if self.patch_id[pos[0], pos[1], pos[2]] < 0:
                    break
            hi = int(self.rng.integers(6))
            perp = [j for j in range(6) if abs(DIRS3[j] @ DIRS3[hi]) == 0]
            ui = int(perp[self.rng.integers(len(perp))])
        self.pos = np.array(pos, dtype=int)
        self.h = DIRS3[hi].copy()
        self.u = DIRS3[ui].copy()
        self.occupied[tuple(self.pos)] = True
        self.path = [tuple(int(v) for v in self.pos)]
        self.t = 0
        self.last_uptake = self.total_uptake = self.total_cost = 0.0
        self.n_growth = 0
        self.done = False
        return self.observe(), self._info(True, 0.0, 0.0, 0.0, -1, False)

    def _ego(self):
        left = np.cross(self.u, self.h)
        return [self.h, left, -left, self.u, -self.u, -self.h]  # ahead, left, right, up, down, behind

    def step(self, action):
        assert not self.done, "call reset()"
        c = self.cfg
        self.t += 1
        uptake = cost = gain = 0.0
        valid, grew, terminated = False, False, False
        patch = int(self.patch_id[tuple(self.pos)])
        if action == STOP3:
            terminated, valid = True, True
        else:
            left = np.cross(self.u, self.h)
            if action == LEFT:
                self.h = left
            elif action == RIGHT:
                self.h = -left
            elif action == UP3:
                self.h, self.u = self.u.copy(), -self.h
            elif action == DOWN3:
                self.h, self.u = -self.u, self.h.copy()
            nxt = self.pos + self.h
            if not self._blocked(nxt):
                valid = grew = True
                self.pos = nxt
                self.occupied[tuple(nxt)] = True
                self.path.append(tuple(int(v) for v in nxt))
                cost = c.growth_cost
                k = int(self.patch_id[tuple(nxt)])
                patch = k
                if k >= 0:
                    s = self.strength(k)
                    uptake = c.uptake_rate * s
                    gain = c.uptake_rate * (s - c.background)
                    self.R[k] = max(self.R[k] - gain, 0.0)
                else:
                    uptake = c.uptake_rate * c.background
                self.n_growth += 1
        if c.regen_rate > 0:
            self.R += c.regen_rate * (self.R0 - self.R)
        reward = uptake - cost
        self.last_uptake = uptake
        self.total_uptake += uptake
        self.total_cost += cost
        truncated = self.t >= c.horizon and not terminated
        self.done = terminated or truncated
        info = self._info(valid, uptake, cost, gain, patch, grew)
        info["action"] = int(action)
        return self.observe(), float(reward), terminated, truncated, info

    def _info(self, valid, uptake, cost, gain, patch, grew):
        return {"t": self.t, "x": int(self.pos[0]), "y": int(self.pos[1]), "z": int(self.pos[2]),
                "valid": bool(valid), "uptake": float(uptake), "cost": float(cost),
                "patch_gain": float(gain), "patch": int(patch), "grew": bool(grew)}

    def observe(self):
        c = self.cfg
        o = np.zeros(self.obs_dim, dtype=np.float32)
        o[0] = self.concentration(self.pos)
        for j, d in enumerate(self._ego()):
            nb = self.pos + d
            o[1 + j] = self.concentration(nb)
            o[13 + j] = 1.0 if self._blocked(nb) else 0.0
            best = 0.0
            for L in range(1, c.ray_length + 1):
                best = max(best, self.concentration(self.pos + d * L))
            o[7 + j] = best
        o[19:22] = self.h
        o[22:25] = self.u
        o[25] = self.last_uptake
        o[26] = 1.0 - self.t / c.horizon
        return o
