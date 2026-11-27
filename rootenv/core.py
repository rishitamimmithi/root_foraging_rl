"""
Root-foraging environment, version 3 (pure NumPy core, no Gymnasium dependency).

Model summary
-------------
* 2D grid. A single root tip grows one cell per step in one of 8 headings.
* Roots forage by GROWING: uptake happens only when the tip grows into a new cell,
  and every growth step costs `growth_cost`. Sitting still is impossible
  (turning into a blocked cell changes heading but yields nothing).
* The root cannot grow into its own tissue (self-avoidance) or off the grid.
* Nutrient patches are flat discs. Each patch k has a shared finite pool R_k.
  Its strength is  s_k = b + (s0_k - b) * R_k / R0_k   (b = background).
  Growing into a cell of patch k gives uptake  alpha * s_k  and removes
  alpha * (s_k - b) from R_k, so the patch gain decays exponentially with the
  number of growth steps spent inside it:  g(n) = alpha (s0-b) exp(-lambda n),
  lambda = alpha (s0 - b) / R0.   This gives a textbook MVT gain function.
* Reward per step = uptake - cost.  With the default numbers,
  alpha * b < growth_cost, so growing through empty soil LOSES reward:
  travelling between patches is genuinely costly, and STOP can be optimal.
* Action 3 (STOP) ends the episode (the root stops investing in growth).

Changes vs. the previous project (v2)
-------------------------------------
* Cost now actually trades off against uptake (v2 agent never used STOP).
* No absolute x/y in observations by default (v2 memorised the layout).
* Egocentric sensing (relative to heading) so policies can transfer across layouts.
* Layout generation is done in one place (fixes the v2 evaluator bug where the
  default map reset patch coordinates).
* Self-avoidance and rejected invalid moves (no boundary exploit).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np

# 8 headings, counter-clockwise, index k <-> angle k*45 degrees. (dx, dy)
HEADINGS = np.array(
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=int
)
FORWARD, LEFT, RIGHT, STOP = 0, 1, 2, 3
N_ACTIONS = 4


@dataclass
class EnvConfig:
    size: int = 60                 # grid is size x size
    horizon: int = 300             # max steps per episode
    background: float = 0.05       # b: nutrient level of empty soil
    uptake_rate: float = 1.0       # alpha
    growth_cost: float = 0.10      # c: cost of one growth step
    resource_mult: float = 1.0     # multiplies every patch pool R0
    layout: str = "lattice"        # "classic" | "lattice" | "random"

    # lattice layout: identical patches on a square lattice, edge-to-edge gap
    lattice_gap: int = 8
    lattice_radius: int = 4
    lattice_strength: float = 0.8
    lattice_resource: float = 8.0
    lattice_jitter: bool = True    # random offset of the lattice each episode

    # random layout: n patches with random centre / radius / strength
    n_patches: int = 4
    rand_radius: tuple = (3, 6)
    rand_strength: tuple = (0.5, 1.0)
    rand_resource: tuple = (5.0, 11.0)
    rand_min_gap: int = 3

    # sensing
    ray_length: int = 6            # how far the tip can "smell" along 8 rays
    include_position: bool = False # add absolute (x, y) to observation (ablation only)

    # Phase 2: nutrient resupply. Each step every patch pool relaxes back toward R0:
    #   R_k += regen_rate * (R0_k - R_k)
    # a first-order stand-in for diffusion refilling the depletion zone around roots
    # (Nye & Tinker 1977; Barber 1995). 0 = no resupply (all phase-1 experiments).
    regen_rate: float = 0.0

    # Phase 2: which environment ("single" = v3 single tip, "branching", "3d")
    env_type: str = "single"
    max_tips: int = 6              # branching: most live tips at once
    branch_cost: float = 0.2       # branching: extra cost of starting a lateral root

    seed: int | None = None

    def to_dict(self):
        return asdict(self)


# The original 3-patch layout from the earlier project, rescaled onto the grid.
CLASSIC_PATCHES = [
    # (cx, cy, radius, strength, resource) for a 50x50 grid
    (15, 15, 8, 0.8, 8.0),
    (35, 20, 6, 1.0, 10.0),
    (25, 40, 7, 0.7, 7.0),
]


class RootForagingCore:
    """Gym-free core. Use rootenv.gym_env.RootForagingEnv for training."""

    def __init__(self, config: EnvConfig | None = None):
        self.cfg = config or EnvConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.obs_dim = 9 + 8 + 8 + 2 + 1 + 1 + (2 if self.cfg.include_position else 0)
        self._fixed_layout = None  # set via set_layout() for held-out evaluation
        self._fixed_start = None

    # ------------------------------------------------------------------ layouts
    def set_layout(self, patches, start=None):
        """Force a specific layout: list of (cx, cy, r, s0, R0). R0 is BEFORE resource_mult."""
        self._fixed_layout = [tuple(p) for p in patches]
        self._fixed_start = start

    def clear_layout(self):
        self._fixed_layout = None
        self._fixed_start = None

    def _generate_layout(self):
        c = self.cfg
        if self._fixed_layout is not None:
            return list(self._fixed_layout)
        if c.layout == "classic":
            return list(CLASSIC_PATCHES)
        if c.layout == "lattice":
            r, gap = c.lattice_radius, c.lattice_gap
            spacing = 2 * r + 1 + gap
            off = self.rng.integers(0, spacing, size=2) if c.lattice_jitter else np.array([r, r])
            patches = []
            xs = np.arange(off[0] - spacing, c.size + spacing, spacing)
            ys = np.arange(off[1] - spacing, c.size + spacing, spacing)
            for x in xs:
                for y in ys:
                    # keep patches whose centre is on the grid
                    if 0 <= x < c.size and 0 <= y < c.size:
                        patches.append((int(x), int(y), r, c.lattice_strength, c.lattice_resource))
            return patches
        if c.layout == "random":
            return self.random_layout(self.rng)
        raise ValueError(f"unknown layout {c.layout}")

    def random_layout(self, rng):
        """Non-overlapping random patches (also used to build held-out test layouts)."""
        c = self.cfg
        patches = []
        tries = 0
        while len(patches) < c.n_patches and tries < 5000:
            tries += 1
            r = int(rng.integers(c.rand_radius[0], c.rand_radius[1] + 1))
            x = int(rng.integers(r, c.size - r))
            y = int(rng.integers(r, c.size - r))
            ok = all(
                np.hypot(x - px, y - py) >= r + pr + c.rand_min_gap
                for px, py, pr, _, _ in patches
            )
            if ok:
                s = float(rng.uniform(*c.rand_strength))
                R = float(rng.uniform(*c.rand_resource))
                patches.append((x, y, r, s, R))
        return patches

    def _build_maps(self, patches):
        c = self.cfg
        n = c.size
        self.patch_id = -np.ones((n, n), dtype=int)  # which patch each cell belongs to
        xx, yy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        for k, (cx, cy, r, _, _) in enumerate(patches):
            inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
            self.patch_id[inside & (self.patch_id < 0)] = k
        self.s0 = np.array([p[3] for p in patches], dtype=float)
        self.R0 = np.array([p[4] for p in patches], dtype=float) * c.resource_mult
        self.R = self.R0.copy()
        self.patches = patches

    # ------------------------------------------------------------- dynamics
    def strength(self, k):
        b = self.cfg.background
        if self.R0[k] <= 0:
            return b
        return b + (self.s0[k] - b) * max(self.R[k], 0.0) / self.R0[k]

    def concentration(self, x, y):
        n = self.cfg.size
        if not (0 <= x < n and 0 <= y < n):
            return 0.0
        k = self.patch_id[x, y]
        return self.cfg.background if k < 0 else self.strength(k)

    def _blocked(self, x, y):
        n = self.cfg.size
        return not (0 <= x < n and 0 <= y < n) or self.occupied[x, y]

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self._build_maps(self._generate_layout())
        self.occupied = np.zeros((c.size, c.size), dtype=bool)
        if self._fixed_start is not None:
            x, y = self._fixed_start[:2]
            h = self._fixed_start[2] if len(self._fixed_start) > 2 else int(self.rng.integers(8))
        else:
            # start in empty soil, at least 2 cells from the edge
            for _ in range(10000):
                x, y = (int(v) for v in self.rng.integers(2, c.size - 2, size=2))
                if self.patch_id[x, y] < 0:
                    break
            h = int(self.rng.integers(8))
        self.x, self.y, self.h = int(x), int(y), int(h)
        self.occupied[self.x, self.y] = True
        self.t = 0
        self.last_uptake = 0.0
        self.total_uptake = 0.0
        self.total_cost = 0.0
        self.n_growth = 0
        self.done = False
        return self.observe(), self._info(valid=True, uptake=0.0, cost=0.0, gain=0.0, patch=-1)

    def step(self, action):
        assert not self.done, "call reset()"
        c = self.cfg
        self.t += 1
        uptake = cost = gain = 0.0
        valid = False
        entered = -1
        terminated = False
        if action == STOP:
            terminated = True
            valid = True
        else:
            if action == LEFT:
                self.h = (self.h + 1) % 8
            elif action == RIGHT:
                self.h = (self.h - 1) % 8
            dx, dy = HEADINGS[self.h]
            nx, ny = self.x + dx, self.y + dy
            if not self._blocked(nx, ny):
                valid = True
                self.x, self.y = nx, ny
                self.occupied[nx, ny] = True
                cost = c.growth_cost
                k = self.patch_id[nx, ny]
                entered = int(k)
                if k >= 0:
                    s = self.strength(k)
                    uptake = c.uptake_rate * s
                    gain = c.uptake_rate * (s - c.background)
                    self.R[k] = max(self.R[k] - gain, 0.0)
                else:
                    uptake = c.uptake_rate * c.background
                self.n_growth += 1
            # invalid move: heading may have turned, nothing grows, no cost
        if c.regen_rate > 0:
            self.R += c.regen_rate * (self.R0 - self.R)
        reward = uptake - cost
        self.last_uptake = uptake
        self.total_uptake += uptake
        self.total_cost += cost
        truncated = self.t >= c.horizon and not terminated
        self.done = terminated or truncated
        info = self._info(valid, uptake, cost, gain, entered if valid else int(self.patch_id[self.x, self.y]))
        info["action"] = int(action)
        return self.observe(), float(reward), terminated, truncated, info

    def _info(self, valid, uptake, cost, gain, patch):
        return {
            "t": self.t, "x": self.x, "y": self.y, "valid": bool(valid),
            "uptake": float(uptake), "cost": float(cost), "patch_gain": float(gain),
            "patch": int(patch),
        }

    # ---------------------------------------------------------- observation
    def observe(self):
        """Egocentric observation (rotated with the root's heading).

        [0:9]   concentration at the tip cell and its 8 neighbours, ordered
                relative to heading (index 1 = straight ahead, 2 = ahead-left, ...)
        [9:17]  max concentration along each of the 8 egocentric rays (range ray_length)
        [17:25] 1 if that neighbour is blocked (own root or grid edge)
        [25:27] heading as (cos, sin)  -- the only allocentric cue (a gravity-like sense)
        [27]    uptake obtained on the previous step
        [28]    fraction of the episode remaining
        [29:31] (optional) absolute x, y normalised
        """
        c = self.cfg
        o = np.zeros(self.obs_dim, dtype=np.float32)
        o[0] = self.concentration(self.x, self.y)
        for j in range(8):
            d = HEADINGS[(self.h + j) % 8]
            nx, ny = self.x + d[0], self.y + d[1]
            o[1 + j] = self.concentration(nx, ny)
            o[17 + j] = 1.0 if self._blocked(nx, ny) else 0.0
            best = 0.0
            for L in range(1, c.ray_length + 1):
                best = max(best, self.concentration(self.x + d[0] * L, self.y + d[1] * L))
            o[9 + j] = best
        ang = self.h * np.pi / 4
        o[25], o[26] = np.cos(ang), np.sin(ang)
        o[27] = self.last_uptake
        o[28] = 1.0 - self.t / c.horizon
        if c.include_position:
            o[29] = self.x / (c.size - 1)
            o[30] = self.y / (c.size - 1)
        return o

    # ------------------------------------------------------------- helpers
    def decay_rate(self, k):
        """lambda for patch k: patch gain falls as exp(-lambda * steps inside)."""
        c = self.cfg
        return c.uptake_rate * (self.s0[k] - c.background) / self.R0[k]
