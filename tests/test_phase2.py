"""Tests for the phase-2 environments (resupply, branching, 3D). Run: python tests/test_phase2.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analysis.mvt import gain_curve  # noqa: E402
from rootenv.core import EnvConfig, RootForagingCore, FORWARD, STOP  # noqa: E402
from rootenv.extended import (BRANCH_L, BRANCH_R, DIRS3, STOP3, UP3,  # noqa: E402
                              BranchingRootCore, Root3DCore, make_core)


def test_regen_refills_pool():
    env = RootForagingCore(EnvConfig(size=30, layout="classic", regen_rate=0.05))
    env.set_layout([(15, 15, 6, 0.8, 8.0)], start=(9, 15, 0))
    env.reset(seed=0)
    for _ in range(8):
        env.step(FORWARD)
    low = env.R[0]
    assert low < 8.0
    env.set_layout([(15, 15, 6, 0.8, 8.0)], start=(9, 15, 4))  # facing away
    for _ in range(20):
        env.step(FORWARD)
    assert env.R[0] > low, (low, env.R[0])
    assert env.R[0] <= 8.0 + 1e-9


def test_regen_zero_is_phase1():
    a = RootForagingCore(EnvConfig())
    b = RootForagingCore(EnvConfig(regen_rate=0.0))
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    for act in [0, 0, 1, 0, 2, 0, 0, 0]:
        ra = a.step(act)
        rb = b.step(act)
        assert np.allclose(ra[0], rb[0]) and ra[1] == rb[1]


def test_branching_creates_tip_and_charges_cost():
    cfg = EnvConfig(size=30, layout="classic", env_type="branching", branch_cost=0.2, max_tips=3)
    env = BranchingRootCore(cfg)
    env.set_layout([(20, 20, 3, 0.8, 8.0)], start=(5, 5, 0))
    env.reset(seed=0)
    _, r, term, trunc, info = env.step(BRANCH_L)
    assert info["event"] == "branch" and len(env.tips) == 2
    assert np.isclose(r, cfg.background - cfg.growth_cost - cfg.branch_cost)
    assert env.tips[1]["h"] == 2 and (env.tips[1]["x"], env.tips[1]["y"]) == (5, 6)
    assert env.active == 1  # round robin: the new tip acts next


def test_branching_cap_and_all_stop_terminates():
    cfg = EnvConfig(size=30, layout="classic", env_type="branching", max_tips=2)
    env = BranchingRootCore(cfg)
    env.set_layout([(20, 20, 3, 0.8, 8.0)], start=(10, 10, 0))
    env.reset(seed=0)
    env.step(BRANCH_L)                       # 2 tips (cap reached)
    _, r, *_ , info = env.step(BRANCH_R)     # refused: cap
    assert info["event"] == "" and r == 0.0 and len(env.tips) == 2
    _, _, term, _, _ = env.step(STOP)
    assert not term
    _, _, term, _, _ = env.step(STOP)
    assert term


def test_branching_obs_shape():
    env = make_core(EnvConfig(env_type="branching"))
    o, _ = env.reset(seed=1)
    assert o.shape == (31,) and env.n_actions == 6


def test_3d_gain_curve_matches_mvt():
    cfg = EnvConfig(env_type="3d", size=24, horizon=200)
    env = Root3DCore(cfg)
    env.set_layout([(12, 12, 12, 5, 0.8, 8.0)], start=(2, 12, 12, 0, 4))  # heading +x, up +z
    env.reset(seed=0)
    gains = []
    for _ in range(19):
        _, _, _, _, info = env.step(FORWARD)
        if info["patch"] == 0:
            gains.append(info["patch_gain"])
    assert len(gains) >= 5
    assert np.allclose(gains, gain_curve(len(gains), 0.8, 8.0), atol=1e-9)


def test_3d_frame_stays_orthonormal_and_no_overlap():
    env = Root3DCore(EnvConfig(env_type="3d", size=20, lattice_radius=2, lattice_gap=5))
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(200):
        if env.done:
            break
        env.step(int(rng.integers(5)))
        assert abs(env.h @ env.u) == 0 and abs(env.h).sum() == 1 and abs(env.u).sum() == 1
    assert len(env.path) == len(set(env.path)) == env.occupied.sum()


def test_3d_up_turn():
    env = Root3DCore(EnvConfig(env_type="3d", size=20))
    env.set_layout([(15, 15, 15, 2, 0.8, 8.0)], start=(5, 5, 5, 0, 4))
    env.reset(seed=0)
    env.step(UP3)
    assert tuple(env.h) == (0, 0, 1) and tuple(env.u) == (-1, 0, 0) and tuple(env.pos) == (5, 5, 6)
    _, r, term, _, _ = env.step(STOP3)
    assert term and r == 0.0


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
