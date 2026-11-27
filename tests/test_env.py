"""Sanity tests for the v3 environment. Run:  python -m pytest -q tests   (or python tests/test_env.py)

Each test checks one property the paper relies on.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rootenv.core import EnvConfig, RootForagingCore, FORWARD, LEFT, STOP  # noqa: E402
from analysis.mvt import gain_curve, mvt_rate_optimum, mvt_discounted_optimum  # noqa: E402


def one_patch_env(**kw):
    cfg = EnvConfig(size=30, horizon=300, layout="classic", **kw)
    env = RootForagingCore(cfg)
    env.set_layout([(15, 15, 6, 0.8, 8.0)], start=(5, 15, 0))  # heading +x, toward the patch
    return env


def test_travel_costs_reward():
    """Growing through empty soil must LOSE reward (otherwise STOP is never useful)."""
    env = one_patch_env()
    env.reset(seed=0)
    _, r, *_ = env.step(FORWARD)
    assert env.patch_id[env.x, env.y] < 0
    assert r < 0, r


def test_patch_depletion_is_shared_and_matches_mvt_curve():
    """Gains inside one patch follow g(n) = G0 (1-lam)^n wherever in the patch the root grows."""
    env = one_patch_env()
    env.reset(seed=0)
    gains = []
    for _ in range(25):
        _, _, term, trunc, info = env.step(FORWARD)
        if info["patch"] == 0:
            gains.append(info["patch_gain"])
    pred = gain_curve(len(gains), 0.8, 8.0)
    assert len(gains) >= 5
    assert np.allclose(gains, pred, atol=1e-9), (gains[:5], pred[:5])
    # pool decreases by exactly the gains taken
    assert np.isclose(env.R[0], 8.0 - sum(gains))


def test_stop_ends_episode_and_costs_nothing():
    env = one_patch_env()
    env.reset(seed=0)
    _, r, term, trunc, _ = env.step(STOP)
    assert term and not trunc and r == 0.0


def test_no_self_overlap_and_invalid_move_free():
    """Root cannot grow into its own tissue or off the grid; a rejected move costs nothing."""
    cfg = EnvConfig(size=10, layout="classic")
    env = RootForagingCore(cfg)
    env.set_layout([(8, 8, 1, 0.8, 8.0)], start=(9, 0, 0))  # at the right edge, facing +x
    env.reset(seed=0)
    _, r, _, _, info = env.step(FORWARD)
    assert not info["valid"] and r == 0.0 and (env.x, env.y) == (9, 0)
    assert env.occupied.sum() == 1


def test_resource_mult_scales_pool():
    env = RootForagingCore(EnvConfig(layout="lattice", resource_mult=2.0))
    env.reset(seed=1)
    assert np.allclose(env.R0, 16.0)


def test_fixed_layout_is_used():
    """Regression test for the v2 evaluator bug: a forced layout must not be overwritten."""
    env = RootForagingCore(EnvConfig(layout="lattice"))
    lay = [(10, 10, 3, 0.9, 5.0), (40, 40, 5, 0.6, 9.0)]
    env.set_layout(lay)
    env.reset(seed=3)
    assert env.patches == lay
    assert env.patch_id[10, 10] == 0 and env.patch_id[40, 40] == 1


def test_no_position_in_observation_by_default():
    env = RootForagingCore(EnvConfig())
    o, _ = env.reset(seed=0)
    assert o.shape == (29,)
    env2 = RootForagingCore(EnvConfig(include_position=True))
    assert env2.reset(seed=0)[0].shape == (31,)


def test_mvt_predictions_move_in_expected_directions():
    """Classic MVT: longer travel -> longer stay; richer pool -> longer stay;
    a uniform growth cost does not change the rate-optimal stay."""
    n = [mvt_rate_optimum(t, 0.8, 8.0)["n_star"] for t in (4, 8, 16, 32)]
    assert n == sorted(n) and n[-1] > n[0], n
    assert mvt_rate_optimum(10, 0.8, 16.0)["n_star"] > mvt_rate_optimum(10, 0.8, 8.0)["n_star"]
    assert mvt_rate_optimum(10, 0.8, 8.0, c=0.0)["n_star"] == mvt_rate_optimum(10, 0.8, 8.0, c=0.3)["n_star"]
    d = mvt_discounted_optimum(10, 0.8, 8.0)
    assert d["n_star"] >= 1 and d["value"] > 0


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
