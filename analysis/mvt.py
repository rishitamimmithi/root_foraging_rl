"""Marginal Value Theorem predictions for the root-foraging environment.

Gain inside a patch after n growth steps there:  g(n) = G0 * (1 - lam)^n  (~ exp(-lam n))
  G0  = alpha * (s0 - b)
  lam = alpha * (s0 - b) / R0          (R0 already multiplied by resource_mult)
Every growth step (inside or outside a patch) also gives  alpha*b - c.

Three predictions are provided:
  1. mvt_rate_optimum      -- classic Charnov MVT (maximise long-run rate). Note: a
     growth cost that is the same everywhere cancels out, so the classic optimum
     does NOT depend on c. That is itself a testable prediction.
  2. mvt_discounted_optimum -- what a reward-maximising agent with discount gamma,
     finite horizon and a STOP option should do (the fair target for PPO; follows
     the discount correction used by Wispinski et al., TMLR 2023).
  3. both evaluated on a travel time tau, which you can set from the nominal
     lattice gap or (better) from the agent's own observed mean travel steps.
"""
from __future__ import annotations

import numpy as np


def gain_curve(n_max, s0, R0, b=0.05, alpha=1.0):
    G0 = alpha * (s0 - b)
    lam = G0 / R0
    n = np.arange(n_max)
    # exact discrete depletion used by the environment: each step removes the gain
    # from the pool, so gain shrinks by a factor (1 - lam) per step (~exp(-lam n)).
    return G0 * (1.0 - lam) ** n  # gain on the (n+1)-th step inside the patch


def mvt_rate_optimum(tau, s0, R0, b=0.05, alpha=1.0, c=0.1, n_max=400):
    """Residence n* maximising (sum of gains + (alpha b - c)(n+tau)) / (n+tau)."""
    g = gain_curve(n_max, s0, R0, b, alpha)
    G = np.concatenate([[0.0], np.cumsum(g)])
    n = np.arange(n_max + 1)
    rate = (G + (alpha * b - c) * (n + tau)) / np.maximum(n + tau, 1)
    k = int(np.argmax(rate[1:]) + 1)
    return {"n_star": k, "rate": float(rate[k])}


def _sequence_rewards(n, tau, tau0, horizon, s0, R0, b, alpha, c):
    """Per-step reward of: travel tau0, then repeat (stay n, travel tau), fresh patches."""
    g = gain_curve(max(n, 1), s0, R0, b, alpha)
    base = alpha * b - c
    r = []
    r.extend([base] * tau0)
    while len(r) < horizon:
        r.extend((base + g[:n]).tolist())
        r.extend([base] * tau)
    return np.array(r[:horizon])


def mvt_discounted_optimum(tau, s0, R0, b=0.05, alpha=1.0, c=0.1, gamma=0.99,
                           horizon=300, tau0=None, n_max=150):
    """Best fixed residence n for a discounted, finite-horizon forager that may STOP
    at any time (it stops at the best prefix of the reward sequence)."""
    tau0 = tau if tau0 is None else tau0
    disc = gamma ** np.arange(horizon)
    best_n, best_v, values = 1, -np.inf, []
    for n in range(1, n_max + 1):
        r = _sequence_rewards(n, tau, tau0, horizon, s0, R0, b, alpha, c)
        cum = np.cumsum(r * disc)
        v = max(0.0, float(cum.max()))  # stopping at t=0 gives 0
        values.append(v)
        if v > best_v + 1e-12:
            best_n, best_v = n, v
    return {"n_star": best_n, "value": best_v, "values": np.array(values)}


def leave_threshold(n_star, s0, R0, b=0.05, alpha=1.0):
    """Patch gain at the optimal leaving step (what the marginal return should be)."""
    return float(gain_curve(n_star + 1, s0, R0, b, alpha)[n_star - 1])


def predictions_table(taus, s0=0.8, R0=8.0, b=0.05, alpha=1.0, costs=(0.1,),
                      gamma=0.99, horizon=300, resource_mults=(1.0,)):
    rows = []
    for m in resource_mults:
        for c in costs:
            for tau in taus:
                rate = mvt_rate_optimum(tau, s0, R0 * m, b, alpha, c)
                dsc = mvt_discounted_optimum(tau, s0, R0 * m, b, alpha, c, gamma, horizon)
                rows.append(dict(resource_mult=m, cost=c, tau=tau,
                                 n_star_rate=rate["n_star"], n_star_discounted=dsc["n_star"],
                                 discounted_value=dsc["value"]))
    import pandas as pd
    return pd.DataFrame(rows)
