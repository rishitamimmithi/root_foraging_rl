"""Export trained weights + reference episodes for the browser simulator.

  python scripts/export_simulator.py      -> simulator/sim_data.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs import experiments as X  # noqa: E402
from rootenv.core import EnvConfig  # noqa: E402
from rootenv.extended import DIRS3, make_core  # noqa: E402
from rootenv.np_policy import NumpyDQNPolicy, NumpyPPOPolicy  # noqa: E402

# (key shown in the simulator, experiment, value, algorithm)
CONDS = [("lattice_gap4", "distance", 4, "ppo"), ("base", "distance", 8, "ppo"),
         ("lattice_gap12", "distance", 12, "ppo"), ("lattice_gap16", "distance", 16, "ppo"),
         ("growth_cost0.0", "cost", 0.0, "ppo"), ("growth_cost0.05", "cost", 0.05, "ppo"),
         ("growth_cost0.2", "cost", 0.2, "ppo"), ("growth_cost0.3", "cost", 0.3, "ppo"),
         ("resource_mult0.5", "resource", 0.5, "ppo"), ("resource_mult2.0", "resource", 2.0, "ppo"),
         ("gen_random", "gen_random", None, "ppo"), ("gen_fixed_pos", "gen_fixed_pos", None, "ppo"),
         # phase 2
         ("base_dqn", "base_dqn", None, "dqn"),
         ("regen_rate0.005", "regen", 0.005, "ppo"), ("regen_rate0.02", "regen", 0.02, "ppo"),
         ("branching_branch_cost0.05", "branching", 0.05, "ppo"),
         ("branching_branch_cost0.2", "branching", 0.2, "ppo"),
         ("soil3d_lattice_gap3", "soil3d", 3, "ppo"), ("soil3d_lattice_gap6", "soil3d", 6, "ppo")]


def policy(path, algo):
    return NumpyDQNPolicy(path) if algo == "dqn" else NumpyPPOPolicy(path)


def rounded(pol, w):
    """Use the rounded (exported) weights for the reference run, so JS and Python match exactly."""
    if isinstance(pol, NumpyDQNPolicy):
        pol.layers = [(np.array(l["W"]), np.array(l["b"])) for l in w["layers"]] + \
                     [(np.array(w["out"]["W"]), np.array(w["out"]["b"]))]
    else:
        pol.layers = [(np.array(l["W"]), np.array(l["b"])) for l in w["layers"]]
        pol.out = (np.array(w["out"]["W"]), np.array(w["out"]["b"]))
    return pol


def main():
    out = {"conditions": [], "reference": []}
    for key, exp, v, algo in CONDS:
        cfg = X.env_config(exp, v)
        models = {}
        for s in (0, 1, 2):
            p = f"runs/{X.run_name(exp, v, s)}/model.zip"
            if os.path.exists(p):
                models[str(s)] = policy(p, algo).to_json()
        if not models:
            print("skip (no models):", key)
            continue
        out["conditions"].append({"key": key, "exp": exp, "value": v, "algo": algo, "cfg": cfg, "models": models})
        pol = rounded(policy(f"runs/{X.run_name(exp, v, 0)}/model.zip", algo), models["0"])
        env = make_core(EnvConfig(**cfg))
        obs, _ = env.reset(seed=4242)
        if cfg.get("env_type") == "3d":
            hi = int(np.where((DIRS3 == env.h).all(1))[0][0])
            ui = int(np.where((DIRS3 == env.u).all(1))[0][0])
            start = [int(v) for v in env.pos] + [hi, ui]
        else:
            start = [env.x, env.y, env.h]
        ep = {"key": key, "patches": [list(map(float, p)) for p in env.patches], "start": start,
              "actions": [], "rewards": []}
        while True:
            a = pol(obs)
            obs, r, te, tr, _ = env.step(a)
            ep["actions"].append(a)
            ep["rewards"].append(round(r, 9))
            if te or tr:
                break
        out["reference"].append(ep)
    with open("simulator/sim_data.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote simulator/sim_data.json", os.path.getsize("simulator/sim_data.json") // 1024, "KB;",
          len(out["conditions"]), "conditions")


if __name__ == "__main__":
    main()
