"""Export trained PPO weights + reference episodes for the browser simulator.

  python scripts/export_simulator.py      -> simulator/sim_data.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs import experiments as X  # noqa: E402
from rootenv.core import EnvConfig, RootForagingCore  # noqa: E402
from rootenv.np_policy import NumpyPPOPolicy  # noqa: E402

CONDS = [("distance", 4), ("distance", 8), ("distance", 12), ("distance", 16),
         ("cost", 0.0), ("cost", 0.05), ("cost", 0.2), ("cost", 0.3),
         ("resource", 0.5), ("resource", 2.0),
         ("gen_random", None), ("gen_fixed_pos", None)]


def main():
    out = {"conditions": [], "reference": []}
    seen = set()
    for exp, v in CONDS:
        ck = X.condition_key(exp, v)
        if ck in seen:
            continue
        seen.add(ck)
        cfg = X.env_config(exp, v)
        models = {}
        for s in X.SEEDS:
            p = f"runs/{X.run_name(exp, v, s)}/model.zip"
            if os.path.exists(p):
                models[str(s)] = NumpyPPOPolicy(p).to_json()
        out["conditions"].append({"key": ck, "exp": exp, "value": v, "cfg": cfg, "models": models})
        # reference episode (seed-0 model, rounded weights) for JS parity tests
        pol = NumpyPPOPolicy(f"runs/{X.run_name(exp, v, 0)}/model.zip")
        import numpy as np
        pol.layers = [(np.array(l["W"]), np.array(l["b"])) for l in models["0"]["layers"]]
        pol.out = (np.array(models["0"]["out"]["W"]), np.array(models["0"]["out"]["b"]))
        env = RootForagingCore(EnvConfig(**cfg))
        obs, _ = env.reset(seed=4242)
        ep = {"key": ck, "patches": [list(map(float, p)) for p in env.patches],
              "start": [env.x, env.y, env.h], "actions": [], "rewards": []}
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
