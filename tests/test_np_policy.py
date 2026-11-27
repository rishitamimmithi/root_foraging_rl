"""Check the NumPy PPO policy reproduces the SB3 evaluation logs action-for-action."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs import experiments as X  # noqa: E402
from rootenv.core import EnvConfig  # noqa: E402
from rootenv.np_policy import NumpyPPOPolicy  # noqa: E402
from rootenv.rollout import rollout  # noqa: E402


def check(run, n_eps=100):
    r = next(i for i in X.index() if i["run"] == run)
    cfg = EnvConfig(**X.env_config(r["exp"], r["value"]))
    ref = pd.read_csv(f"results/steps/{run}.csv.gz")
    ref = ref[ref["split"] == "train"]
    new = rollout(NumpyPPOPolicy(f"runs/{run}/model.zip"), cfg, X.EVAL_SEEDS[:n_eps])
    ref = ref[ref["episode"] < n_eps]
    same_len = len(ref) == len(new)
    match = same_len and (ref["action"].to_numpy() == new["action"].to_numpy()).all()
    rr, nr = ref.groupby("episode")["reward"].sum().mean(), new.groupby("episode")["reward"].sum().mean()
    print(f"{run}: steps {len(ref)} vs {len(new)}, identical actions={match}, reward {rr:.3f} vs {nr:.3f}")
    return match


if __name__ == "__main__":
    runs = sys.argv[1:] or ["base__ppo__s0", "lattice_gap16__ppo__s2", "growth_cost0.3__ppo__s1"]
    ok = [check(r, 30) for r in runs]
    sys.exit(0 if all(ok) else 1)
