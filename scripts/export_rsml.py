"""Export learned root architectures as RSML (Root System Markup Language).

RSML is the community exchange format for root architectures (Lobet et al. 2015,
Plant Physiology 167: 617-627), read by root-analysis and root-modelling tools.
It is the bridge from these learned policies to mechanistic simulators such as
CRootBox/CPlantBox and OpenSimRoot: they can take the learned architecture as a
starting structure or a comparison target.

  python scripts/export_rsml.py --run branching_branch_cost0.05__ppo__s0 --episodes 5
  python scripts/export_rsml.py --run base__ppo__s0 --episodes 3

Writes results/rsml/<run>__ep<k>.rsml. One grid cell = 1 mm (nominal scale).
Branching runs keep the parent/lateral hierarchy (laterals nested in their parent).
Patch centres, radii and starting strengths are stored as scene properties.
Uses the NumPy policy, so PyTorch is not needed.
"""
import argparse
import datetime
import os
import sys
from xml.sax.saxutils import quoteattr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs import experiments as X  # noqa: E402
from rootenv.core import EnvConfig  # noqa: E402
from rootenv.extended import make_core  # noqa: E402
from rootenv.np_policy import NumpyDQNPolicy, NumpyPPOPolicy  # noqa: E402


def root_paths(env):
    """[(id, parent_id, [(x, y, z), ...])] for every root axis in the episode."""
    if hasattr(env, "tips"):
        return [(i, tp["parent"], [(x, y, 0) for x, y in tp["path"]]) for i, tp in enumerate(env.tips)]
    if hasattr(env, "pos"):  # 3D
        return [(0, -1, list(env.path))]
    return [(0, -1, [(x, y, 0) for x, y in zip(*env.occupied.nonzero())])]  # placeholder, replaced below


def write_rsml(path, run, ep, roots, patches, reward):
    kids = {}
    for rid, parent, pts in roots:
        kids.setdefault(parent, []).append((rid, pts))

    def emit(rid, pts, depth, label):
        ind = "  " * depth
        lines = [f'{ind}<root ID="{label}" label={quoteattr("primary" if rid == 0 else "lateral")}>',
                 f"{ind}  <geometry>", f"{ind}    <polyline>"]
        lines += [f'{ind}      <point x="{x}" y="{y}" z="{z}"/>' for x, y, z in pts]
        lines += [f"{ind}    </polyline>", f"{ind}  </geometry>"]
        for j, (cid, cpts) in enumerate(kids.get(rid, []), 1):
            lines += emit(cid, cpts, depth + 1, f"{label}.{j}")
        lines.append(f"{ind}</root>")
        return lines

    props = "\n".join(
        f'      <patch index="{k}" centre="{" ".join(str(v) for v in p[:-3])}" radius="{p[-3]}" '
        f'strength="{p[-2]:.3f}" resource="{p[-1]:.3f}"/>' for k, p in enumerate(patches))
    body = []
    for j, (rid, pts) in enumerate(kids.get(-1, []), 1):
        body += emit(rid, pts, 3, str(j))
    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<rsml>
  <metadata>
    <version>1</version>
    <unit>mm</unit>
    <resolution>1</resolution>
    <last-modified>{datetime.date.today().isoformat()}</last-modified>
    <software>root_foraging_rl (learned policy {run})</software>
    <user>episode {ep}, total reward {reward:.3f}</user>
  </metadata>
  <scene>
    <properties>
{props}
    </properties>
    <plant ID="1" label={quoteattr(run)}>
''' + "\n".join(body) + '''
    </plant>
  </scene>
</rsml>
'''
    with open(path, "w") as f:
        f.write(xml)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--runs", default="runs")
    a = p.parse_args()
    r = next((i for i in X.index() if i["run"] == a.run), None)
    if r is None:
        sys.exit(f"unknown run {a.run}")
    if r["algo"] == "recurrent":
        sys.exit("LSTM policies need PyTorch; export a ppo or dqn run")
    model = os.path.join(a.runs, a.run, "model.zip")
    pol = NumpyDQNPolicy(model) if r["algo"] == "dqn" else NumpyPPOPolicy(model)
    cfg = EnvConfig(**X.env_config(r["exp"], r["value"]))
    env = make_core(cfg)
    os.makedirs(os.path.join("results", "rsml"), exist_ok=True)
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=X.EVAL_SEEDS[ep])
        trail = [(env.x, env.y, 0)] if not hasattr(env, "pos") else None
        total = 0.0
        while True:
            obs, rew, te, tr, info = env.step(pol(obs))
            total += rew
            if trail is not None and info.get("grew", info["valid"] and info.get("action") != 3):
                trail.append((info["x"], info["y"], 0))
            if te or tr:
                break
        roots = root_paths(env)
        if trail is not None and not hasattr(env, "tips"):
            roots = [(0, -1, trail)]
        out = os.path.join("results", "rsml", f"{a.run}__ep{ep}.rsml")
        write_rsml(out, a.run, ep, roots, env.patches, total)
        n_pts = sum(len(p) for _, _, p in roots)
        print(f"wrote {out}: {len(roots)} root axes, {n_pts} points, reward {total:.2f}")


if __name__ == "__main__":
    main()
