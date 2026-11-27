"""Train every run of the study, several at a time.

  python scripts/sweep.py --list                 # show all runs (and which are done)
  python scripts/sweep.py --jobs 8               # train everything not yet trained
  python scripts/sweep.py --jobs 8 --only distance cost
  python scripts/sweep.py --jobs 8 --seeds 0 1 2        # 3 seeds first, add 3 4 later
  python scripts/sweep.py --jobs 8 --timesteps 50000 --outdir runs_smoke   # smoke test

Set --jobs to about the number of CPU cores (check with `nproc`).
Runs that already have runs/<run>/model.zip are skipped, so you can stop and restart.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs import experiments as X  # noqa: E402


def runs_for(only, seeds=None):
    runs = X.all_runs()
    if seeds is not None:
        runs = [r for r in runs if r["seed"] in seeds]
    if not only:
        return runs
    names = set()
    for exp in only:
        e = X.EXPERIMENTS[exp]
        for v in e["values"]:
            for s in X.SEEDS:
                names.add(X.run_name(exp, v, s))
    return [r for r in runs if r["run"] in names]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--only", nargs="*", default=None, help="experiment names")
    p.add_argument("--timesteps", type=int, default=X.TIMESTEPS)
    p.add_argument("--outdir", default="runs")
    p.add_argument("--seeds", nargs="*", type=int, default=None, help="e.g. --seeds 0 1 2")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    todo = runs_for(a.only, a.seeds)
    done = lambda r: os.path.exists(os.path.join(a.outdir, r["run"], "model.zip"))  # noqa: E731
    if a.list:
        for r in todo:
            print(("[done] " if done(r) else "[todo] ") + r["run"])
        print(f"{sum(map(done, todo))}/{len(todo)} done")
        return
    todo = [r for r in todo if not done(r)]
    print(f"training {len(todo)} runs with {a.jobs} parallel jobs")
    os.makedirs("logs", exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))

    def go(r):
        log = open(os.path.join("logs", r["run"] + ".log"), "w")
        cmd = [sys.executable, os.path.join(here, "train.py"), "--run", r["run"],
               "--timesteps", str(a.timesteps), "--outdir", a.outdir]
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(("OK   " if rc == 0 else "FAIL ") + r["run"], flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        codes = list(ex.map(go, todo))
    print(f"finished: {codes.count(0)} ok, {len(codes) - codes.count(0)} failed (see logs/)")


if __name__ == "__main__":
    main()
