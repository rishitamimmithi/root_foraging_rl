# root_foraging_rl (v3): do growth-constrained foragers learn MVT patch-leaving?

A single root tip grows through a 2D grid of nutrient patches. Every growth step costs
`growth_cost`; growing through empty soil loses reward, so "travel" between patches is
genuinely costly and STOP can be the best action. Each patch has a shared finite pool, so
gain inside it decays exponentially (a textbook Marginal Value Theorem gain curve).
We train PPO (CPU only) and compare its patch residence with MVT predictions.

## Hypotheses tested

| Experiment | Varies | MVT prediction |
|---|---|---|
| `distance` | edge-to-edge gap between patches: 4, 8, 12, 16 | further apart -> stay longer |
| `cost` | growth cost: 0, 0.05, 0.10, 0.20, 0.30 | a cost paid everywhere does NOT change the rate-optimal stay; high cost -> stop growing (at 0.30 foraging is not worth it) |
| `resource` | patch pool x0.5, x1, x2 | richer patches -> stay longer |
| `gen_*` | train on random layouts (no x/y) vs one fixed layout with x/y; MLP vs LSTM | fixed+x/y memorises and fails on unseen layouts |

The baselines (`random`, `gradient`, `local_mvt`) see only the agent's own observation,
so the comparisons are information-matched. The `local_mvt` threshold is tuned on separate
seeds, never on the evaluation seeds.

## 1. Install (once)

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

On Linux, install the small CPU-only PyTorch first, to skip the multi-GB CUDA download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

## 2. Check the environment (10 seconds)

```bash
python tests/test_env.py        # all lines should say PASS
```

## 3. Smoke test: how long will training take on THIS machine?

```bash
python scripts/train.py --run base__ppo__s0 --timesteps 50000 --outdir runs_smoke
```

It prints `done ... in X min`. One full run is about 20 times X (1M steps).
Total time is roughly (number of runs x 20 X) / jobs, where jobs is about your number of CPU cores (`nproc` on Linux/macOS; on Windows see Task Manager > Performance).

## 4. Train (priority order: do the core MVT experiments first)

```bash
# core experiments, 3 seeds (30 runs)
python scripts/sweep.py --jobs 4 --only distance cost resource --seeds 0 1 2
# generalisation, 3 seeds (9 runs; the LSTM runs are the slowest)
python scripts/sweep.py --jobs 4 --only gen_random gen_fixed_pos gen_random_lstm --seeds 0 1 2
# if time is left: seeds 3 and 4 for everything
python scripts/sweep.py --jobs 4 --seeds 3 4
```

You can stop and restart at any time: finished runs (`runs/<run>/model.zip`) are skipped.
`python scripts/sweep.py --list` shows what is done.

## 5. Evaluate and analyse

```bash
python scripts/evaluate.py      # 100 held-out episodes per run (+ 100 unseen layouts for gen_*)
python scripts/analyze.py       # tables + figures in results/
```

Outputs in `results/`:
- `summary.csv`: reward, stop rate, growth steps, residence, travel per condition/agent (mean ± 95% CI across seeds)
- `mvt_comparison.csv`: observed residence vs MVT optimum, computed with each agent's **own** observed travel time
- `fig_distance.png`, `fig_cost.png`, `fig_resource.png`: the main paper figures
- `fig_generalisation.png`: training vs unseen layouts
- `fig_learning_curves.png`: check every curve has flattened. If not, train longer.

Baseline results are already in `results/steps/`; `evaluate.py` skips them.

## Running on Kaggle instead of a laptop (free, 4 CPU cores, about 12 h sessions)

Zip this folder, upload it as a Kaggle Dataset, create a Notebook (Accelerator: None),
copy the folder to `/kaggle/working`, and run steps 1–5 there with `!` in front of each command.
Download `runs/` and `results/` before the session ends.

## Layout

```
rootenv/core.py        environment (pure NumPy)      rootenv/gym_env.py  Gymnasium wrapper
rootenv/baselines.py   random / gradient / local_mvt rootenv/rollout.py  episode logging
analysis/mvt.py        MVT predictions (classic + discounted, finite horizon, with STOP)
analysis/visits.py     patch visits, travel, departures
configs/experiments.py every experiment, seed and hyperparameter in one place
scripts/               train, sweep, evaluate, analyze
tests/test_env.py      checks the properties the paper relies on
```

## Final results and extras (added after training)

```bash
python scripts/evaluate.py --numpy   # evaluate PPO models without PyTorch (verified identical to SB3)
python scripts/analyze.py            # tables + figures
python scripts/paper_figures.py      # results/fig_main.png (paper Figure 1) + results/stats.txt
python scripts/export_simulator.py   # trained weights -> simulator/sim_data.json
python tests/test_np_policy.py       # NumPy policy == SB3 evaluation, action for action
```

`simulator/index.html` is the self-contained browser simulator (double-click to open, works offline).
It runs the trained PPO networks live; `simulator/parity_test.js` checks it against Python
(`node simulator/parity_test.js simulator/sim_data.json`). To rebuild the page after re-exporting:
`cd simulator && python build.py sim_data.json ../results/fig_main.png index.html`.

Key numbers are in `results/stats.txt`. The three `gen_random_lstm` runs did not finish and are excluded.

## Phase 2: future work (branching, 3D soil, nutrient resupply, memory, off-policy, RSML)

New environment options (all in `EnvConfig`; phase-1 results are unchanged, checked):
- `regen_rate`: patch pools refill toward R0 each step (diffusive resupply).
- `env_type="branching"` (`rootenv/extended.py`): up to `max_tips` tips share one 300-decision budget;
  actions 4/5 start a lateral root left/right (cost `growth_cost + branch_cost`).
- `env_type="3d"`: 26^3 soil, spherical patches, 6 egocentric actions (forward, left, right, up, down, stop).
- `algo="dqn"`: off-policy DQN (SB3's SAC needs continuous actions; this action space is discrete).
- `algo="recurrent"`: LSTM-PPO for the partially observed (POMDP) setting.

| Experiment | What varies | Question |
|---|---|---|
| `regen` | resupply 0, 0.005, 0.02 | Do refilling patches change residence and revisits? |
| `base_lstm` | LSTM-PPO on base | Does memory bring residence closer to MVT? |
| `base_dqn` | DQN on base | Is the result specific to PPO? |
| `branching` | lateral cost 0.05, 0.2 | Do learned laterals go into patches (proliferation)? |
| `soil3d` | gap 3, 6, 9 in 3D | Is the 2D early leaving caused by self-blocking? |

Windows (PowerShell, inside `.venv`):
```powershell
python tests\test_env.py ; python tests\test_phase2.py
# 1) 2-minute smoke test of every new env/algorithm (catches errors before the long run)
python scripts\sweep.py --jobs 6 --only regen base_lstm base_dqn branching soil3d --seeds 0 --timesteps 4000 --outdir runs_smoke
# 2) full training, 3 seeds (LSTM runs are slow: start them last or skip them)
python scripts\sweep.py --jobs 10 --only regen base_dqn branching soil3d --seeds 0 1 2
python scripts\sweep.py --jobs 6 --only base_lstm gen_random_lstm --seeds 0 1 2
# 3) evaluate (uses Stable-Baselines3, handles LSTM and DQN), analyse, export
python scripts\evaluate.py
python scripts\analyze.py
python scripts\phase2_analysis.py
python scripts\export_rsml.py --run branching_branch_cost0.05__ppo__s0 --episodes 5
```
Outputs: `results\fig_phase2.png`, `results\stats_phase2.txt`, `results\rsml\*.rsml`.
