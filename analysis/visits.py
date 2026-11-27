"""Turn per-step logs into patch visits, travel segments and MVT departure stats.

Expected per-step columns (written by scripts/evaluate.py):
  run, episode, t, action, valid, patch, uptake, cost, patch_gain, reward
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def extract_visits(steps: pd.DataFrame, merge_gap: int = 2) -> pd.DataFrame:
    """One row per patch visit.

    Only valid growth steps move the root, so only they are counted.
    A visit is a run of growth steps inside the same patch. If the root briefly
    leaves and re-enters the SAME patch within `merge_gap` growth steps
    (geometric edge effects), the two runs are merged into one visit.

    Columns: run, episode, visit, patch, enter_step, residence (growth steps in patch),
    gain_first, gain_last, gain_last3 (mean of last 3 gains), total_gain,
    travel_before (growth steps outside patches before this visit),
    censored (True if the episode ended while inside the patch),
    avg_gain_rate (episode-level patch gain per growth step), next_travel.
    """
    rows = []
    if "grew" not in steps.columns:  # phase-1 logs
        steps = steps.assign(grew=steps["valid"] & (steps["action"] != 3))
    if "tip" not in steps.columns:
        steps = steps.assign(tip=0)
    for (run, ep, tip), df in steps.groupby(["run", "episode", "tip"], sort=False):
        g = df[df["grew"]]  # growth steps only (STOP is not growth)
        patches = g["patch"].to_numpy()
        gains = g["patch_gain"].to_numpy()
        n = len(patches)
        if n == 0:
            continue
        ep_rate = gains.sum() / n

        # raw runs
        runs = []  # (patch, start, end_exclusive)
        i = 0
        while i < n:
            j = i
            while j < n and patches[j] == patches[i]:
                j += 1
            runs.append([int(patches[i]), i, j])
            i = j
        # merge short excursions out of and back into the same patch
        merged = []
        for r in runs:
            if (
                len(merged) >= 2
                and r[0] >= 0
                and merged[-1][0] == -1
                and merged[-2][0] == r[0]
                and merged[-1][2] - merged[-1][1] <= merge_gap
            ):
                merged.pop()
                merged[-1][2] = r[2]
            else:
                merged.append(r)

        travel_acc = 0
        vis = 0
        pending = None
        for idx, (p, s, e) in enumerate(merged):
            if p < 0:
                travel_acc += e - s
                if pending is not None:
                    pending["next_travel"] = e - s
                    rows.append(pending)
                    pending = None
                continue
            if pending is not None:  # patch directly followed by another patch
                pending["next_travel"] = 0
                rows.append(pending)
            seg = gains[s:e]
            in_mask = patches[s:e] == p
            seg_in = seg[in_mask]
            pending = dict(
                run=run, episode=ep, tip=tip, visit=vis, patch=p, enter_step=s,
                residence=int(in_mask.sum()),
                gain_first=float(seg_in[0]), gain_last=float(seg_in[-1]),
                gain_last3=float(seg_in[-3:].mean()), total_gain=float(seg_in.sum()),
                travel_before=travel_acc, censored=(e >= n), avg_gain_rate=float(ep_rate),
                next_travel=np.nan,
            )
            travel_acc = 0
            vis += 1
        if pending is not None:
            rows.append(pending)
    return pd.DataFrame(rows)


def departure_table(visits: pd.DataFrame) -> pd.DataFrame:
    """Completed (non-censored) visits with the MVT comparison:
    marginal gain at departure vs the episode's average patch-gain rate."""
    d = visits[~visits["censored"]].copy()
    d["marginal_le_average"] = d["gain_last"] <= d["avg_gain_rate"]
    return d


def episode_summary(steps: pd.DataFrame) -> pd.DataFrame:
    if "grew" not in steps.columns:
        steps = steps.assign(grew=steps["valid"] & (steps["action"] != 3))
    if "stop" not in steps.columns:
        steps = steps.assign(stop=steps["action"] == 3)
    agg = steps.groupby(["run", "episode"]).agg(
        reward=("reward", "sum"), uptake=("uptake", "sum"), cost=("cost", "sum"),
        steps=("t", "max"),
        growth_steps=("grew", "sum"),
        stopped=("stop", "any"),
    )
    return agg.reset_index()
