# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Test the speed table against the trace's own repeated jobs.

The simulator assumes that a job runs for work / speed[profile, type] seconds, with speeds taken from
benchmarks (fleetsim/speeds.py). The trace can test that wherever the same job ran on different GPU types.
For each key of trace.build_recurring (a group tag plus the GPU request) and each pair of GPU types a and
b it ran on, the measured value is log(T_a / T_b), the log ratio of the median run times. The speed table
predicts log(speed_b / speed_a), averaged over the profiles a job with that tag can get in the simulator.

One number sums the comparison up: gamma, the least-squares slope of measured on predicted log ratios
through the origin. It is the gamma of the sensitivity experiment, where every relative speed is raised
to the power gamma: 1 means the run times show the benchmark gaps in full, 0 means the GPU type does not
change them.

    python -m fleetsim.calibrate            # needs data/processed/recurring.csv.gz (python -m fleetsim.trace)
    python -m fleetsim.calibrate --sample   # on the committed sample of keys, for the CI smoke run
"""

import argparse
import json
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fleetsim import speeds
from fleetsim.speeds import GPU_TYPES, SpeedTable
from fleetsim.trace import RECURRING, SAMPLE_RECURRING, cpus_per_gpu, load_recurring

LONG_RUN = 1800.0  # seconds; in shorter runs start-up, which no GPU speeds up, can be most of the time
RESAMPLES = 2000  # bootstrap draws; with other seeds the bounds of gamma moved by less than 0.005


def typical_run(runs: pd.DataFrame) -> pd.Series:
    """Per key: the geometric mean over its GPU types of the median run time on each type.

    With noise of the same size on every type, this level is uncorrelated with the differences between
    types, so choosing keys by it does not push their ratios up or down. Choosing runs by their own run
    time would: a fast type's runs fall under a threshold first, which pulls every ratio toward 1.
    """
    medians = runs.groupby(["key", "ran_on"], observed=True).duration.median()
    return np.exp(np.log(medians).groupby(level="key").mean())


# Which runs are compared. Each cut keeps only the keys that still ran on two GPU types or more.
CUTS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "all runs": lambda runs: pd.Series(True, index=runs.index),
    "one task, one instance, over 30 min": lambda runs: runs.single & runs.key.map(typical_run(runs) > LONG_RUN),
    "workload tagged": lambda runs: runs.tag != "",
    "bert": lambda runs: runs.tag == "bert",
}


def pair_ratios(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per key and pair of GPU types it ran on: the measured log ratio of median run times."""
    medians = runs.groupby(["key", "ran_on"], observed=True).duration.median().unstack()
    tags = runs.groupby("key").tag.first()
    frames = []
    for a, b in combinations(GPU_TYPES, 2):
        if a in medians and b in medians:
            both = medians[[a, b]].dropna()
            frames.append(
                pd.DataFrame(
                    {
                        "key": both.index,
                        "a": a,
                        "b": b,
                        "measured": np.log(both[a] / both[b]).to_numpy(),
                        "tag": tags.loc[both.index].to_numpy(),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def predicted(pairs: pd.DataFrame, table: SpeedTable) -> np.ndarray:
    """log(speed_b / speed_a) from the speed table, averaged over the profiles a job with the tag can get."""
    log_speed = np.log(table.speed)
    out = np.empty(len(pairs))
    for (tag, a, b), rows in pairs.groupby(["tag", "a", "b"]).indices.items():
        profiles = table.profiles_for(tag)
        out[rows] = (log_speed[profiles, GPU_TYPES.index(b)] - log_speed[profiles, GPU_TYPES.index(a)]).mean()
    return out


def bootstrap(n: int, statistic: Callable[[np.ndarray], float], seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of statistic(indices) over RESAMPLES draws of n units with replacement."""
    rng = np.random.default_rng(seed)
    low, high = np.percentile([statistic(rng.integers(0, n, n)) for _ in range(RESAMPLES)], [2.5, 97.5])
    return float(low), float(high)


def fit_gamma(pairs: pd.DataFrame) -> dict[str, float]:
    """Slope through the origin, with its bootstrap interval over keys.

    A key that ran on three types gives three pairs that share its run times, so keys, not pairs, are
    resampled.
    """
    _, key_index = np.unique(pairs.key.to_numpy(), return_inverse=True)
    x, y = pairs.predicted.to_numpy(), pairs.measured.to_numpy()
    sxy, sxx = np.bincount(key_index, x * y), np.bincount(key_index, x * x)
    low, high = bootstrap(len(sxy), lambda keys: float(sxy[keys].sum() / sxx[keys].sum()))
    return {"value": round(float(sxy.sum() / sxx.sum()), 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}


def _median_bootstrap(values: np.ndarray) -> tuple[float, float]:
    return bootstrap(len(values), lambda keys: float(np.median(values[keys])))


def by_pair(pairs: pd.DataFrame) -> list[dict[str, Any]]:
    """Per pair of GPU types: the median measured run-time ratio over keys, with its bootstrap interval,
    and the ratio the speed table predicts (geometric mean over the same keys)."""
    out: list[dict[str, Any]] = []
    for (a, b), group in pairs.groupby(["a", "b"], sort=False):
        y = group.measured.to_numpy()  # one value per key
        low, high = _median_bootstrap(y)
        out.append(
            {
                "a": a,
                "b": b,
                "keys": len(y),
                "measured": round(float(np.exp(np.median(y))), 4),
                "ci_low": round(float(np.exp(low)), 4),
                "ci_high": round(float(np.exp(high)), 4),
                "predicted": round(float(np.exp(group.predicted.mean())), 4),
            }
        )
    return out


def calibrate(runs: pd.DataFrame, table: SpeedTable) -> dict[str, Any]:
    """Every cut: its gamma and its ratios per pair of GPU types."""
    cuts = []
    for name, keep in CUTS.items():
        chosen = runs[keep(runs)]
        chosen = chosen[chosen.groupby("key").ran_on.transform("nunique") >= 2]
        if chosen.empty:
            raise SystemExit(f"cut '{name}': no key ran on two GPU types")
        pairs = pair_ratios(chosen)
        pairs["predicted"] = predicted(pairs, table)
        cuts.append(
            {
                "cut": name,
                "runs": len(chosen),
                "keys": int(chosen.key.nunique()),
                "pairs": len(pairs),
                "gamma": fit_gamma(pairs),
                "by_pair": by_pair(pairs),
            }
        )
    # The machines differ in more than the GPU; a run limited by CPU-side work follows the cores instead.
    return {"long_run_seconds": LONG_RUN, "resamples": RESAMPLES, "cpus_per_gpu": cpus_per_gpu(), "cuts": cuts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help=f"use {SAMPLE_RECURRING}")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    runs = load_recurring(SAMPLE_RECURRING if args.sample else RECURRING)
    out = args.out or Path("results-sample" if args.sample else "results") / "calibration.json"
    payload = {"sample": args.sample} | calibrate(runs, speeds.load())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n")
    for cut in payload["cuts"]:
        g = cut["gamma"]
        print(
            f"{cut['cut']:<38} {cut['keys']:>6} keys  gamma {g['value']:+.3f} [{g['ci_low']:+.3f}, {g['ci_high']:+.3f}]"
        )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
