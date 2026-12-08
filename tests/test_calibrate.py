# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fleetsim import speeds
from fleetsim.calibrate import CUTS, LONG_RUN, by_pair, calibrate, fit_gamma, pair_ratios, predicted, typical_run
from fleetsim.trace import SAMPLE_RECURRING, build_recurring, load_recurring

# One job type, four times faster on a V100 than on a T4 and twice as fast as on a P100.
TABLE = speeds.single({"MISC": 0.2, "T4": 0.25, "P100": 0.5})


def synthetic_runs(gamma: float, keys: int = 400, seed: int = 0, noise: float = 0.2) -> pd.DataFrame:
    """Repeated jobs whose run times follow TABLE with every gap raised to the power gamma, times noise.

    Each key has its own amount of work (spread over a factor of 1,000), so the fit has to compare run
    times within a key to recover gamma.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for key in range(keys):
        work = 10 ** rng.uniform(1, 4)
        for t in rng.choice(len(speeds.GPU_TYPES), 2, replace=False):
            for _ in range(3):
                seconds = work / TABLE.speed[0, t] ** gamma * rng.lognormal(0, noise)
                rows.append((key, speeds.GPU_TYPES[t], seconds, True, ""))
    return pd.DataFrame(rows, columns=["key", "ran_on", "duration", "single", "tag"])


def fitted(runs: pd.DataFrame) -> dict[str, float]:
    pairs = pair_ratios(runs)
    pairs["predicted"] = predicted(pairs, TABLE)
    return fit_gamma(pairs)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_fit_recovers_gamma_whatever_the_amount_of_work(gamma: float) -> None:
    fit = fitted(synthetic_runs(gamma))
    assert fit["value"] == pytest.approx(gamma, abs=0.05)
    assert fit["ci_low"] < gamma < fit["ci_high"]


def test_pair_ratios_compare_median_run_times_within_a_key() -> None:
    runs = pd.DataFrame(
        {
            "key": [0, 0, 0, 0, 1],
            "ran_on": ["T4", "T4", "T4", "V100", "T4"],  # key 1 ran on one type only and gives no pair
            "duration": [100.0, 300.0, 200.0, 50.0, 7.0],
            "single": True,
            "tag": "",
        }
    )
    pairs = pair_ratios(runs)
    assert pairs[["key", "a", "b"]].values.tolist() == [[0, "T4", "V100"]]
    assert pairs.measured.iloc[0] == pytest.approx(np.log(200 / 50))
    # the table predicts the same factor of four, so this key alone gives gamma 1
    assert predicted(pairs, TABLE)[0] == pytest.approx(np.log(4))


def test_prediction_averages_over_the_profiles_of_the_tag() -> None:
    table = speeds.load()
    pairs = pd.DataFrame({"key": [0, 1], "a": "MISC", "b": "V100", "tag": ["bert", ""], "measured": 0.0})
    misc, v100 = speeds.GPU_TYPES.index("MISC"), speeds.GPU_TYPES.index("V100")
    log_gap = np.log(table.speed[:, v100] / table.speed[:, misc])
    expected = [log_gap[table.profiles_of("Transformer")].mean(), log_gap.mean()]
    assert predicted(pairs, table) == pytest.approx(expected)


def test_build_recurring_keeps_successful_single_type_runs_of_keys_seen_on_two_types(tmp_path: Path) -> None:
    (tmp_path / "pai_job_table.csv").write_text(
        "j0,i0,u,Terminated,50.0,90.0\n"  # its key ran on one type only: dropped, and the next key becomes key 0
        "j1,i1,u,Terminated,100.0,500.0\n"
        "j2,i2,u,Terminated,200.0,900.0\n"
        "j3,i3,u,Failed,300.0,400.0\n"  # failed: dropped
        "j4,i4,u,Terminated,400.0,800.0\n"  # GPU tasks on two types: dropped
        "j5,i5,u,Terminated,450.0,900.0\n"  # two GPU tasks: a key of its own, not single
        "j6,i6,u,Terminated,460.0,900.0\n"
        "j7,i7,u,Terminated,700.0,900.0\n"  # its GPU task starts before the submission: dropped
        "j8,i8,u,Terminated,710.0,900.0\n"  # no group tag: dropped
    )
    (tmp_path / "pai_task_table.csv").write_text(
        "j0,worker,1.0,Terminated,55.0,80.0,600.0,29.0,100.0,MISC\n"
        "j1,worker,1.0,Terminated,110.0,400.0,600.0,29.0,100.0,T4\n"
        "j2,worker,1.0,Terminated,210.0,310.0,600.0,29.0,100.0,V100\n"
        "j3,worker,1.0,Failed,310.0,350.0,600.0,29.0,100.0,P100\n"
        "j4,worker,1.0,Terminated,410.0,500.0,600.0,29.0,100.0,T4\n"
        "j4,ps,1.0,Terminated,410.0,500.0,600.0,29.0,50.0,V100\n"
        "j5,worker,1.0,Terminated,455.0,600.0,600.0,29.0,100.0,T4\n"
        "j5,ps,1.0,Terminated,455.0,650.0,600.0,29.0,50.0,T4\n"
        "j6,worker,1.0,Terminated,465.0,500.0,600.0,29.0,100.0,V100\n"
        "j6,ps,1.0,Terminated,465.0,520.0,600.0,29.0,50.0,V100\n"
        "j7,worker,1.0,Terminated,650.0,800.0,600.0,29.0,100.0,P100\n"
        "j8,worker,1.0,Terminated,720.0,800.0,600.0,29.0,100.0,P100\n"
    )
    (tmp_path / "pai_group_tag_table.csv").write_text(
        "i0,u,,g0,\ni1,u,,g1,bert\ni2,u,,g1,bert\ni3,u,,g1,bert\ni4,u,,g1,bert\n"
        "i5,u,,g3,\ni6,u,,g3,\ni7,u,,g1,bert\ni8,u,,,\n"
    )
    runs = build_recurring(tmp_path)
    assert runs.to_dict("records") == [
        {"key": 0, "ran_on": "T4", "duration": 290.0, "single": True, "tag": "bert"},
        {"key": 0, "ran_on": "V100", "duration": 100.0, "single": True, "tag": "bert"},
        {"key": 1, "ran_on": "T4", "duration": 195.0, "single": False, "tag": ""},
        {"key": 1, "ran_on": "V100", "duration": 55.0, "single": False, "tag": ""},
    ]


def test_by_pair_gives_the_median_ratio_over_keys_and_the_predicted_ratio() -> None:
    pairs = pd.DataFrame(
        {"key": [0, 1, 2], "a": "MISC", "b": "P100", "measured": np.log([2.0, 3.0, 4.0]), "predicted": np.log(2.0)}
    )
    (row,) = by_pair(pairs)
    assert (row["a"], row["b"], row["keys"]) == ("MISC", "P100", 3)
    assert row["measured"] == pytest.approx(3.0) and row["predicted"] == pytest.approx(2.0)
    assert 2.0 <= row["ci_low"] <= 3.0 <= row["ci_high"] <= 4.0


def test_typical_run_is_the_geometric_mean_of_the_medians_per_type() -> None:
    runs = pd.DataFrame(
        {"key": [0, 0, 0, 1, 1], "ran_on": ["T4", "T4", "V100", "MISC", "P100"], "duration": [100, 400, 40, 3600, 3600]}
    )
    assert typical_run(runs).to_dict() == pytest.approx({0: np.sqrt(250 * 40), 1: 3600})


def test_long_cut_does_not_pull_gamma_toward_zero() -> None:
    # Work spread so that many keys straddle the 30 minutes. Keeping each run over 30 minutes instead of
    # whole keys gives about 0.84 here: the fast type's short runs go first.
    runs = synthetic_runs(1.0, keys=1500, seed=3, noise=0.5)
    assert (runs.duration < LONG_RUN).any() and (runs.duration > LONG_RUN).any()
    long_runs = runs[CUTS["one task, one instance, over 30 min"](runs)]
    long_runs = long_runs[long_runs.groupby("key").ran_on.transform("nunique") >= 2]
    assert fitted(long_runs)["value"] == pytest.approx(1.0, abs=0.05)


def test_every_cut_runs_on_the_committed_sample() -> None:
    runs = load_recurring(SAMPLE_RECURRING)
    out = calibrate(runs, speeds.load())
    assert [c["cut"] for c in out["cuts"]] == list(CUTS)
    every = out["cuts"][0]
    assert every["keys"] == runs.key.nunique() and every["runs"] == len(runs)
    assert all(c["gamma"]["ci_low"] <= c["gamma"]["value"] <= c["gamma"]["ci_high"] for c in out["cuts"])
    assert out["cpus_per_gpu"]["T4"] == 48
