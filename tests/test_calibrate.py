import numpy as np
import pandas as pd
import pytest

from fleetsim import speeds
from fleetsim.calibrate import CUTS, calibrate, fit_gamma, pair_ratios, predicted
from fleetsim.trace import SAMPLE_RECURRING, build_recurring, load_recurring

# One job type, four times faster on a V100 than on a T4 and twice as fast as on a P100.
TABLE = speeds.single({"MISC": 0.2, "T4": 0.25, "P100": 0.5})


def synthetic_runs(gamma: float, keys: int = 400, seed: int = 0) -> pd.DataFrame:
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
                seconds = work / TABLE.speed[0, t] ** gamma * rng.lognormal(0, 0.2)
                rows.append((key, speeds.GPU_TYPES[t], seconds, True, ""))
    return pd.DataFrame(rows, columns=["key", "ran_on", "duration", "single", "tag"])


def fitted(runs: pd.DataFrame) -> dict:
    pairs = pair_ratios(runs)
    pairs["predicted"] = predicted(pairs, TABLE)
    return fit_gamma(pairs)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_fit_recovers_gamma_whatever_the_amount_of_work(gamma):
    fit = fitted(synthetic_runs(gamma))
    assert fit["value"] == pytest.approx(gamma, abs=0.05)
    assert fit["ci_low"] < gamma < fit["ci_high"]


def test_pair_ratios_compare_median_run_times_within_a_key():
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


def test_prediction_averages_over_the_profiles_of_the_tag():
    table = speeds.load()
    pairs = pd.DataFrame({"key": [0, 1], "a": "MISC", "b": "V100", "tag": ["bert", ""], "measured": 0.0})
    misc, v100 = speeds.GPU_TYPES.index("MISC"), speeds.GPU_TYPES.index("V100")
    log_gap = np.log(table.speed[:, v100] / table.speed[:, misc])
    expected = [log_gap[table.profiles_of("Transformer")].mean(), log_gap.mean()]
    assert predicted(pairs, table) == pytest.approx(expected)


def test_build_recurring_keeps_successful_single_type_runs_of_keys_seen_on_two_types(tmp_path):
    (tmp_path / "pai_job_table.csv").write_text(
        "j1,i1,u,Terminated,100.0,500.0\n"
        "j2,i2,u,Terminated,200.0,900.0\n"
        "j3,i3,u,Failed,300.0,400.0\n"  # failed: dropped
        "j4,i4,u,Terminated,400.0,800.0\n"  # GPU tasks on two types: dropped
        "j5,i5,u,Terminated,500.0,900.0\n"  # its group ran on one type only: dropped
        "j6,i6,u,Terminated,600.0,900.0\n"  # same group as j1, other GPU request: another key, one type
    )
    (tmp_path / "pai_task_table.csv").write_text(
        "j1,worker,1.0,Terminated,110.0,400.0,600.0,29.0,100.0,T4\n"
        "j2,worker,1.0,Terminated,210.0,310.0,600.0,29.0,100.0,V100\n"
        "j3,worker,1.0,Failed,310.0,350.0,600.0,29.0,100.0,P100\n"
        "j4,worker,1.0,Terminated,410.0,500.0,600.0,29.0,100.0,T4\n"
        "j4,ps,1.0,Terminated,410.0,500.0,600.0,29.0,50.0,V100\n"
        "j5,worker,1.0,Terminated,510.0,600.0,600.0,29.0,100.0,MISC\n"
        "j6,worker,2.0,Terminated,610.0,700.0,600.0,29.0,100.0,P100\n"
    )
    (tmp_path / "pai_group_tag_table.csv").write_text(
        "i1,u,,g1,bert\ni2,u,,g1,bert\ni3,u,,g1,bert\ni4,u,,g1,bert\ni5,u,,g2,\ni6,u,,g1,bert\n"
    )
    runs = build_recurring(tmp_path)
    assert runs.to_dict("records") == [
        {"key": 0, "ran_on": "T4", "duration": 290.0, "single": True, "tag": "bert"},
        {"key": 0, "ran_on": "V100", "duration": 100.0, "single": True, "tag": "bert"},
    ]


def test_every_cut_runs_on_the_committed_sample():
    runs = load_recurring(SAMPLE_RECURRING)
    out = calibrate(runs, speeds.load())
    assert [c["cut"] for c in out["cuts"]] == list(CUTS)
    every = out["cuts"][0]
    assert every["keys"] == runs.key.nunique() and every["runs"] == len(runs)
    assert all(c["gamma"]["ci_low"] <= c["gamma"]["value"] <= c["gamma"]["ci_high"] for c in out["cuts"])
    assert out["cpus_per_gpu"]["T4"] == 48
