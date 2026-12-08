# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Turn the Alibaba PAI GPU trace (cluster-trace-gpu-v2020) into jobs the simulator can replay.

What is taken from the trace (measured):
  submit time       pai_job_table.start_time (the job's submission)
  duration          from the first GPU task's start to the last GPU task's end (pai_task_table)
  GPU request       instances x percent of a GPU, per task with a GPU (pai_task_table.inst_num, plan_gpu)
  type it ran on    pai_task_table.gpu_type of the job's largest GPU task
  pinned type       pai_group_tag_table.gpu_type_spec, set when the user demanded a type (1.3% of the kept jobs)
  workload tag      pai_group_tag_table.workload (bert, ctr, resnet, ...), present for 12% of the kept jobs
  fleet             GPUs per type, and the CPU cores of their machines, from pai_machine_spec

Kept: jobs that ended as Terminated or Failed (both occupied GPUs), with at least one GPU task with valid
times and a known GPU type. Run `python -m fleetsim.trace` once after scripts/download_trace.py.

A second table, of repeated jobs, feeds the calibration (fleetsim/calibrate.py): successful runs keyed by
their `group` tag and GPU request, for the keys that ran on two GPU types or more.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fleetsim.speeds import GPU_TYPES

RAW = Path("data/raw")
PROCESSED = Path("data/processed/jobs.csv.gz")
RECURRING = Path("data/processed/recurring.csv.gz")
FLEET = Path("data/trace/fleet.csv")
SAMPLE = Path("data/trace/sample_jobs.csv")
SAMPLE_RECURRING = Path("data/trace/sample_recurring.csv")
SAMPLE_KEYS = 200

JOB_COLUMNS = ["job_name", "inst_id", "user", "status", "start_time", "end_time"]
TASK_COLUMNS = [
    "job_name",
    "task_name",
    "inst_num",
    "status",
    "start_time",
    "end_time",
    "plan_cpu",
    "plan_mem",
    "plan_gpu",
    "gpu_type",
]
TAG_COLUMNS = ["inst_id", "user", "gpu_type_spec", "group", "workload"]
MACHINE_COLUMNS = ["machine", "gpu_type", "cap_cpu", "cap_mem", "cap_gpu"]


def fleet_from_machines(raw: Path = RAW) -> pd.DataFrame:
    """GPUs per type, and the CPU cores of the machines that hold them."""
    machines = pd.read_csv(raw / "pai_machine_spec.csv", header=None, names=MACHINE_COLUMNS)
    total = machines[machines.cap_gpu > 0].groupby("gpu_type")[["cap_gpu", "cap_cpu"]].sum()
    return pd.DataFrame(
        {
            "gpu_type": list(GPU_TYPES),
            "gpus": [int(total.cap_gpu[t]) for t in GPU_TYPES],
            "cpus": [int(total.cap_cpu[t]) for t in GPU_TYPES],
        }
    )


def gpu_jobs(tasks: pd.DataFrame) -> pd.DataFrame:
    """Per job, over its GPU tasks: first start, last end, type of the largest task, the request, types used."""
    gpu = tasks[
        (tasks.plan_gpu > 0)
        & tasks.gpu_type.isin(GPU_TYPES)
        & tasks.start_time.notna()
        & tasks.end_time.notna()
        & (tasks.end_time > tasks.start_time)
    ].copy()
    gpu["percent"] = gpu.plan_gpu.round().astype(int)
    gpu["instances"] = gpu.inst_num.astype(int)
    gpu["size"] = gpu.instances * gpu.percent
    gpu["part"] = gpu.instances.astype(str) + "x" + gpu.percent.astype(str)
    gpu = gpu.sort_values(["job_name", "size"], ascending=[True, False])
    return gpu.groupby("job_name", sort=False).agg(
        first_start=("start_time", "min"),
        last_end=("end_time", "max"),
        ran_on=("gpu_type", "first"),  # type of the largest GPU task
        demand=("part", ";".join),
        types=("gpu_type", "nunique"),
    )


def build_jobs(raw: Path = RAW) -> pd.DataFrame:
    jobs = pd.read_csv(raw / "pai_job_table.csv", header=None, names=JOB_COLUMNS)
    tasks = pd.read_csv(raw / "pai_task_table.csv", header=None, names=TASK_COLUMNS)
    tags = pd.read_csv(raw / "pai_group_tag_table.csv", header=None, names=TAG_COLUMNS)

    jobs = jobs[jobs.status.isin(["Terminated", "Failed"]) & jobs.start_time.notna()]
    per_job = gpu_jobs(tasks)
    out = (
        jobs.set_index("job_name")[["inst_id", "start_time"]]
        .rename(columns={"start_time": "submit"})
        .join(per_job, how="inner")
        .merge(
            tags.set_index("inst_id")[["gpu_type_spec", "workload"]], left_on="inst_id", right_index=True, how="left"
        )
    )
    out = out[out.first_start >= out.submit]
    out["duration"] = out.last_end - out.first_start
    out["pinned"] = out.gpu_type_spec.where(out.gpu_type_spec.isin(GPU_TYPES), "")
    out["tag"] = out.workload.fillna("")
    out = out.sort_values("submit").reset_index(drop=True)
    return out[["submit", "duration", "ran_on", "demand", "pinned", "tag"]]


def build_recurring(raw: Path = RAW) -> pd.DataFrame:
    """Successful runs of repeated jobs on one GPU type each, for the keys that ran on two types or more.

    A key is a `group` tag (same entry script, command-line parameters, data sources and sinks) plus the
    exact GPU request, so two runs of one key ask for the same GPUs. Keys are numbered in order of their
    first run; the group hashes are dropped.
    """
    jobs = pd.read_csv(raw / "pai_job_table.csv", header=None, names=JOB_COLUMNS)
    tasks = pd.read_csv(raw / "pai_task_table.csv", header=None, names=TASK_COLUMNS)
    tags = pd.read_csv(raw / "pai_group_tag_table.csv", header=None, names=TAG_COLUMNS)

    # Only Terminated runs finished their work; a failed run stops early, so its run time says nothing
    # about speed.
    jobs = jobs[(jobs.status == "Terminated") & jobs.start_time.notna()]
    runs = (
        jobs.set_index("job_name")[["inst_id", "start_time"]]
        .join(gpu_jobs(tasks), how="inner")
        .merge(tags[["inst_id", "group", "workload"]], on="inst_id", how="inner")
    )
    runs = runs[(runs.types == 1) & runs.group.notna() & (runs.first_start >= runs.start_time)]
    runs = runs.sort_values("start_time", kind="stable")
    runs["key"] = pd.factorize(runs.group + "|" + runs.demand)[0]
    runs = runs[runs.groupby("key").ran_on.transform("nunique") >= 2].copy()
    runs["key"] = pd.factorize(runs.key)[0]
    runs["duration"] = runs.last_end - runs.first_start
    runs["single"] = ~runs.demand.str.contains(";") & runs.demand.str.startswith("1x")
    runs["tag"] = runs.workload.fillna("")
    return runs[["key", "ran_on", "duration", "single", "tag"]].reset_index(drop=True)


def parse_demand(text: str) -> tuple[tuple[int, int], ...]:
    return tuple((int(n), int(p)) for n, p in (part.split("x") for part in text.split(";")))


def load_jobs(path: Path = PROCESSED) -> pd.DataFrame:
    categories = {"ran_on": "category", "pinned": "category", "tag": "category"}
    return pd.read_csv(path, keep_default_na=False, dtype=categories)


def load_recurring(path: Path = RECURRING) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype={"ran_on": "category", "tag": "category"})


def cpus_per_gpu(path: Path = FLEET) -> dict[str, float]:
    fleet = pd.read_csv(path).set_index("gpu_type")
    return {t: float(fleet.cpus[t] / fleet.gpus[t]) for t in GPU_TYPES}


def load_fleet(path: Path = FLEET) -> list[int]:
    fleet = pd.read_csv(path).set_index("gpu_type").gpus
    return [int(fleet[t]) for t in GPU_TYPES]


def sample_window() -> tuple[float, float]:
    """Start and end, in trace seconds, of the committed six-hour sample."""
    start = 40 * 86400.0
    return start, start + 6 * 3600.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build data/processed/jobs.csv.gz and recurring.csv.gz from the raw trace tables."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--sample", action="store_true", help="also rewrite the small committed sample")
    args = parser.parse_args()
    FLEET.parent.mkdir(parents=True, exist_ok=True)
    fleet_from_machines(args.raw_dir).to_csv(FLEET, index=False)
    jobs = build_jobs(args.raw_dir)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    jobs.to_csv(PROCESSED, index=False, float_format="%.1f")
    print(f"{len(jobs)} jobs -> {PROCESSED}")
    recurring = build_recurring(args.raw_dir)
    recurring.to_csv(RECURRING, index=False, float_format="%.1f")
    print(f"{len(recurring)} runs of {recurring.key.nunique()} repeated keys -> {RECURRING}")
    if args.sample:
        # Six hours of one day, every job: small enough to commit (CC BY 4.0), big enough for a smoke run.
        start, end = sample_window()
        sample = jobs[(jobs.submit >= start) & (jobs.submit < end)]
        sample.to_csv(SAMPLE, index=False, float_format="%.1f")
        print(f"{len(sample)} jobs -> {SAMPLE}")
        # Every run of a fixed random choice of keys: enough for the calibration's smoke run.
        keys = np.random.default_rng(0).choice(recurring.key.unique(), SAMPLE_KEYS, replace=False)
        few = recurring[recurring.key.isin(keys)]
        few.to_csv(SAMPLE_RECURRING, index=False, float_format="%.1f")
        print(f"{len(few)} runs of {SAMPLE_KEYS} keys -> {SAMPLE_RECURRING}")


if __name__ == "__main__":
    main()
