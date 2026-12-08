# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import numpy as np
import pytest

from fleetsim.cluster import Cluster
from fleetsim.policies import AwareGreedy, AwareLP, AwareWait, BlindBackfill, BlindFifo, RankGreedy
from fleetsim.simulator import Job, Policy, Simulator
from fleetsim.speeds import SpeedTable


def table(rows: list[list[float]]) -> SpeedTable:
    arr = np.array(rows, dtype=float)
    names = tuple(f"p{i}" for i in range(len(arr)))
    return SpeedTable(names, names, arr)


def run(fleet: list[int], speeds: SpeedTable, jobs: list[Job], policy: Policy) -> Simulator:
    return Simulator(Cluster(fleet), speeds, jobs, policy, window=(0.0, 1.0)).run()


def test_greedy_takes_the_fastest_type_for_each_job() -> None:
    speeds = table([[1.0, 0.5], [0.5, 1.0]])  # profile 0 prefers type 0, profile 1 type 1
    jobs = [Job(0, 0.0, 10.0, ((1, 100),), profile=1), Job(1, 0.0, 10.0, ((1, 100),), profile=0)]
    run([1, 1], speeds, jobs, AwareGreedy())
    assert [j.gtype for j in jobs] == [1, 0]


def test_rank_greedy_uses_the_average_ranking_only() -> None:
    speeds = table([[1.0, 0.1], [0.9, 1.0]])  # on average type 0 is faster; profile 1 prefers type 1
    job = Job(0, 0.0, 10.0, ((1, 100),), profile=1)
    run([1, 1], speeds, [job], RankGreedy())
    assert job.gtype == 0


def test_pinned_jobs_stay_on_their_type() -> None:
    speeds = table([[1.0, 0.1]])
    job = Job(0, 0.0, 10.0, ((1, 100),), pinned=1)
    run([1, 1], speeds, [job], AwareGreedy())
    assert job.gtype == 1


def test_strict_fifo_blocks_behind_the_head_but_backfill_does_not() -> None:
    speeds = table([[1.0]])

    def jobs() -> list[Job]:
        return [Job(0, 0.0, 100.0, ((1, 100),)), Job(1, 1.0, 10.0, ((2, 100),)), Job(2, 2.0, 10.0, ((1, 100),))]

    fifo = jobs()
    run([2], speeds, fifo, BlindFifo(0))
    assert fifo[2].start == pytest.approx(110.0)  # waits for the two-GPU job ahead of it
    backfill = jobs()
    run([2], speeds, backfill, BlindBackfill(0))
    assert backfill[2].start == pytest.approx(2.0)


def test_wait_policy_waits_for_a_busy_fast_gpu_when_that_finishes_sooner() -> None:
    speeds = table([[0.1, 1.0]])  # type 1 is ten times faster
    blocker = Job(0, 0.0, 5.0, ((1, 100),))  # holds the fast GPU until t = 5
    job = Job(1, 1.0, 10.0, ((1, 100),))  # 100 s on the slow GPU, 10 s on the fast one
    run([1, 1], speeds, [blocker, job], AwareWait())
    assert job.gtype == 1 and job.start == pytest.approx(5.0)
    blocker2, job2 = Job(0, 0.0, 500.0, ((1, 100),)), Job(1, 1.0, 10.0, ((1, 100),))
    run([1, 1], speeds, [blocker2, job2], AwareWait())
    assert job2.gtype == 0 and job2.start == pytest.approx(1.0)  # waiting 499 s would not pay


def test_wait_policy_counts_network_delay_when_choosing_placement() -> None:
    speeds = table([[0.5, 1.0]])
    # Each fast GPU is 60 % occupied, so ((2, 40),) must span two fast GPUs and pay the 100 s stall,
    # while the empty slow GPU fits both instances on one GPU and finishes at t = 21 instead of 111.
    p0 = Job(0, 0.0, 500.0, ((1, 60),), pinned=1)
    p1 = Job(1, 0.0, 500.0, ((1, 60),), pinned=1)
    job = Job(2, 1.0, 10.0, ((2, 40),))
    Simulator(Cluster([1, 2]), speeds, [p0, p1, job], AwareWait(), window=(0.0, 1.0), network_delay=100.0).run()
    assert job.gtype == 0 and job.end == pytest.approx(21.0)
    # A two-GPU job pays the stall on either type, so start-vs-wait still compares full finish times.
    blocker = Job(0, 0.0, 16.0, ((1, 100),), pinned=1)
    span = Job(1, 1.0, 10.0, ((2, 100),))
    Simulator(Cluster([2, 2]), speeds, [blocker, span], AwareWait(), window=(0.0, 1.0), network_delay=100.0).run()
    assert span.gtype == 0 and span.end == pytest.approx(121.0)  # starting now (120 s) beats waiting (125 s)
    short_blocker = Job(0, 0.0, 6.0, ((1, 100),), pinned=1)
    span2 = Job(1, 1.0, 10.0, ((2, 100),))
    Simulator(
        Cluster([2, 2]), speeds, [short_blocker, span2], AwareWait(), window=(0.0, 1.0), network_delay=100.0
    ).run()
    assert span2.gtype == 1 and span2.start == pytest.approx(6.0) and span2.end == pytest.approx(116.0)
    # Waiting for a slow-type release that still leaves ((2, 40),) spread across two GPUs pays the
    # full 100 s stall there too (finish at t = 169 vs starting now on type 1 and finishing at 111).
    slow_hold0 = Job(0, 0.0, 100.0, ((1, 60),), pinned=0)
    slow_hold1 = Job(1, 0.0, 100.0, ((1, 60),), pinned=0)
    slow_release = Job(2, 0.0, 25.0, ((1, 40),), pinned=0)  # ends at t = 50
    fast_hold0 = Job(3, 0.0, 200.0, ((1, 60),), pinned=1)
    fast_hold1 = Job(4, 0.0, 200.0, ((1, 60),), pinned=1)
    arrive = Job(5, 1.0, 10.0, ((2, 40),))
    Simulator(
        Cluster([2, 2]),
        speeds,
        [slow_hold0, slow_hold1, slow_release, fast_hold0, fast_hold1, arrive],
        AwareWait(),
        window=(0.0, 1.0),
        network_delay=100.0,
    ).run()
    assert arrive.gtype == 1 and arrive.start == pytest.approx(1.0) and arrive.end == pytest.approx(111.0)


def test_lp_prices_send_the_job_that_gains_least_to_the_slow_type() -> None:
    # profile 0 gains 10x from type 1, profile 1 only 1.25x; one fast GPU, one slow GPU
    speeds = table([[0.1, 1.0], [0.8, 1.0]])
    low_gain = Job(0, 0.0, 10.0, ((1, 100),), profile=1)
    high_gain = Job(1, 0.0, 10.0, ((1, 100),), profile=0)
    run([1, 1], speeds, [low_gain, high_gain], AwareLP())
    assert (low_gain.gtype, high_gain.gtype) == (0, 1)
    greedy_low, greedy_high = Job(0, 0.0, 10.0, ((1, 100),), profile=1), Job(1, 0.0, 10.0, ((1, 100),), profile=0)
    run([1, 1], speeds, [greedy_low, greedy_high], AwareGreedy())
    assert (greedy_low.gtype, greedy_high.gtype) == (1, 0)  # first come takes the fast GPU


def test_wait_policy_counts_sharing_slowdown_when_choosing_placement() -> None:
    # Type 1 (speed 1.0) already holds a long 50% tenant; type 0 (speed 0.8) is empty.
    # With sharing_slowdown=0.5, sharing type 1 runs at 1/1.5 = 0.667 (15 s) while solo type 0
    # runs at 0.8 (12.5 s), so AwareWait chooses type 0. At sharing_slowdown=0.0 it chooses type 1.
    speeds = table([[0.8, 1.0]])
    tenant = Job(0, 0.0, 500.0, ((1, 50),), pinned=1)
    arrive = Job(1, 1.0, 10.0, ((1, 50),))
    Simulator(Cluster([1, 1]), speeds, [tenant, arrive], AwareWait(), window=(0.0, 1.0), sharing_slowdown=0.5).run()
    assert arrive.gtype == 0 and arrive.end == pytest.approx(13.5)

    tenant0 = Job(0, 0.0, 500.0, ((1, 50),), pinned=1)
    arrive0 = Job(1, 1.0, 10.0, ((1, 50),))
    Simulator(Cluster([1, 1]), speeds, [tenant0, arrive0], AwareWait(), window=(0.0, 1.0), sharing_slowdown=0.0).run()
    assert arrive0.gtype == 1 and arrive0.end == pytest.approx(11.0)

    # When the tenant on fast type 1 finishes soon (at t = 2), waiting 1 s for solo type 1
    # (finish at 2 + 10 = 12) beats both sharing type 1 now (1 + 15 = 16) and solo type 0 (1 + 12.5 = 13.5).
    short_tenant = Job(0, 0.0, 2.0, ((1, 50),), pinned=1)
    waiter = Job(1, 1.0, 10.0, ((1, 50),))
    Simulator(
        Cluster([1, 1]), speeds, [short_tenant, waiter], AwareWait(), window=(0.0, 1.0), sharing_slowdown=0.5
    ).run()
    assert waiter.gtype == 1 and waiter.start == pytest.approx(2.0) and waiter.end == pytest.approx(12.0)


def test_wait_policy_refreshes_finish_cache_after_same_scan_placement() -> None:
    speeds = table([[0.1, 1.0]])  # type 1 is ten times faster
    # One fast GPU is busy until t = 500; the second fast GPU is free when three jobs arrive at t = 1.
    # `large` populates _finishes[1] with only `blocker`; `short` then takes the free fast GPU and
    # finishes at t = 3; `later` in the same scan must see `short` in _finishes[1] and wait until t = 3
    # instead of falling back to slow type 0 (which would finish at t = 101).
    blocker = Job(0, 0.0, 500.0, ((1, 100),), pinned=1)
    large = Job(1, 1.0, 10.0, ((2, 100),))
    short = Job(2, 1.0, 2.0, ((1, 100),))
    later = Job(3, 1.0, 10.0, ((1, 100),))
    run([1, 2], speeds, [blocker, large, short, later], AwareWait())
    assert short.gtype == 1 and short.start == pytest.approx(1.0)
    assert later.gtype == 1 and later.start == pytest.approx(3.0) and later.end == pytest.approx(13.0)

    # Also verify expected_wait directly after a same-scan placement whose finish time is later than
    # the previously cached job: stale prefix sums would miss the newly placed job's capacity and
    # return inf for a two-GPU waiter instead of waiting until both fast GPUs finish.
    policy = AwareWait()
    blocker2 = Job(0, 0.0, 5.0, ((1, 100),), pinned=1)
    large2 = Job(1, 1.0, 10.0, ((2, 100),))
    medium = Job(2, 1.0, 20.0, ((1, 100),))
    two_gpu = Job(3, 1.0, 10.0, ((2, 100),))
    sim = Simulator(Cluster([1, 2]), speeds, [blocker2], policy, window=(0.0, 1.0))
    sim.now = 0.0
    sim.queue.append(blocker2)
    assert sim.try_start(blocker2, 1)
    sim.now = 1.0
    sim.queue.extend([large2, medium, two_gpu])
    sim.fresh.extend([large2, medium, two_gpu])
    policy.schedule(sim)
    assert medium.gtype == 1 and medium.start == pytest.approx(1.0)
    assert policy.expected_wait(sim, two_gpu, 1) == pytest.approx(20.0)
