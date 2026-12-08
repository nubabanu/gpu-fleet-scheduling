# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import heapq
import logging

import numpy as np
import pytest

from fleetsim.cluster import Cluster
from fleetsim.policies import AwareGreedy, BlindFifo, Migrating
from fleetsim.simulator import Job, Simulator
from fleetsim.speeds import SpeedTable


def two_types(slow: float = 0.25) -> SpeedTable:
    """Profile 0 is 4x faster on type 1; type 0 is the slow one."""
    return SpeedTable(("p",), ("p",), np.array([[slow, 1.0]]))


def test_runtime_is_work_over_speed() -> None:
    jobs = [Job(0, 0.0, 100.0, ((1, 100),))]
    Simulator(Cluster([1, 0]), two_types(), jobs, AwareGreedy(), window=(0.0, 1.0)).run()
    assert jobs[0].gtype == 0 and jobs[0].end == pytest.approx(400.0)


def test_fifo_matches_the_exact_recursion_for_a_multi_server_queue() -> None:
    """Kiefer-Wolfowitz: in FIFO M/M/c each job starts when the earliest server is free."""
    rng = np.random.default_rng(3)
    arrivals = np.cumsum(rng.exponential(30.0, 3000))
    service = rng.exponential(100.0, 3000)
    free = [0.0] * 4
    expected = []
    for a, s in zip(arrivals, service, strict=True):
        start = max(float(a), heapq.heappop(free))
        expected.append(start - float(a))
        heapq.heappush(free, start + float(s))
    jobs = [Job(i, float(a), float(s), ((1, 100),)) for i, (a, s) in enumerate(zip(arrivals, service, strict=True))]
    one_type = SpeedTable(("p",), ("p",), np.ones((1, 1)))
    Simulator(Cluster([4]), one_type, jobs, BlindFifo(0), window=(0.0, float(arrivals[-1]))).run()
    assert np.allclose([float(j.start) - j.submit for j in jobs if j.start is not None], expected, atol=1e-9)


def test_utilisation_integral() -> None:
    jobs = [Job(0, 0.0, 50.0, ((1, 50),))]
    sim = Simulator(Cluster([0, 2]), two_types(), jobs, AwareGreedy(), window=(0.0, 100.0)).run()
    # half a GPU of two, busy for 50 of 100 seconds
    assert sim.used_area[1] / (sim.cluster.capacity[1] * 100.0) == pytest.approx(0.125)


def test_migration_pays_the_restore_cost_and_keeps_progress() -> None:
    # job A starts on the slow type because the fast GPU is taken by B; B ends at 10, A moves at its next check
    a = Job(0, 0.0, 100.0, ((1, 100),))
    b = Job(1, 0.0, 10.0, ((1, 100),))
    policy = Migrating(AwareGreedy(), cost=5.0, every=0.0)
    Simulator(Cluster([1, 1]), two_types(), [b, a], policy, window=(0.0, 1.0)).run()
    assert a.migrations == 1 and a.gtype == 1
    # 10 s on the slow type at 0.25 -> 2.5 done, 97.5 left; 5 s restore; then 97.5 s at speed 1
    assert a.end == pytest.approx(10.0 + 5.0 + 97.5)


def test_network_delay_defaults_off_and_stalls_a_job_that_spans_gpus() -> None:
    """The flat model finishes at work/speed. A positive delay is extra time, not a new speed."""
    speeds = SpeedTable(("p",), ("p",), np.ones((1, 1)))
    demand = ((2, 100),)

    def run(network_delay: float | None = None) -> Job:
        job = Job(0, 0.0, 100.0, demand)
        if network_delay is None:
            Simulator(Cluster([2]), speeds, [job], AwareGreedy(), window=(0.0, 1.0)).run()
        else:
            Simulator(Cluster([2]), speeds, [job], AwareGreedy(), window=(0.0, 1.0), network_delay=network_delay).run()
        return job

    plain = run()
    assert plain.start == pytest.approx(0.0)
    assert plain.end == pytest.approx(100.0)  # unchanged from work / speed, the delay left off
    assert run(0.0).end == pytest.approx(plain.end)
    stalled = run(15.0)
    assert stalled.start == pytest.approx(0.0)  # placed at once; the stall is before progress
    assert stalled.end == pytest.approx(115.0)
    assert stalled.end is not None and plain.end is not None and stalled.end > plain.end
    alone = Job(0, 0.0, 100.0, ((1, 100),))
    Simulator(Cluster([1]), speeds, [alone], AwareGreedy(), window=(0.0, 1.0), network_delay=15.0).run()
    assert alone.end == pytest.approx(100.0)  # one GPU has no fabric to wait on


def test_cost_aware_migration_skips_moves_that_do_not_pay() -> None:
    a = Job(0, 0.0, 100.0, ((1, 100),))
    b = Job(1, 0.0, 390.0, ((1, 100),))  # frees the fast GPU at 390, when A has 2.5 work (10 s here) left
    policy = Migrating(AwareGreedy(), cost=60.0, every=0.0)
    Simulator(Cluster([1, 1]), two_types(), [b, a], policy, window=(0.0, 1.0)).run()
    assert a.migrations == 0 and a.end == pytest.approx(400.0)
    a2, b2 = Job(0, 0.0, 100.0, ((1, 100),)), Job(1, 0.0, 390.0, ((1, 100),))
    always = Migrating(AwareGreedy(), cost=60.0, cost_aware=False, every=0.0)
    Simulator(Cluster([1, 1]), two_types(), [b2, a2], always, window=(0.0, 1.0)).run()
    assert a2.migrations == 1 and a2.end == pytest.approx(390.0 + 60.0 + 2.5)  # later than staying


def test_cost_aware_migration_counts_network_delay_on_multi_gpu_moves() -> None:
    # At t = 35 the blocker frees type 1. Job A has 5 work left (20 s on type 0); moving costs
    # 5 s checkpoint + 15 s network_delay + 5 s runtime = 25 s, so cost-aware migration stays put.
    b = Job(0, 0.0, 20.0, ((2, 100),))
    a = Job(1, 0.0, 10.0, ((2, 100),))
    policy = Migrating(AwareGreedy(), cost=5.0, every=0.0)
    Simulator(Cluster([2, 2]), two_types(), [b, a], policy, window=(0.0, 1.0), network_delay=15.0).run()
    assert a.migrations == 0 and a.gtype == 0 and a.end == pytest.approx(55.0)
    # With 10 work left at t = 35 (40 s on type 0 vs 5 + 15 + 10 = 30 s after moving), the move pays.
    b2 = Job(0, 0.0, 20.0, ((2, 100),))
    a2 = Job(1, 0.0, 15.0, ((2, 100),))
    policy2 = Migrating(AwareGreedy(), cost=5.0, every=0.0)
    Simulator(Cluster([2, 2]), two_types(), [b2, a2], policy2, window=(0.0, 1.0), network_delay=15.0).run()
    assert a2.migrations == 1 and a2.gtype == 1 and a2.end == pytest.approx(65.0)


def test_sharing_slowdown_defaults_off_and_warns_once_when_isolated(caplog: pytest.LogCaptureFixture) -> None:
    speeds = SpeedTable(("p",), ("p",), np.ones((1, 1)))
    jobs = [
        Job(0, 0.0, 100.0, ((1, 30),)),
        Job(1, 10.0, 100.0, ((1, 30),)),
        Job(2, 20.0, 100.0, ((1, 30),)),
    ]
    with caplog.at_level(logging.WARNING, logger="fleetsim.simulator"):
        sim = Simulator(Cluster([1]), speeds, jobs, AwareGreedy(), window=(0.0, 1.0)).run()
    assert [j.end for j in jobs] == [pytest.approx(100.0), pytest.approx(110.0), pytest.approx(120.0)]
    assert sim.shared_gpu_placements == 2
    assert len(caplog.records) == 1
    assert "isolated" in caplog.records[0].message

    with pytest.raises(ValueError, match="non-negative"):
        Simulator(Cluster([1]), speeds, [], AwareGreedy(), window=(0.0, 1.0), sharing_slowdown=-0.1)


def test_sharing_slowdown_recomputes_rates_as_cotenants_join_and_leave(caplog: pytest.LogCaptureFixture) -> None:
    speeds = SpeedTable(("p",), ("p",), np.ones((1, 1)))
    # Job A runs solo for [0, 20] (20 work done, 80 left). At t = 20 job B joins the same GPU,
    # cutting both rates to 1 / (1 + 0.5) = 2/3. B finishes its 40 work at t = 20 + 60 = 80,
    # during which A completes 40 work (40 left). A then resumes solo at rate 1 and finishes at 120.
    a = Job(0, 0.0, 100.0, ((1, 50),))
    b = Job(1, 20.0, 40.0, ((1, 50),))
    with caplog.at_level(logging.WARNING, logger="fleetsim.simulator"):
        sim = Simulator(Cluster([1]), speeds, [a, b], AwareGreedy(), window=(0.0, 1.0), sharing_slowdown=0.5).run()
    assert b.end == pytest.approx(80.0)
    assert a.end == pytest.approx(120.0)
    assert sim.shared_gpu_placements == 1
    assert len(caplog.records) == 0

    # A solo fractional job is never slowed down.
    alone = Job(0, 0.0, 100.0, ((1, 50),))
    sim_alone = Simulator(Cluster([1]), speeds, [alone], AwareGreedy(), window=(0.0, 1.0), sharing_slowdown=0.5).run()
    assert alone.end == pytest.approx(100.0)
    assert sim_alone.shared_gpu_placements == 0


def test_sharing_slowdown_scales_with_three_cotenants_and_migration() -> None:
    # Three co-located jobs with sharing_slowdown=0.5 run at rate 1 / (1 + 0.5 * 2) = 0.5.
    speeds = SpeedTable(("p",), ("p",), np.ones((1, 1)))
    three = [Job(i, 0.0, 30.0, ((1, 30),)) for i in range(3)]
    sim = Simulator(Cluster([1]), speeds, three, AwareGreedy(), window=(0.0, 1.0), sharing_slowdown=0.5).run()
    assert all(j.end == pytest.approx(60.0) for j in three)
    assert sim.shared_gpu_placements == 2

    # Two fractional jobs share slow type 0 (speed 0.5, sharing_slowdown=1.0 -> rate 0.25 each)
    # while a blocker holds fast type 1 (speed 1.0) until t = 20. At t = 20 job 0 migrates to
    # type 1 (5 s restore); job 1 stays on type 0 because sharing type 1 would also run at 0.5,
    # and its solo rate on type 0 immediately rebounds to 0.5.
    # Both did 20 * 0.25 = 5 work by t = 20 (95 left).
    # Job 0 finishes on type 1 at 20 + 5 + 95 / 1.0 = 120.
    # By t = 120 job 1 has done 100 * 0.5 = 50 work (45 left), then moves to now-free type 1
    # and finishes at 120 + 5 + 45 / 1.0 = 170.
    a = Job(0, 0.0, 100.0, ((1, 50),))
    b = Job(1, 0.0, 100.0, ((1, 50),))
    blocker = Job(2, 0.0, 20.0, ((1, 100),))
    policy = Migrating(AwareGreedy(), cost=5.0, every=0.0)
    Simulator(
        Cluster([1, 1]), two_types(slow=0.5), [blocker, a, b], policy, window=(0.0, 1.0), sharing_slowdown=1.0
    ).run()
    assert a.migrations == 1 and a.gtype == 1 and a.end == pytest.approx(120.0)
    assert b.migrations == 1 and b.gtype == 1 and b.end == pytest.approx(170.0)

    # With job 1 pinned to type 0, it stays solo on type 0 from t = 20 onward and finishes at 210.
    a2 = Job(0, 0.0, 100.0, ((1, 50),))
    b2 = Job(1, 0.0, 100.0, ((1, 50),), pinned=0)
    blocker2 = Job(2, 0.0, 20.0, ((1, 100),))
    policy2 = Migrating(AwareGreedy(), cost=5.0, every=0.0)
    Simulator(
        Cluster([1, 1]), two_types(slow=0.5), [blocker2, a2, b2], policy2, window=(0.0, 1.0), sharing_slowdown=1.0
    ).run()
    assert a2.migrations == 1 and a2.gtype == 1 and a2.end == pytest.approx(120.0)
    assert b2.migrations == 0 and b2.gtype == 0 and b2.end == pytest.approx(210.0)


def test_sample_counts_blocked_jobs_past_the_old_queue_limit() -> None:
    """A blocked job after the first 2000 queued jobs is still counted.

    The sampler used to walk only queue[:2000]. Omitting that tail must fail this test.
    """
    old_limit = 2000
    cluster = Cluster([2])
    # 75% on each GPU: 50% free in total, and no GPU has 40% left, so a 40% job is blocked.
    assert cluster.place(((1, 75),), 0) is not None
    assert cluster.place(((1, 75),), 0) is not None
    blocked = ((1, 40),)
    too_big = ((1, 100),)
    tail = Job(old_limit, 0.0, 1.0, blocked)
    assert tail.size <= cluster.free_total[0]
    assert cluster.fits(tail.demand, 0) is False
    speeds = SpeedTable(("p",), ("p",), np.ones((1, 1)))
    sim = Simulator(cluster, speeds, [], BlindFifo(0), window=(0.0, 1.0))
    sim.queue.append(Job(0, 0.0, 1.0, blocked))
    sim.queue.extend(Job(i, 0.0, 1.0, too_big) for i in range(1, old_limit))
    sim.queue.append(tail)
    sim._sample()
    assert sim.samples[-1].queued == old_limit + 1
    assert sim.samples[-1].blocked == 2
