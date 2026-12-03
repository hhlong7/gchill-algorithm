import glob
import pytest
from policies.gchill import alone
from policies.multiheft import MultiHeft, plan, slot
from sim.view import View
from table import table
from tests.test_gchill import run
from workloads.format import Kernel, load

TABLE = table.load()
GEMM = {"m": 256, "n": 256, "k": 256}

#core 0 is busy until 10. core 1 is busy 0-4 and 8-12, so it has a gap of 4
def test_slot():
    busy = {0: [(0, 10)], 1: [(0, 4), (8, 12)]}
    assert slot(busy, [0, 1], 1, 0, 4) == (4, [1]) #fits in the gap
    assert slot(busy, [0, 1], 1, 0, 5) == (10, [0]) #too long for the gap
    assert slot(busy, [0, 1], 2, 0, 1) == (12, [0, 1]) #needs both cores at once

#2 gemms: the 1st takes the accelerator (done at 2). the 2nd would be done at 4 there, at 3 on 4 cores
def test_a_busy_accelerator_means_4_cores():
    ks = (Kernel(0, "gemm", GEMM), Kernel(1, "gemm", GEMM))
    times = {("cpu", 1): 10, ("cpu", 4): 3, ("accel", 1): 2}
    assert plan(ks, {0: times, 1: times}) == {0: ("accel", ["accel"], 0.0, 2.0), 1: ("cpu", [0, 1, 2, 3], 0.0, 3.0)}

#normal heft is the same thing with the 1-core times only: the 2nd gemm waits for the accelerator
def test_one_core_is_normal_heft():
    ks = (Kernel(0, "gemm", GEMM), Kernel(1, "gemm", GEMM))
    times = {("cpu", 1): 10, ("accel", 1): 2}
    assert plan(ks, {0: times, 1: times})[1] == ("accel", ["accel"], 2.0, 4.0)

#on every workload: a kernel starts after its parents, and a lane never has 2 kernels at once
def test_every_plan_is_possible():
    for path in glob.glob("data/workloads/*.json"):
        kernels = load(path).kernels
        out = plan(kernels, {k.id: alone(k, TABLE, 19.2) for k in kernels})
        assert all(out[d][3] <= out[k.id][2] for k in kernels for d in k.deps)
        for lane in [0, 1, 2, 3, "accel"]:
            slots = sorted((start, end) for _, lanes, start, end in out.values() if lane in lanes)
            assert all(a[1] <= b[0] for a, b in zip(slots, slots[1:]))


#3 equal gemms: 0 on the accelerator, 1 on 4 cores, 2 on the accelerator after 0
#2 is ready before 0, but it keeps its place in the plan and waits
def test_the_planned_order_is_kept():
    ks = tuple(Kernel(i, "gemm", GEMM) for i in range(3))
    view, heft = View(ks, TABLE), MultiHeft()
    heft.on_submit(ks, view)
    assert heft.queues == {0: [1], 1: [1], 2: [1], 3: [1], "accel": [0, 2]}
    heft.on_queued(ks[2], view)
    heft.on_queued(ks[1], view)
    assert heft.pick(view) == [(ks[1], "cpu", 4)]
    view.start(ks[1], "cpu", 4)
    heft.on_queued(ks[0], view)
    assert heft.pick(view) == [(ks[0], "accel", 1)]

#with no dram sharing every workload ends exactly when the plan says, with every kernel on its planned cores
def test_the_run_matches_the_plan():
    for path in glob.glob("data/workloads/*.json"):
        kernels, heft = load(path).kernels, MultiHeft()
        end, started = run(kernels, heft)
        assert end == pytest.approx(max(p[3] for p in heft.plan.values()))
        assert sorted(started) == sorted((kid, p[0], len(p[1])) for kid, p in heft.plan.items())