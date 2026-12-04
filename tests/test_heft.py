import math
import random
import pytest
from saga import Network, TaskGraph
from saga.schedulers import HeftScheduler
from backend.replay import replay
from policies.heft import Heft, earliest_gap, plan, upward_rank
from table import table as ktable
from workloads.format import Kernel, Workload, load

PROCS = [("cpu", 0), ("cpu", 1), ("cpu", 2), ("cpu", 3), ("accel", 0)]


#a random dag with one entry (0) and one exit (n - 1), as SAGA wants: every other kernel has a parent before it,
#and every kernel without a child feeds the exit
def random_dag(n, seed):
    rng = random.Random(seed)
    deps = {0: ()}
    for i in range(1, n - 1):
        deps[i] = tuple(sorted(rng.sample(range(i), rng.randint(1, min(3, i)))))
    has_child = {d for ds in deps.values() for d in ds}
    deps[n - 1] = tuple(i for i in range(n - 1) if i not in has_child)
    gemm = {"m": 1, "n": 1, "k": 1}
    return [Kernel(i, "gemm", gemm, deps[i]) for i in range(n)], [rng.uniform(1, 100) for _ in range(n)]


def name(p):
    return f"{p[0]}{p[1]}" if p[0] == "cpu" else "accel"


#SAGA's HEFT on the same dag and costs (related machines: time = cost / speed, no communication)
#-> {kernel id: (processor name, start, end)}
def saga_heft(kernels, cost, speed):
    network = Network.create(nodes=[(name(p), speed[p]) for p in PROCS],
                             edges=[(name(a), name(b), math.inf) for a in PROCS for b in PROCS])
    graph = TaskGraph.create(tasks=[(str(k.id), cost[k.id]) for k in kernels],
                             dependencies=[(str(d), str(k.id)) for k in kernels for d in k.deps])
    schedule = HeftScheduler().schedule(network, graph)
    return {int(t.name): (t.node, t.start, t.end) for tasks in schedule.mapping.values() for t in tasks}


#the check from final_plan phase 8: our heft gives SAGA's schedule. the cores get slightly different speeds so
#no two processors ever tie (SAGA keeps its nodes in a set, so it breaks ties between equal cores at random)
@pytest.mark.parametrize("seed", range(20))
def test_same_schedule_as_saga(seed):
    kernels, cost = random_dag(random.Random(seed).randint(10, 80), seed)
    speed = dict(zip(PROCS, [1.0, 1.1, 1.2, 1.3, 4.0]))
    w = {k.id: {p: cost[k.id] / speed[p] for p in PROCS} for k in kernels}
    ours, theirs = plan(kernels, w), saga_heft(kernels, cost, speed)
    for kid, (p, start, end) in ours.items():
        assert name(p) == theirs[kid][0], kid
        assert start == pytest.approx(theirs[kid][1], rel=1e-9, abs=1e-9), kid
    assert max(e for _, _, e in ours.values()) == pytest.approx(max(e for _, _, e in theirs.values()), rel=1e-12)


#rank = mean over the processors that can run it + the largest child rank: a gemm averages 4 cores and the
#accelerator, a kernel that only runs on the cpu averages the cores
def test_upward_rank():
    ks = [Kernel(0, "gemm", {}), Kernel(1, "potrf", {}, (0,))]
    w = {0: {**{p: 10.0 for p in PROCS[:4]}, ("accel", 0): 5.0}, 1: {p: 7.0 for p in PROCS[:4]}}
    rank = upward_rank(ks, w)
    assert rank[1] == 7.0
    assert rank[0] == pytest.approx((4 * 10 + 5) / 5 + 7)


#insertion: a short kernel fills an idle gap, a long one goes after the last slot
def test_earliest_gap():
    slots = [(0, 10), (30, 40)]
    assert earliest_gap(slots, 0, 5) == 10
    assert earliest_gap(slots, 0, 25) == 40
    assert earliest_gap(slots, 12, 18) == 12
    assert earliest_gap([], 7, 3) == 7


#with no dram traffic the plan's standalone times are exact, so every kernel ends when heft planned it
@pytest.mark.parametrize("path", ["data/workloads/cholesky_8x512.json", "data/workloads/mix_resnet50_bert_b1.json"])
def test_runs_exactly_as_planned_without_contention(path):
    table = {key: dict(row, dram_bytes=0) for key, row in ktable.load().items()}
    w = load(path)
    policy = Heft()
    ran = replay(w, policy, table).ran
    for kid, (p, start, end) in policy.plan.items():
        assert ran[kid][3] == pytest.approx(end, rel=1e-9, abs=1e-6), kid