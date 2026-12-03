import glob
import pytest
from dram.arbiter import allocate_priority
from table import table
from workloads.format import Kernel, load
from sim.view import View
from policies.gchill import Gchill, alone, bw_order, choose, dispatch, fastest, traffic, upward_rank, widen

TABLE = table.load()
GEMM = {"m": 256, "n": 256, "k": 256}

#the accelerator computes this gemm in 20 us, but its 2.69 MB take 140 us at 19.2 GB/s
def test_alone_is_the_longer_of_compute_and_dram():
    k = Kernel(0, "gemm", GEMM)
    assert alone(k, TABLE, 19.2)[("accel", 1)] == pytest.approx(2686956 / 19.2)
    assert alone(k, TABLE, 1e9)[("accel", 1)] == pytest.approx(20351)

def test_only_what_the_table_has():
    assert ("accel", 1) not in alone(Kernel(0, "potrf", {"b": 256}), TABLE, 19.2)
    assert list(alone(Kernel(0, "reduce", {"n": 100352}), TABLE, 19.2)) == [("cpu", 1)]

def test_fastest():
    assert fastest({("cpu", 1): 10, ("cpu", 4): 4, ("accel", 1): 3}) == ("accel", 1)
    assert fastest({("cpu", 1): 10, ("cpu", 4): 4, ("accel", 1): 5}) == ("cpu", 4)
    assert fastest({("cpu", 1): 10, ("cpu", 2): 10}) == ("cpu", 1)

#0 -> 1 -> 3 and 0 -> 2 -> 3. the long way is through 2: 5 + 20 + 1
def test_upward_rank_by_hand():
    ks = [Kernel(0, "gemm", GEMM), Kernel(1, "gemm", GEMM, (0,)), Kernel(2, "gemm", GEMM, (0,)),
          Kernel(3, "gemm", GEMM, (1, 2))]
    assert upward_rank(ks, {0: 5, 1: 10, 2: 20, 3: 1}) == {0: 26, 1: 11, 2: 21, 3: 1}

#every kernel of every workload has somewhere to run, and a parent always ranks above its children
def test_the_whole_suite():
    for path in glob.glob("data/workloads/*.json"):
        kernels = load(path).kernels
        times = {k.id: alone(k, TABLE, 19.2) for k in kernels}
        rank = upward_rank(kernels, {kid: t[fastest(t)] for kid, t in times.items()})
        assert all(rank[d] > rank[k.id] for k in kernels for d in k.deps)

#the accelerator is fastest (5) but busy until 20. a free core finishes at 10, but only if it moves no more bytes
def test_switch_only_if_it_moves_no_more_bytes():
    times = {("cpu", 1): 10, ("accel", 1): 5}
    at, free = {"cpu": 0, "accel": 20}, {"cpu": 1, "accel": 0}
    assert choose(times, {"cpu": 100, "accel": 100}, at, free) == ("cpu", 1, 10)
    assert choose(times, {"cpu": 101, "accel": 100}, at, free) == ("accel", 1, 25)

#the accelerator would finish at 25. 4 free cores finish at 12, 1 free core only at 40
def test_the_cpu_is_judged_on_the_free_cores():
    times, nbytes = {("cpu", 1): 40, ("cpu", 4): 12, ("accel", 1): 5}, {"cpu": 1, "accel": 6}
    at = {"cpu": 0, "accel": 20}
    assert choose(times, nbytes, at, {"cpu": 4, "accel": 0}) == ("cpu", 4, 12)
    assert choose(times, nbytes, at, {"cpu": 1, "accel": 0}) == ("accel", 1, 25)
    assert dispatch([0], {0: times}, {0: nbytes}, 0, [], 20) == [(0, "cpu", 4)]

#kernel 1 saves 6 with a 2nd core, kernel 2 only 1. then kernel 1 gains nothing from a 3rd
def test_widen_gives_cores_to_who_gains_most():
    times = {1: {("cpu", 1): 10, ("cpu", 2): 4, ("cpu", 3): 4}, 2: {("cpu", 1): 10, ("cpu", 2): 9}}
    assert widen([[1, "cpu", 1], [2, "cpu", 1]], times, 1) == [[1, "cpu", 2], [2, "cpu", 1]]
    assert widen([[1, "cpu", 1], [2, "cpu", 1]], times, 2) == [[1, "cpu", 2], [2, "cpu", 2]]

#slower on 3 cores than on 2, but 4 is the best
def test_widen_looks_past_a_slower_core_count():
    times = {1: {("cpu", 1): 526, ("cpu", 2): 285, ("cpu", 3): 295, ("cpu", 4): 173}}
    assert widen([[1, "cpu", 1]], times, 3) == [[1, "cpu", 4]]

#2 gemms and a potrf, everything free: the 1st gemm takes the accelerator, the 2nd waits for it
#(a core would move more bytes), the potrf takes a core and then the 3 left over
def test_dispatch():
    gemm, potrf = {("cpu", 1): 10, ("accel", 1): 2}, {("cpu", 1): 8, ("cpu", 2): 5, ("cpu", 3): 4, ("cpu", 4): 3}
    times = {0: gemm, 1: gemm, 2: potrf}
    nbytes = {0: {"cpu": 9, "accel": 5}, 1: {"cpu": 9, "accel": 5}, 2: {"cpu": 1}}
    assert dispatch([0, 1, 2], times, nbytes, 0, [], None) == [(0, "accel", 1), (2, "cpu", 4)]
    assert dispatch([0, 1, 2], times, nbytes, 0, [7, 7, 7, 7], 3) == []

def test_traffic():
    assert traffic(Kernel(0, "gemm", GEMM), TABLE) == {"cpu": 1813440, "accel": 2686956}
    assert list(traffic(Kernel(0, "potrf", {"b": 256}), TABLE)) == ["cpu"]

#kernel 0 = a gemm on the accelerator (wants 132 GB/s), 1 and 2 = the same gemm on 1 core each (2.9 GB/s)
#smallest first: both cores get all they want and the accelerator gets the rest. accelerator first: the cores get 0
def test_bw_order_smallest_demand_first():
    demands = {0: 132.0, 1: 2.9, 2: 2.9}
    assert bw_order(demands) == [1, 2, 0]
    assert allocate_priority(demands, bw_order(demands), 19.2) == pytest.approx({0: 13.4, 1: 2.9, 2: 2.9})
    assert allocate_priority(demands, [0, 1, 2], 19.2) == {0: 19.2, 1: 0, 2: 0}


#run a whole dag on the view. no dram sharing here: every kernel just takes its time alone
def run(kernels, policy=None):
    view, policy, done, started = View(kernels, TABLE), policy or Gchill(), set(), []
    policy.on_submit(kernels, view)
    waiting = list(kernels)
    while len(done) < len(kernels):
        for k in [k for k in waiting if done.issuperset(k.deps)]:
            waiting.remove(k)
            policy.on_queued(k, view)
        for k, resource, cores in policy.pick(view):
            view.start(k, resource, cores) #raises if the resource isn't free
            started.append((k.id, resource, cores))
        time = {kid: alone(r.kernel, TABLE, view.peak_bw)[(r.resource, r.cores)] for kid, r in view.running.items()}
        step = min(r.left * time[kid] for kid, r in view.running.items())
        view.now += step
        for kid, r in list(view.running.items()):
            r.left -= step / time[kid]
            if r.left < 1e-9:
                view.finish(kid)
                done.add(kid)
    return view.now, started

#potrf 0, then gemm 1. the potrf gets 3 cores (a 4th makes it slower), then the gemm goes to the accelerator
def test_gchill_runs_a_small_dag():
    ks = (Kernel(0, "potrf", {"b": 256}), Kernel(1, "gemm", GEMM, (0,)))
    end, started = run(ks)
    assert started == [(0, "cpu", 3), (1, "accel", 1)]
    assert end == pytest.approx(alone(ks[0], TABLE, 19.2)[("cpu", 3)] + alone(ks[1], TABLE, 19.2)[("accel", 1)])

#every kernel of every workload runs exactly once, and nothing finishes before its longest path
def test_gchill_finishes_every_workload():
    for path in glob.glob("data/workloads/*.json"):
        kernels = load(path).kernels
        end, started = run(kernels)
        assert sorted(kid for kid, _, _ in started) == sorted(k.id for k in kernels)
        times = {k.id: alone(k, TABLE, 19.2) for k in kernels}
        assert end >= max(upward_rank(kernels, {kid: min(t.values()) for kid, t in times.items()}).values()) - 1e-3

#same gemm on the accelerator (132 GB/s) and on 1 core (2.9 GB/s): the core is served first
def test_gchill_bw_order():
    ks = (Kernel(0, "gemm", GEMM), Kernel(1, "gemm", GEMM))
    view = View(ks, TABLE)
    view.start(ks[0], "accel", 1)
    view.start(ks[1], "cpu", 1)
    assert Gchill().bw_order(view) == [1, 0]