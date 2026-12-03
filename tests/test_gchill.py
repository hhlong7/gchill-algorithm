import glob
import pytest
from policies.gchill import alone, fastest, upward_rank
from table import table
from workloads.format import Kernel, load
from policies.gchill import alone, choose, dispatch, fastest, traffic, upward_rank, widen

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
    at, free = {"cpu": 0, "accel": 20}, {"cpu": True, "accel": False}
    assert choose(times, {"cpu": 100, "accel": 100}, at, free) == ("cpu", 10)
    assert choose(times, {"cpu": 101, "accel": 100}, at, free) == ("accel", 25)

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