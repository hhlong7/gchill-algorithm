import glob
import pytest
from policies.gchill import alone, fastest, upward_rank
from table import table
from workloads.format import Kernel, load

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