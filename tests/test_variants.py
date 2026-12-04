from policies.variants import FairDram, NoBytes, NoRank, NoSwitch, OneCore
from policies.gchill import Gchill
from sim.view import View
from table import table
from workloads.format import Kernel

TABLE = table.load()
FFN = ("gemm", {"m": 128, "n": 768, "k": 3072}) #bert's big gemm: the accelerator moves 6x the cpu's bytes
ATT = ("bgemm", {"b": 12, "m": 128, "n": 128, "k": 64}) #bert's attention: the cpu moves more bytes
POTRF = ("potrf", {"b": 256})

#the first decision when all these kernels are ready: [(id, resource, cores)]
def first(policy, *kinds):
    kernels = tuple(Kernel(i, t, s) for i, (t, s) in enumerate(kinds))
    view, policy = View(kernels, TABLE, peak_bw=38.4), policy()
    policy.on_submit(kernels, view)
    for k in kernels:
        policy.on_queued(k, view)
    return [(k.id, resource, cores) for k, resource, cores in policy.pick(view)]

#the accelerator is taken: gchill gives the 2nd one 4 cores, without the switch it waits
def test_no_switch():
    assert first(Gchill, FFN, FFN) == [(0, "accel", 1), (1, "cpu", 4)]
    assert first(NoSwitch, FFN, FFN) == [(0, "accel", 1)]

#5 in a row on the accelerator take 5 x 41 = 205 us, 4 cores need 173 us but move more bytes
def test_no_bytes():
    assert first(Gchill, *[ATT] * 5) == [(0, "accel", 1)]
    assert first(NoBytes, *[ATT] * 5) == [(0, "accel", 1), (4, "cpu", 4)]

#the 2nd core saves 53 of 360 us, the 3rd 3 more, a 4th makes it slower
def test_one_core():
    assert first(Gchill, POTRF) == [(0, "cpu", 3)]
    assert first(OneCore, POTRF) == [(0, "cpu", 1)]

#one accelerator, the small gemm is ready first: gchill starts the long one, NoRank the first one
def test_no_rank():
    assert first(Gchill, ATT, FFN)[0] == (1, "accel", 1)
    assert first(NoRank, ATT, FFN)[0] == (0, "accel", 1)

#no bw_order = the loop shares the dram fairly
def test_fair_dram():
    assert FairDram().bw_order is None and Gchill().bw_order is not None