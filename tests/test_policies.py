import glob
import pytest
from dram.arbiter import allocate_priority
from dram.loss_curve import CHANNELS, delivered_fraction
from policies.gchill import Gchill, alone, choose, dispatch, fastest, upward_rank, widen
from policies.multiheft import plan, slot
from policies.variants import FairDram, NoBytes, NoRank, NoSwitch, OneCore
from backend.view import View
from table import table

from workloads.format import Kernel, load
from backend.replay import replay

import random
from policies.heft import earliest_gap, upward_rank as heft_upward_rank

from pytest import approx
from policies.eshcs import critical_path, earliest_start, successor_rank, successors, urgency



TABLE = table.load()
GEMM = {"m": 256, "n": 256, "k": 256}
FFN = ("gemm", {"m": 128, "n": 768, "k": 3072}) #bert's big gemm: the accelerator moves 6x the cpu's bytes
ATT = ("bgemm", {"b": 12, "m": 128, "n": 128, "k": 64}) #bert's attention: the cpu moves more bytes
POTRF = ("potrf", {"b": 256})


#gchill

def test_fastest():
    assert fastest({("cpu", 1): 10, ("cpu", 4): 4, ("accel", 1): 3}) == ("accel", 1)
    assert fastest({("cpu", 1): 10, ("cpu", 4): 4, ("accel", 1): 5}) == ("cpu", 4)
    assert fastest({("cpu", 1): 10, ("cpu", 2): 10}) == ("cpu", 1)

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

#the accelerator is fastest, 5, but busy until 20. a free core finishes at 10, but only if it moves no more bytes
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

#same gemm on the accelerator (132 GB/s) and on 1 core (2.9 GB/s): the core is served first
def test_gchill_bw_order():
    ks = (Kernel(0, "gemm", GEMM), Kernel(1, "gemm", GEMM))
    view = View(ks, TABLE)
    view.start(ks[0], "accel", 1)
    view.start(ks[1], "cpu", 1)
    assert Gchill().bw_order(view) == [1, 0]


#dram arbiter

#peak 20, easy numbers: 1 kernel gets 18 in total, 2 get 16, 3 get 14
def loss(n):
    return {1: 0.9, 2: 0.8, 3: 0.7}[n]

def test_everyone_fits():
    assert allocate_priority({1: 5, 2: 6}, [1, 2], 20) == {1: 5, 2: 6}

def test_the_order_decides_who_waits():
    demands = {1: 100, 2: 10}
    assert allocate_priority(demands, [1, 2], 20) == {1: 20, 2: 0}
    assert allocate_priority(demands, [2, 1], 20) == {1: 10, 2: 10}

def test_a_kernel_with_no_bytes_is_not_counted():
    assert allocate_priority({1: 0, 2: 100}, [1, 2], 20, loss) == {1: 0, 2: pytest.approx(18)}

#the real curve: never more than it delivers, never more than a kernel asked for
def test_real_loss_curve():
    demands = {1: 3.0, 2: 10.5, 3: 132.0, 4: 1.0}
    for order in ([1, 2, 3, 4], [3, 1, 2, 4], [4, 2, 1, 3]):
        got = allocate_priority(demands, order, 19.2, delivered_fraction)
        n = sum(bw > 0 for bw in got.values())
        assert sum(got.values()) <= 19.2 * delivered_fraction(n) + 1e-9
        assert all(got[k] <= demands[k] for k in demands)


#variants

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


#multicore heft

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


#table

#every shape of every workload has its rows: cpu on 1-4 cores (elementwise and reduce: 1), gemms on the accelerator too
def test_both_tables_have_every_row():
    for path in ["data/kernel_table.csv", "data/kernel_table_bigsram.csv"]:
        rows = table.load(path)
        for t, s in table.distinct():
            need = [("cpu", c) for c in ((1,) if t in ("elementwise", "reduce") else (1, 2, 3, 4))]
            need += [("accel", 1)] if t in ("gemm", "bgemm") else []
            assert all((t, table.shape_key(s), resource, c) in rows for resource, c in need), (path, t, s)


#dram curve


def test_covers_what_runs_need():
    for ch in CHANNELS:
        for n in range(1, 6):
            delivered_fraction(n, ch)

def test_in_range_and_never_goes_up():
    for ch in CHANNELS:
        f = [delivered_fraction(n, ch) for n in range(1, 9)]
        assert all(0 < x <= 1 for x in f), (ch, f)
        assert all(a >= b for a, b in zip(f, f[1:])), (ch, f)

def test_single_stream_is_absolute():
    for ch in CHANNELS:
        assert 0.84 < delivered_fraction(1, ch) < 0.90


#backend

WORKLOADS = [load(p) for p in sorted(glob.glob("data/workloads/*.json"))]
PEAK = 19.2 #GB/s, 1 channel

#makespan in ms from hhlong7's loop: small accelerator, 1 channel, loss curve on (progress note 12-03)
REFERENCE = {
    "resnet50_b1": (60.27, 59.62), "bert_base_s128_b1": (109.91, 116.42), "cholesky_8x512": (75.80, 83.56),
    "cholesky_16x256": (100.13, 106.98), "lu_8x512": (151.60, 168.49), "mix_resnet50_bert_b1": (154.46, 157.78),
    "mix_2resnet50_2bert_b1": (273.56, 306.83), "mix_bert_cholesky_lu": (302.97, 333.90),
}


#every kernel ran once, after its deps, and no core or the accelerator ever held two kernels at once
def check_schedule(w, ran):
    assert sorted(ran) == sorted(k.id for k in w.kernels)
    for k in w.kernels:
        assert ran[k.id][2] >= k.arrival_ns
        for d in k.deps:
            assert ran[d][3] <= ran[k.id][2] * (1 + 1e-12), (k.id, d)
    events = sorted([(s, 1, res, c) for res, c, s, e, _ in ran.values()] +
                    [(e, 0, res, -c) for res, c, s, e, _ in ran.values()]) #ends before starts at the same time
    used = {"cpu": 0, "accel": 0}
    for _, _, res, c in events:
        used[res] += c
        assert used["cpu"] <= 4 and used["accel"] <= 1

#the loop catches a policy that breaks the rules (checked on the replay: the loop is shared)
class NeverPicks:
    def on_submit(self, kernels, view): pass
    def on_queued(self, kernel, view): pass
    def pick(self, view): return []

class PicksTwice(NeverPicks):
    def on_submit(self, kernels, view): self.ready = []
    def on_queued(self, kernel, view): self.ready.append(kernel)
    def pick(self, view): return [(k, "cpu", 1) for k in self.ready] * 2

def test_rule_breakers_raise():
    w = load("data/workloads/cholesky_8x512.json")
    with pytest.raises(RuntimeError, match="never started"):
        replay(w, NeverPicks(), TABLE)
    with pytest.raises((RuntimeError, ValueError)):
        replay(w, PicksTwice(), TABLE)


#heft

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

#insertion: a short kernel fills an idle gap, a long one goes after the last slot
def test_earliest_gap():
    slots = [(0, 10), (30, 40)]
    assert earliest_gap(slots, 0, 5) == 10
    assert earliest_gap(slots, 0, 25) == 40
    assert earliest_gap(slots, 12, 18) == 12
    assert earliest_gap([], 7, 3) == 7

def test_upward_rank():
    ks = [Kernel(0, "gemm", {}), Kernel(1, "potrf", {}, (0,))]
    w = {0: {**{p: 10.0 for p in PROCS[:4]}, ("accel", 0): 5.0}, 1: {p: 7.0 for p in PROCS[:4]}}
    rank = heft_upward_rank(ks, w)
    assert rank[1] == 7.0
    assert rank[0] == pytest.approx((4 * 10 + 5) / 5 + 7)


#eshcs

def node(kid, deps=(), arrival_ns=0.0):
    return Kernel(kid, "elementwise", {"n": 100 + kid}, tuple(deps), arrival_ns)

#diamond 0 -> {1, 2} -> 3, plus 4 that only depends on 0. times 2, 4, 1, 3, 1 => critical path 9
ET = {0: 2, 1: 4, 2: 1, 3: 3, 4: 1}

def diamond():
    return [node(0), node(1, [0]), node(2, [0]), node(3, [1, 2]), node(4, [0])]

def test_successors():
    assert successors(diamond()) == {0: [1, 2, 4], 1: [3], 2: [3], 3: [], 4: []}

def test_successor_rank():
    assert successor_rank(successors(diamond())) == {0: 1.0, 1: approx(1 / 3), 2: approx(1 / 3), 3: 0.0, 4: 0.0}

def test_earliest_start_and_critical_path():
    est = earliest_start(diamond(), ET)
    assert est == {0: 0, 1: 2, 2: 2, 3: 6, 4: 2}
    assert critical_path(est, ET) == 9

def test_urgency_grows_as_time_runs_out():
    assert urgency(1, 2, 6, now=0) == approx(0.25)
    assert urgency(1, 2, 6, now=4) == approx(0.5)