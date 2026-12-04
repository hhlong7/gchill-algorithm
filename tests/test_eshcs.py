import glob
import pytest
from pytest import approx
from backend.replay import replay
from policies import make_policy
from policies.eshcs import (Eshcs, allocate_hw, critical_path, earliest_start, knapsack, latest_finish, levels,
                            priorities, successor_rank, successors, urgency)
from backend.view import View
from table.table import shape_key
from workloads.format import Kernel, Workload, load


def node(kid, deps=(), arrival_ns=0.0):
    return Kernel(kid, "elementwise", {"n": 100 + kid}, tuple(deps), arrival_ns)


"""part A"""

#diamond: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3
def test_levels_diamond():
    assert levels([node(0), node(1, [0]), node(2, [0]), node(3, [1, 2])]) == [[0], [1, 2], [3]]


#2 depends on 0 and 1, so it goes after 1 even though 0 -> 2 is a direct edge
def test_levels_skip_edge():
    assert levels([node(0), node(1, [0]), node(2, [0, 1])]) == [[0], [1], [2]]


#{1, 2} saves 40 for a cost of 20, {0, 1} only saves 30
def test_knapsack_picks_the_best_total():
    gain, cost = {0: 10, 1: 20, 2: 20}, {0: 2, 1: 10, 2: 10}
    assert knapsack([0, 1, 2], gain, cost, 20) == {1, 2}
    assert knapsack([0, 1, 2], gain, cost, 0) == set()


#speedups 2, 4, 4, 6 => group sums 2, 8, 6, so group [1, 2] goes first
def test_allocate_whole_groups_biggest_speedup_first():
    groups = [[0], [1, 2], [3]]
    w_sw, w_hw = {0: 10, 1: 40, 2: 40, 3: 12}, {0: 5, 1: 10, 2: 10, 3: 2}
    assert allocate_hw(groups, w_sw, w_hw, 20) == {1, 2}
    #5 left after [1, 2] => [3] fits too, then [0] (cost 5) doesn't fit in the 3 left
    assert allocate_hw(groups, w_sw, w_hw, 25) == {1, 2, 3}


#group too big => the ilp picks {1, 2} (saves 40), going by speedup would pick {0, 1} (saves 30)
def test_allocate_ilp_when_group_doesnt_fit():
    assert allocate_hw([[0, 1, 2]], {0: 12, 1: 30, 2: 30}, {0: 2, 1: 10, 2: 10}, 20) == {1, 2}


#ilp takes 0 from the first group (3 left), then the greedy fill takes 2 (cost 2)
def test_allocate_greedy_fill_after_ilp():
    assert allocate_hw([[0, 1], [2]], {0: 30, 1: 28, 2: 4}, {0: 10, 1: 10, 2: 2}, 13) == {0, 2}


#kernels missing from w_hw (cpu only, or slower on the accelerator) never go there
def test_allocate_skips_kernels_not_allowed():
    assert allocate_hw([[0, 1]], {0: 10, 1: 50}, {0: 5}, 100) == {0}


"""part B: diamond 0 -> {1, 2} -> 3, plus 4 that only depends on 0. times 2, 4, 1, 3, 1 => critical path 9"""

ET = {0: 2, 1: 4, 2: 1, 3: 3, 4: 1}

def diamond():
    return [node(0), node(1, [0]), node(2, [0]), node(3, [1, 2]), node(4, [0])]


def test_successors():
    assert successors(diamond()) == {0: [1, 2, 4], 1: [3], 2: [3], 3: [], 4: []}


#3 waits for the slower of its deps: 1 finishes at 2 + 4 = 6
def test_earliest_start_and_critical_path():
    est = earliest_start(diamond(), ET)
    assert est == {0: 0, 1: 2, 2: 2, 3: 6, 4: 2}
    assert critical_path(est, ET) == 9


#an arrival later than the deps pushes the start back
def test_earliest_start_waits_for_arrival():
    assert earliest_start([node(0), node(1, [0], arrival_ns=10.0)], {0: 2, 1: 1}) == {0: 0, 1: 10.0}


#2 has to finish by 6 so 3 (et 3) can still end at 9. 0 has to finish by 6 - 4 = 2 for kernel 1
def test_latest_finish():
    ks = diamond()
    assert latest_finish(ks, ET, successors(ks), 9) == {0: 2, 1: 6, 2: 6, 3: 9, 4: 9}


def test_successor_rank():
    assert successor_rank(successors(diamond())) == {0: 1.0, 1: approx(1 / 3), 2: approx(1 / 3), 3: 0.0, 4: 0.0}


#kernel 2: et 1, est 2, lft 6 => window 4 at t = 0, 2 at t = 4, 1 at t = 5 (has to start now)
def test_urgency_grows_as_time_runs_out():
    assert urgency(1, 2, 6, now=0) == approx(0.25)
    assert urgency(1, 2, 6, now=4) == approx(0.5)
    assert urgency(1, 2, 6, now=5) == 1.0
    assert urgency(1, 2, 6, now=8) == 1.0 #past its latest start, still 1


#on the critical path (0, 1, 3) urgency is 1. kernel 1 beats kernel 2, which beats kernel 4
def test_priorities_favor_the_critical_path():
    ks = diamond()
    succ = successors(ks)
    est = earliest_start(ks, ET)
    lft = latest_finish(ks, ET, succ, critical_path(est, ET))
    pri = priorities(ks, ET, est, lft, successor_rank(succ), succ, now=0)
    assert pri[3] == 1.0
    assert pri[4] == approx(1 / 7)
    assert pri[2] == approx(0.25 + 1 / 3)
    assert pri[1] == approx(1 + 1 / 3)
    assert pri[0] == approx(1 + 4 / 3)


"""part C: the policy, on hand-made kernel tables (no dram bytes, so a kernel's time is its compute)"""

def table(rows):
    return {(k.type, shape_key(k.shape), res, 1): {"compute_ns": ns, "dram_bytes": 0} for k, res, ns in rows}

def workload(kernels):
    return Workload("test", "test", 4, tuple(kernels))

BIG = Kernel(0, "gemm", {"m": 10, "n": 32, "k": 32}) #2048 ns on a core, 333 on the accelerator
SMALL = Kernel(1, "gemm", {"m": 1, "n": 32, "k": 32}) #218 ns on a core, 270 on the accelerator: slower there
ELEM = Kernel(2, "elementwise", {"n": 1000}) #cpu only
T = table([(BIG, "cpu", 2048), (BIG, "accel", 333), (SMALL, "cpu", 218), (SMALL, "accel", 270), (ELEM, "cpu", 400)])


def test_only_faster_kernels_go_on_the_accelerator():
    p = Eshcs(hw_share=1.0)
    ran = replay(workload([BIG, SMALL, ELEM]), p, T).ran
    assert p.on_accel == {0}
    assert [ran[i][0] for i in range(3)] == ["accel", "cpu", "cpu"]


def test_zero_budget_keeps_everything_on_the_cpu():
    ran = replay(workload([BIG, SMALL, ELEM]), Eshcs(hw_share=0.0), T).ran
    assert all(r[0] == "cpu" for r in ran.values())


#1 core, 3 kernels of 400 ns. b is ready first, but a is on the critical path (a -> c = 800 ns), so a has
#urgency 1 at t = 0 and b only 0.5 => a goes first
def test_critical_path_kernel_goes_first():
    b, a, c = node(0), node(1), node(2, [1])
    view = View((b, a, c), table([(b, "cpu", 400), (a, "cpu", 400), (c, "cpu", 400)]), n_cores=1)
    p = Eshcs()
    p.on_submit(view.kernels, view)
    p.on_queued(b, view)
    p.on_queued(a, view)
    assert p.pick(view) == [(a, "cpu", 1)]


#accelerator kernels wait in line in the order they became ready
def test_accelerator_kernels_take_turns():
    gs = [Kernel(i, "gemm", {"m": 10 + i, "n": 32, "k": 32}) for i in range(3)]
    ran = replay(workload(gs), Eshcs(hw_share=1.0), table([(g, r, ns) for g in gs for r, ns in [("cpu", 2048), ("accel", 333)]])).ran
    assert [ran[i][0] for i in range(3)] == ["accel"] * 3
    assert ran[1][2] == approx(ran[0][3]) and ran[2][2] == approx(ran[1][3])


#every workload runs to the end at any hw_share, each kernel after its deps
@pytest.mark.parametrize("hw_share", [0.0, 0.5, 1.0])
def test_runs_every_workload(hw_share):
    from table.table import load as load_table
    t = load_table()
    for path in sorted(glob.glob("data/workloads/*.json")):
        w = load(path)
        ran = replay(w, Eshcs(hw_share), t).ran
        assert sorted(ran) == sorted(k.id for k in w.kernels)
        assert all(ran[d][3] <= ran[k.id][2] + 1e-6 for k in w.kernels for d in k.deps)


def test_bad_hw_share():
    with pytest.raises(ValueError):
        Eshcs(hw_share=1.5)


#runs name a setting after a colon: "eshcs:0.5" is Eshcs(hw_share=0.5)
def test_policy_name_with_a_setting():
    assert make_policy("eshcs:0.5").hw_share == 0.5
    assert make_policy("eshcs").hw_share == Eshcs().hw_share