"""
eshcs, the baseline from Xu, Shi, Chen, "Efficient tasks scheduling in multicore systems integrated with hardware
accelerators", J. Supercomputing 2023.
the most recent scheduler for the same problem (cpu cores + an accelerator, minimize makespan). it ignores memory
contention. two phases:

1. allocation (on_submit, once for the whole dag): which kernels go on the accelerator
   - split the dag into groups by level, the kernels in a group don't depend on each other
   - speedup of a kernel = w_sw / w_hw (time on a core / time on the accelerator)
   - the group with the biggest total speedup goes on the accelerator if all of it fits in the hardware budget,
     then the next biggest group, and so on
   - the first group that doesn't fit: the best part of it by an ilp (eq 4 in the paper)
   - whatever budget is left: greedy fill, the leftover kernels with the biggest speedup first
2. scheduling (pick): ready accelerator kernels go on the accelerator in the order they became ready, ready cpu
   kernels go to free cores by priority (part B), one core each (the paper doesn't split a task)

changes from the paper:
- the paper's fpga runs many tasks at once and its budget is LUTs (space). our accelerator runs one kernel at a
  time, so the budget is accelerator TIME: hw_share x (total w_hw of the kernels that could go there). hw_share
  plays the role of the paper's "hardware percentage" (fig 10)
- the paper's hardware is always faster. here only kernels faster alone on the accelerator than on 1 core may
  go there (gemm and bgemm), everything else stays on the cpu
- groups are dag levels (level = 1 + the biggest level of its deps); the greedy fill skips a kernel that doesn't
  fit and keeps going down the list
- no deadlines and no communication cost (shared dram): every exit kernel gets the critical path as deadline
costs: alone with the dram to itself (gchill.alone). no bw_order: the dram is shared fairly
hw_share: picked on data/workloads only (python -m runs.tune_eshcs), never on data/heldout

"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from policies.gchill import alone
from workloads.format import topological

HW_SHARE = 1.0 #picked by runs/tune_eshcs.py on data/workloads: the best by far (0.9 is 23% slower)


"""part A: allocation"""

#kernels in topological order -> groups by dag level. level 0 = no deps, level n = 1 + the biggest dep
def levels(kernels):
    level = {}
    for kernel in kernels:
        highest_parent_level = max((level[parent] for parent in kernel.deps), default=-1,)
        level[kernel.id] = 1 + highest_parent_level
    groups = [[] for _ in range(max(level.values()) + 1)]
    for kid, lv in level.items():
        groups[lv].append(kid)
    return groups


#the ids with the most total gain whose total cost fits in the budget (0/1 knapsack as an ilp)
def knapsack(ids, gain, cost, budget):
    if not ids or budget <= 0:
        return set()
    objective = -np.array([gain[kid] for kid in ids])
    cost_matrix = np.array([[cost[kid] for kid in ids]])
    result = milp(objective, constraints=LinearConstraint(cost_matrix, -np.inf, budget), integrality=np.ones(len(ids)), bounds=Bounds(0, 1), )
    return {kid for kid, value in zip(ids, result.x) if value > 0.5}


#w_hw has only the kernels allowed on the accelerator -> the set of ids that go there
def allocate_hw(groups, w_sw, w_hw, budget):
    speedup = {i: w_sw[i] / w_hw[i] for i in w_hw}
    pending = [[i for i in g if i in speedup] for g in groups]
    pending = [g for g in pending if g]
    hw, left = set(), budget

    while pending:
        best = max(pending, key=lambda g: sum(speedup[i] for i in g))
        pending.remove(best)
        cost = sum(w_hw[i] for i in best)
        
        if cost <= left: #the whole group fits
            hw.update(best)
            left -= cost
            continue
        saved = {i: w_sw[i] - w_hw[i] for i in best} #it doesn't: the best part of it
        chosen = knapsack(best, saved, w_hw, left)
        hw.update(chosen)
        left -= sum(w_hw[i] for i in chosen)
        break
    for i in sorted((i for g in pending for i in g), key=lambda i: -speedup[i]): #greedy fill
        if w_hw[i] <= left:
            hw.add(i)
            left -= w_hw[i]
    return hw


"""part B: priorities for the cpu kernels (eqs 5 to 11). et = time on the resource the allocation gave it"""

def successors(kernels):
    succ = {k.id: [] for k in kernels}
    for k in kernels:
        for d in k.deps:
            succ[d].append(k.id)
    return succ


#eq 7: earliest start, after its arrival and every dep (kernels in topological order)
def earliest_start(kernels, et):
    est = {}
    for k in kernels:
        est[k.id] = max([k.arrival_ns] + [est[d] + et[d] for d in k.deps])
    return est


#the deadline every exit kernel gets
def critical_path(est, et):
    return max(est[i] + et[i] for i in est)


#eq 8: latest finish
def latest_finish(kernels, et, succ, deadline):
    lft = {}
    for k in reversed(kernels):
        lft[k.id] = min([deadline] + [lft[j] - et[j] for j in succ[k.id]])
    return lft


#eq 5: successor parallel rank, more successors = more work released when it finishes
def successor_rank(succ):
    most = max(len(s) for s in succ.values())
    return {kid: (len(s) / most if most else 0.0) for kid, s in succ.items()}


#eq 9: scheduling urgency, 1 = has to start now or a successor misses its deadline (clamped to 1)
def urgency(et_i, est_i, lft_i, now):
    window = lft_i - max(est_i, now)
    if window <= et_i:
        return 1.0
    return et_i / window


#eq 11: priority = own urgency + successor rank x the best successor's priority
def priorities(kernels, et, est, lft, spr, succ, now):
    prio = {}
    for k in reversed(kernels): #successors first
        su = urgency(et[k.id], est[k.id], lft[k.id], now)
        best_next = max((prio[j] for j in succ[k.id]), default=None)
        prio[k.id] = su if best_next is None else su + spr[k.id] * best_next
    return prio


"""part C: the policy"""

class Eshcs:
    def __init__(self, hw_share=HW_SHARE):
        if not 0 <= hw_share <= 1:
            raise ValueError(f"hw_share: {hw_share} must be in [0, 1]")
        self.hw_share = hw_share

    #allocation, and everything part B needs that doesn't change during the run
    def on_submit(self, kernels, view):
        by_id = {k.id: k for k in kernels}
        ks = [by_id[kid] for kid in topological(kernels)]
        w_sw, w_hw = {}, {}
        for k in ks:
            t = alone(k, view.table, view.peak_bw)
            w_sw[k.id] = t[("cpu", 1)]
            if ("accel", 1) in t and t[("accel", 1)] < w_sw[k.id]:
                w_hw[k.id] = t[("accel", 1)]
        self.on_accel = allocate_hw(levels(ks), w_sw, w_hw, self.hw_share * sum(w_hw.values()))
        self.kernels = ks
        self.et = {kid: (w_hw[kid] if kid in self.on_accel else w_sw[kid]) for kid in w_sw}
        self.succ = successors(ks)
        self.est = earliest_start(ks, self.et)
        self.lft = latest_finish(ks, self.et, self.succ, critical_path(self.est, self.et))
        self.spr = successor_rank(self.succ)
        self.accel_line, self.cpu_ready = [], []

    def on_queued(self, kernel, view):
        if kernel.id in self.on_accel:
            self.accel_line.append(kernel)
        else:
            self.cpu_ready.append(kernel)

    #the accelerator takes its line in order; cpu kernels: urgent first, then by priority, then ready first
    def pick(self, view):
        picks = []
        if view.accel_free and self.accel_line:
            picks.append((self.accel_line.pop(0), "accel", 1))
        free = view.free_cores
        if free and self.cpu_ready:
            pri = priorities(self.kernels, self.et, self.est, self.lft, self.spr, self.succ, view.now)

            def ready_order(kernel):
                kid = kernel.id
                urgent = urgency(self.et[kid], self.est[kid], self.lft[kid], view.now) >= 1.0
                return urgent, pri[kid]

            for k in sorted(self.cpu_ready, key=ready_order, reverse=True)[:free]:
                picks.append((k, "cpu", 1))
                self.cpu_ready.remove(k)
        return picks