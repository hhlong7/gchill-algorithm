"""
textbook heft (topcuoglu, hariri, wu 2002), moved from gchill@bc6000d sim/policies/heft.py onto sim/view.py
- processors: the 4 cpu cores (one kernel each, 1 core) and the accelerator
- costs: a kernel alone with the dram to itself (gchill.alone): max(compute, bytes / peak). communication is
  0: the cpu and the accelerator share the dram, nothing is copied between them
- upward rank: mean cost over the processors that can run the kernel + the largest rank of its children
- kernels in rank order, each on the processor where it finishes earliest, filling an idle gap if one is long
  enough (insertion)
- at run time every processor runs its list in the planned order: a kernel starts when its processor is free,
  it was released, and everything before it on that processor started. heft never moves a kernel
- the cpu processors are virtual cores: as many as real ones, so a real core is free when a virtual one is
- no bw_order: the dram is shared fairly. heft is blind to dram sharing, its plan's times are standalone
checks: tests/test_heft.py (the same schedule as SAGA's HEFT on random dags, contention off)
"""
from policies.gchill import alone
from workloads.format import topological


def processors(n_cores):
    return [("cpu", i) for i in range(n_cores)] + [("accel", 0)]


#{kernel id: {processor: ns}}, only the processors the kernel table has a 1-core row for
def costs(kernels, table, peak, n_cores=4):
    w = {}
    for k in kernels:
        t = alone(k, table, peak)
        w[k.id] = {p: t[(p[0], 1)] for p in processors(n_cores) if (p[0], 1) in t}
    return w


def upward_rank(kernels, w):
    children = {k.id: [] for k in kernels}
    for k in kernels:
        for d in k.deps:
            children[d].append(k.id)
    rank = {}
    for kid in reversed(topological(kernels)):
        rank[kid] = sum(w[kid].values()) / len(w[kid]) + max((rank[c] for c in children[kid]), default=0.0)
    return rank


#earliest start >= ready for a kernel of length t on a processor with these busy slots (sorted (start, end)):
#the first idle gap that is long enough, or after the last slot
def earliest_gap(slots, ready, t):
    start = ready
    for s, e in slots:
        if start + t <= s:
            return start
        start = max(start, e)
    return start


#the whole plan, before anything runs -> {kernel id: (processor, start, end)}
def plan(kernels, w):
    rank = upward_rank(kernels, w)
    pos = {kid: i for i, kid in enumerate(topological(kernels))} #ties: a parent always comes first
    by_id = {k.id: k for k in kernels}
    busy = {}
    out = {}
    for kid in sorted(by_id, key=lambda kid: (-rank[kid], pos[kid])):
        k = by_id[kid]
        ready = max([k.arrival_ns] + [out[d][2] for d in k.deps])
        best = None
        for p, t in w[kid].items():
            start = earliest_gap(busy.setdefault(p, []), ready, t)
            if best is None or start + t < best[2]:
                best = (p, start, start + t)
        out[kid] = best
        busy[best[0]].append(best[1:])
        busy[best[0]].sort()
    return out


class Heft:
    def on_submit(self, kernels, view):
        self.plan = plan(kernels, costs(kernels, view.table, view.peak_bw, view.n_cores))
        self.lists = {p: [] for p in processors(view.n_cores)} #each processor's kernels in planned order
        for kid in sorted(self.plan, key=lambda kid: (self.plan[kid][1], kid)):
            self.lists[self.plan[kid][0]].append(kid)
        self.released = set()

    def on_queued(self, kernel, view):
        self.released.add(kernel.id)

    def pick(self, view):
        busy = {self.plan[kid][0] for kid in view.running}
        picks = []
        for p, kids in self.lists.items():
            if p not in busy and kids and kids[0] in self.released:
                kid = kids.pop(0)
                self.released.discard(kid)
                picks.append((view.by_id[kid], p[0], 1))
        return picks