from policies.gchill import alone, upward_rank

"""
this is heft running on multicore (moldable), can give a cpu kernel 2, 3, or 4 cores
-plans the whole dag once, before anything runs, and never changes the plan
-kernels go in upward rank order, each one takes the choice that finish it earliest
-a lane = one cpu core (0 to 3) or accel, a kernel on 3 cores takes 3 lanes at the same time
-times are aloen times, so heft doesnt know about dram sharing too

"""

"""
=>
slot(lanes, n, ready, ns): the earliest time n lanes are free together for ns
    times to try = the ready time, and every moment a planned kernel ends after it
    for each of them, earliest first:
        if n lanes are free from there for ns:
            return the time and those lanes

plan(kernels): before anything runs
    rank every kernel (upward rank on its avg time)
    for each kernel, highest rank first:
        ready = when its last parent ends in the plan 
            for each (resource, cores) it can use:
                find the earliest slot, its end = start + time
            keep the choice that ends first, and book its lanes

class mheft:
    submit: make the plan, then one queue per lane in planned order
    queue: add the kernel to the ready list
    pick: for each ready kernel:
        if it is first in line on all its lanes and none of them is busy:
            start it

"""


def slot(busy, lanes, n, ready, ns):
    later = {lane: [(s, e) for s, e in busy[lane] if e > ready] for lane in lanes}
    for t in sorted({ready} | {e for planned in later.values() for _, e in planned}):
        free = [lane for lane in lanes if all(e <= t or s >= t + ns for s, e in later[lane])]
        if len(free) >= n:
            return t, free[:n]


def plan(kernels, times, n_cores=4):
    lanes = {"cpu": list(range(n_cores)), "accel": ["accel"]}
    rank = upward_rank(kernels, {kid: sum(t.values()) / len(t) for kid, t in times.items()})
    busy = {lane: [] for lane in lanes["cpu"] + lanes["accel"]}
    out = {}
    for k in sorted(kernels, key=lambda k: (-rank[k.id], k.id)):
        ready = max([k.arrival_ns] + [out[d][3] for d in k.deps])
        best = None
        for (resource, n), ns in times[k.id].items():
            start, used = slot(busy, lanes[resource], n, ready, ns)
            if best is None or start + ns < best[3]:
                best = (resource, used, start, start + ns)
        out[k.id] = best
        for lane in best[1]:
            busy[lane].append((best[2], best[3]))
    return out

class MultiHeft:
    def on_submit(self, kernels, view):
        self.plan = plan(kernels, {k.id: alone(k, view.table, view.peak_bw) for k in kernels}, view.n_cores)
        self.queues = {lane: [] for lane in [*range(view.n_cores), "accel"]}
        for kid in sorted(self.plan, key=lambda kid: self.plan[kid][2]):
            for lane in self.plan[kid][1]:
                self.queues[lane].append(kid)
        self.ready = []

    def on_queued(self, kernel, view):
        self.ready.append(kernel.id)

    def pick(self, view):
        busy = {lane for kid in view.running for lane in self.plan[kid][1]}
        picks = []
        for kid in list(self.ready):
            resource, lanes, _, _ = self.plan[kid]
            if all(lane not in busy and self.queues[lane][0] == kid for lane in lanes):
                for lane in lanes:
                    self.queues[lane].pop(0)
                busy.update(lanes)
                self.ready.remove(kid)
                picks.append((view.by_id[kid], resource, len(lanes)))
        return picks