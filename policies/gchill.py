"""
gchill algo, where it all started, functionalities
-alone: how long a kernel takes on everything it can run on, with the dram to itself
-fastest: where it should go, what resource, and how many cores if cpu
-upward: how much time is left from a kernel to the end of the dag, high = critical, goes first
unit in ns, gb/s for bandwidth

"""

from table.table import shape_key, lookup
from workloads.format import topological

RESOURCES = [("cpu", 1), ("cpu", 2), ("cpu", 3), ("cpu", 4), ("accel", 1)]


#{(resrouce, cores): ns}, only the choices the kernel table has a row for
#a kernel takes the longer of its comptute and moving its bytes at peak bandwidth
def alone(kernel, table, peak):
    times = {}
    for resource, cores in RESOURCES:
        row = table.get((kernel.type, shape_key(kernel.shape), resource, cores))
        if row is not None:
            times[(resource, cores)] = max(row["compute_ns"], row["dram_bytes"] / peak)
    return times


def fastest(times):
    return min(times, key=times.get)

def upward_rank(kernels, ns):
    children = {k.id: [] for k in kernels}
    for k in kernels:
        for d in k.deps:
            children[d].append(k.id)
    rank = {}
    for kid in reversed(topological(kernels)):
        rank[kid] = ns[kid] + max((rank[c] for c in children[kid]), default=0.0)
    return rank

"""
eg:
    0 (5)
   /     \
1 (10)  2 (20)
        /
    3 (1)

Kernel 3 has no children, so its rank is 1.
Kernel 1 is 10 + 1 = 11, and kernel 2 is 20 + 1 = 21.
Kernel 0 is 5 + 21 = 26, taking its bigger child.
    
"""

MIN_GAIN = 0.01 #extra cores have to save at least 1% of a kernel's time

#{resource: the bytes the kernel moves there}
#the cpu's bytes are the same for every core count
def traffic(kernel, table):
    out = {}
    for resource in ("cpu", "accel"):
        row = table.get((kernel.type, shape_key(kernel.shape), resource, 1))
        if row is not None:
            out[resource] = row["dram_bytes"]
    return out

#where a ready kernel goes
#at = when each resource is free, free = is it free now
#its fastest resource, or the other one if that is free now, finishes it sooner, and moves no more bytes
#the cpu is judged on the best core count that is free now, and a kernel that switches to it gets those cores
def choose(times, nbytes, at, free):
    planned = fastest(times)[0]
    other = "accel" if planned == "cpu" else "cpu"
    cores = {r: min((c for res, c in times if res == r and c <= max(free[r], 1)), key=lambda c: times[(r, c)]) for r in nbytes}
    finish = {r: at[r] + times[(r, cores[r])] for r in nbytes}
    if other in finish and free[other] and finish[other] < finish[planned] and nbytes[other] <= nbytes[planned]:
        return other, cores[other], finish[other]
    return planned, 1, at[planned] + times[(planned, 1)]


#hand the cores that are still free to the cpu picks that save the most time per extra core
#looks past the next core too: a kernel can be slower on 3 cores than on 2, and faster again on 4
def widen(picks, times, free_cores):
    while free_cores > 0:
        best, most = None, 0.0
        for pick in picks:
            kid, resource, cores = pick
            if resource != "cpu":
                continue
            before = times[kid][("cpu", cores)]
            for more in range(cores + 1, cores + free_cores + 1):
                if ("cpu", more) not in times[kid]:
                    break
                saved = before - times[kid][("cpu", more)]
                if saved > MIN_GAIN * before and saved / (more - cores) > most:
                    best, most = (pick, more), saved / (more - cores)
        if best is None:
            break
        pick, more = best
        free_cores -= more - pick[2]
        pick[2] = more
    return picks

#one decision [(kernel id, resourec, cores)] to start now
#ready = kernel ids, most criticla first
#busy_cores = when each busy core will be free
#accel busy = same, none = free
#a kernel that has to wait still books its resource, so the ones after it see the quee
def dispatch(ready, times, nbytes, now, busy_cores, accel_busy, n_cores=4):
    free_cores, accel_free = n_cores - len(busy_cores), accel_busy is None
    core_at = sorted(busy_cores + [now] * free_cores)
    accel_at = now if accel_free else accel_busy
    picks = []
    for kid in ready:
        if free_cores == 0 and not accel_free:
            break
        resource, cores, finish = choose(times[kid], nbytes[kid], {"cpu": core_at[0], "accel": accel_at}, {"cpu": free_cores, "accel": int(accel_free)})
        if resource == "cpu":
            core_at = sorted([finish] * cores + core_at[cores:]) #the cores that are free first are booked until then
            if free_cores > 0:
                picks.append([kid, "cpu", cores])
                free_cores -= cores
        else:
            accel_at = finish
            if accel_free:
                picks.append([kid, "accel", 1])
                accel_free = False
    return [tuple(p) for p in widen(picks, times, free_cores)]

def bw_order(demands):
    return sorted(demands, key=lambda kid:(demands[kid], kid))
#sort func goes thru the kernel ids and compares them by demand, id.
#who the dram provide first


#the scheduler itself: reads the view (sim/view.py), calls the functions above, returns what to start now
class Gchill:
    #once, before anything runs: everything that doesn't change during the run
    def on_submit(self, kernels, view):
        self.times = {k.id: alone(k, view.table, view.peak_bw) for k in kernels}
        self.nbytes = {k.id: traffic(k, view.table) for k in kernels}
        self.rank = upward_rank(kernels, {kid: t[fastest(t)] for kid, t in self.times.items()})
        self.ready = []

    #a kernel whose parents are all done
    def on_queued(self, kernel, view):
        self.ready.append(kernel.id)

    #after every arrival and finish -> [(kernel, resource, cores)] to start now
    def pick(self, view):
        busy_cores, accel_busy = [], None
        for kid, r in view.running.items():
            end = view.now + r.left * self.times[kid][(r.resource, r.cores)]
            if r.resource == "cpu":
                busy_cores += [end] * r.cores
            else:
                accel_busy = end
        self.ready.sort(key=lambda kid: (-self.rank[kid], kid))
        picks = dispatch(self.ready, self.times, self.nbytes, view.now, busy_cores, accel_busy, view.n_cores)
        for kid, _, _ in picks:
            self.ready.remove(kid)
        return [(view.by_id[kid], resource, cores) for kid, resource, cores in picks]

    #the running kernels, in the order the arbiter serves them
    def bw_order(self, view):
        demands = {}
        for kid, r in view.running.items():
            compute_ns, dram_bytes = lookup(view.table, r.kernel, r.resource, r.cores)
            demands[kid] = dram_bytes / compute_ns
        return bw_order(demands)

