from table.table import shape_key, lookup
from workloads.format import topological

RESOURCES = [("cpu", 1), ("cpu", 2), ("cpu", 3), ("cpu", 4), ("accel", 1)]

"""
the plan is:

gchill algo, where it all started, functionalities
-alone: how long a kernel takes on everything it can run on, with the dram to itself
-fastest: where it should go, what resource, and how many cores if cpu
-upward: how much time is left from a kernel to the end of the dag, high = critical, goes first
unit in ns, gb/s for bandwidth

"""

"""
=>
alone(kernel): for every (resource, cores) in kernel table:
    time = the longer of its compute time and its bytes / peak dram bw

fastest(times): the (resource, cores) with the smallest time

traffic(kernel): the bytes it mv on the cpu and on the accl

upward rank(kernels): from the last kernel back to the first:
    rank = its fastest time + the biggest rank of its kid

choose(kernel): where one ready kernel goes
    planned = its fastest resource, other = the other
    judge the cpu on the best core count that is free now
    if other is free now and finishes it sooner and mv no more bytes:
        go to other, with those cores
    else:
        stay with planned (wait if busy)

dispatch(ready kernels): one decision 
    for each ready kernel, highest rank first:
        stop if nothing is free
        choose its resource
        book that resource until the kernel would finish, so the next kernels see the queeue
        if the resource is free now: add the kernel to the picks
    give the cores that are left to the picks (widen func)

widen(picks): while there are free cores:
    find the cpu pick that saves the most time per extra core (at least 1% of its time (min gain))
    none then: stop, else give it those cores

bw order(running k): the smallest bw demand first


the algo it self:

class:
    submit: work out times, bytes and ranks once
    queue: add the kernel to the ready list
    pick: work out when each busy resource is free, sort ready by rank, dispatch

"""


def alone(kernel, table, peak):
    times = {}
    for resource, cores in RESOURCES:
        row = table.get((kernel.type, shape_key(kernel.shape), resource, cores))
        if row is not None:
            compute_ns = row["compute_ns"]
            memory_ns = row["dram_bytes"] / peak
            times[(resource, cores)] = max(compute_ns, memory_ns)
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
        child_rank = max((rank[child] for child in children[kid]), default=0.0)
        rank[kid] = ns[kid] + child_rank
    return rank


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

def choose(times, nbytes, at, free):
    planned = fastest(times)[0]
    other = "accel" if planned == "cpu" else "cpu"

    cores = {}
    for resource in nbytes:
        available_cores = max(free[resource], 1)
        eligible_counts = [count for candidate_resource, count in times if candidate_resource == resource and count <= available_cores]
        cores[resource] = min(eligible_counts, key=lambda count: times[(resource, count)], )

    finish = {resource: at[resource] + times[(resource, cores[resource])] for resource in nbytes}
    if (other in finish and free[other] and finish[other] < finish[planned] and nbytes[other] <= nbytes[planned]):
        return other, cores[other], finish[other]

    return planned, 1, at[planned] + times[(planned, 1)]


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

class Gchill:

    def on_submit(self, kernels, view):
        self.times = {k.id: alone(k, view.table, view.peak_bw) for k in kernels}
        self.nbytes = {k.id: traffic(k, view.table) for k in kernels}
        fastest_ns = {kid: times[fastest(times)] for kid, times in self.times.items()}
        self.rank = upward_rank(kernels, fastest_ns)
        self.ready = []

    def on_queued(self, kernel, view):
        self.ready.append(kernel.id)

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

    def bw_order(self, view):
        demands = {}
        for kid, r in view.running.items():
            compute_ns, dram_bytes = lookup(view.table, r.kernel, r.resource, r.cores)
            demands[kid] = dram_bytes / compute_ns
        return bw_order(demands)

