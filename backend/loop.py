"""
shceuduling ruels shared by the simgrid and python view

loop releases ready k, check policy picks, and record the completions
policies read the current state thru view.py
each enginee updates the clk and remanining work, also start the selected k, and tells loop which ones finished
loop traks which cpu cores each k holds, view reports how many cores are free

"""
import time
from table.table import lookup


class Loop:
    def __init__(self, workload, policy, view):
        self.policy = policy
        self.view = view
        self.deps_left = {k.id: set(k.deps) for k in workload.kernels}
        self.arrivals = sorted((k.arrival_ns, k.id) for k in workload.kernels) #not arrived yet, soonest first
        self.arrived = set()
        self.released = set() #handed to the policy, not started yet
        self.core = [None] * view.n_cores #kernel id on each core
        self.cost = {} #running kernel id -> (compute_ns, dram_bytes)
        self.ran = {} #kernel id -> (resource, cores, start_ns, end_ns, dram_bytes)
        self.sched_ns = 0 #time spent inside the policy
        self.n_picks = 0
        self.timed(policy.on_submit, workload.kernels, view)

    def timed(self, fn, *args):
        
        start_ns = time.perf_counter_ns()
        result = fn(*args)
        self.sched_ns += time.perf_counter_ns() - start_ns
        
        return result

    def all_done(self):
        return len(self.ran) == len(self.view.kernels)

    def next_arrival_ns(self):
        if not self.arrivals:
            return None
        return self.arrivals[0][0]

    #every kernel that arrives by now; release the ones whose deps are done
    def arrive(self):
        while self.arrivals and self.arrivals[0][0] <= self.view.now:
            _, kid = self.arrivals.pop(0)
            self.arrived.add(kid)

            if not self.deps_left[kid]:
                self.release(kid)

    def release(self, kid):
        self.released.add(kid)
        self.timed(self.policy.on_queued, self.view.by_id[kid], self.view)

    #ask the policy, check each pick and start it in the view -> [kernel ids] for the engine to start
    #(the engine sets view.now and every running kernel's left before this)
    def pick(self):
        picks = self.timed(self.policy.pick, self.view)
        self.n_picks += 1
        started = []
        for kernel, resource, cores in picks:
            if kernel.id not in self.released:
                raise RuntimeError(f"kernel {kernel.id} was picked but is not released, or already started")
            self.view.start(kernel, resource, cores) #raises if that much isn't free

            if resource == "cpu":
                free = [i for i, c in enumerate(self.core) if c is None]

                for i in free[:cores]:
                    self.core[i] = kernel.id
            self.cost[kernel.id] = lookup(self.view.table, kernel, resource, cores)
            self.released.discard(kernel.id)
            started.append(kernel.id)
        return started

    #the cores a running cpu kernel holds
    def cores_of(self, kid):
        return [i for i, c in enumerate(self.core) if c == kid]

    #kernels that ended at view.now: free their resources, then release the children that are ready
    def finish(self, kids):
        for kid in sorted(kids):
            running = self.view.running[kid]
            self.ran[kid] = (running.resource, running.cores, running.start, self.view.now, self.cost.pop(kid)[1],)
            self.view.finish(kid)
            self.core = [None if owner == kid else owner for owner in self.core]

        for kid in sorted(kids):
            for child in self.view.children[kid]:
                self.deps_left[child].discard(kid)
                if not self.deps_left[child] and child in self.arrived:
                    self.release(child)

    #nothing running and nothing left to arrive, but kernels aren't done: the policy never started them
    def check_stuck(self):
        if self.view.running or self.arrivals or self.all_done():
            return
        stuck = sorted(k.id for k in self.view.kernels if k.id not in self.ran)
        raise RuntimeError("the policy never started them")
    