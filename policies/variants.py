from policies.gchill import Gchill, fastest, upward_rank

"""
gchill with one part switched off, to see what part is important
-no rank: kernels go in the order they became ready, not most critical first
-no switch: a kernel always waits for its fastest resource
-no bytes: it may switch even if that moves more dram bytes
-one core only: every cpu kernel runs on 1 core
-fair dram: no dram order of its own, so the dram is shared fairly like for the other policies

"""

"""
=>
no rank: rank = the order kernels became ready (0, -1, -2, ..)
no switch: keep only the bytes of the fastest resource, so choose has no other one to go to
no bytes: set all bytes to 0, so a switch never mv more
one core: keep only the 1 core time, then rank again
fair dram: no bw order, so the loop shares the dram fairly

"""

class NoRank(Gchill):
    def on_submit(self, kernels, view):
        super().on_submit(kernels, view)
        self.rank = {}

    def on_queued(self, kernel, view):
        super().on_queued(kernel, view)
        self.rank[kernel.id] = -len(self.rank) #0, -1, -2, ...: the first one ready is the highest


#choose only sees the fastest resource, so there is nothing to switch to
class NoSwitch(Gchill):
    def on_submit(self, kernels, view):
        super().on_submit(kernels, view)
        self.nbytes = {kid: {fastest(t)[0]: 0} for kid, t in self.times.items()}


#the same bytes everywhere, so a switch never moves more
class NoBytes(Gchill):
    def on_submit(self, kernels, view):
        super().on_submit(kernels, view)
        self.nbytes = {kid: dict.fromkeys(b, 0) for kid, b in self.nbytes.items()}


class OneCore(Gchill):
    def on_submit(self, kernels, view):
        super().on_submit(kernels, view)
        self.times = {kid: {choice: ns for choice, ns in t.items() if choice[1] == 1} for kid, t in self.times.items()}
        self.rank = upward_rank(kernels, {kid: t[fastest(t)] for kid, t in self.times.items()})


class FairDram(Gchill):
    bw_order = None