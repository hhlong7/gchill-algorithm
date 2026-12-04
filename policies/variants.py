"""
gchill with one part switched off, to see what each part is worth (variants)
- NoRank: kernels go in the order they became ready, not most critical first
- NoSwitch: a kernel always waits for its fastest resource
- NoBytes: it may switch even if that moves more dram bytes
- OneCore: every cpu kernel runs on 1 core
- FairDram: no dram order of its own, so the dram is shared fairly like for the other policies
"""

from policies.gchill import Gchill, fastest, upward_rank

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