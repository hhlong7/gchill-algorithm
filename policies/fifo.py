"""
fifo, the simplest baseline (moved from gchill@bc6000d sim/policies/fifo.py onto sim/view.py):
kernels start in the order they are released and run to completion. the first one in line goes on the
accelerator if it can run there and it is free, else on 1 cpu core; if neither is free, it and everyone behind
it waits. no bw_order: the dram is shared fairly
"""
from table.table import shape_key


class Fifo:
    def on_submit(self, kernels, view):
        self.waiting = [] #released, not started, in release order

    def on_queued(self, kernel, view):
        self.waiting.append(kernel)

    def pick(self, view):
        picks = []
        free_cores, accel_free = view.free_cores, view.accel_free
        while self.waiting:
            kernel = self.waiting[0]
            
            if accel_free and (kernel.type, shape_key(kernel.shape), "accel", 1) in view.table:
                picks.append((kernel, "accel", 1))
                accel_free = False
            elif free_cores > 0:
                picks.append((kernel, "cpu", 1))
                free_cores -= 1
            else:
                break
            self.waiting.pop(0)
        return picks