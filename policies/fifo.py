"""
start kernels in release order
the first waiting kernel uses a free accel if it has an accel entry, otherwise it uses one free cpu core or waits

"""
from table.table import shape_key


class Fifo:
    def on_submit(self, kernels, view):
        self.waiting = [] #released, not started, in release order

    def on_queued(self, kernel, view):
        self.waiting.append(kernel)

    def pick(self, view):
        picks = []
        free_cores = view.free_cores
        accel_free = view.accel_free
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