"""
gchill algo, where it all started, functionalities
-alone: how long a kernel takes on everything it can run on, with the dram to itself
-fastest: where it should go, what resource, and how many cores if cpu
-upward: how much time is left from a kernel to the end of the dag, high = critical, goes first
unit in ns, gb/s for bandwidth

"""

from table.table import shape_key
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
   \     /
    3 (1)

Kernel 3 has no children, so its rank is 1.
Kernel 1 is 10 + 1 = 11, and kernel 2 is 20 + 1 = 21.
Kernel 0 is 5 + 21 = 26, taking its bigger child.
    
"""
