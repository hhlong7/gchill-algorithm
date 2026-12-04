"""
the reference engine for phase 5: the same loop (backend.loop) with no simgrid and unlimited dram, so a
kernel takes exactly its compute_ns. a plain event list, easy to check by hand
the policy sees the same view as on simgrid (peak_bw = 19.2 GB/s x channels: gchill and heft plan with it);
only the timing ignores the dram
with unlimited dram, backend.run (simgrid) must give exactly the same schedule (tests/test_backend.py)
"""
from backend.loop import Loop
from dram.loss_curve import PEAK_GBPS
from backend.view import View


#workload, a policy object, the kernel table -> the finished Loop (loop.ran has the schedule)
def replay(workload, policy, table, channels = 1):
    view = View(workload.kernels, table, peak_bw=PEAK_GBPS * channels)
    loop = Loop(workload, policy, view)
    end = {} #running kernel id -> end ns
    while not loop.all_done():
        loop.arrive()
        for kid, r in view.running.items():
            ns = loop.cost[kid][0]
            r.left = (end[kid] - view.now) / ns if ns else 0.0
        for kid in loop.pick():
            end[kid] = view.now + loop.cost[kid][0]
        loop.check_stuck()
        nxt = loop.next_arrival_ns()
        view.now = min([*end.values(), *([nxt] if nxt is not None else [])])
        ended = [kid for kid, t in end.items() if t <= view.now]
        for kid in ended:
            del end[kid]
        loop.finish(ended)
    return loop