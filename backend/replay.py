"""
run a workload using each k compute time as its duration, replay shares the scheduling loop with simgrid
the policy still recuieves the peak dram bw to make it decisions for placing k
return the finish loop, with the schedule in loop.ran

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
        for kid, running in view.running.items():
            compute_ns = loop.cost[kid][0]
            if compute_ns:
                running.left = (end[kid] - view.now) / compute_ns
            else:
                running.left = 0.0

        for kid in loop.pick():
            end[kid] = view.now + loop.cost[kid][0]
        loop.check_stuck()
        event_times = list(end.values())

        nxt_arrival = loop.next_arrival_ns()
        if nxt_arrival is not None:
            event_times.append(next_arrival)
        view.now = min(event_times)

        ended = [kid for kid, t in end.items() if t <= view.now]
        for kid in ended:
            del end[kid]
        loop.finish(ended)
    return loop