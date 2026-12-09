"""
run one workload in simgrid and return a summary and kernel schedule
use backedn.fresh to give each simulation their own process
-in limited dram modes, policy can supply a bw order, else then running k share bw fairly

run: python -m backedn.run data/workloads/cholesky_8x512.json gchill [loss or lossless or unlimited] [channels]

"""

import sys
from table import table as ktable
from workloads.format import load

TABLE = "data/kernel_table.csv"


#runs inside a fresh process -> (row, loop.ran)
def simulate(workload, policy_name, mode = "loss", channels = 1, table_path = TABLE):
    from simgrid import ActivitySet, Engine, TimeoutException, this_actor
    from backend.loop import Loop
    from backend.platform import Platform
    from dram.arbiter import allocate_priority
    from dram.loss_curve import PEAK_GBPS, delivered_fraction
    from policies import make_policy
    from backend.view import View

    e = Engine(["backend"])
    Engine.set_config("host/model:ptask_L07")
    p = Platform(e, channels, mode)
    view = View(workload.kernels, ktable.load(table_path), peak_bw=PEAK_GBPS * channels)
    policy = make_policy(policy_name)
    order = getattr(policy, "bw_order", None)
    out = {}

    def deliver(active_kernels):
        if mode == "loss":
            return delivered_fraction(active_kernels, channels)
        return 1.0

    def scheduler():
        loop = Loop(workload, policy, view)
        running = ActivitySet()
        execs = {} #kernel id -> its Exec
        hosts = {} #kernel id -> its core or accel hosts
        suspended = set()

        def share_dram():
            if mode == "unlimited":
                return
            if order is None:
                memory_kernels = 0
                for kid in view.running:
                    dram_bytes = loop.cost[kid][1]
                    if dram_bytes > 0:
                        memory_kernels += 1
                p.set_dram(memory_kernels)
                return
            demands = {kid: loop.cost[kid][1] / loop.cost[kid][0] for kid in view.running} #GB/s
            shares = allocate_priority(demands, order(view), view.peak_bw, deliver)

            for kid, gbps in shares.items():
                if gbps > 0:
                    p.set_share(hosts[kid], gbps * 1e9)

                    if kid in suspended:
                        execs[kid].resume()
                        suspended.discard(kid)

                elif demands[kid] > 0 and kid not in suspended:
                    execs[kid].suspend()
                    suspended.add(kid)

        while not loop.all_done():
            loop.arrive()
            for kid, ex in execs.items():
                view.running[kid].left = ex.remaining_ratio

            for kid in loop.pick():
                r = view.running[kid]
                hosts[kid] = [p.accel] if r.resource == "accel" else [p.cores[i] for i in loop.cores_of(kid)]
                compute_ns, dram_bytes = loop.cost[kid]
                execs[kid] = p.start(hosts[kid], compute_ns, dram_bytes)
                running.push(execs[kid])
            share_dram()
            loop.check_stuck()
            nxt = loop.next_arrival_ns()

            if not execs: #nothing running: sleep till the next arrival
                this_actor.sleep_until(nxt / 1e9)
                view.now = nxt
                continue
            try:
                ended = [running.wait_any() if nxt is None else running.wait_any_for(nxt / 1e9 - e.clock)]
            except TimeoutException: #an arrival comes first
                view.now = nxt
                continue

            activity = running.test_any()
            while activity is not None:
                ended.append(activity)
                activity = running.test_any()

            view.now = e.clock * 1e9

            kids = []
            for kid, activity in execs.items():
                if any(activity is finished for finished in ended):
                    kids.append(kid)

            for kid in kids:
                del execs[kid], hosts[kid]
            loop.finish(kids)
        out["row"] = row(workload, policy_name, mode, channels, loop, view)
        out["ran"] = loop.ran

    e.host_by_name("cpu0").add_actor("scheduler", scheduler)
    e.run()

    return out["row"], out["ran"]


#one row of results from a finished loop
def row(workload, policy_name, mode, channels, loop, view):
    ran = loop.ran.values()
    last_finish = max(finish_ns for _, _, _, finish_ns, _ in ran)
    first_arrival = min(kernel.arrival_ns for kernel in workload.kernels)
    makespan = last_finish - first_arrival
    nbytes = sum(dram_bytes for _, _, _, _, dram_bytes in ran)

    busy_cores = sum(cores * (end - start) for res, cores, start, end, _ in ran if res == "cpu")
    busy_accel = sum(end - start for res, _, start, end, _ in ran if res == "accel")
    return {
        "workload": workload.name, "policy": policy_name, "mode": mode, "channels": channels,
        "n_kernels": len(workload.kernels),
        "makespan_ns": makespan,
        "cpu_util": busy_cores / (view.n_cores * makespan),
        "accel_util": busy_accel / makespan,
        "dram_util": nbytes / (view.peak_bw * makespan), #bytes / (GB/s x ns)
        "sched_total_ns": loop.sched_ns,
        "sched_per_pick_ns": loop.sched_ns / loop.n_picks,
    }


if __name__ == "__main__":
    from backend.fresh import fresh
    
    w = load(sys.argv[1])
    mode = sys.argv[3] if len(sys.argv) > 3 else "loss"
    channels = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    r, _ = fresh(simulate, w, sys.argv[2], mode, channels)
    print(f"{r['workload']} / {r['policy']} / {mode}, {channels} channel(s): makespan {r['makespan_ns'] / 1e6:.3f} ms, "
          f"cpu {r['cpu_util']:.2f}, accel {r['accel_util']:.2f}, dram {r['dram_util']:.2f}, "
          f"{r['sched_per_pick_ns'] / 1e3:.1f} us per pick")