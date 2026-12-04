"""
one run on simgrid (phase 5): a workload, a policy (by name), the dram setup -> one row of results
- the platform is backend.platform: 4 core hosts, the accelerator, the dram link (unlimited, lossless or loss)
- one scheduler actor runs backend.loop on sim/view.py: start the picked kernels as ptasks, share the dram,
  wait for the first end or the next arrival, finish what ended, repeat
- dram, after every start and end (final_plan 3.6):
  - a policy with no bw_order (getattr: a variant sets it to None) shares it fairly: the dram link is set to
    peak x delivered_fraction(n) and simgrid splits it (backend.platform.set_dram)
  - a policy with bw_order gets dram.arbiter.allocate_priority in that order. each kernel's core or accel links
    are capped at its share (split over its cores); a kernel whose share is 0 is suspended until it gets some.
    the dram link stays at peak, since the shares already include the loss
  - unlimited: no sharing at all
- every call runs in its own process (backend/fresh.py): simgrid allows one simulation per process
checks: tests/test_backend.py (with unlimited dram, the same schedule as backend.replay)
run from the repo root: python -m backend.run data/workloads/cholesky_8x512.json gchill [loss|lossless|unlimited] [channels]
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
    deliver = (lambda n: delivered_fraction(n, channels)) if mode == "loss" else (lambda n: 1.0)
    out = {}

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
                p.set_dram(sum(loop.cost[kid][1] > 0 for kid in view.running))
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
                execs[kid] = p.start(hosts[kid], *loop.cost[kid])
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
            while (more := running.test_any()) is not None: #others that ended at this same time
                ended.append(more)
            view.now = e.clock * 1e9
            kids = [kid for kid, ex in execs.items() if any(ex is x for x in ended)]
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
    makespan = max(end for _, _, _, end, _ in ran) - min(k.arrival_ns for k in workload.kernels)
    busy_cores = sum(cores * (end - start) for res, cores, start, end, _ in ran if res == "cpu")
    busy_accel = sum(end - start for res, _, start, end, _ in ran if res == "accel")
    nbytes = sum(b for *_, b in ran)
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