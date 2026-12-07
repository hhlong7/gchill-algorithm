"""
one run, decision by decision: what was running and ready, what the policy started, where, on how many cores and
(for gchill and its variants) why, and how the dram was shared right after. then a summary of the whole run
- the policy is wrapped, not changed: Traced passes every call through and writes down what it sees
run from the repo root: python -m runs.trace cholesky_8x512 [gchill] [--channels 1] [--accel small] [--limit 12] [--skip 0]
"""
import argparse
from collections import Counter
from backend.fresh import fresh
from backend.run import simulate
from dram.arbiter import allocate_priority
from dram.loss_curve import delivered_fraction
from policies import POLICIES, make_policy
from policies.gchill import Gchill, alone, bw_order, fastest, traffic
from runs.common import ACCELS, find, quiet
from table.table import lookup, shape_key

LOG = [] #one entry per decision that started something, filled in the simulation's process


class Traced:
    def __init__(self, inner, mode, channels):
        self.inner, self.mode, self.channels = inner, mode, channels
        self.ready = [] #released, not started yet
        self.bw_order = getattr(inner, "bw_order", None) #the dram is handled exactly as for the policy itself

    def on_submit(self, kernels, view):
        self.inner.on_submit(kernels, view)

    def on_queued(self, kernel, view):
        self.ready.append(kernel.id)
        self.inner.on_queued(kernel, view)

    def pick(self, view):
        picks = self.inner.pick(view)
        if picks:
            LOG.append(self.record(view, picks))
        for k, _, _ in picks:
            self.ready.remove(k.id)
        return picks

    def record(self, view, picks):
        g = self.inner if isinstance(self.inner, Gchill) else None
        ready = sorted(self.ready, key=lambda kid: (-g.rank[kid], kid)) if g else sorted(self.ready)
        entry = {
            "now": view.now, "free_cores": view.free_cores, "accel_free": view.accel_free,
            "running": [(kid, r.kernel.type, r.resource, r.cores, r.left) for kid, r in view.running.items()],
            "ready": [(kid, view.by_id[kid].type, g.rank[kid] if g else None) for kid in ready],
            "started": [],
        }
        for k, res, cores in picks:
            ns = alone(k, view.table, view.peak_bw)[(res, cores)]
            entry["started"].append((k.id, k.type, shape_key(k.shape), res, cores, ns, why(g, k, res, cores, view) if g else ""))
        #the dram right after these start, the same way backend/run.py shares it
        demand = {}
        for kid, k, res, cores in [(kid, r.kernel, r.resource, r.cores) for kid, r in view.running.items()] + [(k.id, k, res, cores) for k, res, cores in picks]:
            compute_ns, dram_bytes = lookup(view.table, k, res, cores)
            demand[kid] = (view.by_id[kid].type, dram_bytes / compute_ns)
        wants = {kid: d for kid, (_, d) in demand.items()}
        deliver = (lambda n: delivered_fraction(n, self.channels)) if self.mode == "loss" else (lambda n: 1.0)
        if self.mode == "unlimited":
            entry["dram"] = ("unlimited", None, None)
        elif self.bw_order:
            order = bw_order(wants)
            got = allocate_priority(wants, order, view.peak_bw, deliver)
            entry["dram"] = ("order", [(kid, demand[kid][0], wants[kid], got[kid]) for kid in order], None)
        else:
            n = sum(d > 0 for d in wants.values())
            entry["dram"] = ("fair", [(kid, demand[kid][0], wants[kid], None) for kid in wants], view.peak_bw * deliver(n) if n else 0.0)
        return entry


#why gchill started this kernel here: its fastest resource, a switch, or spare cores
def why(g, k, res, cores, view):
    t = g.times[k.id]
    plan = fastest(t)[0]
    if res != plan:
        nbytes = traffic(k, view.table)
        return (f"SWITCHED: its fastest, the {plan}, is busy; on the {res} it finishes sooner "
                f"({nbytes[res] / 2**20:.1f} MiB here vs {nbytes[plan] / 2**20:.1f} on the {plan})")
    if res == "cpu" and cores > 1:
        return f"WIDENED: spare cores, {t[('cpu', 1)] / 1e3:.0f} us on 1 core -> {t[('cpu', cores)] / 1e3:.0f} us on {cores}"
    if ("accel", 1) not in t:
        return "cpu only"
    other = ("cpu", 1) if res == "accel" else ("accel", 1)
    return f"its fastest: {t[(res, cores)] / 1e3:.0f} us here vs {t[other] / 1e3:.0f} us on the {other[0]}{' (1 core)' if other[0] == 'cpu' else ''}"


#runs in its own process: the traced policy under a name simulate can build
def traced(workload, policy, mode, channels, table_path):
    quiet()
    POLICIES["traced"] = lambda: Traced(make_policy(policy), mode, channels)
    row, ran = simulate(workload, "traced", mode, channels, table_path)
    return row, ran, LOG


def show(i, e):
    ms = lambda ns: f"{ns / 1e6:.3f} ms"
    free = f"{e['free_cores']} core(s)" + (" + the accelerator" if e["accel_free"] else "")
    print(f"\ndecision {i} at {ms(e['now'])}. free: {free}")
    running = ", ".join(f"{kid} {t} on {res}{f' x{c}' if res == 'cpu' else ''} ({left:.0%} left)" for kid, t, res, c, left in e["running"])
    print(f"  running: {running or 'nothing'}")
    ranked = e["ready"] and e["ready"][0][2] is not None
    ready = ", ".join(f"{kid} {t}" + (f" ({rank / 1e6:.2f} ms)" if ranked else "") for kid, t, rank in e["ready"][:8])
    more = f" ... and {len(e['ready']) - 8} more" if len(e["ready"]) > 8 else ""
    print(f"  ready{', most critical first (upward rank)' if ranked else ''}: {ready}{more}")
    for kid, t, shape, res, cores, ns, reason in e["started"]:
        where = f"{res}{f' x{cores}' if res == 'cpu' else ''}"
        print(f"  START {kid} {t} {shape} on {where}, about {ns / 1e3:.0f} us alone{'.  ' + reason if reason else ''}")
    kind, kernels, total = e["dram"]
    if kind == "order":
        print("  dram, gchill's order (least bandwidth-hungry first) -> GB/s wanted, got:")
        print("    " + ", ".join(f"{kid} {t} {want:.1f} -> {got:.1f}" + (" WAITS" if want > 0 and got == 0 else "") for kid, t, want, got in kernels))
    elif kind == "fair":
        print(f"  dram, shared fairly: {total:.1f} GB/s in total for " + ", ".join(f"{kid} {t} (wants {want:.1f})" for kid, t, want, _ in kernels))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", help="a file name in data/workloads or data/heldout, without .json")
    ap.add_argument("policy", nargs="?", default="gchill")
    ap.add_argument("--channels", type=int, default=1, choices=(1, 2, 4))
    ap.add_argument("--accel", default="small", choices=list(ACCELS))
    ap.add_argument("--mode", default="loss", choices=("loss", "lossless", "unlimited"))
    ap.add_argument("--limit", type=int, default=12, help="how many decisions to print")
    ap.add_argument("--skip", type=int, default=0, help="start printing after this many decisions")
    args = ap.parse_args()

    w = find(args.workload)
    row, ran, log = fresh(traced, w, args.policy, args.mode, args.channels, ACCELS[args.accel])
    print(f"{w.name}, {args.policy}, {args.mode} dram, {args.channels} channel(s), {args.accel} accelerator: "
          f"makespan {row['makespan_ns'] / 1e6:.2f} ms, {len(w.kernels)} kernels, {len(log)} decisions started something")
    for i, e in enumerate(log[args.skip:args.skip + args.limit], start=args.skip + 1):
        show(i, e)

    print("\nthe whole run:")
    places = Counter(f"{res}{f' x{c}' if res == 'cpu' else ''}" for res, c, *_ in ran.values())
    print("  kernels ran on: " + ", ".join(f"{where} {n}" for where, n in sorted(places.items())))
    reasons = Counter(reason.split(":")[0] for e in log for *_, reason in e["started"] if reason)
    if reasons:
        print("  why gchill put them there: " + ", ".join(f"{r} {n}" for r, n in reasons.most_common()))
    ordered = [e["dram"][1] for e in log if e["dram"][0] == "order"]
    if ordered:
        short = sum(any(got < want - 1e-9 for _, _, want, got in ks) for ks in ordered)
        waits = sum(any(want > 0 and got == 0 for _, _, want, got in ks) for ks in ordered)
        print(f"  dram: after {short} of {len(ordered)} decisions someone got less bandwidth than it wanted, "
              f"after {waits} a kernel had to wait with none")