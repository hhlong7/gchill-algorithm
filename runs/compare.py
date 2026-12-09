"""
one workload, every policy side by side: makespan, how busy each resource was, scheduling time per decision
run from the repo root: python -m runs.compare cholesky_8x512 [--channels 1] [--accel small] [--mode loss] [--variants]
"""
import argparse
from runs.common import ACCELS, MAIN, VARIANTS, find, run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", help="a file name in data/workloads or data/heldout, without .json")
    ap.add_argument("--channels", type=int, default=1, choices=(1, 2, 4))
    ap.add_argument("--accel", default="small", choices=list(ACCELS))
    ap.add_argument("--mode", default="loss", choices=("loss", "lossless", "unlimited"))
    ap.add_argument("--variants", action="store_true", help="also gchill with each piece switched off")
    args = ap.parse_args()

    w = find(args.workload)
    pols = MAIN + (tuple(VARIANTS) if args.variants else ())
    rows = run([(w, p, args.mode, args.channels, args.accel) for p in pols])
    g = rows[MAIN.index("gchill")]["makespan_ns"]
    print(f"{w.name} ({len(w.kernels)} kernels), {args.mode} dram, {args.channels} channel(s), {args.accel} accelerator")
    if "lower_bound_ns" in rows[0]:
        print(f"lower bound: {rows[0]['lower_bound_ns'] / 1e6:.2f} ms (no schedule can finish sooner)")
    print(f"\n{'policy':17s}{'makespan':>12s}{'vs gchill':>11s}{'cores busy':>12s}{'accel busy':>12s}{'dram busy':>11s}{'us/decision':>13s}")
    for r in rows:
        print(f"{r['policy']:17s}{r['makespan_ns'] / 1e6:9.2f} ms{r['makespan_ns'] / g - 1:+11.1%}{r['cpu_util']:12.0%}"
              f"{r['accel_util']:12.0%}{r['dram_util']:11.0%}{r['sched_per_pick_ns'] / 1e3:13.1f}")
    print("\nbusy = share of the run that resource was working (dram: bytes moved / what peak bandwidth could move)")