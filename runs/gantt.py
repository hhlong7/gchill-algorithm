"""
draws schedules as timelines for slides: one row per core and one for the accelerator, one panel per policy,
each kernel colored by its type
run from the repo root: python -m runs.gantt cholesky_8x512 heft gchill [--channels 1] [--accel small] [--until 20]
-> results/gantt/cholesky_8x512_1ch_small.png (--until: only the first that many ms, to zoom in)
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg") #no window, straight to a file
import matplotlib.pyplot as plt
from runs.common import ACCELS, find, run_full

ROWS = ["accel", "core 0", "core 1", "core 2", "core 3"]


#ran = {kernel id: (resource, cores, start, end, bytes)} -> {kernel id: [rows]}, row 0 = the accelerator
#the loop doesn't keep which cores a kernel had, so hand out free ones in start order (never more than 4 are busy)
def rows(ran):
    free_at = [0.0] * 4
    out = {}
    for kid, (res, cores, start, end, _) in sorted(ran.items(), key=lambda item: (item[1][2], item[0])):
        if res == "accel":
            out[kid] = [0]
            continue
        got = [i for i in range(4) if free_at[i] <= start + 1e-6][:cores]
        assert len(got) == cores, kid
        for i in got:
            free_at[i] = end
        out[kid] = [i + 1 for i in got]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", help="a file name in data/workloads or data/heldout, without .json")
    ap.add_argument("policies", nargs="*", default=["heft", "gchill"])
    ap.add_argument("--channels", type=int, default=1, choices=(1, 2, 4))
    ap.add_argument("--accel", default="small", choices=list(ACCELS))
    ap.add_argument("--mode", default="loss", choices=("loss", "lossless", "unlimited"))
    ap.add_argument("--until", type=float, help="only draw the first this many ms")
    args = ap.parse_args()

    w = find(args.workload)
    results = run_full([(w, p, args.mode, args.channels, args.accel) for p in args.policies])
    kind = {k.id: k.type for k in w.kernels}
    types = sorted(set(kind.values()))
    color = {t: plt.cm.tab10(i % 10) for i, t in enumerate(types)}

    fig, axes = plt.subplots(len(args.policies), 1, figsize=(13, 1.6 * len(args.policies) + 1), sharex=True, squeeze=False)
    for ax, p, (row, ran) in zip(axes[:, 0], args.policies, results):
        for kid, lanes in rows(ran).items():
            _, _, start, end, _ = ran[kid]
            for lane in lanes:
                ax.barh(lane, (end - start) / 1e6, left=start / 1e6, height=0.8, color=color[kind[kid]], edgecolor="white", linewidth=0.3)
        ax.set_yticks(range(len(ROWS)), ROWS)
        ax.invert_yaxis()
        ax.set_title(f"{p}: makespan {row['makespan_ns'] / 1e6:.2f} ms", loc="left", fontsize=10)
        print(f"{p:16s} makespan {row['makespan_ns'] / 1e6:8.2f} ms")
    axes[-1, 0].set_xlabel("time (ms)")
    if args.until:
        axes[-1, 0].set_xlim(0, args.until)
    fig.suptitle(f"{w.name}, {args.mode} dram, {args.channels} channel(s), {args.accel} accelerator", x=0.01, ha="left")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=color[t]) for t in types], types, loc="upper right", ncol=len(types), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs("results/gantt", exist_ok=True)
    out = f"results/gantt/{w.name}_{args.channels}ch_{args.accel}{f'_{args.until:g}ms' if args.until else ''}.png"
    fig.savefig(out, dpi=150)
    print(f"-> {out}")