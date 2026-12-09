"""
the main results: the 5 policies on every workload (dev and held-out) x 1, 2, 4 dram channels x both accelerators,
loss curve on. every run's row -> results/experiments.csv, then the tables for the slides:
1. in how many setups gchill beats every baseline (a tie = within 0.1%)
2. how much longer each baseline takes than gchill (geometric mean over the setups), per channel count
3. every workload's makespan with 1 channel and the small accelerator
the held-out workloads were never used to pick any setting, so they are the fair test
run from the repo root: python -m runs.experiments   (about 2 minutes)
"""
import csv
import os
from runs.common import ACCELS, BASELINES, MAIN, geomean, run, workloads

CHANNELS = (1, 2, 4)
TIE = 1e-3
OUT = "results/experiments.csv"

if __name__ == "__main__":
    sets = {s: workloads(s) for s in ("dev", "heldout")}
    jobs = [(s, w, p, "loss", ch, a) for s, ws in sets.items() for w in ws for ch in CHANNELS for a in ACCELS for p in MAIN]
    rows = run([job[1:] for job in jobs])
    for (s, *_, a), r in zip(jobs, rows):
        r["set"], r["accel"] = s, a
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=["set", "accel"] + [k for k in rows[0] if k not in ("set", "accel")])
        out.writeheader()
        out.writerows(rows)
    print(f"{len(rows)} runs -> {OUT}\n")
    ms = {(r["workload"], r["channels"], r["accel"], r["policy"]): r["makespan_ns"] for r in rows}

    print("1. gchill against the best baseline in each setup (workload x channels x accelerator)")
    for s, ws in sets.items():
        win, tie, lose = 0, 0, []
        for w in ws:
            for ch in CHANNELS:
                for a in ACCELS:
                    g = ms[(w.name, ch, a, "gchill")]
                    best = min(BASELINES, key=lambda p: ms[(w.name, ch, a, p)])
                    b = ms[(w.name, ch, a, best)]
                    if g < b * (1 - TIE):
                        win += 1
                    elif g <= b * (1 + TIE):
                        tie += 1
                    else:
                        lose.append(f"{w.name}, {ch} channel(s), {a} accelerator: gchill takes {g / b - 1:.1%} longer than {best}")
        print(f"   {s}: {len(ws) * len(CHANNELS) * len(ACCELS)} setups, gchill wins {win}, ties {tie}, loses {len(lose)}")
        for line in lose:
            print(f"      {line}")

    print("\n2. how much longer each baseline takes than gchill (geometric mean, both accelerators; +20% = 1.2x gchill)")
    for s, ws in sets.items():
        print(f"   {s:10s}" + "".join(f"{f'{ch} channel':>12s}" for ch in CHANNELS) + f"{'all':>10s}{'min':>10s}{'max':>10s}")
        for p in BASELINES:
            ratios = lambda chs: [ms[(w.name, ch, a, p)] / ms[(w.name, ch, a, "gchill")] for w in ws for ch in chs for a in ACCELS]
            every = ratios(CHANNELS)
            print(f"   {p:10s}" + "".join(f"{geomean(ratios([ch])) - 1:+12.1%}" for ch in CHANNELS)
                  + f"{geomean(every) - 1:+10.1%}{min(every) - 1:+10.1%}{max(every) - 1:+10.1%}")

    gap = {r["workload"]: r["gap"] for r in rows if "gap" in r and r["policy"] == "gchill" and r["channels"] == 1 and r["accel"] == "small"}
    print("\n3. makespan in ms, 1 channel, small accelerator (* = fastest)" + (", and gchill's gap to the lower bound" if gap else ""))
    print(f"   {'':8s}{'workload':24s}" + "".join(f"{p:>10s}" for p in MAIN) + ("       gap" if gap else ""))
    for s, ws in sets.items():
        for w in ws:
            vals = [ms[(w.name, 1, "small", p)] for p in MAIN]
            print(f"   {s:8s}{w.name:24s}" + "".join(f"{v / 1e6:9.2f}{'*' if v == min(vals) else ' '}" for v in vals)
                  + (f"{gap[w.name]:+10.1%}" if gap else ""))