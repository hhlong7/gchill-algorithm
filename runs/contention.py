"""
what each piece of gchill is worth: gchill with one piece switched off (policies/variants.py) against the full
gchill, on every workload x 1, 2, 4 channels x both accelerators, loss curve on
+5% = the run takes 5% longer without that piece, so that piece saves 5%. negative = gchill is better off without it
run from the repo root: python -m runs.ablation [--set dev|heldout|all]   (about 2 minutes for all)
"""
import argparse
from runs.common import ACCELS, VARIANTS, geomean, run, workloads

CHANNELS = (1, 2, 4)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="all", choices=("dev", "heldout", "all"))
    args = ap.parse_args()

    ws = workloads(args.set)
    pols = ("gchill",) + tuple(VARIANTS)
    settings = [(ch, a) for a in ACCELS for ch in CHANNELS]
    jobs = [(w, p, "loss", ch, a) for w in ws for ch, a in settings for p in pols]
    ms = {(w.name, ch, a, p): r["makespan_ns"] for (w, p, _, ch, a), r in zip(jobs, run(jobs))}

    print(f"{args.set} workloads ({len(ws)}): how much longer a run takes without each piece (geometric mean over workloads)\n")
    print(f"{'switched off':53s}" + "".join(f"{f'{ch}ch {a}':>11s}" for ch, a in settings))
    for p, what in VARIANTS.items():
        cells, worst = [], (1.0, "")
        for ch, a in settings:
            rs = {w.name: ms[(w.name, ch, a, p)] / ms[(w.name, ch, a, "gchill")] for w in ws}
            cells.append(geomean(rs.values()) - 1)
            name = max(rs, key=rs.get)
            if rs[name] > worst[0]:
                worst = (rs[name], f"{name}, {ch} channel(s), {a} accelerator")
        print(f"{what:53s}" + "".join(f"{c:+11.1%}" for c in cells))
        print(f"{'':6s}worst case: {worst[0] - 1:+.1%} on {worst[1]}" if worst[1] else f"{'':6s}never worse than gchill")