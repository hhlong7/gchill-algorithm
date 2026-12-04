"""
picks ESHCS's hw_share (the paper's hardware percentage) on data/workloads only, never on data/heldout
- every hw_share in SHARES, on every workload x both accelerator variants x 1, 2, 4 channels, loss curve on
- score = geometric mean makespan over those 48 runs, lowest wins: the setting that suits ESHCS best overall,
  so the baseline isn't handicapped
run from the repo root: python -m runs.tune_eshcs
"""
import glob
import math
import os
from backend.fresh import run_many
from backend.run import simulate
from workloads.format import load

SHARES = tuple(i / 10 for i in range(11))
TABLES = ("data/kernel_table.csv", "data/kernel_table_bigsram.csv")
CHANNELS = (1, 2, 4)

if __name__ == "__main__":
    ws = [load(p) for p in sorted(glob.glob("data/workloads/*.json"))]
    jobs = [(w, f"eshcs:{s}", "loss", ch, t) for s in SHARES for w in ws for ch in CHANNELS for t in TABLES]
    rows = [r for r, _ in run_many(simulate, jobs, workers=os.cpu_count())]
    per = len(jobs) // len(SHARES)
    score = {}
    for i, s in enumerate(SHARES):
        ms = [r["makespan_ns"] for r in rows[i * per:(i + 1) * per]]
        score[s] = math.exp(sum(math.log(m) for m in ms) / len(ms)) / 1e6
    best = min(score, key=score.get)
    for s in SHARES:
        print(f"hw_share {s:.1f}: geomean makespan {score[s]:8.3f} ms  ({score[s] / score[best] - 1:+6.1%} vs the best)")
    print(f"best: hw_share = {best} -> set HW_SHARE in policies/eshcs.py")