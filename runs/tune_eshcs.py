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
    workloads = [load(path) for path in sorted(glob.glob("data/workloads/*.json"))]
    jobs = []
    makespans_by_policy = {}

    for share in SHARES:
        policy_name = f"eshcs:{share}"
        makespans_by_policy[policy_name] = []
        for workload in workloads:
            for channels in CHANNELS:
                for table_path in TABLES:
                    jobs.append((workload, policy_name, "loss", channels, table_path))

    for result, _ in run_many(simulate, jobs, workers=os.cpu_count()):
        makespans_by_policy[result["policy"]].append(result["makespan_ns"])

    scores = {}
    for share in SHARES:
        makespans_ns = makespans_by_policy[f"eshcs:{share}"]
        mean_log_ns = sum(math.log(ns) for ns in makespans_ns) / len(makespans_ns)
        scores[share] = math.exp(mean_log_ns) / 1e6

    best_share = min(scores, key=scores.get)
    for share in SHARES:
        relative_gap = scores[share] / scores[best_share] - 1
        print(
            f"hw_share {share:.1f}: geomean makespan {scores[share]:8.3f} ms  "
            f"({relative_gap:+6.1%} vs the best)"
        )
    print(f"best: hw_share = {best_share} -> set HW_SHARE in policies/eshcs.py")
