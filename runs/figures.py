"""
the result figures for the slides, as png files in results/figures/
1. how much longer each baseline takes than gchill, dev vs held-out workloads
2. the same, at 4, 2 and 1 dram channels (less bandwidth to the right)
3. what each piece of gchill is worth: how much longer a run takes with it switched off
figures 1 and 2 read results/experiments.csv, so run python -m runs.experiments first
figure 3 runs the ablation itself (about 1 minute)
run from the repo root: python -m runs.figures
"""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from runs.common import ACCELS, BASELINES, VARIANTS, geomean, run, workloads

CSV = "results/experiments.csv"
OUT = "results/figures"
NAMES = {"fifo": "FIFO", "heft": "HEFT", "eshcs": "ESHCS", "multiheft": "Multi-core HEFT"}
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, GRAY = "#191919", "#666666"


#white background, no box, light grid behind the bars
def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=GRAY, length=0)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("->", path)


#{(set, workload, channels, accel, policy): makespan}
def load_makespans():
    ms = {}
    with open(CSV) as f:
        for r in csv.DictReader(f):
            ms[(r["set"], r["workload"], int(r["channels"]), r["accel"], r["policy"])] = float(r["makespan_ns"])
    return ms


#geomean of baseline / gchill over the setups that match, as a percent: +10 = 10% longer than gchill
def slower(ms, baseline, sets, channels):
    ratios = []
    for (s, w, ch, a, p), t in ms.items():
        if p == "gchill" and s in sets and ch in channels:
            ratios.append(ms[(s, w, ch, a, baseline)] / t)
    return (geomean(ratios) - 1) * 100


#horizontal bars, two per row (one per series), the value printed at the end of each bar
def paired_bars(labels, first, second, names, title, xlabel):
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(labels) + 1.2))
    rows = range(len(labels))
    h = 0.34
    pad = max(first + second) * 0.01 #space between a bar's end and its value
    ax.barh([i - h / 2 - 0.02 for i in rows], first, height=h, color=BLUE, label=names[0])
    ax.barh([i + h / 2 + 0.02 for i in rows], second, height=h, color=ORANGE, label=names[1])
    for i in rows:
        ax.text(first[i] + pad, i - h / 2 - 0.02, f"+{first[i]:.1f}%", va="center", fontsize=9, color=TEXT)
        ax.text(second[i] + pad, i + h / 2 + 0.02, f"+{second[i]:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(list(rows), labels, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(first + second) * 1.15)
    ax.set_xlabel(xlabel, color=GRAY)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="lower right")
    clean(ax)
    return fig

#1. every baseline against gchill, dev and held-out, all channels and both accelerators
def figure_baselines(ms):
    labels = [NAMES[b] for b in BASELINES]
    dev = [slower(ms, b, {"dev"}, {1, 2, 4}) for b in BASELINES]
    held = [slower(ms, b, {"heldout"}, {1, 2, 4}) for b in BASELINES]
    fig = paired_bars(labels, dev, held, ["dev workloads (8)", "held-out workloads (8)"],
                      "How much longer each baseline takes than gchill", "longer than gchill (geometric mean, %)")
    save(fig, "1_baselines")


#2. the same at 4, 2 and 1 channel: does gchill's lead grow when dram is scarce?
def figure_channels(ms):
    channels = [4, 2, 1]
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for b, color in zip(BASELINES, colors):
        ys = [slower(ms, b, {"dev", "heldout"}, {ch}) for ch in channels]
        ax.plot(range(3), ys, color=color, linewidth=2, marker="o", markersize=7, label=NAMES[b])
        ax.text(2.08, ys[-1], f"{NAMES[b]} +{ys[-1]:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(3), [f"{ch} channel{'s' if ch > 1 else ''}\n({19.2 * ch:g} GB/s)" for ch in channels], color=TEXT)
    ax.set_xlim(-0.2, 2.9)
    ax.set_ylim(0, None)
    ax.set_ylabel("longer than gchill (geometric mean, %)", color=GRAY)
    ax.set_title("gchill's lead as DRAM bandwidth shrinks (all 16 workloads, both accelerators)", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="upper right")
    clean(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    save(fig, "2_channels")


#3. gchill with one piece switched off, 1 channel vs 4 channels, all 16 workloads, both accelerators
def figure_ablation():
    ws = workloads("all")
    pols = ["gchill"] + list(VARIANTS)
    jobs = [(w, p, "loss", ch, a) for w in ws for ch in (1, 4) for a in ACCELS for p in pols]
    ms = {}
    for (w, p, _, ch, a), r in zip(jobs, run(jobs)):
        ms[(w.name, ch, a, p)] = r["makespan_ns"]

    def cost(variant, ch):
        ratios = [ms[(w.name, ch, a, variant)] / ms[(w.name, ch, a, "gchill")] for w in ws for a in ACCELS]
        return (geomean(ratios) - 1) * 100

    short = {"gchill_norank": "Rank", "gchill_noswitch": "Switch to the other resource", "gchill_nobytes": "Byte check",
             "gchill_onecore": "Extra cores", "gchill_fairdram": "DRAM order"}
    one = {v: cost(v, 1) for v in VARIANTS}
    four = {v: cost(v, 4) for v in VARIANTS}
    order = sorted(VARIANTS, key=lambda v: -one[v]) #most valuable first
    fig = paired_bars([short[v] for v in order], [one[v] for v in order], [four[v] for v in order],
                      ["1 channel (19.2 GB/s)", "4 channels (76.8 GB/s)"],
                      "What each piece of gchill is worth", "longer without it (geometric mean, %)")
    save(fig, "3_ablation")


if __name__ == "__main__":
    ms = load_makespans()
    figure_baselines(ms)
    figure_channels(ms)
    figure_ablation()