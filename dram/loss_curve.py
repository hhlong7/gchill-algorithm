"""
dram loss curve (phase 6): the fraction of peak dram bandwidth delivered when n kernels stream at once
- ramulator 2.1, the spike's setup (spikes/ramulator_streams.py): ddr4-2400, 1 rank, MOP4CLXOR, FRFCFS, open rows
- channels 1, 2, 4 => peak 19.2, 38.4, 76.8 GB/s (stage d's bandwidths); lines interleave across the channels
- n = 1..8 streams: at most 5 kernels run at once (4 cores + the accelerator), 6..8 are headroom
- each stream reads 64 B lines in order from a random 4 KB page, 2 reads : 1 write; SEEDS placements per point
- absolute, not normalized: one stream alone gets about 0.86 of peak (read/write turnarounds), and that stays
- fit per channel count: f(n) = f(1) x (1 - s (n - 1)), f(1) measured, s by least squares over n = 2..8
  => monotone by construction, and s compares directly with the old model's delivered = peak x (1 - s (n - 1))
- data/loss_curve.csv: one row per (channels, n): the mean and std over the seeds, and the fitted fraction
checks: every fraction in (0, 1] (tests/test_loss_curve.py checks the rest)
run from the repo root: python -m dram.loss_curve
"""
import csv
import functools
import os
import random
from statistics import mean, stdev
from table.table import config_hash

PATH = "data/loss_curve.csv"
OUT = "results/ramulator/loss"
LINE = 64 #bytes per request
PEAK_GBPS = 19.2 #one ddr4-2400 channel, 64 bit bus
MEM_BYTES = 1 << 33 #8 GB, where the streams can start
CHANNELS = (1, 2, 4)
NS = range(1, 9)
SEEDS = 10
LINES_PER_CHANNEL = 65536 #a trace has this many requests per channel, so every channel count runs as long
COLUMNS = ["channels", "n", "measured", "std", "seeds", "fraction", "s", "source"]

#n streams from random 4 KB pages, one line from each in turn; every 3rd line of a stream is a write
def write_trace(path, n, total, seed, writes_every=3):
    rng = random.Random(seed)
    bases = [rng.randrange(MEM_BYTES // 4096) * 4096 for _ in range(n)]
    with open(path, "w") as f:
        for i in range(total // n):
            op = "ST" if i % writes_every == writes_every - 1 else "LD"
            for base in bases:
                f.write(f"{op} {(base + i * LINE) % MEM_BYTES}\n")

#one ramulator run -> the fraction of peak delivered, all channels together
def delivered(n, channels, seed):
    import ramulator #here, not at the top: reading the curve (load, delivered_fraction) doesn't need ramulator
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"streams_{n}_{channels}_{seed}.trace")
    write_trace(path, n, LINES_PER_CHANNEL * channels, seed)
    controllers = [ramulator.controller.GenericDDR(
        dram=ramulator.dram.DDR4(org_preset="DDR4_8Gb_x8", timing_preset="DDR4_2400R", rank=1),
        scheduler=ramulator.scheduler.FRFCFS(),
        refresh_manager=ramulator.refresh_manager.AllBank(),
        row_policy=ramulator.row_policy.Open(),
        addr_mapper=ramulator.addr_mapper.MOP4CLXOR(),
    ) for _ in range(channels)] #one controller per channel
    mem = ramulator.memory_system.GenericDRAM(
        clock_ratio=1, controllers=controllers, channel_mapper=ramulator.channel_mapper.CacheLineInterleave())
    sim = ramulator.Simulation(ramulator.frontend.LoadStoreTrace(clock_ratio=1, path=path), mem)
    sim.run()
    os.remove(path) #up to 4 MB each, 240 of them
    stats = sim.stats["memory_system"]["controller"]
    stats = stats if isinstance(stats, list) else [stats] #a dict with 1 channel, a list with more
    #every controller measures over the same cycles, so their throughputs add up
    return sum(c["total_throughput_MBps"] for c in stats) / 1000 / (PEAK_GBPS * channels)

#{n: measured mean} -> least squares s in f(n) = f(1) x (1 - s (n - 1))
def fit_s(means):
    x = [n - 1 for n in means if n > 1]
    y = [1 - means[n] / means[1] for n in means if n > 1]
    return sum(a * b for a, b in zip(x, y)) / sum(a * a for a in x)

def rows():
    source = "ramulator:" + config_hash(__file__)
    out = []
    for ch in CHANNELS:
        runs = {n: [delivered(n, ch, seed) for seed in range(SEEDS)] for n in NS}
        means = {n: mean(fs) for n, fs in runs.items()}
        s = fit_s(means)
        for n, fs in runs.items():
            fraction = means[1] * (1 - s * (n - 1))
            assert 0 < fraction <= 1, (ch, n, fraction)
            out.append({"channels": ch, "n": n, "measured": means[n], "std": stdev(fs), "seeds": SEEDS,
                        "fraction": fraction, "s": s, "source": source})
    return out

def save(rows, path=PATH):
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=COLUMNS)
        out.writeheader()
        out.writerows(rows)

#read once per run, not at every simgrid event
@functools.cache
def load(path=PATH):
    with open(path, newline="") as f:
        return {(int(r["channels"]), int(r["n"])): float(r["fraction"]) for r in csv.DictReader(f)}

#fraction of peak delivered when n kernels share dram; an n or channel count that wasn't measured is a KeyError
def delivered_fraction(n, channels=1, path=PATH):
    return load(path)[(channels, n)]

if __name__ == "__main__":
    new = rows()
    save(new)
    for r in new:
        print(f"channels {r['channels']}  n={r['n']}  measured {r['measured']:.3f} +- {r['std']:.3f}  "
              f"fit {r['fraction']:.3f}")
    for ch in CHANNELS:
        s = next(r["s"] for r in new if r["channels"] == ch)
        print(f"channels {ch}: s = {s:.4f} (each extra kernel costs {s:.1%} of the n = 1 bandwidth)")
    print(f"{len(new)} rows -> {PATH}")