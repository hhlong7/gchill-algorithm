"""
the simulated soc on simgrid (phase 5): 4 cpu cores, the accelerator, and one shared dram
- star zone: every host has its own link to the center. the core and accel links never limit anything;
  mem's link is the dram link, so every kernel's bytes cross it and kernels running together share it
- host speed 1e9 "flop"/s, so a kernel's work is its compute_ns from the kernel table
- ptask model (L07): a kernel takes max(compute, bytes / its share of the dram), simgrid does the sharing
- a kernel on k cores is one ptask over k core hosts: the table's k-core time on each, its bytes split evenly
- dram modes: "unlimited" (never limits), "lossless" (peak, split evenly), "loss" (peak x delivered_fraction(n))
- loss: simgrid ignores a link's NONLINEAR sharing callback under L07 (checked: never called), so the backend
  sets the dram link to peak x delivered_fraction(n) itself whenever n, the number of running kernels that move
  bytes, changes. n only changes when a kernel starts or ends, so this is exact
checks: tests/test_platform.py (hand calculations)
"""

from simgrid import Link, LinkInRoute, this_actor
from dram.loss_curve import PEAK_GBPS, delivered_fraction

CORES = 4
SPEED = 1e9 # flop/s: 1 unit of work = 1 ns
FAT = 1e15 # bytes/s, links without limit
MODES = ("unlimited", "lossless", "loss")

class Platform:
    # build the host and links on a new engine (before e.run())
    # channels: 1, 2, or 4 --> ddr4-24
    def __init__(self, engine, channels = 1, mode = "loss"):
        assert mode in MODES, mode
        self.channels, self.mode = channels, mode
        self.peak = PEAK_GBPS * 1e9 * channels # bytes/s

        zone = engine.netzone_root.add_netzone_star("soc")
        dram_bw = FAT if mode == "unlimited" else self.peak
        
        for name, bw in [*((f"cpu{i}", FAT) for i in range(CORES)), ("accel", FAT), ("mem", dram_bw)]:
            host = zone.add_host(name, SPEED).seal()
            link = zone.add_link("link-" + name, [bw]).seal()
            zone.add_route(host, None, [LinkInRoute(link)], True)
        zone.seal()
        self.cores = [engine.host_by_name(f"cpu{i}") for i in range(CORES)]
        self.accel = engine.host_by_name("accel")
        self.mem = engine.host_by_name("mem")
        self.dram = Link.by_name("link-mem")


    #call whenever the number of running kernels that move bytes changes (after starts and ends)
    def set_dram(self, n):
        if self.mode == "loss" and n > 0:
            self.dram.set_bandwidth(self.peak * delivered_fraction(n, self.channels))

    #start one kernel on hosts (1..4 cores, or [accel]) from inside an actor -> its simgrid Exec
    def start(self, hosts, compute_ns, dram_bytes):
        hosts = list(hosts) + [self.mem]
        k = len(hosts)
        flops = [compute_ns] * (k - 1) + [0.0]
        comm = [0.0] * (k * k) #row = from, column = to
        for i in range(k - 1):
            comm[i * k + k - 1] = dram_bytes / (k - 1) #each compute host -> mem
        ex = this_actor.exec_init(hosts, flops, comm)
        ex.start()
        return ex

    def set_share(self, hosts, bytes_per_s):
        for host in hosts:
            link = Link.by_name("link-" + host.name)
            bytes_per_host = bytes_per_s / len(hosts)
            link.set_bandwidth(bytes_per_host)