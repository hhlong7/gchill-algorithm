from simgrid import Link, LinkInRoute, this_actor
from dram.loss_curve import PEAK_GBPS, delivered_fraction

"""
this build the simgrid for 4 cpu cores and one accel
all mem traffic passes through a shared dram link

simgrid host run at 1e9 flop per s, k table compute time in ns can be passed as the work amount
a kernel using mult cores runs as one // task, each assigned core gets the table compute time for that core count
the k memory traffic is split evenly across thsoe cores

dram has 3 settings, unlimited, lossless at peak bw, and loss, with fair sharing in loss

"""

CORES = 4
SPEED = 1e9 #flop/s
FAT = 1e15 #byte/s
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