import pytest
from backend.fresh import run_many
from dram.loss_curve import delivered_fraction

PEAK = 19.2e9 #bytes/s, 1 channel

#kernels [(cores, compute_ns, dram_bytes)], cores 0 = the accelerator, all start at 0
# -> seconds until the last ends. runs in a new process (one simulation per process), 
# so the imports are inside

def simulate(kernels, mode = "loss"):
    from simgrid import ActivitySet, Engine
    from backend.platform import Platform
    
    e = Engine(["test_platform"])
    Engine.set_config("host/model:ptask_L07")
    p = Platform(e, mode = mode)
    out = {}

    def actor():
        running = ActivitySet()
        free = list(p.cores)
        for cores, ns, nbytes in kernels:
            hosts = [p.accel] if cores == 0 else [free.pop() for _ in range(cores)]
            running.push(p.start(hosts, ns, nbytes))
        n = len(kernels)
        while n:
            p.set_dram(n)
            running.wait_any()
            n -= 1
            while running.test_any() is not None: # others that ended at the same time
                n -= 1
        out["t"] = e.clock

    e.host_by_name("cpu0").add_actor("test", actor)
    e.run()
    return out["t"]

def f(n):
    return delivered_fraction(n, 1)

#(name, kernels, mode, want s): every case is a hand calculation
CASES = [
    ("compute bound", [(1, 5e8, 1e6)], "loss", 0.5),
    ("memory bound", [(1, 1e3, 1e8)], "loss", 1e8 / (PEAK * f(1))),
    ("on the accelerator", [(0, 1e3, 1e8)], "loss", 1e8 / (PEAK * f(1))),
    ("2 cores: compute", [(2, 3e8, 1e8)], "loss", 0.3), #3e8 ns of work on each core; bytes take 6 ms
    ("2 equal", [(1, 1e3, 1e8)] * 2, "loss", 2e8 / (PEAK * f(2))),
    ("3 equal", [(1, 1e3, 1e8)] * 3, "loss", 3e8 / (PEAK * f(3))),
    #both share peak x f(2) until the small one is done (2e8 bytes moved), then the big one's last 1e8 alone
    ("2 unequal", [(1, 1e3, 1e8), (1, 1e3, 2e8)], "loss", 2e8 / (PEAK * f(2)) + 1e8 / (PEAK * f(1))),
    ("2 equal, lossless", [(1, 1e3, 1e8)] * 2, "lossless", 2e8 / PEAK),
    ("2 equal, unlimited", [(1, 1e3, 1e8)] * 2, "unlimited", 1e-6), #only the 1e3 ns of compute
]

def test_hand_calculations():
    got = run_many(simulate, [(kernels, mode) for _, kernels, mode, _ in CASES], workers=4)
    for (name, _, _, want), t in zip(CASES, got):
        assert t == pytest.approx(want, rel=1e-6), name