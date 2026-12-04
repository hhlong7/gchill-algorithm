from dataclasses import dataclass, field
from workloads.format import Kernel

"""
the interface for the policy scheduler to look at the backend
-everythign that the policy needs to know
-measures in ns for time, bandwidth in gb/s 
-cpu and accel as resources
-cant look at the dram loss curve bc a scheduler doesnt know about it

"""

"""
=>
running: one running kernel = kernel, resource, cores, start time, how much is left

view: everything a policy may read
    given: the kernels, the kernel table, no of cores, peak bw
    at the start: by_id = {id: kernel}, kid = {id: the kernel that wait for it}
    free cores = all cores - the cores of the running cpu kernel
    accel free = no running kernel is on the accel

    start(kernel, resource, cores):
        error if it is alr running or there arent that many free
        add it to running
    finish(kernel id): take it out of running

"""

@dataclass
class Running:
    kernel: Kernel
    resource: str
    cores: int
    start: float
    left: float = 1.0 #1 means j started, 0 = done
    bw: float = 0.0 #the dram bw it gets now

#=>describes one kernel in progress, gchill needs to now left to calc how much time a kernel has left, which is how it sets the dram priority

@dataclass
class View:
    kernels: tuple #for the entire dag
    table: dict
    n_cores: int = 4
    peak_bw: float = 19.2
    now: float = 0.0
    running: dict = field(default_factory=dict)

    def __post_init__(self):
        self.by_id = {k.id: k for k in self.kernels}
        self.children = {k.id: [] for k in self.kernels}
        for k in self.kernels:
            for d in k.deps:
                self.children[d].append(k.id)
        #use dict to keep insertion order, running is in oldest to newest order =>dram order
    
    @property
    def free_cores(self):
        return self.n_cores - sum(r.cores for r in self.running.values() if r.resource == "cpu")

    @property
    def accel_free(self):
        return all(r.resource != "accel" for r in self.running.values())

    def start(self, kernel, resource, cores):
        free = {"cpu": self.free_cores, "accel": int(self.accel_free)}[resource]
        if kernel.id in self.running:
            raise ValueError(f"kernel {kernel.id} is already running")
        if not 1 <= cores <= free:
            raise ValueError(f"kernel {kernel.id} wants {cores} of {resource}, {free} free")
        self.running[kernel.id] = Running(kernel, resource, cores, self.now)

    def finish(self, kid):
        del self.running[kid]