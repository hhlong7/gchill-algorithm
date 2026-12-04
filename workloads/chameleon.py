import glob
import os
import re
from workloads.format import Kernel, Workload, save


KERNELS = {
    "potrf": ("potrf", ("b",)),
    "trsm": ("trsm", ("m", "n")),
    "syrk": ("syrk", ("n", "k")),
    "gemm": ("gemm", ("m", "n", "k")),
    "getrf_nopiv": ("getrf", ("b",)),
}
DTYPE_BYTES = {"s": 4}

"""
=>
records(text): split the trace at blank lines, each block to {key: v}, keep the ones with a job id

kernel of(task): what one task becomes
    split its name into precision and codelet, error if dont know it
    error if its tiles arent all the same sq sz b
    return the kernel type, with every size = b

load rec(path): one trace to a workload
    real tasks = the ones with a model line, numbered in the order they were submitted
    wait for(task): for each task it depends on:
        real: a parent
        one of starpu's control task: follow it to the tasks it waits for
        not in the trrace: ignore
    for each real task:
        make its kernel with its parent
    error if the precisions are mixed

"""


def records(text):
    out = []
    for block in text.split("\n\n"):
        rec = dict(line.split(": ", 1) for line in block.strip().splitlines() if ": " in line)
        if "JobId" in rec:
            out.append(rec)
    return out


#one real task -> (kernel type, shape, precision letter)
def kernel_of(rec):
    name = rec["Name"]
    prec, base = name[0], name[1:]
    if prec not in DTYPE_BYTES or base not in KERNELS:
        raise NotImplementedError(f"job {rec['JobId']}: codelet {name} has no kernel mapping")
    tiles = {(int(r), int(c)) for r, c in re.findall(r"M(\d+)x(\d+)x\d+", rec["Parameters"])}
    if len(tiles) != 1 or len({*next(iter(tiles))}) != 1:
        raise NotImplementedError(f"job {rec['JobId']}: tiles {sorted(tiles)} are not all one square size")
    b = next(iter(tiles))[0]
    kind, keys = KERNELS[base]
    return kind, {key: b for key in keys}, prec


def load_rec(path, name):
    with open(path) as f:
        jobs = {r["JobId"]: r for r in records(f.read())}
    real = sorted((r for r in jobs.values() if "Model" in r), key=lambda r: int(r["SubmitOrder"]))
    kid = {r["JobId"]: i for i, r in enumerate(real)} #kernel ids in submission order

    #the real tasks a job waits for, looking through control tasks; unknown (ghost) jobs are dropped
    def waits_for(job, seen):
        for d in jobs[job].get("DependsOn", "").split():
            if d in kid:
                yield kid[d]
            elif d in jobs and d not in seen:
                seen.add(d)
                yield from waits_for(d, seen)

    kernels, precs = [], set()
    for r in real:
        kind, shape, prec = kernel_of(r)
        precs.add(prec)
        deps = tuple(sorted(set(waits_for(r["JobId"], set()))))
        kernels.append(Kernel(id=kid[r["JobId"]], type=kind, shape=shape, deps=deps))
    if len(precs) != 1:
        raise ValueError(f"{path}: mixed precisions {sorted(precs)}")
    return Workload(name=name, source="chameleon", dtype_bytes=DTYPE_BYTES[precs.pop()], kernels=tuple(kernels))


if __name__ == "__main__":
    for traces, folder in [("data/chameleon", "data/workloads"), ("data/chameleon/heldout", "data/heldout")]:
        for path in sorted(glob.glob(f"{traces}/*.rec")):
            name = os.path.splitext(os.path.basename(path))[0]
            w = load_rec(path, name)
            save(w, f"{folder}/{name}.json")
            print(f"{w.name}: {len(w.kernels)} kernels -> {folder}/{name}.json")