"""
simgrid allows one simulation per process: a second Engine aborts the whole process (checked, it is not an
exception python can catch). so every simulation runs in a new process, which also runs a sweep in parallel
- spawn, not fork: a forked child would start with a copy of the parent's engine
- the function and its arguments go to the child by pickling: pass a top-level function and plain data
  (a policy's name, not a policy object)
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

# fn(*args) for every args in jobs, each in its own new process, up to workers at a 
# time -> results in order
def run_many(fn, jobs, workers = 1):
    ctx = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(workers, mp_context = ctx, max_tasks_per_child = 1) as pool:
        futures = futures = [pool.submit(fn, *args) for args in jobs]
        
        return [f.result() for f in futures]


# one fn(*args) in a new process
def fresh(fn, *args):
    return run_many(fn, [args])[0]

