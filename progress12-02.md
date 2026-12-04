# Policies on the new backend: what this step is, and why I'm porting them instead of importing sim/

Covers plan phases 4-5 in this repo. Written 2026-12-02.

## Where things stand

- **Large-buffer accelerator (plan 3.8):** `configs/scalesim/accel_bigsram.cfg`, `data/kernel_table_bigsram.csv`,
  `--cfg` / `--out` in `table/accel.py`. Matches 3.8 (CPU wins 0/29, 29/29 DRAM-bound, median 1.86x, traffic
  483 -> 257 MiB) except the max speedup: **6.43x, not 7.8x** (at `gemm k=256 m=784 n=512`). Which config gave 7.8x?
- **Loss curve (phase 6):** `dram/loss_curve.py` -> `data/loss_curve.csv`. 1/2/4 DDR4-2400 channels x 1-8 streams,
  10 seeds each, fitted as f(n) = f(1) x (1 - s(n - 1)). f(1) is kept absolute (about 0.86: one stream alone
  doesn't reach peak), not normalized to 1. **s = 0.032 / 0.034 / 0.042** per extra kernel for 1 / 2 / 4 channels.
- **SimGrid platform (phase 5, step 1):** `backend/platform.py` (4 core hosts, accel, DRAM link in unlimited /
  lossless / loss mode, multi-core kernels as one ptask), `backend/fresh.py`, 9 hand-calculation tests.
- **This step (next commit):** the view, a scheduling loop shared by two engines, a plain-Python replay as the
  reference, the SimGrid engine, and FIFO as the first policy.

## Two SimGrid findings that change plan 3.3 and 3.5

1. **The NONLINEAR sharing callback is never called under the ptask model (L07).** I registered one on the DRAM
   link; it got zero calls and kernels split the full peak. So the loss curve can't go in through the callback.
   Instead the backend sets the DRAM link to `peak x delivered_fraction(n)` itself whenever n (running kernels
   that move bytes) changes. n only changes when a kernel starts or ends, so this is exact. Checked against hand
   calculations, including two unequal kernels where n drops mid-run. The Phase 7 arbiter will steer kernels the
   same way (per-link `set_bandwidth`, which `spikes/simgrid_rate.py` already showed works mid-run).
2. **One simulation per process.** A second `Engine` in the same process is a fatal abort, not a Python
   exception. Every run goes in a fresh process (`backend/fresh.py`: spawn, `max_tasks_per_child=1`), which also
   runs sweeps in parallel. Consequence: a run takes a policy **name**, and the policy is built in the child.

## What this step is

```
policies/            the schedulers. fifo now; the rest move here one at a time
backend/view.py      what a policy may read: now, kernels, running kernels, free cores, kernel-table costs.
                     no DRAM model (plan 3.4)
backend/loop.py      the logic both engines share: release kernels, ask the policy, check its picks, finish kernels
backend/replay.py    the reference engine: the same loop, plain Python, unlimited DRAM (~30 lines)
backend/run.py       the SimGrid engine: the same loop on the platform, plus the results row
```

Both engines run the same loop, so they can only differ in how long kernels take. That makes "SimGrid = replay
at unlimited DRAM" a test of SimGrid's timing and nothing else.

**Result (tested on a copy of the repo):** with unlimited DRAM, SimGrid gives exactly the replay's schedule on
all 8 workloads: 3,040 kernels, each on the same resource, core count and start time.

FIFO on the new testbed, 1 channel (19.2 GB/s), makespan in ms:

| Workload | Unlimited | Lossless | Loss curve |
|---|---|---|---|
| resnet50_b1 | 33.15 | 62.45 | 71.36 |
| bert_base_s128_b1 | 51.59 | 132.82 | 148.19 |
| cholesky_8x512 | 67.40 | 91.42 | 99.48 |
| cholesky_16x256 | 40.60 | 89.32 | 105.38 |
| lu_8x512 | 110.91 | 166.03 | 182.02 |
| mix_resnet50_bert_b1 | 64.17 | 169.57 | 194.74 |
| mix_2resnet50_2bert_b1 | 91.22 | 281.50 | 320.76 |
| mix_bert_cholesky_lu | 166.94 | 337.12 | 380.66 |

Every workload is DRAM-bound (1.4-3.1x from unlimited to lossless), and the loss curve adds another 9-14%.

## The decision: port the policies one at a time, don't import sim/

**What I tried first:** copying `sim/`, `runs/` and the tests from `gchill@bc6000d` (heurisitics) into this repo.
It works (436 tests pass together, needs scipy), but I undid it. Reasons:

- **"Just the policies" means most of the old simulator.** Every policy imports `sim.kernels`; ESHCS, gchill and
  optimal import `sim.estimate`; contention_aware, cost_model, gchill and optimal import `sim.memory`; optimal
  imports `sim.simulator`. That pulls in config, cores, systolic, model and engine too: about 9 of the 12 files.
- **The policies read the old Simulator's internals,** not an interface: `sim.jobs[k].segments / idx / left`,
  `sim.cpu.cores[i].current`, `sim.accelerator.standalone_ns()`. SimGrid has no segments, so keeping that
  interface would mean faking them.
- **Their costs are the placeholders:** CPU = fpop / 10 GFLOPS x (1 + (n - 1) x 0.9), accel = `systolic.py`. On
  SimGrid they'd plan with fake costs while being timed with table costs. Plan 3.2 switches them to the table
  anyway.
- **The old Kernel only knows gemm and elementwise,** and `can_run_on(accelerator)` is gemm only, so bgemm could
  never go on the accelerator and potrf / trsm / syrk / getrf / reduce don't exist.
- **`sim.degradation` is the testbed's true DRAM model.** Plan 3.4 says policies must not see it. In the old code
  that's a convention; the new view doesn't have it at all.
- **The reference check doesn't need the old simulator.** It shares DRAM in proportion to demand; SimGrid's ptask
  model is max-min fair. Under contention the two would disagree even if both were right, so they can only be
  compared at unlimited DRAM, and there the 30-line replay gives the exact answer.
- **The section 5 numbers don't carry over either way,** because table costs replace the placeholders.

**The cost:** about 1,500 lines of policies plus their tests, and the optimal search and lower bound need a new
home (they're mine, so I'll do those).

## How the interface maps (old `sim` -> new `view`)

| Old | New |
|---|---|
| `sim` | `view` |
| `"CPU"`, `"ACCELERATOR"` | `"cpu"`, `"accel"` (the kernel table's names) |
| `kernel.kernel_id`, `.kernel_type`, `.dim` | `kernel.id`, `.type`, `.shape` (dict) |
| `sim.cpu.free_cores()` (list of cores) | `view.free_cores()` (a count) |
| `sim.cpu.cores[i].current` | `view.cores[i]` (kernel id or None) |
| `sim.accelerator.free`, `.current` | `view.accel_free`, `view.accel` (kernel id) |
| `standalone_ns(...)`, `cpu_segs`, `accelerator_segs` | `view.cost(kernel, resource, cores)` -> `(compute_ns, dram_bytes)` |
| `fits_accel(kernel, sim)` | `view.can_run(kernel, "accel")` |
| `sim.jobs[kid]` | `view.running[kid]` (resource, cores, start_ns, compute_ns, dram_bytes), `view.fraction_left(kid)` |
| `sim.config.cores.n_cores`, `.memory.dram_bw_bytes_per_s` | `view.n_cores`, `view.peak_bw` |
| `sim.by_id`, `sim.children` | `view.by_id`, `view.children` (ids) |
| `sim.degradation` | none: a policy that wants a DRAM model brings its own |
| pick returns `(kernel, kind, None)` for the accel | `(kernel, "accel", 1)` |

`on_submit`, `on_queued` and `pick` keep their names and meaning.

## Next, and what I need from you

Order: HEFT (+ the SAGA check from phase 8) -> ESHCS -> lower bound and optimal search -> eft_greedy, Qilin,
contention_aware -> gchill. Each policy comes over with its old tests.

1. **gchill is yours.** Do you want to port it, or should I, with `test_gchill.py` as the safety net? Either way
   its behavior shouldn't change in the move.
2. **Policy changes happen in gchill-algorithm from now on.** Otherwise the two copies drift.
3. **Plan text:** 3.3 and 3.5 (callback -> `set_bandwidth` per event, one run per process), 3.8 (6.43x, unless
   your 7.8x came from a different config).
4. **Heads-up on the contention numbers:** Ramulator's s is about 0.03-0.04 per extra kernel; section 5 used
   s = 0.1, about 3x harsher. gchill's -16.5% at s = 0.1 probably overstates what we'll see; expect gains closer
   to the lossless -3.6%.
