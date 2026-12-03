import pytest
from sim.view import View
from workloads.format import Kernel

#0 -> 1, 0 -> 2
def small():
    gemm = {"m": 256, "n": 256, "k": 256}
    return View(kernels=(Kernel(0, "gemm", gemm), Kernel(1, "gemm", gemm, (0,)), Kernel(2, "gemm", gemm, (0,))),
                table={})

def test_children_and_by_id():
    v = small()
    assert v.children == {0: [1, 2], 1: [], 2: []}
    assert v.by_id[2].deps == (0,)

def test_start_and_finish_change_what_is_free():
    v = small()
    assert (v.free_cores, v.accel_free) == (4, True)
    v.now = 50.0
    v.start(v.by_id[0], "cpu", 3)
    v.start(v.by_id[1], "accel", 1)
    assert (v.free_cores, v.accel_free) == (1, False)
    assert v.running[0].start == 50.0
    v.finish(0)
    assert (v.free_cores, v.accel_free) == (4, False)

def test_a_bad_pick_raises():
    v = small()
    v.start(v.by_id[0], "cpu", 3)
    v.start(v.by_id[1], "accel", 1)
    for kid, resource, cores in [(0, "cpu", 1), (2, "cpu", 2), (2, "cpu", 0), (2, "accel", 1)]:
        with pytest.raises(ValueError):
            v.start(v.by_id[kid], resource, cores)