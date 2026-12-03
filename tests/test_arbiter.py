import pytest
from dram.arbiter import allocate_priority
from dram.loss_curve import delivered_fraction

#peak 20, easy numbers: 1 kernel gets 18 in total, 2 get 16, 3 get 14
def loss(n):
    return {1: 0.9, 2: 0.8, 3: 0.7}[n]

def test_everyone_fits():
    assert allocate_priority({1: 5, 2: 6}, [1, 2], 20) == {1: 5, 2: 6}

def test_the_order_decides_who_waits():
    demands = {1: 100, 2: 10}
    assert allocate_priority(demands, [1, 2], 20) == {1: 20, 2: 0}
    assert allocate_priority(demands, [2, 1], 20) == {1: 10, 2: 10}

def test_loss_counts_only_the_kernels_served():
    assert allocate_priority({1: 100}, [1], 20, loss) == {1: pytest.approx(18)}
    assert allocate_priority({1: 10, 2: 100}, [1, 2], 20, loss) == {1: 10, 2: pytest.approx(6)}

#1 already has 17. with 2 let in, dram delivers only 16, so 2 stays out and 1 keeps its 17
def test_a_kernel_that_costs_more_than_it_gets_stays_out():
    assert allocate_priority({1: 17, 2: 5}, [1, 2], 20, loss) == {1: 17, 2: 0}

def test_a_kernel_with_no_bytes_is_not_counted():
    assert allocate_priority({1: 0, 2: 100}, [1, 2], 20, loss) == {1: 0, 2: pytest.approx(18)}

#the real curve: never more than it delivers, never more than a kernel asked for
def test_real_loss_curve():
    demands = {1: 3.0, 2: 10.5, 3: 132.0, 4: 1.0}
    for order in ([1, 2, 3, 4], [3, 1, 2, 4], [4, 2, 1, 3]):
        got = allocate_priority(demands, order, 19.2, delivered_fraction)
        n = sum(bw > 0 for bw in got.values())
        assert sum(got.values()) <= 19.2 * delivered_fraction(n) + 1e-9
        assert all(got[k] <= demands[k] for k in demands)