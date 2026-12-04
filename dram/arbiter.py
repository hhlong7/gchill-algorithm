"""
the dram arbiter (final_plan 3.6): how much dram bandwidth each running kernel gets, in priority order
- demands: {kernel id: GB/s it could use} = dram_bytes / compute_ns. more than that doesn't make it faster
- order: kernel ids, most important first (policy.bw_order)
- deliver(n): the fraction of peak that n kernels get together, e.g. dram.loss_curve.delivered_fraction
- the first kernel takes what it wants, the next one takes from what is left, and so on
- every extra kernel lowers the total (the loss curve). a kernel that would push the total below what the ones
  before it already have is not let in: it gets 0 and waits, and so does everyone after it
"""

"""
=>
alloc priority(demands, order, peak, deliver):
    every k  starts with 0
    for each kernel, most important first:
        want = what it asks for, at most peak
        skip it if it wants nothing
        left = what the dram delivers with one more kernel - what is alr given out
        if nothing is left: stop
        give it the smaller of want and left if it got less than it wants, the dram is full: stop
    return {kernel id}

"""

def allocate_priority(demands, order, peak, deliver=lambda n: 1.0):
    got = {kid: 0.0 for kid in demands}
    used, n = 0.0, 0 #gb/s given out so far, kernels that got some
    for kid in order:
        want = min(demands[kid], peak)
        if want <= 0:
            continue
        left = peak * deliver(n + 1) - used
        if left <= 0:
            break
        got[kid] = min(want, left)
        used += got[kid]
        n += 1
        if got[kid] < want: #dram is full
            break
    return got

"""
for eg: peak is 20gb/s, with losses, 1 kernel gets 18 in total and 2 kernels get 16 in total
kernel 1 wants 10, 2 wants 100, => order is [1, 2]

-kernel 1: 18 is available and it wants 10, so got what it want
-kernel 2: two kernels so about 16, 16 - 10 = 6 left, so 2 gets 6
-tho 2 wanted more than it got, dram is full then so the loop stops
"""