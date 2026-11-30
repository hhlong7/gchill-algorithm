import csv
import pytest
from dram.loss_curve import CHANNELS, PATH, delivered, delivered_fraction, fit_s

def saved_rows():
    with open(PATH, newline="") as f:
        return list(csv.DictReader(f))

#hand calculation: points exactly on f(1) x (1 - s (n - 1)) give back that s
def test_fit_recovers_a_known_line():
    means = {n: 0.8 * (1 - 0.05 * (n - 1)) for n in range(1, 9)}
    assert fit_s(means) == pytest.approx(0.05)

#ramulator itself: one stream on one channel is the spike's 0.86 (no randomness: one stream fills every bank)
def test_one_stream_matches_the_spike():
    assert delivered(1, 1, seed=0) == pytest.approx(0.86, abs=0.005)

#every (channels, n) a run can ask for: 1..5 kernels at once on each of stage d's channel counts
def test_covers_what_runs_need():
    for ch in CHANNELS:
        for n in range(1, 6):
            delivered_fraction(n, ch)

def test_in_range_and_never_goes_up():
    for ch in CHANNELS:
        f = [delivered_fraction(n, ch) for n in range(1, 9)]
        assert all(0 < x <= 1 for x in f), (ch, f)
        assert all(a >= b for a, b in zip(f, f[1:])), (ch, f)

#absolute, not normalized: a kernel alone gets about 0.86 of peak
def test_single_stream_is_absolute():
    for ch in CHANNELS:
        assert 0.84 < delivered_fraction(1, ch) < 0.90

#the straight line is a fair summary: no measured point is more than 0.03 off it
def test_fit_close_to_measured():
    for r in saved_rows():
        assert abs(float(r["fraction"]) - float(r["measured"])) <= 0.03, r

def test_past_the_measured_range_is_an_error():
    with pytest.raises(KeyError):
        delivered_fraction(9, 1)