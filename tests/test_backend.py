import glob
import pytest
from backend.fresh import run_many
from backend.replay import replay
from backend.run import simulate
from dram.loss_curve import delivered_fraction
from policies import make_policy
from table import table as ktable
from workloads.format import load
from workloads.mix import mix

WORKLOADS = [load(p) for p in sorted(glob.glob("data/workloads/*.json"))]
TABLE = ktable.load()
PEAK = 19.2 #GB/s, 1 channel

#makespan in ms from hhlong7's loop: small accelerator, 1 channel, loss curve on (progress note 12-03)
REFERENCE = {
    "resnet50_b1": (60.27, 59.62), "bert_base_s128_b1": (109.91, 116.42), "cholesky_8x512": (75.80, 83.56),
    "cholesky_16x256": (100.13, 106.98), "lu_8x512": (151.60, 168.49), "mix_resnet50_bert_b1": (154.46, 157.78),
    "mix_2resnet50_2bert_b1": (273.56, 306.83), "mix_bert_cholesky_lu": (302.97, 333.90),
}


#every kernel ran once, after its deps, and no core or the accelerator ever held two kernels at once
def check_schedule(w, ran):
    assert sorted(ran) == sorted(k.id for k in w.kernels)
    for k in w.kernels:
        assert ran[k.id][2] >= k.arrival_ns
        for d in k.deps:
            assert ran[d][3] <= ran[k.id][2] * (1 + 1e-12), (k.id, d)
    events = sorted([(s, 1, res, c) for res, c, s, e, _ in ran.values()] +
                    [(e, 0, res, -c) for res, c, s, e, _ in ran.values()]) #ends before starts at the same time
    used = {"cpu": 0, "accel": 0}
    for _, _, res, c in events:
        used[res] += c
        assert used["cpu"] <= 4 and used["accel"] <= 1


def same_schedule(ran, ref):
    return all(ran[k][:2] == ref[k][:2] and ran[k][2] == pytest.approx(ref[k][2], rel=1e-9, abs=1e-6) for k in ref)


#phase 5: with unlimited dram, simgrid and the plain python replay give the same schedule
@pytest.mark.parametrize("policy", ["fifo", "heft", "eshcs", "gchill", "multiheft"])
def test_simgrid_equals_replay(policy):
    got = run_many(simulate, [(w, policy, "unlimited") for w in WORKLOADS], workers=4)
    for w, (row, ran) in zip(WORKLOADS, got):
        check_schedule(w, ran)
        assert same_schedule(ran, replay(w, make_policy(policy), TABLE).ran), w.name


#gchill (dram arbiter) and multi-core heft (fair dram) give the makespans hhlong7's loop gave
def test_matches_reference_makespans():
    jobs = [(w, policy, "loss") for w in WORKLOADS for policy in ("gchill", "multiheft")]
    got = run_many(simulate, jobs, workers=4)
    for (w, policy, _), (row, ran) in zip(jobs, got):
        check_schedule(w, ran)
        want = REFERENCE[w.name][0 if policy == "gchill" else 1]
        assert row["makespan_ns"] / 1e6 == pytest.approx(want, abs=0.005), (w.name, policy)


#with loss, every run is valid and never faster than its bytes allow
def test_loss_runs_are_valid():
    jobs = [(w, "fifo", "loss") for w in WORKLOADS]
    for (w, _, _), (row, ran) in zip(jobs, run_many(simulate, jobs, workers=4)):
        check_schedule(w, ran)
        nbytes = sum(r[4] for r in ran.values())
        assert row["makespan_ns"] >= nbytes / (PEAK * delivered_fraction(1)) * (1 - 1e-9), w.name
        assert 0 < row["dram_util"] <= delivered_fraction(1) + 1e-9, w.name


#a second request arriving at 5 ms: none of its kernels start before that, and simgrid = replay
def test_staggered_arrivals():
    w = mix("bert_then_cholesky", [(load("data/workloads/bert_base_s128_b1.json"), 0.0),
                                   (load("data/workloads/cholesky_8x512.json"), 5e6)])
    (row, ran), = run_many(simulate, [(w, "gchill", "unlimited")])
    check_schedule(w, ran)
    assert same_schedule(ran, replay(w, make_policy("gchill"), TABLE).ran)


#the loop catches a policy that breaks the rules (checked on the replay: the loop is shared)
class NeverPicks:
    def on_submit(self, kernels, view): pass
    def on_queued(self, kernel, view): pass
    def pick(self, view): return []

class PicksTwice(NeverPicks):
    def on_submit(self, kernels, view): self.ready = []
    def on_queued(self, kernel, view): self.ready.append(kernel)
    def pick(self, view): return [(k, "cpu", 1) for k in self.ready] * 2

def test_rule_breakers_raise():
    w = load("data/workloads/cholesky_8x512.json")
    with pytest.raises(RuntimeError, match="never started"):
        replay(w, NeverPicks(), TABLE)
    with pytest.raises((RuntimeError, ValueError)):
        replay(w, PicksTwice(), TABLE)